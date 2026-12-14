//! Borrowed, zero-copy views into fixed-size matrices and external buffers.
//!
//! A [`Matrix`](crate::Matrix) is column-major, so a contiguous buffer for an
//! `M`-by-`N` matrix stores `(row, column)` at `row + M * column`. [`Map`] and
//! [`MapMut`] expose that layout without copying. [`StridedMap`] is useful when
//! a producer adds padding or uses a different layout: its element address is
//! `row * inner_stride + column * outer_stride`.
//!
//! Views borrow their source for their lifetime and therefore do not allocate.
//! Use [`Block`] or [`BlockMut`] for a compile-time-sized region of an owning
//! matrix, and [`MatrixRead`] / [`MatrixWrite`] when an algorithm should accept
//! any of these representations.
//!
//! # Example
//!
//! ```
//! use stack_algebra::{matrix, matmul_view_into, Map, Matrix};
//!
//! let storage = [1, 3, 2, 4]; // [[1, 2], [3, 4]] in column-major order
//! let input = Map::<2, 2, _>::from_slice(&storage).unwrap();
//! let mut output = Matrix::<2, 2, i32>::zeros();
//! matmul_view_into(&input, &input, &mut output);
//! assert_eq!(output, matrix![7, 10; 15, 22]);
//! ```

use core::iter::Sum;
use core::ops::{Deref, DerefMut, Index, IndexMut, Mul};

use crate::kernels::MatrixScalar;
use crate::{Matrix, Vector};
use stride::Stride;

/// Describes why construction of a matrix view failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewError {
    /// The compile-time shape or strided offset calculation overflowed `usize`.
    SizeOverflow,
    /// The source buffer does not cover every element addressed by the view.
    BufferTooShort {
        /// Number of elements required by the view.
        required: usize,
        /// Number of elements supplied by the caller.
        available: usize,
    },
    /// A non-empty strided view used a zero stride.
    ZeroStride {
        /// Axis associated with the invalid stride.
        axis: StrideAxis,
    },
}

/// Axis associated with a strided-view construction error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrideAxis {
    /// The stride between successive rows.
    Inner,
    /// The stride between successive columns.
    Outer,
}

/// Read-only access to a fixed-size matrix-shaped view.
///
/// Implement this trait for generic algorithms that should work with an
/// owning [`Matrix`](crate::Matrix), a block, or an externally mapped buffer.
/// Implementations must return `None` for coordinates outside the declared
/// `M`-by-`N` shape.
pub trait MatrixRead<const M: usize, const N: usize, T> {
    /// Returns the element at `(row, column)`, or `None` when out of bounds.
    fn get(&self, row: usize, column: usize) -> Option<&T>;

    /// Returns the owned-matrix layout when this view is exactly contiguous.
    #[doc(hidden)]
    #[inline]
    fn as_contiguous_matrix(&self) -> Option<&Matrix<M, N, T>> {
        None
    }

    /// Multiplies this view by another fixed-size matrix into writable storage.
    /// Contiguous operands and output use the optimized matrix kernel; other
    /// layouts are read and written directly without repacking.
    #[inline]
    fn mul_into<const P: usize>(
        &self,
        rhs: &impl MatrixRead<N, P, T>,
        output: &mut impl MatrixWrite<M, P, T>,
    ) where
        Self: Sized,
        T: MatrixScalar,
    {
        crate::ops::mul_read_into(self, rhs, output);
    }

    /// Returns an element known to be within the declared `M`-by-`N` shape.
    ///
    /// Generic kernels use this method after their compile-time loop bounds
    /// establish that `row < M` and `column < N`. Implementations may override
    /// the default to avoid repeating a dynamic bounds check.
    #[doc(hidden)]
    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        self.get(row, column)
            .expect("matrix view implementation rejected an in-bounds coordinate")
    }
}

/// Mutable access to a fixed-size matrix-shaped view.
///
/// This trait extends [`MatrixRead`], allowing one algorithm to inspect and
/// update a view without taking ownership of its backing storage.
pub trait MatrixWrite<const M: usize, const N: usize, T>: MatrixRead<M, N, T> {
    /// Returns the mutable element at `(row, column)`, or `None` when out of bounds.
    fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T>;

    /// Returns the owned-matrix layout when writable storage is exactly contiguous.
    #[doc(hidden)]
    #[inline]
    fn as_contiguous_matrix_mut(&mut self) -> Option<&mut Matrix<M, N, T>> {
        None
    }

    /// Whether writing one coordinate leaves every other coordinate unchanged.
    ///
    /// In-place products require this property so previously written columns or
    /// rows cannot change a later source column or row. Custom implementations
    /// must opt in only when their storage has no overlapping logical elements.
    #[doc(hidden)]
    #[inline]
    fn has_nonoverlapping_elements(&self) -> bool {
        false
    }

    /// Updates this matrix with `lhs * self`, retaining only one source column.
    ///
    /// # Panics
    ///
    /// Panics before writing if a nonempty destination does not report
    /// nonoverlapping elements. Owned matrices, mutable blocks and contiguous
    /// maps always support this operation. Strided maps check their layout;
    /// custom implementations must opt in through
    /// [`has_nonoverlapping_elements`](Self::has_nonoverlapping_elements).
    #[inline(always)]
    fn left_mul_in_place(&mut self, lhs: &impl MatrixRead<M, M, T>)
    where
        Self: Sized,
        T: MatrixScalar,
    {
        if M == 0 || N == 0 {
            return;
        }
        assert!(
            self.has_nonoverlapping_elements(),
            "in-place multiplication requires a layout with known nonoverlapping elements"
        );
        left_mul_nonoverlapping(self, lhs);
    }

    /// Updates this matrix with `self * rhs`, retaining only one source row.
    ///
    /// # Panics
    ///
    /// Panics before writing if a nonempty destination does not report
    /// nonoverlapping elements. See [`left_mul_in_place`](Self::left_mul_in_place)
    /// for supported layouts and the custom-implementation contract.
    #[inline(always)]
    fn right_mul_in_place(&mut self, rhs: &impl MatrixRead<N, N, T>)
    where
        Self: Sized,
        T: MatrixScalar,
    {
        if M == 0 || N == 0 {
            return;
        }
        assert!(
            self.has_nonoverlapping_elements(),
            "in-place multiplication requires a layout with known nonoverlapping elements"
        );
        right_mul_nonoverlapping(self, rhs);
    }

    /// Copies a matching fixed-size view into this storage without allocating.
    #[inline]
    fn copy_from<V: MatrixRead<M, N, T>>(&mut self, source: &V)
    where
        Self: Sized,
        T: Copy,
    {
        for column in 0..N {
            for row in 0..M {
                *self
                    .get_mut(row, column)
                    .expect("matching output dimensions") = *source.get_in_bounds(row, column);
            }
        }
    }
}

// Keep arithmetic separate so static layout validation folds at the call site
// without forcing the multiplication loops to be duplicated there.
#[inline]
fn left_mul_nonoverlapping<const M: usize, const N: usize, T: MatrixScalar>(
    output: &mut impl MatrixWrite<M, N, T>,
    lhs: &impl MatrixRead<M, M, T>,
) {
    for column in 0..N {
        let original = Vector::<M, T>::from_fn(|row, _| *output.get_in_bounds(row, column));
        for row in 0..M {
            let mut value = T::zero();
            for k in 0..M {
                value = value + *lhs.get_in_bounds(row, k) * original[k];
            }
            *output
                .get_mut(row, column)
                .expect("matching output dimensions") = value;
        }
    }
}

#[inline]
fn right_mul_nonoverlapping<const M: usize, const N: usize, T: MatrixScalar>(
    output: &mut impl MatrixWrite<M, N, T>,
    rhs: &impl MatrixRead<N, N, T>,
) {
    for row in 0..M {
        let original = Vector::<N, T>::from_fn(|column, _| *output.get_in_bounds(row, column));
        for column in 0..N {
            let mut value = T::zero();
            for k in 0..N {
                value = value + original[k] * *rhs.get_in_bounds(k, column);
            }
            *output
                .get_mut(row, column)
                .expect("matching output dimensions") = value;
        }
    }
}

impl<const M: usize, const N: usize, T> MatrixRead<M, N, T> for Matrix<M, N, T> {
    #[inline]
    fn as_contiguous_matrix(&self) -> Option<&Matrix<M, N, T>> {
        Some(self)
    }

    #[inline]
    fn get(&self, row: usize, column: usize) -> Option<&T> {
        if row < M && column < N {
            Some(&self[(row, column)])
        } else {
            None
        }
    }

    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        &self[(row, column)]
    }
}

impl<const M: usize, const N: usize, T> MatrixWrite<M, N, T> for Matrix<M, N, T> {
    #[inline]
    fn has_nonoverlapping_elements(&self) -> bool {
        true
    }

    #[inline]
    fn as_contiguous_matrix_mut(&mut self) -> Option<&mut Matrix<M, N, T>> {
        Some(self)
    }

    #[inline]
    fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T> {
        if row < M && column < N {
            Some(&mut self[(row, column)])
        } else {
            None
        }
    }
}

/// A fixed-size block view into a matrix.
///
/// The block keeps a shared borrow of its source. Creating it checks the
/// offsets once; indexing the returned view uses block-local coordinates.
/// Call [`Matrix::block`](crate::Matrix::block) to construct one.
///
/// # Example
///
/// ```
/// use stack_algebra::{matrix, Matrix};
///
/// let matrix = matrix![1, 2, 3; 4, 5, 6; 7, 8, 9];
/// let block = matrix.block::<2, 2>(1, 1).unwrap();
/// assert_eq!(block[(0, 0)], 5);
/// assert_eq!(block.to_matrix(), Matrix::from_rows([[5, 6], [8, 9]]));
/// ```
pub struct Block<'a, const M: usize, const N: usize, const R: usize, const C: usize, T> {
    matrix: &'a Matrix<M, N, T>,
    row_offset: usize,
    column_offset: usize,
}

impl<'a, const M: usize, const N: usize, const R: usize, const C: usize, T>
    Block<'a, M, N, R, C, T>
{
    pub(crate) fn new(
        matrix: &'a Matrix<M, N, T>,
        row_offset: usize,
        column_offset: usize,
    ) -> Self {
        Self {
            matrix,
            row_offset,
            column_offset,
        }
    }

    /// Returns the element at block-local coordinates.
    #[inline]
    pub fn get(&self, row: usize, column: usize) -> Option<&T> {
        if row < R && column < C {
            Some(&self.matrix[(self.row_offset + row, self.column_offset + column)])
        } else {
            None
        }
    }

    /// Borrows a block-local element checked at compile time.
    ///
    /// The block's construction validates its position; this access needs no
    /// runtime bounds check, even when that position was chosen at runtime.
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let matrix = Matrix::<3, 3>::zeros();
    /// let block = matrix.block_at::<2, 2, 1, 1>();
    /// let _ = block.at::<2, 0>();
    /// ```
    #[inline]
    pub fn at<const ROW: usize, const COL: usize>(&self) -> &T {
        const { assert!(ROW < R && COL < C, "coordinate is outside the block") };
        // SAFETY: Both block constructors validate the complete offset range.
        // The const local bounds therefore prove these sums are representable
        // and select initialized source elements. The borrow stays tied to self.
        unsafe {
            self.matrix
                .data
                .get_unchecked(self.column_offset + COL)
                .get_unchecked(self.row_offset + ROW)
        }
    }

    /// Copies this view into an owning fixed-size matrix.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<R, C, T>
    where
        T: Copy,
    {
        Matrix::from_fn(|row, column| *self.get(row, column).expect("block index is in bounds"))
    }
}

impl<const M: usize, const N: usize, const R: usize, const C: usize, T> Index<(usize, usize)>
    for Block<'_, M, N, R, C, T>
{
    type Output = T;

    #[inline]
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("block index is out of bounds")
    }
}

impl<const M: usize, const N: usize, const R: usize, const C: usize, T> MatrixRead<R, C, T>
    for Block<'_, M, N, R, C, T>
{
    #[inline]
    fn get(&self, row: usize, column: usize) -> Option<&T> {
        Block::get(self, row, column)
    }

    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        &self.matrix[(self.row_offset + row, self.column_offset + column)]
    }
}

/// A mutable fixed-size block view into a matrix.
///
/// A mutable block exclusively borrows its source until it is dropped. This
/// makes in-place updates safe while preserving the source matrix's storage
/// and avoiding an intermediate allocation.
///
/// # Example
///
/// ```
/// use stack_algebra::{matrix, Matrix};
///
/// let mut matrix = matrix![1, 2; 3, 4];
/// {
///     let mut block = matrix.block_mut::<1, 2>(1, 0).unwrap();
///     block[(0, 0)] = 30;
///     *block.get_mut(0, 1).unwrap() = 40;
/// }
/// assert_eq!(matrix, Matrix::from_rows([[1, 2], [30, 40]]));
/// ```
pub struct BlockMut<'a, const M: usize, const N: usize, const R: usize, const C: usize, T> {
    matrix: &'a mut Matrix<M, N, T>,
    row_offset: usize,
    column_offset: usize,
}

impl<'a, const M: usize, const N: usize, const R: usize, const C: usize, T>
    BlockMut<'a, M, N, R, C, T>
{
    /// Copies a matching fixed-size view into this block without a temporary matrix.
    #[inline]
    pub fn copy_from<V: MatrixRead<R, C, T>>(&mut self, source: &V)
    where
        T: Copy,
    {
        MatrixWrite::copy_from(self, source);
    }

    pub(crate) fn new(
        matrix: &'a mut Matrix<M, N, T>,
        row_offset: usize,
        column_offset: usize,
    ) -> Self {
        Self {
            matrix,
            row_offset,
            column_offset,
        }
    }

    /// Returns the element at block-local coordinates.
    #[inline]
    pub fn get(&self, row: usize, column: usize) -> Option<&T> {
        if row < R && column < C {
            Some(&self.matrix[(self.row_offset + row, self.column_offset + column)])
        } else {
            None
        }
    }

    /// Returns the mutable element at block-local coordinates.
    #[inline]
    pub fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T> {
        if row < R && column < C {
            Some(&mut self.matrix[(self.row_offset + row, self.column_offset + column)])
        } else {
            None
        }
    }

    /// Borrows a block-local element checked at compile time.
    #[inline]
    pub fn at<const ROW: usize, const COL: usize>(&self) -> &T {
        const { assert!(ROW < R && COL < C, "coordinate is outside the block") };
        // SAFETY: Construction validates both block extents. The const local
        // bounds keep the offset sums in the initialized matrix storage.
        unsafe {
            self.matrix
                .data
                .get_unchecked(self.column_offset + COL)
                .get_unchecked(self.row_offset + ROW)
        }
    }

    /// Mutably borrows a block-local element without a runtime bounds check.
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let mut matrix = Matrix::<3, 3>::zeros();
    /// let mut block = matrix.block_mut_at::<2, 0, 1, 3>();
    /// let _ = block.at_mut::<0, 0>();
    /// ```
    #[inline]
    pub fn at_mut<const ROW: usize, const COL: usize>(&mut self) -> &mut T {
        const { assert!(ROW < R && COL < C, "coordinate is outside the block") };
        // SAFETY: The validated block extent and const local bounds prove the
        // selected element exists. The returned borrow retains exclusive access.
        unsafe {
            self.matrix
                .data
                .get_unchecked_mut(self.column_offset + COL)
                .get_unchecked_mut(self.row_offset + ROW)
        }
    }

    /// Copies this view into an owning fixed-size matrix.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<R, C, T>
    where
        T: Copy,
    {
        Matrix::from_fn(|row, column| *self.get(row, column).expect("block index is in bounds"))
    }
}

impl<const M: usize, const N: usize, const R: usize, const C: usize, T> Index<(usize, usize)>
    for BlockMut<'_, M, N, R, C, T>
{
    type Output = T;

    #[inline]
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("block index is out of bounds")
    }
}

impl<const M: usize, const N: usize, const R: usize, const C: usize, T> IndexMut<(usize, usize)>
    for BlockMut<'_, M, N, R, C, T>
{
    #[inline]
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        self.get_mut(index.0, index.1)
            .expect("block index is out of bounds")
    }
}

impl<const M: usize, const N: usize, const R: usize, const C: usize, T> MatrixRead<R, C, T>
    for BlockMut<'_, M, N, R, C, T>
{
    #[inline]
    fn get(&self, row: usize, column: usize) -> Option<&T> {
        BlockMut::get(self, row, column)
    }

    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        &self.matrix[(self.row_offset + row, self.column_offset + column)]
    }
}

impl<const M: usize, const N: usize, const R: usize, const C: usize, T> MatrixWrite<R, C, T>
    for BlockMut<'_, M, N, R, C, T>
{
    #[inline]
    fn has_nonoverlapping_elements(&self) -> bool {
        true
    }

    #[inline]
    fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T> {
        BlockMut::get_mut(self, row, column)
    }

    #[inline(always)]
    fn copy_from<V: MatrixRead<R, C, T>>(&mut self, source: &V)
    where
        T: Copy,
    {
        // Validate each contiguous output region once. Iteration then carries
        // the bounds proof, avoiding a checked mutable lookup for every scalar.
        let columns = &mut self.matrix.data[self.column_offset..][..C];
        for (column, values) in columns.iter_mut().enumerate() {
            for (row, output) in values[self.row_offset..][..R].iter_mut().enumerate() {
                *output = *source.get_in_bounds(row, column);
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// Map
////////////////////////////////////////////////////////////////////////////////

/// A fixed-size, zero-copy view over an external column-major buffer.
///
/// `Map` borrows exactly the first `M * N` elements of the supplied slice.
/// Extra elements remain available to the caller after the mapped view is
/// dropped. The source must use column-major order.
///
/// # Example
///
/// ```
/// use stack_algebra::{Map, Matrix};
///
/// let storage = [1.0_f32, 3.0, 2.0, 4.0];
/// let mapped = Map::<2, 2, _>::from_slice(&storage).unwrap();
/// assert_eq!(mapped[(0, 1)], 2.0);
/// assert_eq!(mapped.to_matrix(), Matrix::from_rows([[1.0, 2.0], [3.0, 4.0]]));
/// ```
pub struct Map<'a, const M: usize, const N: usize, T> {
    data: &'a [T],
}

impl<'a, const M: usize, const N: usize, T> Map<'a, M, N, T> {
    /// Maps the first `M * N` elements of `data`.
    ///
    /// Returns [`ViewError::BufferTooShort`] when the source is too short and
    /// [`ViewError::SizeOverflow`] when `M * N` cannot fit in `usize`.
    #[inline]
    pub fn from_slice(data: &'a [T]) -> Result<Self, ViewError> {
        let required = M.checked_mul(N).ok_or(ViewError::SizeOverflow)?;
        let available = data.len();
        let data = data.get(..required).ok_or(ViewError::BufferTooShort {
            required,
            available,
        })?;
        Ok(Self { data })
    }

    /// Returns the mapped column-major storage.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Returns the element at `(row, column)`, or `None` when out of bounds.
    #[inline]
    pub fn get(&self, row: usize, column: usize) -> Option<&T> {
        if row < M && column < N {
            Some(&self.data[row + M * column])
        } else {
            None
        }
    }

    /// Borrows a constant coordinate without a runtime bounds check.
    ///
    /// ```compile_fail
    /// use stack_algebra::Map;
    /// let storage = [1, 2, 3, 4];
    /// let mapped = Map::<2, 2, _>::from_slice(&storage).unwrap();
    /// let _ = mapped.at::<0, 2>();
    /// ```
    #[inline]
    pub fn at<const ROW: usize, const COL: usize>(&self) -> &T {
        const { assert!(ROW < M && COL < N, "coordinate is outside the map") };
        // SAFETY: Construction checks M * N without overflow and borrows that
        // many initialized elements. Const local bounds imply ROW + M * COL
        // fits usize and is in that slice. The reference retains its borrow.
        unsafe { self.data.get_unchecked(ROW + M * COL) }
    }

    /// Copies the mapped data into an owning matrix.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<M, N, T>
    where
        T: Copy,
    {
        Matrix::from_columns(core::array::from_fn(|column| {
            core::array::from_fn(|row| self.data[row + M * column])
        }))
    }
}

impl<const M: usize, const N: usize, T> Index<usize> for Map<'_, M, N, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<const M: usize, const N: usize, T> Index<(usize, usize)> for Map<'_, M, N, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("mapped matrix index is out of bounds")
    }
}

impl<const M: usize, const N: usize, T> MatrixRead<M, N, T> for Map<'_, M, N, T> {
    #[inline]
    fn as_contiguous_matrix(&self) -> Option<&Matrix<M, N, T>> {
        Some(
            crate::ops::column_major_matrix_ref(self.as_slice())
                .expect("Map storage always matches its compile-time matrix shape"),
        )
    }

    #[inline]
    fn get(&self, row: usize, column: usize) -> Option<&T> {
        Map::get(self, row, column)
    }

    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        &self.data[row + M * column]
    }
}

/// A mutable fixed-size, zero-copy view over an external column-major buffer.
///
/// `MapMut` is the allocation-free way to let an algorithm update a caller's
/// buffer. Use [`MapMut::as_map`] to temporarily pass an immutable view while
/// retaining ownership of the mutable mapping.
///
/// # Example
///
/// ```
/// use stack_algebra::MapMut;
///
/// let mut storage = [1_i32, 3, 2, 4];
/// let mut mapped = MapMut::<2, 2, _>::from_slice(&mut storage).unwrap();
/// mapped[(1, 1)] = 40;
/// assert_eq!(mapped.as_map()[(1, 1)], 40);
/// drop(mapped);
/// assert_eq!(storage, [1, 3, 2, 40]);
/// ```
pub struct MapMut<'a, const M: usize, const N: usize, T> {
    data: &'a mut [T],
}

impl<'a, const M: usize, const N: usize, T> MapMut<'a, M, N, T> {
    /// Maps the first `M * N` elements of `data`.
    ///
    /// Returns [`ViewError::BufferTooShort`] when the source is too short and
    /// [`ViewError::SizeOverflow`] when `M * N` cannot fit in `usize`.
    #[inline]
    pub fn from_slice(data: &'a mut [T]) -> Result<Self, ViewError> {
        let required = M.checked_mul(N).ok_or(ViewError::SizeOverflow)?;
        let available = data.len();
        let data = data.get_mut(..required).ok_or(ViewError::BufferTooShort {
            required,
            available,
        })?;
        Ok(Self { data })
    }

    /// Returns the mapped column-major storage.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Returns the mapped column-major storage mutably.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// Reborrows the mutable mapping as an immutable mapping.
    #[inline]
    pub fn as_map(&self) -> Map<'_, M, N, T> {
        Map { data: self.data }
    }

    /// Returns the element at `(row, column)`, or `None` when out of bounds.
    #[inline]
    pub fn get(&self, row: usize, column: usize) -> Option<&T> {
        if row < M && column < N {
            Some(&self.data[row + M * column])
        } else {
            None
        }
    }

    /// Returns the mutable element at `(row, column)`, or `None` when out of
    /// bounds.
    #[inline]
    pub fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T> {
        if row < M && column < N {
            Some(&mut self.data[row + M * column])
        } else {
            None
        }
    }

    /// Borrows a constant coordinate without a runtime bounds check.
    #[inline]
    pub fn at<const ROW: usize, const COL: usize>(&self) -> &T {
        const { assert!(ROW < M && COL < N, "coordinate is outside the map") };
        // SAFETY: The constructor proves a representable M * N elements exist;
        // the const coordinates select one of them through the shared borrow.
        unsafe { self.data.get_unchecked(ROW + M * COL) }
    }

    /// Mutably borrows a constant coordinate without a runtime bounds check.
    ///
    /// ```compile_fail
    /// use stack_algebra::MapMut;
    /// let mut storage = [1, 2, 3, 4];
    /// let mut mapped = MapMut::<2, 2, _>::from_slice(&mut storage).unwrap();
    /// let _ = mapped.at_mut::<2, 0>();
    /// ```
    #[inline]
    pub fn at_mut<const ROW: usize, const COL: usize>(&mut self) -> &mut T {
        const { assert!(ROW < M && COL < N, "coordinate is outside the map") };
        // SAFETY: Construction and const bounds prove this element exists.
        // The mutable borrow of self prevents any simultaneous aliased access.
        unsafe { self.data.get_unchecked_mut(ROW + M * COL) }
    }

    /// Copies the mapped data into an owning matrix.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<M, N, T>
    where
        T: Copy,
    {
        self.as_map().to_matrix()
    }
}

impl<const M: usize, const N: usize, T> Index<usize> for MapMut<'_, M, N, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<const M: usize, const N: usize, T> IndexMut<usize> for MapMut<'_, M, N, T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl<const M: usize, const N: usize, T> Index<(usize, usize)> for MapMut<'_, M, N, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("mapped matrix index is out of bounds")
    }
}

impl<const M: usize, const N: usize, T> IndexMut<(usize, usize)> for MapMut<'_, M, N, T> {
    #[inline]
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        self.get_mut(index.0, index.1)
            .expect("mapped matrix index is out of bounds")
    }
}

impl<const M: usize, const N: usize, T> MatrixRead<M, N, T> for MapMut<'_, M, N, T> {
    #[inline]
    fn as_contiguous_matrix(&self) -> Option<&Matrix<M, N, T>> {
        Some(
            crate::ops::column_major_matrix_ref(self.as_slice())
                .expect("MapMut storage always matches its compile-time matrix shape"),
        )
    }

    #[inline]
    fn get(&self, row: usize, column: usize) -> Option<&T> {
        MapMut::get(self, row, column)
    }

    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        &self.data[row + M * column]
    }
}

impl<const M: usize, const N: usize, T> MatrixWrite<M, N, T> for MapMut<'_, M, N, T> {
    #[inline]
    fn has_nonoverlapping_elements(&self) -> bool {
        true
    }

    #[inline]
    fn as_contiguous_matrix_mut(&mut self) -> Option<&mut Matrix<M, N, T>> {
        Some(
            crate::ops::column_major_matrix_mut(self.as_mut_slice())
                .expect("MapMut storage always matches its compile-time matrix shape"),
        )
    }

    #[inline]
    fn left_mul_in_place(&mut self, lhs: &impl MatrixRead<M, M, T>)
    where
        T: MatrixScalar,
    {
        self.as_contiguous_matrix_mut()
            .expect("MapMut always has contiguous storage")
            .left_mul_in_place(lhs);
    }

    #[inline]
    fn right_mul_in_place(&mut self, rhs: &impl MatrixRead<N, N, T>)
    where
        T: MatrixScalar,
    {
        self.as_contiguous_matrix_mut()
            .expect("MapMut always has contiguous storage")
            .right_mul_in_place(rhs);
    }

    #[inline]
    fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T> {
        MapMut::get_mut(self, row, column)
    }
}

/// A fixed-size, zero-copy view with runtime inner and outer strides.
///
/// `inner_stride` advances one row and `outer_stride` advances one column.
/// Strides are measured in elements, not bytes. This supports row-major
/// buffers (`inner_stride = columns`, `outer_stride = 1`) as well as padded
/// sensor/DMA buffers. Construction validates the last accessed element before
/// borrowing the slice.
///
/// # Example
///
/// ```
/// use stack_algebra::{matrix, StridedMap};
///
/// let padded = [1_i32, 2, 99, 3, 4, 5, 88, 6];
/// let view = StridedMap::<2, 3, _>::from_slice(&padded, 4, 1).unwrap();
/// assert_eq!(view.to_matrix(), matrix![1, 2, 99; 4, 5, 88]);
/// ```
pub struct StridedMap<'a, const M: usize, const N: usize, T> {
    data: &'a [T],
    inner_stride: usize,
    outer_stride: usize,
}

impl<'a, const M: usize, const N: usize, T> StridedMap<'a, M, N, T> {
    /// Maps a strided buffer.
    ///
    /// Returns a [`ViewError`] when a stride is invalid, its address calculation
    /// overflows, or the source buffer is too short.
    #[inline]
    pub fn from_slice(
        data: &'a [T],
        inner_stride: usize,
        outer_stride: usize,
    ) -> Result<Self, ViewError> {
        let required = last_strided_index::<M, N>(inner_stride, outer_stride)?;
        let available = data.len();
        let data = data.get(..required).ok_or(ViewError::BufferTooShort {
            required,
            available,
        })?;
        Ok(Self {
            data,
            inner_stride,
            outer_stride,
        })
    }

    /// Returns the mapped storage, including any padding between elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Returns the row stride.
    #[inline]
    pub fn inner_stride(&self) -> usize {
        self.inner_stride
    }

    /// Returns the column stride.
    #[inline]
    pub fn outer_stride(&self) -> usize {
        self.outer_stride
    }

    /// Returns the element at `(row, column)`, or `None` when out of bounds.
    #[inline]
    pub fn get(&self, row: usize, column: usize) -> Option<&T> {
        if row < M && column < N {
            Some(&self.data[row * self.inner_stride + column * self.outer_stride])
        } else {
            None
        }
    }

    /// Borrows a constant coordinate without repeating the constructor's bounds check.
    ///
    /// ```compile_fail
    /// use stack_algebra::StridedMap;
    /// let storage = [1, 2, 3, 4];
    /// let mapped = StridedMap::<2, 2, _>::from_slice(&storage, 2, 1).unwrap();
    /// let _ = mapped.at::<2, 0>();
    /// ```
    #[inline]
    pub fn at<const ROW: usize, const COL: usize>(&self) -> &T {
        const { assert!(ROW < M && COL < N, "coordinate is outside the strided map") };
        // SAFETY: The constructor checks the largest reachable offset and its
        // arithmetic for overflow. With nonnegative strides, these const local
        // coordinates cannot exceed that offset. The slice borrow stays valid.
        unsafe {
            self.data
                .get_unchecked(ROW * self.inner_stride + COL * self.outer_stride)
        }
    }

    /// Copies the mapped data into an owning matrix.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<M, N, T>
    where
        T: Copy,
    {
        Matrix::from_fn(|row, column| {
            *self
                .get(row, column)
                .expect("strided map index is in bounds")
        })
    }
}

impl<const M: usize, const N: usize, T> Index<(usize, usize)> for StridedMap<'_, M, N, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("strided map index is out of bounds")
    }
}

impl<const M: usize, const N: usize, T> MatrixRead<M, N, T> for StridedMap<'_, M, N, T> {
    #[inline]
    fn as_contiguous_matrix(&self) -> Option<&Matrix<M, N, T>> {
        crate::ops::strided_column_major_matrix_ref(self)
    }

    #[inline]
    fn get(&self, row: usize, column: usize) -> Option<&T> {
        StridedMap::get(self, row, column)
    }

    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        &self.data[row * self.inner_stride + column * self.outer_stride]
    }
}

/// A mutable fixed-size, zero-copy view with runtime inner and outer strides.
///
/// This is the mutable counterpart to [`StridedMap`]. It is useful for
/// writing a fixed-size result directly into a padded or interleaved buffer;
/// no temporary matrix is needed.
///
/// # Example
///
/// ```
/// use stack_algebra::StridedMapMut;
///
/// let mut padded = [0_i32; 8];
/// let mut view = StridedMapMut::<2, 3, _>::from_slice(&mut padded, 4, 1).unwrap();
/// view[(1, 2)] = 7;
/// drop(view);
/// assert_eq!(padded[6], 7);
/// ```
pub struct StridedMapMut<'a, const M: usize, const N: usize, T> {
    data: &'a mut [T],
    inner_stride: usize,
    outer_stride: usize,
}

impl<'a, const M: usize, const N: usize, T> StridedMapMut<'a, M, N, T> {
    /// Maps a strided buffer.
    ///
    /// Returns a [`ViewError`] when a stride is invalid, its address calculation
    /// overflows, or the source buffer is too short.
    #[inline]
    pub fn from_slice(
        data: &'a mut [T],
        inner_stride: usize,
        outer_stride: usize,
    ) -> Result<Self, ViewError> {
        let required = last_strided_index::<M, N>(inner_stride, outer_stride)?;
        let available = data.len();
        let data = data.get_mut(..required).ok_or(ViewError::BufferTooShort {
            required,
            available,
        })?;
        Ok(Self {
            data,
            inner_stride,
            outer_stride,
        })
    }

    /// Returns the mapped storage, including any padding between elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Returns the mapped storage mutably.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// Reborrows the mutable mapping as an immutable mapping.
    #[inline]
    pub fn as_map(&self) -> StridedMap<'_, M, N, T> {
        StridedMap {
            data: self.data,
            inner_stride: self.inner_stride,
            outer_stride: self.outer_stride,
        }
    }

    /// Returns the row stride.
    #[inline]
    pub fn inner_stride(&self) -> usize {
        self.inner_stride
    }

    /// Returns the column stride.
    #[inline]
    pub fn outer_stride(&self) -> usize {
        self.outer_stride
    }

    /// Returns the element at `(row, column)`, or `None` when out of bounds.
    #[inline]
    pub fn get(&self, row: usize, column: usize) -> Option<&T> {
        if row < M && column < N {
            Some(&self.data[row * self.inner_stride + column * self.outer_stride])
        } else {
            None
        }
    }

    /// Returns the mutable element at `(row, column)`, or `None` when out of
    /// bounds.
    #[inline]
    pub fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T> {
        if row < M && column < N {
            Some(&mut self.data[row * self.inner_stride + column * self.outer_stride])
        } else {
            None
        }
    }

    /// Borrows a constant coordinate without a runtime bounds check.
    #[inline]
    pub fn at<const ROW: usize, const COL: usize>(&self) -> &T {
        const { assert!(ROW < M && COL < N, "coordinate is outside the strided map") };
        // SAFETY: Construction validates the maximal offset and overflow; the
        // const local bounds select an initialized element within that range.
        unsafe {
            self.data
                .get_unchecked(ROW * self.inner_stride + COL * self.outer_stride)
        }
    }

    /// Mutably borrows a constant coordinate without a runtime bounds check.
    ///
    /// ```compile_fail
    /// use stack_algebra::StridedMapMut;
    /// let mut storage = [1, 2, 3, 4];
    /// let mut mapped = StridedMapMut::<2, 2, _>::from_slice(&mut storage, 2, 1).unwrap();
    /// let _ = mapped.at_mut::<0, 2>();
    /// ```
    #[inline]
    pub fn at_mut<const ROW: usize, const COL: usize>(&mut self) -> &mut T {
        const { assert!(ROW < M && COL < N, "coordinate is outside the strided map") };
        // SAFETY: The constructor's maximal-offset proof covers this const
        // coordinate. Even if two logical coordinates share an offset, &mut
        // self allows only one element borrow at a time and prevents aliasing.
        unsafe {
            self.data
                .get_unchecked_mut(ROW * self.inner_stride + COL * self.outer_stride)
        }
    }

    /// Copies the mapped data into an owning matrix.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<M, N, T>
    where
        T: Copy,
    {
        self.as_map().to_matrix()
    }
}

impl<const M: usize, const N: usize, T> Index<(usize, usize)> for StridedMapMut<'_, M, N, T> {
    type Output = T;

    #[inline]
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("strided map index is out of bounds")
    }
}

impl<const M: usize, const N: usize, T> IndexMut<(usize, usize)> for StridedMapMut<'_, M, N, T> {
    #[inline]
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        self.get_mut(index.0, index.1)
            .expect("strided map index is out of bounds")
    }
}

impl<const M: usize, const N: usize, T> MatrixRead<M, N, T> for StridedMapMut<'_, M, N, T> {
    #[inline]
    fn as_contiguous_matrix(&self) -> Option<&Matrix<M, N, T>> {
        if M > 1 && self.inner_stride != 1 {
            return None;
        }
        if N > 1 && self.outer_stride != M {
            return None;
        }
        crate::ops::column_major_matrix_ref(self.as_slice())
    }

    #[inline]
    fn get(&self, row: usize, column: usize) -> Option<&T> {
        StridedMapMut::get(self, row, column)
    }

    #[inline]
    fn get_in_bounds(&self, row: usize, column: usize) -> &T {
        &self.data[row * self.inner_stride + column * self.outer_stride]
    }
}

impl<const M: usize, const N: usize, T> MatrixWrite<M, N, T> for StridedMapMut<'_, M, N, T> {
    #[inline]
    fn has_nonoverlapping_elements(&self) -> bool {
        if M <= 1 || N <= 1 {
            return true;
        }
        // Both strides are positive for a nonempty mapping. Two coordinates
        // coincide exactly when their row/column differences are multiples of
        // outer_stride/gcd and inner_stride/gcd, respectively.
        let mut gcd = self.inner_stride;
        let mut remainder = self.outer_stride;
        while remainder != 0 {
            (gcd, remainder) = (remainder, gcd % remainder);
        }
        self.outer_stride / gcd >= M || self.inner_stride / gcd >= N
    }

    #[inline]
    fn as_contiguous_matrix_mut(&mut self) -> Option<&mut Matrix<M, N, T>> {
        if M > 1 && self.inner_stride != 1 {
            return None;
        }
        if N > 1 && self.outer_stride != M {
            return None;
        }
        crate::ops::column_major_matrix_mut(self.as_mut_slice())
    }

    #[inline]
    fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut T> {
        StridedMapMut::get_mut(self, row, column)
    }
}

#[inline]
fn last_strided_index<const M: usize, const N: usize>(
    inner_stride: usize,
    outer_stride: usize,
) -> Result<usize, ViewError> {
    if M == 0 || N == 0 {
        return Ok(0);
    }
    if inner_stride == 0 {
        return Err(ViewError::ZeroStride {
            axis: StrideAxis::Inner,
        });
    }
    if outer_stride == 0 {
        return Err(ViewError::ZeroStride {
            axis: StrideAxis::Outer,
        });
    }
    let row_offset = (M - 1)
        .checked_mul(inner_stride)
        .ok_or(ViewError::SizeOverflow)?;
    let column_offset = (N - 1)
        .checked_mul(outer_stride)
        .ok_or(ViewError::SizeOverflow)?;
    row_offset
        .checked_add(column_offset)
        .and_then(|offset| offset.checked_add(1))
        .ok_or(ViewError::SizeOverflow)
}

////////////////////////////////////////////////////////////////////////////////
// Row
////////////////////////////////////////////////////////////////////////////////

/// A row in a [`Matrix`][crate::Matrix].
///
/// Rows are strided because the matrix is column-major. They dereference to a
/// [`Stride`](stride::Stride), so ordinary slice-style `get`, `iter`, and
/// indexing operations remain available without copying.
///
/// # Example
///
/// ```
/// use stack_algebra::matrix;
///
/// let matrix = matrix![1, 2, 3; 4, 5, 6];
/// assert_eq!(matrix.row(1).get(0..2).unwrap(), &[4, 5]);
/// ```
#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Row<const M: usize, const N: usize, T> {
    data: Stride<T, M>,
}

impl<T, const M: usize, const N: usize> Row<M, N, T> {
    // Only Matrix's validated row constructors call these helpers. The slice
    // is the complete column-major suffix beginning at the chosen row, so all
    // N values at stride M are present. Empty rows use an empty suffix.
    pub(crate) fn new(data: &[T]) -> &Self {
        // SAFETY: `Row` and `Stride` are both repr(transparent)
        unsafe { &*(data as *const [T] as *const Self) }
    }

    pub(crate) fn new_mut(data: &mut [T]) -> &mut Self {
        // SAFETY: `Row` and `Stride` are both repr(transparent)
        unsafe { &mut *(data as *mut [T] as *mut Self) }
    }

    /// Borrows a column of this row with compile-time bounds checking.
    ///
    /// ```
    /// use stack_algebra::mat;
    /// let matrix = mat![1, 2, 3; 4, 5, 6];
    /// assert_eq!(*matrix.row_at::<1>().at::<2>(), 6);
    /// ```
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let matrix = Matrix::<2, 3>::zeros();
    /// let _ = matrix.row_at::<1>().at::<3>();
    /// ```
    #[inline]
    pub fn at<const COL: usize>(&self) -> &T {
        const { assert!(COL < N, "column is outside the row") };
        // SAFETY: The private constructors preserve the complete N-element
        // row at stride M. COL < N therefore selects initialized backing
        // storage with a representable offset, retaining the shared borrow.
        unsafe { self.data.get_unchecked(COL) }
    }

    /// Mutably borrows a column of this row without a runtime bounds check.
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let mut matrix = Matrix::<2, 0>::zeros();
    /// let _ = matrix.row_mut_at::<1>().at_mut::<0>();
    /// ```
    #[inline]
    pub fn at_mut<const COL: usize>(&mut self) -> &mut T {
        const { assert!(COL < N, "column is outside the row") };
        // SAFETY: The complete row and const local bounds prove this element
        // exists. The mutable row borrow prevents simultaneous aliased access.
        unsafe { self.data.get_unchecked_mut(COL) }
    }
}

impl<T, const M: usize, const N: usize> Deref for Row<M, N, T> {
    type Target = Stride<T, M>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T, const M: usize, const N: usize> DerefMut for Row<M, N, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<T, U, const M: usize, const N: usize, const S: usize> PartialEq<Stride<U, S>> for Row<M, N, T>
where
    T: PartialEq<U>,
{
    fn eq(&self, other: &Stride<U, S>) -> bool {
        self.data.eq(other)
    }
}

impl<T, U, const M: usize, const N: usize> PartialEq<[U]> for Row<M, N, T>
where
    T: PartialEq<U>,
{
    fn eq(&self, other: &[U]) -> bool {
        self.data.eq(other)
    }
}

impl<T, U, const M: usize, const N: usize, const P: usize> PartialEq<[U; P]> for Row<M, N, T>
where
    T: PartialEq<U>,
{
    fn eq(&self, other: &[U; P]) -> bool {
        self.data.eq(other)
    }
}

////////////////////////////////////////////////////////////////////////////////
// Column
////////////////////////////////////////////////////////////////////////////////

/// A column in a [`Matrix`][crate::Matrix].
///
/// Columns are contiguous in the column-major representation. A column view
/// dereferences to a [`Stride`](stride::Stride) with unit stride.
///
/// # Example
///
/// ```
/// use stack_algebra::matrix;
///
/// let matrix = matrix![1, 2, 3; 4, 5, 6];
/// assert_eq!(matrix.column(1).get(0..2).unwrap(), &[2, 5]);
/// ```
#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Column<const M: usize, const N: usize, T> {
    data: Stride<T, 1>,
}

impl<T, const M: usize, const N: usize> Column<M, N, T> {
    // Only Matrix's validated column constructors call these helpers; each
    // slice contains the complete initialized [T; M] column.
    pub(crate) fn new(data: &[T]) -> &Self {
        // SAFETY: `Column` and `Stride` are both repr(transparent)
        unsafe { &*(data as *const [T] as *const Self) }
    }

    pub(crate) fn new_mut(data: &mut [T]) -> &mut Self {
        // SAFETY: `Column` and `Stride` are both repr(transparent)
        unsafe { &mut *(data as *mut [T] as *mut Self) }
    }

    /// Borrows a row of this column with compile-time bounds checking.
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let matrix = Matrix::<2, 3>::zeros();
    /// let _ = matrix.column_at::<1>().at::<2>();
    /// ```
    #[inline]
    pub fn at<const ROW: usize>(&self) -> &T {
        const { assert!(ROW < M, "row is outside the column") };
        // SAFETY: Private construction preserves the complete M-element
        // column at unit stride. The const bounds select an existing element.
        unsafe { self.data.get_unchecked(ROW) }
    }

    /// Mutably borrows a row of this column without a runtime bounds check.
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let mut matrix = Matrix::<0, 3>::zeros();
    /// let _ = matrix.column_mut_at::<1>().at_mut::<0>();
    /// ```
    #[inline]
    pub fn at_mut<const ROW: usize>(&mut self) -> &mut T {
        const { assert!(ROW < M, "row is outside the column") };
        // SAFETY: The complete column and const local bounds prove this
        // element exists. The exclusive column borrow covers the reference.
        unsafe { self.data.get_unchecked_mut(ROW) }
    }
}

impl<T, const M: usize, const N: usize> Deref for Column<M, N, T> {
    type Target = Stride<T, 1>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T, const M: usize, const N: usize> DerefMut for Column<M, N, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<T, U, const M: usize, const N: usize, const S: usize> PartialEq<Stride<U, S>>
    for Column<M, N, T>
where
    T: PartialEq<U>,
{
    fn eq(&self, other: &Stride<U, S>) -> bool {
        self.data.eq(other)
    }
}

impl<T, U, const M: usize, const N: usize> PartialEq<[U]> for Column<M, N, T>
where
    T: PartialEq<U>,
{
    fn eq(&self, other: &[U]) -> bool {
        self.data.eq(other)
    }
}

impl<T, U, const M: usize, const N: usize, const P: usize> PartialEq<[U; P]> for Column<M, N, T>
where
    T: PartialEq<U>,
{
    fn eq(&self, other: &[U; P]) -> bool {
        self.data.eq(other)
    }
}

////////////////////////////////////////////////////////////////////////////////
// General
////////////////////////////////////////////////////////////////////////////////

impl<T, const M: usize, const N: usize> Row<M, N, T> {
    /// Returns the dot product with a column of matching length.
    ///
    /// The row and column are borrowed views, so this operation does not copy
    /// either operand. The column's row count must equal this row's length.
    #[inline]
    pub fn dot<const P: usize>(&self, other: &Column<N, P, T>) -> T
    where
        T: Copy + Mul<Output = T> + Sum,
    {
        (0..N).map(|i| self[i] * other[i]).sum()
    }

    /// Computes a dot product over a selected range of entries.
    ///
    /// Indices outside `0..N` are ignored by the iterator; an empty range
    /// returns the additive identity supplied by `Sum`.
    #[inline]
    pub fn dot_partial<const P: usize>(
        &self,
        other: &Column<N, P, T>,
        range: core::ops::Range<usize>,
    ) -> T
    where
        T: Copy + Mul<Output = T> + Sum,
    {
        (0..N)
            .skip(range.start)
            .take(range.count())
            .map(|i| self[i] * other[i])
            .sum()
    }
}

#[test]
fn iter() {
    use super::*;
    let m = matrix![
        1.0, 2.0, 3.0, 4.0;
        5.0, 6.0, 7.0, 8.0;
    ];
    let mut r = m.row(1).get(1..3).unwrap().iter();
    assert_eq!(r.next(), Some(&6.0));
    assert_eq!(r.next(), Some(&7.0));
    assert_eq!(r.next(), None);

    let mut c = m.column(2).get(0..2).unwrap().iter();
    assert_eq!(c.next(), Some(&3.0));
    assert_eq!(c.next(), Some(&7.0));
    assert_eq!(c.next(), None);
}

#[test]
fn dot_partial() {
    use super::*;
    let m = matrix![
         1.0,  2.0,  3.0,  4.0;
         5.0,  6.0,  7.0,  8.0;
         9.0, 10.0, 12.0, 13.0;
        14.0, 15.0, 16.0, 17.0;
    ];
    let d = m.row(1).dot_partial(m.column(2), 1..3);
    assert_eq!(d, 126.0);
}

#[test]
fn block_views_read_and_write_column_major_storage() {
    use super::*;
    let mut matrix = matrix![
        1, 2, 3, 4;
        5, 6, 7, 8;
        9, 10, 11, 12;
    ];
    let block = matrix.block::<2, 2>(1, 1).expect("block is in bounds");
    assert_eq!(
        block.to_matrix(),
        Matrix::<2, 2, i32>::from_rows([[6, 7], [10, 11]])
    );
    assert!(matrix.block::<2, 2>(2, 3).is_none());

    let mut block = matrix.block_mut::<2, 2>(1, 1).expect("block is in bounds");
    block[(0, 1)] = 70;
    *block.get_mut(1, 0).expect("block index is in bounds") = 100;
    assert_eq!(matrix[(1, 2)], 70);
    assert_eq!(matrix[(2, 1)], 100);
}

#[test]
fn map_views_read_and_write_external_column_major_storage() {
    use super::*;
    let mut storage = [1, 4, 2, 5, 3, 6, 99];
    let mapped = Map::<2, 3, _>::from_slice(&storage).expect("storage is large enough");
    assert_eq!(mapped[(0, 0)], 1);
    assert_eq!(mapped[(1, 2)], 6);
    assert_eq!(
        mapped.to_matrix(),
        Matrix::<2, 3, i32>::from_rows([[1, 2, 3], [4, 5, 6]])
    );
    assert!(matches!(
        Map::<3, 3, _>::from_slice(&storage),
        Err(ViewError::BufferTooShort {
            required: 9,
            available: 7,
        })
    ));

    let mut mapped = MapMut::<2, 3, _>::from_slice(&mut storage).expect("storage is large enough");
    mapped[(1, 1)] = 50;
    *mapped.get_mut(0, 2).expect("mapped index is in bounds") = 30;
    assert_eq!(mapped.as_map().to_matrix(), matrix![1, 2, 30; 4, 50, 6]);
    assert_eq!(storage, [1, 4, 2, 50, 30, 6, 99]);
}

#[test]
fn map_dimensions_reject_multiplication_overflow() {
    let storage: [u8; 0] = [];
    assert!(matches!(
        Map::<{ usize::MAX }, 2, _>::from_slice(&storage),
        Err(ViewError::SizeOverflow)
    ));

    let mut storage: [u8; 0] = [];
    assert!(matches!(
        MapMut::<{ usize::MAX }, 2, _>::from_slice(&mut storage),
        Err(ViewError::SizeOverflow)
    ));
}

#[test]
fn strided_map_views_handle_padding_and_row_major_storage() {
    use super::*;
    let mut storage = [1, 2, 3, 99, 4, 5, 6, 88];
    let mapped = StridedMap::<2, 3, _>::from_slice(&storage, 4, 1)
        .expect("row-major padded storage is large enough");
    assert_eq!(mapped[(0, 0)], 1);
    assert_eq!(mapped[(0, 2)], 3);
    assert_eq!(mapped[(1, 0)], 4);
    assert_eq!(mapped.to_matrix(), matrix![1, 2, 3; 4, 5, 6]);
    assert_eq!(mapped.inner_stride(), 4);
    assert_eq!(mapped.outer_stride(), 1);
    assert!(matches!(
        StridedMap::<2, 3, _>::from_slice(&storage[..5], 4, 1),
        Err(ViewError::BufferTooShort {
            required: 7,
            available: 5,
        })
    ));

    let mut mapped = StridedMapMut::<2, 3, _>::from_slice(&mut storage, 4, 1)
        .expect("row-major padded storage is large enough");
    mapped[(1, 2)] = 60;
    assert_eq!(storage, [1, 2, 3, 99, 4, 5, 60, 88]);
}

#[test]
fn strided_map_reports_invalid_strides_and_offset_overflow() {
    let storage = [0_u8; 4];
    assert!(matches!(
        StridedMap::<2, 1, _>::from_slice(&storage, 0, 1),
        Err(ViewError::ZeroStride {
            axis: StrideAxis::Inner,
        })
    ));
    assert!(matches!(
        StridedMap::<1, 2, _>::from_slice(&storage, 1, 0),
        Err(ViewError::ZeroStride {
            axis: StrideAxis::Outer,
        })
    ));
    assert!(matches!(
        StridedMap::<2, 2, _>::from_slice(&storage, usize::MAX, 1),
        Err(ViewError::SizeOverflow)
    ));
}

#[test]
fn matrix_read_and_write_traits_cover_views() {
    use super::*;
    let matrix = matrix![1, 2, 3; 4, 5, 6];
    let block = matrix.block::<2, 2>(0, 1).expect("block is in bounds");
    let copied = Matrix::<2, 2, i32>::from_view(&block);
    assert_eq!(copied, matrix![2, 3; 5, 6]);

    let mut storage = [7, 9, 8, 10];
    let mut mapped = MapMut::<2, 2, _>::from_slice(&mut storage).unwrap();
    let view: &dyn MatrixRead<2, 2, i32> = &mapped;
    assert_eq!(view.get(1, 0), Some(&9));
    *<MapMut<'_, 2, 2, i32> as MatrixWrite<2, 2, i32>>::get_mut(&mut mapped, 0, 1).unwrap() = 12;
    assert_eq!(mapped.to_matrix(), matrix![7, 12; 9, 10]);
}
