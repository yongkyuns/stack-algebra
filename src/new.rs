//! Constructors and literal macros for fixed-size matrices.
//!
//! Matrices store columns in column-major order, but [`Matrix::from_rows`]
//! accepts the more familiar row-major notation. The `mat!` and `vector!`
//! macros are usually the most readable choice in application code; use
//! `from_fn` when values come from an index-based formula.
//!
//! # Example
//!
//! ```
//! use stack_algebra::{diag, eye, matrix, vector, Matrix};
//!
//! let a = matrix![1_i32, 2; 3, 4];
//! let b = Matrix::<2, 2, i32>::from_fn(|row, column| (row + column) as i32);
//! let unit = eye!(3, f32);
//! let diagonal = diag!(1.0_f32, 2.0, 3.0);
//! let point = vector![1.0_f32; 2.0; 3.0];
//! assert_eq!(a[(1, 0)], 3);
//! assert_eq!(b[(1, 1)], 2);
//! assert_eq!(unit[(2, 2)], 1.0);
//! assert_eq!(diagonal[(1, 1)], 2.0);
//! assert_eq!(point[2], 3.0);
//! ```

use crate::num::{One, Zero};
use crate::Matrix;

use core::mem;
use core::mem::MaybeUninit;
use core::ptr;

impl<const M: usize, const N: usize, T: Default> Default for Matrix<M, N, T> {
    /// Initializes each element with `T::default()`; numeric matrices are zero-filled.
    #[inline]
    fn default() -> Self {
        Self::from_fn(|_, _| T::default())
    }
}

////////////////////////////////////////////////////////////////////////////////
// Matrix<M,N,T> methods
////////////////////////////////////////////////////////////////////////////////
impl<const M: usize, const N: usize, T> Matrix<M, N, T> {
    /// Transforms each element without changing the compile-time dimensions.
    #[inline]
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Matrix<M, N, U> {
        Matrix::from_columns(self.data.map(|column| column.map(&mut f)))
    }

    /// Copies the elements into row-major interchange storage.
    #[inline]
    pub fn to_rows(&self) -> [[T; N]; M]
    where
        T: Copy,
    {
        core::array::from_fn(|row| core::array::from_fn(|column| self[(row, column)]))
    }

    /// Creates a new matrix from its columns in column-major order.
    ///
    /// The outer array has `N` columns and each inner array has `M` rows. For
    /// row-major input, prefer [`Matrix::from_rows`] or [`matrix!`](crate::matrix!).
    #[inline]
    pub const fn from_columns(data: [[T; M]; N]) -> Self {
        Self { data }
    }

    /// Creates a new matrix by evaluating `f` for each `(row, column)` pair.
    ///
    /// The closure is called exactly `M * N` times and the result is fully
    /// initialized without an intermediate heap allocation. If `f` panics,
    /// every value produced by earlier calls is dropped before unwinding.
    #[inline]
    pub fn from_fn(mut f: impl FnMut(usize, usize) -> T) -> Self {
        Self::from_columns(core::array::from_fn(|column| {
            core::array::from_fn(|row| f(row, column))
        }))
    }

    /// Creates a new matrix from rows in row-major order.
    ///
    /// This is often the clearest constructor for hand-written constants.
    #[inline]
    pub fn from_rows(data: [[T; N]; M]) -> Self
    where
        T: Copy,
    {
        Self::from_fn(|row, column| data[row][column])
    }

    /// Creates a new matrix from an array of arrays in column-major order.
    #[doc(hidden)]
    #[inline]
    pub const fn from_column_major_order(data: [[T; M]; N]) -> Self {
        Self::from_columns(data)
    }
}

impl<const M: usize, T> Matrix<M, 1, T> {
    /// Creates a column vector from a fixed-size array without rearranging it.
    #[inline]
    pub const fn from_array(values: [T; M]) -> Self {
        Self::from_columns([values])
    }

    /// Borrows the vector's fixed-size backing array without copying.
    #[inline]
    pub const fn as_array(&self) -> &[T; M] {
        &self.data[0]
    }

    /// Exclusively borrows the vector's fixed-size backing array.
    #[inline]
    pub fn as_array_mut(&mut self) -> &mut [T; M] {
        &mut self.data[0]
    }

    /// Returns the backing array without copying or rearranging elements.
    #[inline]
    pub fn into_array(self) -> [T; M] {
        let [values] = self.data;
        values
    }
}

impl<const M: usize, T> From<[T; M]> for Matrix<M, 1, T> {
    #[inline]
    fn from(values: [T; M]) -> Self {
        Self::from_array(values)
    }
}

impl<const M: usize, const N: usize, T> Matrix<M, N, T>
where
    T: Zero + Copy,
{
    /// Creates a matrix filled with zeros.
    #[inline]
    pub fn zeros() -> Self {
        Self::from_columns([[T::zero(); M]; N])
    }

    /// Initializes zero-valued matrix storage directly in caller-owned memory.
    ///
    /// This is useful for heap-allocated fixed-capacity workspaces because it avoids constructing
    /// the full matrix as an intermediate return value.
    pub fn zeros_into(output: &mut MaybeUninit<Self>) {
        // SAFETY: the matrix data is the only field and is initialized exactly once.
        unsafe {
            let data = ptr::addr_of_mut!((*output.as_mut_ptr()).data).cast::<T>();
            for index in 0..(M * N) {
                data.add(index).write(T::zero());
            }
        }
    }
}

impl<const M: usize, const N: usize, T> Matrix<M, N, T>
where
    T: One + Copy,
{
    /// Creates a matrix filled with ones.
    #[inline]
    pub fn ones() -> Self {
        Self::from_columns([[T::one(); M]; N])
    }
}

impl<const D: usize, T> Matrix<D, D, T>
where
    T: Zero + One + Copy,
{
    /// Creates a square identity matrix.
    #[inline]
    pub fn eye() -> Self {
        let mut m = Self::from_columns([[T::zero(); D]; D]);
        for i in 0..D {
            m[(i, i)] = T::one();
        }
        m
    }
}

impl<const D: usize, T> Matrix<D, D, T>
where
    T: Zero + Copy,
{
    /// Creates a square matrix from its diagonal, with zeros elsewhere.
    ///
    /// The array length determines both dimensions. Storage is inline, including
    /// for an empty diagonal. For literal values, see [`diag!`](crate::diag!).
    ///
    /// ```
    /// use stack_algebra::Matrix;
    /// let covariance = Matrix::from_diagonal([0.1_f64, 0.2, 0.3]);
    /// assert_eq!(covariance[(1, 1)], 0.2);
    /// assert_eq!(covariance[(0, 1)], 0.0);
    /// ```
    #[inline]
    pub fn from_diagonal(diagonal: [T; D]) -> Self {
        let mut matrix = Self::zeros();
        for (index, value) in diagonal.into_iter().enumerate() {
            matrix[(index, index)] = value;
        }
        matrix
    }
}

/// Creates a matrix from row-major literal syntax.
///
/// A semicolon separates rows; commas separate values within each row. The
/// dimensions and scalar type are inferred from the entries and surrounding
/// code. A `Scalar =>` prefix selects the scalar type without spelling out the
/// dimensions or casting values. Without a type constraint, Rust defaults
/// floating-point literals to `f64` and integer literals to `i32`.
///
/// Entries are evaluated once each, in column-major storage order. The macro
/// supports non-`Copy` entries and can be used in constants and statics.
///
/// ```
/// use stack_algebra::{matrix, Matrix};
/// let m: Matrix<2, 3, i32> = matrix![1, 2, 3; 4, 5, 6];
/// let single = matrix![f32 => 1.0, 2.0; 3.0, 4.0];
/// assert_eq!(m[(1, 2)], 6);
/// assert_eq!(single[(1, 0)], 3.0_f32);
/// ```
#[macro_export]
macro_rules! matrix {
    ($ty:ty => $($($value:expr),+);+ $(;)?) => {{
        // Check row lengths without evaluating entries. The column-major
        // literal generator would otherwise discard extra entries in later rows.
        let _ = [$([$({ let _ = ::core::stringify!($value); }),+]),+];
        let data = $crate::proc_macro::matrix!($($($value),+);+);
        let _: &[$ty] = data.as_flattened();
        $crate::Matrix::from_columns(data)
    }};
    ($($($value:expr),+);+ $(;)?) => {
        $crate::matrix!(_ => $($($value),+);+)
    };
    ($ty:ty =>) => {{
        let data = [];
        let _: &[$ty] = data.as_flattened();
        $crate::Matrix::from_columns(data)
    }};
    () => {
        $crate::matrix!(_ =>)
    };
}

/// Short form of [`matrix!`], with the same fixed storage and shape checks.
///
/// ```
/// use stack_algebra::{diag, mat};
/// let a = mat![f32 => 1.0, 2.0; 3.0, 4.0];
/// let x = mat![f32 => 5.0; 6.0];
/// let y = a * x;
/// assert_eq!(y, mat![17.0; 39.0]);
/// let weighted = diag![2.0, 3.0] * x;
/// assert_eq!(weighted, mat![10.0; 18.0]);
/// ```
///
/// Rows must have equal lengths:
///
/// ```compile_fail
/// use stack_algebra::mat;
/// let _ = mat![1, 2; 3];
/// ```
///
/// Extra entries in a later row are rejected as well:
///
/// ```compile_fail
/// use stack_algebra::mat;
/// let _ = mat![1; 2, 3];
/// ```
///
/// Products still require matching inner dimensions:
///
/// ```compile_fail
/// use stack_algebra::mat;
/// let _ = mat![f32 => 1.0, 2.0] * mat![f32 => 3.0, 4.0];
/// ```
///
/// Selecting a scalar type never performs an implicit conversion:
///
/// ```compile_fail
/// use stack_algebra::mat;
/// let double = 1.0_f64;
/// let _ = mat![f32 => double];
/// ```
#[macro_export]
macro_rules! mat {
    ($($data:tt)*) => {
        $crate::matrix!($($data)*)
    };
}

/// Creates a row or column vector from literal syntax.
///
/// Commas produce a one-row [`RowVector`](crate::RowVector); semicolons
/// produce a one-column [`Vector`](crate::Vector). Scalar selection and
/// inference follow [`matrix!`], including the optional `Scalar =>` prefix.
///
/// ```
/// use stack_algebra::{vector, RowVector, Vector};
/// let row: RowVector<3, i32> = vector![1, 2, 3];
/// let column: Vector<3, i32> = vector![1; 2; 3];
/// assert_eq!(row[(0, 2)], 3);
/// assert_eq!(column[2], 3);
/// ```
#[macro_export]
macro_rules! vector {
    ($($data:tt)*) => {
        $crate::matrix!($($data)*)
    };
}

/// Creates a zero-filled square or rectangular matrix.
///
/// `zeros!(n)` creates `n`-by-`n`; `zeros!(rows, columns)` creates a
/// rectangular matrix; and `zeros!(rows, columns, Scalar)` selects the scalar
/// type explicitly. Shaped forms default to `f32`. Dimensions must be constant
/// expressions. With no arguments, both shape and scalar come from context:
///
/// ```
/// use stack_algebra::{mat, zeros, Matrix};
/// let a = mat![f64 => 1.0, 2.0; 3.0, 4.0];
/// let mut output = zeros!();
/// a.mul_into(&a, &mut output);
/// let empty: Matrix<0, 3, i32> = zeros!();
/// assert_eq!(output, mat![7.0, 10.0; 15.0, 22.0]);
/// assert!(empty.as_slice().is_empty());
/// ```
#[macro_export]
macro_rules! zeros {
    () => {
        $crate::Matrix::zeros()
    };
    ($cols:expr $(,)?) => {
        $crate::Matrix::<{ $cols }, { $cols }>::zeros()
    };
    ($rows:expr, $cols:expr $(,)?) => {{
        $crate::Matrix::<{ $rows }, { $cols }>::zeros()
    }};
    ($rows:expr, $cols:expr, $ty:ty $(,)?) => {{
        $crate::Matrix::<{ $rows }, { $cols }, $ty>::zeros()
    }};
}

/// Creates a one-filled square or rectangular matrix.
///
/// The argument forms mirror [`zeros!`].
#[macro_export]
macro_rules! ones {
    () => {
        $crate::Matrix::ones()
    };
    ($cols:expr $(,)?) => {
        $crate::Matrix::<{ $cols }, { $cols }>::ones()
    };
    ($rows:expr, $cols:expr $(,)?) => {{
        $crate::Matrix::<{ $rows }, { $cols }>::ones()
    }};
    ($rows:expr, $cols:expr, $ty:ty $(,)?) => {{
        $crate::Matrix::<{ $rows }, { $cols }, $ty>::ones()
    }};
}

/// Creates an identity matrix with ones on the main diagonal.
///
/// `eye!(n)` uses `f32`; `eye!(n, Scalar)` selects a scalar type. The dimension
/// must be a constant expression. `eye!()` infers the square dimension and
/// scalar from context.
///
/// ```
/// use stack_algebra::{eye, mat};
/// let a = mat![f64 => 1.0, 2.0; 3.0, 4.0];
/// assert_eq!(a + eye!(), mat![2.0, 2.0; 3.0, 5.0]);
/// ```
///
/// An identity cannot have a rectangular type:
///
/// ```compile_fail
/// use stack_algebra::{eye, Matrix};
/// let _: Matrix<2, 3> = eye!();
/// ```
#[macro_export]
macro_rules! eye {
    () => {
        $crate::Matrix::eye()
    };
    ($dim:expr $(,)?) => {
        $crate::Matrix::<{ $dim }, { $dim }>::eye()
    };
    ($dim:expr, $ty:ty $(,)?) => {{
        $crate::Matrix::<{ $dim }, { $dim }, $ty>::eye()
    }};
}

/// Creates a fixed-size diagonal matrix with zeros elsewhere.
///
/// The number of values determines the square dimension, with no fixed upper
/// limit. `diag![value; N]` repeats a value along a constant-length diagonal,
/// evaluating the value once, even when `N` is zero. Listed values are evaluated
/// once each, from left to right. A trailing comma is allowed for a value list.
///
/// The default scalar remains `f32`. A `Scalar =>` prefix selects another type
/// without casts. Use [`Matrix::from_diagonal`] with an existing array to infer
/// both the scalar and dimensions from that array.
///
/// ```
/// use stack_algebra::{diag, mat};
/// let noise = diag![0.1, 0.2, 0.3];
/// let precise = diag![f64 => 0.1, 0.2, 0.3,];
/// let repeated = diag![i32 => 2; 3];
/// assert_eq!(noise[(0, 1)], 0.0_f32);
/// assert_eq!(precise[(2, 2)], 0.3_f64);
/// assert_eq!(repeated, mat![2, 0, 0; 0, 2, 0; 0, 0, 2]);
/// ```
///
/// Entries must match the selected scalar:
///
/// ```compile_fail
/// use stack_algebra::diag;
/// let _ = diag![f32 => 1.0_f64, 2.0];
/// ```
#[macro_export]
macro_rules! diag {
    ($ty:ty => $value:expr; $dim:expr) => {{
        let diagonal: [$ty; $dim] = [$value; $dim];
        $crate::Matrix::from_diagonal(diagonal)
    }};
    ($ty:ty => $($value:expr),+ $(,)?) => {{
        let diagonal = [$($value),+];
        let _: &[$ty] = &diagonal;
        $crate::Matrix::from_diagonal(diagonal)
    }};
    ($value:expr; $dim:expr) => {
        $crate::diag!(f32 => $value; $dim)
    };
    ($($value:expr),+ $(,)?) => {
        $crate::diag!(f32 => $($value),+)
    };
}

////////////////////////////////////////////////////////////////////////////////
// Uninit related methods
////////////////////////////////////////////////////////////////////////////////

/// Size-heterogeneous transmutation.
///
/// This is required because the compiler doesn't yet know how to deal with the
/// size of const arrays. We should be able to use [`mem::transmute()`] but it
/// doesn't work yet :(.
///
/// # Safety
///
/// The caller must ensure that `A` and `B` have identical sizes and compatible
/// alignments, and that the bit pattern of `a` is valid for `B`. Ownership of
/// `a` is consumed; its destructor is intentionally skipped.
#[inline]
pub unsafe fn transmute_unchecked<A, B>(a: A) -> B {
    let b = unsafe { ptr::read(&a as *const A as *const B) };
    mem::forget(a);
    b
}

impl<T, const M: usize, const N: usize> Matrix<M, N, MaybeUninit<T>> {
    /// Create a new matrix with uninitialized contents.
    #[inline]
    pub(crate) fn uninit() -> Self {
        Self::from_fn(|_, _| MaybeUninit::uninit())
    }

    /// Assumes the data is initialized and extracts each element as `T`.
    ///
    /// # Safety
    ///
    /// As with [`MaybeUninit::assume_init`], it is up to the caller to
    /// guarantee that the matrix is really in an initialized state. Calling
    /// this when the contents are not yet fully initialized causes immediate
    /// undefined behavior.
    #[inline]
    pub(crate) unsafe fn assume_init(self) -> Matrix<M, N, T> {
        // SAFETY: The caller is responsible for all the elements being
        // initialized. Additionally, we know that `T` is the same size as
        // `MaybeUninit<T>`.
        unsafe { transmute_unchecked(self) }
    }
}

////////////////////////////////////////////////////////////////////////////////
// FromIterator
////////////////////////////////////////////////////////////////////////////////

/// Pulls `M * N` items from `iter` and fills a matrix. If the iterator yields
/// fewer than `M * N` items, `Err(_)` is returned and all already yielded items
/// are dropped.
///
/// If `iter.next()` panics, all items already yielded by the iterator are
/// dropped.
pub fn collect<I, T, const M: usize, const N: usize>(mut iter: I) -> Result<Matrix<M, N, T>, usize>
where
    I: Iterator<Item = T>,
{
    struct Guard<'a, T, const M: usize, const N: usize> {
        matrix: &'a mut Matrix<M, N, MaybeUninit<T>>,
        init: usize,
    }

    impl<T, const M: usize, const N: usize> Drop for Guard<'_, T, M, N> {
        fn drop(&mut self) {
            for elem in &mut self.matrix.as_mut_slice()[..self.init] {
                // SAFETY: this raw slice up to `self.len` will only contain
                // the initialized objects.
                unsafe { ptr::drop_in_place(elem.as_mut_ptr()) };
            }
        }
    }

    let mut matrix: Matrix<M, N, MaybeUninit<T>> = Matrix::uninit();
    let mut guard = Guard {
        matrix: &mut matrix,
        init: 0,
    };

    for _ in 0..(M * N) {
        match iter.next() {
            Some(item) => {
                // SAFETY: `guard.init` starts at zero, is increased by 1 each
                // iteration of the loop, and the loop is aborted once M * N
                // is reached, which is the length of the matrix.
                unsafe { guard.matrix.get_unchecked_mut(guard.init).write(item) };
                guard.init += 1;
            }
            None => {
                return Err(guard.init);
                // <-- guard is dropped here with already initialized elements
            }
        }
    }

    mem::forget(guard);
    // SAFETY: the loop above loops exactly M * N times which is the size of the
    // matrix, so all elements in the matrix are initialized.
    Ok(unsafe { matrix.assume_init() })
}

impl<T, const M: usize, const N: usize> FromIterator<T> for Matrix<M, N, T> {
    /// Create a new matrix from an iterator.
    ///
    /// Elements will be filled in column-major order.
    ///
    /// # Panics
    ///
    /// If the iterator doesn't yield enough elements to fill the matrix.
    #[inline]
    fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        collect(iter.into_iter()).unwrap_or_else(|len| collect_panic::<M, N>(len))
    }
}

#[cold]
fn collect_panic<const M: usize, const N: usize>(len: usize) -> ! {
    if N == 1 {
        panic!("collect iterator of length {} into `Vector<_, {}>`", len, M);
    } else if M == 1 {
        panic!(
            "collect iterator of length {} into `RowVector<_, {}>`",
            len, N
        );
    } else {
        panic!(
            "collect iterator of length {} into `Matrix<_, {}, {}>`",
            len, M, N
        );
    }
}

#[cfg(test)]
mod new_test {
    use approx::assert_relative_eq;
    #[test]
    fn diag() {
        let d = diag!(0.1, 0.2);
        let e = matrix![
        0.1, 0.0;
        0.0, 0.2;
        ];
        assert_relative_eq!(d, e, max_relative = 1e-6);

        let d = diag!(0.1, 0.2, 0.3);
        let e = matrix![
        0.1, 0.0, 0.0;
        0.0, 0.2, 0.0;
        0.0, 0.0, 0.3;
        ];
        assert_relative_eq!(d, e, max_relative = 1e-6);

        let d = diag!(0.1, 0.2, 0.3, 0.4);
        let e = matrix![
        0.1, 0.0, 0.0, 0.0;
        0.0, 0.2, 0.0, 0.0;
        0.0, 0.0, 0.3, 0.0;
        0.0, 0.0, 0.0, 0.4;
        ];
        assert_relative_eq!(d, e, max_relative = 1e-6);

        let d = diag!(0.1, 0.2, 0.3, 0.4, 0.5);
        let e = matrix![
        0.1, 0.0, 0.0, 0.0, 0.0;
        0.0, 0.2, 0.0, 0.0, 0.0;
        0.0, 0.0, 0.3, 0.0, 0.0;
        0.0, 0.0, 0.0, 0.4, 0.0;
        0.0, 0.0, 0.0, 0.0, 0.5;
        ];
        assert_relative_eq!(d, e, max_relative = 1e-6);

        let d = diag!(0.1, 0.2, 0.3, 0.4, 0.5, 0.6);
        let e = matrix![
        0.1, 0.0, 0.0, 0.0, 0.0, 0.0;
        0.0, 0.2, 0.0, 0.0, 0.0, 0.0;
        0.0, 0.0, 0.3, 0.0, 0.0, 0.0;
        0.0, 0.0, 0.0, 0.4, 0.0, 0.0;
        0.0, 0.0, 0.0, 0.0, 0.5, 0.0;
        0.0, 0.0, 0.0, 0.0, 0.0, 0.6;
        ];
        assert_relative_eq!(d, e, max_relative = 1e-6);
    }
}
