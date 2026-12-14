//! Positive-semidefinite covariance factors and common-factor conditioning.
//!
//! [`Udu`] represents `P = U D Uᵀ`, with unit-upper `U` and nonnegative `D`.
//! Rectangular factors are reduced directly in single precision, using two
//! projection passes and compensated dot products. Structurally exhausted
//! directions keep zero pivots; arbitrary dense dependencies are not certified
//! by an exact-rank algorithm. No diagonal noise or covariance inverse is added.
//!
//! [`Factor`] stores each logical row contiguously, so an active row can be
//! processed without copying a column-major matrix into another workspace.
//!
//! ```
//! use stack_algebra::{mat, Factor, Udu};
//! let mut rows = Factor::from_view(&mat![1.0_f32, 1.0e-4; 1.0, 0.0]);
//! let covariance = Udu::from_full_factor_in_place(&mut rows).unwrap();
//! assert!((covariance.pivots()[0] - 1.0e-8).abs() < 2.0e-15);
//! ```

use core::ops::{Add, Index, IndexMut, Mul};

use crate::{Float, Matrix, MatrixRead, MatrixWrite, StridedMap, StridedMapMut, Vector, Zero};

/// Computes the diagonal of `map * covariance * mapᵀ` directly.
///
/// Each output is one coordinate variance after the linear map. All input
/// cross-covariances contribute, without constructing a full transformed
/// covariance or any covariance-sized temporary. Terms are accumulated in
/// output-axis, input-row, input-column order using the supplied scalar type.
///
/// This is a pure algebra operation: values are neither validated nor clipped.
///
/// ```
/// use stack_algebra::{mat, covariance::projected_diagonal};
/// let covariance = mat![4.0_f64, 1.0; 1.0, 3.0];
/// let difference = mat![1.0_f64, -1.0];
/// assert_eq!(projected_diagonal(&covariance, &difference)[0], 5.0);
/// ```
#[inline]
pub fn projected_diagonal<const N: usize, const M: usize, T>(
    covariance: &Matrix<N, N, T>,
    map: &Matrix<M, N, T>,
) -> Vector<M, T>
where
    T: Copy + Zero + Add<Output = T> + Mul<Output = T>,
{
    Vector::from_fn(|axis, _| {
        let mut value = T::zero();
        for row in 0..N {
            for column in 0..N {
                value = value + map[(axis, row)] * covariance[(row, column)] * map[(axis, column)];
            }
        }
        value
    })
}

/// An invalid or unrepresentable covariance calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericalError {
    /// An active dimension or output offset exceeds its fixed capacity.
    InvalidDimension,
    /// An active input or computed result is not finite.
    NonFinite,
    /// A variance or covariance pivot is negative.
    NegativeVariance,
    /// A supplied dense covariance is not exactly symmetric.
    AsymmetricCovariance,
    /// A required pivot is zero, or a zero pivot has a nonzero cross term.
    Singular,
    /// A nonzero factor row has an unrepresentable squared norm.
    UnrepresentableCovariance,
}

/// Fixed-size factor workspace with `N` contiguous rows of `C` scalars.
///
/// Logical indexing is `(row, column)`, as for [`Matrix`]. The backing matrix
/// is transposed (`Matrix<C, N>`), preserving contiguous rows for repeated dot
/// products and row updates. There is no runtime shape metadata or allocation.
/// Algorithms take the number of active columns explicitly.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Factor<const N: usize, const C: usize> {
    storage: Matrix<C, N>,
}

impl<const N: usize, const C: usize> Factor<N, C> {
    /// Creates zero-filled factor storage, including inactive columns.
    pub const fn zero() -> Self {
        Self {
            storage: Matrix::from_columns([[0.0; C]; N]),
        }
    }

    /// Evaluates `f(row, column)` once per element, in logical row order.
    pub fn from_fn(mut f: impl FnMut(usize, usize) -> f32) -> Self {
        Self {
            storage: Matrix::from_fn(|column, row| f(row, column)),
        }
    }

    /// Copies a matrix-shaped view into contiguous factor rows.
    pub fn from_view<V: MatrixRead<N, C, f32>>(view: &V) -> Self {
        Self::from_fn(|row, column| *view.get_in_bounds(row, column))
    }

    /// Borrows a logical element with its coordinates checked at compile time.
    #[inline]
    pub fn at<const ROW: usize, const COL: usize>(&self) -> &f32 {
        self.storage.at::<COL, ROW>()
    }

    /// Mutably borrows a logical element with no runtime bounds check.
    #[inline]
    pub fn at_mut<const ROW: usize, const COL: usize>(&mut self) -> &mut f32 {
        self.storage.at_mut::<COL, ROW>()
    }

    /// Copies a covariance square root into fixed destination columns.
    ///
    /// The column range is checked at compile time. Other columns are unchanged;
    /// no intermediate square matrix or runtime dimension check is needed.
    ///
    /// ```
    /// use stack_algebra::{mat, Factor, Udu};
    /// let covariance = Udu::from_diagonal(mat![4.0; 9.0]).unwrap();
    /// let mut output = Factor::<2, 4>::zero();
    /// output.copy_square_root_at::<1>(&covariance);
    /// assert_eq!(*output.at::<0, 1>(), 2.0);
    /// assert_eq!(*output.at::<1, 2>(), 3.0);
    /// ```
    ///
    /// ```compile_fail
    /// use stack_algebra::{Factor, Udu};
    /// Factor::<2, 3>::zero().copy_square_root_at::<2>(&Udu::zero());
    /// ```
    #[inline]
    pub fn copy_square_root_at<const COL: usize>(&mut self, covariance: &Udu<N>) {
        const {
            assert!(
                COL <= C && N <= C - COL,
                "square-root columns exceed factor capacity"
            );
        }
        covariance.write_square_root_in_bounds(self, COL);
    }

    /// Borrows one complete contiguous row.
    ///
    /// # Panics
    /// Panics when `row >= N`.
    #[inline]
    pub fn row(&self, row: usize) -> &[f32; C] {
        &self.storage.data[row]
    }

    /// Mutably borrows one complete contiguous row.
    ///
    /// # Panics
    /// Panics when `row >= N`.
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> &mut [f32; C] {
        &mut self.storage.data[row]
    }

    /// Iterates over contiguous rows without repeated row indexing.
    #[inline]
    pub fn rows(&self) -> core::slice::Iter<'_, [f32; C]> {
        self.storage.data.iter()
    }

    /// Iterates mutably over contiguous rows.
    #[inline]
    pub fn rows_mut(&mut self) -> core::slice::IterMut<'_, [f32; C]> {
        self.storage.data.iter_mut()
    }

    /// Borrows a logical block with compile-time-checked dimensions and offsets.
    #[inline]
    pub fn block_at<const R: usize, const K: usize, const ROW: usize, const COL: usize>(
        &self,
    ) -> StridedMap<'_, R, K, f32> {
        const {
            assert!(ROW <= N && R <= N - ROW && COL <= C && K <= C - COL);
        }
        let start = if R == 0 || K == 0 { 0 } else { ROW * C + COL };
        StridedMap::from_slice(&self.storage.as_slice()[start..], C.max(1), 1)
            .expect("factor block is within its fixed storage")
    }

    /// Mutably borrows a logical block without copying its row-major storage.
    ///
    /// Dimensions and offsets are checked at compile time. The view can be
    /// passed directly to [`crate::matmul_view_into`] as reusable output.
    #[inline]
    pub fn block_mut_at<const R: usize, const K: usize, const ROW: usize, const COL: usize>(
        &mut self,
    ) -> StridedMapMut<'_, R, K, f32> {
        const {
            assert!(ROW <= N && R <= N - ROW && COL <= C && K <= C - COL);
        }
        let start = if R == 0 || K == 0 { 0 } else { ROW * C + COL };
        StridedMapMut::from_slice(&mut self.storage.as_mut_slice()[start..], C.max(1), 1)
            .expect("factor block is within its fixed storage")
    }

    /// Copies the logical factor into an ordinary column-major matrix.
    pub fn to_matrix(&self) -> Matrix<N, C> {
        self.storage.transpose()
    }

    /// Forms the symmetric covariance of the first `columns` source columns.
    ///
    /// Uses compensated single-precision row products without refactorization.
    /// Inactive columns are ignored. Non-finite active values or covariance
    /// entries return an error; the factor is never modified.
    pub fn covariance(&self, columns: usize) -> Result<Matrix<N, N>, NumericalError> {
        validate_factor(self, N, columns)?;
        let mut covariance = Matrix::zeros();
        for row in 0..N {
            for other in row..N {
                let value = compensated_dot(&self[row][..columns], &self[other][..columns]);
                check_finite(value)?;
                covariance[(row, other)] = value;
                covariance[(other, row)] = value;
            }
        }
        Ok(covariance)
    }

    /// Reduces this rectangular square-root factor to `N` columns.
    ///
    /// Right Givens rotations produce a lower-triangular `L` with
    /// `L * Lᵀ = F * Fᵀ`, up to floating-point rounding. This operates on
    /// amplitudes directly: a representable tiny amplitude is retained even
    /// when squaring it would underflow. Zero directions remain exact.
    ///
    /// The fixed column capacity must be at least the row count. All input
    /// values are checked before modification. An arithmetic error can leave
    /// the workspace partly reduced; the caller receives no output factor.
    ///
    /// ```compile_fail
    /// use stack_algebra::Factor;
    /// let _ = Factor::<3, 2>::zero().compress_in_place();
    /// ```
    pub fn compress_in_place(&mut self) -> Result<Matrix<N, N>, NumericalError> {
        self.compress_columns_in_place()?;
        Ok(Matrix::<N, N>::from_fn(|row, column| {
            self.storage.data[row][column]
        }))
    }

    /// Reduces the factor in its existing storage, retaining the triangular
    /// result in the leading `N` columns without returning a second matrix.
    ///
    /// The same validation and failure semantics as [`Self::compress_in_place`]
    /// apply. The remaining columns are zero after successful compression.
    pub fn compress_columns_in_place(&mut self) -> Result<(), NumericalError> {
        const {
            assert!(C >= N, "factor compression requires at least N columns");
        }
        for &value in self.storage.as_slice() {
            check_finite(value)?;
        }
        for i in 0..N {
            let (leading, remaining) = self.storage.data.split_at_mut(i + 1);
            let pivot = &mut leading[i];
            for k in (i + 1..C).rev() {
                let a = pivot[i];
                let b = pivot[k];
                if b == 0.0 {
                    continue;
                }
                let norm = crate::hypot_f32(a, b);
                check_finite(norm)?;
                let cosine = a / norm;
                let sine = b / norm;
                for row in remaining.iter_mut() {
                    let x = row[i];
                    let y = row[k];
                    row[i] = cosine * x + sine * y;
                    row[k] = cosine * y - sine * x;
                }
                pivot[i] = norm;
                pivot[k] = 0.0;
            }
        }
        for row in &self.storage.data {
            for &value in &row[..N] {
                check_finite(value)?;
            }
        }
        Ok(())
    }
}

impl<const N: usize, const C: usize> Default for Factor<N, C> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<const N: usize, const C: usize> Index<usize> for Factor<N, C> {
    type Output = [f32; C];

    #[inline]
    fn index(&self, row: usize) -> &Self::Output {
        self.row(row)
    }
}

impl<const N: usize, const C: usize> IndexMut<usize> for Factor<N, C> {
    #[inline]
    fn index_mut(&mut self, row: usize) -> &mut Self::Output {
        self.row_mut(row)
    }
}

impl<const N: usize, const C: usize> Index<(usize, usize)> for Factor<N, C> {
    type Output = f32;

    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &Self::Output {
        &self.row(row)[column]
    }
}

impl<const N: usize, const C: usize> IndexMut<(usize, usize)> for Factor<N, C> {
    #[inline]
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut Self::Output {
        &mut self.row_mut(row)[column]
    }
}

impl<const N: usize, const C: usize> MatrixRead<N, C, f32> for Factor<N, C> {
    fn get(&self, row: usize, column: usize) -> Option<&f32> {
        self.storage.data.get(row)?.get(column)
    }
}

impl<const N: usize, const C: usize> MatrixWrite<N, C, f32> for Factor<N, C> {
    fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut f32> {
        self.storage.data.get_mut(row)?.get_mut(column)
    }
}

/// A fixed-size covariance factor `P = U D Uᵀ` in single precision.
///
/// Zero diagonal pivots represent exact fixed directions. They are valid for
/// propagation, but [`Self::solve`] rejects a covariance with any zero pivot.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Udu<const N: usize> {
    upper: Matrix<N, N>,
    diagonal: Vector<N>,
}

impl<const N: usize> Udu<N> {
    /// An exact zero covariance, also suitable for caller-owned factor output.
    pub const fn zero() -> Self {
        let mut upper = [[0.0; N]; N];
        let mut i = 0;
        while i < N {
            upper[i][i] = 1.0;
            i += 1;
        }
        Self {
            upper: Matrix::from_columns(upper),
            diagonal: Vector::from_columns([[0.0; N]]),
        }
    }

    /// Constructs a covariance from independent coordinate variances.
    pub fn from_diagonal(diagonal: Vector<N>) -> Result<Self, NumericalError> {
        for &value in diagonal.as_slice() {
            check_finite(value)?;
            if value < 0.0 {
                return Err(NumericalError::NegativeVariance);
            }
        }
        Ok(Self {
            upper: Matrix::eye(),
            diagonal,
        })
    }

    /// Factors an exactly symmetric dense covariance.
    ///
    /// This is useful for an initial covariance supplied by a caller. Repeated
    /// propagation should prefer [`Self::from_factor_in_place`], which preserves
    /// small independent directions without covariance subtraction.
    pub fn from_covariance(covariance: &Matrix<N, N>) -> Result<Self, NumericalError> {
        for i in 0..N {
            for j in 0..N {
                check_finite(covariance[(i, j)])?;
                if covariance[(i, j)] != covariance[(j, i)] {
                    return Err(NumericalError::AsymmetricCovariance);
                }
            }
        }
        let mut result = Self::zero();
        for j in (0..N).rev() {
            let mut diagonal = covariance[(j, j)];
            for k in j + 1..N {
                diagonal -= result.upper[(j, k)] * result.diagonal[k] * result.upper[(j, k)];
            }
            check_finite(diagonal)?;
            if diagonal < 0.0 {
                return Err(NumericalError::NegativeVariance);
            }
            result.diagonal[j] = diagonal;
            for i in 0..j {
                let mut cross = covariance[(i, j)];
                for k in j + 1..N {
                    cross -= result.upper[(i, k)] * result.diagonal[k] * result.upper[(j, k)];
                }
                if diagonal == 0.0 {
                    if cross != 0.0 {
                        return Err(NumericalError::Singular);
                    }
                } else {
                    result.upper[(i, j)] = cross / diagonal;
                    check_finite(result.upper[(i, j)])?;
                }
            }
        }
        Ok(result)
    }

    /// Factors `rows * rowsᵀ` using the first `columns` columns.
    ///
    /// Active rows are overwritten with orthogonal residuals. Inactive columns
    /// are neither read nor changed. Scratch may change on a numerical error.
    pub fn from_factor_in_place<const C: usize>(
        rows: &mut Factor<N, C>,
        columns: usize,
    ) -> Result<Self, NumericalError> {
        let mut result = Self::zero();
        Self::factor_into(rows, columns, &mut result)?;
        Ok(result)
    }

    /// Factors using every column of the fixed-size input.
    ///
    /// Rows become orthogonal residuals and may change on a numerical error.
    #[inline]
    pub fn from_full_factor_in_place<const C: usize>(
        rows: &mut Factor<N, C>,
    ) -> Result<Self, NumericalError> {
        Self::from_factor_in_place(rows, C)
    }

    /// Factors directly into caller-owned storage without a matrix-sized return.
    ///
    /// Invalid dimensions and non-finite active inputs are rejected before any
    /// writes. A later numerical error may change both scratch and output; the
    /// caller must discard or recompute that output before using it as a factor.
    pub fn factor_into<const C: usize>(
        rows: &mut Factor<N, C>,
        columns: usize,
        result: &mut Self,
    ) -> Result<(), NumericalError> {
        Self::factor_leading_into(rows, columns, N, result)
    }

    /// Factors only the leading active rows of a padded factor workspace.
    ///
    /// Inactive output coordinates retain exact zero variance. Input rows
    /// beyond `active_rows` and columns beyond `columns` are not read or changed.
    /// The failure semantics are the same as [`Self::factor_into`].
    pub fn factor_leading_into<const C: usize>(
        rows: &mut Factor<N, C>,
        columns: usize,
        active_rows: usize,
        result: &mut Self,
    ) -> Result<(), NumericalError> {
        validate_factor(rows, active_rows, columns)?;
        // Count the exact source support of each trailing group of rows before
        // projection changes their entries. A column belongs to every group
        // ending at or above its last nonzero row. The resulting dimension
        // bounds prevent overcomplete pivots after a trailing coordinate
        // support is exhausted. They do not detect every dense dependency.
        let mut trailing_sources = [0_usize; N];
        let mut source_count = 0;
        for column in 0..columns {
            if let Some(last) = rows
                .rows()
                .take(active_rows)
                .rposition(|row| row[column] != 0.0)
            {
                trailing_sources[last] += 1;
                if column != source_count {
                    for row in rows.rows_mut().take(active_rows) {
                        row[source_count] = row[column];
                    }
                }
                source_count += 1;
            }
        }
        let mut support = 0;
        for bound in trailing_sources.iter_mut().take(active_rows).rev() {
            support += *bound;
            *bound = support;
        }
        for row in rows.rows_mut().take(active_rows) {
            row[source_count..columns].fill(0.0);
        }
        let columns = source_count;
        result.diagonal.as_mut_slice().fill(0.0);
        result.upper.as_mut_slice().fill(0.0);
        for i in 0..N {
            result.upper[(i, i)] = 1.0;
        }
        let mut working_variance = [0.0; N];
        let mut amplitude_scale = [1.0; N];
        let mut rank = 0;
        for j in (0..active_rows).rev() {
            // A complete second MGS sweep repairs components reintroduced by
            // later pivots. Repeating each individual projection twice is not
            // equivalent. Even structurally null rows need these U corrections.
            for k in (j + 1..active_rows).rev() {
                if working_variance[k] == 0.0 {
                    continue;
                }
                let (earlier, later) = rows.storage.data.split_at_mut(k);
                let active = &mut earlier[j][..columns];
                let pivot = &later[0][..columns];
                let projection = compensated_dot(active, pivot) / working_variance[k];
                check_finite(projection)?;
                if projection != 0.0 {
                    result.upper[(j, k)] += projection;
                    check_finite(result.upper[(j, k)])?;
                    for (value, &base) in active.iter_mut().zip(pivot) {
                        *value -= projection * base;
                    }
                }
            }
            if rank == trailing_sources[j] {
                // The lower pivots already span this row's complete source
                // support. This is an exact structural zero, not a tolerance.
                rows.row_mut(j)[..columns].fill(0.0);
                continue;
            }
            let (preceding, trailing) = rows.storage.data.split_at_mut(j);
            let pivot = &mut trailing[0][..columns];
            let mut diagonal = compensated_dot(pivot, pivot);
            check_finite(diagonal)?;
            if diagonal == 0.0 && pivot.iter().all(|&value| value == 0.0) {
                continue;
            }
            if !diagonal.is_normal() {
                // Normalize amplitudes by an exact power of two when squaring
                // loses relative precision. The working norm stays normal;
                // the stored covariance may legitimately remain subnormal.
                let (scale, variance) = normalize_pivot_amplitudes(pivot)?;
                working_variance[j] = variance;
                diagonal = (working_variance[j] * scale) * scale;
                if diagonal == 0.0 {
                    return Err(NumericalError::UnrepresentableCovariance);
                }
                amplitude_scale[j] = scale;
            } else {
                working_variance[j] = diagonal;
            }
            let pivot: &[f32] = pivot;
            result.diagonal[j] = diagonal;
            rank += 1;
            let coefficients = &mut result.upper.data[j][..j];
            for (row, coefficient) in preceding.iter_mut().zip(coefficients) {
                let active = &mut row[..columns];
                let projection = compensated_dot(active, pivot) / working_variance[j];
                check_finite(projection)?;
                if projection != 0.0 {
                    *coefficient += projection;
                    for (value, &base) in active.iter_mut().zip(pivot) {
                        *value -= projection * base;
                    }
                }
                check_finite(*coefficient)?;
            }
        }
        for j in 0..active_rows {
            if amplitude_scale[j] != 1.0 {
                // Preserve upper square-root amplitudes when D's subnormal
                // quantization is material. Dividing by the original amplitude
                // instead would amplify that rounding into large variances.
                let conversion = <f32 as Float>::sqrt(working_variance[j])
                    / <f32 as Float>::sqrt(result.diagonal[j]);
                for i in 0..j {
                    result.upper[(i, j)] *= conversion;
                    check_finite(result.upper[(i, j)])?;
                }
                for value in &mut rows.row_mut(j)[..columns] {
                    *value *= amplitude_scale[j];
                }
            }
        }
        Ok(())
    }

    /// Borrows the unit-upper factor.
    pub const fn upper(&self) -> &Matrix<N, N> {
        &self.upper
    }

    /// Borrows the pivots of `D`, which are not the marginal variances.
    pub const fn pivots(&self) -> &Vector<N> {
        &self.diagonal
    }

    /// Writes `U sqrt(D)` into existing factor columns without a large temporary.
    ///
    /// The destination is unchanged if the selected range exceeds its capacity.
    pub fn write_square_root<const C: usize>(
        &self,
        destination: &mut Factor<N, C>,
        first_column: usize,
    ) -> Result<(), NumericalError> {
        if first_column > C || N > C - first_column {
            return Err(NumericalError::InvalidDimension);
        }
        self.write_square_root_in_bounds(destination, first_column);
        Ok(())
    }

    // The dynamic entry point validates the range; Factor's constant entry
    // point proves it at compile time. Both share the same arithmetic order.
    #[inline]
    fn write_square_root_in_bounds<const C: usize>(
        &self,
        destination: &mut Factor<N, C>,
        first_column: usize,
    ) {
        for j in 0..N {
            let scale = <f32 as Float>::sqrt(self.diagonal[j]);
            for (i, row) in destination.rows_mut().enumerate() {
                row[first_column + j] = self.upper[(i, j)] * scale;
            }
        }
    }

    /// Returns `U sqrt(D)` as an ordinary square matrix.
    pub fn square_root(&self) -> Matrix<N, N> {
        let mut result = Matrix::zeros();
        for j in 0..N {
            let scale = <f32 as Float>::sqrt(self.diagonal[j]);
            for i in 0..=j {
                result[(i, j)] = self.upper[(i, j)] * scale;
            }
        }
        result
    }

    /// Computes marginal variances without constructing a dense covariance.
    pub fn variances(&self) -> Vector<N> {
        let mut result = Vector::zeros();
        for i in 0..N {
            for j in i..N {
                // Weight first: U may be large while U D Uᵀ remains finite.
                result[i] += self.upper[(i, j)] * self.diagonal[j] * self.upper[(i, j)];
            }
        }
        result
    }

    /// Computes marginal variances of `map * error`, retaining cross-covariances.
    ///
    /// Projects one square-root column at a time instead of forming `P` or a
    /// full transformed square root.
    pub fn projected_variances<const M: usize>(
        &self,
        map: &Matrix<M, N>,
    ) -> Result<Vector<M>, NumericalError> {
        for &value in map.as_slice() {
            check_finite(value)?;
        }
        let mut result = Vector::<M>::zeros();
        for j in 0..N {
            let scale = <f32 as Float>::sqrt(self.diagonal[j]);
            if scale == 0.0 {
                continue;
            }
            let column: Vector<N> = Vector::from_fn(|i, _| self.upper[(i, j)] * scale);
            for i in 0..M {
                let projected = compensated_sum((0..=j).map(|k| map[(i, k)] * column[k]));
                result[i] += projected * projected;
            }
        }
        for &value in result.as_slice() {
            check_finite(value)?;
        }
        Ok(result)
    }

    /// Reconstructs `P`, primarily for diagnostics and independent comparisons.
    pub fn to_covariance(&self) -> Matrix<N, N> {
        let mut result = Matrix::zeros();
        for i in 0..N {
            for j in i..N {
                let mut value = 0.0;
                for k in j..N {
                    value += self.upper[(i, k)] * self.diagonal[k] * self.upper[(j, k)];
                }
                result[(i, j)] = value;
                result[(j, i)] = value;
            }
        }
        result
    }

    /// Solves `P x = rhs` with triangular solves and diagonal division.
    ///
    /// Right-hand sides have the same compile-time dimension:
    ///
    /// ```compile_fail
    /// use stack_algebra::{mat, Udu};
    /// let covariance = Udu::from_diagonal(mat![1.0; 2.0]).unwrap();
    /// let _ = covariance.solve(&mat![1.0; 2.0; 3.0]);
    /// ```
    pub fn solve(&self, rhs: &Vector<N>) -> Result<Vector<N>, NumericalError> {
        self.solve_active(rhs, N)
    }

    /// Solves a leading active block of a factor whose remaining pivots are zero.
    ///
    /// Entries beyond `size` in `rhs` are ignored and the returned tail is zero.
    /// The factor must describe a zero-padded active covariance, as returned by
    /// [`marginal`]; this does not extract a principal block of a general factor.
    #[deprecated(note = "Use Marginal::solve to retain the validated active size")]
    pub fn solve_leading(&self, rhs: &Vector<N>, size: usize) -> Result<Vector<N>, NumericalError> {
        self.solve_active(rhs, size)
    }

    // Keep the entry bound in the kernel so the compiler can remove repeated
    // bounds checks inside its loops. It also validates the legacy entry point.
    fn solve_active(&self, rhs: &Vector<N>, size: usize) -> Result<Vector<N>, NumericalError> {
        if size > N {
            return Err(NumericalError::InvalidDimension);
        }
        let mut result = Vector::<N>::zeros();
        for i in (0..size).rev() {
            check_finite(rhs[i])?;
            if self.diagonal[i] <= 0.0 {
                return Err(NumericalError::Singular);
            }
            let mut value = rhs[i];
            for j in i + 1..size {
                value -= self.upper[(i, j)] * result[j];
            }
            result[i] = value;
        }
        for i in 0..size {
            result[i] /= self.diagonal[i];
            check_finite(result[i])?;
        }
        for i in 0..size {
            let mut value = result[i];
            for j in 0..i {
                value -= self.upper[(j, i)] * result[j];
            }
            check_finite(value)?;
            result[i] = value;
        }
        Ok(result)
    }

    /// Computes `rhsᵀ P⁻¹ rhs` as a positive sum for a zero-padded active factor.
    ///
    /// The leading-block restriction is the same as [`Self::solve_leading`].
    #[deprecated(note = "Use Marginal::mahalanobis_squared to retain the validated active size")]
    pub fn mahalanobis_leading(&self, rhs: &Vector<N>, size: usize) -> Result<f32, NumericalError> {
        self.mahalanobis_active(rhs, size)
    }

    // As in solve_active, the local bound lets the compiler eliminate checks
    // within the loops while preserving validation for the legacy method.
    fn mahalanobis_active(&self, rhs: &Vector<N>, size: usize) -> Result<f32, NumericalError> {
        if size > N {
            return Err(NumericalError::InvalidDimension);
        }
        let mut whitened = Vector::<N>::zeros();
        for i in (0..size).rev() {
            check_finite(rhs[i])?;
            if self.diagonal[i] <= 0.0 {
                return Err(NumericalError::Singular);
            }
            let mut value = rhs[i];
            for j in i + 1..size {
                value -= self.upper[(i, j)] * whitened[j];
            }
            whitened[i] = value;
        }
        let mut sum = 0.0;
        for i in 0..size {
            sum += whitened[i] * whitened[i] / self.diagonal[i];
        }
        check_finite(sum)?;
        Ok(sum)
    }

    /// Squared Mahalanobis distance on the support of a semidefinite covariance.
    ///
    /// Zero-variance directions admit only an exactly zero transformed
    /// residual. A residual outside that support returns [`NumericalError::Singular`];
    /// no variance floor or tolerance makes an impossible residual admissible.
    /// For a positive-definite covariance this is `rhsᵀ P⁻¹ rhs`.
    ///
    /// Contributions are accumulated in reverse coordinate order. The empty
    /// covariance, and a zero covariance with zero residual, have distance zero.
    pub fn mahalanobis_psd(&self, rhs: &Vector<N>) -> Result<f32, NumericalError> {
        let mut whitened = Vector::<N>::zeros();
        let mut distance = 0.0;
        for i in (0..N).rev() {
            let mut value = rhs[i];
            check_finite(value)?;
            for j in i + 1..N {
                value -= self.upper[(i, j)] * whitened[j];
            }
            check_finite(value)?;
            whitened[i] = value;
            let variance = self.diagonal[i];
            if variance == 0.0 {
                if value != 0.0 {
                    return Err(NumericalError::Singular);
                }
            } else {
                distance += value * value / variance;
            }
        }
        check_finite(distance)?;
        Ok(distance)
    }

    /// Refactors `map * P * mapᵀ`, including all cross-covariances.
    pub fn transform(&self, map: &Matrix<N, N>) -> Result<Self, NumericalError> {
        for &value in map.as_slice() {
            check_finite(value)?;
        }
        let mut factor = Factor::<N, N>::zero();
        for i in 0..N {
            for j in 0..N {
                let mut value = 0.0;
                for k in 0..=j {
                    value += map[(i, k)] * self.upper[(k, j)];
                }
                factor[(i, j)] = value;
            }
        }
        for j in 0..N {
            let scale = <f32 as Float>::sqrt(self.diagonal[j]);
            for row in factor.rows_mut() {
                row[j] *= scale;
            }
        }
        Self::from_full_factor_in_place(&mut factor)
    }
}

/// A selected observation covariance, compacted in original row order.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct Marginal<const M: usize> {
    factor: Udu<M>,
    indices: [usize; M],
    size: usize,
}

impl<const M: usize> Marginal<M> {
    /// Solves the selected covariance with a compacted right-hand side.
    ///
    /// The first [`Self::len`] entries of `rhs` correspond to [`Self::indices`]
    /// in that order. The remaining entries are ignored and the output tail is
    /// zero. The active size and zero-padded factor cannot be mismatched.
    /// A zero active pivot returns [`NumericalError::Singular`].
    #[inline]
    pub fn solve(&self, rhs: &Vector<M>) -> Result<Vector<M>, NumericalError> {
        self.factor.solve_active(rhs, self.size)
    }

    /// Computes the squared Mahalanobis distance of a compacted residual.
    ///
    /// Residual entries follow [`Self::indices`]; the unused tail is ignored.
    /// An empty marginal has distance zero. A zero active pivot returns
    /// [`NumericalError::Singular`]; no variance floor is introduced.
    #[inline]
    pub fn mahalanobis_squared(&self, residual: &Vector<M>) -> Result<f32, NumericalError> {
        self.factor.mahalanobis_active(residual, self.size)
    }

    /// Borrows the compacted covariance factor; unused pivots are zero.
    pub const fn factor(&self) -> &Udu<M> {
        &self.factor
    }

    /// Original indices of the selected rows, in compacted order.
    pub fn indices(&self) -> &[usize] {
        &self.indices[..self.size]
    }

    /// Number of selected active rows.
    pub const fn len(&self) -> usize {
        self.size
    }

    /// Whether no active observation rows were selected.
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }
}

/// Factors the covariance of selected observation rows sharing common columns.
///
/// Only the first `rows` rows and `columns` columns are active. Inactive entries
/// and unselected rows are not read. A fixed-size local workspace is used;
/// the source factor is unchanged.
pub fn marginal<const M: usize, const C: usize>(
    observation: &Factor<M, C>,
    rows: usize,
    columns: usize,
    selected: &[bool; M],
) -> Result<Marginal<M>, NumericalError> {
    marginal_bounded::<M, C, M>(observation, rows, columns, selected)
}

/// Computes a marginal using scratch sized for at most `K` selected rows,
/// independently of the full observation capacity `M`.
///
/// Only the first `rows` rows and `columns` columns are active. Selection
/// preserves their original order; inactive and unselected coefficients are
/// not read. Returns [`NumericalError::InvalidDimension`] if the active shape
/// exceeds the input capacity or more than `K` active rows are selected.
pub fn marginal_bounded<const M: usize, const C: usize, const K: usize>(
    observation: &Factor<M, C>,
    rows: usize,
    columns: usize,
    selected: &[bool; M],
) -> Result<Marginal<K>, NumericalError> {
    if rows > M || columns > C || (K < M && selected[..rows].iter().filter(|&&v| v).count() > K) {
        return Err(NumericalError::InvalidDimension);
    }
    let mut scratch = Factor::<K, C>::zero();
    let mut indices = [0; K];
    let mut size = 0;
    for (row, source) in observation.rows().take(rows).enumerate() {
        if selected[row] {
            scratch.row_mut(size)[..columns].copy_from_slice(&source[..columns]);
            indices[size] = row;
            size += 1;
        }
    }
    let mut result = Marginal {
        factor: Udu::zero(),
        indices,
        size,
    };
    if size != 0 {
        Udu::factor_leading_into(&mut scratch, columns, size, &mut result.factor)?;
    }
    Ok(result)
}

/// Numerical result of conditioning errors on a selected set of observations.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct Conditioned<const N: usize, const M: usize> {
    /// Mean correction in the original error coordinates.
    pub delta: Vector<N>,
    /// Posterior covariance, including shared noise and considered coordinates.
    pub covariance: Udu<N>,
    /// Gain in original observation order; unselected columns are zero.
    pub gain: Matrix<N, M>,
}

impl<const N: usize, const M: usize> Conditioned<N, M> {
    /// Creates zero-valued caller-owned output storage.
    pub const fn zero() -> Self {
        Self {
            delta: Matrix::from_columns([[0.0; N]]),
            covariance: Udu::zero(),
            gain: Matrix::from_columns([[0.0; N]; M]),
        }
    }
}

impl<const N: usize, const M: usize> Default for Conditioned<N, M> {
    fn default() -> Self {
        Self::zero()
    }
}

/// Conditions a common error/observation factor on the selected residual rows.
///
/// Both factors multiply the same independent unit-variance latent columns.
/// The posterior factor is `error - gain * observation`, so shared noise is
/// retained. A `considered` error coordinate has zero gain and mean correction,
/// while its cross-covariances still follow the actual posterior factor.
/// Measurement selection and statistical gates belong to the caller.
///
/// Selected observation rows must have full row rank. Zero pivots, exhausted
/// source support and exact proportional pairs return [`NumericalError::Singular`].
/// These checks are not a general rank certificate for dense combinations of
/// three or more rows. Noiseless independent observations remain supported.
///
/// The active error factor is consumed as scratch; inactive columns are preserved.
pub fn condition_selected<const N: usize, const M: usize, const C: usize>(
    error: &mut Factor<N, C>,
    observation: &Factor<M, C>,
    residual: &Vector<M>,
    rows: usize,
    columns: usize,
    selected: &[bool; M],
    considered: &[bool; N],
) -> Result<Conditioned<N, M>, NumericalError> {
    let mut result = Conditioned::zero();
    condition_selected_into(
        error,
        observation,
        residual,
        rows,
        columns,
        selected,
        considered,
        &mut result,
    )?;
    Ok(result)
}

/// Conditions directly into existing output storage.
///
/// Structural errors and non-finite active inputs are rejected before writes.
/// Later numerical errors may modify scratch and output; discard or recompute
/// output after an error. No covariance-sized result temporary is returned.
#[allow(clippy::too_many_arguments)]
pub fn condition_selected_into<const N: usize, const M: usize, const C: usize>(
    error: &mut Factor<N, C>,
    observation: &Factor<M, C>,
    residual: &Vector<M>,
    rows: usize,
    columns: usize,
    selected: &[bool; M],
    considered: &[bool; N],
    output: &mut Conditioned<N, M>,
) -> Result<(), NumericalError> {
    let mut observation = *observation;
    condition_selected_in_place_into(
        error,
        &mut observation,
        residual,
        rows,
        columns,
        selected,
        considered,
        output,
        |_, _, _| Ok(()),
    )
}

/// Conditions scalar innovations using caller-owned observation scratch.
///
/// Accepted observation rows are orthogonalized in their common source columns,
/// preserving correlated noise. Both active factors are consumed. Statistical
/// selection must precede this operation. Set `G` to `M` to retain the gain in
/// original row order, or to zero when that matrix is not needed.
///
/// The full-row-rank requirement and singularity checks are the same as for
/// [`condition_selected`].
///
/// `transform` receives the mean correction, posterior error factor, and active
/// column count before its single final UDU compression. It may apply a change
/// of error coordinates without an intermediate factorization. With no change,
/// pass `|_, _, _| Ok(())`. Input validation precedes writes; later errors may
/// change scratch and output, as for [`condition_selected_into`].
#[allow(clippy::too_many_arguments)]
pub fn condition_selected_in_place_into<
    const N: usize,
    const M: usize,
    const C: usize,
    const G: usize,
>(
    error: &mut Factor<N, C>,
    observation: &mut Factor<M, C>,
    residual: &Vector<M>,
    rows: usize,
    columns: usize,
    selected: &[bool; M],
    considered: &[bool; N],
    output: &mut Conditioned<N, G>,
    transform: impl FnOnce(&Vector<N>, &mut Factor<N, C>, usize) -> Result<(), NumericalError>,
) -> Result<(), NumericalError> {
    const {
        assert!(
            G == 0 || G == M,
            "gain width must be zero or the observation capacity"
        );
    }
    validate_factor(error, N, columns)?;
    validate_factor(observation, rows, columns)?;
    for &value in &residual.as_slice()[..rows] {
        check_finite(value)?;
    }
    // Preserve the exact rank bound before roundoff can create an additional
    // scalar innovation after the available stochastic directions are exhausted.
    let observations = selected[..rows].iter().filter(|&&value| value).count();
    let sources = (0..columns)
        .filter(|&column| (0..rows).any(|row| selected[row] && observation[row][column] != 0.0))
        .take(observations)
        .count();
    if sources < observations {
        return Err(NumericalError::Singular);
    }
    output.delta.as_mut_slice().fill(0.0);
    output.gain.as_mut_slice().fill(0.0);
    let mut combinations = Factor::<M, G>::zero();
    let mut residual = *residual;
    if G != 0 {
        for row in 0..rows {
            combinations[row][row] = 1.0;
        }
    }
    for row in (0..rows).rev() {
        if !selected[row] {
            continue;
        }
        let (remaining, current) = observation.storage.data.split_at_mut(row);
        let pivot = &mut current[0][..columns];
        let innovation = ScalarInnovation::prepare(pivot, residual[row])?;
        for (state, source) in error.rows_mut().enumerate() {
            if considered[state] {
                continue;
            }
            let scalar_gain = innovation.update_row(pivot, &mut source[..columns])?;
            output.delta[state] += scalar_gain * residual[row];
            if G != 0 {
                for original in 0..rows {
                    output.gain[(state, original)] += scalar_gain * combinations[row][original];
                }
            }
        }
        for (other, source) in remaining.iter_mut().enumerate() {
            if !selected[other] {
                continue;
            }
            let total = innovation.project_row(pivot, &mut source[..columns])?;
            residual[other] -= total * residual[row];
            if G != 0 {
                for original in 0..rows {
                    combinations[other][original] -= total * combinations[row][original];
                }
            }
        }
        let scale = innovation.scale;
        if scale != 1.0 {
            for value in pivot {
                *value *= scale;
            }
        }
    }
    for &value in output.delta.as_slice().iter().chain(output.gain.as_slice()) {
        check_finite(value)?;
    }
    transform(&output.delta, error, columns)?;
    Udu::factor_into(error, columns, &mut output.covariance)
}

/// Prepared scalar innovation in the independent source coordinates of a
/// common-noise factor. The caller retains the prepared source row and this
/// small record until all later correlated observations have been projected.
///
/// A physical observation block may be gated first, then consumed one scalar
/// at a time without assembling a combined observation matrix. Keep the same
/// source-column order and apply prior innovations in their original order.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct ScalarInnovation {
    variance: f32,
    scale: f32,
    residual: f32,
}

impl ScalarInnovation {
    /// Prepares one finite nonzero source row and its residual. Very small
    /// pivots are scaled in place by an exact power of two. The prepared row
    /// must remain unchanged while this innovation is used.
    pub fn prepare(pivot: &mut [f32], residual: f32) -> Result<Self, NumericalError> {
        check_finite(residual)?;
        let mut variance = compensated_dot(pivot, pivot);
        check_finite(variance)?;
        if variance == 0.0 && pivot.iter().all(|&value| value == 0.0) {
            return Err(NumericalError::Singular);
        }
        let scale = if variance.is_normal() {
            1.0
        } else {
            let (scale, normalized_variance) = normalize_pivot_amplitudes(pivot)?;
            variance = normalized_variance;
            scale
        };
        Ok(Self {
            variance,
            scale,
            residual,
        })
    }

    // Apply one scalar gain to an error source row. Considered coordinates
    // never call this method; their source amplitudes remain unchanged.
    #[inline]
    fn update_row(self, pivot: &[f32], active: &mut [f32]) -> Result<f32, NumericalError> {
        let projection = compensated_dot(active, pivot) / self.variance;
        let gain = if self.scale == 1.0 {
            projection
        } else {
            projection / self.scale
        };
        check_finite(gain)?;
        if projection != 0.0 {
            for (value, &base) in active.iter_mut().zip(pivot.iter()) {
                *value -= projection * base;
            }
        }
        Ok(gain)
    }

    // Remove this innovation direction from a later observation. Twice
    // reorthogonalize just as in the full-factor scalar conditioner.
    #[inline]
    fn project_row(self, pivot: &[f32], active: &mut [f32]) -> Result<f32, NumericalError> {
        if exactly_dependent_rows(active, pivot) {
            return Err(NumericalError::Singular);
        }
        let mut total = 0.0;
        for _ in 0..2 {
            let projection = compensated_dot(active, pivot) / self.variance;
            check_finite(projection)?;
            total += projection;
            if projection != 0.0 {
                for (value, &base) in active.iter_mut().zip(pivot.iter()) {
                    *value -= projection * base;
                }
            }
        }
        let total = if self.scale == 1.0 {
            total
        } else {
            total / self.scale
        };
        check_finite(total)?;
        Ok(total)
    }

    /// Applies this scalar innovation to the error factor and accumulated mean
    /// correction. The caller supplies the same prepared row, and must have
    /// validated the active error source columns before the first update.
    pub fn condition<const N: usize, const C: usize>(
        self,
        pivot: &[f32],
        error: &mut Factor<N, C>,
        considered: &[bool; N],
        delta: &mut Vector<N>,
    ) -> Result<(), NumericalError> {
        if pivot.len() > C {
            return Err(NumericalError::InvalidDimension);
        }
        for (state, source) in error.rows_mut().enumerate() {
            if !considered[state] {
                let gain = self.update_row(pivot, &mut source[..pivot.len()])?;
                delta[state] += gain * self.residual;
                check_finite(delta[state])?;
            }
        }
        Ok(())
    }

    /// Projects a later correlated scalar row and its residual onto the
    /// complement of this innovation. The source row must still use the same
    /// common source columns and have the same length as the prepared pivot.
    pub fn orthogonalize(
        self,
        pivot: &[f32],
        other: &mut [f32],
        residual: &mut f32,
    ) -> Result<(), NumericalError> {
        if pivot.len() != other.len() {
            return Err(NumericalError::InvalidDimension);
        }
        let total = self.project_row(pivot, other)?;
        *residual -= total * self.residual;
        check_finite(*residual)
    }
}

// Called only for a finite, nonzero row whose direct squared norm is
// subnormal or underflows. Exact power-of-two amplitude normalization makes
// its working norm normal without rounding away any original component.
fn normalize_pivot_amplitudes(pivot: &mut [f32]) -> Result<(f32, f32), NumericalError> {
    let largest = pivot.iter().fold(0.0_f32, |a, x| a.max(x.abs()));
    let scale = f32::from_bits(largest.to_bits() & 0x7f80_0000).max(f32::MIN_POSITIVE);
    for value in pivot.iter_mut() {
        *value /= scale;
    }
    let variance = compensated_dot(pivot, pivot);
    check_finite(variance)?;
    Ok((scale, variance))
}

// Exact equality of products of finite binary32 values. Each integer
// significand has at most 24 bits, so their product fits in u64. Removing powers
// of two gives a canonical key without floating overflow or underflow.
fn finite_product_key(a: f32, b: f32) -> (u64, i32, u32) {
    fn parts(value: f32) -> (u32, i32) {
        let bits = value.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32;
        let significand = (bits & 0x7f_ffff) | if exponent == 0 { 0 } else { 1 << 23 };
        (significand, exponent.max(1) - 150)
    }
    let (am, ae) = parts(a);
    let (bm, be) = parts(b);
    let product = u64::from(am) * u64::from(bm);
    if product == 0 {
        return (0, 0, 0);
    }
    let shift = product.trailing_zeros();
    (
        product >> shift,
        ae + be + shift as i32,
        (a.to_bits() ^ b.to_bits()) & 0x8000_0000,
    )
}

// Inputs have already been checked for finiteness and equal active length.
// This certifies pair dependence only; it is not a general rank test.
fn exactly_dependent_rows(a: &[f32], b: &[f32]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let zero = |value: f32| value.to_bits() & 0x7fff_ffff == 0;
    let Some(anchor) = b.iter().position(|&value| !zero(value)) else {
        return true;
    };
    let (ap, bp) = (a[anchor], b[anchor]);
    if zero(ap) {
        return a.iter().all(|&value| zero(value));
    }
    let normal_anchor = ap.is_normal() && bp.is_normal();
    a.iter().zip(b).enumerate().all(|(column, (&ai, &bi))| {
        if column == anchor {
            return true;
        }
        if zero(ai) || zero(bi) {
            return zero(ai) && zero(bi);
        }
        // Cheaply reject unequal ordinary products. Integer keys certify all
        // survivors, including rounded equal products and subnormal operands.
        if normal_anchor && ai.is_normal() && bi.is_normal() && ai * bp != bi * ap {
            return false;
        }
        finite_product_key(ai, bp) == finite_product_key(bi, ap)
    })
}

/// Rejects a non-finite single-precision numerical value.
#[inline]
pub fn check_finite(value: f32) -> Result<(), NumericalError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(NumericalError::NonFinite)
    }
}

/// Computes a compensated dot product entirely in single precision.
///
/// # Panics
/// Panics if the slices have different lengths. NaN and infinity propagate.
#[inline]
pub fn compensated_dot(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len(), "dot product lengths differ");
    if left.len() < 16 {
        return compensated_sum(left.iter().zip(right).map(|(&a, &b)| a * b));
    }
    let mut sums = [0.0; 4];
    let mut corrections = [0.0; 4];
    let mut left_chunks = left.chunks_exact(4);
    let mut right_chunks = right.chunks_exact(4);
    for (a, b) in left_chunks.by_ref().zip(right_chunks.by_ref()) {
        for lane in 0..4 {
            let term = a[lane] * b[lane] - corrections[lane];
            let next = sums[lane] + term;
            corrections[lane] = (next - sums[lane]) - term;
            sums[lane] = next;
        }
    }
    let lanes = (0..4).flat_map(|lane| [sums[lane], -corrections[lane]]);
    let tail = left_chunks
        .remainder()
        .iter()
        .zip(right_chunks.remainder())
        .map(|(&a, &b)| a * b);
    let sum = compensated_sum(lanes.chain(tail));
    if sum.is_finite() {
        sum
    } else {
        // Interleaved signed products can have a finite serial sum even when
        // grouping one sign into a lane overflows. Retain that supported case.
        compensated_sum(left.iter().zip(right).map(|(&a, &b)| a * b))
    }
}

#[inline]
fn compensated_sum(terms: impl Iterator<Item = f32>) -> f32 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for product in terms {
        let term = product - compensation;
        let next = sum + term;
        compensation = (next - sum) - term;
        sum = next;
    }
    sum
}

#[inline]
fn validate_factor<const N: usize, const C: usize>(
    factor: &Factor<N, C>,
    rows: usize,
    columns: usize,
) -> Result<(), NumericalError> {
    if rows > N || columns > C {
        return Err(NumericalError::InvalidDimension);
    }
    for row in factor.rows().take(rows) {
        for &value in &row[..columns] {
            check_finite(value)?;
        }
    }
    Ok(())
}
