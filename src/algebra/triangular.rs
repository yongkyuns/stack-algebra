use crate::{Matrix, MatrixRead, MatrixScalar, MatrixWrite, Real};

const COLUMN_UPDATE_MIN_DIM: usize = 16;

/// Lower-triangular view of a fixed-size square matrix.
///
/// The view borrows the matrix and ignores entries above the diagonal. Use
/// [`Matrix::lower_triangular`] to create one without copying data.
///
/// # Examples
///
/// ```
/// use stack_algebra::matrix;
///
/// let lower = matrix![2.0_f64, 0.0; 1.0, 3.0];
/// let rhs = matrix![2.0_f64; 7.0];
/// let x = lower.lower_triangular().solve(&rhs);
/// assert!((lower.lower_triangular().matrix() * x - rhs).norm() < 1.0e-12);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct LowerTriangular<'a, const D: usize, T> {
    matrix: &'a Matrix<D, D, T>,
}

impl<'a, const D: usize, T: Real + MatrixScalar> LowerTriangular<'a, D, T> {
    /// Solves `L * X = B` and returns an owned solution.
    #[inline]
    pub fn solve<const P: usize>(&self, rhs: &Matrix<D, P, T>) -> Matrix<D, P, T> {
        let mut solution = *rhs;
        self.solve_in_place(&mut solution);
        solution
    }

    /// Solves `L * X = B` into a caller-provided output matrix.
    #[inline]
    pub fn solve_into<const P: usize>(&self, rhs: &Matrix<D, P, T>, output: &mut Matrix<D, P, T>) {
        *output = *rhs;
        self.solve_in_place(output);
    }

    /// Solves `L * X = B` in place.
    #[inline]
    pub fn solve_in_place<const P: usize>(&self, rhs: &mut Matrix<D, P, T>) {
        if P > 1 && D >= COLUMN_UPDATE_MIN_DIM {
            self.solve_column_update(rhs);
            return;
        }

        for column in 0..P {
            for row in 0..D {
                let mut value = rhs[(row, column)];
                for previous in 0..row {
                    value = value - self.matrix[(row, previous)] * rhs[(previous, column)];
                }
                rhs[(row, column)] = value / self.matrix[(row, row)];
            }
        }
    }

    #[inline(never)]
    fn solve_column_update<const P: usize>(&self, rhs: &mut Matrix<D, P, T>) {
        for row in 0..D {
            let diagonal = self.matrix[(row, row)];
            for column in 0..P {
                rhs[(row, column)] = rhs[(row, column)] / diagonal;
            }

            for next in (row + 1)..D {
                let factor = self.matrix[(next, row)];
                for column in 0..P {
                    let solved = rhs[(row, column)];
                    let value = rhs[(next, column)] - factor * solved;
                    rhs[(next, column)] = value;
                }
            }
        }
    }

    /// Computes `L * X` into a caller-provided output matrix.
    #[inline]
    pub fn mul_into<const P: usize>(&self, rhs: &Matrix<D, P, T>, output: &mut Matrix<D, P, T>) {
        for column in 0..P {
            for row in 0..D {
                let mut value = T::zero();
                for shared in 0..=row {
                    value = value + self.matrix[(row, shared)] * rhs[(shared, column)];
                }
                output[(row, column)] = value;
            }
        }
    }

    /// Returns the underlying matrix.
    #[inline]
    pub fn matrix(&self) -> &'a Matrix<D, D, T> {
        self.matrix
    }
}

/// Upper-triangular view of a fixed-size square matrix.
///
/// The view borrows the matrix and ignores entries below the diagonal. Use
/// [`Matrix::upper_triangular`] to create one without copying data.
#[derive(Clone, Copy, Debug)]
pub struct UpperTriangular<'a, const D: usize, T> {
    matrix: &'a Matrix<D, D, T>,
}

impl<'a, const D: usize, T: Real + MatrixScalar> UpperTriangular<'a, D, T> {
    /// Computes `lhs * U` directly into a matrix-shaped output view.
    ///
    /// Entries below the upper triangle are ignored. Exact zero columns avoid
    /// arithmetic while still overwriting every output entry in that column.
    #[inline]
    pub fn premul_into<const R: usize>(
        &self,
        lhs: &impl MatrixRead<R, D, T>,
        output: &mut impl MatrixWrite<R, D, T>,
    ) {
        // Preserve the established full-width loop. Delegating to the prefix
        // loop increased linked Cortex-M code for existing callers.
        for column in 0..D {
            let zero = (0..=column).all(|k| self.matrix[(k, column)] == T::zero());
            for row in 0..R {
                let mut value = T::zero();
                if !zero {
                    for shared in 0..=column {
                        value =
                            value + *lhs.get_in_bounds(row, shared) * self.matrix[(shared, column)];
                    }
                }
                *output
                    .get_mut(row, column)
                    .expect("output coordinate is in bounds") = value;
            }
        }
    }

    /// Computes `[lhs, 0] * U` without storing or multiplying the trailing zeros.
    ///
    /// The number of stored columns `K` cannot exceed `D`. All `D` output columns
    /// are retained, including correlations with the omitted input coordinates.
    /// The prefix bound is checked at compile time:
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    ///
    /// let upper = Matrix::<2, 2>::eye();
    /// let lhs = Matrix::<1, 3>::zeros();
    /// let mut output = Matrix::<1, 2>::zeros();
    /// upper.upper_triangular().premul_prefix_into(&lhs, &mut output);
    /// ```
    #[inline]
    pub fn premul_prefix_into<const R: usize, const K: usize>(
        &self,
        lhs: &impl MatrixRead<R, K, T>,
        output: &mut impl MatrixWrite<R, D, T>,
    ) {
        const {
            assert!(K <= D);
        }
        for column in 0..D {
            let end = K.min(column + 1);
            let zero = (0..end).all(|k| self.matrix[(k, column)] == T::zero());
            for row in 0..R {
                let mut value = T::zero();
                if !zero {
                    for shared in 0..end {
                        value =
                            value + *lhs.get_in_bounds(row, shared) * self.matrix[(shared, column)];
                    }
                }
                *output
                    .get_mut(row, column)
                    .expect("output coordinate is in bounds") = value;
            }
        }
    }

    /// Computes a packed two-range left product with an upper-triangular factor.
    ///
    /// The first `SPLIT` columns of `lhs` correspond to `FIRST..FIRST+SPLIT`
    /// of the full left matrix; its remaining columns start at `SECOND`.
    /// All other columns are structural zeros. All `D` output columns are retained.
    /// Both ranges must be ordered, disjoint and within `0..D`; these bounds
    /// are checked at compile time:
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    ///
    /// let upper = Matrix::<4, 4>::eye();
    /// let lhs = Matrix::<1, 3>::zeros();
    /// let mut output = Matrix::<1, 4>::zeros();
    /// // Ranges 1..3 and 2..3 overlap.
    /// upper.upper_triangular().premul_split_into::<1, 3, 1, 2, 2>(&lhs, &mut output);
    /// ```
    #[inline]
    pub fn premul_split_into<
        const R: usize,
        const K: usize,
        const FIRST: usize,
        const SPLIT: usize,
        const SECOND: usize,
    >(
        &self,
        lhs: &impl MatrixRead<R, K, T>,
        output: &mut impl MatrixWrite<R, D, T>,
    ) {
        const {
            assert!(SPLIT <= K);
            assert!(FIRST <= SECOND && SPLIT <= SECOND - FIRST);
            assert!(SECOND <= D && K - SPLIT <= D - SECOND);
        }
        for column in 0..D {
            let first_count = column.saturating_add(1).saturating_sub(FIRST).min(SPLIT);
            let second_count = column
                .saturating_add(1)
                .saturating_sub(SECOND)
                .min(K - SPLIT);
            for row in 0..R {
                let mut value = T::zero();
                for k in 0..first_count {
                    value = value + *lhs.get_in_bounds(row, k) * self.matrix[(FIRST + k, column)];
                }
                for k in 0..second_count {
                    value = value
                        + *lhs.get_in_bounds(row, SPLIT + k) * self.matrix[(SECOND + k, column)];
                }
                *output
                    .get_mut(row, column)
                    .expect("output coordinate is in bounds") = value;
            }
        }
    }

    /// Solves `U * X = B` and returns an owned solution.
    #[inline]
    pub fn solve<const P: usize>(&self, rhs: &Matrix<D, P, T>) -> Matrix<D, P, T> {
        let mut solution = *rhs;
        self.solve_in_place(&mut solution);
        solution
    }

    /// Solves `U * X = B` into a caller-provided output matrix.
    #[inline]
    pub fn solve_into<const P: usize>(&self, rhs: &Matrix<D, P, T>, output: &mut Matrix<D, P, T>) {
        *output = *rhs;
        self.solve_in_place(output);
    }

    /// Solves `U * X = B` in place.
    #[inline]
    pub fn solve_in_place<const P: usize>(&self, rhs: &mut Matrix<D, P, T>) {
        if D >= COLUMN_UPDATE_MIN_DIM {
            self.solve_column_update(rhs);
            return;
        }

        for column in 0..P {
            for row in (0..D).rev() {
                let mut value = rhs[(row, column)];
                for next in (row + 1)..D {
                    value = value - self.matrix[(row, next)] * rhs[(next, column)];
                }
                rhs[(row, column)] = value / self.matrix[(row, row)];
            }
        }
    }

    #[inline(never)]
    fn solve_column_update<const P: usize>(&self, rhs: &mut Matrix<D, P, T>) {
        for row in (0..D).rev() {
            let diagonal = self.matrix[(row, row)];
            for column in 0..P {
                rhs[(row, column)] = rhs[(row, column)] / diagonal;
            }

            for previous in 0..row {
                let factor = self.matrix[(previous, row)];
                for column in 0..P {
                    let solved = rhs[(row, column)];
                    let value = rhs[(previous, column)] - factor * solved;
                    rhs[(previous, column)] = value;
                }
            }
        }
    }

    /// Computes `U * X` into a caller-provided output matrix.
    #[inline]
    pub fn mul_into<const P: usize>(&self, rhs: &Matrix<D, P, T>, output: &mut Matrix<D, P, T>) {
        for column in 0..P {
            for row in 0..D {
                let mut value = T::zero();
                for shared in row..D {
                    value = value + self.matrix[(row, shared)] * rhs[(shared, column)];
                }
                output[(row, column)] = value;
            }
        }
    }

    /// Returns the underlying matrix.
    #[inline]
    pub fn matrix(&self) -> &'a Matrix<D, D, T> {
        self.matrix
    }
}

impl<const D: usize, T: Real + MatrixScalar> Matrix<D, D, T> {
    /// Creates a lower-triangular view of this matrix.
    #[inline]
    pub fn lower_triangular(&self) -> LowerTriangular<'_, D, T> {
        LowerTriangular { matrix: self }
    }

    /// Creates an upper-triangular view of this matrix.
    #[inline]
    pub fn upper_triangular(&self) -> UpperTriangular<'_, D, T> {
        UpperTriangular { matrix: self }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use crate::{matrix, Matrix};

    fn assert_lower_reconstructs<const P: usize>(rhs: Matrix<3, P, f64>) {
        let lower = matrix![2.0_f64, 0.0, 0.0; 3.0, 4.0, 0.0; -1.0, 2.0, 5.0];
        let solution = lower.lower_triangular().solve(&rhs);
        let mut reconstructed = Matrix::<3, P, f64>::zeros();
        lower
            .lower_triangular()
            .mul_into(&solution, &mut reconstructed);
        assert_relative_eq!(reconstructed, rhs, epsilon = 1e-12, max_relative = 1e-12);
    }

    fn assert_upper_reconstructs<const P: usize>(rhs: Matrix<3, P, f64>) {
        let upper = matrix![2.0_f64, -1.0, 3.0; 0.0, 4.0, 2.0; 0.0, 0.0, 5.0];
        let mut solution = rhs;
        upper.upper_triangular().solve_in_place(&mut solution);

        let mut reconstructed = Matrix::<3, P, f64>::zeros();
        upper
            .upper_triangular()
            .mul_into(&solution, &mut reconstructed);
        assert_relative_eq!(reconstructed, rhs, epsilon = 1e-12, max_relative = 1e-12);
    }

    #[test]
    fn lower_view_solves_and_multiplies_single_rhs() {
        assert_lower_reconstructs(Matrix::<3, 1, f64>::from_rows([[2.0], [11.0], [7.0]]));
    }

    #[test]
    fn lower_view_solves_and_multiplies_multiple_rhs() {
        assert_lower_reconstructs(Matrix::<3, 4, f64>::from_rows([
            [2.0, 4.0, -1.0, 3.0],
            [11.0, 6.0, 5.0, -2.0],
            [7.0, 13.0, 9.0, 8.0],
        ]));
    }

    #[test]
    fn upper_view_solves_in_place_single_rhs() {
        assert_upper_reconstructs(Matrix::<3, 1, f64>::from_rows([[7.0], [12.0], [10.0]]));
    }

    #[test]
    fn upper_view_solves_in_place_multiple_rhs() {
        assert_upper_reconstructs(Matrix::<3, 4, f64>::from_rows([
            [7.0, 4.0, -2.0, 9.0],
            [12.0, 8.0, 3.0, -1.0],
            [10.0, 15.0, 5.0, 20.0],
        ]));
    }

    #[test]
    fn column_update_paths_reconstruct_large_multi_rhs_systems() {
        let lower = Matrix::<16, 16, f64>::from_fn(|row, column| {
            if row < column {
                0.0
            } else if row == column {
                4.0 + row as f64 * 0.01
            } else {
                ((row + column) % 5 + 1) as f64 * 0.01
            }
        });
        let upper = Matrix::<16, 16, f64>::from_fn(|row, column| {
            if row > column {
                0.0
            } else if row == column {
                4.0 + row as f64 * 0.01
            } else {
                ((row + column) % 5 + 1) as f64 * 0.01
            }
        });
        let rhs = Matrix::<16, 4, f64>::from_fn(|row, column| {
            (row + 1) as f64 * 0.25 + column as f64 * 0.5
        });

        let lower_solution = lower.lower_triangular().solve(&rhs);
        let mut lower_reconstructed = Matrix::<16, 4, f64>::zeros();
        lower
            .lower_triangular()
            .mul_into(&lower_solution, &mut lower_reconstructed);
        assert_relative_eq!(
            lower_reconstructed,
            rhs,
            epsilon = 1e-12,
            max_relative = 1e-12
        );

        let upper_solution = upper.upper_triangular().solve(&rhs);
        let mut upper_reconstructed = Matrix::<16, 4, f64>::zeros();
        upper
            .upper_triangular()
            .mul_into(&upper_solution, &mut upper_reconstructed);
        assert_relative_eq!(
            upper_reconstructed,
            rhs,
            epsilon = 1e-12,
            max_relative = 1e-12
        );
    }
}
