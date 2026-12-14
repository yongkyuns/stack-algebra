use stack_algebra::{matrix, vector, DecompositionError, Matrix};

#[test]
fn normalization_preserves_direction_and_shape() {
    let input = matrix![0.0_f64, 3.0, 0.0; 0.0, 0.0, -4.0];
    let normalized: Matrix<2, 3, f64> = input.try_normalize().unwrap();
    assert!((normalized.norm() - 1.0).abs() < 1e-14);
    assert!((normalized * 5.0 - input).norm() < 1e-14);
}

#[test]
fn normalization_rejects_zero_empty_and_nonfinite_values() {
    assert!(vector![0.0_f32; -0.0].try_normalize().is_none());
    assert!(Matrix::<0, 3, f64>::zeros().try_normalize().is_none());
    assert!(Matrix::<3, 0, f64>::zeros().try_normalize().is_none());
    assert!(Matrix::<0, 0, f64>::zeros().try_normalize().is_none());
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(vector![1.0_f64; invalid; 0.0].try_normalize().is_none());
    }
}

#[test]
fn normalization_handles_unrepresentable_norms_and_subnormals() {
    let large_f32 = matrix![f32::MAX, -f32::MAX; f32::MAX, f32::MAX];
    assert!(large_f32.norm().is_infinite());
    assert_eq!(
        large_f32.try_normalize().unwrap(),
        matrix![0.5_f32, -0.5; 0.5, 0.5]
    );
    let large_f64 = matrix![f64::MAX, -f64::MAX; f64::MAX, f64::MAX];
    assert!(large_f64.norm().is_infinite());
    assert_eq!(
        large_f64.try_normalize().unwrap(),
        matrix![0.5_f64, -0.5; 0.5, 0.5]
    );

    let small_f32 = vector![f32 => f32::from_bits(1); f32::from_bits(2); -f32::from_bits(2)];
    let unit_f32 = small_f32.try_normalize().unwrap();
    assert!((unit_f32 - vector![1.0_f32 / 3.0; 2.0 / 3.0; -2.0 / 3.0]).norm() < 1e-7);
    assert!((unit_f32.norm() - 1.0).abs() < 1e-7);

    let small_f64 = vector![f64 => f64::from_bits(1); f64::from_bits(2); -f64::from_bits(2)];
    let unit_f64 = small_f64.try_normalize().unwrap();
    assert!((unit_f64 - vector![1.0_f64 / 3.0; 2.0 / 3.0; -2.0 / 3.0]).norm() < 1e-15);
    assert!((unit_f64.norm() - 1.0).abs() < 1e-15);
}

#[test]
fn checked_solve_handles_pivoting_and_multiple_right_hand_sides() {
    let a = matrix![0.0_f64, 2.0, 1.0; 1.0, -2.0, -3.0; 4.0, 1.0, 1.0];
    let expected = matrix![1.0_f64, 2.0; 3.0, 0.0; -1.0, 4.0];
    let b = a * expected;
    let factor = a.try_partial_piv_lu().unwrap();
    for x in [a.try_solve(&b).unwrap(), factor.try_solve(&b).unwrap()] {
        assert!((x - expected).norm() < 1e-12);
        assert!((a * x - b).norm() < 1e-12);
    }
    // Reusing the same factor does not alter it or either input.
    let inverse = factor.try_inverse().unwrap();
    assert!((a * inverse - Matrix::eye()).norm() < 1e-12);
    assert!((a.try_inverse().unwrap() - inverse).norm() < 1e-12);
}

#[test]
fn checked_solve_does_not_impose_an_absolute_pivot_threshold() {
    let base_f64 = matrix![2.0_f64, 1.0; 1.0, 3.0];
    for scale in [1e-200, 1.0, 1e200] {
        let a = base_f64 * scale;
        let rhs = vector![4.0_f64; 7.0] * scale;
        let x = a.try_solve(&rhs).unwrap();
        assert!((x - vector![1.0_f64; 2.0]).norm() < 1e-12);
        assert!((a * a.try_inverse().unwrap() - Matrix::eye()).norm() < 1e-12);
    }
    let base_f32 = matrix![2.0_f32, 1.0; 1.0, 3.0];
    for scale in [1e-30, 1.0, 1e30] {
        let a = base_f32 * scale;
        let rhs = vector![4.0_f32; 7.0] * scale;
        let x = a.try_solve(&rhs).unwrap();
        assert!((x - vector![1.0_f32; 2.0]).norm() < 1e-6);
        assert!((a * a.try_inverse().unwrap() - Matrix::eye()).norm() < 1e-6);
    }
}

#[test]
fn checked_solve_reports_singular_pivots() {
    for a in [
        matrix![0.0_f64, 0.0; 0.0, 1.0],
        matrix![1.0_f64, 2.0; 2.0, 4.0],
    ] {
        // A finite LU decomposition remains usable for a singular determinant.
        let factor = a.try_partial_piv_lu().unwrap();
        assert_eq!(factor.determinant(), 0.0);
        assert_eq!(
            a.try_solve(&vector![0.0_f64; 0.0]),
            Err(DecompositionError::Singular)
        );
        assert_eq!(a.try_inverse(), Err(DecompositionError::Singular));
        assert_eq!(
            factor.try_solve(&vector![1.0_f64; 2.0]),
            Err(DecompositionError::Singular)
        );
        assert_eq!(factor.try_inverse(), Err(DecompositionError::Singular));
    }
}

#[test]
fn checked_solve_rejects_nonfinite_input_and_unchecked_factors() {
    let identity = Matrix::<2, 2, f64>::eye();
    let finite_rhs = vector![1.0_f64; 2.0];
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let a = matrix![1.0_f64, invalid; 0.0, 1.0];
        assert_eq!(a.try_solve(&finite_rhs), Err(DecompositionError::NonFinite));
        assert_eq!(a.try_inverse(), Err(DecompositionError::NonFinite));
        let unchecked = a.partial_piv_lu();
        assert_eq!(
            unchecked.try_solve(&finite_rhs),
            Err(DecompositionError::NonFinite)
        );
        assert_eq!(unchecked.try_inverse(), Err(DecompositionError::NonFinite));
        let rhs = vector![1.0_f64; invalid];
        assert_eq!(identity.try_solve(&rhs), Err(DecompositionError::NonFinite));
        assert_eq!(
            identity.partial_piv_lu().try_solve(&rhs),
            Err(DecompositionError::NonFinite)
        );
    }
}

#[test]
fn checked_solve_rejects_factor_and_result_overflow() {
    let a = matrix![f64::MAX, f64::MAX; -f64::MAX, f64::MAX];
    let overflowed = a.partial_piv_lu();
    // This finite input overflows a pivot to infinity. Checking only the
    // result misses it: unchecked division by that pivot produces finite zeros.
    assert!(overflowed.upper()[(1, 1)].is_infinite());
    assert!(overflowed.inverse().iter().all(|value| value.is_finite()));
    assert_eq!(
        a.try_solve(&vector![0.0_f64; 0.0]),
        Err(DecompositionError::NonFinite)
    );
    assert_eq!(a.try_inverse(), Err(DecompositionError::NonFinite));
    assert_eq!(overflowed.try_inverse(), Err(DecompositionError::NonFinite));
    assert_eq!(
        overflowed.try_solve(&Matrix::<2, 0, f64>::zeros()),
        Err(DecompositionError::NonFinite)
    );

    let finite_factors = matrix![1.0_f64, 0.0; -1.0, 1.0];
    // Forward substitution can also overflow while every factor stays finite.
    assert_eq!(
        finite_factors.try_solve(&vector![f64::MAX; f64::MAX]),
        Err(DecompositionError::NonFinite)
    );

    let tiny = matrix![f32 => f32::from_bits(1)];
    let factor = tiny.try_partial_piv_lu().unwrap();
    assert_eq!(
        tiny.try_solve(&vector![1.0_f32]),
        Err(DecompositionError::NonFinite)
    );
    assert_eq!(tiny.try_inverse(), Err(DecompositionError::NonFinite));
    assert_eq!(factor.try_inverse(), Err(DecompositionError::NonFinite));
    assert_eq!(
        factor.try_solve(&vector![0.0_f32]).unwrap(),
        vector![0.0_f32]
    );
}

#[test]
fn checked_solve_defines_empty_dimensions() {
    let empty = Matrix::<0, 0, f64>::eye();
    let empty_rhs = Matrix::<0, 2, f64>::zeros();
    assert_eq!(empty.try_solve(&empty_rhs).unwrap(), empty_rhs);
    assert_eq!(empty.try_inverse().unwrap(), empty);
    assert_eq!(empty.partial_piv_lu().try_inverse().unwrap(), empty);

    let no_columns = Matrix::<2, 0, f64>::zeros();
    assert_eq!(
        Matrix::<2, 2, f64>::eye().try_solve(&no_columns).unwrap(),
        no_columns
    );
    // A zero-column RHS does not bypass the factor's validity checks.
    assert_eq!(
        Matrix::<2, 2, f64>::zeros().try_solve(&no_columns),
        Err(DecompositionError::Singular)
    );
    assert_eq!(
        matrix![1.0_f64, f64::NAN; 0.0, 1.0]
            .partial_piv_lu()
            .try_solve(&no_columns),
        Err(DecompositionError::NonFinite)
    );
}
