use stack_algebra::covariance::condition_selected;
use stack_algebra::{Factor, NumericalError, Udu, Vector};

fn scaled_error<const N: usize, const C: usize>(source: &Factor<N, C>, factor: &Udu<N>) -> f64 {
    let expected: [[f64; N]; N] = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            (0..C)
                .map(|k| f64::from(source[i][k]) * f64::from(source[j][k]))
                .sum()
        })
    });
    let actual = factor.to_covariance();
    let mut maximum = 0.0_f64;
    for i in 0..N {
        for j in 0..N {
            let scale = (expected[i][i] * expected[j][j]).sqrt();
            let error = (f64::from(actual[(i, j)]) - expected[i][j]).abs();
            if scale == 0.0 {
                assert_eq!(error, 0.0);
            } else {
                maximum = maximum.max(error / scale);
            }
        }
    }
    maximum
}

fn triangular(wide: bool) -> Factor<21, 21> {
    Factor::from_fn(|row, column| {
        let scale = if wide {
            [1.0e-6, 1.0e-3, 1.0, 1.0e3, 1.0e6][row % 5]
        } else {
            1.0
        };
        if column < row || column % 4 == 0 {
            0.0
        } else if row == column {
            scale * (0.3 + 0.1 * row as f32)
        } else {
            scale * 0.01 * ((row * 3 + column) % 11) as f32
        }
    })
}

#[test]
fn structural_null_rows_do_not_discard_later_independent_directions() {
    for wide in [false, true] {
        let original = triangular(wide);
        let mut rows = original;
        let factor = Udu::from_full_factor_in_place(&mut rows).unwrap();
        for row in 0..21 {
            assert_eq!(factor.pivots()[row] == 0.0, row % 4 == 0, "row {row}");
        }
        let error = scaled_error(&original, &factor);
        assert!(error < 3.0e-6, "wide={wide}, scaled error={error}");
        println!("wide={wide}, max_scaled_error={error:e}");
    }
}

#[test]
fn subnormal_roundoff_pivot_preserves_large_covariance_amplitudes() {
    let p = [f32::from_bits(0x3f11_eb84), f32::from_bits(0xbe05_1eb8)];
    for exponent in [-46, -45, -20, 0, 20] {
        let lower_scale = 2.0_f32.powi(exponent);
        for upper_scale in [2.0_f32.powi(-20), 1.0, 2.0_f32.powi(20)] {
            for reverse in [false, true] {
                let original = Factor::<3, 2>::from_fn(|row, column| {
                    let column = if reverse { 1 - column } else { column };
                    match row {
                        0 => {
                            if column == 1 {
                                upper_scale
                            } else {
                                0.0
                            }
                        }
                        1 => 3.0 * (p[column] * lower_scale),
                        _ => p[column] * lower_scale,
                    }
                });
                let mut rows = original;
                let factor = Udu::from_full_factor_in_place(&mut rows).unwrap();
                let error = scaled_error(&original, &factor);
                assert!(
                    error < 3.0e-6,
                    "exponent={exponent}, upper={upper_scale}, reverse={reverse}, error={error:e}"
                );
            }
        }
    }
}

#[test]
fn scaling_recovers_a_representable_sum_of_underflowed_squares() {
    let amplitude = 2.0_f32.powi(-75);
    let mut rows = Factor::<1, 4>::from_fn(|_, _| amplitude);
    let factor = Udu::from_full_factor_in_place(&mut rows).unwrap();
    assert_eq!(factor.pivots()[0], f32::from_bits(2));
    for value in rows[0] {
        assert_eq!(value, amplitude);
    }
    let mut unrepresentable = Factor::<1, 1>::from_fn(|_, _| amplitude);
    assert_eq!(
        Udu::from_full_factor_in_place(&mut unrepresentable),
        Err(NumericalError::UnrepresentableCovariance)
    );
}

#[test]
fn support_bounds_ignore_column_order_and_inactive_padding() {
    for wide in [false, true] {
        let source = triangular(wide);
        for multiplier in [1, 3, 7, 17] {
            let mut rows = Factor::<23, 33>::from_fn(|row, column| {
                if row >= 21 || column >= 29 {
                    f32::INFINITY
                } else {
                    0.0
                }
            });
            for row in 0..21 {
                for column in 0..21 {
                    rows[row][(column * multiplier + 5) % 29] =
                        source[row][column] * if column % 2 == 0 { -1.0 } else { 1.0 };
                }
            }
            let mut factor = Udu::zero();
            Udu::factor_leading_into(&mut rows, 29, 21, &mut factor).unwrap();
            assert!(rows
                .rows()
                .skip(21)
                .flatten()
                .all(|value| value.is_infinite()));
            assert!(rows
                .rows()
                .all(|row| row[29..].iter().all(|value| value.is_infinite())));
            assert_eq!(factor.pivots()[21], 0.0);
            assert_eq!(factor.pivots()[22], 0.0);
            let covariance = factor.to_covariance();
            for i in 0..21 {
                assert_eq!(factor.pivots()[i] == 0.0, i % 4 == 0);
                for j in 0..21 {
                    let expected: f64 = (0..21)
                        .map(|k| f64::from(source[i][k]) * f64::from(source[j][k]))
                        .sum();
                    let di: f64 = source[i].iter().map(|&x| f64::from(x).powi(2)).sum();
                    let dj: f64 = source[j].iter().map(|&x| f64::from(x).powi(2)).sum();
                    assert!(
                        (f64::from(covariance[(i, j)]) - expected).abs()
                            <= 3.0e-6 * (di * dj).sqrt()
                    );
                }
            }
        }
    }
}

#[test]
fn complete_reorthogonalization_preserves_dense_dependent_covariances() {
    for offset in 0..16 {
        for wide in [false, true] {
            // Three integer basis rows mixed into nine rows and six dense
            // source columns. All sums and power-of-two row scalings are exact.
            let original = Factor::<9, 6>::from_fn(|row, column| {
                let value = (0..3)
                    .map(|k| {
                        (((row * 3 + k * 5 + offset) % 11) as f32 - 5.0)
                            * (((column * 7 + k * 3 + offset) % 13) as f32 - 6.0)
                    })
                    .sum::<f32>()
                    / 16.0;
                let scale = if wide {
                    2.0_f32.powi([-40, -20, 0, 20, 40][row % 5])
                } else {
                    1.0
                };
                value * scale
            });
            let mut rows = original;
            let factor = Udu::from_full_factor_in_place(&mut rows).unwrap();
            let error = scaled_error(&original, &factor);
            assert!(
                error < 3.0e-6,
                "offset={offset}, wide={wide}, error={error:e}"
            );
        }
    }
}

#[test]
fn exactly_proportional_observations_cannot_remove_a_second_direction() {
    let p = [f32::from_bits(0x3f11_eb84), f32::from_bits(0xbe05_1eb8)];
    let cases = [
        [[3.0 * p[0], 3.0 * p[1], 0.0], [p[0], p[1], -0.0]],
        [[9.0, -21.0, 33.0], [15.0, -35.0, 55.0]],
        [[-0.0, 3.0, -6.0], [0.0, -5.0, 10.0]],
        [
            [3.0 * f32::from_bits(512), 3.0, -3.0 * 2.0_f32.powi(-80)],
            [f32::from_bits(512), 1.0, -2.0_f32.powi(-80)],
        ],
    ];
    for pair in cases {
        for reverse in [false, true] {
            let observation = Factor::<2, 4>::from_fn(|row, column| {
                if column == 3 {
                    f32::INFINITY
                } else {
                    pair[if reverse { 1 - row } else { row }][column]
                }
            });
            let mut error = Factor::<3, 4>::from_fn(|row, column| {
                if column == 3 {
                    f32::INFINITY
                } else if row == column {
                    1.0
                } else {
                    0.0
                }
            });
            assert!(
                matches!(
                    condition_selected(
                        &mut error,
                        &observation,
                        &Vector::zeros(),
                        2,
                        3,
                        &[true; 2],
                        &[false; 3]
                    ),
                    Err(NumericalError::Singular)
                ),
                "pair={pair:?}, reverse={reverse}"
            );
            assert!(error.rows().all(|row| row[3].is_infinite()));
        }
    }
}

#[test]
fn exact_pair_guard_keeps_small_independent_directions_and_selection() {
    // One ULP changes a genuinely independent source coordinate. There is no
    // relative rank cutoff: even this close pair must remain usable.
    let observation = Factor::<2, 3>::from_fn(|row, column| match (row, column) {
        (0, 0) => 1.0,
        (0, 1) => f32::from_bits(1.0_f32.to_bits() + 1),
        (1, 0 | 1) => 1.0,
        _ => 0.0,
    });
    let mut error = Factor::<1, 3>::from_fn(|_, column| if column == 2 { 1.0 } else { 0.0 });
    let result = condition_selected(
        &mut error,
        &observation,
        &Vector::zeros(),
        2,
        3,
        &[true; 2],
        &[false],
    )
    .unwrap();
    assert_eq!(result.covariance.variances()[0], 1.0);

    let duplicate = Factor::<2, 3>::from_fn(|row, column| {
        [3.0, 7.0, 11.0][column] * if row == 0 { 3.0 } else { 5.0 }
    });
    let mut error = Factor::<1, 3>::zero();
    assert!(condition_selected(
        &mut error,
        &duplicate,
        &Vector::zeros(),
        2,
        3,
        &[true, false],
        &[false]
    )
    .is_ok());
}

#[test]
fn tiny_observations_preserve_physical_gain_mean_and_considered_covariance() {
    for amplitude in [1.0e-20, 1.0e-22, 3.0e-23, 2.0_f32.powi(-75), 1.0e-30] {
        let mut error = Factor::<2, 3>::from_fn(|row, column| {
            if (row == 0 && column == 0) || (row == 1 && column != 0) {
                1.0
            } else {
                0.0
            }
        });
        let observation =
            Factor::<1, 3>::from_fn(|_, column| if column < 2 { amplitude } else { 0.0 });
        let result = condition_selected(
            &mut error,
            &observation,
            &Vector::from_array([amplitude]),
            1,
            3,
            &[true],
            &[false, true],
        )
        .unwrap();
        assert!((result.gain[(0, 0)] * amplitude - 0.5).abs() < 2.0e-6);
        assert!((result.delta[0] - 0.5).abs() < 2.0e-6);
        assert_eq!(result.gain[(1, 0)], 0.0);
        assert_eq!(result.delta[1], 0.0);
        let covariance = result.covariance.to_covariance();
        for (actual, expected) in [
            (covariance[(0, 0)], 0.5),
            (covariance[(1, 1)], 2.0),
            (covariance[(0, 1)], -0.5),
        ] {
            assert!(
                (actual - expected).abs() < 2.0e-6,
                "amplitude={amplitude}, actual={actual}, expected={expected}"
            );
        }
    }
}

#[test]
fn correlated_tiny_observations_keep_original_residual_and_gain_units() {
    for scales in [
        [3.0e-23, 1.0e-22],
        [1.0, 1.0e-22],
        [1.0e-22, 1.0],
        [1.0e-30, 1.0e-22],
    ] {
        let mut error =
            Factor::<3, 3>::from_fn(|row, column| if row == column { 1.0 } else { 0.0 });
        let observation = Factor::<2, 3>::from_fn(|row, column| {
            if column == row || column == 2 {
                scales[row]
            } else {
                0.0
            }
        });
        let result = condition_selected(
            &mut error,
            &observation,
            &Vector::from_array(scales),
            2,
            3,
            &[true; 2],
            &[false; 3],
        )
        .unwrap();
        let expected_gain = [
            [2.0 / 3.0, -1.0 / 3.0],
            [-1.0 / 3.0, 2.0 / 3.0],
            [1.0 / 3.0, 1.0 / 3.0],
        ];
        for row in 0..3 {
            for column in 0..2 {
                assert!(
                    (result.gain[(row, column)] * scales[column] - expected_gain[row][column])
                        .abs()
                        < 2.0e-6
                );
            }
            assert!(
                (result.delta[row] - if row == 2 { 2.0 / 3.0 } else { 1.0 / 3.0 }).abs() < 2.0e-6
            );
        }
        let covariance = result.covariance.to_covariance();
        for row in 0..3 {
            for column in 0..3 {
                let expected = if (row == 2) != (column == 2) {
                    -1.0 / 3.0
                } else {
                    1.0 / 3.0
                };
                assert!((covariance[(row, column)] - expected).abs() < 2.0e-6);
            }
        }
    }
}
