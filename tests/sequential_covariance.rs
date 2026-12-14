use stack_algebra::covariance::{
    compensated_dot as dot, condition_selected, condition_selected_in_place_into, Conditioned,
};
use stack_algebra::{Factor, Matrix, NumericalError, Udu, Vector};

const ERROR_DIM: usize = 21;
const MAX_OBSERVATIONS: usize = 10;

#[test]
fn identical_rows_and_exact_observations_keep_exact_zero_uncertainty() {
    let source = [6.732_031_3_f32, 2.669_014_5, 0.964_943_35];
    for scale in [1.0, -1.0, 2.0, 0.5, -4.0] {
        let observations = Factor::<2, 3>::from_fn(|row, column| {
            source[column] * if row == 0 { scale } else { 1.0 }
        });
        let mut duplicate = observations;
        let factor = Udu::from_factor_in_place(&mut duplicate, 3).unwrap();
        assert_eq!(
            factor.pivots()[0],
            0.0,
            "dependent rows must retain their exact rank"
        );

        let mut error = Factor::<1, 3>::from_fn(|_, column| source[column]);
        let observation = Factor::<1, 3>::from_fn(|_, column| scale * source[column]);
        let result = condition_selected(
            &mut error,
            &observation,
            &Vector::from_array([scale]),
            1,
            3,
            &[true],
            &[false],
        )
        .unwrap();
        assert_eq!(result.gain[(0, 0)], 1.0 / scale);
        assert_eq!(result.delta[0], 1.0);
        assert_eq!(result.covariance.pivots()[0], 0.0);

        let mut error = Factor::<1, 3>::from_fn(|_, column| source[column]);
        assert!(matches!(
            condition_selected(
                &mut error,
                &observations,
                &Vector::from_array([scale, 1.0]),
                2,
                3,
                &[true; 2],
                &[false]
            ),
            Err(NumericalError::Singular)
        ));
    }
}

#[test]
fn direct_covariance_and_leading_factor_respect_active_dimensions() {
    let source = Factor::from_fn(|row, column| match (row, column) {
        (0, 0) => 2.0,
        (1, 0) => 0.5,
        (1, 2) => 1.0,
        (_, 3) => f32::INFINITY,
        _ => 0.0,
    });
    let source: Factor<2, 4> = source;
    assert_eq!(
        source.covariance(3).unwrap(),
        stack_algebra::mat![f32 => 4.0, 1.0; 1.0, 1.25]
    );
    assert_eq!(source.covariance(0).unwrap(), Matrix::zeros());
    assert_eq!(source.covariance(4), Err(NumericalError::NonFinite));
    assert_eq!(source.covariance(5), Err(NumericalError::InvalidDimension));
    let mut padded = Factor::<3, 4>::from_fn(|row, column| {
        if row < 2 {
            source[row][column]
        } else {
            f32::INFINITY
        }
    });
    let mut covariance = Udu::zero();
    Udu::factor_leading_into(&mut padded, 3, 2, &mut covariance).unwrap();
    assert_eq!(covariance.pivots()[2], 0.0);
    assert!(padded[2].iter().all(|value| value.is_infinite()));
    assert!(padded.rows().all(|row| row[3].is_infinite()));
    let actual = covariance.to_covariance();
    let expected = source.covariance(3).unwrap();
    for row in 0..2 {
        for column in 0..2 {
            assert!((actual[(row, column)] - expected[(row, column)]).abs() < 2.0e-6);
        }
    }
}

#[test]
fn right_triangular_product_writes_a_view_and_ignores_lower_entries() {
    let upper =
        stack_algebra::mat![f32 => 2.0, 0.0, 0.5; f32::NAN, 0.0, -0.3; f32::NAN, f32::NAN, 0.0];
    let lhs = stack_algebra::mat![f32 => 1.0, 2.0, 3.0; -1.0, 4.0, 0.2];
    let mut output = Factor::<2, 5>::from_fn(|_, _| 99.0);
    upper
        .upper_triangular()
        .premul_into(&lhs, &mut output.block_mut_at::<2, 3, 0, 1>());
    let expected = lhs * stack_algebra::mat![f32 => 2.0, 0.0, 0.5; 0.0, 0.0, -0.3; 0.0, 0.0, 0.0];
    assert_eq!(output.block_at::<2, 3, 0, 1>().to_matrix(), expected);
    for row in output.rows() {
        assert_eq!(row[0], 99.0);
        assert_eq!(row[4], 99.0);
    }
}

#[test]
fn compensated_lanes_retain_precision_and_finite_interleaved_extremes() {
    for size in [0, 1, 3, 15, 16, 17, 41, 65] {
        let scales = [
            9.094947e-13_f32,
            9.536743e-7,
            1.0,
            1048576.0,
            1099511627776.0,
        ];
        let left: [f32; 65] = core::array::from_fn(|i| scales[i % 5]);
        let right: [f32; 65] = core::array::from_fn(|i| {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            sign * (1.0 + (i % 7) as f32 * 9.536743e-7) / scales[i % 5]
        });
        let expected: f64 = (0..size)
            .map(|i| f64::from(left[i]) * f64::from(right[i]))
            .sum();
        let result = f64::from(dot(&left[..size], &right[..size]));
        assert!((result - expected).abs() <= 2.0e-7 * size as f64);
    }
    let interleaved: [f32; 64] = core::array::from_fn(|i| match i % 4 {
        0 => 1.0e38,
        1 => -1.0e38,
        2 => 1.0,
        _ => -1.0,
    });
    assert_eq!(dot(&interleaved, &[1.0; 64]), 0.0);
}

#[test]
fn gainless_conditioning_and_factor_transform_preserve_the_full_posterior() {
    let error = Factor::from_view(&stack_algebra::mat![f32 =>
        1.0, 0.2, -0.1, 0.0, 0.0;
        0.1, 0.8, 0.2, 0.0, 0.0;
        0.0, 0.3, 0.7, 0.0, 0.0;
    ]);
    let observation = Factor::from_view(&stack_algebra::mat![f32 =>
        0.8, 0.4, 0.1, 0.3, 0.0;
        0.2, 0.1, 0.7, 0.1, 0.4;
    ]);
    let residual = Vector::from_array([0.3, -0.2]);
    let considered = [false, true, false];
    let mut scratch = error;
    let full = condition_selected(
        &mut scratch,
        &observation,
        &residual,
        2,
        5,
        &[true; 2],
        &considered,
    )
    .unwrap();
    let mut error = error;
    let mut observation = observation;
    let mut output = Conditioned::<3, 0>::zero();
    let map = stack_algebra::mat![f32 => 1.0, 0.2, 0.0; 0.0, 1.0, 0.0; -0.1, 0.0, 1.0];
    condition_selected_in_place_into(
        &mut error,
        &mut observation,
        &residual,
        2,
        5,
        &[true; 2],
        &considered,
        &mut output,
        |_, factor, columns| {
            for column in 0..columns {
                let old = Vector::<3>::from_fn(|row, _| factor[row][column]);
                let projected = map * old;
                for row in 0..3 {
                    factor[row][column] = projected[row];
                }
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(output.delta, full.delta);
    assert_eq!(output.delta[1], 0.0);
    let reference = map.cast::<f64>()
        * full.covariance.to_covariance().cast::<f64>()
        * map.cast::<f64>().transpose();
    for (actual, expected) in output
        .covariance
        .to_covariance()
        .iter()
        .zip(reference.iter())
    {
        assert!((f64::from(*actual) - expected).abs() < 2.0e-6);
    }
}

#[test]
fn scalar_conditioning_rejects_exhausted_sources_and_validates_before_writes() {
    let mut error = Factor::from_view(&stack_algebra::mat![f32 => 1.0, 0.0; 0.0, 1.0]);
    let mut observation =
        Factor::from_view(&stack_algebra::mat![f32 => 0.26, 0.7; -0.31, 0.6; 0.77, 0.41]);
    let residual = Vector::from_array([0.1, 0.2, 0.3]);
    let original_error = error;
    let original_observation = observation;
    let mut output = Conditioned::<2, 0>::zero();
    output.delta = Vector::from_array([5.0, 6.0]);
    let result = condition_selected_in_place_into(
        &mut error,
        &mut observation,
        &residual,
        3,
        2,
        &[true; 3],
        &[false; 2],
        &mut output,
        |_, _, _| panic!("invalid input must not reach transform"),
    );
    assert_eq!(result, Err(NumericalError::Singular));
    assert_eq!(error, original_error);
    assert_eq!(observation, original_observation);
    assert_eq!(output.delta, Vector::from_array([5.0, 6.0]));
    observation[0][0] = f32::INFINITY;
    let original_observation = observation;
    let result = condition_selected_in_place_into(
        &mut error,
        &mut observation,
        &residual,
        3,
        2,
        &[true, true, false],
        &[false; 2],
        &mut output,
        |_, _, _| panic!("invalid input must not reach transform"),
    );
    assert_eq!(result, Err(NumericalError::NonFinite));
    assert_eq!(error, original_error);
    assert_eq!(observation, original_observation);
    assert_eq!(output.delta, Vector::from_array([5.0, 6.0]));
}

#[test]
fn tiny_scalar_pivot_can_have_finite_gain_with_an_infinite_reciprocal() {
    let mut error = Factor::from_view(&stack_algebra::mat![f32 => 1.0, 0.0]);
    let observation = Factor::from_view(&stack_algebra::mat![f32 => 1.0e-20, 1.0e-20]);
    let result = condition_selected(
        &mut error,
        &observation,
        &Vector::from_array([1.0e-21]),
        1,
        2,
        &[true],
        &[false],
    )
    .unwrap();
    assert!(result.gain[(0, 0)].is_finite());
    assert!((result.gain[(0, 0)] * 1.0e-20 - 0.5).abs() < 2.0e-5);
    assert!((result.delta[0] - 0.05).abs() < 2.0e-5);
    assert!((result.covariance.variances()[0] - 0.5).abs() < 2.0e-5);
}

#[test]
fn scalar_conditioning_matches_dense_joint_oracle_across_units_and_considered_states() {
    const C: usize = 40;
    let units = [1.0e-12_f32, 1.0e-6, 1.0, 1.0e6, 1.0e12];
    for rows in [1, 2, 4, 10] {
        for wide_units in [false, true] {
            for consider in [false, true] {
                let mut error = Factor::<ERROR_DIM, C>::zero();
                let mut observation = Factor::<MAX_OBSERVATIONS, C>::zero();
                let mut measured = Vector::<MAX_OBSERVATIONS>::zeros();
                let state_units: [f32; ERROR_DIM] =
                    core::array::from_fn(|i| if wide_units { units[i % 5] } else { 1.0 });
                let observation_units: [f32; MAX_OBSERVATIONS] = core::array::from_fn(|i| {
                    if wide_units {
                        units[(3 * i + 2) % 5]
                    } else {
                        1.0
                    }
                });
                let base: [[f32; C]; ERROR_DIM] = core::array::from_fn(|r| {
                    core::array::from_fn(|c| {
                        if c == r {
                            1.0 + 0.07 * r as f32
                        } else if c < ERROR_DIM {
                            0.008 * ((r + 3 * c) as i32 % 11 - 5) as f32
                        } else if c >= 31 {
                            0.01 * ((2 * r + c) as i32 % 7 - 3) as f32
                        } else {
                            0.0
                        }
                    })
                });
                for r in 0..ERROR_DIM {
                    for c in 0..C {
                        error[r][c] = base[r][c] * state_units[r];
                    }
                }
                for r in 0..rows {
                    for c in 0..C {
                        let mut value =
                            0.6 * base[(2 * r + 1) % ERROR_DIM][c] + 0.15 * base[r + 9][c];
                        if c == 21 + r {
                            value += 0.3;
                        }
                        if c == 31 {
                            value += 0.2;
                        }
                        observation[r][c] = value * observation_units[r];
                    }
                    measured[r] = 0.02 * (r + 1) as f32 * observation_units[r];
                }
                let considered: [bool; ERROR_DIM] =
                    core::array::from_fn(|i| consider && i % 7 == 0);
                // The independent f64 oracle rescales units before solving
                // its dense covariance; no production factor/update routine
                // participates in this calculation.
                let e: [[f64; C]; ERROR_DIM] = core::array::from_fn(|r| {
                    error[r].map(|x| f64::from(x) / f64::from(state_units[r]))
                });
                let y: [[f64; C]; MAX_OBSERVATIONS] = core::array::from_fn(|r| {
                    observation[r].map(|x| f64::from(x) / f64::from(observation_units[r]))
                });
                let residual: [f64; MAX_OBSERVATIONS] = core::array::from_fn(|r| {
                    f64::from(measured[r]) / f64::from(observation_units[r])
                });
                let mut lower = [[0.0_f64; MAX_OBSERVATIONS]; MAX_OBSERVATIONS];
                for i in 0..rows {
                    for j in 0..=i {
                        let mut value: f64 = (0..C).map(|k| y[i][k] * y[j][k]).sum();
                        for k in 0..j {
                            value -= lower[i][k] * lower[j][k];
                        }
                        lower[i][j] = if i == j {
                            value.sqrt()
                        } else {
                            value / lower[j][j]
                        };
                    }
                }
                let mut expected_gain = [[0.0_f64; MAX_OBSERVATIONS]; ERROR_DIM];
                let mut posterior_factor = e;
                for state in 0..ERROR_DIM {
                    if considered[state] {
                        continue;
                    }
                    let mut solved = [0.0_f64; MAX_OBSERVATIONS];
                    for i in 0..rows {
                        let mut value: f64 = (0..C).map(|k| e[state][k] * y[i][k]).sum();
                        for j in 0..i {
                            value -= lower[i][j] * solved[j];
                        }
                        solved[i] = value / lower[i][i];
                    }
                    for i in (0..rows).rev() {
                        let mut value = solved[i];
                        for j in i + 1..rows {
                            value -= lower[j][i] * expected_gain[state][j];
                        }
                        expected_gain[state][i] = value / lower[i][i];
                    }
                    for c in 0..C {
                        posterior_factor[state][c] -= (0..rows)
                            .map(|r| expected_gain[state][r] * y[r][c])
                            .sum::<f64>();
                    }
                }
                let actual = condition_selected(
                    &mut error,
                    &observation,
                    &measured,
                    rows,
                    C,
                    &core::array::from_fn(|i| i < rows),
                    &considered,
                )
                .unwrap();
                let covariance = actual.covariance.to_covariance();
                for i in 0..ERROR_DIM {
                    let expected_delta: f64 =
                        (0..rows).map(|r| expected_gain[i][r] * residual[r]).sum();
                    let delta = f64::from(actual.delta[i]) / f64::from(state_units[i]);
                    assert!((delta - expected_delta).abs() < 3.0e-6);
                    for r in 0..rows {
                        let gain = f64::from(actual.gain[(i, r)]) * f64::from(observation_units[r])
                            / f64::from(state_units[i]);
                        assert!((gain - expected_gain[i][r]).abs() < 3.0e-6);
                    }
                    for j in 0..ERROR_DIM {
                        let expected: f64 = (0..C)
                            .map(|k| posterior_factor[i][k] * posterior_factor[j][k])
                            .sum();
                        let value = f64::from(covariance[(i, j)])
                            / (f64::from(state_units[i]) * f64::from(state_units[j]));
                        assert!((value - expected).abs() < 3.0e-6 * (1.0 + expected.abs()));
                    }
                }
            }
        }
    }
}
