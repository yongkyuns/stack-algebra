use stack_algebra::covariance::{
    condition_selected, condition_selected_into, marginal, projected_diagonal, Conditioned,
};
use stack_algebra::{mat, Factor, Matrix, NumericalError, Udu, Vector};

#[test]
fn dense_projection_matches_rectangular_product_and_preserves_sign() {
    let covariance = mat![f64 => 4.0, 0.5, -1.0; 0.5, 3.0, 0.25; -1.0, 0.25, 2.0];
    let map = mat![f64 => 1.0, -2.0, 0.5; 0.25, 1.0, 3.0];
    let dense = map * covariance * map.transpose();
    let expected = Vector::from_array([dense[(0, 0)], dense[(1, 1)]]);
    assert_eq!(projected_diagonal(&covariance, &map), expected);
    assert_eq!(
        projected_diagonal(&covariance.cast::<f32>(), &map.cast::<f32>()),
        expected.cast::<f32>()
    );
    assert_eq!(
        projected_diagonal(&Matrix::<0, 0, f64>::zeros(), &Matrix::<3, 0, f64>::zeros()),
        Vector::<3, f64>::zeros()
    );
    // A pure projection does not repair an invalid covariance by clipping.
    assert_eq!(
        projected_diagonal(&mat![f64 => -2.0], &mat![f64 => 3.0])[0],
        -18.0
    );
}

fn reference<const N: usize, const C: usize>(rows: &Factor<N, C>) -> Matrix<N, N, f64> {
    Matrix::from_fn(|i, j| {
        rows[i]
            .iter()
            .zip(&rows[j])
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    })
}

#[test]
fn square_root_compression_preserves_covariance_without_squaring_tiny_amplitudes() {
    let original = Factor::from_view(&mat![f32 =>
        1.0, 0.2, 0.5, -0.3, 0.0;
        0.1, 2.0, -0.4, 0.0, 0.2;
        0.5, 0.3, 0.0, 3.0, 0.0;
    ]);
    let mut workspace = original;
    let reduced = workspace.compress_in_place().unwrap();
    let actual = reduced.cast::<f64>() * reduced.cast::<f64>().T();
    for (actual, expected) in actual.iter().zip(reference(&original).iter()) {
        assert!((actual - expected).abs() < 2.0e-6);
    }
    for row in 0..3 {
        for column in row + 1..5 {
            assert_eq!(workspace[(row, column)], 0.0);
        }
    }

    let mut tiny = Factor::from_view(&mat![f32 => 0.0, 0.0, 2.0e-25; 0.0, 3.0e-25, 0.0]);
    let reduced = tiny.compress_in_place().unwrap();
    assert_eq!(reduced, mat![f32 => 2.0e-25, 0.0; 0.0, 3.0e-25]);
    assert_eq!(
        Factor::<0, 0>::zero().compress_in_place().unwrap(),
        Matrix::<0, 0>::zeros()
    );
}

#[test]
fn square_root_compression_rejects_nonfinite_input_before_writes() {
    let mut rows = Factor::from_view(&mat![f32 => 1.0, 2.0; 3.0, f32::INFINITY]);
    let original = rows;
    assert_eq!(rows.compress_in_place(), Err(NumericalError::NonFinite));
    assert_eq!(rows, original);
    let mut overflow = Factor::from_view(&mat![f32 => f32::MAX, f32::MAX]);
    assert_eq!(overflow.compress_in_place(), Err(NumericalError::NonFinite));
}

#[test]
fn semidefinite_distance_rejects_residuals_outside_exact_support() {
    let rank_one = Udu::from_covariance(&mat![f32 => 4.0, 2.0; 2.0, 1.0]).unwrap();
    assert_eq!(rank_one.mahalanobis_psd(&mat![6.0; 3.0]), Ok(9.0));
    assert_eq!(
        rank_one.mahalanobis_psd(&mat![6.25; 3.0]),
        Err(NumericalError::Singular)
    );
    assert_eq!(Udu::<2>::zero().mahalanobis_psd(&Vector::zeros()), Ok(0.0));
    assert_eq!(
        Udu::<2>::zero().mahalanobis_psd(&mat![0.0; f32::MIN_POSITIVE]),
        Err(NumericalError::Singular)
    );
    assert_eq!(Udu::<0>::zero().mahalanobis_psd(&Vector::zeros()), Ok(0.0));
    assert_eq!(
        rank_one.mahalanobis_psd(&mat![f32::NAN; 0.0]),
        Err(NumericalError::NonFinite)
    );
    let full_rank = Udu::from_covariance(&mat![f32 => 4.0, 1.0; 1.0, 2.0]).unwrap();
    let rhs = mat![f32 => 2.0; -3.0];
    let expected = rhs.dot(&full_rank.solve(&rhs).unwrap());
    assert!((full_rank.mahalanobis_psd(&rhs).unwrap() - expected).abs() < 1.0e-6);
}

#[test]
fn factors_and_solves_correlated_covariance() {
    let original = Factor::from_view(&mat![f32 =>
        1.0, 0.2, 0.5, -0.3;
        0.1, 2.0, -0.4, 0.0;
        0.5, 0.3, 0.0, 3.0;
    ]);
    let mut scratch = original;
    let factor = Udu::from_full_factor_in_place(&mut scratch).unwrap();
    let covariance = factor.to_covariance();
    for (actual, expected) in covariance.iter().zip(reference(&original).iter()) {
        assert!((f64::from(*actual) - expected).abs() < 2.0e-6);
    }
    let rhs = mat![f32 => 2.0; -3.0; 0.2];
    let solution = factor.solve(&rhs).unwrap();
    for i in 0..3 {
        let value = (0..3)
            .map(|j| covariance[(i, j)] * solution[j])
            .sum::<f32>();
        assert!((value - rhs[i]).abs() < 2.0e-6);
    }
    let restored = Udu::from_covariance(&covariance).unwrap().to_covariance();
    for (actual, expected) in restored.iter().zip(covariance.iter()) {
        assert!((actual - expected).abs() < 1.0e-6);
    }
}

#[test]
fn selected_marginal_owns_its_compacted_solve_extent() {
    let observation = Factor::from_view(&mat![f32 =>
        2.0, 0.0, 1.0, 0.0;
        0.0, 3.0, 0.0, 0.0;
        1.0, 1.0, 0.0, 2.0;
    ]);
    let selected = marginal(&observation, 3, 4, &[true, false, true]).unwrap();
    assert_eq!(selected.indices(), &[0, 2]);
    // The selected dense covariance is [[5, 2], [2, 6]]. The unused tail
    // must never be read, even when it is nonfinite.
    let rhs = mat![f32 => 3.0; -2.0; f32::NAN];
    let solved = selected.solve(&rhs).unwrap();
    assert!((f64::from(solved[0]) - 22.0 / 26.0).abs() < 1.0e-6);
    assert!((f64::from(solved[1]) + 16.0 / 26.0).abs() < 1.0e-6);
    assert_eq!(solved[2], 0.0);
    let distance = selected.mahalanobis_squared(&rhs).unwrap();
    assert!((f64::from(distance) - 98.0 / 26.0).abs() < 1.0e-6);
    assert_eq!(
        selected.solve(&mat![f32::NAN; 0.0; 0.0]),
        Err(NumericalError::NonFinite)
    );

    let empty = marginal(&observation, 3, 4, &[false; 3]).unwrap();
    assert_eq!(empty.solve(&rhs), Ok(Vector::zeros()));
    assert_eq!(empty.mahalanobis_squared(&rhs), Ok(0.0));
    let singular = marginal(&Factor::<2, 1>::zero(), 2, 1, &[true; 2]).unwrap();
    assert_eq!(
        singular.solve(&Vector::zeros()),
        Err(NumericalError::Singular)
    );
    assert_eq!(
        singular.mahalanobis_squared(&Vector::zeros()),
        Err(NumericalError::Singular)
    );
}

#[test]
#[allow(deprecated)]
fn legacy_active_size_methods_keep_rejecting_invalid_dimensions() {
    let covariance = Udu::from_diagonal(mat![4.0; 0.0]).unwrap();
    let rhs = mat![f32 => 2.0; f32::NAN];
    assert_eq!(covariance.solve_leading(&rhs, 1), Ok(mat![0.5; 0.0]));
    assert_eq!(covariance.mahalanobis_leading(&rhs, 1), Ok(1.0));
    assert_eq!(
        covariance.solve_leading(&rhs, usize::MAX),
        Err(NumericalError::InvalidDimension)
    );
    assert_eq!(
        covariance.mahalanobis_leading(&rhs, 3),
        Err(NumericalError::InvalidDimension)
    );
}

#[test]
fn full_factor_checks_every_column_and_static_root_copy_preserves_neighbors() {
    let mut rows = Factor::from_view(&mat![f32 => 1.0, 0.0, f32::NAN; 0.0, 2.0, 3.0]);
    let before = rows;
    assert_eq!(
        Udu::from_full_factor_in_place(&mut rows),
        Err(NumericalError::NonFinite)
    );
    for (actual, expected) in rows.rows().flatten().zip(before.rows().flatten()) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    let covariance = Udu::from_covariance(&mat![f32 => 4.0, 1.0; 1.0, 2.0]).unwrap();
    let mut output = Factor::<2, 5>::from_fn(|_, _| -7.0);
    output.copy_square_root_at::<2>(&covariance);
    let root = output.block_at::<2, 2, 0, 2>().to_matrix();
    let restored = root * root.T();
    for (actual, expected) in restored.iter().zip(covariance.to_covariance().iter()) {
        assert!((actual - expected).abs() < 1.0e-6);
    }
    for row in output.rows() {
        assert_eq!(&row[..2], &[-7.0; 2]);
        assert_eq!(row[4], -7.0);
    }
    *output.at_mut::<1, 4>() = 3.0;
    assert_eq!(*output.at::<1, 4>(), 3.0);
    Factor::<0, 3>::zero().copy_square_root_at::<3>(&Udu::zero());
}

#[test]
fn exhausted_sources_leave_exact_zero_pivots() {
    let velocity = mat![f32 =>
        0.0031622777, 1.153e-9, -4.521e-10;
        -1.153e-9, 0.0031622777, 2.013e-10;
        4.521e-10, -2.013e-10, 0.0031622777;
    ];
    let original = Factor::<6, 7>::from_fn(|row, column| {
        let scale = if row < 3 { 0.0025 } else { 1.0 };
        if (2..5).contains(&column) {
            scale * velocity[(row % 3, column - 2)]
        } else {
            0.0
        }
    });
    let mut scratch = original;
    let factor = Udu::from_factor_in_place(&mut scratch, 7).unwrap();
    assert_eq!(&factor.pivots().as_slice()[..3], &[0.0; 3]);
    let covariance = factor.to_covariance();
    let expected = reference(&original);
    for i in 0..6 {
        for j in 0..6 {
            let scale = (0..7)
                .map(|k| (f64::from(original[i][k]) * f64::from(original[j][k])).abs())
                .sum::<f64>();
            assert!((f64::from(covariance[(i, j)]) - expected[(i, j)]).abs() <= scale * 1e-6);
        }
    }
}

#[test]
fn small_noise_and_large_unit_upper_entries_remain_representable() {
    let mut rows = Factor::from_view(&mat![f32 => 1.0, 1.0e-4; 1.0, 0.0]);
    let factor = Udu::from_factor_in_place(&mut rows, 2).unwrap();
    assert!((factor.pivots()[0] - 1.0e-8).abs() < 2.0e-15);
    assert_eq!(factor.pivots()[1], 1.0);
    assert!(factor
        .solve(&mat![0.0; 1.0])
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
    let mut rows = Factor::from_view(&mat![f32 => 1.0, 0.0; 1.0e-20, 0.0]);
    let factor = Udu::from_factor_in_place(&mut rows, 2).unwrap();
    let covariance = factor.to_covariance();
    let variances = factor.variances();
    assert!(variances.iter().all(|value| value.is_finite()));
    assert_eq!(variances[0], covariance[(0, 0)]);
    assert_eq!(variances[1], covariance[(1, 1)]);
    assert!((variances[0] - 1.0).abs() < 2.0e-5);
    assert!(variances[1] > 0.0);
    let input = mat![f32 => 1.0001, 1.0e-20; 1.0e-20, 1.0e-40];
    let restored = Udu::from_covariance(&input).unwrap().to_covariance();
    assert!((restored[(0, 0)] - input[(0, 0)]).abs() < 2.0e-7);
    assert_eq!(restored[(0, 1)], input[(0, 1)]);
    assert_eq!(restored[(1, 1)], input[(1, 1)]);
}

#[test]
fn transforms_and_projected_variances_preserve_cross_covariances() {
    let initial = Udu::from_covariance(&mat![f32 =>
        4.0, 0.5, 0.2; 0.5, 3.0, -0.4; 0.2, -0.4, 2.0;
    ])
    .unwrap();
    let map = mat![f32 => 1.0, 0.2, -0.1; 0.0, 1.0, 0.3; 0.0, 0.0, 1.0];
    let actual = initial.transform(&map).unwrap().to_covariance();
    let prior = initial.to_covariance();
    for i in 0..3 {
        for j in 0..3 {
            let mut expected = 0.0_f64;
            for k in 0..3 {
                for l in 0..3 {
                    expected +=
                        f64::from(map[(i, k)]) * f64::from(prior[(k, l)]) * f64::from(map[(j, l)]);
                }
            }
            assert!((f64::from(actual[(i, j)]) - expected).abs() < 2.0e-6);
        }
    }
    let mut rows = Factor::from_view(&mat![f32 => 10.0, 0.002, 0.0; 10.0, 0.0, 0.003]);
    let prior = Udu::from_factor_in_place(&mut rows, 3).unwrap();
    let variances = prior
        .projected_variances(&mat![1.0, -1.0; 1.0, 1.0])
        .unwrap();
    assert!((variances[0] - 13.0e-6).abs() < 1.0e-10);
    assert!((f64::from(variances[1]) - 400.000013).abs() < 5.0e-5);
    assert_eq!(
        prior.projected_variances(&mat![f32::NAN, 0.0]),
        Err(NumericalError::NonFinite)
    );
}

#[test]
fn semidefinite_empty_and_invalid_inputs_have_explicit_results() {
    let mut rows = Factor::from_view(&mat![f32 => 2.0, 0.0; 0.0, 0.0]);
    let factor = Udu::from_factor_in_place(&mut rows, 2).unwrap();
    assert_eq!(factor.pivots(), &mat![4.0; 0.0]);
    assert_eq!(
        factor.solve(&Vector::zeros()),
        Err(NumericalError::Singular)
    );
    assert_eq!(
        Udu::from_diagonal(mat![-1.0; 1.0]),
        Err(NumericalError::NegativeVariance)
    );
    assert_eq!(
        Udu::from_diagonal(mat![f32::NAN]),
        Err(NumericalError::NonFinite)
    );
    assert_eq!(
        Udu::from_covariance(&mat![1.0, 0.1; 0.0, 1.0]),
        Err(NumericalError::AsymmetricCovariance)
    );
    assert_eq!(
        Udu::from_covariance(&mat![0.0, 1.0; 1.0, 0.0]),
        Err(NumericalError::Singular)
    );
    let mut empty = Factor::<0, 0>::zero();
    let factor = Udu::from_factor_in_place(&mut empty, 0).unwrap();
    assert!(factor
        .solve(&Vector::zeros())
        .unwrap()
        .as_slice()
        .is_empty());
    let selected = marginal(&empty, 0, 0, &[]).unwrap();
    assert_eq!(selected.mahalanobis_squared(&Vector::zeros()), Ok(0.0));
    assert_eq!(
        marginal(&empty, 1, 0, &[]).unwrap_err(),
        NumericalError::InvalidDimension
    );
    assert_eq!(
        Udu::from_factor_in_place(&mut empty, 1),
        Err(NumericalError::InvalidDimension)
    );
    assert_eq!(
        Udu::from_factor_in_place(&mut Factor::<3, 0>::zero(), 0).unwrap(),
        Udu::zero()
    );
}

#[test]
fn workspace_preserves_inactive_columns_and_rejects_before_writes() {
    let mut scratch = Factor::from_view(&mat![f32 => 2.0, 0.5, 19.0; 0.0, 3.0, 23.0]);
    assert_eq!(
        core::mem::size_of_val(&scratch),
        6 * core::mem::size_of::<f32>()
    );
    assert_eq!(scratch[0].as_ptr().wrapping_add(3), scratch[1].as_ptr());
    let original = scratch;
    let mut output = Udu::from_diagonal(mat![7.0; 11.0]).unwrap();
    let prior_output = output;
    assert_eq!(
        Udu::factor_into(&mut scratch, 4, &mut output),
        Err(NumericalError::InvalidDimension)
    );
    assert_eq!(scratch, original);
    assert_eq!(output, prior_output);
    Udu::factor_into(&mut scratch, 2, &mut output).unwrap();
    assert_eq!(scratch[(0, 2)], 19.0);
    assert_eq!(scratch[(1, 2)], 23.0);
    let mut destination = Factor::<2, 5>::from_fn(|_, _| -1.0);
    destination.copy_square_root_at::<1>(&output);
    let square = output.square_root();
    for row in 0..2 {
        assert_eq!(destination[row][0], -1.0);
        assert_eq!(&destination[row][3..], &[-1.0; 2]);
        for column in 0..2 {
            assert_eq!(destination[(row, column + 1)], square[(row, column)]);
        }
    }
    let before = destination;
    assert_eq!(
        output.write_square_root(&mut destination, usize::MAX),
        Err(NumericalError::InvalidDimension)
    );
    assert_eq!(destination, before);

    // Products write directly into a row-contiguous factor block, leaving
    // neighboring workspace columns untouched.
    stack_algebra::matmul_view_into(
        &mat![f32 => 1.0, 2.0; 3.0, 4.0],
        &mat![f32 => 5.0, 6.0; 7.0, 8.0],
        &mut destination.block_mut_at::<2, 2, 0, 1>(),
    );
    assert_eq!(
        Matrix::from_view(&destination.block_at::<2, 2, 0, 1>()),
        mat![f32 => 19.0, 22.0; 43.0, 50.0]
    );
    for row in destination.rows() {
        assert_eq!(row[0], -1.0);
        assert_eq!(&row[3..], &[-1.0; 2]);
    }
    let empty = Factor::<0, 0>::zero();
    assert_eq!(
        Matrix::from_view(&empty.block_at::<0, 0, 0, 0>()),
        Matrix::<0, 0>::zeros()
    );
}

#[test]
fn common_factor_conditioning_matches_independent_dense_formula() {
    let error = Factor::from_view(&mat![f32 => 1.0, 0.3, 0.5, 0.0; 0.2, 2.0, 0.0, 0.7]);
    let observation = Factor::from_view(&mat![f32 =>
        0.7, 0.2, 0.6, 0.4;
        9.0, 8.0, 7.0, 6.0;
        0.4, -0.3, 0.2, 1.2;
    ]);
    let residual = mat![f32 => 0.5; 0.2; -0.3];
    let prior = reference(&error);
    let selected = [0, 2];
    let s = Matrix::<2, 2, f64>::from_fn(|i, j| {
        (0..4)
            .map(|k| {
                f64::from(observation[selected[i]][k]) * f64::from(observation[selected[j]][k])
            })
            .sum()
    });
    let cross = Matrix::<2, 2, f64>::from_fn(|i, j| {
        (0..4)
            .map(|k| f64::from(error[i][k]) * f64::from(observation[selected[j]][k]))
            .sum()
    });
    let determinant = s[(0, 0)] * s[(1, 1)] - s[(0, 1)] * s[(1, 0)];
    for considered in [[false, false], [false, true]] {
        let mut scratch = error;
        let result = condition_selected(
            &mut scratch,
            &observation,
            &residual,
            3,
            4,
            &[true, false, true],
            &considered,
        )
        .unwrap();
        let gain = Matrix::<2, 2, f64>::from_fn(|i, j| {
            if considered[i] {
                return 0.0;
            }
            if j == 0 {
                (cross[(i, 0)] * s[(1, 1)] - cross[(i, 1)] * s[(1, 0)]) / determinant
            } else {
                (-cross[(i, 0)] * s[(0, 1)] + cross[(i, 1)] * s[(0, 0)]) / determinant
            }
        });
        let posterior = result.covariance.to_covariance();
        for i in 0..2 {
            assert_eq!(result.gain[(i, 1)], 0.0);
            let mean =
                gain[(i, 0)] * f64::from(residual[0]) + gain[(i, 1)] * f64::from(residual[2]);
            assert!((f64::from(result.delta[i]) - mean).abs() < 2.0e-6);
            for j in 0..2 {
                assert!((f64::from(result.gain[(i, selected[j])]) - gain[(i, j)]).abs() < 2.0e-6);
                let mut expected = prior[(i, j)];
                for a in 0..2 {
                    expected -= gain[(i, a)] * cross[(j, a)] + cross[(i, a)] * gain[(j, a)];
                    for b in 0..2 {
                        expected += gain[(i, a)] * s[(a, b)] * gain[(j, b)];
                    }
                }
                assert!((f64::from(posterior[(i, j)]) - expected).abs() < 4.0e-6);
            }
        }
    }
}

#[test]
fn active_marginal_and_conditioning_validate_before_mutation() {
    let mut error = Factor::from_view(&mat![f32 => 1.0, 0.0, 123.0; 0.0, 2.0, 456.0]);
    let observation =
        Factor::from_view(&mat![f32 => 1.0, 1.0, f32::NAN; f32::NAN, f32::NAN, f32::NAN]);
    let residual = mat![f32 => 0.5; f32::NAN];
    let selected = marginal(&observation, 1, 2, &[true, true]).unwrap();
    assert_eq!(selected.indices(), &[0]);
    assert_eq!(selected.mahalanobis_squared(&residual), Ok(0.125));
    let before = error;
    let mut output = Conditioned::zero();
    output.delta = mat![3.0; 4.0];
    assert_eq!(
        condition_selected_into(
            &mut error,
            &observation,
            &residual,
            3,
            2,
            &[true; 2],
            &[false; 2],
            &mut output
        ),
        Err(NumericalError::InvalidDimension)
    );
    assert_eq!(error, before);
    assert_eq!(output.delta, mat![3.0; 4.0]);
    let result = condition_selected(
        &mut error,
        &observation,
        &residual,
        1,
        2,
        &[true; 2],
        &[false; 2],
    )
    .unwrap();
    assert_eq!(result.gain[(0, 1)], 0.0);
    assert_eq!(error[(0, 2)], 123.0);
    assert_eq!(error[(1, 2)], 456.0);
}
