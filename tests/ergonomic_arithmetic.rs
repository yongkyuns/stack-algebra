use stack_algebra::{mat, Matrix};

#[test]
fn scalar_left_products_preserve_shape_precision_and_signed_zero() {
    let single = mat![f32 => 2.0, -4.0, 0.0; 8.0, -16.0, -0.0];
    let expected = mat![f32 => 1.0, -2.0, 0.0; 4.0, -8.0, -0.0];
    let borrowed: Matrix<2, 3> = 0.5 * &single;
    let owned: Matrix<2, 3> = 0.5 * single;
    for actual in [borrowed, owned] {
        assert_eq!(actual, expected);
        assert_eq!(actual.at::<1, 2>().to_bits(), (-0.0_f32).to_bits());
    }

    // Preserve precision that would be lost by a conversion through f32.
    let double = mat![f64 => 1.0 + f64::EPSILON, -0.0; 3.0, 5.0; 7.0, 9.0];
    let expected = mat![f64 => 2.0 + 2.0 * f64::EPSILON, -0.0; 6.0, 10.0; 14.0, 18.0];
    let borrowed: Matrix<3, 2, f64> = 2.0 * &double;
    let owned: Matrix<3, 2, f64> = 2.0 * double;
    for actual in [borrowed, owned] {
        assert_eq!(actual, expected);
        assert_eq!(actual.at::<0, 1>().to_bits(), (-0.0_f64).to_bits());
    }
}

#[test]
fn scalar_left_products_accept_empty_shapes() {
    let no_rows = Matrix::<0, 3>::zeros();
    let no_columns = Matrix::<2, 0, f64>::zeros();
    assert_eq!(2.0 * &no_rows, no_rows);
    assert_eq!(2.0 * no_rows, no_rows);
    assert_eq!(2.0 * &no_columns, no_columns);
    assert_eq!(2.0 * no_columns, no_columns);
}
