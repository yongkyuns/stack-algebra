//! These tests also run with the library's default, no_std configuration.
//! A std test harness must not hide recursion in the library's scalar hooks.

use stack_algebra::{Matrix, MatrixScalar, StaticCscMatrix};

#[test]
fn floating_scalar_hooks_return_without_recursion() {
    assert_eq!(<f32 as MatrixScalar>::mul_add(2.0, 3.0, 4.0), 10.0);
    assert_eq!(<f64 as MatrixScalar>::mul_add(2.0, 3.0, 4.0), 10.0);
}

// x86 and AArch64 hooks deliberately use fused arithmetic. Other targets can
// select the portable multiply/add implementation, which has a different
// rounding contract.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[test]
fn architecture_scalar_hooks_preserve_fused_rounding() {
    let x32 = 1.0_f32 + f32::EPSILON;
    let y32 = 1.0_f32 - f32::EPSILON;
    assert_eq!(
        <f32 as MatrixScalar>::mul_add(x32, y32, -1.0),
        -(f32::EPSILON * f32::EPSILON)
    );
    let x64 = 1.0_f64 + f64::EPSILON;
    let y64 = 1.0_f64 - f64::EPSILON;
    assert_eq!(
        <f64 as MatrixScalar>::mul_add(x64, y64, -1.0),
        -(f64::EPSILON * f64::EPSILON)
    );
}

#[test]
fn sparse_matvec_reaches_the_floating_scalar_hook() {
    let mut a = StaticCscMatrix::<2, 2, 3, f32>::new();
    a.insert(1, 0, 2.0).unwrap();
    a.insert(0, 0, 4.0).unwrap();
    a.insert(1, 1, 3.0).unwrap();
    let x = Matrix::from_rows([[1.0], [2.0]]);
    assert_eq!(a.matvec(&x), Matrix::from_rows([[4.0], [8.0]]));
}
