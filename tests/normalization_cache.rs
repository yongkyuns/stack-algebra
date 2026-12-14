use stack_algebra::hypot_f32;
#[cfg(feature = "robotics")]
use stack_algebra::robotics::{normalization_derivative, QuaternionNormalization};
#[cfg(feature = "robotics")]
use stack_algebra::Quaternion;

#[cfg(feature = "robotics")]
#[test]
fn cached_normalization_matches_wide_derivative_across_finite_scales() {
    let raw = Quaternion::new(0.3_f32, -0.4, 0.5, 0.6);
    let direction = Quaternion::new(0.7_f32, 0.2, -0.5, 0.1);
    let coefficients = raw.into_array().map(f64::from);
    let directions = direction.into_array().map(f64::from);
    let norm = coefficients.iter().map(|x| x * x).sum::<f64>().sqrt();
    let q = coefficients.map(|x| x / norm);
    let projection = q.iter().zip(directions).map(|(q, d)| q * d).sum::<f64>();
    let expected: [f64; 4] = core::array::from_fn(|i| (directions[i] - q[i] * projection) / norm);
    for scale in [1e-30_f32, 1., 1e30] {
        let derivative = QuaternionNormalization::new(raw * scale).unwrap();
        let actual = derivative.apply(direction * scale);
        assert_eq!(
            actual,
            normalization_derivative(raw * scale, direction * scale)
        );
        for i in 0..4 {
            assert!((f64::from(actual[i]) - expected[i]).abs() < 3e-7);
        }
    }
    let raw64 = Quaternion::from_array(coefficients);
    let direction64 = Quaternion::from_array(directions);
    for scale in [1e-300_f64, 1., 1e300] {
        let derivative = QuaternionNormalization::new(raw64 * scale).unwrap();
        let actual = derivative.apply(direction64 * scale);
        for i in 0..4 {
            assert!((actual[i] - expected[i]).abs() < 8e-16);
        }
    }
    assert!(QuaternionNormalization::new(Quaternion::from_array([0.0_f32; 4])).is_none());
    assert!(QuaternionNormalization::new(Quaternion::from_array([f32::INFINITY; 4])).is_none());
    assert!(QuaternionNormalization::new(Quaternion::from_array([f32::NAN; 4])).is_none());
}

#[test]
fn single_precision_norm_handles_special_values() {
    assert_eq!(hypot_f32(-0., 0.).to_bits(), 0.0_f32.to_bits());
    assert_eq!(hypot_f32(-3., 4.), 5.);
    assert_eq!(hypot_f32(f32::MAX, 0.), f32::MAX);
    assert_eq!(hypot_f32(f32::INFINITY, f32::NAN), f32::INFINITY);
    assert_eq!(hypot_f32(f32::NAN, f32::NEG_INFINITY), f32::INFINITY);
    assert!(hypot_f32(f32::NAN, 1.).is_nan());
    assert!(hypot_f32(1., f32::NAN).is_nan());
}

#[test]
fn single_precision_norm_matches_wide_reference_across_scales() {
    fn check(x: f32, y: f32) {
        let expected = f64::from(x).hypot(f64::from(y)) as f32;
        let actual = hypot_f32(x, y);
        assert!(
            actual.to_bits().abs_diff(expected.to_bits()) <= 2,
            "hypot({x}, {y}) = {actual}, reference {expected}"
        );
    }
    let values = [
        0.,
        f32::from_bits(1),
        f32::from_bits(2),
        f32::from_bits(3),
        f32::MIN_POSITIVE,
        1e-30,
        1e-20,
        1e-10,
        1.,
        1e10,
        1e20,
        1e30,
        f32::MAX / 2.,
        f32::MAX,
    ];
    for x in values {
        for y in values {
            check(x, y);
            check(-x, -y);
        }
    }
    // Deterministic bit patterns cover normal and subnormal magnitudes,
    // large exponent differences and values close to equal components.
    let mut bits = 0x7135_9bdf_u32;
    for _ in 0..50_000 {
        bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = f32::from_bits(bits & 0x7f7f_ffff);
        bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let y = f32::from_bits(bits & 0x7f7f_ffff);
        check(x, y);
        check(x, f32::from_bits(x.to_bits().saturating_sub(1)));
    }
}
