#![cfg(feature = "robotics")]

use stack_algebra::robotics::{
    left_jacobian, left_lift, left_project, normalization_derivative, rotation_derivative,
    rotation_matrix, skew, triad_rotation, triad_rotation_direction, Point3, Rotation,
    UnitQuaternion, Vector3,
};
use stack_algebra::{mat, vector, Matrix, Quaternion, RotationMatrix, Vector};

enum Sensor {}
enum Car {}
enum World {}

#[test]
fn framed_assignment_supports_position_updates_without_erasing_frames() {
    let acceleration = Vector3::<World>::new(2.0, -4.0, 8.0);
    let mut velocity = Vector3::<World>::new(10.0, 20.0, 30.0);
    velocity += 0.5 * &acceleration;
    velocity -= &acceleration;
    velocity += &acceleration;
    velocity -= 0.5 * acceleration;
    assert_eq!(velocity.into_array(), [10.0, 20.0, 30.0]);

    velocity *= 2.0;
    velocity /= &4.0;
    velocity *= &4.0;
    velocity /= 2.0;
    assert_eq!(velocity.into_array(), [10.0, 20.0, 30.0]);

    let delta = Vector3::<World>::new(0.125, -0.25, 0.5);
    let mut position = Point3::<World, f64>::new(6_000_000.0, 2.0, -3.0);
    position += delta.cast::<f64>();
    assert_eq!(position.into_array(), [6_000_000.125, 1.75, -2.5]);
    position -= &delta.cast::<f64>();
    position += &delta.cast::<f64>();
    position -= delta.cast::<f64>();
    assert_eq!(position.into_array(), [6_000_000.0, 2.0, -3.0]);

    let precise = Vector3::<World, f64>::new(1.0 + f64::EPSILON, -2.0, 3.0);
    let borrowed: Vector3<World, f64> = 2.0 * &precise;
    let owned: Vector3<World, f64> = 2.0 * precise;
    assert_eq!(borrowed.into_array(), [2.0 + 2.0 * f64::EPSILON, -4.0, 6.0]);
    assert_eq!(owned, borrowed);
}

#[test]
fn framed_casts_retain_primitive_conversion_semantics() {
    let position = Point3::<World>::new(1.25, -0.0, -2.5);
    let widened: Point3<World, f64> = position.cast();
    assert_eq!(widened.into_array(), [1.25, -0.0, -2.5]);
    assert_eq!(widened.y.to_bits(), (-0.0_f64).to_bits());

    // Casts change precision only; callers still decide whether finite values
    // and representable ranges are required at a particular input boundary.
    let input = Vector3::<Sensor, f64>::new(f64::MAX, -0.0, f64::NAN);
    let narrowed: Vector3<Sensor> = input.cast();
    assert_eq!(narrowed.x, f32::INFINITY);
    assert_eq!(narrowed.y.to_bits(), (-0.0_f32).to_bits());
    assert!(narrowed.z.is_nan());
}

#[test]
fn triad_recovers_rotation_and_rejects_undefined_direction_pairs() {
    let primary = vector![f64 => 0.2; -0.7; 1.3];
    let secondary = vector![f64 => 1.4; 0.3; -0.2];
    let truth = Rotation::<World, Sensor, f64>::from_euler_zyx(0.4, -0.2, 1.1)
        .unwrap()
        .matrix();
    let target_primary = truth * primary * 2.0;
    let target_secondary = truth * secondary * 0.25;
    let actual = triad_rotation(&primary, &secondary, &target_primary, &target_secondary).unwrap();
    for (actual, expected) in actual.iter().zip(truth.iter()) {
        assert!((actual - expected).abs() < 8.0e-16);
    }
    let single = triad_rotation(
        &primary.cast::<f32>(),
        &secondary.cast::<f32>(),
        &target_primary.cast::<f32>(),
        &target_secondary.cast::<f32>(),
    )
    .unwrap();
    for (actual, expected) in single.iter().zip(truth.iter()) {
        assert!((f64::from(*actual) - expected).abs() < 3.0e-7);
    }

    let z = vector![f32 => 0.0; 0.0; 1.0];
    let x = vector![f32 => 1.0; 0.0; 0.0];
    assert!(triad_rotation(&Vector::zeros(), &x, &z, &x).is_none());
    assert!(triad_rotation(&z, &(z * 2.0), &z, &x).is_none());
    assert!(triad_rotation(&z, &x, &z, &z).is_none());
    assert!(triad_rotation(&z, &vector![f32::NAN; 0.0; 0.0], &z, &x).is_none());
    // A small but representable transverse direction is not thresholded away.
    let nearly_parallel = vector![f32 => 1.0e-8; 0.0; 1.0];
    assert_eq!(
        triad_rotation(&z, &nearly_parallel, &z, &nearly_parallel),
        Some(Matrix::eye())
    );
}

#[test]
fn triad_left_direction_matches_independent_central_differences() {
    let input = [
        vector![f64 => 0.2; -0.7; 1.3],
        vector![f64 => 1.4; 0.3; -0.2],
        vector![f64 => -0.4; 0.8; 1.1],
        vector![f64 => 0.9; 1.2; -0.3],
    ];
    let rotation = triad_rotation(&input[0], &input[1], &input[2], &input[3]).unwrap();
    let step = 1.0e-6;
    for source in 0..4 {
        for axis in 0..3 {
            let mut directions = [Vector::<3, f64>::zeros(); 4];
            directions[source][axis] = 1.0;
            let direction = triad_rotation_direction(
                &input[0],
                &input[1],
                &input[2],
                &input[3],
                &directions[0],
                &directions[1],
                &directions[2],
                &directions[3],
            )
            .unwrap();
            let mut plus = input;
            let mut minus = input;
            plus[source][axis] += step;
            minus[source][axis] -= step;
            let forward = triad_rotation(&plus[0], &plus[1], &plus[2], &plus[3]).unwrap();
            let backward = triad_rotation(&minus[0], &minus[1], &minus[2], &minus[3]).unwrap();
            let numerical = (forward - backward) / (2.0 * step);
            let analytic = skew(&direction) * rotation;
            for (actual, expected) in analytic.iter().zip(numerical.iter()) {
                assert!((actual - expected).abs() < 3.0e-9);
            }
        }
    }
    assert!(triad_rotation_direction(
        &Vector::zeros(),
        &input[1],
        &input[2],
        &input[3],
        &Vector::zeros(),
        &Vector::zeros(),
        &Vector::zeros(),
        &Vector::zeros(),
    )
    .is_none());
}

#[test]
fn named_coordinates_share_storage_and_frames_add_no_storage() {
    const V: Vector3<Sensor> = Vector3::new(1.0, 2.0, 3.0);
    let mut v = V;
    let zero: Vector3<Sensor> = Default::default();
    let origin: Point3<Sensor> = Default::default();
    assert_eq!(zero.into_array(), [0.0; 3]);
    assert_eq!(origin.into_array(), [0.0; 3]);
    v.x = 4.0;
    assert_eq!(v.into_array(), [4.0, 2.0, 3.0]);
    assert_eq!(v.as_vector()[0], v.x);
    assert_eq!(core::mem::size_of::<Vector3<Sensor>>(), 12);
    assert_eq!(core::mem::size_of::<Point3<World, f64>>(), 24);
    assert_eq!(core::mem::size_of::<Rotation<Car, Sensor>>(), 16);
    assert_eq!(core::mem::size_of::<Quaternion<f32>>(), 16);
    let displacement = Point3::<Sensor>::new(6.0, 4.0, 5.0) - Point3::new(2.0, 2.0, 2.0);
    assert_eq!(displacement, v);
    assert_eq!(
        (Point3::<Sensor>::new(2.0, 2.0, 2.0) + v).into_array(),
        [6.0, 4.0, 5.0]
    );
    let x = Vector3::<Sensor>::new(1.0, 0.0, 0.0);
    let y = Vector3::<Sensor>::new(0.0, 1.0, 0.0);
    assert_eq!(x.cross(&y).into_array(), [0.0, 0.0, 1.0]);
    assert_eq!(x.dot(&y), 0.0);
    assert_eq!((v * 2.0 - v).into_array(), v.into_array());
}

#[test]
fn raw_quaternion_fields_and_operators_preserve_hamilton_order() {
    let i = Quaternion::new(0.0_f32, 1.0, 0.0, 0.0);
    let j = Quaternion::new(0.0_f32, 0.0, 1.0, 0.0);
    let k = Quaternion::new(0.0_f32, 0.0, 0.0, 1.0);
    assert_eq!(i * j, k);
    assert_eq!(j * i, -k);
    assert_eq!((i * 2.0 + j) - i, i + j);
    let mut raw = Quaternion::new(1.0_f32, 2.0, 3.0, 4.0);
    raw.x = 5.0;
    assert_eq!(raw.into_array(), [1.0, 5.0, 3.0, 4.0]);
    let coefficients = raw.into_coefficients();
    assert_eq!(coefficients.as_slice(), &[1.0, 5.0, 3.0, 4.0]);
    assert_eq!(Quaternion::from_coefficients(coefficients), raw);
    assert_eq!(raw.scalar(), 1.0);
    assert_eq!(raw.vector(), vector![5.0; 3.0; 4.0]);
    assert!(raw.norm() > 1.0);

    let general = Quaternion::new(-2.0_f64, 3.0, 0.5, 0.1);
    let identity = general * general.inverse().unwrap();
    assert!((identity - Quaternion::identity()).norm() < 5e-16);
    let huge = Quaternion::new(1e308_f64, 0.0, 0.0, 0.0);
    assert!((huge.inverse().unwrap().w / 1e-308 - 1.0).abs() < 1e-14);
    let turn =
        Quaternion::from_axis_angle(&vector![f64 => 0.0; 0.0; 1.0], core::f64::consts::FRAC_PI_2)
            .unwrap();
    let midpoint = Quaternion::identity().slerp(&turn, 0.5).unwrap();
    let rotated = midpoint
        .rotate_vector(&vector![f64 => 1.0; 0.0; 0.0])
        .unwrap();
    assert!((rotated.x - core::f64::consts::FRAC_1_SQRT_2).abs() < 4e-16);
    assert!((rotated.y - core::f64::consts::FRAC_1_SQRT_2).abs() < 4e-16);
}

#[test]
fn normalization_accepts_finite_extremes_and_rejects_invalid_inputs() {
    for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1e-20, 1.0, f32::MAX] {
        let q = UnitQuaternion::new([scale, scale, scale, scale]).unwrap();
        assert_eq!(q.quaternion().into_array(), [0.5; 4]);
        assert_eq!(
            Quaternion::new(scale, 0.0, 0.0, 0.0)
                .normalized()
                .unwrap()
                .w,
            1.0
        );
    }
    for q in [
        [0.0; 4],
        [f32::NAN, 0.0, 0.0, 0.0],
        [1.0, f32::INFINITY, 0.0, 0.0],
    ] {
        assert!(UnitQuaternion::new(q).is_none());
    }
    let huge = UnitQuaternion::<f64>::new([f64::MAX; 4]).unwrap();
    assert_eq!(huge.quaternion().into_array(), [0.5; 4]);
}

#[test]
fn vector_normalization_accepts_tiny_and_huge_finite_coordinates() {
    let component = 1.0_f32 / 3.0_f32.sqrt();
    for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 1e-20, 1.0, f32::MAX] {
        let direction = Vector3::<World>::new(scale, -scale, scale)
            .normalized()
            .unwrap();
        assert!((direction.x - component).abs() < 2e-7);
        assert!((direction.y + component).abs() < 2e-7);
        assert!((direction.z - component).abs() < 2e-7);
        assert!((direction.norm() - 1.0).abs() < 2e-7);
        assert_eq!(
            Vector3::<World>::new(scale, 0.0, 0.0)
                .normalized()
                .unwrap()
                .x,
            1.0
        );
    }
    for scale in [f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX] {
        let direction = Vector3::<World, f64>::new(scale, -scale, scale)
            .normalized()
            .unwrap();
        assert!((direction.norm() - 1.0).abs() < 3e-16);
    }
    for coordinates in [[0.0; 3], [f32::NAN, 0.0, 0.0], [0.0, f32::INFINITY, 0.0]] {
        assert!(Vector3::<World>::from_array(coordinates)
            .normalized()
            .is_none());
    }
}

#[test]
fn angular_distance_handles_identity_antipodes_and_tiny_angles() {
    let identity = UnitQuaternion::<f32>::identity();
    assert_eq!(identity.angular_distance(&identity), 0.0);
    let rotation = UnitQuaternion::from_euler_zyx(0.3, -0.2, 0.7).unwrap();
    let antipode = UnitQuaternion::from_quaternion(-rotation.quaternion()).unwrap();
    assert!(rotation.angular_distance(&antipode) < 1e-7);
    for angle in [1e-30_f32, 1e-6, 0.3, core::f32::consts::PI] {
        let rotation = UnitQuaternion::from_rotation_vector(Vector3::new(0.0, 0.0, angle)).unwrap();
        let distance = identity.angular_distance(&rotation);
        assert!((distance / angle - 1.0).abs() < 3e-7);
        assert_eq!(distance, rotation.angular_distance(&identity));
        assert!(distance <= core::f32::consts::PI);
    }
    let tiny = UnitQuaternion::<f64>::new([1.0, 0.0, 0.0, 5e-201]).unwrap();
    assert!((UnitQuaternion::identity().angular_distance(&tiny) / 1e-200 - 1.0).abs() < 3e-16);
}

#[test]
fn matrix_validation_rejects_non_rotations_and_handles_half_turns() {
    for invalid in [
        mat![f32 => 2.0, 0.0, 0.0; 0.0, 2.0, 0.0; 0.0, 0.0, 2.0],
        mat![f32 => 1.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, -1.0],
        mat![f32 => 1.0, 0.1, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, 1.0],
    ] {
        assert!(Quaternion::from_rotation_matrix(&invalid).is_none());
        assert!(RotationMatrix::from_matrix(invalid).is_none());
        assert!(Rotation::<Car, Sensor>::from_matrix(invalid).is_none());
    }
    for raw in [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ] {
        let r = Rotation::<Car, Sensor>::new(raw).unwrap();
        let rebuilt = Rotation::<Car, Sensor>::from_matrix(r.matrix()).unwrap();
        assert_eq!(rebuilt.matrix(), r.matrix());
    }
}

#[test]
fn frames_composition_and_corrections_follow_destination_first_convention() {
    let r_cs =
        Rotation::<Car, Sensor>::from_euler_zyx(0.0, 0.0, core::f32::consts::FRAC_PI_2).unwrap();
    let r_ec = Rotation::<World, Car>::from_euler_zyx(0.1, -0.2, 0.3).unwrap();
    let r_es = r_ec * r_cs;
    let sensor = Vector3::<Sensor>::new(1.0, 0.0, 0.0);
    let car = r_cs * sensor;
    assert!((car.y - 1.0).abs() < 2e-7 && car.x.abs() < 2e-7);
    let direct = r_es * sensor;
    let staged = r_ec * car;
    assert!((direct - staged).norm() < 3e-7);
    assert!((r_es.inverse() * direct - sensor).norm() < 4e-7);
    let unchanged = r_es
        .corrected(Vector3::<World>::new(0.0, 0.0, 0.0))
        .unwrap();
    assert_eq!(unchanged.quaternion(), r_es.quaternion());
    assert!(r_es.corrected(Vector3::new(f32::MAX, 0.0, 0.0)).is_none());
    assert!(r_es.corrected(Vector3::new(f32::NAN, 0.0, 0.0)).is_none());
    let mut repeated = Rotation::<World, World>::identity();
    let delta = Rotation::<World, World>::from_euler_zyx(0.0001, -0.0002, 0.0003).unwrap();
    for _ in 0..1000 {
        repeated = repeated * delta;
    }
    assert!((repeated.quaternion().norm_squared() - 1.0).abs() < 3e-7);
}

#[test]
fn euler_zyx_roundtrips_regular_and_singular_rotations() {
    for (roll, pitch, yaw) in [
        (0.4_f64, -0.2, 0.7),
        (0.3, core::f64::consts::FRAC_PI_2, 0.9),
        (-0.7, -core::f64::consts::FRAC_PI_2, 1.2),
        (0.4, 1.0, -2.3),
    ] {
        let r = UnitQuaternion::from_euler_zyx(roll, pitch, yaw).unwrap();
        let angles = r.euler_zyx();
        let rebuilt = UnitQuaternion::from_euler_zyx(angles.x, angles.y, angles.z).unwrap();
        assert!((rebuilt.matrix() - r.matrix()).norm() < 2e-15);
    }
}

#[test]
fn homogeneous_rotation_derivative_matches_independent_central_difference() {
    let q = Quaternion::new(0.4_f64, 0.3, -0.2, 0.6);
    let a = vector![f64 => 1.1; -0.7; 0.3];
    let jacobian = rotation_derivative(q, &a);
    let h = 1e-6;
    for column in 0..4 {
        let mut upper = q;
        let mut lower = q;
        upper[column] += h;
        lower[column] -= h;
        let derivative = (rotation_matrix(upper) * a - rotation_matrix(lower) * a) / (2.0 * h);
        for row in 0..3 {
            assert!((jacobian[(row, column)] - derivative[row]).abs() < 3e-10);
        }
    }
    assert!(
        (skew(&a) * vector![f64 => 0.2; 0.1; -0.3] - a.cross(&vector![f64 => 0.2; 0.1; -0.3]))
            .norm()
            < 1e-15
    );
}

#[test]
fn normalization_derivative_matches_f64_model_across_f32_scales() {
    let raw = Quaternion::new(0.3_f32, -0.4, 0.5, 0.6);
    let direction = Quaternion::new(0.7_f32, 0.2, -0.5, 0.1);
    let raw64 = raw.into_array().map(f64::from);
    let direction64 = direction.into_array().map(f64::from);
    let norm = raw64.iter().map(|x| x * x).sum::<f64>().sqrt();
    let q = raw64.map(|x| x / norm);
    let projection = q.iter().zip(direction64).map(|(q, d)| *q * d).sum::<f64>();
    let expected: [f64; 4] = core::array::from_fn(|i| (direction64[i] - q[i] * projection) / norm);
    for scale in [1e-30_f32, 1.0, 1e30] {
        let actual = normalization_derivative(raw * scale, direction * scale);
        for i in 0..4 {
            assert!(actual[i].is_finite());
            assert!((f64::from(actual[i]) - expected[i]).abs() < 3e-7);
        }
    }
    let unit = UnitQuaternion::from_quaternion(raw).unwrap().quaternion();
    let angle = vector![f32 => 0.2; -0.4; 0.3];
    let restored = left_project(unit, left_lift(unit, &angle));
    assert!((restored - angle).norm() < 2e-7);
}

fn z_axis_jacobian(theta: f64) -> Matrix<3, 3, f64> {
    if theta == 0.0 {
        return Matrix::eye();
    }
    let diagonal = theta.sin() / theta;
    let off_diagonal = 2.0 * (theta * 0.5).sin().powi(2) / theta;
    mat![diagonal, -off_diagonal, 0.0; off_diagonal, diagonal, 0.0; 0.0, 0.0, 1.0]
}

#[test]
fn left_jacobian_preserves_f32_accuracy_and_uses_full_f64_precision() {
    for theta in [0.0_f64, 1e-9, 1e-5, 0.5, 0.99, 1.0, 2.5] {
        let a = vector![f64 => 0.0; 0.0; theta];
        assert!((left_jacobian(&a) - z_axis_jacobian(theta)).norm() < 4e-16);
        let single: Vector<3, f32> = a.cast();
        let actual: Matrix<3, 3, f64> = left_jacobian(&single).cast();
        assert!((actual - z_axis_jacobian(f64::from(theta as f32))).norm() < 3e-7);
    }
}

#[test]
fn euler_jacobians_match_left_and_right_rotation_perturbations() {
    use stack_algebra::robotics::{euler_zyx_left_jacobian, euler_zyx_right_jacobian, Unframed};
    let angles = vector![f64 => 0.4; -0.2; 0.7];
    let q = UnitQuaternion::from_euler_zyx(angles.x, angles.y, angles.z).unwrap();
    let left = euler_zyx_left_jacobian(&angles).unwrap();
    let right = euler_zyx_right_jacobian(&angles).unwrap();
    let h = 1e-7;
    for column in 0..3 {
        let mut delta = Vector::<3, f64>::zeros();
        delta[column] = h;
        let rotation =
            UnitQuaternion::from_rotation_vector(Vector3::<Unframed, f64>::from_vector(delta))
                .unwrap();
        let left_difference =
            ((rotation * q).euler_zyx() - (rotation.inverse() * q).euler_zyx()) / (2.0 * h);
        let right_difference =
            ((q * rotation).euler_zyx() - (q * rotation.inverse()).euler_zyx()) / (2.0 * h);
        for row in 0..3 {
            assert!((left[(row, column)] - left_difference[row]).abs() < 3e-9);
            assert!((right[(row, column)] - right_difference[row]).abs() < 3e-9);
        }
    }
    let lock = vector![f64 => 0.4; core::f64::consts::FRAC_PI_2; 0.7];
    assert!(euler_zyx_left_jacobian(&lock).is_none());
    assert!(euler_zyx_right_jacobian(&lock).is_none());
    assert!(euler_zyx_left_jacobian(&vector![f64 => f64::NAN; 0.0; 0.0]).is_none());
}
