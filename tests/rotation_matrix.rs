#![cfg(feature = "robotics")]

use core::mem::{align_of, size_of};
use stack_algebra::robotics::{Point3, Rotation, RotationMatrix, Vector3};
use stack_algebra::Matrix;

// Frame markers deliberately implement none of the value's public traits.
enum Sensor {}
enum Car {}
enum World {}

#[test]
fn frame_markers_add_no_storage_or_trait_bounds() {
    fn assert_traits<T: Copy + Clone + core::fmt::Debug + PartialEq>() {}
    assert_traits::<RotationMatrix<World, Sensor>>();
    assert_traits::<RotationMatrix<World, Sensor, f64>>();
    assert_eq!(
        size_of::<RotationMatrix<World, Sensor>>(),
        9 * size_of::<f32>()
    );
    assert_eq!(
        size_of::<RotationMatrix<World, Sensor, f64>>(),
        9 * size_of::<f64>()
    );
    assert_eq!(
        align_of::<RotationMatrix<World, Sensor>>(),
        align_of::<Matrix<3, 3>>()
    );
    assert_eq!(
        align_of::<RotationMatrix<World, Sensor, f64>>(),
        align_of::<Matrix<3, 3, f64>>()
    );
}

macro_rules! checked_matrix_cases {
    ($name:ident, $scalar:ty) => {
        #[test]
        fn $name() {
            let identity = Matrix::<3, 3, $scalar>::eye();
            let rotation = RotationMatrix::<World, Sensor, $scalar>::from_matrix(identity).unwrap();
            assert_eq!(rotation, RotationMatrix::identity());
            assert_eq!(rotation.as_matrix(), &identity);
            assert_eq!(rotation.into_matrix(), identity);

            for diagonal in [0.0, 2.0, -1.0, <$scalar>::NAN, <$scalar>::INFINITY] {
                let mut invalid = identity;
                *invalid.at_mut::<2, 2>() = diagonal;
                assert!(RotationMatrix::<World, Sensor, $scalar>::from_matrix(invalid).is_none());
            }
            let mut shear = identity;
            *shear.at_mut::<0, 1>() = 0.1;
            assert!(RotationMatrix::<World, Sensor, $scalar>::from_matrix(shear).is_none());
        }
    };
}
checked_matrix_cases!(matrix_boundaries_f32, f32);
checked_matrix_cases!(matrix_boundaries_f64, f64);

macro_rules! frame_action_cases {
    ($name:ident, $scalar:ty) => {
        #[test]
        #[allow(clippy::op_ref)] // Exercise every supported borrowing combination.
        fn $name() {
            // Quarter turns give an independent exact coordinate expectation.
            let c_wc = RotationMatrix::<World, Car, $scalar>::from_matrix(Matrix::from_rows([
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]))
            .unwrap();
            let c_cs = RotationMatrix::<Car, Sensor, $scalar>::from_matrix(Matrix::from_rows([
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ]))
            .unwrap();
            let c_ws: RotationMatrix<World, Sensor, $scalar> = c_wc * c_cs;
            assert_eq!(c_ws, &c_wc * c_cs);
            assert_eq!(c_ws, c_wc * &c_cs);
            assert_eq!(c_ws, &c_wc * &c_cs);
            assert_eq!(c_ws, c_wc.compose(&c_cs));

            let direction_s = Vector3::<Sensor, $scalar>::new(1.0, 2.0, 3.0);
            let direction_w = Vector3::<World, $scalar>::new(3.0, 1.0, 2.0);
            assert_eq!(c_ws * direction_s, direction_w);
            assert_eq!(&c_ws * direction_s, direction_w);
            assert_eq!(c_ws * &direction_s, direction_w);
            assert_eq!(&c_ws * &direction_s, direction_w);
            assert_eq!(c_wc * (c_cs * direction_s), direction_w);

            let point_s = Point3::<Sensor, $scalar>::new(1.0, 2.0, 3.0);
            let point_w = Point3::<World, $scalar>::new(3.0, 1.0, 2.0);
            assert_eq!(c_ws * point_s, point_w);
            assert_eq!(&c_ws * point_s, point_w);
            assert_eq!(c_ws * &point_s, point_w);
            assert_eq!(&c_ws * &point_s, point_w);

            let c_sw: RotationMatrix<Sensor, World, $scalar> = c_ws.inverse();
            assert_eq!(c_sw * direction_w, direction_s);
            assert_eq!(c_sw * point_w, point_s);
            assert_eq!(
                c_sw * c_ws,
                RotationMatrix::<Sensor, Sensor, $scalar>::identity()
            );
        }
    };
}
frame_action_cases!(frame_composition_and_action_f32, f32);
frame_action_cases!(frame_composition_and_action_f64, f64);

macro_rules! conversion_cases {
    ($name:ident, $scalar:ty, $large:expr, $tiny:expr) => {
        #[test]
        fn $name() {
            // Matrix conversion must retain the existing unit coefficients,
            // including the rounding obtained from extreme-magnitude input.
            for scale in [1.0, $large, $tiny] {
                let q = Rotation::<World, Sensor, $scalar>::new([
                    0.3 * scale,
                    -0.4 * scale,
                    0.5 * scale,
                    -0.6 * scale,
                ])
                .unwrap();
                let cached = q.to_rotation_matrix();
                assert_eq!(cached.as_matrix(), &q.matrix());

                // The framed action retains the raw Matrix * Vector kernel.
                let vector = Vector3::<Sensor, $scalar>::new(0.1, -2.0, 4.0);
                assert_eq!(
                    (cached * vector).into_vector(),
                    q.matrix() * vector.into_vector()
                );
                assert_eq!(cached.inverse().into_matrix(), q.matrix().transpose());
            }
        }
    };
}
conversion_cases!(
    unit_conversion_preserves_coefficients_f32,
    f32,
    1.0e30,
    1.0e-40
);
conversion_cases!(
    unit_conversion_preserves_coefficients_f64,
    f64,
    1.0e300,
    1.0e-310
);
