//! Fixed-size 3D rotation and rigid/affine transform primitives.
//!
//! The geometry types use the same compile-time dimensions and scalar generic
//! as [`Matrix`](crate::Matrix). Constructors validate inputs that represent a
//! rotation and return `Option` when the value is degenerate or non-finite.
//! All values are plain fixed-size structs: creating or composing them does
//! not require a heap allocation.
//!
//! # Example
//!
//! ```
//! use stack_algebra::{vector, Isometry, Quaternion};
//!
//! let rotation = Quaternion::from_axis_angle(
//!     &vector![0.0_f64; 0.0; 1.0],
//!     core::f64::consts::FRAC_PI_2,
//! )
//! .unwrap();
//! let pose = Isometry::from_parts(
//!     rotation.to_rotation_matrix().unwrap(),
//!     vector![1.0_f64; 2.0; 3.0],
//! );
//! let point = pose.apply_point(&vector![1.0_f64; 0.0; 0.0]);
//! assert!((point[0] - 1.0).abs() < 1e-12);
//! assert!((point[1] - 3.0).abs() < 1e-12);
//! ```

use core::ops::{Deref, Mul};

use crate::{Matrix, MatrixScalar, Real, ReductionScalar, Vector, Wxyz};

/// Normalizes finite, nonzero components without forming their unscaled norm.
pub(crate) fn normalize_components<const N: usize, T: Real>(values: [T; N]) -> Option<[T; N]> {
    let [values] = crate::num::normalize_components([values])?;
    Some(values)
}

fn is_rotation_matrix<T: Real>(matrix: &Matrix<3, 3, T>) -> bool {
    if matrix.as_slice().iter().any(|value| !value.is_finite()) {
        return false;
    }
    let two = T::one() + T::one();
    let eight = two * two * two;
    let tolerance = eight * eight * T::epsilon();
    for row in 0..3 {
        for column in 0..3 {
            let mut gram = T::zero();
            for k in 0..3 {
                gram = gram + matrix[(row, k)] * matrix[(column, k)];
            }
            let expected = if row == column { T::one() } else { T::zero() };
            if !gram.is_finite() || (gram - expected).abs() > tolerance {
                return false;
            }
        }
    }
    let determinant = matrix[(0, 0)]
        * (matrix[(1, 1)] * matrix[(2, 2)] - matrix[(1, 2)] * matrix[(2, 1)])
        + matrix[(0, 1)] * (matrix[(1, 2)] * matrix[(2, 0)] - matrix[(1, 0)] * matrix[(2, 2)])
        + matrix[(0, 2)] * (matrix[(1, 0)] * matrix[(2, 1)] - matrix[(1, 1)] * matrix[(2, 0)]);
    (determinant - T::one()).abs() <= tolerance
}

fn scaled_components<const N: usize, T: Real>(values: [T; N]) -> Result<(T, T), T> {
    let mut scale = T::zero();
    for value in values {
        if !value.is_finite() {
            return Err(value.abs());
        }
        scale = scale.max(value.abs());
    }
    if scale == T::zero() {
        return Ok((scale, T::zero()));
    }
    let mut sum = T::zero();
    for value in values {
        let ratio = value.abs() / scale;
        sum = sum + ratio * ratio;
    }
    Ok((scale, sum))
}

fn stable_component_norm<const N: usize, T: Real>(values: [T; N]) -> T {
    match scaled_components(values) {
        Ok((scale, sum)) => scale * sum.sqrt(),
        Err(value) => value,
    }
}

/// A general scalar-first Hamilton quaternion with named `w`, `x`, `y`, `z` fields.
///
/// Arithmetic does not impose unit length. Use [`crate::robotics::Rotation`] or
/// [`crate::robotics::UnitQuaternion`] to retain a validated rotation invariant.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Quaternion<T = f32> {
    coefficients: [T; 4],
}

impl<T> Quaternion<T> {
    /// Creates a general quaternion from scalar-first components.
    #[inline]
    pub const fn new(w: T, x: T, y: T, z: T) -> Self {
        Self::from_array([w, x, y, z])
    }

    /// Creates a quaternion at a scalar-first array boundary.
    #[inline]
    pub const fn from_array(coefficients: [T; 4]) -> Self {
        Self { coefficients }
    }

    /// Creates a quaternion from a scalar-first four-element coefficient vector.
    #[inline]
    pub fn from_coefficients(coefficients: Vector<4, T>) -> Self {
        let [coefficients] = coefficients.data;
        Self { coefficients }
    }

    /// Returns scalar-first coefficients as an owned fixed-size column vector.
    #[inline]
    pub fn into_coefficients(self) -> Vector<4, T> {
        Vector::from_columns([self.coefficients])
    }

    /// Returns the owned scalar-first array without converting the values.
    #[inline]
    pub fn into_array(self) -> [T; 4] {
        self.coefficients
    }

    /// Borrows the scalar-first array for serialization or foreign interfaces.
    #[inline]
    pub const fn as_array(&self) -> &[T; 4] {
        &self.coefficients
    }
}

impl<T: Copy> Quaternion<T> {
    /// Returns the scalar component.
    #[inline]
    pub fn scalar(&self) -> T {
        self.w
    }

    /// Returns the three vector components.
    #[inline]
    pub fn vector(&self) -> Vector<3, T> {
        Vector::from_columns([[self.x, self.y, self.z]])
    }
}

impl<T> Deref for Quaternion<T> {
    type Target = Wxyz<T>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        Wxyz::from_array(&self.coefficients)
    }
}
impl<T> core::ops::DerefMut for Quaternion<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        Wxyz::from_array_mut(&mut self.coefficients)
    }
}
impl<T> core::ops::Index<usize> for Quaternion<T> {
    type Output = T;
    #[inline]
    fn index(&self, index: usize) -> &T {
        &self.coefficients[index]
    }
}
impl<T> core::ops::IndexMut<usize> for Quaternion<T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.coefficients[index]
    }
}

macro_rules! quaternion_binary {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<T: Copy + core::ops::$trait<Output = T>> core::ops::$trait for Quaternion<T> {
            type Output = Self;
            #[inline]
            fn $method(self, rhs: Self) -> Self {
                Self::new(self.w $op rhs.w, self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z)
            }
        }
    };
}
quaternion_binary!(Add, add, +);
quaternion_binary!(Sub, sub, -);

impl<T: Copy + core::ops::Neg<Output = T>> core::ops::Neg for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.w, -self.x, -self.y, -self.z)
    }
}
impl<T: Copy + Mul<Output = T>> Mul<T> for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        Self::new(self.w * rhs, self.x * rhs, self.y * rhs, self.z * rhs)
    }
}
impl<T: Copy + core::ops::Div<Output = T>> core::ops::Div<T> for Quaternion<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        Self::new(self.w / rhs, self.x / rhs, self.y / rhs, self.z / rhs)
    }
}
impl<T> Mul for Quaternion<T>
where
    T: Copy + Mul<Output = T> + core::ops::Add<Output = T> + core::ops::Sub<Output = T>,
{
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.w - (self.x * rhs.x + self.y * rhs.y + self.z * rhs.z),
            self.w * rhs.x + rhs.w * self.x + (self.y * rhs.z - self.z * rhs.y),
            self.w * rhs.y + rhs.w * self.y + (self.z * rhs.x - self.x * rhs.z),
            self.w * rhs.z + rhs.w * self.z + (self.x * rhs.y - self.y * rhs.x),
        )
    }
}

impl<T: Real + MatrixScalar + ReductionScalar> Quaternion<T> {
    /// Returns the identity quaternion.
    #[inline]
    pub fn identity() -> Self {
        Self::new(T::one(), T::zero(), T::zero(), T::zero())
    }

    /// Returns the direct sum of component squares, which can overflow.
    #[inline]
    pub fn norm_squared(&self) -> T {
        self.dot(self)
    }

    /// Returns the quaternion inner product.
    #[inline]
    pub fn dot(&self, rhs: &Self) -> T {
        self.w * rhs.w + self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    /// Returns a scale-stable norm, or infinity if the result is unrepresentable.
    #[inline]
    pub fn norm(&self) -> T {
        stable_component_norm(self.coefficients)
    }

    /// Normalizes every finite nonzero quaternion, including extreme magnitudes.
    #[inline]
    pub fn normalized(&self) -> Option<Self> {
        Some(Self::from_array(normalize_components(self.coefficients)?))
    }

    /// Returns the conjugate without imposing a unit-length constraint.
    #[inline]
    pub fn conjugate(&self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// Returns the multiplicative inverse when its components are representable.
    #[inline]
    pub fn inverse(&self) -> Option<Self> {
        let (scale, sum) = scaled_components(self.coefficients).ok()?;
        if scale == T::zero() {
            return None;
        }
        let inverse = (self.conjugate() / scale) / sum / scale;
        inverse
            .coefficients
            .iter()
            .all(|x| x.is_finite())
            .then_some(inverse)
    }

    /// Creates a unit quaternion from a finite angle and nonzero finite axis.
    #[inline]
    pub fn from_axis_angle(axis: &Vector<3, T>, angle: T) -> Option<Self> {
        if !angle.is_finite() {
            return None;
        }
        let [x, y, z] = normalize_components([axis.x, axis.y, axis.z])?;
        let (sine, cosine) = (angle / (T::one() + T::one())).sin_cos();
        Some(Self::new(cosine, x * sine, y * sine, z * sine))
    }

    /// Normalizes this quaternion and constructs a validated rotation matrix.
    #[inline]
    pub fn to_rotation_matrix(&self) -> Option<RotationMatrix<T>> {
        Some(RotationMatrix {
            matrix: crate::robotics::rotation_matrix(self.normalized()?),
        })
    }

    /// Validates finite proper orthogonality before converting a matrix.
    ///
    /// Shears, scales, and reflections are rejected. Accumulated roundoff up to
    /// `64 * T::epsilon()` is accepted in orthogonality and determinant checks.
    #[inline]
    pub fn from_rotation_matrix(m: &Matrix<3, 3, T>) -> Option<Self> {
        if !is_rotation_matrix(m) {
            return None;
        }
        let trace = m[(0, 0)] + m[(1, 1)] + m[(2, 2)];
        let two = T::one() + T::one();
        let four = two + two;
        let q = if trace > T::zero() {
            let s = two * (T::one() + trace).sqrt();
            Self::new(
                s / four,
                (m[(2, 1)] - m[(1, 2)]) / s,
                (m[(0, 2)] - m[(2, 0)]) / s,
                (m[(1, 0)] - m[(0, 1)]) / s,
            )
        } else if m[(0, 0)] >= m[(1, 1)] && m[(0, 0)] >= m[(2, 2)] {
            let s = two * (T::one() + m[(0, 0)] - m[(1, 1)] - m[(2, 2)]).sqrt();
            Self::new(
                (m[(2, 1)] - m[(1, 2)]) / s,
                s / four,
                (m[(0, 1)] + m[(1, 0)]) / s,
                (m[(0, 2)] + m[(2, 0)]) / s,
            )
        } else if m[(1, 1)] >= m[(2, 2)] {
            let s = two * (T::one() + m[(1, 1)] - m[(2, 2)] - m[(0, 0)]).sqrt();
            Self::new(
                (m[(0, 2)] - m[(2, 0)]) / s,
                (m[(1, 0)] + m[(0, 1)]) / s,
                s / four,
                (m[(1, 2)] + m[(2, 1)]) / s,
            )
        } else {
            let s = two * (T::one() + m[(2, 2)] - m[(0, 0)] - m[(1, 1)]).sqrt();
            Self::new(
                (m[(1, 0)] - m[(0, 1)]) / s,
                (m[(2, 0)] + m[(0, 2)]) / s,
                (m[(2, 1)] + m[(1, 2)]) / s,
                s / four,
            )
        };
        q.normalized()
    }

    /// Normalizes this general quaternion and applies its rotation to a vector.
    #[inline]
    pub fn rotate_vector(&self, vector: &Vector<3, T>) -> Option<Vector<3, T>> {
        Some(self.to_rotation_matrix()?.apply(vector))
    }

    /// Interpolates rotations along the shorter spherical arc.
    #[inline]
    pub fn slerp(&self, other: &Self, amount: T) -> Option<Self> {
        if !amount.is_finite() {
            return None;
        }
        let first = self.normalized()?;
        let mut second = other.normalized()?;
        let mut dot = first.dot(&second);
        if dot < T::zero() {
            second = -second;
            dot = -dot;
        }
        let near = T::epsilon().sqrt() * (T::one() + T::one());
        if dot > T::one() - near {
            return (first + (second - first) * amount).normalized();
        }
        let angle = dot.max(-T::one()).min(T::one()).acos();
        let sine = angle.sin();
        if !sine.is_finite() || sine == T::zero() {
            return None;
        }
        (first * (((T::one() - amount) * angle).sin() / sine)
            + second * ((amount * angle).sin() / sine))
            .normalized()
    }
}

/// An angle-axis representation of a 3D rotation.
///
/// The axis is normalized during construction. This representation is useful
/// at API boundaries where a rotation is naturally expressed as an axis and a
/// signed angle; convert it to a [`Quaternion`] or [`RotationMatrix`] for
/// repeated application.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct AngleAxis<T> {
    angle: T,
    axis: Vector<3, T>,
}

impl<T: Real + MatrixScalar + ReductionScalar> AngleAxis<T> {
    /// Creates a normalized angle-axis rotation.
    #[inline]
    pub fn new(axis: &Vector<3, T>, angle: T) -> Option<Self> {
        if !angle.is_finite() {
            return None;
        }
        Some(Self {
            angle,
            axis: Vector::from_columns([normalize_components([axis[0], axis[1], axis[2]])?]),
        })
    }

    /// Returns the rotation angle.
    #[inline]
    pub fn angle(&self) -> T {
        self.angle
    }

    /// Returns the normalized rotation axis.
    #[inline]
    pub fn axis(&self) -> &Vector<3, T> {
        &self.axis
    }

    /// Converts the angle-axis rotation to a quaternion.
    #[inline]
    pub fn to_quaternion(&self) -> Quaternion<T> {
        let half_angle = self.angle / (T::one() + T::one());
        let (sine, cosine) = half_angle.sin_cos();
        Quaternion::new(
            cosine,
            self.axis[0] * sine,
            self.axis[1] * sine,
            self.axis[2] * sine,
        )
    }

    /// Converts the angle-axis rotation to a rotation matrix.
    #[inline]
    pub fn to_rotation_matrix(&self) -> Option<RotationMatrix<T>> {
        self.to_quaternion().to_rotation_matrix()
    }
}

/// A validated 3D rotation matrix.
///
/// A `RotationMatrix` can only be constructed from an orthonormal, finite
/// 3-by-3 matrix or a valid quaternion. Its [`RotationMatrix::apply`] method
/// applies the rotation to a direction without translation.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct RotationMatrix<T> {
    matrix: Matrix<3, 3, T>,
}

/// A fixed-size rigid transform consisting of a rotation and translation.
///
/// `Isometry` models a pose in 3D. `apply_point` includes translation while
/// `apply_direction` intentionally omits it. Composition follows the usual
/// frame convention: `a.compose(&b)` applies `b` first, then `a`.
///
/// # Example
///
/// ```
/// use stack_algebra::{vector, Isometry, RotationMatrix};
/// let pose = Isometry::from_parts(RotationMatrix::identity(), vector![1.0_f32; 2.0; 3.0]);
/// assert_eq!(pose.apply_point(&vector![4.0_f32; 5.0; 6.0]), vector![5.0; 7.0; 9.0]);
/// assert_eq!(pose.apply_direction(&vector![4.0_f32; 5.0; 6.0]), vector![4.0; 5.0; 6.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Isometry<T> {
    rotation: RotationMatrix<T>,
    translation: Vector<3, T>,
}

/// A fixed-size affine transform represented by a homogeneous 4-by-4 matrix.
///
/// Affine transforms support a general 3-by-3 linear part (for example,
/// scaling or shear) plus translation. `from_matrix` validates the homogeneous
/// bottom row; use [`AffineTransform::from_parts`] when the two components are
/// already available separately.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct AffineTransform<T> {
    matrix: Matrix<4, 4, T>,
}

impl<T> RotationMatrix<T> {
    /// Borrows the underlying matrix without permitting coefficient changes.
    #[inline]
    pub const fn matrix(&self) -> &Matrix<3, 3, T> {
        &self.matrix
    }

    /// Removes the rotation wrapper without copying elements.
    #[inline]
    pub fn into_matrix(self) -> Matrix<3, 3, T> {
        self.matrix
    }
}

impl<T: Real + MatrixScalar + ReductionScalar> RotationMatrix<T> {
    // A Rotation has already established finite unit coefficients. Converting
    // it must not repeat normalization or matrix validation.
    #[inline]
    pub(crate) fn from_rotation<To, From>(
        rotation: &crate::robotics::Rotation<To, From, T>,
    ) -> Self {
        Self {
            matrix: rotation.matrix(),
        }
    }

    /// Returns the identity rotation.
    #[inline]
    pub fn identity() -> Self {
        Self {
            matrix: Matrix::eye(),
        }
    }

    /// Creates a rotation matrix from a quaternion.
    #[inline]
    pub fn from_quaternion(quaternion: &Quaternion<T>) -> Option<Self> {
        quaternion.to_rotation_matrix()
    }

    /// Creates a rotation matrix from an existing orthonormal matrix.
    #[inline]
    pub fn from_matrix(matrix: Matrix<3, 3, T>) -> Option<Self> {
        is_rotation_matrix(&matrix).then_some(Self { matrix })
    }

    /// Applies this rotation to a vector.
    #[inline]
    pub fn apply(&self, vector: &Vector<3, T>) -> Vector<3, T> {
        let mut output = Vector::<3, T>::zeros();
        self.matrix.matvec_into(vector, &mut output);
        output
    }

    /// Returns the inverse rotation.
    #[inline]
    pub fn inverse(&self) -> Self {
        Self {
            matrix: self.matrix.transpose(),
        }
    }

    /// Composes this rotation with `rhs`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            matrix: self.matrix * rhs.matrix,
        }
    }

    /// Converts this rotation to a unit quaternion.
    #[inline]
    pub fn to_quaternion(&self) -> Option<Quaternion<T>> {
        Quaternion::from_rotation_matrix(&self.matrix)
    }
}

impl<T: Real + MatrixScalar + ReductionScalar> Isometry<T> {
    /// Returns the identity transform.
    #[inline]
    pub fn identity() -> Self {
        Self {
            rotation: RotationMatrix::identity(),
            translation: Vector::zeros(),
        }
    }

    /// Creates a transform from a rotation and translation.
    #[inline]
    pub fn from_parts(rotation: RotationMatrix<T>, translation: Vector<3, T>) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    /// Returns the rotation component.
    #[inline]
    pub fn rotation(&self) -> &RotationMatrix<T> {
        &self.rotation
    }

    /// Returns the translation component.
    #[inline]
    pub fn translation(&self) -> &Vector<3, T> {
        &self.translation
    }

    /// Applies the transform to a point.
    #[inline]
    pub fn apply_point(&self, point: &Vector<3, T>) -> Vector<3, T> {
        self.rotation.apply(point) + self.translation
    }

    /// Applies only the rotational part to a direction.
    #[inline]
    pub fn apply_direction(&self, direction: &Vector<3, T>) -> Vector<3, T> {
        self.rotation.apply(direction)
    }

    /// Composes this transform with `rhs`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            rotation: self.rotation.compose(&rhs.rotation),
            translation: self.apply_point(&rhs.translation),
        }
    }

    /// Returns the inverse transform.
    #[inline]
    pub fn inverse(&self) -> Self {
        let rotation = self.rotation.inverse();
        Self {
            translation: rotation.apply(&(-self.translation)),
            rotation,
        }
    }

    /// Converts this transform to a homogeneous 4-by-4 matrix.
    #[inline]
    pub fn to_homogeneous(&self) -> Matrix<4, 4, T> {
        let mut matrix = Matrix::<4, 4, T>::eye();
        for row in 0..3 {
            for column in 0..3 {
                matrix[(row, column)] = self.rotation.matrix()[(row, column)];
            }
            matrix[(row, 3)] = self.translation[row];
        }
        matrix
    }

    /// Creates a transform from a homogeneous 4-by-4 matrix.
    #[inline]
    pub fn from_homogeneous(matrix: Matrix<4, 4, T>) -> Option<Self> {
        if matrix.as_slice().iter().any(|value| !value.is_finite()) {
            return None;
        }
        let tolerance = T::epsilon() * T::from(100).unwrap_or(T::one());
        let scale = T::one().max(matrix[(3, 3)].abs());
        if (matrix[(3, 3)] - T::one()).abs() > tolerance * scale {
            return None;
        }
        for column in 0..3 {
            if matrix[(3, column)].abs() > tolerance {
                return None;
            }
        }
        let rotation_matrix = Matrix::<3, 3, T>::from_fn(|row, column| matrix[(row, column)]);
        let rotation = RotationMatrix::from_matrix(rotation_matrix)?;
        let translation = Vector::from_columns([[matrix[(0, 3)], matrix[(1, 3)], matrix[(2, 3)]]]);
        Some(Self::from_parts(rotation, translation))
    }
}

impl<T: Real + MatrixScalar + ReductionScalar> AffineTransform<T> {
    /// Returns the identity affine transform.
    #[inline]
    pub fn identity() -> Self {
        Self {
            matrix: Matrix::eye(),
        }
    }

    /// Creates an affine transform from a linear part and translation.
    #[inline]
    pub fn from_parts(linear: Matrix<3, 3, T>, translation: Vector<3, T>) -> Self {
        let mut matrix = Matrix::<4, 4, T>::eye();
        for row in 0..3 {
            for column in 0..3 {
                matrix[(row, column)] = linear[(row, column)];
            }
            matrix[(row, 3)] = translation[row];
        }
        Self { matrix }
    }

    /// Creates an affine transform from a homogeneous matrix.
    #[inline]
    pub fn from_matrix(matrix: Matrix<4, 4, T>) -> Option<Self> {
        if matrix.as_slice().iter().any(|value| !value.is_finite()) {
            return None;
        }
        let tolerance = T::epsilon() * T::from(100).unwrap_or(T::one());
        let scale = T::one().max(matrix[(3, 3)].abs());
        if (matrix[(3, 3)] - T::one()).abs() > tolerance * scale {
            return None;
        }
        for column in 0..3 {
            if matrix[(3, column)].abs() > tolerance {
                return None;
            }
        }
        Some(Self { matrix })
    }

    /// Returns the homogeneous matrix.
    #[inline]
    pub fn matrix(&self) -> &Matrix<4, 4, T> {
        &self.matrix
    }

    /// Returns the linear part of the transform.
    #[inline]
    pub fn linear(&self) -> Matrix<3, 3, T> {
        Matrix::from_fn(|row, column| self.matrix[(row, column)])
    }

    /// Returns the translation part of the transform.
    #[inline]
    pub fn translation(&self) -> Vector<3, T> {
        Vector::from_columns([[
            self.matrix[(0, 3)],
            self.matrix[(1, 3)],
            self.matrix[(2, 3)],
        ]])
    }

    /// Applies the affine transform to a point.
    #[inline]
    pub fn apply_point(&self, point: &Vector<3, T>) -> Vector<3, T> {
        let mut output = Vector::<3, T>::zeros();
        for row in 0..3 {
            let mut value = self.matrix[(row, 3)];
            for column in 0..3 {
                value = value + self.matrix[(row, column)] * point[column];
            }
            output[row] = value;
        }
        output
    }

    /// Applies only the linear part to a direction.
    #[inline]
    pub fn apply_direction(&self, direction: &Vector<3, T>) -> Vector<3, T> {
        let mut output = Vector::<3, T>::zeros();
        for row in 0..3 {
            for column in 0..3 {
                output[row] = output[row] + self.matrix[(row, column)] * direction[column];
            }
        }
        output
    }

    /// Composes this affine transform with `rhs`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            matrix: self.matrix * rhs.matrix,
        }
    }

    /// Returns the inverse, or `None` when the linear part is singular.
    #[inline]
    pub fn inverse(&self) -> Option<Self> {
        let linear = self.linear();
        let factor = linear.partial_piv_lu();
        let determinant = factor.determinant();
        if !determinant.is_finite() || determinant.abs() <= T::epsilon() {
            return None;
        }
        let inverse_linear = factor.inverse();
        let inverse_translation = -(inverse_linear * self.translation());
        Some(Self::from_parts(inverse_linear, inverse_translation))
    }
}

impl<T: Real + MatrixScalar + ReductionScalar> Mul for AffineTransform<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        self.compose(&rhs)
    }
}

impl<T: Real + MatrixScalar + ReductionScalar> Mul for Isometry<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        self.compose(&rhs)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use crate::{matrix, vector, AffineTransform, AngleAxis, Isometry, Quaternion, RotationMatrix};

    #[test]
    fn rotates_vector_and_round_trips_matrix() {
        let axis = vector![0.0_f64; 0.0; 1.0];
        let quaternion = Quaternion::from_axis_angle(&axis, core::f64::consts::FRAC_PI_2)
            .expect("axis is nonzero");
        let vector = vector![1.0_f64; 0.0; 0.0];
        let rotated = quaternion
            .rotate_vector(&vector)
            .expect("quaternion is valid");
        assert_relative_eq!(rotated[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(rotated[1], 1.0, epsilon = 1e-12);
        let matrix = quaternion
            .to_rotation_matrix()
            .expect("quaternion is valid");
        let round_trip = matrix.to_quaternion().expect("matrix is a rotation");
        assert_relative_eq!(round_trip.norm(), 1.0, epsilon = 1e-12);
        assert_relative_eq!(matrix.apply(&vector), rotated, epsilon = 1e-12);
    }

    #[test]
    fn composition_and_inverse_cancel() {
        let first =
            Quaternion::from_axis_angle(&vector![1.0_f64; 0.0; 0.0], 0.3).expect("axis is nonzero");
        let second = Quaternion::from_axis_angle(&vector![0.0_f64; 1.0; 0.0], -0.7)
            .expect("axis is nonzero");
        let composed = first * second;
        let identity = composed * composed.inverse().expect("quaternion is nonzero");
        assert_relative_eq!(identity.scalar(), 1.0, epsilon = 1e-12);
        assert_relative_eq!(identity.vector()[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(identity.vector()[1], 0.0, epsilon = 1e-12);
        assert_relative_eq!(identity.vector()[2], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn rejects_zero_quaternion_and_invalid_rotation() {
        assert!(Quaternion::<f64>::new(0.0, 0.0, 0.0, 0.0)
            .to_rotation_matrix()
            .is_none());
        assert!(Quaternion::from_axis_angle(&vector![1.0_f64; 0.0; 0.0], f64::NAN).is_none());
        assert!(RotationMatrix::from_matrix(matrix![
            2.0_f64, 0.0, 0.0;
            0.0, 2.0, 0.0;
            0.0, 0.0, 2.0
        ])
        .is_none());
        assert!(AffineTransform::from_matrix(matrix![
            f64::NAN, 0.0, 0.0, 0.0;
            0.0, 1.0, 0.0, 0.0;
            0.0, 0.0, 1.0, 0.0;
            0.0, 0.0, 0.0, 1.0
        ])
        .is_none());
        assert!(Isometry::from_homogeneous(matrix![
            f64::NAN, 0.0, 0.0, 0.0;
            0.0, 1.0, 0.0, 0.0;
            0.0, 0.0, 1.0, 0.0;
            0.0, 0.0, 0.0, 1.0
        ])
        .is_none());
    }

    #[test]
    fn quaternion_and_axis_norms_scale_extreme_finite_values() {
        let large = Quaternion::new(1.0e308_f64, 0.0, 0.0, 0.0);
        assert_relative_eq!(large.norm(), 1.0e308, max_relative = 1e-15);
        let normalized = large.normalized().expect("large quaternion is nonzero");
        assert_relative_eq!(normalized.scalar(), 1.0, epsilon = 1e-15);
        let inverse = large.inverse().expect("large quaternion is invertible");
        assert_relative_eq!(inverse.scalar(), 1.0e-308, max_relative = 1e-12);

        let axis = vector![1.0e308_f64; 0.0; 0.0];
        assert!(AngleAxis::new(&axis, 0.25).is_some());
        assert!(Quaternion::from_axis_angle(&axis, 0.25).is_some());
    }

    #[test]
    fn isometry_composes_inverts_and_round_trips() {
        let first_rotation =
            Quaternion::from_axis_angle(&vector![0.0_f64; 0.0; 1.0], core::f64::consts::FRAC_PI_2)
                .expect("axis is nonzero")
                .to_rotation_matrix()
                .expect("quaternion is valid");
        let second_rotation = Quaternion::from_axis_angle(&vector![1.0_f64; 0.0; 0.0], 0.25)
            .expect("axis is nonzero")
            .to_rotation_matrix()
            .expect("quaternion is valid");
        let first = Isometry::from_parts(first_rotation, vector![1.0_f64; 2.0; 3.0]);
        let second = Isometry::from_parts(second_rotation, vector![-1.0_f64; 0.5; 2.0]);
        let composed = first.compose(&second);
        let point = vector![0.5_f64; -1.0; 2.0];
        let expected = first.apply_point(&second.apply_point(&point));
        assert_relative_eq!(composed.apply_point(&point), expected, epsilon = 1e-12);
        assert_relative_eq!(
            composed
                .inverse()
                .apply_point(&composed.apply_point(&point)),
            point,
            epsilon = 1e-12
        );
        let homogeneous = composed.to_homogeneous();
        let round_trip = Isometry::from_homogeneous(homogeneous).expect("matrix is valid");
        assert_relative_eq!(round_trip.apply_point(&point), expected, epsilon = 1e-12);
    }

    #[test]
    fn angle_axis_slerp_and_affine_transform_work() {
        let axis = vector![0.0_f64; 0.0; 1.0];
        let angle_axis =
            AngleAxis::new(&axis, core::f64::consts::FRAC_PI_2).expect("axis is nonzero");
        let halfway = Quaternion::identity()
            .slerp(&angle_axis.to_quaternion(), 0.5)
            .expect("quaternions are valid");
        let rotated = halfway
            .rotate_vector(&vector![1.0_f64; 0.0; 0.0])
            .expect("quaternion is valid");
        assert_relative_eq!(
            rotated[0],
            core::f64::consts::FRAC_1_SQRT_2,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            rotated[1],
            core::f64::consts::FRAC_1_SQRT_2,
            epsilon = 1e-12
        );

        let affine = AffineTransform::from_matrix(matrix![
            2.0_f64, 0.0, 0.0, 1.0;
            0.0, 3.0, 0.0, 2.0;
            0.0, 0.0, 4.0, 3.0;
            0.0, 0.0, 0.0, 1.0
        ])
        .expect("matrix is affine");
        let affine_from_parts = AffineTransform::from_parts(
            matrix![
                2.0_f64, 0.0, 0.0;
                0.0, 3.0, 0.0;
                0.0, 0.0, 4.0
            ],
            vector![1.0_f64; 2.0; 3.0],
        );
        assert_eq!(affine_from_parts.matrix(), affine.matrix());
        assert_eq!(affine.linear(), affine_from_parts.linear());
        assert_eq!(affine.translation(), vector![1.0_f64; 2.0; 3.0]);
        let point = vector![1.0_f64; 2.0; 3.0];
        assert_relative_eq!(
            affine.apply_point(&point),
            vector![3.0_f64; 8.0; 15.0],
            epsilon = 1e-12
        );
        let inverse = affine.inverse().expect("linear part is invertible");
        assert_relative_eq!(
            inverse.apply_point(&affine.apply_point(&point)),
            point,
            epsilon = 1e-12
        );
    }
}
