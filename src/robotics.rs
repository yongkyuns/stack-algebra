//! Frame-checked vectors, points, and scalar-first Hamilton rotations.
//!
//! `Rotation<To, From>` maps coordinates from `From` into `To`. Frame markers
//! occupy no storage. Named fields borrow existing scalars; framed values do
//! not implicitly convert to unframed matrices.
//!
//! ```
//! use stack_algebra::robotics::{Point3, Rotation, Vector3};
//! enum Sensor {}
//! enum Car {}
//! let acceleration = Rotation::<Car, Sensor>::identity()
//!     * Vector3::<Sensor>::new(1.0, 2.0, 3.0);
//! assert_eq!(acceleration.x, 1.0);
//! let mut velocity = Vector3::<Car>::default();
//! velocity += 0.5 * &acceleration;
//! let mut position = Point3::<Car, f64>::new(10.0, 20.0, 30.0);
//! position += (0.5 * velocity).cast::<f64>();
//! assert_eq!(position.x, 10.25);
//! ```
//!
//! ```compile_fail
//! use stack_algebra::robotics::Vector3;
//! enum Sensor {}
//! enum Car {}
//! let _ = Vector3::<Sensor>::new(1.0, 2.0, 3.0) + Vector3::<Car>::new(1.0, 2.0, 3.0);
//! ```
//!
//! ```compile_fail
//! use stack_algebra::robotics::{Rotation, Vector3};
//! enum Sensor {}
//! enum Car {}
//! let _ = Rotation::<Car, Sensor>::identity() * Vector3::<Car>::new(1.0, 2.0, 3.0);
//! ```
//!
//! ```compile_fail
//! use stack_algebra::robotics::Rotation;
//! enum Sensor {}
//! enum Car {}
//! enum World {}
//! let _ = Rotation::<Car, Sensor>::identity() * Rotation::<World, Sensor>::identity();
//! ```
//!
//! ```compile_fail
//! use stack_algebra::robotics::Point3;
//! enum World {}
//! let _ = Point3::<World>::new(1.0, 2.0, 3.0) + Point3::<World>::new(1.0, 2.0, 3.0);
//! ```
//!
//! Scalar conversion preserves the frame, and assignment has the same frame
//! and point rules as value arithmetic:
//!
//! ```compile_fail
//! use stack_algebra::robotics::Vector3;
//! enum Sensor {}
//! enum World {}
//! let sensor = Vector3::<Sensor>::new(1.0, 2.0, 3.0);
//! let _: Vector3<World, f64> = sensor.cast();
//! ```
//!
//! ```compile_fail
//! use stack_algebra::robotics::Vector3;
//! enum Sensor {}
//! enum World {}
//! let mut sensor = Vector3::<Sensor>::new(1.0, 2.0, 3.0);
//! sensor += &Vector3::<World>::new(1.0, 2.0, 3.0);
//! ```
//!
//! ```compile_fail
//! use stack_algebra::robotics::Point3;
//! enum World {}
//! let mut point = Point3::<World>::new(1.0, 2.0, 3.0);
//! point += Point3::<World>::new(1.0, 2.0, 3.0);
//! ```

use crate::{Matrix, MatrixScalar, Quaternion, Real, ReductionScalar, Vector, Wxyz, Xyz};
use core::{
    fmt,
    marker::PhantomData,
    ops::{
        Add, AddAssign, Deref, DerefMut, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub,
        SubAssign,
    },
};

type FrameInvariant<F> = PhantomData<fn(F) -> F>;

macro_rules! coordinates {
    ($(#[$docs:meta])* $name:ident) => {
        $(#[$docs])*
        #[repr(transparent)]
        #[must_use]
        pub struct $name<F, T = f32> {
            values: Vector<3, T>,
            frame: FrameInvariant<F>,
        }
        impl<F, T> $name<F, T> {
            /// Creates coordinates from their named components.
            #[inline]
            pub const fn new(x: T, y: T, z: T) -> Self { Self::from_array([x, y, z]) }
            /// Creates coordinates at an array boundary without conversion.
            #[inline]
            pub const fn from_array(values: [T; 3]) -> Self { Self::from_vector(Vector::from_columns([values])) }
            /// Explicitly assigns a frame to an owned unframed vector.
            #[inline]
            pub const fn from_vector(values: Vector<3, T>) -> Self { Self { values, frame: PhantomData } }
            /// Explicitly borrows the unframed vector storage.
            #[inline]
            pub const fn as_vector(&self) -> &Vector<3, T> { &self.values }
            /// Explicitly borrows mutable unframed storage.
            #[inline]
            pub const fn as_vector_mut(&mut self) -> &mut Vector<3, T> { &mut self.values }
            /// Removes the frame marker without copying elements.
            #[inline]
            pub fn into_vector(self) -> Vector<3, T> { self.values }
            /// Returns owned coordinates at an array boundary.
            #[inline]
            pub fn into_array(self) -> [T; 3] { let [values] = self.values.data; values }
            /// Converts scalars with Rust's primitive cast semantics, retaining the frame.
            ///
            /// This conversion is explicit and can lose precision or range when
            /// narrowing. It does not validate finiteness or change coordinate frames.
            #[inline]
            pub fn cast<U>(&self) -> $name<F, U>
            where
                T: Copy + crate::AsPrimitive<U>,
                U: 'static + Copy,
            {
                $name::from_vector(self.values.cast())
            }
        }
        impl<F, T: Real> $name<F, T> {
            /// Returns whether every component is finite.
            #[inline]
            pub fn is_finite(&self) -> bool { self.x.is_finite() && self.y.is_finite() && self.z.is_finite() }
        }
        impl<F, T> Deref for $name<F, T> {
            type Target = Xyz<T>;
            #[inline]
            fn deref(&self) -> &Self::Target { Xyz::from_array(&self.values.data[0]) }
        }
        impl<F, T> DerefMut for $name<F, T> {
            #[inline]
            fn deref_mut(&mut self) -> &mut Self::Target { Xyz::from_array_mut(&mut self.values.data[0]) }
        }
        impl<F, T> Index<usize> for $name<F, T> {
            type Output = T;
            #[inline]
            fn index(&self, index: usize) -> &T { &self.values[index] }
        }
        impl<F, T> IndexMut<usize> for $name<F, T> {
            #[inline]
            fn index_mut(&mut self, index: usize) -> &mut T { &mut self.values[index] }
        }
        impl<F, T: Copy> Copy for $name<F, T> {}
        impl<F, T: Copy + crate::Zero> Default for $name<F, T> {
            fn default() -> Self { Self::from_vector(Vector::zeros()) }
        }
        impl<F, T: Clone> Clone for $name<F, T> {
            fn clone(&self) -> Self { Self::from_vector(self.values.clone()) }
        }
        impl<F, T: PartialEq> PartialEq for $name<F, T> {
            fn eq(&self, rhs: &Self) -> bool { self.values == rhs.values }
        }
        impl<F, T: fmt::Debug> fmt::Debug for $name<F, T> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($name)).field(&self.values).finish()
            }
        }
    };
}
coordinates!(
    /// A three-dimensional direction or displacement expressed in frame `F`.
    Vector3
);
coordinates!(
    /// A point in frame `F`. Subtracting points produces a displacement;
    /// adding a displacement produces a point. Point-plus-point is undefined.
    Point3
);

impl<F, T: ReductionScalar> Vector3<F, T> {
    /// Computes the dot product with a vector in the same frame.
    #[inline]
    pub fn dot(&self, rhs: &Self) -> T {
        self.values.dot(&rhs.values)
    }
}
impl<F, T: Copy + Mul<Output = T> + Sub<Output = T>> Vector3<F, T> {
    /// Computes the cross product in the same frame.
    #[inline]
    pub fn cross(&self, rhs: &Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
}
impl<F, T: Real + ReductionScalar> Vector3<F, T> {
    /// Returns the scale-stable Euclidean norm.
    #[inline]
    pub fn norm(&self) -> T {
        self.values.norm()
    }
    /// Returns a unit direction, rejecting zero or non-finite coordinates.
    #[inline]
    pub fn normalized(&self) -> Option<Self> {
        Some(Self::from_array(crate::geometry::normalize_components(
            self.values.data[0],
        )?))
    }
}
impl<F, T: Copy + Add<Output = T>> Add for Vector3<F, T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::from_vector(self.values + rhs.values)
    }
}
impl<F, T: Copy + Sub<Output = T>> Sub for Vector3<F, T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::from_vector(self.values - rhs.values)
    }
}
impl<F, T: Copy + Mul<Output = T>> Mul<T> for Vector3<F, T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        Self::from_vector(self.values * rhs)
    }
}
impl<F, T: Copy + Div<Output = T>> Div<T> for Vector3<F, T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        Self::from_vector(self.values / rhs)
    }
}
impl<F, T: Copy + Neg<Output = T>> Neg for Vector3<F, T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}
impl<F, T: Copy + Add<Output = T>> Add<Vector3<F, T>> for Point3<F, T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Vector3<F, T>) -> Self {
        Self::from_vector(self.values + rhs.values)
    }
}
impl<F, T: Copy + Sub<Output = T>> Sub<Vector3<F, T>> for Point3<F, T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Vector3<F, T>) -> Self {
        Self::from_vector(self.values - rhs.values)
    }
}
impl<F, T: Copy + Sub<Output = T>> Sub for Point3<F, T> {
    type Output = Vector3<F, T>;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Vector3::from_vector(self.values - rhs.values)
    }
}

macro_rules! coordinate_assign {
    ($target:ident, $trait:ident, $method:ident) => {
        impl<F, T: Copy + $trait> $trait<Vector3<F, T>> for $target<F, T> {
            #[inline]
            fn $method(&mut self, rhs: Vector3<F, T>) {
                self.values.$method(rhs.values);
            }
        }
        impl<F, T: Copy + $trait> $trait<&Vector3<F, T>> for $target<F, T> {
            #[inline]
            fn $method(&mut self, rhs: &Vector3<F, T>) {
                self.values.$method(&rhs.values);
            }
        }
    };
}
coordinate_assign!(Vector3, AddAssign, add_assign);
coordinate_assign!(Vector3, SubAssign, sub_assign);
coordinate_assign!(Point3, AddAssign, add_assign);
coordinate_assign!(Point3, SubAssign, sub_assign);

macro_rules! vector_scalar_assign {
    ($trait:ident, $method:ident) => {
        impl<F, T: Copy + $trait> $trait<T> for Vector3<F, T> {
            #[inline]
            fn $method(&mut self, rhs: T) {
                self.values.$method(rhs);
            }
        }
        impl<F, T: Copy + $trait> $trait<&T> for Vector3<F, T> {
            #[inline]
            fn $method(&mut self, rhs: &T) {
                self.values.$method(rhs);
            }
        }
    };
}
vector_scalar_assign!(MulAssign, mul_assign);
vector_scalar_assign!(DivAssign, div_assign);

macro_rules! scalar_vector_mul {
    ($scalar:ty) => {
        impl<F> Mul<Vector3<F, $scalar>> for $scalar {
            type Output = Vector3<F, $scalar>;

            #[inline]
            fn mul(self, rhs: Vector3<F, $scalar>) -> Self::Output {
                rhs * self
            }
        }
        impl<F> Mul<&Vector3<F, $scalar>> for $scalar {
            type Output = Vector3<F, $scalar>;

            #[inline]
            fn mul(self, rhs: &Vector3<F, $scalar>) -> Self::Output {
                *rhs * self
            }
        }
    };
}
scalar_vector_mul!(f32);
scalar_vector_mul!(f64);

/// Marker for quaternion rotations without application-specific frame names.
pub enum Unframed {}
/// A unit quaternion without application-specific frame names.
pub type UnitQuaternion<T = f32> = Rotation<Unframed, Unframed, T>;

/// A finite Hamilton unit quaternion mapping `From` coordinates into `To`.
///
/// Exactly four scalars are stored in `[w,x,y,z]` order. Named fields are
/// read-only. Applying or inverting a rotation does not normalize it again.
///
/// ```compile_fail
/// use stack_algebra::robotics::UnitQuaternion;
/// let mut q = UnitQuaternion::<f32>::identity();
/// q.w = 2.0;
/// ```
#[repr(transparent)]
#[must_use]
pub struct Rotation<To, From, T = f32> {
    quaternion: Quaternion<T>,
    frames: FrameInvariant<(To, From)>,
}
impl<To, From, T: Copy> Copy for Rotation<To, From, T> {}
impl<To, From, T: Clone> Clone for Rotation<To, From, T> {
    fn clone(&self) -> Self {
        Self {
            quaternion: self.quaternion.clone(),
            frames: PhantomData,
        }
    }
}
impl<To, From, T: PartialEq> PartialEq for Rotation<To, From, T> {
    fn eq(&self, rhs: &Self) -> bool {
        self.quaternion == rhs.quaternion
    }
}
impl<To, From, T: fmt::Debug> fmt::Debug for Rotation<To, From, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Rotation").field(&self.quaternion).finish()
    }
}
impl<To, From, T> Deref for Rotation<To, From, T> {
    type Target = Wxyz<T>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.quaternion
    }
}

impl<To, From, T: Real + MatrixScalar + ReductionScalar> Rotation<To, From, T> {
    /// Normalizes finite nonzero scalar-first coefficients at an array boundary.
    #[inline]
    pub fn new(quaternion: [T; 4]) -> Option<Self> {
        Self::from_quaternion(Quaternion::from_array(quaternion))
    }
    /// Normalizes a finite nonzero general quaternion once.
    #[inline]
    pub fn from_quaternion(quaternion: Quaternion<T>) -> Option<Self> {
        Some(Self {
            quaternion: quaternion.normalized()?,
            frames: PhantomData,
        })
    }
    /// Returns an identity mapping between the selected frames.
    #[inline]
    pub fn identity() -> Self {
        Self {
            quaternion: Quaternion::identity(),
            frames: PhantomData,
        }
    }
    /// Returns a general quaternion for algebra or differentiation.
    #[inline]
    pub const fn quaternion(&self) -> Quaternion<T> {
        self.quaternion
    }
    /// Returns the rotation matrix without normalizing again.
    #[inline]
    pub fn matrix(&self) -> Matrix<3, 3, T> {
        rotation_matrix(self.quaternion)
    }
    /// Computes a reusable rotation matrix while preserving both frame types.
    ///
    /// The result stores nine scalars and no quaternion. Conversion reuses this
    /// rotation's unit invariant, without another normalization or validation.
    #[inline]
    pub fn to_rotation_matrix(&self) -> RotationMatrix<To, From, T> {
        RotationMatrix::from_unframed(crate::RotationMatrix::from_rotation(self))
    }
    /// Validates proper orthogonality, then stores the resulting unit quaternion.
    #[inline]
    pub fn from_matrix(matrix: Matrix<3, 3, T>) -> Option<Self> {
        Some(Self {
            quaternion: Quaternion::from_rotation_matrix(&matrix)?,
            frames: PhantomData,
        })
    }
    /// Rotates a direction into the destination frame without normalization.
    #[inline]
    pub fn rotate(&self, vector: Vector3<From, T>) -> Vector3<To, T> {
        Vector3::from_vector(self.matrix().matvec(vector.as_vector()))
    }
    /// Changes the expression frame of a point without adding translation.
    #[inline]
    pub fn rotate_point(&self, point: Point3<From, T>) -> Point3<To, T> {
        Point3::from_vector(self.matrix().matvec(point.as_vector()))
    }
    /// Returns the shortest relative angle in radians, in `[0, pi]`.
    ///
    /// A relative quaternion and `atan2` retain accuracy near zero, where
    /// `acos` of a rounded inner product would lose the small angle. Existing
    /// unit invariants avoid repeating quaternion normalization.
    #[inline]
    pub fn angular_distance(&self, other: &Self) -> T {
        let relative = self.quaternion * other.quaternion.conjugate();
        (T::one() + T::one()) * relative.vector().norm().atan2(relative.w.abs())
    }

    /// Returns the inverse mapping by conjugating the unit quaternion.
    #[inline]
    pub fn inverse(&self) -> Rotation<From, To, T> {
        Rotation {
            quaternion: self.quaternion.conjugate(),
            frames: PhantomData,
        }
    }
    // Products of finite unit rotations have finite nonzero norm. Restore their
    // unit length without the general constructor's separate scan and scaling.
    #[inline]
    fn from_product(quaternion: Quaternion<T>) -> Self {
        let norm = quaternion.norm_squared().sqrt();
        Self {
            quaternion: quaternion / norm,
            frames: PhantomData,
        }
    }
    /// Composes mappings, applying `rhs` first, and restores unit length.
    #[inline]
    pub fn compose<Source>(&self, rhs: &Rotation<From, Source, T>) -> Rotation<To, Source, T> {
        Rotation::from_product(self.quaternion * rhs.quaternion)
    }
    /// Applies a left correction in destination axes, with angles in radians.
    ///
    /// Zero preserves the coefficients exactly. Non-finite angles and an
    /// unrepresentable squared magnitude return `None`.
    #[inline]
    pub fn corrected(&self, angle: Vector3<To, T>) -> Option<Self> {
        if angle.x == T::zero() && angle.y == T::zero() && angle.z == T::zero() {
            return Some(*self);
        }
        let delta = rotation_vector_quaternion(angle.as_vector());
        if delta.as_array().iter().any(|x| !x.is_finite()) {
            return None;
        }
        Some(Self::from_product(delta * self.quaternion))
    }
    /// Creates a mapping from an axis-times-angle vector in destination axes.
    #[inline]
    pub fn from_rotation_vector(angle: Vector3<To, T>) -> Option<Self> {
        Self::from_quaternion(rotation_vector_quaternion(angle.as_vector()))
    }
    /// Creates `Rz(yaw) * Ry(pitch) * Rx(roll)`, with angles in radians.
    #[inline]
    pub fn from_euler_zyx(roll: T, pitch: T, yaw: T) -> Option<Self> {
        if !roll.is_finite() || !pitch.is_finite() || !yaw.is_finite() {
            return None;
        }
        let two = T::one() + T::one();
        let (sr, cr) = (roll / two).sin_cos();
        let (sp, cp) = (pitch / two).sin_cos();
        let (sy, cy) = (yaw / two).sin_cos();
        Self::from_quaternion(Quaternion::new(
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ))
    }
    /// Returns `[roll, pitch, yaw]` radians using the ZYX convention.
    ///
    /// Pitch lies in `[-pi/2,pi/2]`. At gimbal lock roll is zero and yaw contains
    /// the remaining rotation. Euler angles are not unique at that singularity.
    #[inline]
    pub fn euler_zyx(&self) -> Vector<3, T> {
        let m = self.matrix();
        let horizontal = m[(0, 0)].hypot(m[(1, 0)]);
        let pitch = (-m[(2, 0)]).atan2(horizontal);
        let two = T::one() + T::one();
        let (roll, yaw) = if horizontal > two * two * T::epsilon() {
            (m[(2, 1)].atan2(m[(2, 2)]), m[(1, 0)].atan2(m[(0, 0)]))
        } else {
            (T::zero(), (-m[(0, 1)]).atan2(m[(1, 1)]))
        };
        Vector::from_columns([[roll, pitch, yaw]])
    }
}
impl<To, Via, From, T: Real + MatrixScalar + ReductionScalar> Mul<Rotation<Via, From, T>>
    for Rotation<To, Via, T>
{
    type Output = Rotation<To, From, T>;
    #[inline]
    fn mul(self, rhs: Rotation<Via, From, T>) -> Self::Output {
        self.compose(&rhs)
    }
}
impl<To, From, T: Real + MatrixScalar + ReductionScalar> Mul<Vector3<From, T>>
    for Rotation<To, From, T>
{
    type Output = Vector3<To, T>;
    #[inline]
    fn mul(self, rhs: Vector3<From, T>) -> Self::Output {
        self.rotate(rhs)
    }
}
impl<To, From, T: Real + MatrixScalar + ReductionScalar> Mul<Point3<From, T>>
    for Rotation<To, From, T>
{
    type Output = Point3<To, T>;
    #[inline]
    fn mul(self, rhs: Point3<From, T>) -> Self::Output {
        self.rotate_point(rhs)
    }
}

/// A rotation matrix mapping `From` coordinates into `To`.
///
/// Use [`Rotation::to_rotation_matrix`] to compute a matrix once and reuse it
/// for several vectors or points. This value stores exactly nine scalars; frame
/// markers add no storage. [`Self::as_matrix`] explicitly borrows unframed
/// coefficients for Jacobian or covariance algebra without permitting mutation.
///
/// Composition uses ordinary matrix multiplication, and inverse uses transpose.
/// Neither operation normalizes or validates again, so floating-point roundoff
/// can accumulate during repeated composition.
///
/// ```
/// use stack_algebra::robotics::{Rotation, Vector3};
/// enum Sensor {}
/// enum World {}
/// let c_ws = Rotation::<World, Sensor>::identity().to_rotation_matrix();
/// let velocity_w = &c_ws * Vector3::<Sensor>::new(1.0, 2.0, 3.0);
/// let acceleration_w = c_ws * Vector3::<Sensor>::new(0.0, 0.0, -9.8);
/// assert_eq!(velocity_w.x, 1.0);
/// assert_eq!(acceleration_w.z, -9.8);
/// ```
///
/// Source frames must match for vectors, points, and composition:
///
/// ```compile_fail
/// use stack_algebra::robotics::{RotationMatrix, Vector3};
/// enum Sensor {}
/// enum World {}
/// let c_ws = RotationMatrix::<World, Sensor>::identity();
/// let _ = c_ws * Vector3::<World>::new(1.0, 2.0, 3.0);
/// ```
///
/// ```compile_fail
/// use stack_algebra::robotics::{Point3, RotationMatrix};
/// enum Sensor {}
/// enum World {}
/// let c_ws = RotationMatrix::<World, Sensor>::identity();
/// let _ = &c_ws * &Point3::<World>::new(1.0, 2.0, 3.0);
/// ```
///
/// ```compile_fail
/// use stack_algebra::robotics::RotationMatrix;
/// enum Sensor {}
/// enum Car {}
/// enum World {}
/// let c_ws = RotationMatrix::<World, Sensor>::identity();
/// let c_cw = RotationMatrix::<Car, World>::identity();
/// let _ = c_ws * c_cw;
/// ```
///
/// Coefficients stay read-only to preserve the rotation invariant:
///
/// ```compile_fail
/// use stack_algebra::robotics::RotationMatrix;
/// enum World {}
/// let mut c = RotationMatrix::<World, World>::identity();
/// *c.as_matrix().at_mut::<0, 0>() = 2.0;
/// ```
#[repr(transparent)]
#[must_use]
pub struct RotationMatrix<To, From, T = f32> {
    rotation: crate::RotationMatrix<T>,
    frames: FrameInvariant<(To, From)>,
}

impl<To, From, T: Copy> Copy for RotationMatrix<To, From, T> {}
impl<To, From, T: Clone> Clone for RotationMatrix<To, From, T> {
    fn clone(&self) -> Self {
        Self::from_unframed(self.rotation.clone())
    }
}
impl<To, From, T: PartialEq> PartialEq for RotationMatrix<To, From, T> {
    fn eq(&self, rhs: &Self) -> bool {
        self.rotation == rhs.rotation
    }
}
impl<To, From, T: fmt::Debug> fmt::Debug for RotationMatrix<To, From, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("RotationMatrix")
            .field(&self.rotation)
            .finish()
    }
}

impl<To, From, T> RotationMatrix<To, From, T> {
    #[inline]
    fn from_unframed(rotation: crate::RotationMatrix<T>) -> Self {
        Self {
            rotation,
            frames: PhantomData,
        }
    }

    /// Explicitly borrows unframed coefficients without permitting mutation.
    #[inline]
    pub const fn as_matrix(&self) -> &Matrix<3, 3, T> {
        self.rotation.matrix()
    }

    /// Removes the frame and rotation wrappers without copying elements.
    #[inline]
    pub fn into_matrix(self) -> Matrix<3, 3, T> {
        self.rotation.into_matrix()
    }
}

impl<To, From, T: Real + MatrixScalar + ReductionScalar> RotationMatrix<To, From, T> {
    /// Returns the identity mapping between the selected frames.
    #[inline]
    pub fn identity() -> Self {
        Self::from_unframed(crate::RotationMatrix::identity())
    }

    /// Validates a proper rotation and assigns the selected frame mapping.
    ///
    /// Non-finite matrices, scales, shears, and reflections are rejected.
    /// Orthogonality and determinant checks allow `64 * T::epsilon()` roundoff.
    #[inline]
    pub fn from_matrix(matrix: Matrix<3, 3, T>) -> Option<Self> {
        Some(Self::from_unframed(crate::RotationMatrix::from_matrix(
            matrix,
        )?))
    }

    /// Returns the reverse mapping by transposing the matrix.
    #[inline]
    pub fn inverse(&self) -> RotationMatrix<From, To, T> {
        RotationMatrix::from_unframed(self.rotation.inverse())
    }

    /// Composes mappings, applying `rhs` first, without renormalizing.
    #[inline]
    pub fn compose<Source>(
        &self,
        rhs: &RotationMatrix<From, Source, T>,
    ) -> RotationMatrix<To, Source, T> {
        RotationMatrix::from_unframed(self.rotation.compose(&rhs.rotation))
    }
}

macro_rules! rotation_matrix_product {
    ($lhs:ty, $rhs:ty) => {
        impl<To, Via, From, T: Real + MatrixScalar + ReductionScalar> Mul<$rhs> for $lhs {
            type Output = RotationMatrix<To, From, T>;
            #[inline]
            fn mul(self, rhs: $rhs) -> Self::Output {
                self.compose(&rhs)
            }
        }
    };
}
rotation_matrix_product!(RotationMatrix<To, Via, T>, RotationMatrix<Via, From, T>);
rotation_matrix_product!(RotationMatrix<To, Via, T>, &RotationMatrix<Via, From, T>);
rotation_matrix_product!(&RotationMatrix<To, Via, T>, RotationMatrix<Via, From, T>);
rotation_matrix_product!(&RotationMatrix<To, Via, T>, &RotationMatrix<Via, From, T>);

macro_rules! rotation_matrix_action {
    ($coordinates:ident, $lhs:ty, $rhs:ty) => {
        impl<To, From, T: Real + MatrixScalar + ReductionScalar> Mul<$rhs> for $lhs {
            type Output = $coordinates<To, T>;
            #[inline]
            fn mul(self, rhs: $rhs) -> Self::Output {
                $coordinates::from_vector(*self.as_matrix() * *rhs.as_vector())
            }
        }
    };
}
rotation_matrix_action!(Vector3, RotationMatrix<To, From, T>, Vector3<From, T>);
rotation_matrix_action!(Vector3, RotationMatrix<To, From, T>, &Vector3<From, T>);
rotation_matrix_action!(Vector3, &RotationMatrix<To, From, T>, Vector3<From, T>);
rotation_matrix_action!(Vector3, &RotationMatrix<To, From, T>, &Vector3<From, T>);
rotation_matrix_action!(Point3, RotationMatrix<To, From, T>, Point3<From, T>);
rotation_matrix_action!(Point3, RotationMatrix<To, From, T>, &Point3<From, T>);
rotation_matrix_action!(Point3, &RotationMatrix<To, From, T>, Point3<From, T>);
rotation_matrix_action!(Point3, &RotationMatrix<To, From, T>, &Point3<From, T>);

#[inline]
fn coefficient<T: Real>(value: f64) -> T {
    T::from(value).expect("rotation coefficient is representable")
}

#[inline]
fn basis_unit<T: Real + ReductionScalar>(value: &Vector<3, T>) -> Option<(Vector<3, T>, T)> {
    let norm = value.dot(value).sqrt();
    (norm.is_finite() && norm > T::zero()).then(|| (*value / norm, norm))
}

#[inline]
fn basis_unit_direction<T: Real + ReductionScalar>(
    value: &Vector<3, T>,
    direction: &Vector<3, T>,
) -> Option<Vector<3, T>> {
    let (unit, norm) = basis_unit(value)?;
    Some((*direction - unit * unit.dot(direction)) / norm)
}

/// Constructs a right-handed orthonormal basis with `primary` as its Z axis.
///
/// The secondary vector selects the X direction perpendicular to Z. Two cross
/// products retain that perpendicular direction when the vectors are nearly
/// parallel. Columns are the X, Y, and Z axes. Zero, parallel, or non-finite
/// directions and unrepresentable squared magnitudes return `None`; no angular
/// threshold is imposed.
#[inline]
fn orthonormal_basis<T: Real + ReductionScalar>(
    primary: &Vector<3, T>,
    secondary: &Vector<3, T>,
) -> Option<Matrix<3, 3, T>>
where
    for<'a> &'a T: Mul<&'a T, Output = T> + Sub<&'a T, Output = T>,
{
    let (z, _) = basis_unit(primary)?;
    let (x, _) = basis_unit(&z.cross(secondary).cross(&z))?;
    let y = z.cross(&x);
    Some(Matrix::from_columns([
        x.into_array(),
        y.into_array(),
        z.into_array(),
    ]))
}

/// Directional derivative of [`orthonormal_basis`], with axes in columns.
///
/// The base vectors must define a valid basis. Direction values participate in
/// ordinary floating-point arithmetic; non-finite derivatives propagate.
#[inline]
fn orthonormal_basis_direction<T: Real + ReductionScalar>(
    primary: &Vector<3, T>,
    secondary: &Vector<3, T>,
    primary_direction: &Vector<3, T>,
    secondary_direction: &Vector<3, T>,
) -> Option<Matrix<3, 3, T>>
where
    for<'a> &'a T: Mul<&'a T, Output = T> + Sub<&'a T, Output = T>,
{
    let (z, _) = basis_unit(primary)?;
    let dz = basis_unit_direction(primary, primary_direction)?;
    let transverse = z.cross(secondary);
    let dtransverse = dz.cross(secondary) + z.cross(secondary_direction);
    let horizontal = transverse.cross(&z);
    let dhorizontal = dtransverse.cross(&z) + transverse.cross(&dz);
    let (x, _) = basis_unit(&horizontal)?;
    let dx = basis_unit_direction(&horizontal, &dhorizontal)?;
    let dy = dz.cross(&x) + z.cross(&dx);
    Some(Matrix::from_columns([
        dx.into_array(),
        dy.into_array(),
        dz.into_array(),
    ]))
}

/// TRIAD rotation mapping two source directions into two target directions.
///
/// Primary directions align exactly; secondary directions set the remaining
/// rotation through their perpendicular components. Each pair must have
/// finite, nonzero primary and transverse directions. The squared magnitudes
/// must remain representable; zero, parallel, and non-finite pairs are rejected.
#[inline]
pub fn triad_rotation<T: Real + MatrixScalar + ReductionScalar>(
    source_primary: &Vector<3, T>,
    source_secondary: &Vector<3, T>,
    target_primary: &Vector<3, T>,
    target_secondary: &Vector<3, T>,
) -> Option<Matrix<3, 3, T>>
where
    for<'a> &'a T: Mul<&'a T, Output = T> + Sub<&'a T, Output = T>,
{
    Some(
        orthonormal_basis(target_primary, target_secondary)?
            * orthonormal_basis(source_primary, source_secondary)?.transpose(),
    )
}

/// Left rotation-vector derivative of [`triad_rotation`].
///
/// The first four vectors define the rotation; the last four are their
/// respective directions. The result is expressed in target axes and equals
/// the axial vector of the antisymmetric part of `dR * R.transpose()`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn triad_rotation_direction<T: Real + MatrixScalar + ReductionScalar>(
    source_primary: &Vector<3, T>,
    source_secondary: &Vector<3, T>,
    target_primary: &Vector<3, T>,
    target_secondary: &Vector<3, T>,
    source_primary_direction: &Vector<3, T>,
    source_secondary_direction: &Vector<3, T>,
    target_primary_direction: &Vector<3, T>,
    target_secondary_direction: &Vector<3, T>,
) -> Option<Vector<3, T>>
where
    for<'a> &'a T: Mul<&'a T, Output = T> + Sub<&'a T, Output = T>,
{
    let source = orthonormal_basis(source_primary, source_secondary)?;
    let target = orthonormal_basis(target_primary, target_secondary)?;
    let dsource = orthonormal_basis_direction(
        source_primary,
        source_secondary,
        source_primary_direction,
        source_secondary_direction,
    )?;
    let dtarget = orthonormal_basis_direction(
        target_primary,
        target_secondary,
        target_primary_direction,
        target_secondary_direction,
    )?;
    let rotation = target * source.transpose();
    let derivative = dtarget * source.transpose() + target * dsource.transpose();
    let tangent = derivative * rotation.transpose();
    let half = coefficient::<T>(0.5);
    Some(Vector::from_array([
        half * (*tangent.at::<2, 1>() - *tangent.at::<1, 2>()),
        half * (*tangent.at::<0, 2>() - *tangent.at::<2, 0>()),
        half * (*tangent.at::<1, 0>() - *tangent.at::<0, 1>()),
    ]))
}

/// Returns the skew matrix satisfying `skew(a) * b == a.cross(b)`.
#[inline]
pub fn skew<T: Real>(a: &Vector<3, T>) -> Matrix<3, 3, T> {
    Matrix::from_rows([
        [T::zero(), -a.z, a.y],
        [a.z, T::zero(), -a.x],
        [-a.y, a.x, T::zero()],
    ])
}

/// Multiplies general Hamilton quaternions; equivalent to `a * b`.
#[inline]
pub fn quaternion_product<T: Real>(a: Quaternion<T>, b: Quaternion<T>) -> Quaternion<T> {
    a * b
}

/// Exponential-map quaternion for a rotation vector in radians.
///
/// This arithmetic kernel does not validate or normalize. Non-finite inputs
/// and an overflowing squared magnitude propagate non-finite results. Use
/// [`Rotation::from_rotation_vector`] at unchecked input boundaries.
#[inline]
pub fn rotation_vector_quaternion<T: Real>(a: &Vector<3, T>) -> Quaternion<T> {
    let t2 = a.x * a.x + a.y * a.y + a.z * a.z;
    let (c, s) = if t2 < coefficient::<T>(1e-6) {
        (
            T::one() - t2 / coefficient(8.0) + t2 * t2 / coefficient(384.0),
            coefficient::<T>(0.5) - t2 / coefficient(48.0) + t2 * t2 / coefficient(3840.0),
        )
    } else {
        let t = t2.sqrt();
        let (s, c) = (t / coefficient(2.0)).sin_cos();
        (c, s / t)
    };
    Quaternion::new(c, s * a.x, s * a.y, s * a.z)
}

/// Homogeneous quaternion rotation matrix before normalization.
///
/// Unit coefficients produce a proper rotation. This polynomial form also
/// defines the derivative for arbitrary raw quaternion perturbations.
#[inline]
pub fn rotation_matrix<T: Real>(q: Quaternion<T>) -> Matrix<3, 3, T> {
    let d = q.w * q.w - (q.x * q.x + q.y * q.y + q.z * q.z);
    let two = T::one() + T::one();
    Matrix::from_rows([
        [
            d + two * q.x * q.x,
            two * q.x * q.y - two * q.w * q.z,
            two * q.x * q.z + two * q.w * q.y,
        ],
        [
            two * q.y * q.x + two * q.w * q.z,
            d + two * q.y * q.y,
            two * q.y * q.z - two * q.w * q.x,
        ],
        [
            two * q.z * q.x - two * q.w * q.y,
            two * q.z * q.y + two * q.w * q.x,
            d + two * q.z * q.z,
        ],
    ])
}

/// Derivative of homogeneous `C(q) * a` with respect to `[w,x,y,z]`.
#[inline]
pub fn rotation_derivative<T: Real>(q: Quaternion<T>, a: &Vector<3, T>) -> Matrix<3, 4, T> {
    let va = q.x * a.x + q.y * a.y + q.z * a.z;
    let two = T::one() + T::one();
    Matrix::from_rows([
        [
            two * (q.w * a.x + (q.y * a.z - q.z * a.y)),
            two * (va + q.x * a.x - a.x * q.x),
            two * (q.x * a.y - a.x * q.y + q.w * a.z),
            two * (q.x * a.z - a.x * q.z - q.w * a.y),
        ],
        [
            two * (q.w * a.y + (q.z * a.x - q.x * a.z)),
            two * (q.y * a.x - a.y * q.x - q.w * a.z),
            two * (va + q.y * a.y - a.y * q.y),
            two * (q.y * a.z - a.y * q.z + q.w * a.x),
        ],
        [
            two * (q.w * a.z + (q.x * a.y - q.y * a.x)),
            two * (q.z * a.x - a.z * q.x + q.w * a.y),
            two * (q.z * a.y - a.z * q.y - q.w * a.x),
            two * (va + q.z * a.z - a.z * q.z),
        ],
    ])
}

/// Lifts a left rotation-vector perturbation into quaternion coordinates.
#[inline]
pub fn left_lift<T: Real>(q: Quaternion<T>, a: &Vector<3, T>) -> Quaternion<T> {
    let half = coefficient::<T>(0.5);
    Quaternion::new(
        -half * (q.x * a.x + q.y * a.y + q.z * a.z),
        half * (q.w * a.x - (q.y * a.z - q.z * a.y)),
        half * (q.w * a.y - (q.z * a.x - q.x * a.z)),
        half * (q.w * a.z - (q.x * a.y - q.y * a.x)),
    )
}

/// Projects a quaternion perturbation into left rotation-vector coordinates.
///
/// `q` must have unit length; [`Rotation::quaternion`] establishes that contract.
#[inline]
pub fn left_project<T: Real>(q: Quaternion<T>, d: Quaternion<T>) -> Vector<3, T> {
    let two = T::one() + T::one();
    Vector::from_columns([[
        two * (-q.x * d.w + q.w * d.x + (q.y * d.z - q.z * d.y)),
        two * (-q.y * d.w + q.w * d.y + (q.z * d.x - q.x * d.z)),
        two * (-q.z * d.w + q.w * d.z + (q.x * d.y - q.y * d.x)),
    ]])
}

/// Cached derivative of quaternion normalization at one finite, nonzero value.
///
/// Repeated directions reuse the scale, norm and unit quaternion. Scaling both
/// the original quaternion and a direction leaves the derivative unchanged.
#[derive(Clone, Copy, Debug)]
pub struct QuaternionNormalization<T = f32> {
    scale: T,
    inverse_norm: T,
    unit: Quaternion<T>,
}

impl<T: Real> QuaternionNormalization<T> {
    /// Constructs a reusable derivative, rejecting zero or non-finite input.
    #[inline]
    pub fn new(raw: Quaternion<T>) -> Option<Self> {
        if !raw.as_array().iter().all(|x| x.is_finite())
            || raw.as_array().iter().all(|x| *x == T::zero())
        {
            return None;
        }
        Some(Self::from_raw(raw))
    }

    #[inline]
    fn from_raw(raw: Quaternion<T>) -> Self {
        let scale = raw.as_array().iter().fold(T::zero(), |a, x| a.max(x.abs()));
        let scaled = raw / scale;
        let norm = scaled
            .as_array()
            .iter()
            .fold(T::zero(), |a, x| a + *x * *x)
            .sqrt();
        Self {
            scale,
            // Maximum-component scaling bounds the norm in [1, 2].
            inverse_norm: T::one() / norm,
            unit: scaled / norm,
        }
    }

    /// Applies the derivative to a quaternion perturbation. Invalid directions
    /// propagate through ordinary floating-point arithmetic.
    #[inline]
    pub fn apply(&self, direction: Quaternion<T>) -> Quaternion<T> {
        let direction = direction / self.scale;
        let projection = self
            .unit
            .as_array()
            .iter()
            .zip(direction.as_array())
            .fold(T::zero(), |a, (q, d)| a + *q * *d);
        (direction - self.unit * projection) * self.inverse_norm
    }
}

/// Directional derivative of stable quaternion normalization.
///
/// `raw` must be finite and nonzero. This unchecked arithmetic kernel is for
/// validated model states; invalid inputs propagate non-finite results. Joint
/// scaling of `raw` and `direction` leaves the result unchanged.
#[inline]
pub fn normalization_derivative<T: Real>(
    raw: Quaternion<T>,
    direction: Quaternion<T>,
) -> Quaternion<T> {
    QuaternionNormalization::from_raw(raw).apply(direction)
}

/// Left Jacobian of the 3D rotation exponential map.
///
/// The small-angle branch avoids cancellation. The f32 path retains its
/// angle^8 approximation; f64 retains terms through angle^16 so its truncation
/// stays below double-precision roundoff for squared angles below one.
#[inline]
pub fn left_jacobian<T: Real + MatrixScalar>(a: &Vector<3, T>) -> Matrix<3, 3, T> {
    let t2 = a.x * a.x + a.y * a.y + a.z * a.z;
    let (b, c) = if t2 < T::one() {
        if T::epsilon() >= coefficient::<T>(f32::EPSILON as f64) {
            (
                coefficient::<T>(0.5)
                    + t2 * (-T::one() / coefficient(24.0)
                        + t2 * (T::one() / coefficient(720.0)
                            + t2 * (-T::one() / coefficient(40_320.0)
                                + t2 / coefficient(3_628_800.0)))),
                T::one() / coefficient(6.0)
                    + t2 * (-T::one() / coefficient(120.0)
                        + t2 * (T::one() / coefficient(5_040.0)
                            + t2 * (-T::one() / coefficient(362_880.0)
                                + t2 / coefficient(39_916_800.0)))),
            )
        } else {
            let denominators = [
                (2.0, 6.0),
                (24.0, 120.0),
                (720.0, 5_040.0),
                (40_320.0, 362_880.0),
                (3_628_800.0, 39_916_800.0),
                (479_001_600.0, 6_227_020_800.0),
                (87_178_291_200.0, 1_307_674_368_000.0),
                (20_922_789_888_000.0, 355_687_428_096_000.0),
                (6_402_373_705_728_000.0, 121_645_100_408_832_000.0),
            ];
            let mut b = T::zero();
            let mut c = T::zero();
            for (i, (bd, cd)) in denominators.into_iter().enumerate().rev() {
                let sign = if i % 2 == 0 { T::one() } else { -T::one() };
                b = sign / coefficient(bd) + t2 * b;
                c = sign / coefficient(cd) + t2 * c;
            }
            (b, c)
        }
    } else {
        let t = t2.sqrt();
        let half_sin = (coefficient::<T>(0.5) * t).sin();
        (
            (T::one() + T::one()) * half_sin * half_sin / t2,
            (t - t.sin()) / (t2 * t),
        )
    };
    let s = skew(a);
    Matrix::<3, 3, T>::eye() + (s * b + (s * s) * c)
}

#[inline]
fn euler_pitch<T: Real>(angles: &Vector<3, T>) -> Option<(T, T)> {
    if !angles.x.is_finite() || !angles.y.is_finite() || !angles.z.is_finite() {
        return None;
    }
    let (sine, cosine) = angles.y.sin_cos();
    let two = T::one() + T::one();
    (cosine.abs() > two * two * T::epsilon()).then_some((sine, cosine))
}

/// Jacobian of ZYX `[roll,pitch,yaw]` radians for a left rotation perturbation.
///
/// Perturbations are expressed in destination axes. Non-finite angles and
/// gimbal lock (`abs(cos(pitch)) <= 4 * epsilon`) return `None`; callers may
/// impose a wider application-specific limit when displaying uncertainty.
#[inline]
pub fn euler_zyx_left_jacobian<T: Real>(angles: &Vector<3, T>) -> Option<Matrix<3, 3, T>> {
    let (sp, cp) = euler_pitch(angles)?;
    let (sy, cy) = angles.z.sin_cos();
    Some(Matrix::from_rows([
        [cy / cp, sy / cp, T::zero()],
        [-sy, cy, T::zero()],
        [cy * sp / cp, sy * sp / cp, T::one()],
    ]))
}

/// Jacobian of ZYX `[roll,pitch,yaw]` radians for a right rotation perturbation.
///
/// Perturbations are expressed in source axes. Validation and the gimbal-lock
/// limit match [`euler_zyx_left_jacobian`].
#[inline]
pub fn euler_zyx_right_jacobian<T: Real>(angles: &Vector<3, T>) -> Option<Matrix<3, 3, T>> {
    let (sp, cp) = euler_pitch(angles)?;
    let (sr, cr) = angles.x.sin_cos();
    Some(Matrix::from_rows([
        [T::one(), sr * sp / cp, cr * sp / cp],
        [T::zero(), cr, -sr],
        [T::zero(), sr / cp, cr / cp],
    ]))
}
