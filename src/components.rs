//! Named vector components borrowed from the existing scalar storage.

use core::ops::{Deref, DerefMut};

use crate::Matrix;

macro_rules! components {
    ($(#[$meta:meta])* $name:ident, $n:literal, $($field:ident),+ $(,)?) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name<T> {
            $(#[doc = concat!("The `", stringify!($field), "` component.")]
            pub $field: T,)+
        }

        impl<T> $name<T> {
            /// Borrows named components from an array without copying its values.
            #[inline]
            pub fn from_array(values: &[T; $n]) -> &Self {
                // SAFETY: A homogeneous repr(C) struct has the same alignment,
                // field offsets and size as this array: each T starts at a
                // multiple of size_of::<T>(), which is a multiple of its
                // alignment. This also holds for zero-sized and over-aligned T.
                // All fields are initialized, and the returned shared borrow
                // is tied to values; no ownership is transferred.
                unsafe { &*(values as *const [T; $n]).cast::<Self>() }
            }

            /// Mutably borrows named components from the same array storage.
            #[inline]
            pub fn from_array_mut(values: &mut [T; $n]) -> &mut Self {
                // SAFETY: The representation argument is the same as in
                // from_array. The exclusive input borrow covers every field,
                // and the output cannot outlive or coexist with another use
                // of that borrow. This does not copy or drop any T.
                unsafe { &mut *(values as *mut [T; $n]).cast::<Self>() }
            }
        }
    };
}

components!(
    /// Named components of a two-dimensional column vector.
    ///
    /// `x` and `y` refer to elements 0 and 1 of the same vector storage.
    Xy,
    2,
    x,
    y
);
components!(
    /// Named components of a three-dimensional column vector.
    ///
    /// ```
    /// use stack_algebra::vector;
    /// let mut v = vector![1; 2; 3];
    /// v.x = 4;
    /// assert_eq!((v.x, v.y, v.z), (4, 2, 3));
    /// assert_eq!(v[0], 4);
    /// ```
    ///
    /// Component names are available only for the corresponding column-vector
    /// dimensions; a three-dimensional vector has no `w` component.
    ///
    /// ```compile_fail
    /// use stack_algebra::vector;
    /// let v = vector![1; 2; 3];
    /// let _ = v.w;
    /// ```
    Xyz,
    3,
    x,
    y,
    z
);
components!(
    /// Named components of a four-dimensional column vector, in `x, y, z, w`
    /// order. Quaternion components use [`Wxyz`] instead.
    Xyzw,
    4,
    x,
    y,
    z,
    w
);
components!(
    /// Scalar-first quaternion components, in `w, x, y, z` order.
    ///
    /// This view assigns names without changing the underlying order. A
    /// quaternion's scalar `w` occupies element 0, unlike a vector's `x`.
    Wxyz,
    4,
    w,
    x,
    y,
    z
);

macro_rules! vector_components {
    ($n:literal, $components:ident) => {
        impl<T> Deref for Matrix<$n, 1, T> {
            type Target = $components<T>;

            #[inline]
            fn deref(&self) -> &Self::Target {
                $components::from_array(&self.data[0])
            }
        }

        impl<T> DerefMut for Matrix<$n, 1, T> {
            #[inline]
            fn deref_mut(&mut self) -> &mut Self::Target {
                $components::from_array_mut(&mut self.data[0])
            }
        }
    };
}

vector_components!(2, Xy);
vector_components!(3, Xyz);
vector_components!(4, Xyzw);

impl<const M: usize, const N: usize, T> Matrix<M, N, T> {
    /// Borrows an element whose coordinates are checked at compile time.
    ///
    /// Use ordinary indexing when the coordinates are only known at runtime.
    /// This method emits no runtime bounds check.
    ///
    /// ```
    /// use stack_algebra::mat;
    /// let a = mat![1, 2, 3; 4, 5, 6];
    /// assert_eq!(*a.at::<1, 2>(), 6);
    /// ```
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let a = Matrix::<2, 3, i32>::zeros();
    /// let _ = a.at::<2, 0>();
    /// ```
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let a = Matrix::<2, 0, i32>::zeros();
    /// let _ = a.at::<0, 0>();
    /// ```
    #[inline]
    pub fn at<const R: usize, const C: usize>(&self) -> &T {
        const {
            assert!(R < M, "row is outside the matrix");
            assert!(C < N, "column is outside the matrix");
        }
        // SAFETY: The inline const assertions prove both coordinates are in
        // bounds for this exact Matrix instantiation. All elements of self
        // are initialized, and the result borrows self's existing storage.
        unsafe { self.data.get_unchecked(C).get_unchecked(R) }
    }

    /// Mutably borrows an element with compile-time coordinate checking.
    ///
    /// ```
    /// use stack_algebra::mat;
    /// let mut a = mat![1, 2; 3, 4];
    /// *a.at_mut::<0, 1>() = 9;
    /// assert_eq!(a[(0, 1)], 9);
    /// ```
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let mut a = Matrix::<2, 3, i32>::zeros();
    /// let _ = a.at_mut::<0, 3>();
    /// ```
    ///
    /// ```compile_fail
    /// use stack_algebra::Matrix;
    /// let mut a = Matrix::<0, 2, i32>::zeros();
    /// let _ = a.at_mut::<0, 0>();
    /// ```
    #[inline]
    pub fn at_mut<const R: usize, const C: usize>(&mut self) -> &mut T {
        const {
            assert!(R < M, "row is outside the matrix");
            assert!(C < N, "column is outside the matrix");
        }
        // SAFETY: The inline const assertions prove both coordinates are in
        // bounds. The exclusive matrix borrow covers the selected element
        // and prevents any simultaneous use of its storage through self.
        unsafe { self.data.get_unchecked_mut(C).get_unchecked_mut(R) }
    }
}
