# Robotics and safe access

The fixed-size core supports readable expressions, named vector components,
and compile-time coordinates. Enable the optional `robotics` feature for
quaternions, frame-aware vectors and points, rotations, and their derivatives:

```toml
[dependencies]
stack-algebra = { git = "https://github.com/yongkyuns/stack-algebra", rev = "<selected-commit>", default-features = false, features = ["portable-math", "robotics"] }
```

The `0.4` source API is under development. The feature adds no dependencies;
both the core and robotics types support `no_std` without an allocator.

## Expressions and named components

```rust
use stack_algebra::{diag, mat, vector};

let a = mat![1.0_f32, 2.0, 3.0; 0.0, 1.0, 0.0; 0.0, 0.0, 1.0];
let mut v = vector![1.0_f32; 2.0; 3.0];
v.x += 0.5;
let y = a * v;
let covariance = a * diag![0.1, 0.2, 0.3] * a.T();
assert_eq!(y.y, 2.0);
```

`Vector<2, T>`, `Vector<3, T>`, and `Vector<4, T>` expose exactly the named
components their dimensions contain. A three-dimensional vector has no `.w`.
These fields borrow the vector's existing storage; they do not store another
copy or a pointer in each value. Assigning `v.x` changes element zero directly.
Numeric matrices and vectors also support `Default`, which initializes every
element to its scalar default and works with derived application defaults.

Primitive `f32` and `f64` scalars can multiply matrices and framed vectors from
either side, including borrowed operands. Framed vectors support `+=`, `-=`,
`*=`, and `/=`; points support adding or subtracting same-frame vectors.
Mathematical value types carry `#[must_use]`, so accidentally discarding a pure
operation's result produces a compiler warning.

Quaternion arrays retain the scalar-first Hamilton convention:

| Type | Element 0 | Element 1 | Element 2 | Element 3 |
| --- | --- | --- | --- | --- |
| `Vector<4, T>` | `x` | `y` | `z` | `w` |
| `Quaternion<T>` | `w` | `x` | `y` | `z` |

The named views are `Xy`, `Xyz`, `Xyzw`, and `Wxyz`. Their layout casts are
confined to the library and documented in [the unsafe-code audit](https://github.com/yongkyuns/stack-algebra/blob/main/UNSAFE.md).
Application code uses safe Rust.

## Constant coordinates and blocks

```rust
use stack_algebra::Matrix;

let mut covariance = Matrix::<21, 21>::eye();
*covariance.at_mut::<6, 6>() = 0.1;
let yaw_variance = *covariance.at::<8, 8>();
let attitude = covariance.block_at::<3, 3, 6, 6>();
```

`at::<ROW, COL>()` and `at_mut` prove the coordinates are inside the matrix
using a compile-time assertion. An invalid coordinate fails during compilation,
including access into an empty dimension. The implementation performs no runtime
bounds check. `block_at::<ROWS, COLS, ROW, COL>()` and `block_mut_at` similarly
prove the block extent, with overflow-safe dimension arithmetic.

Use ordinary indexing or checked dynamic block constructors when the coordinate
comes from runtime input. Such input must be validated. Inner loops can borrow a
validated slice once and iterate it, avoiding repeated indexing checks while
remaining safe. Fixed loop bounds may also let the compiler eliminate checks;
that is an optimization to inspect for the chosen build, not an API guarantee
for every dynamically indexed expression. View element access remains checked
unless its validity is proved by the optimizer or a constant accessor is used.

Constant access also works inside borrowed blocks, maps, and strided maps:
`view.at::<ROW, COL>()` and mutable `at_mut` do not repeat bounds checks. A
dynamic view still validates its offset, buffer length, and strides when it is
constructed. `row_at::<ROW>()` and `column_at::<COL>()` select matrix views at
compile time; their `at::<INDEX>()` methods check the local coordinate too.

Column-vector segments borrow the original elements directly:

```rust
use stack_algebra::vector;
let mut state = vector![10.0_f32; 20.0; 30.0; 1.0; 2.0; 3.0];
let delta = vector![0.2_f32; 0.4; 0.6];
*state.segment_mut_at::<3, 3>() += 0.5 * &delta;
assert_eq!(state.segment_at::<3, 3>().x, 1.1);
```

The parameters are length followed by start. The returned `&Vector<LEN, T>`
or `&mut Vector<LEN, T>` has no copied elements or stored offset; it supports
the same named components and arithmetic as an owning vector. Empty segments
are permitted, including at the end. Invalid or overflowing ranges fail to
compile. Mutable segments retain the source vector's exclusive borrow.

## Frames are part of the type

```rust
use stack_algebra::robotics::{Point3, Rotation, Vector3};

enum Sensor {}
enum Car {}
enum World {}

let acceleration_s = Vector3::<Sensor>::new(0.2, -0.1, -9.8);
let q_cs = Rotation::<Car, Sensor>::from_euler_zyx(0.01, -0.02, 0.0).unwrap();
let q_wc = Rotation::<World, Car>::from_euler_zyx(0.0, 0.0, 0.4).unwrap();
let q_ws = q_wc * q_cs;
let acceleration_w = q_ws * acceleration_s;
let position_w = Point3::<World>::new(10.0, 20.0, 0.0);
let next_position_w = position_w + Vector3::<World>::new(1.0, 0.0, 0.0);
```

`Rotation<To, From>` maps source coordinates into destination coordinates.
Composition checks the adjoining frames. Adding vectors from different frames,
rotating a vector with the wrong source frame, or adding two points fails to
compile. Frame markers occupy no storage. Explicit `as_vector`, `into_vector`,
`from_vector`, `from_array`, and `into_array` adapters support algebra and data
boundaries; implicit dereferencing exposes only named components, preserving
frame checks in arithmetic.

Use `vector.cast::<f64>()` or `point.cast::<f32>()` to change scalar precision
while retaining the same frame. These use the core matrix's explicit primitive
cast semantics: narrowing can lose precision or produce infinity. A scalar
cast never changes a coordinate frame or validates the numerical result.

## Raw quaternions and unit rotations

`Quaternion<T>` is a general quaternion. Multiplication is the Hamilton product,
with no implicit normalization. Its coefficients are writable because its
magnitude can be meaningful, including in quaternion derivatives.

`Rotation<To, From, T>` owns a private, validated unit quaternion. Construction
rejects zero and nonfinite input and normalizes finite nonzero values using a
scale-stable calculation. Composition and correction maintain the unit
invariant. Matrix conversion, inverse, and vector rotation reuse that invariant
without another normalization. Named coefficients are read-only on a rotation.
`UnitQuaternion<T>` is an alias for `Rotation<Unframed, Unframed, T>`, so there
is one implementation of unit rotations.

Checked matrix conversion accepts proper rotations and rejects scale, shear,
and reflection. `rotation_matrix` for a raw quaternion is the homogeneous
quadratic expression: it does not normalize its argument. Its derivative is
consistent with that expression. This matters when differentiating a numerical
integrator that normalizes its quaternion at a separate, explicit stage.

### Reuse a rotation matrix without losing its frames

`Rotation::to_rotation_matrix()` returns a
`robotics::RotationMatrix<To, From, T>`. It stores the nine matrix coefficients
and keeps the same compile-time frame checks as the quaternion representation:

```rust
use stack_algebra::robotics::{Rotation, Vector3};

enum Earth {}
enum Sensor {}
enum Car {}

let q_es = Rotation::<Earth, Sensor>::from_euler_zyx(0.1, -0.2, 0.3).unwrap();
let q_cs = Rotation::<Car, Sensor>::from_euler_zyx(0.0, 0.0, 0.2).unwrap();
let c_es = q_es.to_rotation_matrix();
let c_ce = q_cs.to_rotation_matrix() * c_es.inverse();
let velocity_e = Vector3::<Earth>::new(1.0, 2.0, 0.0);
let velocity_c = c_ce * velocity_e;
let force_e = c_es * Vector3::<Sensor>::new(0.0, 0.0, -9.81);
```

Conversion from a validated `Rotation` uses its unit invariant, without another
normalization or orthogonality check. Inverse transposes the matrix and swaps
its frame types; composition uses ordinary matrix multiplication. Repeated
matrix products can accumulate floating-point drift and are not automatically
orthogonalized. Quaternion composition remains available when maintaining unit
length during repeated integration is required.

`as_matrix()` explicitly borrows the coefficients for Jacobian or covariance
algebra. `into_matrix()` removes the frame information and returns the raw
matrix. Neither permits modifying a stored rotation. Constructing from external
coefficients uses checked `RotationMatrix::from_matrix`. There is no hidden
quaternion or additional cached state in the matrix representation, and frame
names occupy no runtime storage. The existing root `stack_algebra::RotationMatrix<T>`
continues to support unframed geometry callers.

The robotics module also supplies `skew`, rotation-vector conversion,
`left_jacobian`, quaternion lift/project and normalization derivatives, ZYX Euler
angles and left/right Euler Jacobians, and a stable `angular_distance`. Euler
Jacobians return `None` at their coordinate singularity.

`triad_rotation` aligns two direction pairs, using the primary direction and
the secondary direction's perpendicular component. Its matching
`triad_rotation_direction` supplies the left rotation-vector derivative in
target axes. Degenerate direction pairs are rejected without an arbitrary
minimum angle. Gravity, sensor models, and the choice of observations belong
to the application.

## Covariance operations in the core

`Factor<N, C>` stores a fixed-capacity row-contiguous noise factor.
`Udu<N>` stores a single-precision covariance as unit upper triangular `U` and
diagonal `D`, representing `U D Uᵀ`. They support semidefinite covariances with
exact zero directions. Invalid or indefinite inputs produce `NumericalError`;
the implementation does not silently add jitter or clamp negative pivots.

`Factor::compress_in_place` reduces a wide square-root factor with Givens
rotations, without squaring away representable tiny noise amplitudes. Its
column capacity is checked at compile time. `Udu::mahalanobis_psd` measures a
residual within the covariance's support: a zero-variance direction requires
an exactly zero transformed residual, with no variance floor.

The `covariance` module supplies marginalization and common-noise conditioning,
including considered coordinates, into a reusable `Conditioned<N, M>` output.
`projected_diagonal` computes the diagonal of `J P Jᵀ` without materializing the
full product and supports `f32` and `f64`. These numerical operations are
available without `robotics`; measurement models, sensor frames, gating policy,
and estimator state remain application concerns.

Use `Udu::from_full_factor_in_place(&mut factor)` when every fixed-capacity
column is active. For a constant destination offset,
`factor.copy_square_root_at::<COL>(&covariance)` checks the square-root extent
at compile time and writes directly into the existing columns. The checked
dynamic methods remain available for runtime counts and offsets.

Selected covariance operations belong to `Marginal`: use
`marginal.solve(&rhs)` and `marginal.mahalanobis_squared(&residual)`. Inputs are
compacted into `marginal.indices()` order; only the first `marginal.len()` entries
are read and solved tails are zero. The owner supplies its validated active
size, so callers cannot combine an arbitrary factor with an unrelated count.
The preceding `Udu::solve_leading` and `mahalanobis_leading` entry points are
deprecated compatibility wrappers around the same internal kernels. Zero active
pivots still report `Singular`.

Use ordinary operators for small expressions. For large workspaces, `mul_into`,
`matmul_view_into`, block views, and conditioning output parameters make the
destination explicit and avoid unnecessary full-matrix temporaries. Static
storage alone does not imply a small peak stack; inspect the actual application
build when choosing which expressions need reusable output buffers.

## Migrating from the preceding source API

- Enable `robotics` for the existing geometry exports.
- `Quaternion::vector()` now returns a three-component vector value.
- Replace duplicate application unit-quaternion wrappers with `Rotation` or
  `UnitQuaternion`; assign frame markers where coordinate mistakes matter.
- Use explicit array adapters at serialization/FFI boundaries. Keep mathematical
  state and expressions typed.
- Use named components and constant-coordinate methods for fixed locations;
  retain checked access for genuine runtime coordinates.
