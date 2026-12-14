# Getting started

This page is the shortest path from adding the crate to choosing a useful
matrix representation and solver.

## Install

This guide describes the `0.4` API. While `0.4.0` publication is pending,
use the development source rather than an older registry release:

```toml
[dependencies]
stack-algebra = { git = "https://github.com/yongkyuns/stack-algebra", branch = "main" }
```

For reproducible builds, replace `branch = "main"` with an exact reviewed
`rev = "<commit>"`. After `0.4.0` is published, the registry dependency will be
`stack-algebra = "0.4"`. These instructions do not assert that publication
has already occurred. See the [release process](releasing.md) for its gates.

The default `std` feature selects the platform's standard floating-point
methods. The fixed-size core stores data inline and does not require heap
allocation in either math configuration. To select portable `no_std` math,
use `default-features = false, features = ["portable-math"]`. Selecting neither
`std` nor `portable-math` is a build error. If both are enabled, `std` takes
precedence. Bare WebAssembly requires both to keep native square root while
explicitly allowing its software transcendental functions.

## Construct and combine matrices

Write the values and let Rust infer the dimensions. Commas separate columns;
semicolons separate rows:

```rust
use stack_algebra::{diag, mat, vector};

let dt = 0.01_f32;
let transition = mat![
    1.0, dt;
    0.0, 1.0;
];
let state = vector![10.0_f32; 2.0];
let covariance = diag![1.0, 0.1];
let process_noise = diag![0.001, 0.0001];

let predicted_state = transition * state;
let predicted_covariance = transition * covariance * transition.T() + process_noise;
```

`transition` is a `Matrix<2, 2, f32>` because its shape comes from the entries
and `dt` supplies the scalar type. `mat!` and `matrix!` are equivalent. All
literal constructors infer one scalar type from their values or surrounding
code. `vector!` uses the same syntax: semicolons make a column vector, commas a
row vector. `T()` returns a transposed copy.

| Construction | Example | Type selection |
| --- | --- | --- |
| Matrix literal | `mat![1.0_f32, 2.0; 3.0, 4.0]` | Shape from entries, `f32` from typed value |
| Inferred matrix | `mat![1.0, dt; 0.0, 1.0]` | Shape from entries, scalar from values or use |
| Diagonal values | `diag![0.1, 0.2, 0.3]` | Square dimension from value count, scalar from values or use |
| Repeated diagonal | `diag![0.1_f32; 8]` | Fixed `8`-by-`8`, `f32` from typed value |
| Existing diagonal array | `Matrix::from_diagonal(values)` | Dimensions and scalar from the array |
| Zero or one fill | `zeros!(2, 3)`, `ones!(2, 3, f64)` | Fixed dimensions, `f32` unless selected |
| Identity | `eye!(3)`, `eye!(3, f64)` | Fixed square dimension, `f32` unless selected |
| Fully inferred fill | `zeros!()`, `ones!()`, `eye!()` | Dimensions and scalar from destination or use |

All dimension arguments are compile-time constants. Diagonal literals accept
any fixed number of values, including one; they create a dense square matrix
with zero off-diagonal entries. `diag![value; N]` evaluates `value` once, then
copies it to the `N` diagonal entries.

### Choose precision once

Literal macros follow Rust's type inference, like arrays and `vec!`. An
unconstrained `mat![1.0, 2.0]` or `diag![1.0, 2.0]` stores `f64`, even though
the `Matrix` type defaults to `f32`; integer literals default to `i32`.
For embedded work, an `_f32` suffix on any value, an `f32` variable, or a typed
destination makes the intended precision clear. The first entry has no special
priority: all entries must have a compatible type. The shaped `zeros!`,
`ones!`, and `eye!` forms retain their `f32` defaults.

Constructors do not cast values or allow mixed `f32`/`f64` arithmetic. Use
`Matrix::cast` when you intentionally cross a precision boundary.

### Reuse output storage

Operators return fixed-size values and may use temporary matrices. They do
not allocate storage on the heap. For a loop where temporary storage matters,
reuse output with the existing `*_into` methods:

```rust
use stack_algebra::{mat, zeros};

let a = mat![1.0_f32, 2.0; 3.0, 4.0];
let mut product = zeros!();
a.mul_into(&a, &mut product); // Infers Matrix<2, 2, f32> for product.
```

Inference needs enough surrounding code to determine the type. A standalone
`let output = zeros!();` without a typed use is ambiguous.

## Name types at interfaces

The underlying type remains `Matrix<ROWS, COLS, Scalar>`. Dimensions are
compile-time constants, so every expression still checks shapes before the
program runs. Use explicit types for fields and function signatures; local
calculations can usually infer them:

```rust
use stack_algebra::{mat, Matrix, Vector};

fn predict(transition: &Matrix<2, 2>, state: &Vector<2>) -> Vector<2> {
    transition * state
}

let transition = mat![1.0, 0.01; 0.0, 1.0];
let state = mat![10.0; 2.0];
let next = predict(&transition, &state); // The signature selects f32.
```

`Vector`, `RowVector`, `Matrix2`, `Matrix3`, and `Matrix4` reduce repeated type
parameters. Aliases ending in `f` and `d` select `f32` and `f64`, respectively.

## Choose storage by ownership and shape

`Matrix` is the normal starting point, but it is not the only storage model.

| Situation | Use |
| --- | --- |
| Dimensions are known at compile time | `Matrix<M, N, T>` |
| Active dimensions vary but have a fixed maximum | `MatrixBuf<MAX_R, MAX_C, T>` |
| Data is already in a contiguous external buffer | `Map` / `MapMut` |
| Data is padded, row-major, or otherwise strided | `StridedMap` / `StridedMapMut` |
| You need a fixed submatrix without copying | `Block` / `BlockMut` |
| The matrix is sparse with a bounded pattern | Static CSC or block-sparse storage |

Views borrow the original storage. Use an owned `Matrix` only when you actually
want an owned snapshot.

## Choose a solver from the mathematics

The most important solver choice is the structure of the problem, not the API
name.

| Problem | Good starting point |
| --- | --- |
| Symmetric positive-definite system | Cholesky |
| Symmetric system that may be indefinite | LDLT |
| General square system | Partial-pivoting LU |
| Full-rank least squares | Householder QR |
| Least squares where rank detection matters | Column-pivoted QR |
| Rank-deficient or ill-conditioned least squares | SVD |
| Symmetric eigenvalue problem | Self-adjoint eigendecomposition |

For a general square system, `try_solve` factors and solves in one expression:

```rust
use stack_algebra::{mat, vector};

let a = mat![3.0_f64, 1.0; 1.0, 2.0];
let b = vector![5.0_f64; 5.0];
let x = a.try_solve(&b).unwrap();
assert!((a * x - b).norm() < 1e-12);
```

This uses partial-pivot LU. It reports `DecompositionError::Singular` for an
exact zero pivot and `NonFinite` for nonfinite inputs, factors, or results.
`try_inverse()` uses the same checks when an explicit inverse is required.
These checks do not estimate conditioning or introduce a numerical rank
threshold. Use pivoted QR or SVD when rank decisions are part of the problem.
An existing LU factor also offers `try_solve` and `try_inverse`; its ordinary
`solve` and `inverse` keep their unchecked numerical contract.

For example, solve a small SPD system with Cholesky:

```rust
use stack_algebra::{matrix, Cholesky};

let a = matrix![
    4.0_f64, 1.0;
    1.0,     3.0;
];
let b = matrix![1.0_f64; 2.0];

let factor = Cholesky::try_decompose(&a).expect("A must be positive definite");
let x = factor.solve(&b);
```

If the same kind of system is solved repeatedly, keep the factor object and
recompute it instead of rebuilding surrounding storage on every iteration.
[Choosing an API](api-usage.md) shows those reuse patterns.

## Normalize external values

`try_normalize()` returns `None` for an empty, zero, or nonfinite matrix or
vector. It scales finite nonzero components before computing their norm, so
even a vector whose original magnitude exceeds the scalar range has a valid
unit direction:

```rust
use stack_algebra::vector;

let direction = vector![f32::MAX; f32::MAX; 0.0].try_normalize().unwrap();
assert!((direction.norm() - 1.0).abs() < 2e-7);
assert!(vector![0.0_f32; 0.0; 0.0].try_normalize().is_none());
```

The existing `normalize()` directly divides by the norm and does not validate
the input. Checked normalization is an explicit operation; ordinary vector
arithmetic does not repeat it.

## `no_std` and embedded use

Select `portable-math` explicitly for a bare-metal target without `std`:

```toml
stack-algebra = { git = "https://github.com/yongkyuns/stack-algebra", branch = "main", default-features = false, features = ["portable-math"] }
```

An RTOS that provides Rust `std` can use the default implementation and its
linked platform math. Check CPU/FPU settings and the selected math library as
described in [Platforms and embedded use](targets.md#math-implementation-and-target-settings).

The fixed-size core is designed to work without `alloc`. Inline storage does
not mean a value must live on the call stack: it can be a local, a field in a
long-lived state object, a `static`, or data exposed through a borrowed view.

For embedded code, the main questions are:

1. Are the dimensions fixed or bounded?
2. Where should the storage live?
3. Is `f32` sufficient for the numerical problem?
4. Can factor/output storage be reused across loop iterations?
5. Has the final workload been measured on the actual target?

See [Platforms and embedded use](targets.md) for tested targets and the limits
of host/QEMU evidence.

## Next steps

- [Choosing an API](api-usage.md) — storage, solver, reuse, views, errors, and
  sparse patterns.
- [Common use cases](use-cases.md) — estimation, least squares, control,
  geometry, sparse systems, and MCU workflows.
- [Capabilities and limits](features.md) — the current API surface and explicit
  boundaries.
- [API reference](api-reference.md) — generated signatures, trait bounds, and
  item-level documentation.
