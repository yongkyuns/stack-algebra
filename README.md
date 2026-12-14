# stack-algebra

[![Crates.io Version](https://img.shields.io/crates/v/stack-algebra.svg)](https://crates.io/crates/stack-algebra)
[![Docs.rs Latest](https://img.shields.io/badge/docs.rs-latest-blue.svg)](https://docs.rs/stack-algebra)
![Build Status](https://github.com/yongkyuns/stack-algebra/actions/workflows/ci.yml/badge.svg?branch=main)

Predictable linear algebra for embedded and robotics workloads: fixed-size and tightly bounded matrices, explicit storage, reusable workspaces, zero-copy caller buffers, and fixed-capacity sparse/block-sparse solvers that work in `no_std` environments.

`stack-algebra` is intentionally **not** a general replacement for Eigen, nalgebra, or faer for large dynamic dense/sparse workloads. Its focus is small-to-medium compile-time or bounded problems where storage, allocation behavior, and target portability matter.

## Status

This source tree prepares **`0.4.0`**; publication is pending. The manifest version is not evidence of a crates.io release, and the published crate may lag the API documented here. The declared and CI-tested MSRV for the `0.4` line is **Rust 1.87**.

- `cargo add stack-algebra` installs the current crates.io release.
- The examples below describe the current `0.4` development API unless noted otherwise.
- The [0.3 stabilization history](docs/stabilization-plan.md) records the preceding release work; [the changelog](CHANGELOG.md) describes the current API changes.
- The [release process](docs/releasing.md) documents MSRV, release qualification, and guarded publication.
- The [feature set](docs/features.md) is the capability/limitation reference.

## Core design

- `Matrix<M, N, T>` uses compile-time dimensions and inline column-major storage.
- The core requires no heap allocation and supports `no_std`.
- `MatrixBuf<MAX_ROWS, MAX_COLS, T>` provides bounded runtime-active dimensions.
- `Map`, `MapMut`, `StridedMap`, blocks, rows, and columns provide zero-copy views over caller-owned storage.
- Dense solvers include Cholesky, pivoted/non-pivoted LDLT, LU, Householder QR, column-pivoted QR, SVD, and self-adjoint eigendecomposition.
- Fixed-capacity scalar and block CSC/CSR types provide sparse matvec, symbolic/numeric reuse, Cholesky, and LDLT paths with explicit capacity diagnostics and fallback semantics.
- Optional `robotics` support includes frame-aware vectors, points, unit rotations, quaternions, skew/Euler operations, and rigid transforms.
- x86 SSE2/AVX2/FMA and AArch64 NEON kernels are selected at compile time where supported; portable scalar implementations remain the reference path.

Inline storage describes representation, not physical placement. Values may live on a task stack, in static storage, inside another state object, in an arena, or in caller-owned external buffers. Applications remain responsible for choosing placement that fits their RAM/stack budget.

## Install

For the latest published crates.io release:

```sh
cargo add stack-algebra
```

The current guide and examples track the `0.4` API being prepared for release. Until publication, evaluate that API directly from `main`:

```toml
[dependencies]
stack-algebra = { git = "https://github.com/yongkyuns/stack-algebra", branch = "main" }
```

For reproducible builds, replace `branch = "main"` with an exact `rev = "<commit>"` once you have selected the revision you want to consume.

### Choose the math implementation

The default `std` feature uses Rust's standard floating-point methods, including
compiler instructions and the math library linked for the platform. It does not
enable the Rust `libm` crate. Select the portable implementation explicitly when
building without `std`:

```toml
stack-algebra = { git = "https://github.com/yongkyuns/stack-algebra", branch = "main", default-features = false, features = ["portable-math"] }
```

| Configuration | Math implementation |
| --- | --- |
| Default, or `features = ["std"]` | Standard floating-point methods |
| `default-features = false, features = ["portable-math"]` | Rust `libm`, usable without `std` |
| Both features | Standard methods take precedence; portable math is explicitly permitted |
| Neither feature | Build error; no implementation is chosen silently |

Bare WebAssembly (`wasm32-unknown-unknown`) requires `portable-math` even with
`std`, because it has no system C math library for transcendental functions.
Keep both features to retain native square root while permitting that software
math. The browser configuration is therefore `features = ["portable-math"]`
with default features left enabled.

Matrix storage and algorithms remain allocation-free in either configuration.
The application controls its CPU/FPU flags, floating-point ABI, and linked
platform library. Selecting `std` guarantees which API is used; instruction and
library support still depend on the target. See [Platforms and embedded
use](docs/targets.md#math-implementation-and-target-settings) for the checks.

A minimal solver example is:

```rust
use stack_algebra::mat;

let a = mat![4.0_f64, 1.0; 1.0, 3.0];
let b = mat![1.0_f64; 2.0];
let factor = a.try_cholesky().expect("positive definite");
let x = factor.solve(&b);
assert!((a * x - b).norm() < 1.0e-12);
```

Eigen differential tests live in the non-published `tools/eigen-harness` package. The core crate has no Eigen feature, C++ build script, or `cc` build dependency. Repository CI installs Eigen only for that harness; ordinary core, `std`, and `robotics` consumers never perform Eigen discovery or compile the bridge.

## Common API patterns

```rust
use stack_algebra::{diag, eye, mat, vector, zeros, MatrixBuf};

let a = mat![
    1.0_f32, 2.0, 3.0;
    4.0, 5.0, 6.0;
];
let x = vector![1.0_f32; 2.0; 3.0];
let y = a * x;
assert_eq!(y, vector![14.0; 32.0]);

let noise = diag![0.1, 0.2, 0.3];
let covariance = a * noise * a.T();
let mut out = zeros!(); // Shape and scalar inferred from mul_into below.
let identity = eye!(2);
covariance.mul_into(&identity, &mut out);

let mut bounded = MatrixBuf::<6, 6, f32>::new(3, 3).unwrap();
bounded.resize_zeroed(4, 4).unwrap();
```

`mat!` and `matrix!` are equivalent. Like Rust arrays and `vec!`, literal
constructors infer one scalar type from all entries and the surrounding code.
A suffix on any entry or a typed destination selects precision without casting
values. Without context, floating-point literals default to `f64` and integers
to `i32`. Both `diag![0.1_f32, 0.2]` and `diag![0.1_f32; 8]` use `f32`.

The shaped `zeros!(rows, columns)`, `ones!(rows, columns)`, and `eye!(n)` forms
retain their `f32` defaults. `zeros!()`, `ones!()`, and `eye!()` infer their full
type from use.

These constructors produce the same fixed-size `Matrix` values used by the
explicit API. Shape errors and mixed scalar types remain compile-time errors;
there is no new storage wrapper, runtime shape check, or allocator dependency.
`diag!` creates a dense matrix with zero off-diagonal entries, using the same
inline storage as any square matrix of that size.

Core vectors expose named `.x/.y/.z/.w` fields for their exact dimensions.
`at::<ROW, COL>()` and constant-offset blocks reject invalid coordinates at
compile time. Enable `features = ["robotics"]` for `Rotation<To, From>`,
frame-aware vectors/points, and quaternion operations. The feature adds no
dependencies or heap storage. See [Robotics and safe access](docs/robotics.md)
for examples, quaternion conventions, and the `0.4` migration.

Dense factors support reusable solve/output paths, and mapped contiguous column-major inputs can reuse the optimized owned-matrix kernels without copying. Padded or arbitrary-stride views remain zero-copy and use the generic view path rather than silently materializing temporary matrices.

The repository keeps four executable teaching examples: [streaming square-root RLS](examples/recursive_least_squares.rs), [batch QR fitting from a borrowed buffer](examples/mapped_least_squares.rs), a [two-state position/velocity Kalman filter](examples/kalman_1d.rs), and [embedded storage budgeting](examples/embedded_resource_budget.rs). Build and documentation CI execute these examples. They demonstrate library usage, not full navigation systems or representative performance baselines. Start with [online calibration using RLS](docs/tutorial-recursive-least-squares.md); its estimator retains no sample history and is compiled through a separate `no_std` Cortex-M consumer. For model assumptions and other guidance, see [Tutorials](docs/tutorials.md), [Getting started](docs/getting-started.md), [API usage](docs/api-usage.md), and [Use cases](docs/use-cases.md).

## Validation and performance evidence

CI covers Rust 1.87 MSRV builds, representative runnable examples, host tests, rustdoc examples, formatting, Clippy, Miri, cross-target builds, native AArch64 tests, and QEMU smoke execution for representative Cortex-M, RISC-V32, and AArch64 paths. The project also records reproducible Cortex-M static-size and painted-stack measurements from isolated QEMU qualification workloads and enforces deliberately generous per-workload regression budgets on a pinned Rust 1.98.0 qualification toolchain.

Those checks are **not physical-device timing evidence**. No STM32/ESP/other real-device performance claim is made without a named-board measurement. Physical Cortex-M timing is a follow-up evidence tier, not a prerequisite for publishing the portable `0.4` library.

Performance claims are similarly evidence-scoped:

- short GitHub-hosted runs are regression triage;
- release comparisons require the pinned-machine qualification procedure;
- embedded timing claims require physical-target measurements.

See [Target support and evidence](docs/targets.md), [Target qualification](docs/target-qualification.md), [Benchmarking](docs/benchmarking.md), [Release benchmark qualification](docs/release-benchmarking.md), [Release process](docs/releasing.md), and [Solver invariant qualification](docs/solver-qualification.md).

## Documentation

The repository builds a combined mdBook guide and generated Rust API site. The documentation workflow tests examples, checks links/API coverage, and uploads the complete site artifact on pull requests. Successful pushes to `main` publish that combined site to GitHub Pages automatically.

Start at [docs/index.md](docs/index.md). The [roadmap](docs/roadmap.md) describes what is already established in the 0.3 line and what remains intentionally deferred.

## License

Dual-licensed under MIT or Apache-2.0. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
