# Changelog

All notable changes to `stack-algebra` are documented here. The project follows semantic versioning for the public Rust API.

## 0.4.0 — Unreleased

This development version contains intentional API changes to the preceding
`0.3` source tree. It does not assert a registry publication for either version.
Rust 1.87 remains the minimum supported version.

### Added

- Checked `Matrix::try_normalize`, `try_solve`, and `try_inverse`; checked LU
  solves and inversion with typed singular/nonfinite failures. Existing direct
  operations retain their numerical contract.
- `Rotation::to_rotation_matrix()` and frame-preserving cached rotation matrices
  with typed composition, inverse, vector/point operators, and explicit raw
  matrix adapters. Conversion reuses the unit invariant without normalization.
- Constant element access on blocks, maps, strided maps, and row/column views;
  constant row/column selection; and borrowed `segment_at::<LEN, START>()` /
  `segment_mut_at` vector views. Invalid fixed coordinates fail at compile time.
- Frame-preserving scalar casts, framed vector/point assignment operators, and
  `f32`/`f64` left multiplication for owned and borrowed matrices and vectors.
- `Marginal::solve` and `mahalanobis_squared` retain their validated active size;
  full-capacity UDU construction and constant-offset factor square-root copying.
- Compiler warnings for discarded mathematical values through `#[must_use]`.
- Named vector components (`.x`, `.y`, `.z`, `.w`) borrow the existing inline
  storage. `at::<ROW, COL>()`, `at_mut`, and constant-offset block methods reject
  invalid coordinates at compile time. Dynamic indices remain checked.
- Optional `robotics` support with frame-aware `Vector3`, `Point3`, and
  `Rotation<To, From>`. `UnitQuaternion` is an alias for an unframed rotation;
  it shares the same implementation and unit-length invariant.
- Shared quaternion derivatives, rotation-vector exponential/Jacobian, skew
  matrices, ZYX Euler conversion/Jacobians, and stable angular distance.
- Fixed-capacity covariance `Factor`, single-precision `Udu`, projected diagonal
  covariance, and common-noise conditioning with reusable output storage. Exact
  zero directions are retained; no diagonal jitter or eigenvalue clipping is
  applied silently.
- Explicit array adapters, element mapping, and matrix-view output copying for
  serialization and borrowed workspace boundaries.

### Changed

- Literal constructors `mat!` / `matrix!`, `vector!`, and `diag!` use ordinary
  Rust type inference from values or surrounding code, without a scalar-prefix
  syntax. `diag!` no longer forces `f32`: unconstrained floating-point literals
  default to `f64` and integer literals to `i32`. A typed value or destination
  selects precision; mixed explicit scalar types remain compile-time errors.
- Math selection is explicit. `std` is now the default and no longer enables
  the Rust `libm` dependency. Bare-metal consumers must use
  `default-features = false, features = ["portable-math"]`; selecting neither
  implementation is a build error. `std` takes precedence when both features
  are enabled. Bare WebAssembly also requires explicit `portable-math`
  permission for its software math runtime; retaining `std` keeps native
  square-root instructions. Existing `no_std` consumers must update features.
- The active-covariance methods `Udu::solve_leading` and
  `mahalanobis_leading` are deprecated. Call the corresponding `Marginal` methods
  with entries compacted into `indices()` order. Full `Udu::solve` and the
  semidefinite-support distance remain available.
- Geometry exports (`Quaternion`, `RotationMatrix`, `AngleAxis`, `Isometry`,
  `AffineTransform`) now require `features = ["robotics"]`. The feature adds no
  dependencies and remains compatible with `no_std`.
- `Quaternion::vector()` returns a `Vector<3, T>` value. Raw quaternion products
  remain Hamilton products and retain magnitude; checked `Rotation` values
  normalize on construction/composition and reuse their unit invariant during
  rotation, matrix conversion, and inverse.
- Quaternion normalization accepts any finite nonzero input, including extreme
  finite magnitudes. Checked rotation-matrix conversion rejects scale, shear,
  and reflection instead of silently interpreting them as a rotation.
- Quaternion storage and array adapters use `[w, x, y, z]`; named quaternion
  fields use that order. Four-dimensional vector components use `[x, y, z, w]`.

### Fixed

- Primitive scalar `mul_add` hooks use the qualified `num_traits` operation,
  preventing recursive trait dispatch in `no_std` builds while retaining fused
  arithmetic. The regression tests cover scalar and sparse products.

See [Robotics and safe access](docs/robotics.md) for migration examples and the
distinction between compile-time shape checks and runtime numerical validation.

## 0.3.0 — Pending publication

This section prepares the stable `0.3.0` release; no publication date or release tag is asserted. It builds on the development milestone below. Final qualification must identify the exact release commit before publication.

### Added

- `mat!` shorthand, arbitrary-length and repeated `diag!` literals,
  `Matrix::from_diagonal`, and context-inferred `zeros!()`, `ones!()`, and
  `eye!()`. All forms use the same fixed-size inline storage.
- Rust 1.87 minimum-supported-Rust-version declaration and CI gate.
- Executable estimation, mapped least-squares, and embedded resource-budget examples.
- Guarded manual release workflow with version verification, package validation, and optional crates.io publication.
- Reproducible Cortex-M code-size and stack regression budgets on the pinned qualification toolchain.
- Generated benchmark reference pages and retained benchmark provenance for the hosted performance snapshot.
- Extracted-package qualification runs six public consumer contract suites in debug/default, debug/`std`, and release/default configurations, including workspace rebuild, rejection-before-mutation, and inactive-value preservation tests.

### Fixed

- Matrix literals reject both shorter and longer rows at compile time, including
  extra entries that the previous literal parser silently discarded.
- Matrix storage and row views handle empty dimensions, zero-sized values, length overflow, and partially initialized iterator collection without invalid pointer arithmetic or leaked initialized values.
- `f32`/`f64` norms avoid premature square overflow and subnormal underflow for extreme finite inputs.
- Zero-column sparse patterns reject hidden entries, while empty sparse analysis, factorization, recomputation, and solves remain valid.
- Reusable sparse Cholesky and LDLT validate source structure before changing reusable outputs and synchronize destination patterns when needed. Numeric source-offset caches are not reused for incompatible source layouts.
- Cached sparse permutation accepts arbitrary destination patterns, checks source-offset bounds before destination mutation, and preserves inactive backing values. The original source-pattern reuse requirement remains; same-length coordinate changes require rebuilding the map.
- Release validation explicitly installs `rustfmt` and Clippy with its pinned toolchain and checks release-workflow PRs without enabling publication.
- `Matrix::from_fn` now drops every value already produced if the callback panics, matching the panic-safety guarantee of iterator collection instead of leaking partially initialized elements.
- Safe `FactorizationScalar` and `MatrixScalar` hooks now validate matching slice lengths, block ranges, and column indices before SIMD dispatch or mutation. This closes an out-of-bounds access path reachable through safe calls; portable defaults reject invalid inputs consistently. Valid numerical operations are unchanged.

### Changed

- Eigen differential testing now lives in the non-published `tools/eigen-harness` package. The core crate no longer exposes an Eigen feature or carries a C++ build script/`cc` build dependency; comparison coverage remains in CI.
- `Matrix::swap_rows` and `Matrix::swap_columns` now panic before mutation when either index is out of bounds, instead of silently ignoring invalid indices. Valid swaps, including self-swaps and swaps across an empty counterpart dimension, are unchanged. Callers that previously relied on the silent no-op must validate indices explicitly.
- Dense LDLT reusable multi-RHS solves reduce temporary storage and reuse factor traversal across RHS columns.
- Dense triangular multi-RHS solves use column-update traversal for measured larger-dimension cases while preserving small-size paths.
- x86 AVX2/FMA `f32` dot reduction uses shorter packet paths and in-register reduction for small and medium vectors.
- Performance documentation distinguishes accepted production improvements, hosted nightly snapshots, and pinned release qualification.
- `0.3` documentation treats physical-device timing as optional evidence while prohibiting unmeasured hardware performance claims.
- Release qualification distinguishes short hosted regression measurements, pinned-host release comparisons, and physical-target timing evidence.

### Evidence scope

Existing hosted measurements are historical, workload-specific regression evidence, not cross-library performance claims for this release. No physical-device timing claim is made. The rejected cached-permutation optimization from PR #54 and its diagnostic rewrite are not included.

## 0.3.0-alpha.1 development milestone — 2026-08-21

This heading records development history, not a verified registry publication or release tag.

### Added

- Bounded runtime-active `MatrixBuf` storage and explicit initialized-growth resize APIs.
- Fixed-capacity scalar and block sparse storage, symbolic reuse, Cholesky and LDLT paths.
- Dense Cholesky, LDLT, partial-pivot LU, Householder QR, column-pivoted QR, SVD, and self-adjoint eigendecomposition qualification.
- Compile-time x86 SSE2/AVX2/FMA and AArch64 NEON kernel selection.
- Optimized contiguous mapped-view product paths and fused `axpy_*` / `linear_combination_into` operations.
- API/semver checks, Miri coverage, cross-target/QEMU validation, release-artifact qualification, and Cortex-M resource reporting.

### Changed

- Sparse capacity failures report both required and available capacity.
- Factorization/update scalar behavior is separated from matrix-product/reduction specialization through `FactorizationScalar`.

