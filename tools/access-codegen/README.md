# Safe access and arithmetic code generation

This small `no_std` consumer exposes matching functions for named components,
constant coordinates, borrowed views, and ordinary literal indexing. Optional
robotics probes compare frame-preserving conversions and assignment with the
equivalent explicit operations. It has no benchmark or allocator dependency.
Reproduce the optimized assembly with:

```sh
cargo rustc --manifest-path tools/access-codegen/Cargo.toml --features robotics --release --target x86_64-unknown-linux-gnu -- --emit=asm
cargo rustc --manifest-path tools/access-codegen/Cargo.toml --features robotics --release --target thumbv7em-none-eabihf -- --emit=asm
```

Omit `--features robotics` to inspect only the core. The manifest sets one code
generation unit and panic aborts; the release profile uses optimization level 3.
Inspect the emitted `.s` files under this consumer's target directory.

## Observed output

On Rust 1.100.1 (`20ddd0171`, LLVM 23.1.5), both targets coalesced these function
groups into exact aliases:

| Operation | Matching functions |
| --- | --- |
| First component | `named_x`, `indexed_x`, `const_x` |
| Third-component write | `named_z_write`, `indexed_z_write`, `const_z_write` |
| Matrix element `(1, 2)` | `indexed_matrix`, `const_matrix`, `const_block_matrix`, `const_row_matrix`, `const_column_matrix`, `indexed_array`, `const_map_array` |
| Matrix element write | `indexed_matrix_write`, `const_block_matrix_write`, `const_row_matrix_write`, `const_column_matrix_write`, `indexed_array_write`, `const_map_array_write` |
| Segment first-component read | `indexed_segment_x`, `const_segment_x` |
| Segment third-component write | `indexed_segment_z_write`, `const_segment_z_write` |
| Constant-stride read/write | `indexed_strided_array` / `const_strided_array`, and their `_write` counterparts |
| Scalar multiplication | `scale_right` / `scale_left`; `vector_scale_right` / `vector_scale_left` |
| Scalar conversion retaining its frame | `cast_unframed` / `cast_framed` |

Each access implementation contains one scalar load or store and the normal
target function entry/return; no index-bounds branch is present. The segment
borrows its original vector, and the map constructors receive fixed-size arrays,
so neither requires a copy. Row and column probes use constant selection and
constant local coordinates; ordinary runtime indexing remains checked.

The `prevalidated_*` functions separately receive views constructed outside the
function. Their offsets, strides, and slice lengths are not known to this
function at compile time. Constant local access still emits only the necessary
address calculation and load/store, without checking the slice length or calling
a panic path. Dynamic input must still be validated when constructing a view.

Assignment (`vector_add_assign` / `point_add_assign`) and explicit addition
(`vector_add` / `point_add`) have the same number of arithmetic operations and
no added bounds checks or local temporary storage. The two formulations are
**not exact aliases**: instruction scheduling and addition operand order differ.
Vector and point variants within each formulation are aliases. This observation
does not establish equal physical execution time.

The framed `f32`-to-`f64` cast uses the same conversions as the explicit adapter.
On Cortex-M4, both call the same `__aeabi_f2d` helper three times; preserving a
frame adds no conversion, but changing the scalar precision still has its normal
cost.

## Cached rotation matrices

The `rotation_matrix_*` and `cached_*` pairs compare a framed cached rotation
matrix with the corresponding raw matrix expression. On the same Rust 1.100.1
toolchain and targets:

| Operation | Observed output |
| --- | --- |
| Unit quaternion to matrix | `rotation_matrix_raw` is an exact alias of `rotation_matrix_framed` |
| Matrix inverse | `cached_inverse_raw` is an exact alias of `cached_inverse_framed` |
| Cached vector rotation | Both forms have the same arithmetic and instruction count; x86-64 scheduling/register choices differ |
| Matrix composition | Both forms have the same arithmetic and instruction count; register choices or multiplication operand order differ |
| One conversion reused for two vectors | Matching instructions, apart from local constant-pool labels on Cortex-M4 |

These operations contain no bounds checks, allocator calls, frame metadata, or
additional normalization. They compare the same matrix representation; the
matrix stores nine scalars whereas its source quaternion stores four. Numerical
validation is performed at construction from external coefficients. The checked
solve and normalization APIs have their explicit validation cost and are not
covered by these type-wrapper comparisons.

These are compiler-output observations for the named toolchain and targets.
They establish no physical-device timing or whole-application stack bound.
Compile-fail rustdoc examples and the `components` integration tests separately
cover rejected coordinates, mutation, storage identity, empty dimensions,
non-Copy values, and over-aligned/zero-sized components. Numerical and frame
contracts are also covered by the arithmetic and robotics integration tests.
