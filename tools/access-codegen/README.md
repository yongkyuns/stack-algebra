# Named and constant-coordinate access probe

This small `no_std` consumer exposes matching functions for named components,
constant coordinates, and ordinary literal indexing. It has no benchmark or
allocator dependency. Reproduce the optimized assembly with:

```sh
cargo rustc --manifest-path tools/access-codegen/Cargo.toml --release --target x86_64-unknown-linux-gnu -- --emit=asm
cargo rustc --manifest-path tools/access-codegen/Cargo.toml --release --target thumbv7em-none-eabihf -- --emit=asm
```

Inspect the emitted `.s` files under this consumer's target directory. On Rust
1.100.1, both targets coalesced each corresponding group into exact function
aliases: `named_x` / `indexed_x` / `const_x`, the three `z` writes, and the two
matrix reads. Their implementations contain one scalar load or store and the
normal target function entry/return; no index-bounds branch is present.

These are compiler-output observations for the named toolchain and targets.
They establish no physical-device timing or whole-application stack bound.
Compile-fail rustdoc examples and the `components` integration tests separately
cover rejected coordinates, mutation, storage identity, empty dimensions,
non-Copy values, and over-aligned/zero-sized components.
