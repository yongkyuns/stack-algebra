#!/usr/bin/env sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
consumer=$(mktemp -d)
trap 'rm -rf "$consumer"' EXIT HUP INT TERM
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$consumer/target}"
mkdir -p "$consumer/src"
cat > "$consumer/Cargo.toml" <<EOF
[package]
name = "stack-algebra-dependency-boundary"
version = "0.0.0"
edition = "2021"
publish = false

[features]
default = []
std = ["stack-algebra/std"]
portable-math = ["stack-algebra/portable-math"]
robotics = ["stack-algebra/robotics"]

[dependencies]
stack-algebra = { path = "$repo_root", default-features = false }
EOF
cat > "$consumer/src/lib.rs" <<'EOF'
#![no_std]

use stack_algebra::Matrix;

pub fn identity() -> Matrix<2, 2, f32> {
    Matrix::eye()
}

// Keep the operation visible in release assembly; no constant input is used.
#[no_mangle]
pub extern "C" fn math_sqrt_f32(value: f32) -> f32 {
    <f32 as stack_algebra::Float>::sqrt(value)
}

#[cfg(feature = "robotics")]
pub fn rotate(
    rotation: stack_algebra::robotics::UnitQuaternion,
    vector: stack_algebra::robotics::Vector3<stack_algebra::robotics::Unframed>,
) -> stack_algebra::robotics::Vector3<stack_algebra::robotics::Unframed> {
    rotation * vector
}
EOF

check_configuration() {
    name=$1
    shift
    # An external consumer excludes the repository's dev-dependencies, which
    # legitimately use native build tooling for comparison libraries.
    cargo tree --manifest-path "$consumer/Cargo.toml" --no-default-features \
        --edges normal,build --no-dedupe --prefix none --format '{p}' "$@" > "$consumer/$name.txt"
    LC_ALL=C sort -u "$consumer/$name.txt" > "$consumer/$name.packages"
    printf '%s consumer dependencies:\n' "$name"
    cat "$consumer/$name.packages"
    if grep -Eq '^cc v[0-9]' "$consumer/$name.txt"; then
        echo "ordinary $name consumers must not activate the cc build helper" >&2
        exit 1
    fi
    # No C++ compiler or Eigen installation should be consulted in any mode.
    CXX="$consumer/no-cxx-compiler" EIGEN3_INCLUDE_DIR="$consumer/no-eigen-headers" \
        cargo build --locked --lib --manifest-path "$consumer/Cargo.toml" \
        --no-default-features "$@"
}

check_same_dependencies() {
    baseline=$1
    enabled=$2
    if ! cmp -s "$consumer/$baseline.packages" "$consumer/$enabled.packages"; then
        echo "enabling robotics must not change ordinary $baseline consumer dependencies" >&2
        diff -u "$consumer/$baseline.packages" "$consumer/$enabled.packages" >&2
        exit 1
    fi
}

expect_configuration_error() {
    message=$1
    shift
    if cargo check --lib --manifest-path "$consumer/Cargo.toml" \
        --no-default-features "$@" > "$consumer/error.txt" 2>&1; then
        echo "configuration unexpectedly succeeded: $*" >&2
        exit 1
    fi
    if ! grep -Fq "$message" "$consumer/error.txt"; then
        cat "$consumer/error.txt" >&2
        exit 1
    fi
}

expect_configuration_error 'select a math implementation'
check_configuration std --features std
check_configuration portable --features portable-math
check_configuration portable-robotics --features portable-math,robotics
check_configuration std-robotics --features std,robotics
check_same_dependencies portable portable-robotics
check_same_dependencies std std-robotics

if grep -Eq '^libm v[0-9]' "$consumer/std.packages"; then
    echo 'standard math must not enable the Rust libm crate' >&2
    exit 1
fi
if ! grep -Eq '^libm v[0-9]' "$consumer/portable.packages"; then
    echo 'portable math must select its explicit Rust libm dependency' >&2
    exit 1
fi

# Bare WASM has no system C math library. Its native square root remains useful,
# but accepting software transcendentals must be a conscious feature choice.
expect_configuration_error 'bare WebAssembly has no system math library' \
    --features std --target wasm32-unknown-unknown

check_sqrt_codegen() {
    name=$1
    shift
    cargo rustc --locked --lib --release --manifest-path "$consumer/Cargo.toml" \
        --no-default-features "$@" -- --emit="asm=$consumer/$name.s"
    sed -n '/^math_sqrt_f32:/,/^\.Lfunc_end/p' "$consumer/$name.s" > "$consumer/$name-function.s"
    if ! grep -q '^math_sqrt_f32:' "$consumer/$name-function.s"; then
        echo 'could not inspect square root code generation' >&2
        exit 1
    fi
}

check_sqrt_codegen std-wasm --features std,portable-math --target wasm32-unknown-unknown
if ! grep -q 'f32.sqrt' "$consumer/std-wasm-function.s"; then
    echo 'standard WASM square root must use the native f32.sqrt instruction' >&2
    exit 1
fi
check_sqrt_codegen portable-wasm --features portable-math --target wasm32-unknown-unknown
if grep -q 'f32.sqrt' "$consumer/portable-wasm-function.s"; then
    echo 'The explicit portable implementation also supports native WASM square root.'
else
    echo 'The explicit portable implementation uses a generic WASM square root.'
fi

case "$(rustc -vV | sed -n 's/^host: //p')" in
    x86_64-*)
        check_sqrt_codegen std-host --features std
        if ! grep -Eq '(v?sqrtss|v?sqrtps)' "$consumer/std-host-function.s"; then
            echo 'standard x86-64 square root must use a native square-root instruction' >&2
            exit 1
        fi
        ;;
esac
printf '%s\n' 'Explicit math selection, dependency boundaries, and square-root instructions verified.'
