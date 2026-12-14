#!/usr/bin/env sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
consumer=$(mktemp -d)
trap 'rm -rf "$consumer"' EXIT HUP INT TERM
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
        CARGO_TARGET_DIR="$consumer/target" \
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

check_configuration default
check_configuration std --features std
check_configuration robotics --features robotics
check_configuration std-robotics --features std,robotics
check_same_dependencies default robotics
check_same_dependencies std std-robotics
