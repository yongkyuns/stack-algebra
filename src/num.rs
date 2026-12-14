//! Numeric traits used by dense algorithms.
//!
//! Primitive [`Float`] operations use the standard-library implementation with
//! `std`, or the explicitly selected Rust `libm` implementation with
//! `portable-math`. The standard implementation takes precedence if both
//! features are enabled. The application chooses CPU features and the linked
//! platform math library; `std` does not promise every operation is a single
//! hardware instruction.

pub use num_traits::{AsPrimitive, Float, One, Zero};

/// Floating-point scalars supported by dense numerical algorithms.
pub trait Real: Float {}

impl<T: Float> Real for T {}

/// Normalizes finite, nonzero components without forming their unscaled norm.
/// Array dimensions remain static through validation, scaling and reduction.
pub(crate) fn normalize_components<const M: usize, const N: usize, T: Real>(
    values: [[T; M]; N],
) -> Option<[[T; M]; N]> {
    let mut scale = T::zero();
    for column in values {
        for value in column {
            if !value.is_finite() {
                return None;
            }
            scale = scale.max(value.abs());
        }
    }
    if scale == T::zero() {
        return None;
    }
    let scaled = values.map(|column| column.map(|value| value / scale));
    let norm = scaled
        .iter()
        .fold(T::zero(), |sum, column| {
            column.iter().fold(sum, |sum, value| sum + *value * *value)
        })
        .sqrt();
    Some(scaled.map(|column| column.map(|value| value / norm)))
}

/// Euclidean norm without overflowing or underflowing the squared components.
/// All arithmetic stays in f32; no wider intermediates are used.
/// Infinity takes precedence over NaN, as in the standard hypot operation.
#[inline]
pub fn hypot_f32(x: f32, y: f32) -> f32 {
    let x = x.abs();
    let y = y.abs();
    if x.is_infinite() || y.is_infinite() {
        return f32::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    let (largest, smallest) = if x >= y { (x, y) } else { (y, x) };
    if smallest == 0. {
        return largest;
    }
    // Powers of two change only the exponent. Scaling the largest component
    // into this range makes its square normal and the sum finite. A much
    // smaller component may underflow only when it cannot affect the result.
    const LARGE: f32 = f32::from_bits((127 + 60) << 23);
    const SMALL: f32 = f32::from_bits((127 - 60) << 23);
    const UP: f32 = f32::from_bits((127 + 90) << 23);
    const DOWN: f32 = f32::from_bits((127 - 90) << 23);
    let (scale, restore) = if largest > LARGE {
        (DOWN, UP)
    } else if largest < SMALL {
        (UP, DOWN)
    } else {
        (1., 1.)
    };
    let a = largest * scale;
    let b = smallest * scale;
    restore * <f32 as Float>::sqrt(a * a + b * b)
}
