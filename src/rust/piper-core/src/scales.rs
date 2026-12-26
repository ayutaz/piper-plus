//! Acceptance ranges of the synthesis scales (Issue #1084 item 8).
//!
//! Spec: `docs/spec/inference-input-contract.toml` `[scales]`.
//!
//! | scale          | range    |
//! |----------------|----------|
//! | `noise_scale`  | `[0, 5]` |
//! | `length_scale` | `(0, 5]` |
//! | `noise_w`      | `[0, 5]` |
//!
//! `noise_scale = 0` / `noise_w = 0` is deterministic inference and is valid;
//! `length_scale = 0` would make the model emit no frames, so it is rejected.
//! NaN and ±infinity are rejected for every scale.
//!
//! The public synthesis entry points check the values the caller passed
//! (after any config defaults were filled in) once, before inference. Values
//! piper-core derives itself — `length_scale` times an SSML `<prosody rate>`,
//! or the short-text Strategy B reduction of `noise_scale` / `noise_w` — are
//! not checked again.

use crate::error::PiperError;

/// Prefix of every scale range error message
/// (`docs/spec/inference-input-contract.toml` `[scales.error_codes]`).
pub const SCALE_ERROR_PREFIX: &str = "piper-plus: scales: ";

/// The accepted range of one scale.
struct ScaleRange {
    /// Field name, as written in the error message.
    name: &'static str,
    /// Error code (`[scales.error_codes]`).
    code: &'static str,
    min: f32,
    /// `true` when `min` itself is accepted (`[min, max]`), `false` for
    /// `(min, max]`.
    min_inclusive: bool,
    max: f32,
}

// The lower bound and whether it is inclusive live here and only here, so a
// change to the contract is a one-line edit.
const NOISE_SCALE_RANGE: ScaleRange = ScaleRange {
    name: "noise_scale",
    code: "noise-scale-out-of-range",
    min: 0.0,
    min_inclusive: true,
    max: 5.0,
};
const LENGTH_SCALE_RANGE: ScaleRange = ScaleRange {
    name: "length_scale",
    code: "length-scale-out-of-range",
    min: 0.0,
    min_inclusive: false,
    max: 5.0,
};
const NOISE_W_RANGE: ScaleRange = ScaleRange {
    name: "noise_w",
    code: "noise-w-out-of-range",
    min: 0.0,
    min_inclusive: true,
    max: 5.0,
};

impl ScaleRange {
    fn check(&self, value: f32) -> Result<(), PiperError> {
        // NaN fails every comparison, so it falls through to the error.
        let above_min = if self.min_inclusive {
            value >= self.min
        } else {
            value > self.min
        };
        if above_min && value <= self.max {
            return Ok(());
        }
        let open = if self.min_inclusive { '[' } else { '(' };
        Err(PiperError::InvalidArgument {
            reason: format!(
                "{SCALE_ERROR_PREFIX}{} ({}={value}, expected {open}{}, {}])",
                self.code, self.name, self.min, self.max
            ),
        })
    }
}

/// Check the three synthesis scales against the contract ranges.
///
/// Returns `PiperError::InvalidArgument` for the first scale (in
/// `noise_scale`, `length_scale`, `noise_w` order) that is out of range, NaN
/// or infinite. Its reason reads, for example,
/// `piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])`.
pub fn validate_scales(
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
) -> Result<(), PiperError> {
    NOISE_SCALE_RANGE.check(noise_scale)?;
    LENGTH_SCALE_RANGE.check(length_scale)?;
    NOISE_W_RANGE.check(noise_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reason(result: Result<(), PiperError>) -> String {
        match result {
            Err(PiperError::InvalidArgument { reason }) => reason,
            other => panic!("expected InvalidArgument, got {other:?}"),
        }
    }

    #[test]
    fn message_names_code_value_and_range() {
        assert_eq!(
            reason(validate_scales(0.4, 5.01, 0.5)),
            "piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])"
        );
        assert_eq!(
            reason(validate_scales(-0.1, 1.0, 0.5)),
            "piper-plus: scales: noise-scale-out-of-range (noise_scale=-0.1, expected [0, 5])"
        );
        assert_eq!(
            reason(validate_scales(0.4, 1.0, f32::NAN)),
            "piper-plus: scales: noise-w-out-of-range (noise_w=NaN, expected [0, 5])"
        );
    }

    #[test]
    fn bounds() {
        assert!(validate_scales(0.0, 1.0, 0.0).is_ok());
        assert!(validate_scales(5.0, 5.0, 5.0).is_ok());
        assert!(validate_scales(0.4, f32::MIN_POSITIVE, 0.5).is_ok());
        assert!(validate_scales(0.4, 0.0, 0.5).is_err());
        assert!(validate_scales(0.4, -0.0, 0.5).is_err());
        assert!(validate_scales(f32::INFINITY, 1.0, 0.5).is_err());
        assert!(validate_scales(0.4, f32::NEG_INFINITY, 0.5).is_err());
    }
}
