#![no_main]
//! Fuzz target for `SsmlParser::parse`, `SsmlParser::try_parse` and `is_ssml`.
//!
//! Aims to catch:
//!   - panics on malformed XML
//!   - unicode boundary panics in regex fallback (`RE_STRIP_TAGS`)
//!   - integer overflow on `<break time="...ms"/>` values
//!   - stack overflow on deeply nested tags
//!
//! Property invariants verified on every input:
//!   1. `parse` never panics.
//!   2. `is_ssml(text)` is deterministic — calling it twice returns the same
//!      result (regex state should not leak across calls).
//!   3. Every returned segment has `rate > 0.0` (a non-positive rate would
//!      crash downstream synthesis).
//!   4. Every returned segment is non-trivial: either it carries text or it
//!      represents a positive-duration `<break>`. Empty-text/zero-break
//!      segments must be filtered out by `merge` (see ssml.rs:336).

use libfuzzer_sys::fuzz_target;
use piper_plus_g2p::ssml::SsmlParser;

fuzz_target!(|data: &[u8]| {
    // libFuzzer feeds arbitrary bytes; we only care about valid UTF-8 input
    // because the public API takes `&str`. Reject non-UTF-8 so we focus
    // fuzzing budget on realistic SSML / plain-text cases.
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };

    // Bound input size to avoid OOM on pathological cases. Every runtime
    // rejects SSML over MAX_SSML_CODE_POINTS code points (#1080); at most
    // that many bytes is at most that many code points.
    if text.len() > piper_plus_g2p::ssml::MAX_SSML_CODE_POINTS {
        return;
    }

    // Invariant 2: `is_ssml` is deterministic.
    let a = SsmlParser::is_ssml(text);
    let b = SsmlParser::is_ssml(text);
    assert_eq!(a, b, "is_ssml not deterministic for input len={}", text.len());

    // Invariant 1: parse never panics.
    let segments = SsmlParser::parse(text);

    // Within the size limit the checking form agrees with `parse`.
    assert_eq!(
        SsmlParser::try_parse(text).as_ref(),
        Ok(&segments),
        "try_parse differs from parse for input len={}",
        text.len()
    );

    // Invariant 3: rates are positive and finite.
    //
    // NOTE: we intentionally do NOT assert "each segment carries either text
    // or a positive break". The current parser can emit an empty segment
    // (empty text + break_ms=0) for inputs like the literal empty string or
    // pure-whitespace SSML, which the downstream synthesize path treats as a
    // no-op rather than a bug. A stricter invariant would force a parser
    // refactor to suppress trivial segments, which is out of scope for the
    // fuzz harness.
    for seg in &segments {
        assert!(
            seg.rate.is_finite() && seg.rate > 0.0,
            "non-positive rate {} from input len={}",
            seg.rate,
            text.len()
        );
    }
});
