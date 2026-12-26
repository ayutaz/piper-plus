#ifndef PIPER_SSML_HPP
#define PIPER_SSML_HPP

// Basic SSML (Speech Synthesis Markup Language) subset parser.
//
// Supports the same subset of W3C SSML as the canonical Rust / Python /
// C# / Go implementations:
//   - <speak> root element
//   - <break time="500ms"/> or <break time="1s"/>
//   - <break strength="medium"/> (W3C named strength)
//   - <prosody rate="slow"|"x-slow"|...|"120%"|"1.5">..</prosody>
//
// Unknown tags degrade gracefully (their text content is preserved).
// XML parse errors fall back to a stripped-tags plain-text segment.
//
// Output shape mirrors the other runtimes: a vector of SsmlSegment values
// each carrying (text, break_ms, rate). Callers iterate over segments,
// phonemize the non-empty text, apply length_scale = rate when synthesizing
// that segment, and insert break_ms of silence after.
//
// Canonical sources / cross-runtime parity:
//   - Rust:   src/rust/piper-plus-g2p/src/ssml.rs
//   - Python: src/python/g2p/piper_plus_g2p/ssml.py
//   - C#:     src/csharp/PiperPlus.Core/Ssml/SsmlParser.cs
//   - Go:     src/go/piperplus/ssml/parser.go
//   - Spec:   docs/spec/ssml-contract.toml
//             tests/fixtures/ssml/contract.json

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace piper {
namespace ssml {

// Maximum break duration in milliseconds. Matches the Rust canonical
// implementation's MAX_BREAK_MS. SSML W3C spec does not constrain this,
// but TTS callers rarely benefit from > 1 min silence and unbounded
// values risk runaway buffer allocation downstream.
constexpr uint32_t kMaxBreakMs = 60000;

// Largest `<prosody rate>` length_scale. A larger value is clamped to it; a
// zero, negative or non-finite one gives the default 1.0
// (`[prosody_rate].max_rate` in docs/spec/ssml-contract.toml, #1080).
constexpr float kMaxRate = 5.0f;

// Largest SSML input, in Unicode code points (not UTF-8 bytes). parse()
// throws std::length_error for a longer input that is detected as SSML;
// plain text is not checked (`[size_limit]`, #1080).
constexpr std::size_t kMaxSsmlCodePoints = 100000;

// A parsed SSML fragment.
//
// `text`     — text to phonemize; empty for silence-only segments.
// `breakMs`  — silence in milliseconds to insert after this segment.
// `rate`     — length_scale multiplier ( > 1.0 = slower, < 1.0 = faster ).
struct SsmlSegment {
    std::string text;
    uint32_t breakMs = 0;
    float rate = 1.0f;
};

// Returns true if `text` looks like an SSML document.
//
// Detection follows `[detection]` in docs/spec/ssml-contract.toml:
//   - skip any number of leading Unicode White_Space code points (the 25 of
//     `[whitespace]`, e.g. U+3000 / U+00A0 / U+0085; NOT U+FEFF)
//   - require literal `<speak` followed by a White_Space code point (any of
//     the 25, multi-byte ones included) or `>`; `<speak/>` is not SSML
//
// Case-sensitive: `<SPEAK>` is NOT treated as SSML.
bool isSsml(const std::string& text);

// Returns true if sentence splitters must hand `text` on as ONE unit (the
// SSML envelope, `[ssml_envelope]` in docs/spec/ssml-contract.toml, #1080):
// after any number of leading Unicode White_Space code points, the lowercase
// `<speak` followed by a White_Space code point, `>` or `/`. `<speaker>` and
// a bare `<speak` (nothing after it) are plain text. This differs from
// isSsml() only in also accepting `/` (`<speak/>`). The short-text strategy
// uses isSsml(), not this.
bool isSsmlEnvelope(const std::string& text);

// The units a streaming / sentence-splitting entry point synthesizes one by
// one: `{text}` when isSsmlEnvelope(text) (the whole SSML document, never cut
// in the middle), otherwise `split(text)`. `split` is the entry point's own
// sentence splitter. Every C++ entry that splits text into sentences calls
// this so that one rule decides whether the input is cut (#1080).
template <typename Split>
std::vector<std::string> splitKeepingSsml(const std::string& text, Split&& split) {
    if (isSsmlEnvelope(text)) {
        return std::vector<std::string>{text};
    }
    return split(text);
}

// Throws std::length_error when `text` is detected as SSML (isSsml) and is
// longer than kMaxSsmlCodePoints Unicode code points. Plain text is never
// checked. parse() calls this; the CLI also calls it before it opens the
// output file, so an oversized document does not leave an empty WAV behind.
void checkInputSize(const std::string& text);

// Parse an SSML document into an ordered list of segments.
//
// Non-SSML input is returned as a single segment containing the raw text.
// SSML input longer than kMaxSsmlCodePoints code points throws
// std::length_error. Leading White_Space is removed before the markup is
// walked. XML parse errors fall back to a single segment containing the
// input with all tags stripped (or the original input if stripping yields
// empty). Empty `<speak></speak>` returns a single empty segment so callers
// always receive a non-empty vector.
std::vector<SsmlSegment> parse(const std::string& ssmlText);

// ---------------------------------------------------------------------------
// Lower-level helpers exposed for testing & contract-fixture parity. These
// match the algorithms in the canonical runtimes byte-for-byte.
// ---------------------------------------------------------------------------

// Convert a `<break strength="...">` attribute value to milliseconds.
// Unknown values fall back to `medium` (400 ms). Case-insensitive.
uint32_t breakStrengthMs(const std::string& strength);

// Convert a `<break time="...">` attribute value to milliseconds.
// The value is trimmed of Unicode White_Space and the suffix is
// case-insensitive. Numbers are strict decimals (`[number]` in the contract:
// no exponent, inf, nan, hex, '_' or full-width digits) parsed independently
// of the locale.
//   - `"500ms"` -> 500
//   - `"1.5s"`  -> 1500
//   - `"500"`   -> 500 (bare number assumes ms)
//   - negative / unparseable / empty -> 0
//   - values >= kMaxBreakMs (also a number too long for binary64) ->
//     kMaxBreakMs; otherwise truncated toward zero
uint32_t parseBreakTime(const std::string& timeStr);

// Convert a `<prosody rate="...">` attribute value to a length_scale
// multiplier. Trimmed of Unicode White_Space, case-insensitive names,
// strict decimal numbers as in parseBreakTime.
//   - Named (`"slow"`, `"x-fast"`, …)
//   - Percentage (`"120%"` -> 100 / 120); pct <= 0 or invalid -> 1.0
//   - Bare float (`"1.3"` -> 1.3)
//   - Invalid / non-positive / non-finite -> 1.0 (default)
//   - above kMaxRate -> kMaxRate
float parseRate(const std::string& rateStr);

}  // namespace ssml
}  // namespace piper

#endif  // PIPER_SSML_HPP
