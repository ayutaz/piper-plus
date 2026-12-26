// Package ssml provides a basic SSML (Speech Synthesis Markup Language) parser.
//
// It supports a subset of the W3C SSML specification:
//   - <speak> root element
//   - <break time="500ms"/> or <break time="1s"/> for silence
//   - <break strength="medium"/> for predefined silence durations
//   - <prosody rate="slow">text</prosody> for speech rate control
//
// Unknown tags are gracefully degraded by extracting their text content.
// XML syntax errors cause a fallback to plain-text processing.
//
// The rules are shared with every other runtime: see
// docs/spec/ssml-contract.toml and tests/fixtures/ssml/contract.json.
package ssml

import (
	"encoding/xml"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// MaxBreakMs is the longest silence one <break> gives; a longer one is
// clamped. There is no limit on the total of all breaks (#1080).
const MaxBreakMs = 60000

// MaxRate is the largest <prosody rate> length_scale; a larger one is
// clamped. A non-positive or non-finite one gives the default 1.0 (#1080).
const MaxRate = 5.0

// MaxInputCodePoints is the largest SSML input, in Unicode code points,
// that ParseChecked accepts (docs/spec/ssml-contract.toml [size_limit]).
const MaxInputCodePoints = 100000

// ErrInputTooLarge is returned (wrapped) by ParseChecked for an SSML input
// longer than MaxInputCodePoints code points.
var ErrInputTooLarge = errors.New("ssml: input too large")

// Segment represents a parsed SSML segment.
//
// Text is the content to phonemize. An empty string indicates a silence-only
// segment. BreakMs is the silence duration in milliseconds to insert after
// this segment. Rate is the speech rate multiplier (length_scale): values
// > 1.0 mean slower speech, values < 1.0 mean faster speech.
type Segment struct {
	Text    string
	BreakMs int
	Rate    float32
}

// breakStrengthMs maps SSML break strength names to millisecond durations.
var breakStrengthMs = map[string]int{
	"none":     0,
	"x-weak":   100,
	"weak":     200,
	"medium":   400,
	"strong":   700,
	"x-strong": 1000,
}

// rateNames maps SSML prosody rate names to length_scale multipliers.
var rateNames = map[string]float32{
	"x-slow": 1.5,
	"slow":   1.25,
	"medium": 1.0,
	"fast":   0.8,
	"x-fast": 0.6,
}

// reNumber is the strict decimal grammar of docs/spec/ssml-contract.toml
// [number]: optional sign, ASCII digits, optional fraction. No exponent,
// "inf" / "nan", "_", full-width digits or inner whitespace.
var reNumber = regexp.MustCompile(`^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$`)

// reStripTags removes all XML tags from a string.
var reStripTags = regexp.MustCompile(`<[^>]*>`)

// isWhiteSpace reports whether r has the Unicode White_Space property (25
// code points; docs/spec/ssml-contract.toml [whitespace]). unicode.IsSpace
// is exactly that set; U+FEFF and U+001C..U+001F are not in it. Go's
// regexp \s is ASCII only, so it must not be used for this.
func isWhiteSpace(r rune) bool {
	return unicode.IsSpace(r)
}

// trimLeadingWhiteSpace removes leading Unicode White_Space.
func trimLeadingWhiteSpace(text string) string {
	return strings.TrimLeftFunc(text, isWhiteSpace)
}

// IsSSML returns true if text looks like an SSML document: after any
// number of leading Unicode White_Space code points it starts with the
// lowercase "<speak" followed by a White_Space code point or ">"
// (docs/spec/ssml-contract.toml [detection]). "<speak/>", "<speaker>" and a
// bare "<speak" are not SSML. The short-text strategy (Strategy C) uses this
// check to leave the caller's own SSML alone (#1092, #1080).
func IsSSML(text string) bool {
	rest, ok := strings.CutPrefix(trimLeadingWhiteSpace(text), "<speak")
	if !ok || rest == "" {
		return false
	}
	next, _ := utf8.DecodeRuneInString(rest)
	return next == '>' || isWhiteSpace(next)
}

// IsEnvelope reports whether the sentence splitter hands text on as one
// SSML unit: after any number of leading Unicode White_Space code points it
// starts with the lowercase "<speak" followed by White_Space, ">" or "/"
// (docs/spec/ssml-contract.toml [ssml_envelope], #1080). "<speaker>" and a
// bare "<speak" are plain text. It differs from IsSSML only in accepting
// "<speak/>", which the parser does not read as SSML. This is the one
// envelope helper of the Go runtime; the short-text strategy uses IsSSML.
func IsEnvelope(text string) bool {
	rest, ok := strings.CutPrefix(trimLeadingWhiteSpace(text), "<speak")
	if !ok || rest == "" {
		return false
	}
	next, _ := utf8.DecodeRuneInString(rest)
	return next == '>' || next == '/' || isWhiteSpace(next)
}

// ParseChecked is Parse with the input size limit: an SSML input (IsSSML)
// longer than MaxInputCodePoints Unicode code points gives an error wrapping
// ErrInputTooLarge. Plain text is not checked. Synthesis entry points use
// this form; Parse keeps its signature and does not check.
func ParseChecked(ssmlText string) ([]Segment, error) {
	if IsSSML(ssmlText) {
		if n := utf8.RuneCountInString(ssmlText); n > MaxInputCodePoints {
			return nil, fmt.Errorf("%w: %d code points (max %d)", ErrInputTooLarge, n, MaxInputCodePoints)
		}
	}
	return Parse(ssmlText), nil
}

// Parse parses an SSML string into a list of Segment values.
//
// If ssmlText is not valid XML the entire string is returned as a single
// plain-text segment (graceful fallback). Non-SSML input is returned as
// a single segment with default rate and zero break. Parse does not check
// the input size; use ParseChecked for untrusted input.
func Parse(ssmlText string) []Segment {
	if !IsSSML(ssmlText) {
		return []Segment{{Text: ssmlText, Rate: 1.0}}
	}

	// Leading U+3000 / U+00A0 / U+0085 etc. pass detection but are not XML
	// whitespace, so they are removed before XML parsing.
	segments, err := walk(trimLeadingWhiteSpace(ssmlText))
	if err != nil {
		// Not well-formed XML: strip tags and return as plain text, trimmed
		// of Unicode White_Space (U+001C..U+001F are kept).
		stripped := strings.TrimFunc(reStripTags.ReplaceAllString(ssmlText, ""), isWhiteSpace)
		if stripped == "" {
			stripped = ssmlText
		}
		return []Segment{{Text: stripped, Rate: 1.0}}
	}

	merged := merge(segments)
	if len(merged) == 0 {
		return []Segment{{Text: "", Rate: 1.0}}
	}
	return merged
}

// resolveBreak computes break duration in ms from a <break> element's
// attributes. A present time attribute wins over strength, even when it is
// empty (time="" gives 0 ms; #1080).
func resolveBreak(attrs []xml.Attr) int {
	if timeAttr, ok := lookupAttr(attrs, "time"); ok {
		return parseBreakTime(timeAttr)
	}

	if strengthAttr, ok := lookupAttr(attrs, "strength"); ok {
		if ms, ok := breakStrengthMs[strings.ToLower(strings.TrimFunc(strengthAttr, isWhiteSpace))]; ok {
			return ms
		}
		// Unknown strength defaults to medium.
		return breakStrengthMs["medium"]
	}

	// No attributes: default to medium.
	return breakStrengthMs["medium"]
}

// parseNumber parses a strict decimal number (reNumber) in binary64. A
// grammar-valid string too long for binary64 gives ±Inf (strconv reports
// ErrRange together with the infinity). ok is false for anything else.
func parseNumber(s string) (float64, bool) {
	if !reNumber.MatchString(s) {
		return 0, false
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil && !errors.Is(err, strconv.ErrRange) {
		return 0, false
	}
	return v, true
}

// parseBreakTime converts "500ms", "1s" or a bare number of milliseconds to
// milliseconds. The value is trimmed of Unicode White_Space and the suffix is
// case-insensitive. The result is clamped to [0, MaxBreakMs] and truncated
// toward zero; unparseable values (including "") give 0.
func parseBreakTime(s string) int {
	s = strings.ToLower(strings.TrimFunc(s, isWhiteSpace))

	number, scale := s, 1.0
	if strings.HasSuffix(s, "ms") {
		number = s[:len(s)-2]
	} else if strings.HasSuffix(s, "s") {
		number, scale = s[:len(s)-1], 1000.0
	}
	v, ok := parseNumber(number)
	if !ok {
		return 0
	}
	ms := v * scale
	if ms >= MaxBreakMs {
		return MaxBreakMs
	}
	if ms <= 0 {
		return 0
	}
	return int(ms)
}

// parseRate converts a rate specification to a float32 length_scale multiplier.
//
// Accepted formats:
//   - Named: "slow", "fast", etc. (case-insensitive)
//   - Percentage: "120%" (120% speaking rate -> length_scale = 100/120)
//   - Bare number: treated as direct length_scale multiplier
//
// Numbers are strict decimals. A result above MaxRate is clamped to it; a
// non-positive, non-finite or unparseable one gives 1.0.
func parseRate(s string) float32 {
	s = strings.ToLower(strings.TrimFunc(s, isWhiteSpace))

	// Named rate.
	if v, ok := rateNames[s]; ok {
		return v
	}

	var value float64
	if strings.HasSuffix(s, "%") {
		pct, ok := parseNumber(s[:len(s)-1])
		if !ok || !(pct > 0) {
			return 1.0
		}
		value = 100.0 / pct
	} else {
		v, ok := parseNumber(s)
		if !ok {
			return 1.0
		}
		value = v
	}

	if math.IsNaN(value) || math.IsInf(value, 0) || value <= 0 {
		return 1.0
	}
	return float32(math.Min(value, MaxRate))
}

// lookupAttr returns the value of the named unprefixed attribute and whether
// it is present (an empty value is present). As in ElementTree, a prefixed
// attribute ("p:time", "xml:lang") is a different name and does not match.
func lookupAttr(attrs []xml.Attr, name string) (string, bool) {
	for _, a := range attrs {
		if a.Name.Space == "" && a.Name.Local == name {
			return a.Value, true
		}
	}
	return "", false
}

// merge removes empty-text segments with zero break (no-ops).
func merge(segments []Segment) []Segment {
	result := make([]Segment, 0, len(segments))
	for _, s := range segments {
		if strings.TrimFunc(s.Text, isWhiteSpace) != "" || s.BreakMs > 0 {
			result = append(result, s)
		}
	}
	return result
}

// approxEqual compares two float32 values with a small tolerance.
// Exported for use in tests; not part of the public API contract.
func approxEqual(a, b float32) bool {
	return math.Abs(float64(a-b)) < 0.001
}
