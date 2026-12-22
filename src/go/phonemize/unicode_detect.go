package phonemize

import (
	_ "embed"
	"encoding/json"
	"log"
	"strings"
	"unicode/utf8"
)

// LangSegment holds a language tag and its associated text fragment.
type LangSegment struct {
	Language string
	Text     string
}

// svFunctionWordsJSON embeds the canonical sv_function_words.json, which is
// byte-for-byte identical to
// src/python/g2p/piper_plus_g2p/data/sv_function_words.json
// (CI gate: scripts/check_loanword_consistency.py blob-hash check).
//
//go:embed data/sv_function_words.json
var svFunctionWordsJSON []byte

// svFunctionWordsData is the deserialized form of sv_function_words.json.
// Forward-compatible loader: unknown top-level fields in a future
// schema_version: 2 are silently ignored by encoding/json (default behaviour).
type svFunctionWordsData struct {
	SchemaVersion int      `json:"schema_version"`
	StrongChars   []string `json:"strong_chars"`
	FunctionWords []string `json:"function_words"`
}

// svUniqueChars contains runes that are uniquely Swedish (not shared with
// German) among Latin-script languages.  Populated at init time from
// sv_function_words.json strong_chars (å/Å).
var svUniqueChars map[rune]bool

// svDetectFunctionWords contains highly distinctive Swedish function words
// used for word-level language detection disambiguation (distinct from
// svFunctionWords in swedish.go which is used for G2P vowel length / stress
// rules).  Populated at init time from sv_function_words.json (46 words).
var svDetectFunctionWords map[string]bool

func init() {
	var data svFunctionWordsData
	if err := json.Unmarshal(svFunctionWordsJSON, &data); err != nil {
		log.Panicf("phonemize: failed to parse sv_function_words.json: %v", err)
	}

	svUniqueChars = make(map[rune]bool, len(data.StrongChars))
	for _, s := range data.StrongChars {
		for _, r := range s {
			svUniqueChars[r] = true
		}
	}

	svDetectFunctionWords = make(map[string]bool, len(data.FunctionWords))
	for _, w := range data.FunctionWords {
		svDetectFunctionWords[strings.ToLower(w)] = true
	}
}

// ---------------------------------------------------------------------------
// CJK punctuation (Issue #823, docs/spec/cjk-punctuation-contract.toml)
// ---------------------------------------------------------------------------
// CJK punctuation and the fullwidth forms of ASCII symbols belong to no
// language: they join the segment around them, so a Chinese sentence keeps
// its 。 and ，. In a Latin-script segment they are rewritten to ASCII first,
// because the English G2P drops characters it does not know and would join
// the words around them ("Hello，world" -> "helloworld").

// latinSegmentLanguages are the languages whose segments are rewritten with
// NormalizeCJKPunctuationForLatin before phonemization.
var latinSegmentLanguages = map[string]bool{
	"en": true, "es": true, "fr": true, "pt": true, "pt-PT": true, "sv": true,
}

// cjkPunctuationLatin maps the CJK commas and full stops to ASCII.
var cjkPunctuationLatin = map[rune]rune{
	0x3001: ',', 0x3002: '.', 0xFF61: '.', 0xFF64: ',',
}

func isCJKPunctuation(ch rune) bool {
	return (ch >= 0x3000 && ch <= 0x303F) ||
		(ch >= 0xFF00 && ch <= 0xFF20) ||
		(ch >= 0xFF3B && ch <= 0xFF40) ||
		(ch >= 0xFF5B && ch <= 0xFF64) ||
		(ch >= 0xFFE0 && ch <= 0xFFEF)
}

func cjkPunctuationToLatin(ch rune) rune {
	if !isCJKPunctuation(ch) {
		return ch
	}
	if ch >= 0xFF01 && ch <= 0xFF5E {
		return ch - 0xFEE0
	}
	if r, ok := cjkPunctuationLatin[ch]; ok {
		return r
	}
	return ' '
}

// NormalizeCJKPunctuationForLatin rewrites CJK punctuation in a Latin-script
// segment as ASCII.
//
// Fullwidth ASCII symbols and digits become their ASCII forms, 、 and 。
// (and their halfwidth forms) become "," and ".", and any other CJK
// punctuation becomes a space. Other characters are left as they are.
func NormalizeCJKPunctuationForLatin(text string) string {
	if strings.IndexFunc(text, isCJKPunctuation) < 0 {
		return text
	}
	return strings.Map(cjkPunctuationToLatin, text)
}

// UnicodeLanguageDetector detects language from Unicode character ranges.
type UnicodeLanguageDetector struct {
	languages            map[string]bool
	defaultLatinLanguage string
	// latinLanguage is what DetectChar returns for a Latin letter:
	// defaultLatinLanguage when it is one of the languages, "" (neutral)
	// otherwise, as in Python's UnicodeLanguageDetector.
	latinLanguage       string
	hasJA, hasZH, hasKO bool
	hasSV               bool // whether SV is in the language set
	detectSwedish       bool // hasSV && len(latinLanguages) >= 2
}

// NewUnicodeLanguageDetector creates a detector for the given language set.
// defaultLatinLang is returned for Latin-script characters (e.g. "en", "es")
// when it is one of languages; otherwise Latin letters are neutral.
func NewUnicodeLanguageDetector(languages []string, defaultLatinLang string) *UnicodeLanguageDetector {
	langSet := make(map[string]bool, len(languages))
	var hasJA, hasZH, hasKO bool
	for _, l := range languages {
		langSet[l] = true
		switch l {
		case "ja":
			hasJA = true
		case "zh":
			hasZH = true
		case "ko":
			hasKO = true
		}
	}

	hasSV := langSet["sv"]
	// Count Latin-script languages for Swedish detection
	latinLangs := 0
	for _, l := range []string{"en", "es", "fr", "pt", "sv"} {
		if langSet[l] {
			latinLangs++
		}
	}
	detectSwedish := hasSV && latinLangs >= 2

	latinLanguage := ""
	if langSet[defaultLatinLang] {
		latinLanguage = defaultLatinLang
	}

	return &UnicodeLanguageDetector{
		languages:            langSet,
		defaultLatinLanguage: defaultLatinLang,
		latinLanguage:        latinLanguage,
		hasJA:                hasJA,
		hasZH:                hasZH,
		hasKO:                hasKO,
		hasSV:                hasSV,
		detectSwedish:        detectSwedish,
	}
}

// DetectChar returns the detected language for a character, or "" for neutral.
// contextHasKana indicates whether the surrounding text contains hiragana/katakana,
// which disambiguates CJK ideographs between Japanese and Chinese.
func (d *UnicodeLanguageDetector) DetectChar(ch rune, contextHasKana bool) string {
	// 1. Hiragana / Katakana / Katakana Extensions -> "ja" (only if JA registered)
	if (ch >= 0x3040 && ch <= 0x309F) ||
		(ch >= 0x30A0 && ch <= 0x30FF) ||
		(ch >= 0x31F0 && ch <= 0x31FF) {
		if d.hasJA {
			return "ja"
		}
		return ""
	}

	// 2. Hangul Syllables / Jamo / Compat Jamo -> "ko" (only if KO registered)
	if (ch >= 0xAC00 && ch <= 0xD7AF) ||
		(ch >= 0x1100 && ch <= 0x11FF) ||
		(ch >= 0x3130 && ch <= 0x318F) {
		if d.hasKO {
			return "ko"
		}
		return ""
	}

	// 3. CJK Unified Ideographs / Extension A / Compat Ideographs
	if (ch >= 0x4E00 && ch <= 0x9FFF) ||
		(ch >= 0x3400 && ch <= 0x4DBF) ||
		(ch >= 0xF900 && ch <= 0xFAFF) {
		if d.hasJA && d.hasZH {
			if contextHasKana {
				return "ja"
			}
			return "zh"
		}
		if d.hasJA {
			return "ja"
		}
		if d.hasZH {
			return "zh"
		}
		// Neither JA nor ZH registered; fall through to neutral.
		return ""
	}

	// 4. Fullwidth Latin (A-Z, a-z) -> defaultLatinLanguage (if registered)
	if (ch >= 0xFF21 && ch <= 0xFF3A) || (ch >= 0xFF41 && ch <= 0xFF5A) {
		return d.latinLanguage
	}

	// 5. CJK punctuation and fullwidth ASCII symbols / digits: neutral, so
	// they join the surrounding segment (Issue #823).
	if isCJKPunctuation(ch) {
		return ""
	}

	// 5b. Halfwidth katakana / hangul (U+FF65-FFDF) -> "ja" (only if JA
	// registered; neutral otherwise, as in Python)
	if ch >= 0xFF65 && ch <= 0xFFDF {
		if d.hasJA {
			return "ja"
		}
		return ""
	}

	// 6. Latin (basic + supplement) -> defaultLatinLanguage (if registered)
	if (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
		(ch >= 0x00C0 && ch <= 0x00D6) || // A-grave .. O-diaeresis
		(ch >= 0x00D8 && ch <= 0x00F6) || // O-stroke .. o-diaeresis
		(ch >= 0x00F8 && ch <= 0x00FF) { // o-stroke .. y-diaeresis
		return d.latinLanguage
	}

	// 7. Neutral (space, digit, ASCII punctuation, everything else)
	return ""
}

// HasKana returns true if text contains any hiragana or katakana character
// (U+3040-30FF, U+31F0-31FF; halfwidth katakana do not count).
func (d *UnicodeLanguageDetector) HasKana(text string) bool {
	for i := 0; i < len(text); {
		ch, size := utf8.DecodeRuneInString(text[i:])
		if ch == utf8.RuneError && size <= 1 {
			i++
			continue
		}
		// Hiragana, Katakana and Katakana Phonetic Extensions, as Python
		// has_kana (halfwidth katakana do not count).
		if (ch >= 0x3040 && ch <= 0x30FF) || (ch >= 0x31F0 && ch <= 0x31FF) {
			return true
		}
		i += size
	}
	return false
}

// SegmentText splits text into (language, segment) pairs.
// Neutral characters are absorbed into the preceding language segment.
// If no language is detected and text has content, the entire text is
// returned as a single segment with defaultLatinLanguage.
func SegmentText(text string, detector *UnicodeLanguageDetector) []LangSegment {
	if len(text) == 0 || strings.TrimSpace(text) == "" {
		return nil
	}

	// Pre-scan for kana context.
	contextHasKana := detector.HasKana(text)

	var segments []LangSegment
	currentLang := ""
	var currentBuf []byte

	for i := 0; i < len(text); {
		ch, size := utf8.DecodeRuneInString(text[i:])
		if ch == utf8.RuneError && size <= 1 {
			// Invalid byte: absorb into current segment.
			currentBuf = append(currentBuf, text[i])
			i++
			continue
		}

		lang := detector.DetectChar(ch, contextHasKana)

		switch {
		case lang == "":
			// Neutral: absorb into current segment.
			currentBuf = append(currentBuf, text[i:i+size]...)
		case currentLang == "" || lang == currentLang:
			// Same language or first language encountered.
			currentLang = lang
			currentBuf = append(currentBuf, text[i:i+size]...)
		default:
			// Language changed: flush previous segment.
			if len(currentBuf) > 0 {
				segments = append(segments, LangSegment{
					Language: currentLang,
					Text:     string(currentBuf),
				})
			}
			currentLang = lang
			currentBuf = currentBuf[:0]
			currentBuf = append(currentBuf, text[i:i+size]...)
		}
		i += size
	}

	// Flush remaining buffer.
	if len(currentBuf) > 0 {
		if currentLang == "" {
			// All characters were neutral; use default.
			currentLang = detector.defaultLatinLanguage
		}
		segments = append(segments, LangSegment{
			Language: currentLang,
			Text:     string(currentBuf),
		})
	}

	// Post-pass: word-level Swedish detection within Latin segments.
	if detector.detectSwedish {
		segments = refineLatinSegmentsForSwedish(segments, detector)
	}

	return segments
}

// refineLatinSegmentsForSwedish re-examines Latin-script segments for
// Swedish indicators (specific characters and function words). Segments
// are reclassified as "sv" when a strong indicator is found.
//
// Strong indicators (sufficient to trigger SV classification):
//   - å/Å (uniquely Swedish among Latin-script languages; from JSON strong_chars)
//   - Swedish function words (46-word canonical list from sv_function_words.json)
//
// Weak indicators (NOT sufficient alone):
//   - ä/Ä, ö/Ö (shared with German)
//
// This prevents false positives on German text that contains ä/ö but
// no Swedish-specific indicators.
func refineLatinSegmentsForSwedish(segments []LangSegment, d *UnicodeLanguageDetector) []LangSegment {
	if d.defaultLatinLanguage == "sv" {
		return segments // SV is already the default; no reclassification needed.
	}
	result := make([]LangSegment, 0, len(segments))
	for _, seg := range segments {
		if seg.Language != d.defaultLatinLanguage {
			result = append(result, seg)
			continue
		}
		// Score Swedish indicators in this Latin segment.
		// A "strong" indicator (å or function word) is required for SV
		// classification. ä/ö alone (shared with German) are not sufficient.
		hasStrongIndicator := false
		for _, word := range strings.Fields(seg.Text) {
			wordLower := strings.ToLower(strings.Trim(word, ".,;:!?"))
			if wordLower == "" {
				continue
			}
			// Function words are a strong Swedish signal.
			if svDetectFunctionWords[wordLower] {
				hasStrongIndicator = true
				continue
			}
			// å/Å is uniquely Swedish among Latin-script languages.
			// ä/ö are shared with German, so they alone cannot trigger SV.
			for _, r := range wordLower {
				if svUniqueChars[r] {
					hasStrongIndicator = true
					break
				}
			}
		}
		if hasStrongIndicator {
			result = append(result, LangSegment{Language: "sv", Text: seg.Text})
		} else {
			result = append(result, seg)
		}
	}
	return result
}
