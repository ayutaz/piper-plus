package phonemize

import (
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"

	"golang.org/x/text/unicode/norm"
)

// bosEosTokens is the set of BOS/EOS tokens to strip from segment output.
var bosEosTokens = map[string]bool{
	"^":                  true,
	"$":                  true,
	"?":                  true,
	string(rune(0xE016)): true, // ?!
	string(rune(0xE017)): true, // ?.
	string(rune(0xE018)): true, // ?~
}

// eosOnlyTokens is the subset of bosEosTokens that are EOS-like (excludes "^").
var eosOnlyTokens = map[string]bool{
	"$":                  true,
	"?":                  true,
	string(rune(0xE016)): true, // ?!
	string(rune(0xE017)): true, // ?.
	string(rune(0xE018)): true, // ?~
}

// MultilingualPhonemizer routes text segments to language-specific phonemizers.
//
// Thread safety: MultilingualPhonemizer is safe for concurrent use.
// All transient mutable state (EOSToken tracking, per-call dispatch
// computation) is passed through return values or local variables; the only
// configuration field that can change after construction is
// “enableZhEnDispatch“, which is stored as “atomic.Bool“ so concurrent
// SetZhEnDispatch / IsZhEnDispatchEnabled / PhonemizeWithProsody calls do not
// race. The underlying per-language phonemizers must also be safe for
// concurrent use.
type MultilingualPhonemizer struct {
	languages            []string
	defaultLatinLanguage string
	detector             *UnicodeLanguageDetector
	// latinDetectors holds one detector per registered Latin-script language,
	// used by PhonemizeWithLanguage to read Latin text as that language
	// (es / fr / pt / sv cannot be told apart from English by script).
	latinDetectors map[string]*UnicodeLanguageDetector
	phonemizers    map[string]Phonemizer
	// enableZhEnDispatch toggles ZH-EN code-switching (Issue #384).
	// When true (default with both "zh" and "en" registered), English
	// segments adjacent to Chinese are routed through the loanword
	// dictionary instead of the standard English phonemizer.
	//
	// Two-layer control (TICKET-02 §7 + TICKET-01 §7 懸念 5):
	// - Compile-time: always available (Go has no feature flags here)
	// - Runtime: opt-out via SetZhEnDispatch(false)
	//
	// Stored as atomic.Bool so SetZhEnDispatch / IsZhEnDispatchEnabled /
	// PhonemizeWithProsody can be called from different goroutines without
	// data races (the docstring above relies on this).
	enableZhEnDispatch atomic.Bool

	// loanwordWarnOnce ensures a corrupted bundled JSON is logged at most
	// once across the lifetime of the phonemizer (mirrors the C++ side's
	// ``warnedNoLoanword`` pattern). Without this, every segment that hits
	// the dispatch path on a corrupted JSON would silently fall through to
	// the standard English phonemizer, with no log at all.
	loanwordWarnOnce sync.Once
}

// NewMultilingualPhonemizer creates a MultilingualPhonemizer for the given
// languages. phonemizers maps language codes to their Phonemizer implementations.
//
// ZH-EN code-switching dispatch is enabled by default when both "zh" and "en"
// phonemizers are registered. Use SetZhEnDispatch(false) to opt out.
func NewMultilingualPhonemizer(
	languages []string,
	defaultLatinLang string,
	phonemizers map[string]Phonemizer,
) *MultilingualPhonemizer {
	detector := NewUnicodeLanguageDetector(languages, defaultLatinLang)
	_, hasZh := phonemizers["zh"]
	_, hasEn := phonemizers["en"]
	latinDetectors := make(map[string]*UnicodeLanguageDetector)
	for _, l := range languages {
		switch l {
		case "en", "es", "fr", "pt", "sv":
			latinDetectors[l] = NewUnicodeLanguageDetector(languages, l)
		}
	}
	mp := &MultilingualPhonemizer{
		languages:            languages,
		defaultLatinLanguage: defaultLatinLang,
		detector:             detector,
		latinDetectors:       latinDetectors,
		phonemizers:          phonemizers,
	}
	mp.enableZhEnDispatch.Store(hasZh && hasEn)
	return mp
}

// SetZhEnDispatch toggles the ZH-EN code-switching dispatch.
// When false, embedded English in Chinese context falls through to the
// standard English phonemizer instead of being mapped to Mandarin pinyin.
//
// Safe to call concurrently with IsZhEnDispatchEnabled / PhonemizeWithProsody.
func (m *MultilingualPhonemizer) SetZhEnDispatch(enabled bool) {
	m.enableZhEnDispatch.Store(enabled)
}

// IsZhEnDispatchEnabled returns whether ZH-EN code-switching dispatch is on.
//
// Safe to call concurrently with SetZhEnDispatch / PhonemizeWithProsody.
func (m *MultilingualPhonemizer) IsZhEnDispatchEnabled() bool {
	return m.enableZhEnDispatch.Load()
}

// LanguageCode returns the joined language codes (e.g., "ja-en-zh-es-fr-pt").
func (m *MultilingualPhonemizer) LanguageCode() string {
	return strings.Join(m.languages, "-")
}

// PhonemizeWithProsody segments text by language, delegates to per-language
// phonemizers, strips BOS/EOS from each segment, and concatenates the results.
// The dynamically determined EOS token is stored in result.EOSToken.
func (m *MultilingualPhonemizer) PhonemizeWithProsody(text string) (*PhonemizeResult, error) {
	text = StripControlChars(text) // docs/spec/input-sanitize-contract.toml
	return m.phonemizeWithDetector(text, m.detector)
}

// PhonemizeWithLanguage phonemizes text as language: Latin-script text is
// read as language instead of the default Latin language, as Python's
// MultilingualPhonemizer does when language is its default_latin_language.
// Other scripts are still split by character range. A language that is not
// a registered Latin-script language (e.g. "zh", "ja", or "") behaves like
// PhonemizeWithProsody.
func (m *MultilingualPhonemizer) PhonemizeWithLanguage(text, language string) (*PhonemizeResult, error) {
	text = StripControlChars(text) // docs/spec/input-sanitize-contract.toml
	detector, ok := m.latinDetectors[language]
	if !ok {
		detector = m.detector
	}
	return m.phonemizeWithDetector(text, detector)
}

// phonemizeWithDetector segments text with detector and delegates each
// segment to its language's phonemizer.
func (m *MultilingualPhonemizer) phonemizeWithDetector(text string, detector *UnicodeLanguageDetector) (*PhonemizeResult, error) {
	// Normalize to NFC so that decomposed sequences (e.g. e + combining acute
	// from macOS HFS+ or Web APIs) are folded into their composed equivalents
	// before language detection and phonemization.
	text = norm.NFC.String(text)

	segments := SegmentText(text, detector)
	if len(segments) == 0 {
		return &PhonemizeResult{
			EOSToken: "$",
		}, nil
	}

	var allTokens []string
	var allProsody []*ProsodyInfo
	// Default EOS is "$" if no segment produces an explicit EOS token
	// (e.g., "?", "?!", "?.", "?~"). This matches Python's behavior.
	lastEOS := "$"

	// Snapshot the dispatch flag once at the start of the call so that a
	// concurrent SetZhEnDispatch does not flip behavior mid-text.
	dispatchOn := m.enableZhEnDispatch.Load()

	// Pre-compute whether text contains any zh segment for ZH-EN dispatch.
	hasZhSegment := false
	if dispatchOn {
		for _, s := range segments {
			if s.Language == "zh" {
				hasZhSegment = true
				break
			}
		}
	}

	// ZH-EN dispatch needs access to the chinese phonemizer's embedded-english
	// path. Cache the type-asserted handle once.
	var zhCP *ChinesePhonemizer
	if dispatchOn && hasZhSegment {
		if cp, ok := m.phonemizers["zh"].(*ChinesePhonemizer); ok {
			zhCP = cp
		}
	}
	var loanwordD *LoanwordData
	if zhCP != nil {
		var err error
		loanwordD, err = LoadLoanwordData()
		if err != nil {
			// Log once per phonemizer instance — the C++ mirror uses
			// ``warnedNoLoanword`` for the same purpose. Subsequent
			// dispatch attempts simply fall through to the standard
			// English phonemizer with no further log noise.
			m.loanwordWarnOnce.Do(func() {
				slog.Warn(
					"ZH-EN dispatch disabled: failed to load bundled loanword data",
					"error", err,
				)
			})
		}
	}

	for i, seg := range segments {
		// CJK punctuation in a Latin-script segment is read as ASCII
		// (Issue #823, docs/spec/cjk-punctuation-contract.toml).
		if latinSegmentLanguages[seg.Language] {
			seg.Text = NormalizeCJKPunctuationForLatin(seg.Text)
		}

		// ZH-EN dispatch: route embedded en (with adjacent zh) through
		// chinese loanword phonemizer. Issue #384, design §2.2.
		if dispatchOn && hasZhSegment && zhCP != nil && loanwordD != nil &&
			seg.Language == "en" {
			prevIsZh := i > 0 && segments[i-1].Language == "zh"
			nextIsZh := i+1 < len(segments) && segments[i+1].Language == "zh"
			if prevIsZh || nextIsZh {
				// With the prosody Python's phonemize_embedded_english
				// returns (tone, 1, 1 per syllable).
				tokens, prosody := zhCP.PhonemizeEmbeddedEnglishWithProsody(seg.Text, loanwordD)
				for j, tok := range tokens {
					if isBoundaryToken(seg.Language, tok) {
						if eosOnlyTokens[tok] {
							lastEOS = tok
						}
						continue
					}
					allTokens = append(allTokens, tok)
					var p *ProsodyInfo
					if j < len(prosody) {
						p = prosody[j]
					}
					allProsody = append(allProsody, p)
				}
				continue
			}
		}

		phonemizer, ok := m.phonemizers[seg.Language]
		if !ok {
			slog.Warn(
				"no phonemizer registered for language, skipping segment",
				"language", seg.Language,
				"text", seg.Text,
			)
			continue
		}

		result, err := phonemizer.PhonemizeWithProsody(seg.Text)
		if err != nil {
			return nil, err
		}

		// Invariant: len(result.Tokens) == len(result.Prosody) after each
		// phonemizer call. BOS/EOS tokens always have nil prosody at matching
		// indices, so filtering them out keeps tokens and prosody aligned.
		if len(result.Tokens) != len(result.Prosody) {
			slog.Warn(
				"tokens/prosody length mismatch from phonemizer",
				"language", seg.Language,
				"tokens_len", len(result.Tokens),
				"prosody_len", len(result.Prosody),
			)
		}

		// Strip BOS/EOS tokens from this segment's output and track the last EOS.
		for i, tok := range result.Tokens {
			if isBoundaryToken(seg.Language, tok) {
				if eosOnlyTokens[tok] {
					lastEOS = tok
				}
				continue
			}
			allTokens = append(allTokens, tok)
			var p *ProsodyInfo
			if i < len(result.Prosody) {
				p = result.Prosody[i]
			}
			allProsody = append(allProsody, p)
		}
	}

	return &PhonemizeResult{
		Tokens:   allTokens,
		Prosody:  allProsody,
		EOSToken: lastEOS,
	}, nil
}

// isBoundaryToken reports whether tok, produced for a lang segment, is a
// BOS/EOS token to strip from the concatenated output.
//
// Only Japanese ends a sentence with a question-marker EOS ("?", "?!", ...);
// in other languages "?" is an ordinary phoneme, as in Python's
// MultilingualPhonemizer, and the EOS stays "$".
func isBoundaryToken(lang, tok string) bool {
	if lang == "ja" {
		return bosEosTokens[tok]
	}
	return tok == "^" || tok == "$"
}

// PostProcessMultilingualIDs wraps PostProcessIDs using the EOSToken from
// a PhonemizeResult. It converts tokens to IDs, then adds BOS/EOS markers
// and inter-phoneme padding. The returned prosody has one entry per ID: a
// token with several IDs gives its prosody to each, and a token missing
// from the map is dropped with its prosody, as the training data was
// written.
func PostProcessMultilingualIDs(
	result *PhonemizeResult,
	phonemeIDMap map[string][]int64,
) ([]int64, []*ProsodyInfo) {
	ids, prosody := tokensToIDsWithProsody(result.Tokens, result.Prosody, phonemeIDMap)
	return PostProcessIDs(ids, prosody, phonemeIDMap, result.EOSToken)
}

// tokensToIDsWithProsody is TokensToIDs with the prosody of each token
// repeated for each of its IDs (prosody is parallel to tokens).
func tokensToIDsWithProsody(tokens []string, prosody []*ProsodyInfo, phonemeIDMap map[string][]int64) ([]int64, []*ProsodyInfo) {
	ids := make([]int64, 0, len(tokens))
	out := make([]*ProsodyInfo, 0, len(tokens))
	for i, tok := range tokens {
		mapped := RegisterToken(tok)
		idList, ok := phonemeIDMap[mapped]
		if !ok {
			slog.Warn(
				"unknown phoneme token, skipping",
				"token", tok,
				"mapped", mapped,
			)
			continue
		}
		var p *ProsodyInfo
		if i < len(prosody) {
			p = prosody[i]
		}
		for _, id := range idList {
			ids = append(ids, id)
			out = append(out, p)
		}
	}
	return ids, out
}

// DefaultLatinLanguage determines the best Latin-script language from the
// available languages. Priority: en -> es -> fr -> pt -> first language.
func DefaultLatinLanguage(languages []string) string {
	if len(languages) == 0 {
		return "en"
	}
	langSet := make(map[string]bool, len(languages))
	for _, l := range languages {
		langSet[l] = true
	}
	for _, preferred := range []string{"en", "es", "fr", "pt", "sv"} {
		if langSet[preferred] {
			return preferred
		}
	}
	return languages[0]
}

// Verify that *MultilingualPhonemizer satisfies the Phonemizer interface.
var _ Phonemizer = (*MultilingualPhonemizer)(nil)
