package piperplus

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// Language codes on the text synthesis path (Issue #1399 / #1019).
//
// docs/spec/pt-dialect-contract.toml [language_codes]: "pt", "pt-BR" and
// "pt-br" read Portuguese as Brazilian, "pt-PT" and "pt-pt" as European.
// Only these five spellings are Portuguese. All five take the language ID of
// "pt" in language_id_map (a map has no dialect keys); the dialect only
// chooses the phonemizer.

const (
	ptDialectBR = "br"
	ptDialectEU = "eu"
)

// ptAliasCodes are the Portuguese codes other than "pt" itself.
var ptAliasCodes = []string{"pt-BR", "pt-br", "pt-PT", "pt-pt"}

// ptDialectOf returns the Portuguese dialect code names: ptDialectBR for
// pt / pt-BR / pt-br, ptDialectEU for pt-PT / pt-pt, and "" for any other
// code.
func ptDialectOf(code string) string {
	switch code {
	case "pt", "pt-BR", "pt-br":
		return ptDialectBR
	case "pt-PT", "pt-pt":
		return ptDialectEU
	}
	return ""
}

// languageMapKey returns the language_id_map key of code: "pt" for the five
// Portuguese codes, code itself otherwise.
func languageMapKey(code string) string {
	if ptDialectOf(code) != "" {
		return "pt"
	}
	return code
}

// availableLanguageCodes lists, sorted, the codes a language_id_map takes:
// its keys, plus the Portuguese dialect codes when it has "pt".
func availableLanguageCodes(m map[string]int64) []string {
	codes := make([]string, 0, len(m)+len(ptAliasCodes))
	for code := range m {
		codes = append(codes, code)
	}
	if _, ok := m["pt"]; ok {
		codes = append(codes, ptAliasCodes...)
	}
	sort.Strings(codes)
	return codes
}

// ResolveLanguageID returns the language ID of code in the model's
// language_id_map. The Portuguese codes pt-BR / pt-br / pt-PT / pt-pt take
// the ID of "pt".
//
// ok is false, with no error, when code is empty or the model has no
// language_id_map (a single-language model): there is no ID to send (the
// text path also refuses, on such a model, a code no phonemizer reads:
// [VoiceConfig.ResolveTextLanguageID]). A code
// that is not in the map is a *[LanguageCodeError]
// ("piper-plus: language_id: unknown-language-code (...)", wrapping
// [ErrUnsupportedLang]) that names the code and the codes the model takes.
func (c *VoiceConfig) ResolveLanguageID(code string) (id int64, ok bool, err error) {
	if code == "" || len(c.LanguageIDMap) == 0 {
		return 0, false, nil
	}
	if id, ok := c.LanguageIDMap[languageMapKey(code)]; ok {
		return id, true, nil
	}
	return 0, false, &LanguageCodeError{Code: code, Available: availableLanguageCodes(c.LanguageIDMap)}
}

// languageSet is the set of language IDs a model takes, sorted
// (docs/spec/cli-flag-contract.toml [language_resolution] language_set):
// with a language_id_map, the map's values (num_languages is not read: the
// producer prepare_multilingual_dataset.py writes max(id) + 1, so a map may
// skip IDs, and a config may carry a stale count); without one (an empty map
// is none), 0 to N-1 when num_languages N > 1; otherwise nil (no_map).
func (c *VoiceConfig) languageSet() []int64 {
	if len(c.LanguageIDMap) > 0 {
		seen := make(map[int64]bool, len(c.LanguageIDMap))
		ids := make([]int64, 0, len(c.LanguageIDMap))
		for _, id := range c.LanguageIDMap {
			if !seen[id] {
				seen[id] = true
				ids = append(ids, id)
			}
		}
		sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
		return ids
	}
	if c.NumLanguages > 1 {
		ids := make([]int64, c.NumLanguages)
		for i := range ids {
			ids[i] = int64(i)
		}
		return ids
	}
	return nil
}

// describeLanguageSet names the IDs of a non-empty language set for an
// out-of-range error: "0 to N-1" for a contiguous range from 0, the IDs
// themselves otherwise.
func describeLanguageSet(ids []int64) string {
	last := ids[len(ids)-1]
	if ids[0] == 0 && last == int64(len(ids)-1) {
		return fmt.Sprintf("the model takes 0 to %d", last)
	}
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = strconv.FormatInt(id, 10)
	}
	return "the model takes " + strings.Join(parts, ", ")
}

// CheckLanguageID checks a numeric language ID given at an entry point (a
// JSONL "language_id") against the model's language set
// (docs/spec/cli-flag-contract.toml [language_resolution]):
//
//   - A model with a language_id_map takes the map's values, whatever
//     num_languages says: send is true for those, and any other ID (one a
//     sparse map skips included) is a *[JSONLIDError] with code
//     [JSONLIDErrOutOfRange], before any inference.
//   - A model without a language_id_map (an empty map is none) and
//     num_languages N > 1 takes the IDs 0 to N-1 the same way (send is
//     true), and any other ID is the same out-of-range error.
//   - A model without a language_id_map and num_languages <= 1 (or absent)
//     has no ID to send: send is false with no error (a negative ID is still
//     out-of-range), and the caller warns and feeds lid 0 when the graph
//     declares it (as for a language code on such a model).
//
// The cases are tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json
// (made from piper_train.infer_onnx).
//
// The engine itself does not clamp: [Voice.SynthesizeFromIDs] feeds the
// request's LanguageID as it is.
func (c *VoiceConfig) CheckLanguageID(id int64) (send bool, err error) {
	set := c.languageSet()
	if len(set) == 0 {
		if id < 0 {
			return false, &JSONLIDError{
				Field: "language_id", Code: JSONLIDErrOutOfRange,
				Value: strconv.FormatInt(id, 10),
			}
		}
		return false, nil
	}
	for _, want := range set {
		if id == want {
			return true, nil
		}
	}
	return false, &JSONLIDError{
		Field: "language_id", Code: JSONLIDErrOutOfRange,
		Value: strconv.FormatInt(id, 10),
		Want:  describeLanguageSet(set),
	}
}

// g2pLanguageCodes are the language codes a phonemizer of this runtime
// reads (phonemizerForLanguage), sorted: the codes a model without a
// language_id_map takes on the text path.
var g2pLanguageCodes = []string{"en", "es", "fr", "ja", "ko", "pt", "pt-BR", "pt-PT", "pt-br", "pt-pt", "sv", "zh"}

// isG2PLanguageCode reports whether a phonemizer of this runtime reads code.
func isG2PLanguageCode(code string) bool {
	for _, c := range g2pLanguageCodes {
		if c == code {
			return true
		}
	}
	return false
}

// ResolveTextLanguageID is [VoiceConfig.ResolveLanguageID] for a language
// code that text is read in (the CLI's --language, a JSONL text line's
// "language", [WithLanguage], the server's language): on a model without a
// language_id_map, a code that no phonemizer of this runtime reads ("xx") is
// a *[LanguageCodeError] too ("piper-plus: language_id:
// unknown-language-code (...)"), before any inference
// (docs/spec/cli-flag-contract.toml [language_resolution]
// no_map_unknown_text_code). Any other code on such a model has no ID to
// send (ok false, no error), and the caller warns.
//
// A JSONL phoneme_ids line's "language" needs no phonemizer and takes
// [Voice.ResolveInputLanguageCode] instead.
func (c *VoiceConfig) ResolveTextLanguageID(code string) (id int64, ok bool, err error) {
	id, ok, err = c.ResolveLanguageID(code)
	if err != nil || ok || code == "" {
		return id, ok, err
	}
	if !isG2PLanguageCode(code) {
		return 0, false, &LanguageCodeError{Code: code, Available: g2pLanguageCodes, NoMap: true}
	}
	return 0, false, nil
}

// ResolveInputLanguageCode returns the language ID to feed for the
// "language" code of a JSONL phoneme_ids line, read like --language
// (docs/spec/cli-flag-contract.toml [language_resolution]
// jsonl_language_code): with a language_id_map, the code's ID, and a code
// the map lacks (a combination such as "ja-en" included) is a
// *[LanguageCodeError]; without one, 0 after a warning (once per Voice, on
// the Voice's logger, the warning of a language code on the text path). No
// phonemizer reads the line, so any code goes on a model without a map. A
// line's "language_id" wins over its "language"; the caller does not call
// this for a line that has one.
func (v *Voice) ResolveInputLanguageCode(code string) (int64, error) {
	id, ok, err := v.config.ResolveLanguageID(code)
	if err != nil {
		return 0, err
	}
	if !ok {
		if code != "" {
			v.warnNoLanguageMap(code)
		}
		return 0, nil
	}
	return id, nil
}

// languageCodeOfID returns the language_id_map code of id ("" when the map
// has none): the first in sorted order when several codes share the id.
func (c *VoiceConfig) languageCodeOfID(id int64) string {
	code := ""
	for k, v := range c.LanguageIDMap {
		if v == id && (code == "" || k < code) {
			code = k
		}
	}
	return code
}

// applyLanguageIDOption applies so.LanguageID ([WithLanguageID]) and returns
// the options to read the text with and the language id to feed (nil when
// none): an id outside the language set is a *[JSONLIDError]; with a map the
// id's code replaces so.Language (the G2P); without a map and with
// num_languages <= 1 the id is dropped with one warning per Voice.
func (v *Voice) applyLanguageIDOption(so SynthesisOptions) (SynthesisOptions, *int64, error) {
	if so.LanguageID == nil {
		return so, nil, nil
	}
	id := *so.LanguageID
	send, err := v.config.CheckLanguageID(id)
	if err != nil {
		return so, nil, err
	}
	if !send {
		v.warnNoLanguageMapID(id)
		return so, nil, nil
	}
	if code := v.config.languageCodeOfID(id); code != "" {
		so.Language = code
	}
	return so, &id, nil
}

// warnNoLanguageMapID warns, once per Voice, that a numeric language id was
// given to a model without a language_id_map and with num_languages <= 1:
// no language ID is sent.
func (v *Voice) warnNoLanguageMapID(id int64) {
	v.noLanguageMapIDWarn.Do(func() {
		v.languageLogger().Warn("model has no language_id_map; the language_id is not sent as a language ID",
			"language_id", id)
	})
}

// ResolveInputLanguageID returns the language ID to feed for a numeric
// language ID given at an entry point, such as a JSONL "language_id" (see
// [VoiceConfig.CheckLanguageID]): id itself when the model takes it, an
// error for an ID outside the model's languages, and 0 after a warning (once
// per Voice, on the Voice's logger) for a model without a language_id_map
// and with num_languages <= 1 (or absent).
func (v *Voice) ResolveInputLanguageID(id int64) (int64, error) {
	send, err := v.config.CheckLanguageID(id)
	if err != nil {
		return 0, err
	}
	if !send {
		v.warnNoLanguageMapID(id)
		return 0, nil
	}
	return id, nil
}
