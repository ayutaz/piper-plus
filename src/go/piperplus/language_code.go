package piperplus

import (
	"fmt"
	"sort"
	"strconv"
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
// language_id_map (a single-language model): there is no ID to send. A code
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

// languageCount is the number of language IDs a model takes: num_languages,
// or the size of the language_id_map when that is larger (LoadConfig reads
// an absent num_languages as 1).
func (c *VoiceConfig) languageCount() int64 {
	n := int64(c.NumLanguages)
	if m := int64(len(c.LanguageIDMap)); m > n {
		n = m
	}
	return n
}

// CheckLanguageID checks a numeric language ID given at an entry point (a
// JSONL "language_id") against the model's languages
// (docs/spec/cli-flag-contract.toml [language_resolution]).
//
//   - A model with a language_id_map takes the IDs 0 to N-1, N being
//     num_languages (or the size of the map when that is larger): send is
//     true for those, and any other ID is a *[JSONLIDError] with code
//     [JSONLIDErrOutOfRange], before any inference.
//   - A model without a language_id_map and num_languages N > 1 takes the
//     IDs 0 to N-1 the same way (send is true), and any other ID is the same
//     out-of-range error.
//   - A model without a language_id_map and num_languages <= 1 has no ID to
//     send: send is false with no error (a negative ID is still
//     out-of-range), and the caller warns and feeds lid 0 when the graph
//     declares it (as for a language code on such a model).
//
// The cases are tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json
// (made from piper_train.infer_onnx.check_unmapped_language_id).
//
// The engine itself does not clamp: [Voice.SynthesizeFromIDs] feeds the
// request's LanguageID as it is.
func (c *VoiceConfig) CheckLanguageID(id int64) (send bool, err error) {
	if len(c.LanguageIDMap) == 0 && c.NumLanguages <= 1 {
		if id < 0 {
			return false, &JSONLIDError{
				Field: "language_id", Code: JSONLIDErrOutOfRange,
				Value: strconv.FormatInt(id, 10),
			}
		}
		return false, nil
	}
	if n := c.languageCount(); id < 0 || id >= n {
		return false, &JSONLIDError{
			Field: "language_id", Code: JSONLIDErrOutOfRange,
			Value: strconv.FormatInt(id, 10),
			Want:  fmt.Sprintf("the model takes 0 to %d", n-1),
		}
	}
	return true, nil
}

// ResolveInputLanguageID returns the language ID to feed for a numeric
// language ID given at an entry point, such as a JSONL "language_id" (see
// [VoiceConfig.CheckLanguageID]): id itself when the model takes it, an
// error for an ID outside the model's languages, and 0 after a warning (once
// per Voice, on the Voice's logger) for a model without a language_id_map
// and with num_languages <= 1.
func (v *Voice) ResolveInputLanguageID(id int64) (int64, error) {
	send, err := v.config.CheckLanguageID(id)
	if err != nil {
		return 0, err
	}
	if !send {
		v.noLanguageMapIDWarn.Do(func() {
			v.languageLogger().Warn("model has no language_id_map; the language_id is not sent as a language ID",
				"language_id", id)
		})
		return 0, nil
	}
	return id, nil
}
