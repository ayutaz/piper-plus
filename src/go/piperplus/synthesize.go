package piperplus

import (
	"context"
	"fmt"
	"log/slog"
	"maps"
	"math"
	"sort"
	"time"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
	"github.com/ayutaz/piper-plus/src/go/piperplus/internal/parallelism"
	"github.com/ayutaz/piper-plus/src/go/piperplus/ssml"
)

// createPhonemizer builds the appropriate Phonemizer based on VoiceConfig;
// see createPhonemizers.
func createPhonemizer(config *VoiceConfig, dicts *dictData) (phonemize.Phonemizer, error) {
	ph, _, err := createPhonemizers(config, dicts)
	return ph, err
}

// createPhonemizers builds the phonemizer of config and, for a model that
// reads Portuguese, one phonemizer per dialect (keyed ptDialectBR /
// ptDialectEU) that Voice.phonemizerFor picks by language code
// (docs/spec/pt-dialect-contract.toml [language_codes]). The dialect map is
// nil for a model without Portuguese.
//
// phoneme_type "openjtalk" always gets the Japanese phonemizer, whatever
// num_languages / language_id_map say, as the Python runtime reads it
// (docs/spec/inference-input-contract.toml [phoneme_type]). A
// "multilingual" / "bilingual" config gets a MultilingualPhonemizer over
// its language_id_map, or, without one, over defaultMultilingualLanguages.
// The config's "language" block does not pick the phonemizer: Python
// (PiperVoice._multilingual_languages) and Rust
// (VoiceConfig::phonemizer_languages) do not read it, and an upstream code
// such as "en_US" names no phonemizer (#1442).
func createPhonemizers(config *VoiceConfig, dicts *dictData) (phonemize.Phonemizer, map[string]phonemize.Phonemizer, error) {
	if config.PhonemeType != PhonemeTypeOpenJTalk {
		if config.hasLanguageIDMap() {
			return createMultilingualPhonemizers(config.LanguageIDMap, dicts)
		}
		return createDefaultMultilingualPhonemizers(config, dicts)
	}

	// openjtalk: the Japanese phonemizer, no Portuguese dialects.
	base, err := phonemizerForLanguage(singleLanguageCode(config), dicts)
	if err != nil {
		return nil, nil, err
	}
	return base, nil, nil
}

// createMultilingualPhonemizers builds a MultilingualPhonemizer over the
// given languages and, when they include "pt", the Portuguese dialect
// phonemizers of createPhonemizers.
func createMultilingualPhonemizers(languageIDMap map[string]int64, dicts *dictData) (phonemize.Phonemizer, map[string]phonemize.Phonemizer, error) {
	phonemizers, err := languagePhonemizers(languageIDMap, dicts)
	if err != nil {
		return nil, nil, err
	}
	base, byCode := multilingualPhonemizers(phonemizers)
	return base, byCode, nil
}

// multilingualPhonemizers joins per-language phonemizers into a
// MultilingualPhonemizer and, when they include "pt", the Portuguese dialect
// phonemizers of createPhonemizers.
func multilingualPhonemizers(phonemizers map[string]phonemize.Phonemizer) (phonemize.Phonemizer, map[string]phonemize.Phonemizer) {
	base := newMultilingualPhonemizer(phonemizers)
	if _, ok := phonemizers["pt"]; !ok {
		return base, nil
	}
	// The language set has "pt" only; the European reading is the same
	// set of phonemizers with "pt" read as pt-PT.
	eu := maps.Clone(phonemizers)
	eu["pt"] = phonemize.NewEuropeanPortuguesePhonemizer()
	return base, map[string]phonemize.Phonemizer{
		ptDialectBR: base,
		ptDialectEU: newMultilingualPhonemizer(eu),
	}
}

// createDefaultMultilingualPhonemizers builds the phonemizers of a
// "multilingual" / "bilingual" config without a language_id_map: a
// MultilingualPhonemizer over defaultMultilingualLanguages and its
// Portuguese dialects, and for "multilingual" one more over those languages
// and "sv" that the code "sv" reads with (codeSwedish), as Python's
// PiperVoice._multilingual_languages adds "sv" for that code. Without the
// code the default languages read the text: "sv" among them re-reads Latin
// words such as "och" as Swedish, which the released 6-language models were
// not trained with.
func createDefaultMultilingualPhonemizers(config *VoiceConfig, dicts *dictData) (phonemize.Phonemizer, map[string]phonemize.Phonemizer, error) {
	phonemizers, err := languagePhonemizers(defaultMultilingualLanguages(config), dicts)
	if err != nil {
		return nil, nil, err
	}
	base, byCode := multilingualPhonemizers(phonemizers)
	if config.PhonemeType == PhonemeTypeBilingual {
		return base, byCode, nil
	}
	sv, err := phonemizerForLanguage(codeSwedish, dicts)
	if err != nil {
		return nil, nil, err
	}
	withSwedish := maps.Clone(phonemizers)
	withSwedish[codeSwedish] = sv
	if byCode == nil {
		byCode = map[string]phonemize.Phonemizer{}
	}
	byCode[codeSwedish] = newMultilingualPhonemizer(withSwedish)
	return base, byCode, nil
}

// codeSwedish is the language code, and the Voice.ptDialects key, of the
// phonemizer that reads Swedish on a config without a language_id_map.
const codeSwedish = "sv"

// defaultMultilingualLanguages is the language set of a "multilingual" /
// "bilingual" config without a language_id_map, as Python's
// PiperVoice._multilingual_languages and Rust's
// VoiceConfig::phonemizer_languages: ja + en for "bilingual", the six
// trained languages otherwise, whatever the config's "language" block says.
// nil for a config with a map and for "openjtalk".
func defaultMultilingualLanguages(config *VoiceConfig) map[string]int64 {
	if config.hasLanguageIDMap() || config.PhonemeType == PhonemeTypeOpenJTalk {
		return nil
	}
	codes := []string{"ja", "en", "zh", "es", "fr", "pt"}
	if config.PhonemeType == PhonemeTypeBilingual {
		codes = []string{"ja", "en"}
	}
	langs := make(map[string]int64, len(codes))
	for _, code := range codes {
		langs[code] = 0
	}
	return langs
}

// createMultilingualPhonemizer builds a MultilingualPhonemizer over the given
// languages. Japanese is skipped if no G2P engine is available.
func createMultilingualPhonemizer(languageIDMap map[string]int64, dicts *dictData) (phonemize.Phonemizer, error) {
	phonemizers, err := languagePhonemizers(languageIDMap, dicts)
	if err != nil {
		return nil, err
	}
	return newMultilingualPhonemizer(phonemizers), nil
}

// languagePhonemizers builds one phonemizer per language of languageIDMap.
// A language whose phonemizer cannot be built is skipped (Japanese without
// a G2P engine silently).
func languagePhonemizers(languageIDMap map[string]int64, dicts *dictData) (map[string]phonemize.Phonemizer, error) {
	phonemizers := make(map[string]phonemize.Phonemizer, len(languageIDMap))
	for lang := range languageIDMap {
		p, err := phonemizerForLanguage(lang, dicts)
		if err != nil {
			if lang == "ja" && phonemize.NewOpenJTalkEngine == nil {
				// Japanese requires CGO OpenJTalk engine; skip gracefully.
				continue
			}
			slog.Warn("phonemizer creation failed; skipping language",
				"language", lang, "error", err)
			continue
		}
		phonemizers[lang] = p
	}

	if len(phonemizers) == 0 {
		allLangs := make([]string, 0, len(languageIDMap))
		for lang := range languageIDMap {
			allLangs = append(allLangs, lang)
		}
		return nil, fmt.Errorf("no phonemizers could be created for languages %v", allLangs)
	}
	return phonemizers, nil
}

// newMultilingualPhonemizer joins per-language phonemizers into a
// MultilingualPhonemizer.
func newMultilingualPhonemizer(phonemizers map[string]phonemize.Phonemizer) phonemize.Phonemizer {
	// Sort for deterministic order since Go map iteration is non-deterministic.
	languages := make([]string, 0, len(phonemizers))
	for lang := range phonemizers {
		languages = append(languages, lang)
	}
	sort.Strings(languages)

	defaultLatinLang := phonemize.DefaultLatinLanguage(languages)

	return phonemize.NewMultilingualPhonemizer(languages, defaultLatinLang, phonemizers)
}

// singleLanguageCode is the language a single-language model is read in:
// Japanese for phoneme_type "openjtalk", "" otherwise. A "multilingual" /
// "bilingual" config is read over its language_id_map or
// defaultMultilingualLanguages, never over its "language" block (#1442).
// Unsupported phoneme types never get here: LoadConfig rejects them (#1082).
func singleLanguageCode(config *VoiceConfig) string {
	if config.PhonemeType == PhonemeTypeOpenJTalk {
		return "ja"
	}
	return ""
}

// dictionaryLanguages lists the languages whose dictionaries LoadVoice
// loads: the language_id_map of a multilingual model, the
// defaultMultilingualLanguages of one without a map, and for an openjtalk
// model its map plus Japanese. A single-language openjtalk config has no
// language_id_map (piper_train.preprocess does not write one), and a
// multi-language one may lack "ja"; both still need the OpenJTalk
// dictionary.
func dictionaryLanguages(config *VoiceConfig) map[string]int64 {
	if config.hasLanguageIDMap() && config.PhonemeType != PhonemeTypeOpenJTalk {
		return config.LanguageIDMap
	}
	if defaults := defaultMultilingualLanguages(config); defaults != nil {
		for code, id := range config.LanguageIDMap {
			defaults[code] = id
		}
		return defaults
	}
	langs := make(map[string]int64, len(config.LanguageIDMap)+1)
	for code, id := range config.LanguageIDMap {
		langs[code] = id
	}
	if lang := singleLanguageCode(config); lang != "" {
		if _, ok := langs[lang]; !ok {
			langs[lang] = 0
		}
	}
	return langs
}

// phonemizerForLanguage creates a single-language phonemizer for the given code.
func phonemizerForLanguage(lang string, dicts *dictData) (phonemize.Phonemizer, error) {
	switch lang {
	case "ja":
		if phonemize.NewOpenJTalkEngine == nil {
			return nil, fmt.Errorf("japanese G2P requires build tag 'openjtalk' (CGO + libopenjtalk)")
		}
		var dictPath string
		if dicts != nil {
			dictPath = dicts.openjtalkDictDir
		}
		if dictPath == "" {
			return nil, fmt.Errorf("OpenJTalk dictionary not found; set OPENJTALK_DICTIONARY_PATH or place dictionary next to model")
		}
		engine, err := phonemize.NewOpenJTalkEngine(dictPath)
		if err != nil {
			return nil, fmt.Errorf("failed to create OpenJTalk engine: %w", err)
		}
		return phonemize.NewJapanesePhonemizer(engine), nil
	case "en":
		var cmuDict map[string][]string
		if dicts != nil {
			cmuDict = dicts.cmuDict
		}
		if cmuDict == nil {
			slog.Warn("English phonemizer created without CMU dictionary; all words will use letter-by-letter fallback")
		}
		return phonemize.NewEnglishPhonemizer(cmuDict), nil
	case "zh":
		var single map[rune]string
		var phrase map[string]string
		if dicts != nil {
			single = dicts.pinyinSingle
			phrase = dicts.pinyinPhrase
		}
		if single == nil && phrase == nil {
			slog.Warn("Chinese phonemizer created without pinyin dictionaries; hanzi phonemization may be degraded")
		}
		return phonemize.NewChinesePhonemizer(single, phrase), nil
	case "es":
		return phonemize.NewSpanishPhonemizer(), nil
	case "fr":
		return phonemize.NewFrenchPhonemizer(), nil
	case "pt", "pt-BR", "pt-br":
		return phonemize.NewPortuguesePhonemizer(), nil
	case "pt-PT", "pt-pt":
		return phonemize.NewEuropeanPortuguesePhonemizer(), nil
	case "ko":
		return phonemize.NewKoreanPhonemizer(), nil
	case "sv":
		return phonemize.NewSwedishPhonemizer(), nil
	default:
		return nil, fmt.Errorf("unsupported language %q", lang)
	}
}

// languagePhonemizer is implemented by phonemizers that can read Latin-script
// text as a given language (phonemize.MultilingualPhonemizer).
type languagePhonemizer interface {
	PhonemizeWithLanguage(text, language string) (*phonemize.PhonemizeResult, error)
}

// phonemizeText phonemizes text, reading Latin-script text as language when
// one is given (WithLanguage / --language). es / fr / pt / sv cannot be told
// apart from English by script, so without this a multilingual model reads
// them as its default Latin language. Python's training data is phonemized
// with the utterance language as that default.
//
// language is a language_id_map key: the Portuguese dialect codes are read
// as "pt" here, their dialect is chosen by Voice.phonemizerFor.
func phonemizeText(p phonemize.Phonemizer, text, language string) (*phonemize.PhonemizeResult, error) {
	if lp, ok := p.(languagePhonemizer); ok && language != "" {
		return lp.PhonemizeWithLanguage(text, languageMapKey(language))
	}
	return p.PhonemizeWithProsody(text)
}

// phonemizerFor returns the phonemizer that reads language: the Portuguese
// dialect phonemizer the code names (pt / pt-BR / pt-br or pt-PT / pt-pt) on
// a model that reads Portuguese, the one with Swedish for "sv" on a
// "multilingual" model without a language_id_map
// (createDefaultMultilingualPhonemizers), the Voice's phonemizer otherwise.
func (v *Voice) phonemizerFor(language string) phonemize.Phonemizer {
	if p := v.ptDialects[ptDialectOf(language)]; p != nil {
		return p
	}
	if language == codeSwedish {
		if p := v.ptDialects[codeSwedish]; p != nil {
			return p
		}
	}
	return v.phonemizer
}

// warnNoLanguageMap warns, once per Voice, that a language code was given to
// a model without a language_id_map: no language ID is sent and synthesis
// goes on.
func (v *Voice) warnNoLanguageMap(language string) {
	v.noLanguageMapWarn.Do(func() {
		v.languageLogger().Warn("model has no language_id_map; the language code is not sent as a language ID",
			"language", language)
	})
}

// languageLogger is the logger of the language code warnings: the Voice's
// logger, so a logger that drops warnings (the CLI's --quiet) drops them, and
// the slog default for a Voice built without one.
func (v *Voice) languageLogger() *slog.Logger {
	if v.logger != nil {
		return v.logger
	}
	return slog.Default()
}

// hasInlinePhonemes reports whether segments hold a [[ phonemes ]] block.
func hasInlinePhonemes(segments []phonemize.TextSegment) bool {
	for _, s := range segments {
		if s.IsPhoneme {
			return true
		}
	}
	return false
}

// inlineLayout is the ID layout text and [[ phonemes ]] input is framed in:
// an OpenJTalk model takes the training layout BOS, id..., EOS with no PAD
// (Issue #1068) whatever num_languages says, as Python
// PiperVoice.phonemes_to_ids decides by phoneme_type alone; others take the
// PostProcessIDs layout.
func (v *Voice) inlineLayout() inlineLayout {
	if v.config.PhonemeType == PhonemeTypeOpenJTalk {
		return inlineLayoutOpenJTalk
	}
	return inlineLayoutPadded
}

// openJTalkPhonemeIDs converts the Japanese G2P result of an OpenJTalk
// model to the training layout BOS, id..., EOS with no PAD, as Python
// PiperVoice.phonemes_to_ids does (Issue #1068). A leading "^" is
// the frame's BOS. The utterance ends with its last token when that is a
// sentence end marker ("$", "?", "?!", "?.", "?~") the map has; otherwise
// "$" is added. A token missing from the map is dropped. The returned
// prosody has one entry per returned ID.
//
// Kept in this package (not phonemize) so that GOWORK=off builds against the
// released phonemize module still compile.
func openJTalkPhonemeIDs(result *phonemize.PhonemizeResult, phonemeIDMap map[string][]int64) ([]int64, []*phonemize.ProsodyInfo) {
	tokens, tokProsody := result.Tokens, result.Prosody
	if len(tokProsody) != len(tokens) {
		tokProsody = nil
	}
	if len(tokens) > 0 && tokens[0] == "^" {
		tokens = tokens[1:]
		if tokProsody != nil {
			tokProsody = tokProsody[1:]
		}
	}

	bosIDs := phonemeIDMap["^"]
	ids := make([]int64, 0, len(bosIDs)+len(tokens)+1)
	prosody := make([]*phonemize.ProsodyInfo, 0, cap(ids))
	for _, id := range bosIDs {
		ids = append(ids, id)
		prosody = append(prosody, nil)
	}
	for i, tok := range tokens {
		v, ok := phonemeIDMap[phonemize.RegisterToken(tok)]
		if !ok {
			slog.Warn("unknown phoneme token, skipping", "token", tok)
			continue
		}
		var p *phonemize.ProsodyInfo
		if tokProsody != nil {
			p = tokProsody[i]
		}
		for _, id := range v {
			ids = append(ids, id)
			prosody = append(prosody, p)
		}
	}

	endsWithEOS := false
	if n := len(tokens); n > 0 {
		last := eosMapKey(tokens[n-1])
		for _, tok := range inlineEOSTokens {
			if last == eosMapKey(tok) {
				_, endsWithEOS = phonemeIDMap[last]
				break
			}
		}
	}
	if !endsWithEOS {
		for _, id := range phonemeIDMap["$"] {
			ids = append(ids, id)
			prosody = append(prosody, nil)
		}
	}
	return ids, prosody
}

// paddedPhonemeIDs converts a G2P result to the PostProcessIDs layout
// BOS, PAD, (id, PAD)..., EOS with one prosody entry per ID. A token with
// several IDs gives its prosody to each of them and a token missing from
// the map is dropped with its prosody, as
// piper_train.tools.prepare_multilingual_dataset wrote the training data
// (tests/fixtures/g2p/text_prosody_cases.json). phonemize.TokensToIDs gives
// the IDs only: passing result.Prosody beside them shifted every row after
// such a token.
//
// Kept in this package (not phonemize) so that GOWORK=off builds against the
// released phonemize module get the same rows.
func paddedPhonemeIDs(result *phonemize.PhonemizeResult, phonemeIDMap map[string][]int64) ([]int64, []*phonemize.ProsodyInfo) {
	ids := make([]int64, 0, len(result.Tokens))
	prosody := make([]*phonemize.ProsodyInfo, 0, len(result.Tokens))
	for i, tok := range result.Tokens {
		mapped := phonemize.RegisterToken(tok)
		idList, ok := phonemeIDMap[mapped]
		if !ok {
			slog.Warn("unknown phoneme token, skipping", "token", tok, "mapped", mapped)
			continue
		}
		var p *phonemize.ProsodyInfo
		if i < len(result.Prosody) {
			p = result.Prosody[i]
		}
		for _, id := range idList {
			ids = append(ids, id)
			prosody = append(prosody, p)
		}
	}
	return phonemize.PostProcessIDs(ids, prosody, phonemeIDMap, result.EOSToken)
}

// prepareSynthesisRequest converts text into a SynthesisRequest ready for
// engine.Synthesize. Carries no state, performs no inference, and is safe to
// invoke concurrently from multiple goroutines as long as the underlying
// phonemizer is — which the bundled phonemizers all are (Japanese guards its
// CGO MeCab handle with a mutex; the others are pure Go with no shared
// mutable state).
//
// The second return value (`needsBreakPad`) is the Strategy C detection bit
// for text alone. Synthesize and SynthesizeStream pass one sentence at a
// time and decide Strategy C once on the whole input instead (Issue #1421,
// #1503), so they ignore it.
func (v *Voice) prepareSynthesisRequest(text string, so SynthesisOptions) (*SynthesisRequest, bool, error) {
	if v.phonemizer == nil {
		return nil, false, fmt.Errorf("piperplus: phonemizer not configured; use SynthesizeFromIDs for direct phoneme input")
	}
	// Resolve the language ID before phonemizing: a code the model does not
	// take is an error (Issue #1019), and so is, on a model without a
	// language_id_map, a code no phonemizer reads
	// (docs/spec/cli-flag-contract.toml [language_resolution]
	// no_map_unknown_text_code); the five Portuguese codes take the ID of
	// "pt" (docs/spec/pt-dialect-contract.toml [language_codes]).
	// A numeric language id (WithLanguageID) is checked first and, with a
	// map, picks the code the text is read in (jsonl_text_line).
	so, idOption, err := v.applyLanguageIDOption(so)
	if err != nil {
		return nil, false, err
	}
	languageID, hasLanguageID, err := v.config.ResolveTextLanguageID(so.Language)
	if err != nil {
		return nil, false, err
	}
	if idOption != nil {
		languageID = *idOption
	} else if so.Language != "" && !hasLanguageID {
		v.warnNoLanguageMap(so.Language)
	}
	ph := v.phonemizerFor(so.Language)

	// Before the custom dictionary and the short-text check
	// (docs/spec/input-sanitize-contract.toml).
	text = phonemize.StripControlChars(text)
	if text == "" {
		return nil, false, ErrEmptyText
	}

	// Apply custom dictionary text substitution before phonemization.
	if v.textDict != nil {
		text = v.textDict.ApplyToText(text)
	}

	var phonemeIDs []int64
	var prosody []*phonemize.ProsodyInfo
	if segments := phonemize.ParseInlinePhonemes(text); hasInlinePhonemes(segments) {
		// [[ phonemes ]] in the text (Issue #1087): one utterance, framed
		// once in the model's layout.
		phonemeIDs, prosody, err = assembleInlinePhonemeIDs(segments,
			func(s string) (*phonemize.PhonemizeResult, error) {
				return phonemizeText(ph, s, so.Language)
			},
			v.config.PhonemeIDMap, v.inlineLayout())
		if err != nil {
			return nil, false, fmt.Errorf("piperplus: phonemization failed: %w", err)
		}
	} else {
		result, err := phonemizeText(ph, text, so.Language)
		if err != nil {
			return nil, false, fmt.Errorf("piperplus: phonemization failed: %w", err)
		}
		if v.inlineLayout() == inlineLayoutOpenJTalk {
			// The Japanese G2P returns "^" ... EOS itself; PostProcessIDs would
			// frame it a second time and add PAD the model was not trained with.
			phonemeIDs, prosody = openJTalkPhonemeIDs(result, v.config.PhonemeIDMap)
		} else {
			// Multilingual and other single-language models.
			phonemeIDs, prosody = paddedPhonemeIDs(result, v.config.PhonemeIDMap)
		}
	}

	if len(phonemeIDs) == 0 {
		return nil, false, ErrEmptyPhonemeIDs
	}

	var prosodyFeatures [][3]int64
	if len(prosody) > 0 {
		prosodyFeatures = make([][3]int64, len(prosody))
		for i, p := range prosody {
			if p != nil {
				prosodyFeatures[i] = [3]int64{int64(p.A1), int64(p.A2), int64(p.A3)}
			}
		}
	}

	// When language is not specified but the model is multilingual, default to the
	// phonemizer's primary language so the language ID matches the phonemized output.
	// TODO: support per-segment language detection for mixed-language text.
	if so.Language == "" && idOption == nil && v.config.IsMultilingual() {
		defaultLang := v.phonemizer.LanguageCode()
		if lid, ok := v.config.LanguageIDMap[defaultLang]; ok {
			languageID = lid
		}
		v.languageLogger().Warn("multilingual model but no language specified; using phonemizer default",
			"default_language", defaultLang, "language_id", languageID)
	}

	// --- Strategy C: detect short text and mark for silence padding ---
	_, needsBreakPad := wrapShortTextWithBreaks(text)

	req := &SynthesisRequest{
		PhonemeIDs:       phonemeIDs,
		SpeakerID:        so.SpeakerID,
		LanguageID:       languageID,
		NoiseScale:       so.NoiseScale,
		LengthScale:      so.LengthScale,
		NoiseW:           so.NoiseW,
		ProsodyFeatures:  prosodyFeatures,
		PhonemeSilence:   so.PhonemeSilence,
		SpeakerEmbedding: so.SpeakerEmbedding,
	}
	return req, needsBreakPad, nil
}

// applyShortTextPadding rewrites the synthesis result in-place to add the
// Strategy C silence padding mandated by the short-text contract. No-op
// when needsBreakPad is false or the audio buffer is empty.
func applyShortTextPadding(result *SynthesisResult, needsBreakPad bool) {
	if !needsBreakPad || result == nil || len(result.Audio) == 0 {
		return
	}
	result.Audio = prependSilence(result.Audio, result.SampleRate, silencePadMs)
	result.Audio = appendSilence(result.Audio, result.SampleRate, silencePadMs)
	if result.SampleRate > 0 {
		result.Duration = time.Duration(int64(len(result.Audio)) * int64(time.Second) / int64(result.SampleRate))
	}
}

// Synthesize converts text to speech using the configured phonemizer.
// This is the high-level API that phonemizes text then runs inference.
//
// Plain text is read one sentence at a time, as the canonical Python
// PiperVoice.synthesize does (docs/spec/streaming-api-contract.toml
// [non_streaming], Issue #1503): the text is split with SplitSentences, each
// sentence is phonemized and inferred once, in order, and the returned audio
// is, for every sentence, the sentence's audio (its own Strategy A / B and
// trims) followed by trunc(SentenceSilence * sample_rate) zero samples, the
// last sentence included (default 0.2 s; 0 joins the sentences as they are,
// with no crossfade). Strategy C of docs/spec/short-text-contract.toml is
// decided once on the whole input and, when it applies, puts its silence
// before and after the audio of every sentence, before the sentence
// silence. A text with no sentence (empty or blank) is ErrEmptyText.
// SynthesisResult.Sentences places each sentence's durations and phoneme IDs
// in the audio for phoneme timing; with several sentences the top-level
// Durations / PhonemeIDs are nil.
//
// SSML input (ssml.IsSSML) follows the Python runtime's
// PiperVoice._synthesize_ssml_segments (docs/spec/ssml-contract.toml
// [synthesis]): each segment is synthesized at LengthScale * its prosody rate
// with no short-text padding, a <break> is round_half_even(sample_rate * ms
// / 1000) samples of silence, and when anything was produced the document
// ends with round_half_even(SentenceSilence * sample_rate) samples of
// silence. An SSML input over ssml.MaxInputCodePoints code points is an error
// wrapping ssml.ErrInputTooLarge.
//
// The scales (after the config.Inference defaults are filled in) are checked
// with [SynthesisOptions.Validate] before any work; an out-of-range value
// returns an error starting with "piper-plus: scales: ".
func (v *Voice) Synthesize(ctx context.Context, text string, opts ...SynthesisOption) (*SynthesisResult, error) {
	if v.closed.Load() {
		return nil, ErrModelClosed
	}

	// Explicit options > config.json "inference" > fallback (#1071).
	so := ResolveSynthesisOptions(v.config, opts...)
	// The caller's scales are checked once here; the SSML segments below
	// scale length_scale by the prosody rate and are not checked again.
	if err := so.Validate(); err != nil {
		return nil, err
	}
	if err := v.checkModelInput(so); err != nil {
		return nil, err
	}
	return v.synthesizeResolved(ctx, text, so)
}

// checkModelInput returns, before any G2P or inference, the errors of the
// caller's input and of the model that every request of this synthesis
// would hit, the input's first: a speaker id outside the model's speakers
// (*JSONLIDError, "piper-plus: speaker_id: out-of-range"), a language code
// the language_id_map lacks, or no phonemizer reads on a model without a map
// (*LanguageCodeError), a caller embedding of the
// wrong width (*SpeakerEmbeddingError), then a model without a float32
// "output" output (*OutputMissingError / *OutputDtypeError). The engine
// checks the embedding and the output again for each request.
func (v *Voice) checkModelInput(so SynthesisOptions) error {
	if err := checkSpeakerID(v.config, so.SpeakerID); err != nil {
		return err
	}
	if v.config != nil {
		so, _, err := v.applyLanguageIDOption(so)
		if err != nil {
			return err
		}
		if _, _, err := v.config.ResolveTextLanguageID(so.Language); err != nil {
			return err
		}
	}
	if v.engine == nil || v.engine.session == nil {
		// No model to check (closed, or a G2P-only Voice): the engine
		// reports ErrModelClosed when a request reaches it.
		return nil
	}
	if err := v.engine.checkSpeakerEmbeddingDim(so.SpeakerEmbedding); err != nil {
		return err
	}
	return v.engine.checkAudioOutput()
}

// synthesizeResolved is Synthesize after the options are resolved and
// validated.
func (v *Voice) synthesizeResolved(ctx context.Context, text string, so SynthesisOptions) (*SynthesisResult, error) {
	// Before SSML detection (docs/spec/input-sanitize-contract.toml).
	text = phonemize.StripControlChars(text)
	if ssml.IsSSML(text) {
		return v.synthesizeSSMLText(ctx, text, so, (*Voice).synthesizeRequest)
	}

	return v.synthesizeSentences(ctx, text, so)
}

// synthesizeSentences is the plain-text path of Synthesize: one inference
// per sentence of SplitSentences, joined by the [non_streaming] rule of
// docs/spec/streaming-api-contract.toml (see Synthesize). text has its
// control characters removed already.
//
// G2P for every sentence runs in parallel up front, as in SynthesizeStream
// (Phase 1 of issue #383); inference runs serially in input order.
func (v *Voice) synthesizeSentences(ctx context.Context, text string, so SynthesisOptions) (*SynthesisResult, error) {
	if v.phonemizer == nil {
		return nil, fmt.Errorf("piperplus: phonemizer not configured; use SynthesizeFromIDs for direct phoneme input")
	}
	sentences := SplitSentences(text)
	if len(sentences) == 0 {
		return nil, ErrEmptyText
	}

	// Strategy C: one decision for the whole input, applied to every
	// sentence, as SynthesizeStream and Python synthesize_stream_raw do.
	needsBreakPad := v.needsShortTextBreakPad(text)

	reqs, err := parallelism.Map(ctx, sentences, parallelism.Resolve(len(sentences)),
		func(sentence string) (*SynthesisRequest, error) {
			req, _, err := v.prepareSynthesisRequest(sentence, so)
			return req, err
		})
	if err != nil {
		return nil, err
	}

	out := &SynthesisResult{Sentences: make([]SentenceSpan, 0, len(reqs))}
	for i, req := range reqs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		part, err := v.synthesizeRequest(ctx, req)
		if err != nil {
			return nil, err
		}
		if i == 0 {
			out.SampleRate = part.SampleRate
		} else if part.SampleRate != out.SampleRate {
			return nil, fmt.Errorf("piperplus: sentence %d sample rate %d differs from %d", i, part.SampleRate, out.SampleRate)
		}
		speech := len(part.Audio)
		lead := 0
		if needsBreakPad && speech > 0 {
			lead = part.SampleRate * silencePadMs / 1000
		}
		applyShortTextPadding(part, needsBreakPad)

		out.Sentences = append(out.Sentences, SentenceSpan{
			Offset:           len(out.Audio) + lead,
			Length:           speech,
			Durations:        part.Durations,
			PhonemeIDs:       part.PhonemeIDs,
			FrontTrimSamples: part.FrontTrimSamples,
		})
		out.Audio = append(out.Audio, part.Audio...)
		// trunc(sentence_silence * sample_rate), after every sentence.
		if n := int(so.SentenceSilence * float64(part.SampleRate)); n > 0 {
			out.Audio = append(out.Audio, make([]int16, n)...)
		}
		out.InferTime += part.InferTime
	}
	if len(out.Sentences) == 1 {
		// One inference: its alignment stays at the top level as before.
		out.Durations = out.Sentences[0].Durations
		out.PhonemeIDs = out.Sentences[0].PhonemeIDs
		out.FrontTrimSamples = out.Sentences[0].FrontTrimSamples
	}
	if out.SampleRate > 0 {
		out.Duration = time.Duration(int64(len(out.Audio)) * int64(time.Second) / int64(out.SampleRate))
	}
	return out, nil
}

// synthesizeSSMLText is the SSML path of both Synthesize and
// SynthesizeStream (one chunk), so the two read SSML the same way: the input
// size limit, the parser, the per-segment LengthScale * prosody rate, the
// breaks and the closing sentence silence. infer runs one segment's
// inference: Synthesize passes (*Voice).synthesizeRequest and
// SynthesizeStream passes streamSentenceSynthesize, which tests swap to count
// inferences.
//
// Each segment is phonemized directly, not passed to Synthesize again, so a
// segment whose text starts with "<speak" (escaped markup) is not parsed as
// SSML a second time, and it gets no Strategy C padding
// (short_text_padding_per_segment = false in docs/spec/ssml-contract.toml).
func (v *Voice) synthesizeSSMLText(
	ctx context.Context,
	text string,
	so SynthesisOptions,
	infer func(*Voice, context.Context, *SynthesisRequest) (*SynthesisResult, error),
) (*SynthesisResult, error) {
	// A code the model does not take is an error before any segment, also
	// for a document with no text to read (Issue #1019 / #1399), as on the
	// plain-text path. Each segment resolves the code again in
	// prepareSynthesisRequest, so the pt dialect codes read every segment in
	// their dialect.
	if idSo, _, err := v.applyLanguageIDOption(so); err != nil {
		return nil, err
	} else if _, _, err := v.config.ResolveTextLanguageID(idSo.Language); err != nil {
		return nil, err
	}
	return synthesizeSSML(ctx, text, v.config.Audio.SampleRate, so.SentenceSilence, func(part string, rate float32) (*SynthesisResult, error) {
		segmentSo := so
		segmentSo.LengthScale = so.LengthScale * rate
		req, _, err := v.prepareSynthesisRequest(part, segmentSo)
		if err != nil {
			return nil, err
		}
		return infer(v, ctx, req)
	})
}

// synthesizeSSML renders an SSML document as one result
// (docs/spec/ssml-contract.toml [synthesis]). synthesize renders the text of
// one segment at the given prosody rate. Segments are synthesized separately
// so markup never reaches G2P. A joined result has no single model duration
// tensor; it must not report fabricated phoneme alignment for the inserted
// breaks.
func synthesizeSSML(ctx context.Context, text string, sampleRate int, sentenceSilence float64, synthesize func(string, float32) (*SynthesisResult, error)) (*SynthesisResult, error) {
	// The checking form: an SSML input over ssml.MaxInputCodePoints code
	// points is an error (docs/spec/ssml-contract.toml [size_limit], #1080).
	segments, err := ssml.ParseChecked(text)
	if err != nil {
		return nil, fmt.Errorf("piperplus: %w", err)
	}
	result := &SynthesisResult{SampleRate: sampleRate}
	produced := false // any speech or break, as Python's output_parts
	for _, segment := range segments {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if segment.Text != "" {
			part, err := synthesize(segment.Text, segment.Rate)
			if err != nil {
				return nil, err
			}
			if part.SampleRate != sampleRate {
				return nil, fmt.Errorf("SSML segment sample rate mismatch")
			}
			result.Audio = append(result.Audio, part.Audio...)
			result.InferTime += part.InferTime
			produced = true
		}
		if segment.BreakMs > 0 {
			// round(sample_rate * ms / 1000) with round half to even, as
			// the Python runtime (Python's round), C# and WASM do.
			breakSamples := int(math.RoundToEven(float64(sampleRate) * float64(segment.BreakMs) / 1000))
			result.Audio = append(result.Audio, make([]int16, breakSamples)...)
			produced = true
		}
	}
	// The document ends with sentence silence once, added here (the library)
	// and not by the CLI.
	if sentenceSilence > 0 && produced {
		n := int(math.RoundToEven(sentenceSilence * float64(sampleRate)))
		result.Audio = append(result.Audio, make([]int16, n)...)
	}
	result.Duration = time.Duration(float64(len(result.Audio)) / float64(sampleRate) * float64(time.Second))
	return result, nil
}
