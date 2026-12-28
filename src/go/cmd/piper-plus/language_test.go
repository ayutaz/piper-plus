package main

// --language on the CLI (Issue #1019 / #1399): a code that is not in the
// model's language_id_map stops the CLI before synthesis with an error that
// names the code and the codes the model takes; a model without a
// language_id_map takes the code (the library warns once and goes on). The
// five Portuguese codes of docs/spec/pt-dialect-contract.toml take the ID of
// "pt".

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

func sixLangConfig() *piperplus.VoiceConfig {
	return &piperplus.VoiceConfig{
		NumLanguages:  6,
		LanguageIDMap: map[string]int64{"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5},
	}
}

func TestCheckLanguageFlag_PtCodesTakePtID(t *testing.T) {
	cfg := sixLangConfig()
	for _, code := range []string{"pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"} {
		if err := checkLanguageFlag(cfg, code); err != nil {
			t.Errorf("%q: %v", code, err)
		}
		id, ok, err := cfg.ResolveLanguageID(code)
		if err != nil || !ok || id != 5 {
			t.Errorf("ResolveLanguageID(%q) = %d, %v, %v; want 5, true, nil", code, id, ok, err)
		}
	}
}

func TestCheckLanguageFlag_NotInMap(t *testing.T) {
	cfg := sixLangConfig()
	for _, code := range []string{"de", "ko", "PT-pt", "pt_PT"} {
		err := checkLanguageFlag(cfg, code)
		if err == nil {
			t.Errorf("%q: no error", code)
			continue
		}
		if !errors.Is(err, piperplus.ErrUnsupportedLang) {
			t.Errorf("%q: %v is not ErrUnsupportedLang", code, err)
		}
		msg := err.Error()
		for _, part := range []string{`"` + code + `"`, "ja", "en", "zh", "es", "fr", "pt", "pt-PT"} {
			if !strings.Contains(msg, part) {
				t.Errorf("%q: error %q does not name %q", code, msg, part)
			}
		}
	}
}

func TestCheckLanguageFlag_NoMapGoesOn(t *testing.T) {
	cfg := &piperplus.VoiceConfig{NumLanguages: 1, Language: &piperplus.LanguageConfig{Code: "ja"}}
	for _, code := range []string{"", "ja", "en", "sv", "pt-PT"} {
		if err := checkLanguageFlag(cfg, code); err != nil {
			t.Errorf("%q: %v", code, err)
		}
		if _, ok, err := cfg.ResolveLanguageID(code); ok || err != nil {
			t.Errorf("ResolveLanguageID(%q) = _, %v, %v; want no ID and no error", code, ok, err)
		}
	}
}

// TestCheckLanguageFlag_NoMapUnknownCode: without a language_id_map (an
// empty map is none), a --language code that no phonemizer of the Go
// runtime reads stops the CLI before inference with one
// "piper-plus: language_id: unknown-language-code" line
// (docs/spec/cli-flag-contract.toml [language_resolution]
// no_map_unknown_text_code). Before B-3 it warned and went on.
func TestCheckLanguageFlag_NoMapUnknownCode(t *testing.T) {
	for name, cfg := range map[string]*piperplus.VoiceConfig{
		"no-map":           {NumLanguages: 1, Language: &piperplus.LanguageConfig{Code: "ja"}},
		"no-map-two":       {NumLanguages: 2},
		"empty-map":        {NumLanguages: 1, LanguageIDMap: map[string]int64{}},
		"openjtalk-no-map": {NumLanguages: 1, PhonemeType: piperplus.PhonemeTypeOpenJTalk},
	} {
		for _, code := range []string{"xx", "de", "ja-en", "PT-pt"} {
			err := checkLanguageFlag(cfg, code)
			if !errors.Is(err, piperplus.ErrUnsupportedLang) {
				t.Errorf("%s: %q: got %v, want ErrUnsupportedLang", name, code, err)
				continue
			}
			line := formatCLIError(err)
			if !strings.HasPrefix(line, "piper-plus: language_id: unknown-language-code (") ||
				!strings.Contains(line, `"`+code+`"`) || strings.Contains(line, "\n") {
				t.Errorf("%s: %q: line %q, want one unknown-language-code line naming the code", name, code, line)
			}
		}
	}
}

func TestCheckLanguageFlag_NoCodeOnMultilingual(t *testing.T) {
	if err := checkLanguageFlag(sixLangConfig(), ""); err != nil {
		t.Errorf("no --language: %v", err)
	}
}

// TestCLILogger_QuietDropsWarnings: --quiet hides the library's warnings
// (the warning for --language on a model without a language_id_map is a
// slog warning of the CLI logger, see Voice.warnNoLanguageMap); without
// --quiet they are written to the command's stderr.
func TestCLILogger_QuietDropsWarnings(t *testing.T) {
	saved := quiet
	t.Cleanup(func() { quiet = saved })

	var buf bytes.Buffer
	quiet = false
	newCLILogger(&buf).Warn("model has no language_id_map", "language", "de")
	if !strings.Contains(buf.String(), "level=WARN") {
		t.Errorf("without --quiet the warning is not written:\n%s", buf.String())
	}

	buf.Reset()
	quiet = true
	newCLILogger(&buf).Warn("model has no language_id_map", "language", "de")
	if buf.Len() != 0 {
		t.Errorf("--quiet wrote the warning:\n%s", buf.String())
	}
}

// TestRootCmd_QuietStillPrintsErrors: --quiet hides warnings, not errors; the
// command fails and main prints the error as one "piper-plus: " line
// (formatCLIError; cobra's own printing is off). The child-process tests
// (cli_process_integration_test.go, language_integration_test.go) check the
// printed line.
func TestRootCmd_QuietStillPrintsErrors(t *testing.T) {
	var stderr bytes.Buffer
	rootCmd.SetArgs([]string{"--quiet", "--phoneme-silence", "a:0.1", "--output-timing", "timing.json"})
	rootCmd.SetErr(&stderr)
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		rootCmd.SetErr(nil)
		phonemeSilence = nil
		timingOutput = ""
		quiet = false
	})

	err := rootCmd.Execute()
	if err == nil {
		t.Fatal("no error")
	}
	line := formatCLIError(err)
	if !strings.HasPrefix(line, "piper-plus: ") || !strings.Contains(line, "--phoneme-silence") {
		t.Errorf("--quiet error line = %q, want a piper-plus: line naming --phoneme-silence", line)
	}
}

// TestLanguageFlag_EmptyIsUnspecified: --language "" is no --language (the
// model's automatic detection), not an error and not a code.
func TestLanguageFlag_EmptyIsUnspecified(t *testing.T) {
	saved := language
	t.Cleanup(func() { language = saved })

	if err := rootCmd.Flags().Set("language", ""); err != nil {
		t.Fatal(err)
	}
	if language != "" {
		t.Fatalf("--language \"\" parsed as %q", language)
	}
	so := piperplus.SynthesisOptions{}
	for _, fn := range buildSynthOpts() {
		fn(&so)
	}
	if so.Language != "" {
		t.Errorf("--language \"\" sent language %q", so.Language)
	}
	for _, cfg := range []*piperplus.VoiceConfig{
		sixLangConfig(),
		{NumLanguages: 1, Language: &piperplus.LanguageConfig{Code: "es"}},
	} {
		if err := checkLanguageFlag(cfg, language); err != nil {
			t.Errorf("--language \"\": %v", err)
		}
	}
}

// TestJSONLLanguage_EmptyIsUnspecified: a JSONL line with "language": ""
// is a line without "language": it takes --language, and with no
// --language the model's automatic detection.
func TestJSONLLanguage_EmptyIsUnspecified(t *testing.T) {
	saved := language
	t.Cleanup(func() { language = saved })

	for _, flag := range []string{"", "en", "pt-PT"} {
		language = flag
		for _, line := range []string{`{"text":"hola","language":""}`, `{"text":"hola"}`} {
			input, err := parseJSONLInput(line)
			if err != nil {
				t.Fatalf("%s: %v", line, err)
			}
			so := piperplus.SynthesisOptions{}
			for _, fn := range buildSynthOptsFromJSONL(input) {
				fn(&so)
			}
			if so.Language != flag {
				t.Errorf("--language %q, line %s: language %q, want %q", flag, line, so.Language, flag)
			}
		}
	}
}

// TestCheckLanguageFlag_CombinedCodes: the Go CLI takes one language code,
// not a combination such as "ja-en". A combination is one code that is not in
// the map, so it is an error (rule 9 of the language code contract: any part
// not in the map is an error) even when every part is in the map. A dialect
// code is one language ("pt-PT").
func TestCheckLanguageFlag_CombinedCodes(t *testing.T) {
	cfg := sixLangConfig()
	for _, code := range []string{"ja-en", "ja-de", "ja-pt-PT", "en-pt-BR", "ja-en-zh-es-fr-pt"} {
		err := checkLanguageFlag(cfg, code)
		if !errors.Is(err, piperplus.ErrUnsupportedLang) {
			t.Errorf("%q: got %v, want ErrUnsupportedLang", code, err)
			continue
		}
		if !strings.Contains(err.Error(), `"`+code+`"`) {
			t.Errorf("%q: error %q does not name the code", code, err)
		}
	}
}

// fakeLanguageIDRequester is a jsonlRequester over a config: it checks the
// language_id with VoiceConfig.CheckLanguageID as Voice.ResolveInputLanguageID
// does, without the warning.
type fakeLanguageIDRequester struct{ cfg *piperplus.VoiceConfig }

func (f fakeLanguageIDRequester) Config() *piperplus.VoiceConfig { return f.cfg }

func (f fakeLanguageIDRequester) ResolveInputLanguageID(id int64) (int64, error) {
	send, err := f.cfg.CheckLanguageID(id)
	if err != nil || !send {
		return 0, err
	}
	return id, nil
}

func (f fakeLanguageIDRequester) ResolveInputLanguageCode(code string) (int64, error) {
	id, _, err := f.cfg.ResolveLanguageID(code)
	return id, err
}

// TestBuildJSONLRequest_LanguageID: a phoneme_ids JSONL entry's language_id
// goes through the language rules (docs/spec/cli-flag-contract.toml
// [language_resolution]) before it reaches SynthesizeFromIDs.
func TestBuildJSONLRequest_LanguageID(t *testing.T) {
	two := &piperplus.VoiceConfig{NumLanguages: 2, LanguageIDMap: map[string]int64{"ja": 0, "en": 1}}
	noMap := &piperplus.VoiceConfig{NumLanguages: 1}
	noMapTwo := &piperplus.VoiceConfig{NumLanguages: 2}
	id := func(v int64) *int64 { return &v }
	for _, tc := range []struct {
		name    string
		cfg     *piperplus.VoiceConfig
		lid     *int64
		code    string
		want    int64
		wantErr string
	}{
		{"map/1", two, id(1), "", 1, ""},
		{"map/absent", two, nil, "", 0, ""},
		{"map/4", two, id(4), "", 0, "piper-plus: language_id: out-of-range"},
		{"no-map/1", noMap, id(1), "", 0, ""},
		{"no-map-two/1", noMapTwo, id(1), "", 1, ""},
		{"no-map-two/5", noMapTwo, id(5), "", 0, "piper-plus: language_id: out-of-range"},
		// A line's "language" is read like --language; "language_id" wins.
		{"map/code-en", two, nil, "en", 1, ""},
		{"map/code-xx", two, nil, "xx", 0, "piper-plus: language_id: unknown-language-code"},
		{"map/code-ja-en", two, nil, "ja-en", 0, "piper-plus: language_id: unknown-language-code"},
		{"map/code-ja-id-1", two, id(1), "ja", 1, ""},
		{"no-map/code-xx", noMap, nil, "xx", 0, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := &jsonlInput{PhonemeIDs: []int64{1, 4, 2}, LanguageID: tc.lid, Language: tc.code}
			req, err := buildJSONLRequest(fakeLanguageIDRequester{tc.cfg}, in)
			if tc.wantErr != "" {
				if err == nil || !strings.HasPrefix(err.Error(), tc.wantErr) {
					t.Fatalf("error = %v, want %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if req.LanguageID != tc.want {
				t.Errorf("LanguageID = %d, want %d", req.LanguageID, tc.want)
			}
		})
	}
}
