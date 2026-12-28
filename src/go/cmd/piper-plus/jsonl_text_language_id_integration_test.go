//go:build integration

package main

// A JSONL text line's "language_id" (docs/spec/cli-flag-contract.toml
// [language_resolution] jsonl_text_line), through every CLI JSONL entry
// point (--batch, stdin --json-input, --streaming):
//
//   - the id is checked against the language set (the map's values, else
//     0..N-1 when num_languages N > 1): outside it, one
//     "piper-plus: language_id: out-of-range" line, exit 1, no audio, no
//     inference;
//   - inside it, the id is fed as lid and, with a map, the text is read in
//     the map's code for the id;
//   - with "language" too, "language_id" wins for the lid and the G2P;
//   - without a map and num_languages <= 1, one warning and no id (lid 0),
//     as for a phoneme_ids line;
//   - a line with neither follows --language.
//
// Before B-3 the Go CLI dropped a text line's "language_id" (lid 0, the
// run's G2P). The rule is the canonical's resolve_jsonl_language_ids /
// apply_jsonl_languages (piper_train.infer_onnx) for the id; the audio
// comparisons pin the G2P (the scales are 0, so the same phonemes and lid
// give the same bytes).

import (
	"bytes"
	"encoding/json"
	"os"
	"testing"
)

// runTextLine runs one JSONL line through entry with deterministic scales
// and returns the result and the audio it wrote (nil when none).
func runTextLine(t *testing.T, model string, entry lidEntry, line string, flags ...string) (cliResult, []byte) {
	t.Helper()
	flags = append([]string{"--debug", "--noise-scale", "0", "--noise-w", "0"}, flags...)
	res, out := runLidEntry(t, model, entry, line, flags...)
	if out == "" {
		return res, res.stdout
	}
	data, err := os.ReadFile(out)
	if err != nil {
		return res, nil
	}
	return res, data
}

func TestCLI_JSONLTextLineLanguageID(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	t.Parallel()
	const text = "hola que tal"
	enEs := copyPatchedModel(t, "multilingual-prosody", map[string]json.RawMessage{
		"language_id_map": json.RawMessage(`{"en": 0, "es": 1}`),
	})
	sparse := copyPatchedModel(t, "multilingual-prosody", map[string]json.RawMessage{
		"language_id_map": json.RawMessage(`{"en": 0, "es": 2}`),
		"num_languages":   json.RawMessage("3"),
	})
	noMapTwo := copyPatchedModel(t, "lid-without-language-map", map[string]json.RawMessage{
		"num_languages": json.RawMessage("2"),
	})
	noMapOne := copyPatchedModel(t, "lid-without-language-map", map[string]json.RawMessage{
		"num_languages": json.RawMessage("null"),
	})

	for _, entry := range lidEntries {
		t.Run(entry.label, func(t *testing.T) {
			t.Parallel()
			ok := func(label, model, line string, wantLid float64, wantWarn int, flags ...string) []byte {
				t.Helper()
				res, audio := runTextLine(t, model, entry, line, flags...)
				if res.code != 0 {
					t.Fatalf("%s: exit %d:\n%s", label, res.code, res.stderr)
				}
				if len(audio) == 0 {
					t.Errorf("%s: no audio", label)
				}
				if got := synthesisLid(t, res.stderr); len(got) == 0 || got[0] != wantLid {
					t.Errorf("%s: lid fed %v, want [%v ...]:\n%s", label, got, wantLid, res.stderr)
				}
				if n := warnLines(res.stderr, "language_id"); n != wantWarn {
					t.Errorf("%s: got %d language_id warnings, want %d:\n%s", label, n, wantWarn, res.stderr)
				}
				return audio
			}
			fail := func(label, model, line string) {
				t.Helper()
				res, audio := runTextLine(t, model, entry, line)
				requireErrorLine(t, label, res, "piper-plus: language_id: out-of-range")
				if len(audio) != 0 {
					t.Errorf("%s: wrote %d bytes of audio", label, len(audio))
				}
				if feeds := feedRecords(t, res.stderr)["synthesis"]; len(feeds) != 0 {
					t.Errorf("%s: ran inference (%d feeds):\n%s", label, len(feeds), res.stderr)
				}
			}

			// With a map: the id is the lid and picks the map's code for
			// the G2P; the same audio as the line's "language" code.
			byCode := ok("map/code-es", enEs, `{"text":"`+text+`","language":"es"}`, 1, 0)
			byID := ok("map/id-1", enEs, `{"text":"`+text+`","language_id":1}`, 1, 0)
			if !bytes.Equal(byCode, byID) {
				t.Error(`map: {"language_id":1} wrote different audio from {"language":"es"} (the G2P is not the map's code for the id)`)
			}
			// "language_id" wins over "language" for the lid and the G2P.
			both := ok("map/code-en-id-1", enEs, `{"text":"`+text+`","language":"en","language_id":1}`, 1, 0)
			if !bytes.Equal(both, byCode) {
				t.Error(`map: {"language":"en","language_id":1} wrote different audio from {"language":"es"} (language_id must win for the G2P)`)
			}
			// It wins over --language too.
			overFlag := ok("map/flag-en-id-1", enEs, `{"text":"`+text+`","language_id":1}`, 1, 0, "--language", "en")
			if !bytes.Equal(overFlag, byCode) {
				t.Error(`map: --language en with {"language_id":1} wrote different audio from {"language":"es"}`)
			}
			// A line with neither follows --language.
			byFlag := ok("map/flag-es", enEs, `{"text":"`+text+`"}`, 1, 0, "--language", "es")
			if !bytes.Equal(byFlag, byCode) {
				t.Error(`map: --language es with a bare text line wrote different audio from {"language":"es"}`)
			}
			fail("map/id-5", enEs, `{"text":"`+text+`","language_id":5}`)
			fail("map/code-en-id-5", enEs, `{"text":"`+text+`","language":"en","language_id":5}`)
			// A sparse map takes its values only.
			fail("sparse/id-1", sparse, `{"text":"`+text+`","language_id":1}`)

			// No map, num_languages 2: 0..1 are fed with no warning.
			ok("no-map-two/id-1", noMapTwo, `{"text":"a bad cab","language_id":1}`, 1, 0)
			fail("no-map-two/id-5", noMapTwo, `{"text":"a bad cab","language_id":5}`)

			// No map, num_languages absent: one warning, no id (lid 0).
			ok("no-map/id-1", noMapOne, `{"text":"a bad cab","language_id":1}`, 0, 1)
		})
	}
}
