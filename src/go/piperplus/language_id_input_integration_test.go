//go:build integration

package piperplus

// The library side of the language_id rules (docs/spec/cli-flag-contract.toml
// [language_resolution]) with the two fixture models that declare lid:
//
//   - the JSONL entry (ParseJSONLLine -> ToSynthesisRequest ->
//     ResolveInputLanguageID -> SynthesizeFromIDs): language_id 1 on the
//     model without a language_id_map warns once and feeds lid 0;
//     language_id 4 on the {ja: 0, en: 1} model is an out-of-range error
//     before inference; language_id 1 on that model feeds lid 1.
//   - the engine layer: SynthesizeFromIDs feeds the request's LanguageID as
//     it is (lid 4 reaches the session, which then fails), see #1471.
//
// The models are copied to a temporary directory so the ORT cache is not
// written next to the fixtures.

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func loadCopiedOnnxIOKindVoice(t *testing.T, name string) (*Voice, *lockedBuffer, *feedCapture) {
	t.Helper()
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	root := e2eRepoRoot(t)
	dir := t.TempDir()
	for _, ext := range []string{".onnx", ".onnx.json"} {
		data, err := os.ReadFile(filepath.Join(root, "tests", "fixtures", "onnx_io_kinds", name+ext))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name+ext), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	buf := &lockedBuffer{}
	logger := slog.New(slog.NewTextHandler(buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	v, err := LoadVoice(context.Background(), filepath.Join(dir, name+".onnx"), WithLogger(logger))
	if err != nil {
		t.Fatalf("LoadVoice(%s): %v", name, err)
	}
	t.Cleanup(func() { _ = v.Close() })
	return v, buf, captureFeeds(v)
}

// synthesizeJSONLLine runs a JSONL line through the library's JSONL entry.
func synthesizeJSONLLine(v *Voice, line string) error {
	in, err := ParseJSONLLine([]byte(line))
	if err != nil {
		return err
	}
	req := in.ToSynthesisRequest(ResolveSynthesisOptions(v.Config()))
	if in.LanguageID != nil {
		id, err := v.ResolveInputLanguageID(*in.LanguageID)
		if err != nil {
			return err
		}
		req.LanguageID = id
	}
	_, err = v.SynthesizeFromIDs(context.Background(), req)
	return err
}

func fedLid(feeds []capturedFeed) []float64 {
	var out []float64
	for _, f := range feeds {
		if f.run == "synthesis" {
			out = append(out, f.inputs["lid"].data...)
		}
	}
	return out
}

func TestLanguageIDInput_JSONLEntry(t *testing.T) {
	_, fx := loadOnnxIOKinds(t)
	raw, err := json.Marshal(fx.PhonemeIDs)
	if err != nil {
		t.Fatal(err)
	}
	ids := strings.Trim(string(raw), "[]")

	t.Run("A/no-map-language_id-1", func(t *testing.T) {
		v, logs, feeds := loadCopiedOnnxIOKindVoice(t, "lid-without-language-map")
		for i := 0; i < 2; i++ {
			if err := synthesizeJSONLLine(v, `{"phoneme_ids": [`+ids+`], "language_id": 1}`); err != nil {
				t.Fatal(err)
			}
		}
		if got := fedLid(feeds.take()); len(got) != 2 || got[0] != 0 || got[1] != 0 {
			t.Errorf("lid fed %v, want [0 0]", got)
		}
		if n := strings.Count(logs.String(), "language_id_map"); n != 1 {
			t.Errorf("got %d language_id_map warnings, want 1:\n%s", n, logs.String())
		}
	})
	t.Run("C/map-language_id-4", func(t *testing.T) {
		v, _, feeds := loadCopiedOnnxIOKindVoice(t, "multilingual-prosody")
		err := synthesizeJSONLLine(v, `{"phoneme_ids": [`+ids+`], "language_id": 4}`)
		var iderr *JSONLIDError
		if !errors.As(err, &iderr) || iderr.Code != JSONLIDErrOutOfRange {
			t.Fatalf("error = %v, want language_id out-of-range", err)
		}
		if got := feeds.take(); len(got) != 0 {
			t.Errorf("inference ran (%d feeds)", len(got))
		}
	})
	t.Run("D/map-language_id-1", func(t *testing.T) {
		v, _, feeds := loadCopiedOnnxIOKindVoice(t, "multilingual-prosody")
		if err := synthesizeJSONLLine(v, `{"phoneme_ids": [`+ids+`], "language_id": 1}`); err != nil {
			t.Fatal(err)
		}
		if got := fedLid(feeds.take()); len(got) != 1 || got[0] != 1 {
			t.Errorf("lid fed %v, want [1]", got)
		}
	})
}

// Row G: the engine layer does not clamp.
func TestLanguageIDInput_EngineDoesNotClamp(t *testing.T) {
	_, fx := loadOnnxIOKinds(t)
	v, _, feeds := loadCopiedOnnxIOKindVoice(t, "multilingual-prosody")
	req := NewSynthesisRequest(append([]int64(nil), fx.PhonemeIDs...))
	req.LanguageID = 4
	_, err := v.SynthesizeFromIDs(context.Background(), req)
	if got := fedLid(feeds.take()); len(got) != 1 || got[0] != 4 {
		t.Errorf("lid fed %v, want [4]", got)
	}
	if err == nil {
		t.Error("lid 4 on a 2-language graph did not fail in the session")
	}
	var iderr *JSONLIDError
	if errors.As(err, &iderr) {
		t.Errorf("SynthesizeFromIDs checked the language ID itself: %v", err)
	}
}
