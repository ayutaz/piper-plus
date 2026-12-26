//go:build integration

package piperplus

// Feed exactly the inputs each ONNX model kind declares (docs/spec/
// onnx-io-signature.toml [runtime_feed], Issue #1442 follow-up).
//
// Every case in tests/fixtures/onnx_io_kinds/cases.json is loaded through the
// public LoadVoice (load-time warmup included) and synthesized through
// Voice.SynthesizeFromIDs, with and without a caller speaker embedding. A
// model whose audio output is not float32 must fail with an error starting
// with "piper-plus: output: wrong-dtype".

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	ort "github.com/yalue/onnxruntime_go"
)

type onnxIOKindsFixture struct {
	PhonemeIDs []int64          `json:"phoneme_ids"`
	Cases      []onnxIOKindCase `json:"cases"`
}

type onnxIOKindCase struct {
	Name                string                     `json:"name"`
	Model               string                     `json:"model"`
	Config              string                     `json:"config"`
	Inputs              map[string]json.RawMessage `json:"inputs"`
	SpeakerEmbeddingDim *int                       `json:"speaker_embedding_dim"`
	LanguageID          *int64                     `json:"language_id"`
	Expect              string                     `json:"expect"`
}

const wrongDtypePrefix = "piper-plus: output: wrong-dtype"

func loadOnnxIOKinds(t *testing.T) (string, onnxIOKindsFixture) {
	t.Helper()
	root := e2eRepoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "tests", "fixtures", "onnx_io_kinds", "cases.json"))
	if err != nil {
		t.Fatalf("read onnx_io_kinds fixture: %v", err)
	}
	var fx onnxIOKindsFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("parse onnx_io_kinds fixture: %v", err)
	}
	if len(fx.Cases) == 0 || len(fx.PhonemeIDs) == 0 {
		t.Fatal("onnx_io_kinds fixture has no cases or no phoneme_ids")
	}
	return root, fx
}

func loadOnnxIOKindVoice(t *testing.T, root string, c onnxIOKindCase) (*Voice, string) {
	t.Helper()
	t.Setenv(envDisableWarmup, "")
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	v, err := LoadVoice(context.Background(), filepath.Join(root, c.Model),
		WithConfig(filepath.Join(root, c.Config)), WithLogger(logger))
	if err != nil {
		t.Fatalf("LoadVoice(%s): %v", c.Name, err)
	}
	t.Cleanup(func() { _ = v.Close() })
	return v, buf.String()
}

func onnxIOKindRequest(fx onnxIOKindsFixture, c onnxIOKindCase, emb []float32) *SynthesisRequest {
	req := NewSynthesisRequest(append([]int64(nil), fx.PhonemeIDs...), WithSpeakerEmbedding(emb))
	if c.LanguageID != nil {
		req.LanguageID = *c.LanguageID
	}
	return req
}

func unitEmbedding(dim int) []float32 {
	emb := make([]float32, dim)
	for i := range emb {
		emb[i] = float32(1 / math.Sqrt(float64(dim)))
	}
	return emb
}

func TestOnnxIOKinds_FeedDeclaredInputs(t *testing.T) {
	root, fx := loadOnnxIOKinds(t)
	for _, c := range fx.Cases {
		t.Run(c.Name, func(t *testing.T) {
			v, loadLog := loadOnnxIOKindVoice(t, root, c)

			// The engine feeds speaker_embedding_mask exactly when the graph
			// declares it.
			_, declaresMask := c.Inputs["speaker_embedding_mask"]
			if got := containsString(v.engine.inputNames, "speaker_embedding_mask"); got != declaresMask {
				t.Errorf("session inputs %v: speaker_embedding_mask fed = %v, declared = %v",
					v.engine.inputNames, got, declaresMask)
			}
			for _, name := range v.engine.inputNames {
				if _, ok := c.Inputs[name]; !ok {
					t.Errorf("session feeds %q, which the graph does not declare", name)
				}
			}
			for name := range c.Inputs {
				if !containsString(v.engine.inputNames, name) {
					t.Errorf("graph declares %q, which the session does not feed", name)
				}
			}

			requests := map[string]*SynthesisRequest{"zero-fallback": onnxIOKindRequest(fx, c, nil)}
			if c.SpeakerEmbeddingDim != nil {
				requests["caller-embedding"] = onnxIOKindRequest(fx, c, unitEmbedding(*c.SpeakerEmbeddingDim))
			}

			switch c.Expect {
			case "audio":
				if strings.Contains(loadLog, "warmup failed") || !strings.Contains(loadLog, "warmup completed") {
					t.Errorf("load-time warmup did not complete:\n%s", loadLog)
				}
				for label, req := range requests {
					res, err := v.SynthesizeFromIDs(context.Background(), req)
					if err != nil {
						t.Fatalf("%s: SynthesizeFromIDs: %v", label, err)
					}
					if len(res.Audio) == 0 {
						t.Errorf("%s: no audio", label)
					}
				}
			case "error":
				// The load-time warmup is non-fatal: it must fail with the
				// dtype error (not panic, not read the bytes), and LoadVoice
				// goes on; synthesis then returns the same error.
				if !strings.Contains(loadLog, "warmup failed") || !strings.Contains(loadLog, wrongDtypePrefix) {
					t.Errorf("load-time warmup did not fail with %q:\n%s", wrongDtypePrefix, loadLog)
				}
				for label, req := range requests {
					_, err := v.SynthesizeFromIDs(context.Background(), req)
					if err == nil {
						t.Fatalf("%s: SynthesizeFromIDs succeeded, want %q", label, wrongDtypePrefix)
					}
					if !strings.HasPrefix(err.Error(), wrongDtypePrefix) {
						t.Errorf("%s: error %q does not start with %q", label, err, wrongDtypePrefix)
					}
				}
			default:
				t.Fatalf("unknown expect %q", c.Expect)
			}
		})
	}
}

func containsString(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// TestOnnxIOKinds_FeedValues checks the values buildFeed (shared by
// Synthesize and warmup) puts in sid / lid / speaker_embedding /
// speaker_embedding_mask for every kind that declares them.
func TestOnnxIOKinds_FeedValues(t *testing.T) {
	root, fx := loadOnnxIOKinds(t)
	for _, c := range fx.Cases {
		t.Run(c.Name, func(t *testing.T) {
			v, _ := loadOnnxIOKindVoice(t, root, c)
			e := v.engine
			wantDim := int64(symbolicSpeakerEmbeddingDim)
			if c.SpeakerEmbeddingDim != nil {
				wantDim = int64(*c.SpeakerEmbeddingDim)
			}
			for _, fromCaller := range []bool{false, true} {
				var emb []float32
				if fromCaller {
					emb = unitEmbedding(int(wantDim))
				}
				vals, err := e.buildFeed(feedInputs{
					phonemeIDs:          fx.PhonemeIDs,
					scales:              []float32{0.667, 1, 0.8},
					speakerID:           0,
					languageID:          3,
					speakerEmbedding:    emb,
					embeddingFromCaller: fromCaller,
				})
				if err != nil {
					t.Fatalf("buildFeed: %v", err)
				}
				if len(vals) != len(e.inputNames) {
					t.Fatalf("buildFeed returned %d values for %d inputs", len(vals), len(e.inputNames))
				}
				for i, name := range e.inputNames {
					switch name {
					case "sid":
						if got := vals[i].(*ort.Tensor[int64]).GetData(); len(got) != 1 || got[0] != 0 {
							t.Errorf("sid = %v, want [0]", got)
						}
					case "lid":
						if got := vals[i].(*ort.Tensor[int64]).GetData(); len(got) != 1 || got[0] != 3 {
							t.Errorf("lid = %v, want [3]", got)
						}
					case "speaker_embedding":
						tensor := vals[i].(*ort.Tensor[float32])
						if shape := tensor.GetShape(); len(shape) != 2 || shape[1] != wantDim {
							t.Errorf("fromCaller=%v: speaker_embedding shape %v, want [1 %d]", fromCaller, shape, wantDim)
						}
					case "speaker_embedding_mask":
						want := int64(0)
						if fromCaller {
							want = 1
						}
						tensor := vals[i].(*ort.Tensor[int64])
						if got := tensor.GetData(); len(got) != 1 || got[0] != want {
							t.Errorf("fromCaller=%v: speaker_embedding_mask = %v, want [%d]", fromCaller, got, want)
						}
						if shape := tensor.GetShape(); len(shape) != 2 || shape[0] != 1 || shape[1] != 1 {
							t.Errorf("speaker_embedding_mask shape %v, want [1 1]", shape)
						}
					}
				}
				destroyValues(vals)
			}
		})
	}
}
