//go:build integration

package piperplus

// Feed exactly the inputs each ONNX model kind declares, with the values the
// training-side reference gives, and read the outputs by name
// (docs/spec/onnx-io-signature.toml [runtime_feed], Issue #1442 follow-up).
//
// Every case of tests/fixtures/onnx_io_kinds/cases.json is loaded through
// the public LoadVoice (load-time warmup included) and synthesized through
// the public entry points: SynthesizeFromIDs, Synthesize (text and SSML),
// SynthesizeStream and a JSONL line (ParseJSONLLine + ToSynthesisRequest).
// The feed each one hands to the session is captured right before the run
// (OnnxEngine.feedObserver) and compared with the case's expected_feed:
// dtype, shape and values of sid / lid / speaker_embedding /
// speaker_embedding_mask, and that nothing else of these is fed.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	ort "github.com/yalue/onnxruntime_go"
)

type onnxIOKindsFixture struct {
	PhonemeIDs []int64           `json:"phoneme_ids"`
	Errors     map[string]string `json:"errors"`
	Warnings   map[string]string `json:"warnings"`
	Cases      []onnxIOKindCase  `json:"cases"`
}

// onnxFeedSpec is one input of an expected_feed scenario.
type onnxFeedSpec struct {
	Dtype  string    `json:"dtype"`
	Shape  []int64   `json:"shape"`
	Fill   *float64  `json:"fill"`
	Values []float64 `json:"values"`
}

type onnxIOKindCase struct {
	Name    string                     `json:"name"`
	Model   string                     `json:"model"`
	Config  string                     `json:"config"`
	Inputs  map[string]json.RawMessage `json:"inputs"`
	Outputs map[string]struct {
		Dtype string `json:"dtype"`
	} `json:"outputs"`
	// SpeakerEmbeddingWidth is the width to feed and check (192 when the
	// graph's axis is symbolic); nil without speaker_embedding.
	SpeakerEmbeddingWidth *int    `json:"speaker_embedding_width"`
	WrongDimWidth         *int    `json:"wrong_dim_width"`
	LanguageID            *int64  `json:"language_id"`
	Language              *string `json:"language"`
	Expect                string  `json:"expect"`
	Error                 string  `json:"error"`
	Warning               string  `json:"warning"`
	Durations             string  `json:"durations"`
	// ExpectedFeed: scenario (default / with_embedding / with_speaker_id_1)
	// -> input -> spec.
	ExpectedFeed map[string]map[string]onnxFeedSpec `json:"expected_feed"`
}

// conditioningInputs are the inputs expected_feed pins.
var conditioningInputs = []string{"sid", "lid", "speaker_embedding", "speaker_embedding_mask"}

// onnxIOKindText is synthesized through the text entry points; its letters
// are in every fixture config's phoneme_id_map.
const onnxIOKindText = "a bad cab"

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

// lockedBuffer is a goroutine-safe log sink.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func (b *lockedBuffer) Reset() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.buf.Reset()
}

func loadOnnxIOKindVoice(t *testing.T, root string, c onnxIOKindCase) (*Voice, *lockedBuffer) {
	t.Helper()
	buf := &lockedBuffer{}
	logger := slog.New(slog.NewTextHandler(buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	v, err := LoadVoice(context.Background(), filepath.Join(root, c.Model),
		WithConfig(filepath.Join(root, c.Config)), WithLogger(logger))
	if err != nil {
		t.Fatalf("LoadVoice(%s): %v", c.Name, err)
	}
	t.Cleanup(func() { _ = v.Close() })
	return v, buf
}

// capturedTensor is a copy of one fed tensor.
type capturedTensor struct {
	dtype string
	shape []int64
	data  []float64
}

type capturedFeed struct {
	run    string
	inputs map[string]capturedTensor
}

// feedCapture records every feed the engine hands to the session.
type feedCapture struct {
	mu    sync.Mutex
	feeds []capturedFeed
}

func captureFeeds(v *Voice) *feedCapture {
	c := &feedCapture{}
	v.engine.feedObserver = func(run string, names []string, values []ort.Value) {
		f := capturedFeed{run: run, inputs: map[string]capturedTensor{}}
		for i, name := range names {
			var ct capturedTensor
			switch tv := values[i].(type) {
			case *ort.Tensor[int64]:
				ct.dtype, ct.shape = "int64", append([]int64(nil), tv.GetShape()...)
				for _, x := range tv.GetData() {
					ct.data = append(ct.data, float64(x))
				}
			case *ort.Tensor[float32]:
				ct.dtype, ct.shape = "float32", append([]int64(nil), tv.GetShape()...)
				for _, x := range tv.GetData() {
					ct.data = append(ct.data, float64(x))
				}
			default:
				ct.dtype = fmt.Sprintf("%T", values[i])
			}
			f.inputs[name] = ct
		}
		c.mu.Lock()
		c.feeds = append(c.feeds, f)
		c.mu.Unlock()
	}
	return c
}

// take returns the feeds recorded since the last take.
func (c *feedCapture) take() []capturedFeed {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := c.feeds
	c.feeds = nil
	return out
}

// checkFeed compares the conditioning inputs of got with want.
func checkFeed(t *testing.T, label string, got capturedFeed, want map[string]onnxFeedSpec) {
	t.Helper()
	for _, name := range conditioningInputs {
		g, fed := got.inputs[name]
		w, expected := want[name]
		switch {
		case fed && !expected:
			t.Errorf("%s: feeds %s, which expected_feed does not list", label, name)
			continue
		case !fed && expected:
			t.Errorf("%s: does not feed %s (expected %+v)", label, name, w)
			continue
		case !fed:
			continue
		}
		if g.dtype != w.Dtype {
			t.Errorf("%s: %s dtype %s, want %s", label, name, g.dtype, w.Dtype)
		}
		if fmt.Sprint(g.shape) != fmt.Sprint(w.Shape) {
			t.Errorf("%s: %s shape %v, want %v", label, name, g.shape, w.Shape)
		}
		wantData := w.Values
		if w.Fill != nil {
			n := int64(1)
			for _, d := range w.Shape {
				n *= d
			}
			wantData = make([]float64, n)
			for i := range wantData {
				wantData[i] = *w.Fill
			}
		}
		if len(g.data) != len(wantData) {
			t.Errorf("%s: %s has %d values, want %d", label, name, len(g.data), len(wantData))
			continue
		}
		for i := range wantData {
			if math.Abs(g.data[i]-wantData[i]) > 1e-6 {
				t.Errorf("%s: %s[%d] = %v, want %v", label, name, i, g.data[i], wantData[i])
				break
			}
		}
	}
}

// warmupExpectedFeed is the default scenario with sid / lid 0: the warmup
// feeds sid / lid 0, the zero embedding of the graph's width and mask 0.
func warmupExpectedFeed(def map[string]onnxFeedSpec) map[string]onnxFeedSpec {
	out := map[string]onnxFeedSpec{}
	for name, spec := range def {
		if name == "lid" || name == "sid" {
			zero := 0.0
			spec.Fill, spec.Values = &zero, nil
		}
		out[name] = spec
	}
	return out
}

func unitEmbedding(dim int) []float32 {
	emb := make([]float32, dim)
	for i := range emb {
		emb[i] = float32(1 / math.Sqrt(float64(dim)))
	}
	return emb
}

// scenarioArgs is what a scenario of expected_feed passes.
type scenarioArgs struct {
	embedding []float32
	speakerID int64
}

func caseScenarios(c onnxIOKindCase) map[string]scenarioArgs {
	out := map[string]scenarioArgs{}
	for name := range c.ExpectedFeed {
		switch name {
		case "default":
			out[name] = scenarioArgs{}
		case "with_embedding":
			out[name] = scenarioArgs{embedding: unitEmbedding(*c.SpeakerEmbeddingWidth)}
		case "with_speaker_id_1":
			out[name] = scenarioArgs{speakerID: 1}
		}
	}
	return out
}

// entryPoint is one public entry point.
type entryPoint struct {
	name string
	// text is true for entry points that read text (they need a language).
	text bool
	run  func(v *Voice, fx onnxIOKindsFixture, c onnxIOKindCase, a scenarioArgs) (*SynthesisResult, error)
}

func textOptions(c onnxIOKindCase, a scenarioArgs) []SynthesisOption {
	opts := []SynthesisOption{WithLanguage(*c.Language), WithSpeakerID(a.speakerID)}
	if a.embedding != nil {
		opts = append(opts, WithSpeakerEmbedding(a.embedding))
	}
	return opts
}

// collectSink keeps the streamed samples.
type collectSink struct{ samples []int16 }

func (s *collectSink) WriteAudio(samples []int16, _ int) error {
	s.samples = append(s.samples, samples...)
	return nil
}

func (s *collectSink) Close() error { return nil }

var onnxIOKindEntryPoints = []entryPoint{
	{name: "SynthesizeFromIDs", run: func(v *Voice, fx onnxIOKindsFixture, c onnxIOKindCase, a scenarioArgs) (*SynthesisResult, error) {
		opts := []SynthesisOption{WithSpeakerID(a.speakerID)}
		if a.embedding != nil {
			opts = append(opts, WithSpeakerEmbedding(a.embedding))
		}
		req := NewSynthesisRequest(append([]int64(nil), fx.PhonemeIDs...), opts...)
		if c.LanguageID != nil {
			req.LanguageID = *c.LanguageID
		}
		return v.SynthesizeFromIDs(context.Background(), req)
	}},
	{name: "JSONL", run: func(v *Voice, fx onnxIOKindsFixture, c onnxIOKindCase, a scenarioArgs) (*SynthesisResult, error) {
		line := map[string]any{"phoneme_ids": fx.PhonemeIDs}
		if c.LanguageID != nil {
			line["language_id"] = *c.LanguageID
		}
		if a.speakerID != 0 {
			line["speaker_id"] = a.speakerID
		}
		if a.embedding != nil {
			line["speaker_embedding"] = a.embedding
		}
		raw, err := json.Marshal(line)
		if err != nil {
			return nil, err
		}
		input, err := ParseJSONLLine(raw)
		if err != nil {
			return nil, err
		}
		return v.SynthesizeFromIDs(context.Background(), input.ToSynthesisRequest(defaultSynthesisOptions()))
	}},
	{name: "Synthesize", text: true, run: func(v *Voice, _ onnxIOKindsFixture, c onnxIOKindCase, a scenarioArgs) (*SynthesisResult, error) {
		return v.Synthesize(context.Background(), onnxIOKindText, textOptions(c, a)...)
	}},
	{name: "SSML", text: true, run: func(v *Voice, _ onnxIOKindsFixture, c onnxIOKindCase, a scenarioArgs) (*SynthesisResult, error) {
		return v.Synthesize(context.Background(), "<speak>"+onnxIOKindText+"</speak>", textOptions(c, a)...)
	}},
	{name: "SynthesizeStream", text: true, run: func(v *Voice, _ onnxIOKindsFixture, c onnxIOKindCase, a scenarioArgs) (*SynthesisResult, error) {
		sink := &collectSink{}
		if err := v.SynthesizeStream(context.Background(), onnxIOKindText, sink, textOptions(c, a)...); err != nil {
			return nil, err
		}
		return &SynthesisResult{Audio: sink.samples}, nil
	}},
}

func TestOnnxIOKinds_PublicEntryPoints(t *testing.T) {
	root, fx := loadOnnxIOKinds(t)
	t.Setenv(envDisableWarmup, "") // the load-time warmup is part of the check
	for _, c := range fx.Cases {
		t.Run(c.Name, func(t *testing.T) {
			t.Parallel()
			v, logs := loadOnnxIOKindVoice(t, root, c)
			loadLog := logs.String()
			feeds := captureFeeds(v)

			// Exactly the declared inputs are fed.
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

			// Durations that are not float32 count as absent, as for a
			// graph without them.
			_, declaresDurations := c.Outputs["durations"]
			wantDurations := declaresDurations && c.Durations != "absent"
			if got := v.Capabilities().HasDurationOutput; got != wantDurations {
				t.Errorf("Capabilities().HasDurationOutput = %v, want %v", got, wantDurations)
			}

			switch c.Expect {
			case "audio":
				if strings.Contains(loadLog, "warmup failed") || !strings.Contains(loadLog, "warmup completed") {
					t.Errorf("load-time warmup did not complete:\n%s", loadLog)
				}
				// The warmup builds its feed like Synthesize does: sid /
				// lid 0, the zero embedding, mask 0.
				if err := v.engine.warmup(1); err != nil {
					t.Fatalf("warmup: %v", err)
				}
				got := feeds.take()
				if len(got) != 1 || got[0].run != "warmup" {
					t.Fatalf("warmup fed %d times, want 1", len(got))
				}
				checkFeed(t, "warmup", got[0], warmupExpectedFeed(c.ExpectedFeed["default"]))
			case "error":
				// The load-time warmup is non-fatal: it logs the error and
				// LoadVoice goes on.
				want := fx.Errors[c.Error]
				if want == "" {
					t.Fatalf("case error %q has no message in the fixture", c.Error)
				}
				if !strings.Contains(loadLog, "warmup failed") || !strings.Contains(loadLog, want) {
					t.Errorf("load-time warmup did not fail with %q:\n%s", want, loadLog)
				}
			default:
				t.Fatalf("unknown expect %q", c.Expect)
			}

			for _, ep := range onnxIOKindEntryPoints {
				if ep.text && c.Language == nil {
					continue // no language to read text in (lid-without-language-map)
				}
				for scenario, args := range caseScenarios(c) {
					label := ep.name + "/" + scenario
					logs.Reset()
					res, err := ep.run(v, fx, c, args)
					got := feeds.take()
					if c.Expect == "error" {
						want := fx.Errors[c.Error]
						if err == nil || !strings.HasPrefix(err.Error(), want) {
							t.Errorf("%s: err = %v, want a message starting with %q", label, err, want)
						}
						if len(got) != 0 {
							t.Errorf("%s: the session ran %d times before the error", label, len(got))
						}
						continue
					}
					if err != nil {
						t.Errorf("%s: %v", label, err)
						continue
					}
					if len(res.Audio) == 0 {
						t.Errorf("%s: no audio", label)
					}
					if len(got) == 0 {
						t.Errorf("%s: the session never ran", label)
					}
					for _, f := range got {
						checkFeed(t, label, f, c.ExpectedFeed[scenario])
					}
					checkDurations(t, label, ep.name, c, fx, res, logs.String())
				}
			}
		})
	}
}

// checkDurations checks the durations of an audio result: read by name
// (output order does not matter), and absent with a warning when the graph
// declares them with a dtype other than float32.
func checkDurations(t *testing.T, label, entry string, c onnxIOKindCase, fx onnxIOKindsFixture, res *SynthesisResult, log string) {
	t.Helper()
	dur, declared := c.Outputs["durations"]
	warning := fx.Warnings["durations-dtype"]
	if warning == "" {
		t.Fatal("fixture has no durations-dtype warning")
	}
	// SynthesizeStream returns no durations; SSML returns none either.
	returnsDurations := entry == "SynthesizeFromIDs" || entry == "JSONL" || entry == "Synthesize"
	switch {
	case c.Durations == "absent":
		if c.Warning != "durations-dtype" {
			t.Fatalf("case %s: durations absent without the durations-dtype warning", c.Name)
		}
		if res.Durations != nil {
			t.Errorf("%s: %d durations, want none (declared %s)", label, len(res.Durations), dur.Dtype)
		}
		if !strings.Contains(log, warning) {
			t.Errorf("%s: no %q warning in the log:\n%s", label, warning, log)
		}
	case declared && dur.Dtype == "float32":
		if strings.Contains(log, warning) {
			t.Errorf("%s: float32 durations logged %q", label, warning)
		}
		if returnsDurations && (len(res.Durations) == 0 || len(res.Durations) != len(res.PhonemeIDs)) {
			t.Errorf("%s: %d durations for %d phoneme ids", label, len(res.Durations), len(res.PhonemeIDs))
		}
	}
}

// TestOnnxIOKinds_WrongDimEmbedding: an embedding whose size is not the
// graph's width (192 when symbolic) is refused before the session runs,
// with "piper-plus: speaker_embedding: wrong-dim", on every public entry
// point, with and without a mask.
func TestOnnxIOKinds_WrongDimEmbedding(t *testing.T) {
	t.Parallel()
	root, fx := loadOnnxIOKinds(t)
	want := fx.Errors["speaker-embedding-wrong-dim"]
	if want == "" {
		t.Fatal("fixture has no speaker-embedding-wrong-dim message")
	}
	for _, c := range fx.Cases {
		if c.Expect != "audio" || c.WrongDimWidth == nil {
			continue
		}
		t.Run(c.Name, func(t *testing.T) {
			t.Parallel()
			v, _ := loadOnnxIOKindVoice(t, root, c)
			feeds := captureFeeds(v)
			if got := v.SpeakerEmbeddingDim(); got != *c.SpeakerEmbeddingWidth {
				t.Errorf("SpeakerEmbeddingDim() = %d, want %d", got, *c.SpeakerEmbeddingWidth)
			}
			args := scenarioArgs{embedding: unitEmbedding(*c.WrongDimWidth)}
			for _, ep := range onnxIOKindEntryPoints {
				if ep.text && c.Language == nil {
					continue
				}
				_, err := ep.run(v, fx, c, args)
				var dimErr *SpeakerEmbeddingDimError
				if err == nil || !strings.HasPrefix(err.Error(), want) || !errors.As(err, &dimErr) {
					t.Errorf("%s: err = %v, want *SpeakerEmbeddingDimError starting with %q", ep.name, err, want)
				}
				if got := feeds.take(); len(got) != 0 {
					t.Errorf("%s: the session ran %d times before the error", ep.name, len(got))
				}
			}
		})
	}
}

// TestOnnxIOKinds_FeedLog: at debug level each conditioning input is logged
// as one "onnx feed" record (the CLI test reads them from stderr).
func TestOnnxIOKinds_FeedLog(t *testing.T) {
	t.Parallel()
	root, fx := loadOnnxIOKinds(t)
	for _, c := range fx.Cases {
		if c.Name != "fixture-426-sid-mask" {
			continue
		}
		v, logs := loadOnnxIOKindVoice(t, root, c)
		logs.Reset()
		req := NewSynthesisRequest(append([]int64(nil), fx.PhonemeIDs...), WithSpeakerEmbedding(unitEmbedding(192)))
		if _, err := v.SynthesizeFromIDs(context.Background(), req); err != nil {
			t.Fatal(err)
		}
		log := logs.String()
		for _, want := range []string{
			`msg="onnx feed" run=synthesis input=sid shape=[1] fill=0`,
			`msg="onnx feed" run=synthesis input=speaker_embedding shape="[1 192]" fill=0.07216878`,
			`msg="onnx feed" run=synthesis input=speaker_embedding_mask shape="[1 1]" fill=1`,
		} {
			if !strings.Contains(log, want) {
				t.Errorf("log has no %q:\n%s", want, log)
			}
		}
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
