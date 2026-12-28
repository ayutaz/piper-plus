//go:build integration

package piperplus

// The public API and the HTTP server side of B-2: every api_cases and
// http_cases entry of tests/fixtures/onnx_io_kinds/invalid_input_cases.json
// whose applies_to names "go" / "go_serve" runs through the public entry
// points (Synthesize, SynthesizeStream, SynthesizeFromIDs) and through
// Server.Handler (GET and POST /synthesize). An error case must return the
// contract line (HTTP: the status and {"error": line}) before the session
// runs; a success case must feed expect.feed. The expectations are read
// from the fixture, which the training-side infer_onnx generates.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type invalidInputAPIExpect struct {
	Code       string                  `json:"code"`
	LinePrefix string                  `json:"line_prefix"`
	KeyPath    *string                 `json:"keypath"`
	Exit       *int                    `json:"exit"`
	Feed       map[string]onnxFeedSpec `json:"feed"`
	Status     int                     `json:"status"`
}

type invalidInputAPICase struct {
	ID         string                     `json:"id"`
	Model      string                     `json:"model"`
	ConfigText *string                    `json:"config_text"`
	Call       map[string]json.RawMessage `json:"call"`
	Param      *string                    `json:"param"`
	Value      json.RawMessage            `json:"value"`
	AppliesTo  []string                   `json:"applies_to"`
	Expect     invalidInputAPIExpect      `json:"expect"`
}

type invalidInputAPIFixture struct {
	PhonemeIDs []int64               `json:"phoneme_ids"`
	APICases   []invalidInputAPICase `json:"api_cases"`
	HTTPCases  []invalidInputAPICase `json:"http_cases"`
}

func loadInvalidInputAPIFixture(t *testing.T) (string, invalidInputAPIFixture) {
	t.Helper()
	root := e2eRepoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "tests", "fixtures", "onnx_io_kinds", "invalid_input_cases.json"))
	if err != nil {
		t.Fatalf("read invalid_input_cases.json: %v", err)
	}
	var fx invalidInputAPIFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("parse invalid_input_cases.json: %v", err)
	}
	if len(fx.PhonemeIDs) == 0 || len(fx.APICases) == 0 || len(fx.HTTPCases) == 0 {
		t.Fatal("invalid_input_cases.json has no phoneme_ids, api_cases or http_cases")
	}
	return root, fx
}

func loadInvalidInputVoice(t *testing.T, root, model string) *Voice {
	t.Helper()
	dir := filepath.Join(root, "tests", "fixtures", "onnx_io_kinds")
	v, err := loadInvalidInputVoiceConfig(root, model, filepath.Join(dir, model+".onnx.json"))
	if err != nil {
		t.Fatalf("LoadVoice(%s): %v", model, err)
	}
	t.Cleanup(func() { _ = v.Close() })
	return v
}

// loadInvalidInputVoiceConfig loads the fixture model with the config.json
// at configPath.
func loadInvalidInputVoiceConfig(root, model, configPath string) (*Voice, error) {
	dir := filepath.Join(root, "tests", "fixtures", "onnx_io_kinds")
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	return LoadVoice(context.Background(), filepath.Join(dir, model+".onnx"),
		WithConfig(configPath), WithLogger(logger), WithNoWarmup())
}

// configErrorSentinels are the errors.Is targets of the config codes a
// LoadVoice error reports (B-7).
var configErrorSentinels = map[string]error{
	ConfigErrWrongDtype: ErrConfigWrongDtype,
	ConfigErrOutOfRange: ErrConfigOutOfRange,
}

// loadAPICaseVoice loads the voice of an api case. A case with config_text
// writes it, byte for byte, as the config.json LoadVoice reads (B-7): an
// error case must fail LoadVoice, before any synthesis, with the contract
// line (for a wrong-dtype / out-of-range value: line_prefix, a space and
// the config path in brackets, nothing else); it returns nil then.
func loadAPICaseVoice(t *testing.T, root string, c invalidInputAPICase) *Voice {
	t.Helper()
	if c.ConfigText == nil {
		return loadInvalidInputVoice(t, root, c.Model)
	}
	configPath := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(configPath, []byte(*c.ConfigText), 0o600); err != nil {
		t.Fatal(err)
	}
	v, err := loadInvalidInputVoiceConfig(root, c.Model, configPath)
	if c.Expect.LinePrefix == "" {
		if err != nil {
			t.Fatalf("LoadVoice with the case's config_text: %v", err)
		}
		t.Cleanup(func() { _ = v.Close() })
		return v
	}
	if err == nil {
		_ = v.Close()
		t.Fatalf("LoadVoice accepted the case's config_text, want an error starting with %q", c.Expect.LinePrefix)
	}
	want := c.Expect.LinePrefix
	if c.Expect.KeyPath != nil {
		want += " [" + configPath + "]"
		if err.Error() != want {
			t.Errorf("LoadVoice error %q, want %q", err, want)
		}
	} else if !strings.HasPrefix(err.Error(), want) {
		t.Errorf("LoadVoice error %q, want one starting with %q", err, want)
	}
	var ce *ConfigError
	if !errors.As(err, &ce) || ce.Code != c.Expect.Code || ce.Path != configPath {
		t.Errorf("LoadVoice error %#v, want a *ConfigError with code %q and path %q", err, c.Expect.Code, configPath)
	}
	if sentinel := configErrorSentinels[c.Expect.Code]; sentinel != nil && !errors.Is(err, sentinel) {
		t.Errorf("LoadVoice error %v is not %v", err, sentinel)
	}
	return nil
}

// apiCallOptions turns a case's call into synthesis options: speaker_id N,
// speaker_embedding "caller" (1/sqrt(192) in every element) or an array.
func apiCallOptions(t *testing.T, call map[string]json.RawMessage) []SynthesisOption {
	t.Helper()
	var opts []SynthesisOption
	for key, raw := range call {
		switch key {
		case "speaker_id":
			var id int64
			if err := json.Unmarshal(raw, &id); err != nil {
				t.Fatalf("speaker_id %s: %v", raw, err)
			}
			opts = append(opts, WithSpeakerID(id))
		case "speaker_embedding":
			var name string
			if json.Unmarshal(raw, &name) == nil {
				if name != "caller" {
					t.Fatalf("speaker_embedding %q", name)
				}
				opts = append(opts, WithSpeakerEmbedding(unitEmbedding(192)))
				continue
			}
			emb := []float32{}
			if err := json.Unmarshal(raw, &emb); err != nil {
				t.Fatalf("speaker_embedding %s: %v", raw, err)
			}
			opts = append(opts, WithSpeakerEmbedding(emb))
		default:
			t.Fatalf("call key %q has no Go option", key)
		}
	}
	return opts
}

// TestInvalidInputCases_API runs the go api_cases through Synthesize,
// SynthesizeStream and SynthesizeFromIDs. A case with config_text loads the
// voice with it (loadAPICaseVoice); an error case stops LoadVoice there.
func TestInvalidInputCases_API(t *testing.T) {
	root, fx := loadInvalidInputAPIFixture(t)
	n := 0
	for _, c := range fx.APICases {
		if !containsString(c.AppliesTo, "go") {
			continue
		}
		n++
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			v := loadAPICaseVoice(t, root, c)
			if v == nil {
				return
			}
			feeds := captureFeeds(v)
			opts := apiCallOptions(t, c.Call)
			textOpts := append([]SynthesisOption{WithLanguage("en")}, opts...)
			entries := []struct {
				name string
				run  func() error
			}{
				{"SynthesizeFromIDs", func() error {
					_, err := v.SynthesizeFromIDs(context.Background(),
						NewSynthesisRequest(append([]int64(nil), fx.PhonemeIDs...), opts...))
					return err
				}},
				{"Synthesize", func() error {
					_, err := v.Synthesize(context.Background(), onnxIOKindText, textOpts...)
					return err
				}},
				{"SynthesizeStream", func() error {
					return v.SynthesizeStream(context.Background(), onnxIOKindText, &collectSink{}, textOpts...)
				}},
			}
			for _, e := range entries {
				feeds.take()
				err := e.run()
				got := feeds.take()
				if c.Expect.LinePrefix != "" {
					if err == nil || !strings.HasPrefix(err.Error(), c.Expect.LinePrefix) {
						t.Errorf("%s: error %v, want one starting with %q", e.name, err, c.Expect.LinePrefix)
					}
					if len(got) != 0 {
						t.Errorf("%s: %d feeds ran before the error", e.name, len(got))
					}
					continue
				}
				if err != nil {
					t.Errorf("%s: %v", e.name, err)
					continue
				}
				if len(got) == 0 {
					t.Errorf("%s: no feed captured", e.name)
				}
				for _, f := range got {
					checkFeed(t, e.name, f, c.Expect.Feed)
				}
			}
		})
	}
	if n == 0 {
		t.Fatal("no api case applies to go")
	}
}

// TestInvalidInputCases_HTTP runs the go_serve http_cases through
// Server.Handler: GET /synthesize?... and, for a JSON value, POST
// /synthesize with a JSON body.
func TestInvalidInputCases_HTTP(t *testing.T) {
	root, fx := loadInvalidInputAPIFixture(t)
	n := 0
	for _, c := range fx.HTTPCases {
		if !containsString(c.AppliesTo, "go_serve") {
			continue
		}
		n++
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			v := loadInvalidInputVoice(t, root, c.Model)
			feeds := captureFeeds(v)
			srv := httptest.NewServer(NewServer(v, slog.New(slog.NewTextHandler(io.Discard, nil))).Handler())
			t.Cleanup(srv.Close)

			type request struct {
				label string
				do    func() (*http.Response, error)
			}
			query := url.Values{"text": {onnxIOKindText}}
			body := map[string]json.RawMessage{"text": json.RawMessage(fmt.Sprintf("%q", onnxIOKindText))}
			if c.Param != nil {
				var scalar any
				if err := json.Unmarshal(c.Value, &scalar); err != nil {
					t.Fatal(err)
				}
				text := fmt.Sprint(scalar)
				if f, ok := scalar.(float64); ok && f == math.Trunc(f) {
					text = fmt.Sprintf("%d", int64(f))
				}
				switch *c.Param {
				case "speaker", "speaker_id":
					// GET ?speaker=N; POST {"speaker_id": N}.
					query.Set("speaker", text)
					body["speaker_id"] = c.Value
				case "language":
					query.Set("lang", text)
					body["language"] = c.Value
				default:
					t.Fatalf("param %q has no go_serve spelling", *c.Param)
				}
			}
			reqs := []request{{"GET", func() (*http.Response, error) {
				return http.Get(srv.URL + "/synthesize?" + query.Encode())
			}}}
			if c.Param == nil || *c.Param != "speaker" {
				raw, _ := json.Marshal(body)
				reqs = append(reqs, request{"POST", func() (*http.Response, error) {
					return http.Post(srv.URL+"/synthesize", "application/json", bytes.NewReader(raw))
				}})
			}
			for _, r := range reqs {
				feeds.take()
				resp, err := r.do()
				if err != nil {
					t.Fatal(err)
				}
				data, _ := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				if resp.StatusCode != c.Expect.Status {
					t.Errorf("%s: status %d, want %d (body %s)", r.label, resp.StatusCode, c.Expect.Status, data)
				}
				var got struct {
					Error string `json:"error"`
				}
				if err := json.Unmarshal(data, &got); err != nil || !strings.HasPrefix(got.Error, c.Expect.LinePrefix) {
					t.Errorf("%s: body %s, want {\"error\": %q...}", r.label, data, c.Expect.LinePrefix)
				}
				if strings.Contains(got.Error, "\n") {
					t.Errorf("%s: error text has more than one line: %q", r.label, got.Error)
				}
				if c.Expect.Status == http.StatusBadRequest && len(feeds.take()) != 0 {
					t.Errorf("%s: the session ran before the input error", r.label)
				}
			}
		})
	}
	if n == 0 {
		t.Fatal("no http case applies to go_serve")
	}
}

// TestNoEmbeddingWarning_OncePerVoice: a zero-shot graph synthesized without
// an embedding warns once per loaded voice, not once per synthesis
// (docs/spec/inference-input-contract.toml
// [speaker_embedding.no_embedding_warning]).
func TestNoEmbeddingWarning_OncePerVoice(t *testing.T) {
	root, fx := loadInvalidInputAPIFixture(t)
	dir := filepath.Join(root, "tests", "fixtures", "onnx_io_kinds")
	logs := &lockedBuffer{}
	logger := slog.New(slog.NewTextHandler(logs, nil))
	v, err := LoadVoice(context.Background(), filepath.Join(dir, "zero-shot-multilingual-prosody.onnx"),
		WithConfig(filepath.Join(dir, "zero-shot-multilingual-prosody.onnx.json")), WithLogger(logger), WithNoWarmup())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = v.Close() })
	for i := 0; i < 3; i++ {
		if _, err := v.SynthesizeFromIDs(context.Background(), NewSynthesisRequest(append([]int64(nil), fx.PhonemeIDs...))); err != nil {
			t.Fatal(err)
		}
	}
	if n := strings.Count(logs.String(), "model expects 'speaker_embedding' but none was provided"); n != 1 {
		t.Errorf("warning logged %d times over 3 syntheses, want 1:\n%s", n, logs.String())
	}
}
