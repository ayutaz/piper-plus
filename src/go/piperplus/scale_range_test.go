package piperplus

// Acceptance ranges of the three synthesis scales (Issue #1084).
// Spec: docs/spec/inference-input-contract.toml [scales]. The cases come
// from tests/fixtures/phoneme_input/scale_range_cases.json, shared with the
// other runtimes.

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const scaleRangeCasesFixture = "tests/fixtures/phoneme_input/scale_range_cases.json"

type scaleRangeCase struct {
	Name      string  `json:"name"`
	Scale     string  `json:"scale"`
	Value     float32 `json:"value"`
	Valid     bool    `json:"valid"`
	ErrorCode string  `json:"error_code"`
}

type scaleRangeFixture struct {
	Defaults struct {
		NoiseScale  float32 `json:"noise_scale"`
		LengthScale float32 `json:"length_scale"`
		NoiseW      float32 `json:"noise_w"`
	} `json:"defaults"`
	Cases []scaleRangeCase `json:"cases"`
}

func loadScaleRangeFixture(t *testing.T) scaleRangeFixture {
	t.Helper()
	var f scaleRangeFixture
	readInlineRepoJSON(t, scaleRangeCasesFixture, &f)
	if len(f.Cases) == 0 {
		t.Fatalf("%s has no cases", scaleRangeCasesFixture)
	}
	return f
}

// scales returns the fixture defaults with c.Scale set to c.Value, in the
// order noise_scale, length_scale, noise_w.
func (f scaleRangeFixture) scales(t *testing.T, c scaleRangeCase) (float32, float32, float32) {
	t.Helper()
	ns, ls, nw := f.Defaults.NoiseScale, f.Defaults.LengthScale, f.Defaults.NoiseW
	switch c.Scale {
	case "noise_scale":
		ns = c.Value
	case "length_scale":
		ls = c.Value
	case "noise_w":
		nw = c.Value
	default:
		t.Fatalf("%s: unknown scale %q", c.Name, c.Scale)
	}
	return ns, ls, nw
}

// checkScaleResult checks err against c. A valid case must not be rejected
// for its scales; reached, when non-nil, is the error that shows the call
// got past the check (e.g. ErrModelClosed from an engine with no session).
func checkScaleResult(t *testing.T, where string, c scaleRangeCase, err, reached error) {
	t.Helper()
	if c.Valid {
		if err != nil && strings.Contains(err.Error(), "piper-plus: scales: ") {
			t.Errorf("%s %s: valid value %v rejected: %v", where, c.Name, c.Value, err)
			return
		}
		if reached != nil && !errors.Is(err, reached) {
			t.Errorf("%s %s: got %v, want it to reach %v", where, c.Name, err, reached)
		}
		return
	}
	if err == nil {
		t.Errorf("%s %s: value %v accepted, want %q", where, c.Name, c.Value, c.ErrorCode)
		return
	}
	if !strings.Contains(err.Error(), "piper-plus: scales: "+c.ErrorCode) {
		t.Errorf("%s %s: error %q does not contain %q", where, c.Name, err, "piper-plus: scales: "+c.ErrorCode)
	}
}

// newScaleTestVoice is a voice whose phonemizer always succeeds and whose
// engine has no session, so a call that passes the scale check stops at
// inference with ErrModelClosed.
func newScaleTestVoice() *Voice {
	v := newCountTestVoice()
	v.engine = &OnnxEngine{}
	return v
}

func scaleOptions(ns, ls, nw float32) []SynthesisOption {
	return []SynthesisOption{WithLanguage("en"), WithNoiseScale(ns), WithLengthScale(ls), WithNoiseW(nw)}
}

func TestScaleRange_SynthesisOptionsValidate(t *testing.T) {
	f := loadScaleRangeFixture(t)
	for _, c := range f.Cases {
		ns, ls, nw := f.scales(t, c)
		o := &SynthesisOptions{NoiseScale: ns, LengthScale: ls, NoiseW: nw}
		checkScaleResult(t, "SynthesisOptions.Validate", c, o.Validate(), nil)
	}
}

func TestScaleRange_Synthesize(t *testing.T) {
	f := loadScaleRangeFixture(t)
	for _, c := range f.Cases {
		ns, ls, nw := f.scales(t, c)
		_, err := newScaleTestVoice().Synthesize(context.Background(), "ka", scaleOptions(ns, ls, nw)...)
		checkScaleResult(t, "Synthesize", c, err, ErrModelClosed)
	}
}

func TestScaleRange_SynthesizeStream(t *testing.T) {
	f := loadScaleRangeFixture(t)
	for _, c := range f.Cases {
		ns, ls, nw := f.scales(t, c)
		sink := &streamCountSink{}
		err := newScaleTestVoice().SynthesizeStream(context.Background(), "ka.", sink, scaleOptions(ns, ls, nw)...)
		checkScaleResult(t, "SynthesizeStream", c, err, ErrModelClosed)
		// No audio reaches the sink, and it is closed once on every
		// return path (docs/spec/streaming-api-contract.toml).
		if sink.writes != 0 || sink.closes != 1 {
			t.Errorf("SynthesizeStream %s: writes=%d closes=%d, want 0 and 1", c.Name, sink.writes, sink.closes)
		}
	}
}

// The SSML input of SynthesizeStream is one chunk made by a separate path
// (synthesizeSSMLText); its scales are checked the same way, before any
// inference.
func TestScaleRange_SynthesizeStreamSSML(t *testing.T) {
	f := loadScaleRangeFixture(t)
	calls := countInference(t)
	for _, c := range f.Cases {
		ns, ls, nw := f.scales(t, c)
		before := *calls
		v := newScaleTestVoice()
		v.config.Audio.SampleRate = 22050
		sink := &streamCountSink{}
		err := v.SynthesizeStream(context.Background(), "<speak>ka.</speak>", sink, scaleOptions(ns, ls, nw)...)
		if c.Valid {
			if err != nil {
				t.Errorf("SynthesizeStream SSML %s: unexpected error %v", c.Name, err)
			}
			continue
		}
		checkScaleResult(t, "SynthesizeStream SSML", c, err, nil)
		if *calls != before || sink.writes != 0 || sink.closes != 1 {
			t.Errorf("SynthesizeStream SSML %s: inferences=%d writes=%d closes=%d, want 0, 0 and 1", c.Name, *calls-before, sink.writes, sink.closes)
		}
	}
}

func TestScaleRange_SynthesizeFromIDs(t *testing.T) {
	f := loadScaleRangeFixture(t)
	for _, c := range f.Cases {
		ns, ls, nw := f.scales(t, c)
		req := &SynthesisRequest{PhonemeIDs: []int64{1, 12, 7, 2}, NoiseScale: ns, LengthScale: ls, NoiseW: nw}
		_, err := newScaleTestVoice().SynthesizeFromIDs(context.Background(), req)
		checkScaleResult(t, "SynthesizeFromIDs", c, err, ErrModelClosed)
	}
}

func TestScaleRange_HTTPSynthesize(t *testing.T) {
	f := loadScaleRangeFixture(t)
	for _, c := range f.Cases {
		ns, ls, nw := f.scales(t, c)
		body, err := json.Marshal(map[string]any{
			"text": "ka", "language": "en",
			"noise_scale": ns, "length_scale": ls, "noise_w": nw,
		})
		if err != nil {
			t.Fatal(err)
		}
		req := httptest.NewRequest(http.MethodPost, "/synthesize", strings.NewReader(string(body)))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		NewServer(newScaleTestVoice(), nil).Handler().ServeHTTP(w, req)

		var resp map[string]string
		_ = json.Unmarshal(w.Body.Bytes(), &resp)
		if c.Valid {
			// The engine has no session, so a valid request fails later.
			if w.Code == http.StatusBadRequest {
				t.Errorf("HTTP %s: valid value %v rejected: %s", c.Name, c.Value, resp["error"])
			}
			continue
		}
		if w.Code != http.StatusBadRequest {
			t.Errorf("HTTP %s: status = %d, want %d", c.Name, w.Code, http.StatusBadRequest)
		}
		if !strings.Contains(resp["error"], "piper-plus: scales: "+c.ErrorCode) {
			t.Errorf("HTTP %s: error %q does not contain %q", c.Name, resp["error"], c.ErrorCode)
		}
	}
}

// NaN and the infinities are not representable in the JSON fixture.
func TestScaleRange_RejectsNaNAndInf(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	cases := []struct {
		name       string
		ns, ls, nw float32
		code       string
	}{
		{"noise_scale_nan", nan, 1.0, 0.5, "noise-scale-out-of-range"},
		{"length_scale_nan", 0.4, nan, 0.5, "length-scale-out-of-range"},
		{"noise_w_nan", 0.4, 1.0, nan, "noise-w-out-of-range"},
		{"length_scale_pos_inf", 0.4, inf, 0.5, "length-scale-out-of-range"},
		{"noise_w_neg_inf", 0.4, 1.0, -inf, "noise-w-out-of-range"},
	}
	for _, tc := range cases {
		c := scaleRangeCase{Name: tc.name, ErrorCode: tc.code}
		_, err := newScaleTestVoice().Synthesize(context.Background(), "ka", scaleOptions(tc.ns, tc.ls, tc.nw)...)
		checkScaleResult(t, "Synthesize", c, err, nil)
		req := &SynthesisRequest{PhonemeIDs: []int64{1, 12, 7, 2}, NoiseScale: tc.ns, LengthScale: tc.ls, NoiseW: tc.nw}
		_, err = newScaleTestVoice().SynthesizeFromIDs(context.Background(), req)
		checkScaleResult(t, "SynthesizeFromIDs", c, err, nil)
	}
}

// The message names the scale, the value and the accepted range.
func TestScaleRange_ErrorMessage(t *testing.T) {
	o := &SynthesisOptions{NoiseScale: 0.4, LengthScale: 5.01, NoiseW: 0.5}
	want := "piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])"
	if err := o.Validate(); err == nil || err.Error() != want {
		t.Fatalf("Validate() = %v, want %q", err, want)
	}
	o = &SynthesisOptions{NoiseScale: -0.1, LengthScale: 1.0, NoiseW: 0.5}
	want = "piper-plus: scales: noise-scale-out-of-range (noise_scale=-0.1, expected [0, 5])"
	if err := o.Validate(); err == nil || err.Error() != want {
		t.Fatalf("Validate() = %v, want %q", err, want)
	}
}

// Values made inside the runtime are not checked: an SSML prosody rate
// multiplies length_scale past 5 here and the call still reaches inference.
func TestScaleRange_SSMLRateIsNotChecked(t *testing.T) {
	text := `<speak><prosody rate="x-slow">ka</prosody></speak>`
	_, err := newScaleTestVoice().Synthesize(context.Background(), text,
		WithLanguage("en"), WithLengthScale(5.0))
	if !errors.Is(err, ErrModelClosed) {
		t.Fatalf("Synthesize(SSML, length_scale=5 x rate 1.5) = %v, want it to reach inference", err)
	}
}
