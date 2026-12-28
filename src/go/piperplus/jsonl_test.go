package piperplus

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// ParseJSONLLine
// ---------------------------------------------------------------------------

func TestParseJSONLLine_PhonemeIDs(t *testing.T) {
	line := []byte(`{"phoneme_ids": [1, 10, 57, 14, 2], "speaker_id": 0}`)
	input, err := ParseJSONLLine(line)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	wantIDs := []int64{1, 10, 57, 14, 2}
	if len(input.PhonemeIDs) != len(wantIDs) {
		t.Fatalf("phoneme_ids length: expected %d, got %d", len(wantIDs), len(input.PhonemeIDs))
	}
	for i, id := range wantIDs {
		if input.PhonemeIDs[i] != id {
			t.Errorf("phoneme_ids[%d]: expected %d, got %d", i, id, input.PhonemeIDs[i])
		}
	}

	if input.SpeakerID == nil {
		t.Fatal("speaker_id should not be nil")
	}
	if *input.SpeakerID != 0 {
		t.Errorf("speaker_id: expected 0, got %d", *input.SpeakerID)
	}

	if input.Text != "" {
		t.Errorf("text: expected empty, got %q", input.Text)
	}
}

func TestParseJSONLLine_Text(t *testing.T) {
	line := []byte(`{"text": "hello", "language": "en"}`)
	input, err := ParseJSONLLine(line)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if input.Text != "hello" {
		t.Errorf("text: expected %q, got %q", "hello", input.Text)
	}
	if input.Language != "en" {
		t.Errorf("language: expected %q, got %q", "en", input.Language)
	}
	if len(input.PhonemeIDs) != 0 {
		t.Errorf("phoneme_ids: expected empty, got %v", input.PhonemeIDs)
	}
}

func TestParseJSONLLine_InvalidJSON(t *testing.T) {
	line := []byte(`{bad json`)
	_, err := ParseJSONLLine(line)
	if err == nil {
		t.Fatal("expected error for invalid JSON")
	}
}

func TestParseJSONLLine_EmptyInput(t *testing.T) {
	line := []byte(`{"speaker_id": 1}`)
	_, err := ParseJSONLLine(line)
	if err == nil {
		t.Fatal("expected error when neither phoneme_ids nor text is set")
	}
}

func TestParseJSONLLine_WithProsody(t *testing.T) {
	line := []byte(`{"phoneme_ids": [1, 2, 3], "prosody_features": [[-2, 1, 5], [0, 0, 3], [1, 2, 4]]}`)
	input, err := ParseJSONLLine(line)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(input.ProsodyFeatures) != 3 {
		t.Fatalf("prosody_features length: expected 3, got %d", len(input.ProsodyFeatures))
	}

	want := [3]int64{-2, 1, 5}
	if input.ProsodyFeatures[0] != want {
		t.Errorf("prosody_features[0]: expected %v, got %v", want, input.ProsodyFeatures[0])
	}
}

// TestParseJSONLLine_NegativePhonemeID pins the validation contract: a
// negative phoneme id is "piper-plus: phoneme_ids: out-of-range" and the
// error names the offending element (docs/spec/inference-input-contract.toml
// [phoneme_ids.jsonl] negative_error).
func TestParseJSONLLine_NegativePhonemeID(t *testing.T) {
	line := []byte(`{"phoneme_ids": [1, 2, -3, 4]}`)
	_, err := ParseJSONLLine(line)
	if err == nil {
		t.Fatal("expected error for negative phoneme_id, got nil")
	}
	if !strings.HasPrefix(err.Error(), "piper-plus: phoneme_ids: out-of-range") {
		t.Errorf("error %q should start with the out-of-range line", err.Error())
	}
	// The error message must identify the offending index so callers can
	// locate the bad entry in a multi-line JSONL stream.
	if !strings.Contains(err.Error(), "element 2") {
		t.Errorf("error %q should reference element 2", err.Error())
	}
}

// TestParseJSONLLine_NegativeAtIndexZero verifies the index format also works
// for the first element (boundary case, no off-by-one).
func TestParseJSONLLine_NegativeAtIndexZero(t *testing.T) {
	line := []byte(`{"phoneme_ids": [-1]}`)
	_, err := ParseJSONLLine(line)
	if err == nil {
		t.Fatal("expected error for negative phoneme_id at index 0, got nil")
	}
	if !strings.Contains(err.Error(), "element 0") {
		t.Errorf("error %q should reference 'element 0'", err.Error())
	}
}

// ---------------------------------------------------------------------------
// ReadJSONL
// ---------------------------------------------------------------------------

func TestReadJSONL(t *testing.T) {
	data := strings.Join([]string{
		`{"phoneme_ids": [1, 2, 3]}`,
		``,
		`// this is a comment`,
		`{"text": "hello", "language": "en"}`,
		`{"phoneme_ids": [4, 5], "speaker_id": 2}`,
	}, "\n")

	ctx := context.Background()
	inputCh, errCh := ReadJSONL(ctx, strings.NewReader(data))

	var inputs []*JSONLInput
	for inp := range inputCh {
		inputs = append(inputs, inp)
	}

	// Drain error channel.
	for err := range errCh {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(inputs) != 3 {
		t.Fatalf("expected 3 inputs, got %d", len(inputs))
	}

	// First: phoneme_ids [1, 2, 3].
	if len(inputs[0].PhonemeIDs) != 3 || inputs[0].PhonemeIDs[0] != 1 {
		t.Errorf("input[0]: unexpected phoneme_ids %v", inputs[0].PhonemeIDs)
	}

	// Second: text "hello".
	if inputs[1].Text != "hello" {
		t.Errorf("input[1]: expected text %q, got %q", "hello", inputs[1].Text)
	}

	// Third: phoneme_ids [4, 5] with speaker_id 2.
	if len(inputs[2].PhonemeIDs) != 2 || inputs[2].PhonemeIDs[0] != 4 {
		t.Errorf("input[2]: unexpected phoneme_ids %v", inputs[2].PhonemeIDs)
	}
	if inputs[2].SpeakerID == nil || *inputs[2].SpeakerID != 2 {
		t.Errorf("input[2]: expected speaker_id 2, got %v", inputs[2].SpeakerID)
	}
}

// TestReadJSONL_StopsOnFirstError verifies that without ContinueOnError, the
// scanner halts at the first malformed line. After the bad line, no further
// inputs should arrive on inputCh, even if subsequent lines are valid. This
// pins the default fail-fast behavior at jsonl.go:74-89.
func TestReadJSONL_StopsOnFirstError(t *testing.T) {
	data := strings.Join([]string{
		`{"phoneme_ids": [1, 2]}`,
		`{not valid json`,
		`{"phoneme_ids": [3, 4]}`, // must NOT be delivered
	}, "\n")

	ctx := context.Background()
	inputCh, errCh := ReadJSONL(ctx, strings.NewReader(data))

	var inputs []*JSONLInput
	for inp := range inputCh {
		inputs = append(inputs, inp)
	}

	var errs []error
	for err := range errCh {
		errs = append(errs, err)
	}

	if len(inputs) != 1 {
		t.Errorf("expected exactly 1 input before halt, got %d", len(inputs))
	}
	if len(errs) != 1 {
		t.Errorf("expected exactly 1 error, got %d: %v", len(errs), errs)
	}
}

// TestReadJSONL_ContinueOnError verifies that with ContinueOnError, the
// scanner skips malformed lines and keeps emitting subsequent valid inputs.
// This pins the recovery behavior at jsonl.go:74-82.
func TestReadJSONL_ContinueOnError(t *testing.T) {
	data := strings.Join([]string{
		`{"phoneme_ids": [1, 2]}`,
		`{not valid json`,
		`{"phoneme_ids": [3, 4]}`, // must be delivered after the bad line
		`{"phoneme_ids": [-9]}`,   // negative ID — also invalid
		`{"phoneme_ids": [5]}`,    // must still be delivered
	}, "\n")

	ctx := context.Background()
	inputCh, errCh := ReadJSONL(ctx, strings.NewReader(data), ContinueOnError())

	var inputs []*JSONLInput
	for inp := range inputCh {
		inputs = append(inputs, inp)
	}
	var errs []error
	for err := range errCh {
		errs = append(errs, err)
	}

	if len(inputs) != 3 {
		t.Errorf("expected 3 valid inputs, got %d", len(inputs))
	}
	if len(errs) != 2 {
		t.Errorf("expected 2 errors (bad json + negative id), got %d: %v", len(errs), errs)
	}
	// Verify the valid inputs preserve order — phoneme[0] = 1, then 3, then 5.
	wantFirst := []int64{1, 3, 5}
	if len(inputs) == 3 {
		for i, want := range wantFirst {
			if len(inputs[i].PhonemeIDs) == 0 || inputs[i].PhonemeIDs[0] != want {
				t.Errorf("input[%d].PhonemeIDs[0] = %v, want %d",
					i, inputs[i].PhonemeIDs, want)
			}
		}
	}
}

// TestReadJSONL_ContextCancelledDuringSelectSend verifies that when ctx is
// canceled while the producer goroutine is blocked on `inputCh <- input`
// (because the consumer is slow), it exits via the `<-ctx.Done()` branch
// at jsonl.go:91-95 instead of leaking. We use an unbuffered consumer and
// never read from inputCh to force the send to block.
func TestReadJSONL_ContextCancelledDuringSelectSend(t *testing.T) {
	// One valid line — the producer will scan it successfully and try to
	// send on inputCh, but we never receive from inputCh, so the send blocks.
	data := `{"phoneme_ids": [1, 2, 3]}` + "\n" +
		`{"phoneme_ids": [4, 5, 6]}` + "\n"

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	inputCh, errCh := ReadJSONL(ctx, strings.NewReader(data))

	// Receive only the first input, then cancel before draining the second.
	select {
	case <-inputCh:
	case <-time.After(2 * time.Second):
		t.Fatal("did not receive first input")
	}
	cancel() // producer is now blocked trying to send second input

	// inputCh and errCh must close after cancellation. Drain to confirm.
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		for range inputCh {
		}
		for range errCh {
		}
	}()

	select {
	case <-closed:
		// Producer honored ctx.Done() in the select.
	case <-time.After(2 * time.Second):
		t.Fatal("ReadJSONL goroutine did not exit after ctx cancellation in select-send")
	}
}

// ---------------------------------------------------------------------------
// SpeakerEmbedding in JSONL
// ---------------------------------------------------------------------------

func TestJSONLSpeakerEmbedding(t *testing.T) {
	line := []byte(`{"phoneme_ids": [1, 2, 3], "speaker_embedding": [0.1, 0.2, 0.3]}`)
	input, err := ParseJSONLLine(line)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(input.SpeakerEmbedding) != 3 {
		t.Fatalf("SpeakerEmbedding length: expected 3, got %d", len(input.SpeakerEmbedding))
	}

	wantEmb := []float32{0.1, 0.2, 0.3}
	for i, v := range wantEmb {
		if input.SpeakerEmbedding[i] != v {
			t.Errorf("SpeakerEmbedding[%d]: expected %v, got %v", i, v, input.SpeakerEmbedding[i])
		}
	}

	defaults := SynthesisOptions{SpeakerID: 0, NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5}
	req := input.ToSynthesisRequest(defaults)
	if req == nil {
		t.Fatal("expected non-nil SynthesisRequest")
	}
	if len(req.SpeakerEmbedding) != 3 {
		t.Fatalf("req.SpeakerEmbedding length: expected 3, got %d", len(req.SpeakerEmbedding))
	}
	for i, v := range wantEmb {
		if req.SpeakerEmbedding[i] != v {
			t.Errorf("req.SpeakerEmbedding[%d]: expected %v, got %v", i, v, req.SpeakerEmbedding[i])
		}
	}
}

func TestJSONLNoSpeakerEmbedding(t *testing.T) {
	line := []byte(`{"phoneme_ids": [1, 2, 3], "speaker_id": 1}`)
	input, err := ParseJSONLLine(line)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(input.SpeakerEmbedding) != 0 {
		t.Errorf("SpeakerEmbedding: expected nil/empty, got %v", input.SpeakerEmbedding)
	}

	defaults := SynthesisOptions{SpeakerID: 0, NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5}
	req := input.ToSynthesisRequest(defaults)
	if req == nil {
		t.Fatal("expected non-nil SynthesisRequest")
	}
	if len(req.SpeakerEmbedding) != 0 {
		t.Errorf("req.SpeakerEmbedding: expected nil/empty, got %v", req.SpeakerEmbedding)
	}
}

// ---------------------------------------------------------------------------
// ToSynthesisRequest
// ---------------------------------------------------------------------------

func TestJSONLInput_ToSynthesisRequest(t *testing.T) {
	defaults := SynthesisOptions{
		SpeakerID:   5,
		NoiseScale:  0.4,
		LengthScale: 1.0,
		NoiseW:      0.5,
	}

	t.Run("phoneme_ids with overrides", func(t *testing.T) {
		sid := int64(3)
		lid := int64(1)
		input := &JSONLInput{
			PhonemeIDs: []int64{1, 2, 3},
			SpeakerID:  &sid,
			LanguageID: &lid,
		}

		req := input.ToSynthesisRequest(defaults)
		if req == nil {
			t.Fatal("expected non-nil request")
		}
		if req.SpeakerID != 3 {
			t.Errorf("SpeakerID: expected 3, got %d", req.SpeakerID)
		}
		if req.LanguageID != 1 {
			t.Errorf("LanguageID: expected 1, got %d", req.LanguageID)
		}
		if req.NoiseScale != 0.4 {
			t.Errorf("NoiseScale: expected 0.4, got %f", req.NoiseScale)
		}
	})

	t.Run("phoneme_ids with defaults", func(t *testing.T) {
		input := &JSONLInput{
			PhonemeIDs: []int64{10, 20},
		}

		req := input.ToSynthesisRequest(defaults)
		if req == nil {
			t.Fatal("expected non-nil request")
		}
		if req.SpeakerID != 5 {
			t.Errorf("SpeakerID: expected default 5, got %d", req.SpeakerID)
		}
		if req.LanguageID != 0 {
			t.Errorf("LanguageID: expected default 0, got %d", req.LanguageID)
		}
	})

	t.Run("text mode returns nil", func(t *testing.T) {
		input := &JSONLInput{
			Text:     "hello",
			Language: "en",
		}

		req := input.ToSynthesisRequest(defaults)
		if req != nil {
			t.Error("expected nil for text-mode input")
		}
	})
}

// ---------------------------------------------------------------------------
// prosody_features element forms (Issue #1086)
// ---------------------------------------------------------------------------

// jsonlProsodyCasesFixture is shared by every runtime that reads JSONL.
// Spec: docs/spec/inference-input-contract.toml [prosody_features.jsonl].
const jsonlProsodyCasesFixture = "tests/fixtures/phoneme_input/jsonl_prosody_cases.json"

type jsonlProsodyCases struct {
	PhonemeIDs []int64 `json:"phoneme_ids"`
	Valid      []struct {
		Name     string     `json:"name"`
		Line     string     `json:"line"`
		Expected [][3]int64 `json:"expected"`
	} `json:"valid"`
	Invalid []struct {
		Name      string `json:"name"`
		Line      string `json:"line"`
		ErrorCode string `json:"error_code"`
	} `json:"invalid"`
}

func loadJSONLProsodyCases(t *testing.T) jsonlProsodyCases {
	t.Helper()
	var f jsonlProsodyCases
	readInlineRepoJSON(t, jsonlProsodyCasesFixture, &f)
	if len(f.Valid) == 0 || len(f.Invalid) == 0 {
		t.Fatalf("%s: no cases", jsonlProsodyCasesFixture)
	}
	return f
}

// TestParseJSONLLine_ProsodyFixtureValid decodes every valid line of the
// shared fixture: object, array and null elements (mixed within one line)
// all yield the same (T, 3) rows; a missing or null field yields nil.
func TestParseJSONLLine_ProsodyFixtureValid(t *testing.T) {
	f := loadJSONLProsodyCases(t)
	for _, c := range f.Valid {
		t.Run(c.Name, func(t *testing.T) {
			input, err := ParseJSONLLine([]byte(c.Line))
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if c.Expected == nil {
				if input.ProsodyFeatures != nil {
					t.Fatalf("prosody_features: expected nil (no prosody), got %v", input.ProsodyFeatures)
				}
				return
			}
			if len(input.ProsodyFeatures) != len(c.Expected) {
				t.Fatalf("prosody_features: expected %d rows, got %d (%v)",
					len(c.Expected), len(input.ProsodyFeatures), input.ProsodyFeatures)
			}
			for i, want := range c.Expected {
				if input.ProsodyFeatures[i] != want {
					t.Errorf("prosody_features[%d]: expected %v, got %v", i, want, input.ProsodyFeatures[i])
				}
			}
		})
	}
}

// TestParseJSONLLine_ProsodyFixtureInvalid rejects every invalid line of the
// shared fixture at parse time with the contract's prefix and error code.
func TestParseJSONLLine_ProsodyFixtureInvalid(t *testing.T) {
	f := loadJSONLProsodyCases(t)
	for _, c := range f.Invalid {
		t.Run(c.Name, func(t *testing.T) {
			_, err := ParseJSONLLine([]byte(c.Line))
			if err == nil {
				t.Fatalf("expected error with code %q, got nil", c.ErrorCode)
			}
			msg := err.Error()
			if !strings.HasPrefix(msg, "piper-plus: prosody_features: ") {
				t.Errorf("error %q should start with %q", msg, "piper-plus: prosody_features: ")
			}
			if !strings.Contains(msg, c.ErrorCode) {
				t.Errorf("error %q should contain code %q", msg, c.ErrorCode)
			}
		})
	}
}

// TestReadJSONL_ProsodyFixtureInvalid checks that the streaming reader
// surfaces the same coded error as ParseJSONLLine.
func TestReadJSONL_ProsodyFixtureInvalid(t *testing.T) {
	f := loadJSONLProsodyCases(t)
	c := f.Invalid[0]
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	inputCh, errCh := ReadJSONL(ctx, strings.NewReader(c.Line+"\n"))
	for range inputCh {
		t.Fatal("no input expected for an invalid prosody line")
	}
	err := <-errCh
	if err == nil || !strings.Contains(err.Error(), c.ErrorCode) {
		t.Fatalf("expected error containing %q, got %v", c.ErrorCode, err)
	}
}

// TestParseJSONLLine_ProsodyIgnoredOnTextLine: a text line derives prosody
// from G2P, so the field is ignored there, even when it is malformed.
func TestParseJSONLLine_ProsodyIgnoredOnTextLine(t *testing.T) {
	for _, line := range []string{
		`{"text": "hello", "prosody_features": [[1, 2, 3]]}`,
		`{"text": "hello", "prosody_features": "bogus"}`,
		`{"text": "hello", "prosody_features": [[1, 2]]}`,
	} {
		input, err := ParseJSONLLine([]byte(line))
		if err != nil {
			t.Fatalf("%s: unexpected error: %v", line, err)
		}
		if input.ProsodyFeatures != nil {
			t.Errorf("%s: prosody_features should be ignored, got %v", line, input.ProsodyFeatures)
		}
	}
}

// TestParseJSONLLine_ProsodyEmptyListIsTimeDimError: an empty list is a
// list with the wrong element count, not "no prosody".
func TestParseJSONLLine_ProsodyEmptyListIsTimeDimError(t *testing.T) {
	_, err := ParseJSONLLine([]byte(`{"phoneme_ids": [1, 2, 3], "prosody_features": []}`))
	if err == nil || !strings.Contains(err.Error(), "wrong-shape-time-dim") {
		t.Fatalf("expected wrong-shape-time-dim, got %v", err)
	}
}

// TestParseJSONLLine_ProsodyPaddedWithZeroRows: Strategy A short-text
// padding inserts zero rows alongside the pad ids, keeping the JSONL rows at
// BOS, body and EOS.
func TestParseJSONLLine_ProsodyPaddedWithZeroRows(t *testing.T) {
	f := loadJSONLProsodyCases(t)
	input, err := ParseJSONLLine([]byte(f.Valid[0].Line))
	if err != nil {
		t.Fatal(err)
	}
	req := input.ToSynthesisRequest(SynthesisOptions{})
	ids, padded, front, back := padPhonemeIDs(req.PhonemeIDs)
	if !padded {
		t.Fatalf("fixture ids (%d) should be short enough for Strategy A", len(req.PhonemeIDs))
	}
	got := padProsodyFeatures(req.ProsodyFeatures, len(req.PhonemeIDs), len(ids))
	if len(got) != len(ids) {
		t.Fatalf("padded prosody has %d rows for %d ids", len(got), len(ids))
	}
	orig := req.ProsodyFeatures
	want := append([][3]int64{orig[0]}, make([][3]int64, front)...)
	want = append(want, orig[1:len(orig)-1]...)
	want = append(want, make([][3]int64, back)...)
	want = append(want, orig[len(orig)-1])
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("padded prosody[%d]: expected %v, got %v", i, want[i], got[i])
		}
	}
}

// TestParseJSONLLine_ProsodyErrorType exposes the code through
// *ProsodyFeaturesError so callers can branch without matching strings.
func TestParseJSONLLine_ProsodyErrorType(t *testing.T) {
	f := loadJSONLProsodyCases(t)
	for _, c := range f.Invalid {
		_, err := ParseJSONLLine([]byte(c.Line))
		var perr *ProsodyFeaturesError
		if !errors.As(err, &perr) {
			t.Errorf("%s: error %v is not a *ProsodyFeaturesError", c.Name, err)
			continue
		}
		if perr.Code != c.ErrorCode {
			t.Errorf("%s: Code = %q, want %q", c.Name, perr.Code, c.ErrorCode)
		}
	}
}

// speaker_id / language_id in a JSONL line are JSON integers >= 0
// (docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_ids]): a string, a
// float, a boolean or another type is "wrong-dtype", a negative integer is
// "out-of-range", null or a missing key is "not given". Text and phoneme_ids
// lines, ParseJSONLLine and ReadJSONL all decode through UnmarshalJSON.
func TestParseJSONLLine_IDTypes(t *testing.T) {
	for _, field := range []string{"speaker_id", "language_id"} {
		for _, body := range []string{`"phoneme_ids": [1, 4, 2]`, `"text": "hello"`} {
			for _, tc := range []struct {
				value string
				code  string // "" = accepted
				want  *int64
			}{
				{`0`, "", ptrInt64(0)},
				{`3`, "", ptrInt64(3)},
				{`-0`, "", ptrInt64(0)},
				{`null`, "", nil},
				{`"1"`, JSONLIDErrWrongDtype, nil},
				{`""`, JSONLIDErrWrongDtype, nil},
				{`1.0`, JSONLIDErrWrongDtype, nil},
				{`1.5`, JSONLIDErrWrongDtype, nil},
				{`1e2`, JSONLIDErrWrongDtype, nil},
				{`true`, JSONLIDErrWrongDtype, nil},
				{`false`, JSONLIDErrWrongDtype, nil},
				{`[1]`, JSONLIDErrWrongDtype, nil},
				{`{"id": 1}`, JSONLIDErrWrongDtype, nil},
				{`-1`, JSONLIDErrOutOfRange, nil},
				{`-1.5`, JSONLIDErrWrongDtype, nil},
				{`99999999999999999999`, JSONLIDErrOutOfRange, nil},
			} {
				line := fmt.Sprintf(`{%s, %q: %s}`, body, field, tc.value)
				input, err := ParseJSONLLine([]byte(line))
				if tc.code == "" {
					if err != nil {
						t.Errorf("%s: unexpected error %v", line, err)
						continue
					}
					got := input.SpeakerID
					if field == "language_id" {
						got = input.LanguageID
					}
					if (got == nil) != (tc.want == nil) || (got != nil && *got != *tc.want) {
						t.Errorf("%s: %s = %v, want %v", line, field, fmtPtr(got), fmtPtr(tc.want))
					}
					continue
				}
				prefix := "piper-plus: " + field + ": " + tc.code
				if err == nil || !strings.HasPrefix(err.Error(), prefix) {
					t.Errorf("%s: err = %v, want a message starting with %q", line, err, prefix)
				}
				var iderr *JSONLIDError
				if !errors.As(err, &iderr) || iderr.Field != field || iderr.Code != tc.code {
					t.Errorf("%s: err = %#v, want *JSONLIDError{%s, %s}", line, err, field, tc.code)
				}
				// The library reader reports the same error.
				inCh, errCh := ReadJSONL(context.Background(), strings.NewReader(line+"\n"))
				for range inCh { // drain, so the reader can finish
				}
				if rerr := <-errCh; rerr == nil || !strings.Contains(rerr.Error(), prefix) {
					t.Errorf("ReadJSONL(%s): err = %v, want %q", line, rerr, prefix)
				}
			}
		}
	}
	// A missing key is "not given".
	input, err := ParseJSONLLine([]byte(`{"phoneme_ids": [1, 4, 2]}`))
	if err != nil || input.SpeakerID != nil || input.LanguageID != nil {
		t.Errorf("missing keys: input=%+v err=%v, want nil ids", input, err)
	}
}

func ptrInt64(v int64) *int64 { return &v }

func fmtPtr(p *int64) string {
	if p == nil {
		return "<nil>"
	}
	return fmt.Sprint(*p)
}
