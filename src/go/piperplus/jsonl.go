package piperplus

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// JSONLInput represents a single JSONL input line.
//
// prosody_features holds one A1/A2/A3 entry per phoneme id. Each entry may be
// an object {"a1":..,"a2":..,"a3":..} (unknown keys ignored), an array
// [a1, a2, a3], or null (= [0, 0, 0]); the forms may be mixed within a line.
// A missing or null field means no prosody. The field is validated when the
// line is decoded (see ProsodyFeaturesError) and ignored on text lines.
// Spec: docs/spec/inference-input-contract.toml [prosody_features.jsonl].
type JSONLInput struct {
	// Direct phoneme ID input
	PhonemeIDs      []int64    `json:"phoneme_ids,omitempty"`
	ProsodyFeatures [][3]int64 `json:"prosody_features,omitempty"`

	// Text input (requires phonemizer)
	Text     string `json:"text,omitempty"`
	Language string `json:"language,omitempty"`

	// Shared options
	SpeakerID        *int64    `json:"speaker_id,omitempty"`
	LanguageID       *int64    `json:"language_id,omitempty"`
	OutputFile       string    `json:"output_file,omitempty"`
	SpeakerEmbedding []float32 `json:"speaker_embedding,omitempty"`
}

// Error codes for prosody_features in JSONL input
// (docs/spec/inference-input-contract.toml [prosody_features.error_codes]).
const (
	ProsodyErrNotAList             = "not-a-list"
	ProsodyErrWrongShapeTimeDim    = "wrong-shape-time-dim"
	ProsodyErrWrongShapeFeatureDim = "wrong-shape-feature-dim"
	ProsodyErrInvalidElement       = "invalid-element"
)

// ProsodyFeaturesError reports a malformed prosody_features field in a JSONL
// line, or (code ProsodyErrWrongShapeTimeDim) a SynthesisRequest whose
// ProsodyFeatures do not have one row per phoneme ID
// (SynthesisRequest.Validate). Code is one of the ProsodyErr* constants.
type ProsodyFeaturesError struct {
	Code   string
	Detail string
}

func (e *ProsodyFeaturesError) Error() string {
	if e.Detail == "" {
		return "piper-plus: prosody_features: " + e.Code
	}
	return fmt.Sprintf("piper-plus: prosody_features: %s (%s)", e.Code, e.Detail)
}

// UnmarshalJSON decodes a JSONL line. prosody_features accepts the object,
// array and null element forms and must have one element per phoneme id; it
// is ignored when the line has no phoneme_ids (text lines).
func (j *JSONLInput) UnmarshalJSON(data []byte) error {
	type plain JSONLInput // no methods: avoids recursing into UnmarshalJSON
	var aux struct {
		plain
		ProsodyFeatures json.RawMessage `json:"prosody_features,omitempty"`
		SpeakerID       json.RawMessage `json:"speaker_id,omitempty"`
		LanguageID      json.RawMessage `json:"language_id,omitempty"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	*j = JSONLInput(aux.plain)
	j.ProsodyFeatures = nil
	var err error
	if j.SpeakerID, err = parseJSONLID("speaker_id", aux.SpeakerID); err != nil {
		return err
	}
	if j.LanguageID, err = parseJSONLID("language_id", aux.LanguageID); err != nil {
		return err
	}
	if len(j.PhonemeIDs) == 0 {
		return nil
	}
	prosody, err := parseJSONLProsody(aux.ProsodyFeatures, len(j.PhonemeIDs))
	if err != nil {
		return err
	}
	j.ProsodyFeatures = prosody
	return nil
}

// Error codes for speaker_id / language_id in JSONL input
// (docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_ids]).
const (
	JSONLIDErrWrongDtype = "wrong-dtype"
	JSONLIDErrOutOfRange = "out-of-range"
)

// JSONLIDError reports a speaker_id or language_id in a JSONL line that is
// not a JSON integer >= 0: a string ("1"), a float, a boolean or another
// type (JSONLIDErrWrongDtype), or a negative integer (JSONLIDErrOutOfRange).
// Its message starts with "piper-plus: <field>: <code>".
//
// [VoiceConfig.CheckLanguageID] also returns it, with code
// JSONLIDErrOutOfRange and Want naming the IDs the model takes, for a
// language_id outside the model's languages.
type JSONLIDError struct {
	Field string // "speaker_id" or "language_id"
	Code  string // JSONLIDErrWrongDtype or JSONLIDErrOutOfRange
	Value string // the JSON value as written
	// Want says what the field takes; "" means "want a JSON integer >= 0".
	Want string
}

func (e *JSONLIDError) Error() string {
	want := e.Want
	if want == "" {
		want = "want a JSON integer >= 0"
	}
	return fmt.Sprintf("piper-plus: %s: %s (%s; %s)", e.Field, e.Code, e.Value, want)
}

// parseJSONLID reads a JSONL speaker_id / language_id: a JSON integer >= 0.
// A missing key or null means "not given" (nil).
func parseJSONLID(field string, raw json.RawMessage) (*int64, error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	text := string(raw)
	digits := strings.TrimPrefix(text, "-")
	if digits == "" || strings.Trim(digits, "0123456789") != "" {
		// A string, a float (1.0, 1e3), a boolean, an array or an object.
		return nil, &JSONLIDError{Field: field, Code: JSONLIDErrWrongDtype, Value: text}
	}
	if strings.HasPrefix(text, "-") {
		if strings.Trim(digits, "0") == "" {
			zero := int64(0) // -0 is the integer 0
			return &zero, nil
		}
		return nil, &JSONLIDError{Field: field, Code: JSONLIDErrOutOfRange, Value: text}
	}
	n, err := strconv.ParseInt(digits, 10, 64)
	if err != nil {
		// Larger than int64: an integer, but no id can be that large.
		return nil, &JSONLIDError{Field: field, Code: JSONLIDErrOutOfRange, Value: text}
	}
	return &n, nil
}

// parseJSONLProsody decodes the raw prosody_features value of a phoneme_ids
// line. It returns nil for a missing or null field.
func parseJSONLProsody(raw json.RawMessage, phonemeLen int) ([][3]int64, error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	if raw[0] != '[' {
		return nil, &ProsodyFeaturesError{
			Code:   ProsodyErrNotAList,
			Detail: "expected an array of [a1, a2, a3] / {\"a1\",\"a2\",\"a3\"} / null",
		}
	}
	var elems []json.RawMessage
	if err := json.Unmarshal(raw, &elems); err != nil {
		return nil, &ProsodyFeaturesError{Code: ProsodyErrNotAList, Detail: err.Error()}
	}
	if len(elems) != phonemeLen {
		return nil, &ProsodyFeaturesError{
			Code:   ProsodyErrWrongShapeTimeDim,
			Detail: fmt.Sprintf("%d elements for %d phoneme_ids", len(elems), phonemeLen),
		}
	}
	out := make([][3]int64, len(elems))
	for i, elem := range elems {
		row, err := parseJSONLProsodyElement(bytes.TrimSpace(elem), i)
		if err != nil {
			return nil, err
		}
		out[i] = row
	}
	return out, nil
}

func parseJSONLProsodyElement(elem json.RawMessage, index int) ([3]int64, error) {
	var row [3]int64
	invalid := func(detail string) error {
		return &ProsodyFeaturesError{
			Code:   ProsodyErrInvalidElement,
			Detail: fmt.Sprintf("element %d: %s", index, detail),
		}
	}
	switch {
	case string(elem) == "null":
		return row, nil
	case len(elem) > 0 && elem[0] == '[':
		var items []json.RawMessage
		if err := json.Unmarshal(elem, &items); err != nil {
			return row, invalid(err.Error())
		}
		if len(items) != 3 {
			return row, &ProsodyFeaturesError{
				Code:   ProsodyErrWrongShapeFeatureDim,
				Detail: fmt.Sprintf("element %d has %d items, expected 3", index, len(items)),
			}
		}
		for k, item := range items {
			v, ok := parseJSONLProsodyInt(item)
			if !ok {
				return row, invalid(fmt.Sprintf("item %d is not an integer: %s", k, item))
			}
			row[k] = v
		}
		return row, nil
	case len(elem) > 0 && elem[0] == '{':
		var obj map[string]json.RawMessage
		if err := json.Unmarshal(elem, &obj); err != nil {
			return row, invalid(err.Error())
		}
		for k, key := range [3]string{"a1", "a2", "a3"} {
			item, present := obj[key]
			if !present {
				return row, invalid("missing key " + key)
			}
			v, ok := parseJSONLProsodyInt(item)
			if !ok {
				return row, invalid(fmt.Sprintf("%s is not an integer: %s", key, item))
			}
			row[k] = v
		}
		return row, nil
	default:
		return row, invalid(fmt.Sprintf("expected an object, [a1, a2, a3] or null, got %s", elem))
	}
}

// parseJSONLProsodyInt accepts a JSON number written as an integer literal
// (no fraction or exponent); strings, booleans and null are rejected.
func parseJSONLProsodyInt(raw json.RawMessage) (int64, bool) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || (raw[0] != '-' && (raw[0] < '0' || raw[0] > '9')) {
		return 0, false
	}
	v, err := strconv.ParseInt(string(raw), 10, 64)
	return v, err == nil
}

// ParseJSONLLine parses a single JSONL line.
// Returns an error for invalid JSON, when neither phoneme_ids nor text is set,
// or for a malformed prosody_features field (*ProsodyFeaturesError, whose
// message starts with "piper-plus: prosody_features: " and carries the code).
func ParseJSONLLine(line []byte) (*JSONLInput, error) {
	var input JSONLInput
	if err := json.Unmarshal(line, &input); err != nil {
		var perr *ProsodyFeaturesError
		var iderr *JSONLIDError
		if errors.As(err, &perr) || errors.As(err, &iderr) {
			return nil, err
		}
		return nil, fmt.Errorf("piperplus: invalid JSON: %w", err)
	}
	if len(input.PhonemeIDs) == 0 && input.Text == "" {
		return nil, fmt.Errorf("piperplus: JSONL line must contain phoneme_ids or text")
	}
	for i, id := range input.PhonemeIDs {
		if id < 0 {
			return nil, fmt.Errorf("piperplus: negative phoneme_id at index %d: %d", i, id)
		}
	}
	return &input, nil
}

// ReadJSONL reads JSONL from an io.Reader, returning channels for parsed inputs
// and errors. Both channels are closed when the reader is exhausted or ctx is
// canceled. Empty lines and lines starting with "//" are skipped.
//
// By default, the first parse error stops processing. Use ContinueOnError to
// send errors on errCh and keep reading subsequent lines instead.
// nolint:gocyclo // ReadJSONL は context cancel / err 配信 / continue-on-error /
// scanner buffer 拡張など制御フロー的に必要な分岐を集約しているため複雑度 16。
// 分割すると channel 所有関係が分散して読みにくくなるため、Wave 後段で必要に
// なれば内部 helper 関数に切り出す方針で別 PR 化予定。
func ReadJSONL(ctx context.Context, r io.Reader, opts ...JSONLOption) (<-chan *JSONLInput, <-chan error) {
	cfg := jsonlConfig{}
	for _, o := range opts {
		o(&cfg)
	}

	inputCh := make(chan *JSONLInput)
	errCh := make(chan error, 64)

	go func() {
		defer close(inputCh)
		defer close(errCh)

		scanner := bufio.NewScanner(r)
		scanner.Buffer(make([]byte, 0, 64*1024), 1*1024*1024) // max 1 MB per line
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line == "" || strings.HasPrefix(line, "//") {
				continue
			}

			input, err := ParseJSONLLine([]byte(line))
			if err != nil {
				if cfg.continueOnError {
					select {
					case errCh <- err:
					case <-ctx.Done():
						return
					}
					continue
				}
				select {
				case errCh <- err:
				case <-ctx.Done():
					return
				}
				return
			}

			select {
			case inputCh <- input:
			case <-ctx.Done():
				return
			}
		}

		if err := scanner.Err(); err != nil {
			select {
			case errCh <- fmt.Errorf("piperplus: read error: %w", err):
			case <-ctx.Done():
			}
		}
	}()

	return inputCh, errCh
}

// jsonlConfig holds configuration for ReadJSONL.
type jsonlConfig struct {
	continueOnError bool
}

// JSONLOption configures ReadJSONL behavior.
type JSONLOption func(*jsonlConfig)

// ContinueOnError makes ReadJSONL skip lines that fail to parse instead of
// stopping. Parse errors are still sent on the error channel.
func ContinueOnError() JSONLOption {
	return func(c *jsonlConfig) {
		c.continueOnError = true
	}
}

// ToSynthesisRequest converts JSONLInput to a SynthesisRequest.
// Returns nil if the input uses text mode (needs phonemization first).
//
// language_id is copied as it is: ToSynthesisRequest has no model to check it
// against, and SynthesizeFromIDs feeds the request's LanguageID unchanged.
// Pass it through [Voice.ResolveInputLanguageID] first, as the CLI does, to
// apply the language rules of docs/spec/cli-flag-contract.toml
// [language_resolution] (an ID outside the model's languages is an error; a
// model without a language_id_map warns and feeds lid 0).
// Fields not set on the JSONLInput fall back to the provided defaults; pass
// ResolveSynthesisOptions(voice.Config(), opts...) so the scales follow the
// config's "inference" section as Synthesize does (#1071).
func (j *JSONLInput) ToSynthesisRequest(defaults SynthesisOptions) *SynthesisRequest {
	if len(j.PhonemeIDs) == 0 {
		return nil
	}

	req := &SynthesisRequest{
		PhonemeIDs:      j.PhonemeIDs,
		SpeakerID:       defaults.SpeakerID,
		NoiseScale:      defaults.NoiseScale,
		LengthScale:     defaults.LengthScale,
		NoiseW:          defaults.NoiseW,
		ProsodyFeatures: j.ProsodyFeatures,
	}

	if j.SpeakerID != nil {
		req.SpeakerID = *j.SpeakerID
	}
	if j.LanguageID != nil {
		req.LanguageID = *j.LanguageID
	}
	if len(j.SpeakerEmbedding) > 0 {
		req.SpeakerEmbedding = j.SpeakerEmbedding
	}

	return req
}
