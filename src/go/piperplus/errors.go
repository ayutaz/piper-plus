package piperplus

import (
	"errors"
	"fmt"
)

// Compile-time interface checks — ensure all error types satisfy the error interface.
var (
	_ error = (*ModelLoadError)(nil)
	_ error = (*ConfigError)(nil)
	_ error = (*InferenceError)(nil)
	_ error = (*PhonemeError)(nil)
	_ error = (*PhonemeIDNotFoundError)(nil)
	_ error = (*OutputDtypeError)(nil)
	_ error = (*OutputMissingError)(nil)
	_ error = (*SpeakerEmbeddingError)(nil)
	_ error = (*JSONLIDError)(nil)
	_ error = (*DurationsError)(nil)
	_ error = (*SpeakerEmbeddingFileError)(nil)
)

// Sentinel errors.
var (
	ErrModelClosed     = errors.New("piperplus: voice is closed")
	ErrEmptyText       = errors.New("piperplus: empty text")
	ErrEmptyPhonemeIDs = errors.New("piperplus: empty phoneme_ids")
	ErrUnsupportedLang = errors.New("piperplus: unsupported language")
)

// ModelLoadError indicates a model loading failure.
type ModelLoadError struct {
	Path string
	Err  error
}

func (e *ModelLoadError) Error() string {
	return fmt.Sprintf("piperplus: failed to load model %q: %v", e.Path, e.Err)
}

func (e *ModelLoadError) Unwrap() error {
	return e.Err
}

// ConfigError indicates a configuration file error.
type ConfigError struct {
	Path string
	Err  error
}

func (e *ConfigError) Error() string {
	return fmt.Sprintf("piperplus: config error %q: %v", e.Path, e.Err)
}

func (e *ConfigError) Unwrap() error {
	return e.Err
}

// InferenceError indicates an ONNX inference error.
type InferenceError struct {
	Msg string
	Err error
	// RunFailed is true when ONNX Runtime's run of the model failed (Err is
	// ONNX Runtime's error), as opposed to building the inputs or the run
	// options. The CLI prints it as "piper-plus: inference: run-failed"
	// (docs/spec/output-file-contract.toml [error_line]).
	RunFailed bool
}

func (e *InferenceError) Error() string {
	if e.Err == nil {
		return fmt.Sprintf("piperplus: inference error: %s", e.Msg)
	}
	return fmt.Sprintf("piperplus: inference error: %s: %v", e.Msg, e.Err)
}

func (e *InferenceError) Unwrap() error {
	return e.Err
}

// PhonemeError indicates a phonemization error.
// It intentionally does not implement Unwrap because it carries descriptive
// fields (Phoneme, Language, Msg) rather than wrapping an underlying error.
type PhonemeError struct {
	Phoneme  string
	Language string
	Msg      string
}

func (e *PhonemeError) Error() string {
	return fmt.Sprintf("piperplus: phoneme error [%s/%s]: %s", e.Language, e.Phoneme, e.Msg)
}

// PhonemeIDNotFoundError indicates a missing phoneme in the ID map.
type PhonemeIDNotFoundError struct {
	Token string
}

func (e *PhonemeIDNotFoundError) Error() string {
	return fmt.Sprintf("piperplus: phoneme ID not found for token %q", e.Token)
}

// OutputDtypeError reports a model whose audio output is not float32
// (docs/spec/onnx-io-signature.toml [runtime_feed] audio_dtype). The runtime
// refuses it instead of reinterpreting the bytes. Its message starts with
// "piper-plus: output: wrong-dtype".
type OutputDtypeError struct {
	Output string // output name, "output"
	Dtype  string // the element type found, e.g. "float16"
}

func (e *OutputDtypeError) Error() string {
	return fmt.Sprintf("piper-plus: output: wrong-dtype (%q is %s, want float32)", e.Output, e.Dtype)
}

// OutputMissingError reports a model with no output named "output" (the
// audio; docs/spec/onnx-io-signature.toml [runtime_feed]
// audio_missing_error). No other output is read as the audio. Its message
// starts with "piper-plus: output: missing".
type OutputMissingError struct {
	Outputs []string // the outputs the graph declares
}

func (e *OutputMissingError) Error() string {
	return fmt.Sprintf("piper-plus: output: missing (no output named %q; the model declares %v)",
		audioOutputName, e.Outputs)
}

// Speaker embedding error codes (docs/spec/inference-input-contract.toml
// [speaker_embedding.error_codes]).
const (
	// SpeakerEmbeddingErrWrongDim: the caller's embedding is not as wide as
	// the width resolved when the voice was loaded.
	SpeakerEmbeddingErrWrongDim = "wrong-dim"
	// SpeakerEmbeddingErrConfigDimMismatch: config.json's
	// speaker_embedding_dim differs from the static width the graph declares.
	SpeakerEmbeddingErrConfigDimMismatch = "config-dim-mismatch"
	// SpeakerEmbeddingErrDimUnknown: the graph's width is dynamic and
	// config.json has no speaker_embedding_dim.
	SpeakerEmbeddingErrDimUnknown = "dim-unknown"
	// SpeakerEmbeddingErrInvalidConfigDim: config.json's
	// speaker_embedding_dim is not a positive JSON integer.
	SpeakerEmbeddingErrInvalidConfigDim = "invalid-config-dim"
)

// SpeakerEmbeddingError reports a speaker_embedding width problem. Its
// message is "piper-plus: speaker_embedding: <code> (<detail>)". A caller
// embedding of the wrong width (SpeakerEmbeddingErrWrongDim) is returned
// before the session runs; the other codes fail LoadVoice.
type SpeakerEmbeddingError struct {
	Code   string
	Detail string
}

func (e *SpeakerEmbeddingError) Error() string {
	if e.Detail == "" {
		return "piper-plus: speaker_embedding: " + e.Code
	}
	return fmt.Sprintf("piper-plus: speaker_embedding: %s (%s)", e.Code, e.Detail)
}

// durationsDtypeWarning starts the warning logged when the durations output
// is not float32: the synthesis goes on and the durations are treated as
// absent (docs/spec/onnx-io-signature.toml [runtime_feed]
// durations_dtype_warning).
const durationsDtypeWarning = "piper-plus: durations: wrong-dtype"

// Codes of a *DurationsError.
const (
	DurationsErrWrongDtype  = "wrong-dtype" // the durations output is not float32
	DurationsErrMissing     = "missing"     // the model has no durations output
	DurationsErrUnavailable = "unavailable" // this synthesis has no aligned durations
)

// DurationsError says why no durations (and so no phoneme timing) are
// available. Its message starts with "piper-plus: durations: <code>".
type DurationsError struct {
	Code   string
	Detail string
}

func (e *DurationsError) Error() string {
	return fmt.Sprintf("piper-plus: durations: %s (%s)", e.Code, e.Detail)
}
