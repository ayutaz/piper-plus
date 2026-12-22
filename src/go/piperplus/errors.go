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
	// speaker_embedding_dim is 0 or negative.
	SpeakerEmbeddingErrInvalidConfigDim = "invalid-config-dim"
)

// SpeakerEmbeddingError reports a speaker_embedding width problem. Its
// message is "piper-plus: speaker_embedding: <code> (<detail>)".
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
