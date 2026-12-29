package piperplus

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"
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
	_ error = (*PhonemeIDsError)(nil)
	_ error = (*JSONLLineError)(nil)
	_ error = (*LanguageCodeError)(nil)
	_ error = (*InputFileError)(nil)
)

// Sentinel errors.
var (
	ErrModelClosed     = errors.New("piperplus: voice is closed")
	ErrEmptyText       = errors.New("piperplus: empty text")
	ErrEmptyPhonemeIDs = errors.New("piperplus: empty phoneme_ids")
	ErrUnsupportedLang = errors.New("piperplus: unsupported language")
)

// Codes of a *ModelLoadError for the model file itself
// (docs/spec/inference-input-contract.toml [model_file.error_codes]).
const (
	ModelErrMissing     = "missing"      // no file at the model path
	ModelErrInvalidONNX = "invalid-onnx" // ONNX Runtime cannot read the file as a model
)

// ModelLoadError indicates a model loading failure. When Code is set (one
// of the ModelErr* constants) the message is the contract line
// "piper-plus: model: <code> (<path>: <reason>)".
type ModelLoadError struct {
	Path string
	Err  error
	Code string
}

func (e *ModelLoadError) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("piper-plus: model: %s (%s: %v)", e.Code, e.Path, e.Err)
	}
	return fmt.Sprintf("piperplus: failed to load model %q: %v", e.Path, e.Err)
}

func (e *ModelLoadError) Unwrap() error {
	return e.Err
}

// Codes of a *ConfigError for reading config.json
// (docs/spec/inference-input-contract.toml [config_file.error_codes]).
const (
	ConfigErrInvalidJSON  = "invalid-json"  // not JSON, or the top level is not an object
	ConfigErrUnreadable   = "unreadable"    // the path exists but cannot be read (a directory, no permission)
	ConfigErrMissing      = "missing"       // no file at the path, or none beside the model
	ConfigErrMissingField = "missing-field" // a required field (phoneme_id_map) is absent or empty
	ConfigErrWrongDtype   = "wrong-dtype"   // a checked key's value has the wrong JSON type
	ConfigErrOutOfRange   = "out-of-range"  // a checked key's integer is outside its range
	// ConfigErrPhonemeIDAliases is an invalid phoneme_id_aliases
	// (docs/spec/phoneme-alias-contract.toml [config]).
	ConfigErrPhonemeIDAliases = "phoneme_id_aliases"
)

// ErrConfigWrongDtype and ErrConfigOutOfRange match (errors.Is) a
// *ConfigError of code ConfigErrWrongDtype / ConfigErrOutOfRange: a
// config.json value of the wrong JSON type, or an integer outside its
// range (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]).
var (
	ErrConfigWrongDtype = errors.New("piper-plus: config: wrong-dtype")
	ErrConfigOutOfRange = errors.New("piper-plus: config: out-of-range")
)

// ConfigError indicates a configuration file error. When Code is set (one
// of the ConfigErr* constants) the message is the contract line
// "piper-plus: config: <code> (<path>: <reason>)", or, for
// ConfigErrWrongDtype and ConfigErrOutOfRange,
// "piper-plus: config: <code> (<keypath> is <type or value>, expected ...) [<path>]".
type ConfigError struct {
	Path string
	Err  error
	Code string
}

func (e *ConfigError) Error() string {
	switch e.Code {
	case "":
		return fmt.Sprintf("piperplus: config error %q: %v", e.Path, e.Err)
	case ConfigErrWrongDtype, ConfigErrOutOfRange:
		return fmt.Sprintf("piper-plus: config: %s (%v) [%s]", e.Code, e.Err, e.Path)
	case ConfigErrPhonemeIDAliases:
		return fmt.Sprintf("piper-plus: config: %s: %v [%s]", e.Code, e.Err, e.Path)
	}
	return fmt.Sprintf("piper-plus: config: %s (%s: %v)", e.Code, e.Path, e.Err)
}

func (e *ConfigError) Unwrap() error {
	return e.Err
}

// Is matches ErrConfigWrongDtype / ErrConfigOutOfRange for the error of
// that code. The sentinels are not in the Unwrap chain, so the CLI's
// error line stays the *ConfigError's own line (path included).
func (e *ConfigError) Is(target error) bool {
	switch target {
	case ErrConfigWrongDtype:
		return e.Code == ConfigErrWrongDtype
	case ErrConfigOutOfRange:
		return e.Code == ConfigErrOutOfRange
	}
	return false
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
	// SpeakerEmbeddingErrWrongDtype: a JSONL speaker_embedding that is not
	// a flat array of finite JSON numbers (docs/spec/onnx-io-signature.toml
	// [runtime_feed.jsonl_speaker_embedding]).
	SpeakerEmbeddingErrWrongDtype = "wrong-dtype"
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

// Codes of a *PhonemeIDsError (docs/spec/inference-input-contract.toml
// [phoneme_ids.jsonl]).
const (
	PhonemeIDsErrWrongDtype = "wrong-dtype"  // not an array, or an element that is not a JSON integer
	PhonemeIDsErrMissing    = "missing"      // a JSONL line without phoneme_ids (or null) and without text
	PhonemeIDsErrOutOfRange = "out-of-range" // outside int64, negative, or >= the model's symbol count
	PhonemeIDsErrEmpty      = "empty"        // an empty array
)

// PhonemeIDsError reports phoneme IDs that cannot be fed: a JSONL
// phoneme_ids value of the wrong type, missing, empty or with an ID outside
// [0, symbol count). Its message is
// "piper-plus: phoneme_ids: <code> (<detail>)".
type PhonemeIDsError struct {
	Code   string
	Detail string
}

func (e *PhonemeIDsError) Error() string {
	return fmt.Sprintf("piper-plus: phoneme_ids: %s (%s)", e.Code, e.Detail)
}

// Codes of a *JSONLLineError (docs/spec/inference-input-contract.toml
// [jsonl.error_codes]).
const (
	JSONLErrInvalidJSON = "invalid-json" // the line is not JSON
	JSONLErrWrongDtype  = "wrong-dtype"  // the line's top level is not an object
	JSONLErrInvalidUTF8 = "invalid-utf8" // the line is not UTF-8
)

// JSONLLineError reports a JSONL line that is not a UTF-8 JSON object. Its
// message is "piper-plus: jsonl: <code> (<detail>)".
type JSONLLineError struct {
	Code   string
	Detail string
}

func (e *JSONLLineError) Error() string {
	return fmt.Sprintf("piper-plus: jsonl: %s (%s)", e.Code, e.Detail)
}

// LanguageCodeError reports a language code the model's language_id_map
// does not take (docs/spec/inference-input-contract.toml
// [language_id.error_codes] unknown-language-code). Its message is
// "piper-plus: language_id: unknown-language-code ("<code>"; available:
// ...)" and it wraps [ErrUnsupportedLang], so errors.Is(err,
// ErrUnsupportedLang) holds.
type LanguageCodeError struct {
	Code      string   // the code given
	Available []string // the codes the model takes
	// NoMap is true for a model without a language_id_map given a code no
	// phonemizer reads ([VoiceConfig.ResolveTextLanguageID]); Available is
	// then the codes the phonemizers read.
	NoMap bool
}

func (e *LanguageCodeError) Error() string {
	if e.NoMap {
		return fmt.Sprintf("piper-plus: language_id: unknown-language-code (%q; the model has no language_id_map and no phonemizer reads the code; codes read: %s)",
			e.Code, strings.Join(e.Available, ", "))
	}
	return fmt.Sprintf("piper-plus: language_id: unknown-language-code (%q; available: %s)",
		e.Code, strings.Join(e.Available, ", "))
}

func (e *LanguageCodeError) Unwrap() error { return ErrUnsupportedLang }

// Codes of an *InputFileError.
const (
	InputFileErrMissing = "missing" // no file at the path
)

// InputFileError reports a voice cloning file that is not there: Field is
// "speaker_audio" (the reference recording) or "speaker_encoder" (the
// speaker encoder model) (docs/spec/inference-input-contract.toml
// [speaker_audio] / [speaker_encoder]). Its message is
// "piper-plus: <field>: <code> (<path>: <reason>)".
type InputFileError struct {
	Field string
	Code  string
	Path  string
	Err   error
}

func (e *InputFileError) Error() string {
	return fmt.Sprintf("piper-plus: %s: %s (%s: %v)", e.Field, e.Code, e.Path, e.Err)
}

func (e *InputFileError) Unwrap() error { return e.Err }

// checkInputFile returns an *InputFileError (code InputFileErrMissing) when
// no file is at path.
func checkInputFile(field, path string) error {
	if _, err := os.Stat(path); err != nil && errors.Is(err, fs.ErrNotExist) {
		return &InputFileError{Field: field, Code: InputFileErrMissing, Path: path, Err: err}
	}
	return nil
}

// CheckSpeakerAudioFile returns an *InputFileError
// ("piper-plus: speaker_audio: missing") when no file is at path.
func CheckSpeakerAudioFile(path string) error { return checkInputFile("speaker_audio", path) }

// CheckSpeakerEncoderFile returns an *InputFileError
// ("piper-plus: speaker_encoder: missing") when no file is at path.
func CheckSpeakerEncoderFile(path string) error { return checkInputFile("speaker_encoder", path) }
