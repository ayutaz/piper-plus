package piperplus

import (
	"errors"
	"fmt"
	"log/slog"
	"math"
	"strconv"
)

// ErrSpeakerIDEmbeddingExclusive was returned by SynthesisRequest.Validate
// when a request had both a non-zero speaker_id and a speaker_embedding.
//
// Deprecated: a request may give both. sid, when the graph declares it, is
// always fed the caller's speaker id, also with an embedding, and the
// embedding (with speaker_embedding_mask 1 when declared) is fed beside it
// (docs/spec/onnx-io-signature.toml [runtime_feed]), as the training-side
// build_conditioning_feed and the Python, C++ and C# runtimes do. Nothing
// returns this error any more; it is kept so code that refers to it still
// builds.
var ErrSpeakerIDEmbeddingExclusive = errors.New("speaker_id and speaker_embedding are mutually exclusive")

// ---------------------------------------------------------------------------
// SynthesisRequest — low-level request used by OnnxEngine.Synthesize and
// Voice.SynthesizeFromIDs.
// ---------------------------------------------------------------------------

// SynthesisRequest holds parameters for a single synthesis operation.
// Used with OnnxEngine.Synthesize and Voice.SynthesizeFromIDs.
type SynthesisRequest struct {
	PhonemeIDs       []int64            // phoneme ID sequence (required)
	SpeakerID        int64              // speaker ID (default 0)
	LanguageID       int64              // language ID (default 0)
	NoiseScale       float32            // generation noise, used as given (see ResolveSynthesisOptions for the config / DefaultNoiseScale fallback)
	LengthScale      float32            // speech rate, used as given (fallback DefaultLengthScale)
	NoiseW           float32            // duration predictor noise, used as given (fallback DefaultNoiseW)
	ProsodyFeatures  [][3]int64         // A1/A2/A3 per phoneme ID, one row per ID (nil = zero-fill; see Validate)
	PhonemeSilence   map[string]float64 // phoneme -> seconds of silence to insert after it (nil = use the WithPhonemeSilenceLoad default; empty = disabled)
	SpeakerEmbedding []float32          // speaker embedding from encoder (nil = none; sid still gets SpeakerID, see Validate)
}

// ---------------------------------------------------------------------------
// SynthesisOption — functional options for Voice.Synthesize (Phase 3 text
// input).
// ---------------------------------------------------------------------------

// SynthesisOptions holds resolved parameters for text-level synthesis.
type SynthesisOptions struct {
	Language string
	// LanguageID is a numeric language id for the text path (nil = none);
	// see [WithLanguageID].
	LanguageID       *int64
	SpeakerID        int64
	NoiseScale       float32
	LengthScale      float32
	NoiseW           float32
	SentenceSilence  float64            // seconds of silence after each sentence (default 0.2)
	PhonemeSilence   map[string]float64 // phoneme -> seconds of silence to insert after it (nil = use the WithPhonemeSilenceLoad default; empty = disabled)
	SpeakerEmbedding []float32          // pre-computed speaker embedding (nil = none; sid still gets SpeakerID)
}

// SynthesisOption is a functional option applied to SynthesisOptions.
type SynthesisOption func(*SynthesisOptions)

// WithLanguage sets the target language code (e.g. "ja", "en").
//
// "pt", "pt-BR" and "pt-br" read Portuguese as Brazilian, "pt-PT" and
// "pt-pt" as European; all five take the language ID of "pt"
// (docs/spec/pt-dialect-contract.toml). On a model with a language_id_map,
// a code the map does not take makes synthesis fail with an error wrapping
// [ErrUnsupportedLang] (see [VoiceConfig.ResolveLanguageID]). A model
// without a language_id_map takes any code a phonemizer of this runtime
// reads, sends no language ID and warns once per Voice; a code no phonemizer
// reads ("xx") fails the same way before inference
// ([VoiceConfig.ResolveTextLanguageID]).
func WithLanguage(lang string) SynthesisOption {
	return func(o *SynthesisOptions) { o.Language = lang }
}

// WithLanguageID sets a numeric language id for text synthesis, as a JSONL
// text line's "language_id" (docs/spec/cli-flag-contract.toml
// [language_resolution] jsonl_text_line). The id is checked against the
// model's language set ([VoiceConfig.CheckLanguageID]): one outside it makes
// synthesis fail before inference with "piper-plus: language_id:
// out-of-range" (a *[JSONLIDError]). Inside it, the id is fed as lid and, on
// a model with a language_id_map, the text is read in the map's code for the
// id: it wins over [WithLanguage] for both (a pt-PT dialect given there is
// then lost). Without a map and with num_languages N > 1 the id is fed and
// the phonemizer follows WithLanguage / the config. Without a map and with
// num_languages <= 1 there is no id to send: it warns once per Voice and
// feeds nothing for it, as for a phoneme_ids line.
func WithLanguageID(id int64) SynthesisOption {
	return func(o *SynthesisOptions) { o.LanguageID = &id }
}

// WithSpeakerID sets the speaker ID for multi-speaker models. Synthesize,
// SynthesizeStream and SynthesizeFromIDs refuse, before inference, a
// negative ID and, when config.json gives num_speakers > 1, an ID >=
// num_speakers ("piper-plus: speaker_id: out-of-range", a *[JSONLIDError];
// docs/spec/inference-input-contract.toml [speaker_id]).
func WithSpeakerID(id int64) SynthesisOption {
	return func(o *SynthesisOptions) { o.SpeakerID = id }
}

// WithNoiseScale sets the generation noise scale. Synthesize,
// SynthesizeStream and SynthesizeFromIDs reject a value outside [0, 5]
// (NaN and Inf included); see [SynthesisOptions.Validate].
func WithNoiseScale(v float32) SynthesisOption {
	return func(o *SynthesisOptions) { o.NoiseScale = v }
}

// WithLengthScale sets the speech rate (length scale). Synthesize,
// SynthesizeStream and SynthesizeFromIDs reject a value outside (0, 5]
// (NaN and Inf included); see [SynthesisOptions.Validate].
func WithLengthScale(v float32) SynthesisOption {
	return func(o *SynthesisOptions) { o.LengthScale = v }
}

// WithNoiseW sets the duration predictor noise scale. Synthesize,
// SynthesizeStream and SynthesizeFromIDs reject a value outside [0, 5]
// (NaN and Inf included); see [SynthesisOptions.Validate].
func WithNoiseW(v float32) SynthesisOption {
	return func(o *SynthesisOptions) { o.NoiseW = v }
}

// ---------------------------------------------------------------------------
// Scale acceptance ranges (Issue #1084).
// Spec: docs/spec/inference-input-contract.toml [scales].
// ---------------------------------------------------------------------------

// Lower bound of each scale and whether the bound itself is accepted. A
// noise of 0 is deterministic inference; a length_scale of 0 is silence.
// Change one line here to move a bound.
const (
	noiseScaleMin           = 0.0
	noiseScaleMinInclusive  = true
	lengthScaleMin          = 0.0
	lengthScaleMinInclusive = false
	noiseWMin               = 0.0
	noiseWMinInclusive      = true

	// scaleMax is the inclusive upper bound of every scale.
	scaleMax = 5.0
)

// scaleErrorPrefix starts every scale rejection message.
const scaleErrorPrefix = "piper-plus: scales: "

// scaleRangeError reports a scale outside its accepted range, e.g.
// "piper-plus: scales: length-scale-out-of-range (length_scale=5.01,
// expected (0, 5])".
type scaleRangeError struct {
	code     string
	name     string
	value    float32
	expected string
}

func (e *scaleRangeError) Error() string {
	return fmt.Sprintf("%s%s (%s=%s, expected %s)", scaleErrorPrefix, e.code, e.name,
		strconv.FormatFloat(float64(e.value), 'g', -1, 32), e.expected)
}

// checkScale returns a scaleRangeError when v is NaN, infinite, or outside
// [lo, scaleMax] (or (lo, scaleMax] when loInclusive is false).
func checkScale(code, name string, v float32, lo float64, loInclusive bool) error {
	f := float64(v)
	ok := !math.IsNaN(f) && f <= scaleMax && (f > lo || (loInclusive && f == lo))
	if ok {
		return nil
	}
	open := "("
	if loInclusive {
		open = "["
	}
	return &scaleRangeError{
		code:  code,
		name:  name,
		value: v,
		expected: open + strconv.FormatFloat(lo, 'g', -1, 64) + ", " +
			strconv.FormatFloat(scaleMax, 'g', -1, 64) + "]",
	}
}

// validateScales checks the three scales the caller passed (after the config
// defaults are filled in). Values the runtime derives itself (an SSML
// prosody rate, the short-text Strategy B) are not checked.
func validateScales(noiseScale, lengthScale, noiseW float32) error {
	if err := checkScale("noise-scale-out-of-range", "noise_scale", noiseScale, noiseScaleMin, noiseScaleMinInclusive); err != nil {
		return err
	}
	if err := checkScale("length-scale-out-of-range", "length_scale", lengthScale, lengthScaleMin, lengthScaleMinInclusive); err != nil {
		return err
	}
	return checkScale("noise-w-out-of-range", "noise_w", noiseW, noiseWMin, noiseWMinInclusive)
}

// WithSentenceSilence sets the silence duration (in seconds) after each
// sentence: Voice.Synthesize adds trunc(seconds * sample_rate) zero samples
// after every plain-text sentence, the last included; SynthesizeStream puts
// it between sentences; SSML ends the document with it once.
func WithSentenceSilence(seconds float64) SynthesisOption {
	return func(o *SynthesisOptions) { o.SentenceSilence = seconds }
}

// WithPhonemeSilence sets a map of phoneme -> seconds of silence to insert
// after that phoneme in the synthesized audio. This matches the C++
// --phoneme_silence feature and the Rust runtime: the phoneme IDs are split
// after every occurrence of a listed phoneme, each phrase is synthesized
// separately, and the phrases are joined with that many seconds of zero
// samples. For example, {"_": 0.1} inserts 100ms of silence after every
// underscore phoneme.
//
// A non-nil map overrides the [WithPhonemeSilenceLoad] default; an empty
// non-nil map disables it. A phoneme missing from phoneme_id_map, or a
// negative or non-finite duration, is an error, and so is a key the
// model's phoneme_id_aliases lists ([PhonemeSilenceAliasError], before any
// inference; docs/spec/phoneme-alias-contract.toml). Split output carries no
// single duration tensor, so SynthesisResult.Durations is nil and phoneme
// timing is unavailable for it.
func WithPhonemeSilence(m map[string]float64) SynthesisOption {
	return func(o *SynthesisOptions) { o.PhonemeSilence = m }
}

// WithSpeakerEmbedding sets a pre-computed speaker embedding for zero-shot
// voice cloning. It may be given with WithSpeakerID: a graph that declares
// sid still gets that speaker id, and the embedding goes to
// speaker_embedding (speaker_embedding_mask 1 when declared).
// It must have the width the model's speaker_embedding input takes
// (Voice.SpeakerEmbeddingDim, resolved when the voice was loaded); any
// other size is refused before inference with a *SpeakerEmbeddingError
// ("piper-plus: speaker_embedding: wrong-dim").
func WithSpeakerEmbedding(emb []float32) SynthesisOption {
	return func(o *SynthesisOptions) { o.SpeakerEmbedding = emb }
}

// Validate checks the scales of SynthesisOptions against the accepted
// ranges (docs/spec/inference-input-contract.toml [scales]): NoiseScale and
// NoiseW in [0, 5], LengthScale in (0, 5], NaN and Inf rejected. The error
// message starts with "piper-plus: scales: <code>". Synthesize and
// SynthesizeStream call it after filling the defaults from the model config.
// A speaker id and a speaker embedding may be given together (see
// SynthesisRequest.Validate). A nil receiver is valid.
//
// A negative SpeakerID is "piper-plus: speaker_id: out-of-range" (a
// *[JSONLIDError]); the upper bound needs the model's config and is checked
// by the Voice.
func (o *SynthesisOptions) Validate() error {
	if o == nil {
		return nil
	}
	if err := checkSpeakerID(nil, o.SpeakerID); err != nil {
		return err
	}
	return validateScales(o.NoiseScale, o.LengthScale, o.NoiseW)
}

// checkSpeakerID returns a *JSONLIDError ("piper-plus: speaker_id:
// out-of-range") for a negative id and, when cfg gives num_speakers > 1, for
// an id >= num_speakers, whether or not the graph declares sid. A config
// with num_speakers 1 (or none) sets no upper bound
// (docs/spec/inference-input-contract.toml [speaker_id]). cfg may be nil.
func checkSpeakerID(cfg *VoiceConfig, id int64) error {
	if id < 0 {
		return &JSONLIDError{
			Field: "speaker_id", Code: JSONLIDErrOutOfRange,
			Value: strconv.FormatInt(id, 10), Want: "want a speaker id >= 0",
		}
	}
	if cfg != nil && cfg.NumSpeakers > 1 && id >= int64(cfg.NumSpeakers) {
		return &JSONLIDError{
			Field: "speaker_id", Code: JSONLIDErrOutOfRange,
			Value: strconv.FormatInt(id, 10),
			Want:  fmt.Sprintf("the model takes 0 to %d", cfg.NumSpeakers-1),
		}
	}
	return nil
}

// Validate checks a SynthesisRequest for cross-field invariants.
//
// SpeakerID and SpeakerEmbedding may both be set: a graph that declares sid
// is fed SpeakerID, also when an embedding is given, and the embedding goes
// to speaker_embedding (speaker_embedding_mask 1 when declared); a graph
// without sid does not read SpeakerID (docs/spec/onnx-io-signature.toml
// [runtime_feed]).
//
// ProsodyFeatures, when not nil, must have one row per phoneme ID; otherwise
// Validate returns a *ProsodyFeaturesError with code
// ProsodyErrWrongShapeTimeDim ("piper-plus: prosody_features:
// wrong-shape-time-dim (N rows for M phoneme_ids)"), as the Python runtime's
// synthesize_ids_to_raw and the JSONL input of every runtime reject it. nil
// means no prosody (the model gets zeros).
//
// A negative SpeakerID is "piper-plus: speaker_id: out-of-range" (a
// *[JSONLIDError]); Voice.SynthesizeFromIDs also checks it against the
// config's num_speakers.
//
// Other validations (PhonemeIDs non-empty, phoneme length cap) are enforced
// by the engine.
func (r *SynthesisRequest) Validate() error {
	if r == nil {
		return nil
	}
	if err := checkSpeakerID(nil, r.SpeakerID); err != nil {
		return err
	}
	if r.ProsodyFeatures != nil && len(r.ProsodyFeatures) != len(r.PhonemeIDs) {
		return &ProsodyFeaturesError{
			Code: ProsodyErrWrongShapeTimeDim,
			Detail: fmt.Sprintf("%d rows for %d phoneme_ids",
				len(r.ProsodyFeatures), len(r.PhonemeIDs)),
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// LoadOption — functional options for LoadVoice.
// ---------------------------------------------------------------------------

// LoadOptions holds resolved parameters for model loading.
type LoadOptions struct {
	ConfigPath      string             // explicit path to config.json
	DictDir         string             // explicit dictionary directory (overrides search)
	CustomDictPaths []string           // paths to custom dictionary JSON files
	Device          string             // default "cpu"
	Logger          *slog.Logger       // default slog.Default()
	PhonemeSilence  map[string]float64 // phoneme -> seconds of silence after it (applied at load time as default)
	NoWarmup        bool               // skip the load-time ORT warmup (see WithNoWarmup)
	// NoDurationsWarning drops the per-synthesis durations warning (see
	// WithoutDurationsWarning).
	NoDurationsWarning bool
}

// LoadOption is a functional option applied to LoadOptions.
type LoadOption func(*LoadOptions)

// WithConfig sets an explicit config.json path.
func WithConfig(path string) LoadOption {
	return func(o *LoadOptions) { o.ConfigPath = path }
}

// WithDictDir sets an explicit directory to search for dictionary files
// (cmudict_data.json, pinyin_single.json, pinyin_phrases.json).
// This takes priority over the model directory and PIPER_PLUS_DICTIONARIES_PATH.
func WithDictDir(dir string) LoadOption {
	return func(o *LoadOptions) { o.DictDir = dir }
}

// WithCustomDict sets custom dictionary JSON file paths.
// These are loaded and applied as text substitution before phonemization.
func WithCustomDict(paths ...string) LoadOption {
	return func(o *LoadOptions) { o.CustomDictPaths = append(o.CustomDictPaths, paths...) }
}

// WithDevice sets the inference device (e.g. "cpu", "cuda").
func WithDevice(device string) LoadOption {
	return func(o *LoadOptions) { o.Device = device }
}

// WithLogger sets a custom structured logger.
func WithLogger(logger *slog.Logger) LoadOption {
	return func(o *LoadOptions) { o.Logger = logger }
}

// WithoutDurationsWarning drops the "piper-plus: durations: wrong-dtype"
// warning that every synthesis otherwise logs when the model's durations
// output is not float32. It is for a caller that reports the unusable
// durations itself: the CLI's --output-timing writes one
// "piper-plus: durations: <code> (...); no timing written to <path>" line
// per timing file instead (docs/spec/onnx-io-signature.toml [runtime_feed]).
// The durations are ignored either way ([Voice.DurationsUnavailable]).
func WithoutDurationsWarning() LoadOption {
	return func(o *LoadOptions) { o.NoDurationsWarning = true }
}

// WithPhonemeSilenceLoad sets a default phoneme silence map at model-load time.
// The map specifies phoneme -> seconds of silence to insert after that phoneme,
// and applies to Synthesize, SynthesizeStream and SynthesizeFromIDs.
// This can be overridden per-request via [WithPhonemeSilence]. A key the
// model's phoneme_id_aliases lists makes LoadVoice fail with a
// [PhonemeSilenceAliasError].
func WithPhonemeSilenceLoad(m map[string]float64) LoadOption {
	return func(o *LoadOptions) { o.PhonemeSilence = m }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Fallback scales, used when neither the caller nor config.json's
// "inference" section gives a value (docs/spec/inference-input-contract.toml,
// tests/fixtures/config/config_interpretation_cases.json).
const (
	DefaultNoiseScale  float32 = 0.4
	DefaultLengthScale float32 = 1.0
	DefaultNoiseW      float32 = 0.5
)

// defaultSynthesisOptions returns SynthesisOptions with the fallback scales.
func defaultSynthesisOptions() SynthesisOptions {
	return SynthesisOptions{
		NoiseScale:      DefaultNoiseScale,
		LengthScale:     DefaultLengthScale,
		NoiseW:          DefaultNoiseW,
		SentenceSilence: 0.2,
	}
}

// ResolveSynthesisOptions resolves the synthesis options of a voice with the
// given config (#1071). Each scale is the value an option gives
// ([WithNoiseScale], [WithLengthScale], [WithNoiseW]: CLI flags, API
// arguments, HTTP request fields), else config.json's "inference" section,
// else DefaultNoiseScale / DefaultLengthScale / DefaultNoiseW. An option
// that is given wins even when it equals the fallback.
//
// LoadConfig fills the keys the "inference" section lacks with the fallback,
// so config.Inference already holds "config, else fallback". A nil config
// uses the fallback. Voice.Synthesize, Voice.SynthesizeStream, the HTTP
// server and the CLI all resolve through this function.
func ResolveSynthesisOptions(config *VoiceConfig, opts ...SynthesisOption) SynthesisOptions {
	so := defaultSynthesisOptions()
	if config != nil {
		so.NoiseScale = config.Inference.NoiseScale
		so.LengthScale = config.Inference.LengthScale
		so.NoiseW = config.Inference.NoiseW
	}
	for _, fn := range opts {
		fn(&so)
	}
	return so
}

// applySynthesisOptions starts from defaults and applies each option.
func applySynthesisOptions(opts []SynthesisOption) SynthesisOptions {
	o := defaultSynthesisOptions()
	for _, fn := range opts {
		fn(&o)
	}
	return o
}

// NewSynthesisRequest creates a SynthesisRequest from phoneme IDs and
// optional SynthesisOption values. Fields from SynthesisOptions are mapped
// onto the returned SynthesisRequest. Scales that no option gives take the
// fallback (DefaultNoiseScale etc.), not a config's "inference" section: use
// [ResolveSynthesisOptions] with the voice's config to honor it.
func NewSynthesisRequest(phonemeIDs []int64, opts ...SynthesisOption) *SynthesisRequest {
	so := applySynthesisOptions(opts)
	return &SynthesisRequest{
		PhonemeIDs:       phonemeIDs,
		SpeakerID:        so.SpeakerID,
		NoiseScale:       so.NoiseScale,
		LengthScale:      so.LengthScale,
		NoiseW:           so.NoiseW,
		PhonemeSilence:   so.PhonemeSilence,
		SpeakerEmbedding: so.SpeakerEmbedding,
	}
}
