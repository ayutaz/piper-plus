package piperplus

import (
	"context"
	"fmt"
	"log/slog"
	"path/filepath"
	"sync/atomic"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

// Voice represents a loaded TTS model ready for synthesis.
type Voice struct {
	engine     *OnnxEngine
	config     *VoiceConfig
	phonemizer phonemize.Phonemizer
	textDict   *phonemize.TextDictionary // custom dictionary for text substitution
	// phonemeSilence is the load-time default from WithPhonemeSilenceLoad,
	// used when a request carries no PhonemeSilence map of its own.
	phonemeSilence map[string]float64
	logger         *slog.Logger
	closed         atomic.Bool
	// inferHook, when set, replaces the ONNX engine for one request. It is
	// an internal seam for tests that run the production synthesis paths
	// with a fake model; it is never set outside tests.
	inferHook func(context.Context, *SynthesisRequest) (*SynthesisResult, error)
}

// LoadVoice loads a TTS model from modelPath and returns a Voice ready for synthesis.
// Options can be provided to specify the config path, device, and logger.
func LoadVoice(ctx context.Context, modelPath string, opts ...LoadOption) (*Voice, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Apply options with defaults.
	loadOpts := &LoadOptions{
		Device: "cpu",
		Logger: slog.Default(),
	}
	for _, opt := range opts {
		opt(loadOpts)
	}
	if loadOpts.Logger != nil {
		// Override default if explicitly provided.
	} else {
		loadOpts.Logger = slog.Default()
	}
	logger := loadOpts.Logger

	// Resolve config path.
	configPath, err := FindConfigPath(loadOpts.ConfigPath, modelPath)
	if err != nil {
		return nil, err
	}

	config, err := LoadConfig(configPath)
	if err != nil {
		return nil, err
	}

	// Configure ONNX session options for the target device.
	sessOpts, err := configureSessionOptions(loadOpts.Device, logger)
	if err != nil {
		return nil, &ModelLoadError{Path: modelPath, Err: err}
	}
	defer func() { _ = sessOpts.Destroy() }()

	// Create the ONNX inference engine.
	engine, err := newOnnxEngine(modelPath, config, sessOpts, logger)
	if err != nil {
		return nil, err
	}
	engine.noDurationsWarning = loadOpts.NoDurationsWarning

	// Load dictionaries for languages that need them.
	// WithDictDir overrides the default model-directory search.
	dictSearchDir := loadOpts.DictDir
	if dictSearchDir == "" {
		dictSearchDir = filepath.Dir(modelPath)
	}
	dicts := loadDictionaries(dictSearchDir, dictionaryLanguages(config), logger)

	// Try to create a phonemizer. For "text" phoneme type, failure is non-fatal
	// since the user provides pre-computed phoneme IDs. Nor is it for a config
	// that names no language at all (no language_id_map, no language code):
	// the model still loads and synthesizes phoneme IDs
	// (docs/spec/onnx-io-signature.toml [runtime_feed] config_gates_load).
	// For all other types, a working phonemizer is required.
	var ph phonemize.Phonemizer
	ph, err = createPhonemizer(config, dicts)
	if err != nil {
		if config.PhonemeType != PhonemeTypeText && !configNamesNoLanguage(config) {
			return nil, fmt.Errorf("piperplus: phonemizer required for phoneme_type %q: %w", config.PhonemeType, err)
		}
		logger.Warn("phonemizer not available; use SynthesizeFromIDs for direct phoneme input",
			"reason", err.Error())
	}

	// Load custom dictionary for text substitution if paths provided.
	var textDict *phonemize.TextDictionary
	if len(loadOpts.CustomDictPaths) > 0 {
		td, tdErr := phonemize.LoadTextDictJSONFiles(loadOpts.CustomDictPaths)
		if tdErr != nil {
			logger.Warn("failed to load custom dictionary", "error", tdErr)
		} else if td.Len() > 0 {
			logger.Info("loaded custom dictionary", "entries", td.Len(), "files", len(loadOpts.CustomDictPaths))
		}
		// Store even if empty (nil-safe in Synthesize)
		textDict = td
	}

	warmupAfterLoad(engine, loadOpts.NoWarmup, logger)
	logger.Info("voice loaded", "model", modelPath, "device", loadOpts.Device)

	return &Voice{
		engine:     engine,
		config:     config,
		phonemizer: ph,
		textDict:   textDict,
		logger:     logger,
		// Copied so later changes to the caller's map do not race with synthesis.
		phonemeSilence: copySilenceMap(loadOpts.PhonemeSilence),
	}, nil
}

// SynthesizeFromIDs synthesizes speech from pre-computed phoneme IDs.
//
// Phoneme silence (req.PhonemeSilence, or the WithPhonemeSilenceLoad default
// when that is nil) splits the IDs into phrases that are synthesized
// separately; see [WithPhonemeSilence].
//
// The request's scales are checked like [SynthesisOptions.Validate]
// (NoiseScale and NoiseW in [0, 5], LengthScale in (0, 5]); a zero-valued
// LengthScale is rejected, so set all three (see [NewSynthesisRequest]).
//
// req.ProsodyFeatures, when not nil, must have one row per phoneme ID: a
// different count is rejected before inference with a
// *[ProsodyFeaturesError] (code [ProsodyErrWrongShapeTimeDim]), see
// [SynthesisRequest.Validate].
func (v *Voice) SynthesizeFromIDs(ctx context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
	if v.closed.Load() {
		return nil, ErrModelClosed
	}
	if req == nil {
		return nil, fmt.Errorf("piperplus: nil synthesis request")
	}
	if err := req.Validate(); err != nil {
		return nil, err
	}
	if err := validateScales(req.NoiseScale, req.LengthScale, req.NoiseW); err != nil {
		return nil, err
	}
	return v.synthesizeRequest(ctx, req)
}

// synthesizeRequest runs one request through the engine, splitting it at
// phoneme-silence boundaries when a silence map applies.
func (v *Voice) synthesizeRequest(ctx context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
	infer := v.inferHook
	if infer == nil {
		infer = v.engine.Synthesize
	}
	silence := effectivePhonemeSilence(req.PhonemeSilence, v.phonemeSilence)
	if len(silence) == 0 {
		return infer(ctx, req)
	}
	return synthesizePhonemeSilence(ctx, req, silence, v.config.PhonemeIDMap,
		v.config.Audio.SampleRate, infer)
}

func copySilenceMap(m map[string]float64) map[string]float64 {
	if m == nil {
		return nil
	}
	out := make(map[string]float64, len(m))
	for k, s := range m {
		out[k] = s
	}
	return out
}

// Close releases all resources held by the Voice. It is safe to call multiple
// times; only the first call performs cleanup. Close implements io.Closer.
func (v *Voice) Close() error {
	if !v.closed.CompareAndSwap(false, true) {
		return nil
	}
	return v.engine.Close()
}

// Config returns the voice configuration. The returned pointer is shared
// with the Voice; callers must NOT modify the returned VoiceConfig.
func (v *Voice) Config() *VoiceConfig {
	return v.config
}

// Capabilities returns the model's capabilities (multi-speaker, multilingual, etc.).
func (v *Voice) Capabilities() ModelCapabilities {
	return v.engine.Capabilities()
}

// IsZeroShot reports whether the model is zero-shot: it has a
// speaker_embedding input and no speaker_embedding_mask input (see
// OnnxEngine.IsZeroShot).
func (v *Voice) IsZeroShot() bool {
	return v.engine.IsZeroShot()
}

// DurationsUnavailable returns nil when the model has a float32 durations
// output (results carry durations, and phoneme timing can be computed).
// Otherwise it returns a *DurationsError: DurationsErrWrongDtype when the
// durations output has another dtype (it is ignored), DurationsErrMissing
// when the model has none.
func (v *Voice) DurationsUnavailable() error {
	e := v.engine
	if e.durationsDtype != 0 {
		return &DurationsError{
			Code:   DurationsErrWrongDtype,
			Detail: "the durations output is " + dtypeName(e.durationsDtype) + ", want float32",
		}
	}
	if !e.capabilities.HasDurationOutput {
		return &DurationsError{Code: DurationsErrMissing, Detail: "the model has no durations output"}
	}
	return nil
}

// SpeakerEmbeddingDim returns the width of the model's speaker_embedding
// input resolved when the voice was loaded: the width the graph declares,
// else config.json's speaker_embedding_dim (a dynamic width without it fails
// LoadVoice with "piper-plus: speaker_embedding: dim-unknown"). It is 0 for
// a model without speaker_embedding. A caller embedding of any other size is
// refused before inference with a *SpeakerEmbeddingError
// ("piper-plus: speaker_embedding: wrong-dim").
func (v *Voice) SpeakerEmbeddingDim() int {
	return v.engine.SpeakerEmbeddingDim()
}

// configNamesNoLanguage reports whether config gives no language to read
// text in: no language_id_map and no language code for its phoneme type.
func configNamesNoLanguage(config *VoiceConfig) bool {
	return len(config.LanguageIDMap) == 0 && singleLanguageCode(config) == ""
}
