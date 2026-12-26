package piperplus

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"log/slog"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"

	ort "github.com/yalue/onnxruntime_go"
)

// maxPhonemeLen is the upper bound for phoneme input length to prevent
// excessively large tensor allocations.
const maxPhonemeLen = 10000

// ModelCapabilities detected from ONNX graph.
type ModelCapabilities struct {
	HasSpeakerID        bool
	HasLanguageID       bool
	HasProsody          bool
	HasDurationOutput   bool
	HasSpeakerEmbedding bool // model accepts speaker_embedding input
}

// OnnxEngine wraps DynamicAdvancedSession for TTS inference.
type OnnxEngine struct {
	session      *ort.DynamicAdvancedSession
	capabilities ModelCapabilities
	sampleRate   int
	hopSize      int
	inputNames   []string
	outputNames  []string
	logger       *slog.Logger
	// speakerEmbeddingDim is the width of the speaker_embedding input,
	// resolved at load time by resolveSpeakerEmbeddingDim (0 when the model
	// has no such input). Used by the zero placeholder, warmup and the check
	// of the caller's embedding.
	speakerEmbeddingDim int64
	// hasSpeakerEmbeddingMask is true when the model has a
	// speaker_embedding_mask input; IsZeroShot reads it.
	hasSpeakerEmbeddingMask bool
}

// containsName checks whether name exists in the given InputOutputInfo slice.
func containsName(infos []ort.InputOutputInfo, name string) bool {
	for _, info := range infos {
		if info.Name == name {
			return true
		}
	}
	return false
}

// inspectModel returns the model's capabilities, the second axis of its
// speaker_embedding input (the static width, or -1 when the axis is
// symbolic or missing; 0 when the model has no speaker_embedding input) and
// whether it has a speaker_embedding_mask input.
func inspectModel(modelPath string) (*ModelCapabilities, int64, bool, error) {
	inputs, outputs, err := ort.GetInputOutputInfo(modelPath)
	if err != nil {
		return nil, 0, false, &ModelLoadError{
			Path: modelPath,
			Err:  fmt.Errorf("failed to read model info: %w", err),
		}
	}

	caps := &ModelCapabilities{
		HasSpeakerID:        containsName(inputs, "sid"),
		HasLanguageID:       containsName(inputs, "lid"),
		HasProsody:          containsName(inputs, "prosody_features"),
		HasDurationOutput:   containsName(outputs, "durations"),
		HasSpeakerEmbedding: containsName(inputs, "speaker_embedding"),
	}
	var embDim int64
	for _, info := range inputs {
		if info.Name != "speaker_embedding" {
			continue
		}
		embDim = -1
		if len(info.Dimensions) >= 2 && info.Dimensions[1] > 0 {
			embDim = info.Dimensions[1]
		}
	}
	return caps, embDim, containsName(inputs, "speaker_embedding_mask"), nil
}

// jsonIntegerPattern is the JSON grammar of an integer: no fraction, no
// exponent, no quotes.
var jsonIntegerPattern = regexp.MustCompile(`^-?(0|[1-9][0-9]*)$`)

// parseConfigSpeakerEmbeddingDim reads config.json's raw
// speaker_embedding_dim. present is false when the key is absent or null.
// A value that is not a positive JSON integer (0, -1, 192.5, 1e2, "192",
// true, ...) is invalid-config-dim.
func parseConfigSpeakerEmbeddingDim(raw json.RawMessage) (dim int64, present bool, err error) {
	text := strings.TrimSpace(string(raw))
	if text == "" || text == "null" {
		return 0, false, nil
	}
	invalid := &SpeakerEmbeddingError{
		Code:   SpeakerEmbeddingErrInvalidConfigDim,
		Detail: fmt.Sprintf("config speaker_embedding_dim = %s, must be a positive integer", text),
	}
	if !jsonIntegerPattern.MatchString(text) {
		return 0, true, invalid
	}
	// bitSize 32: a width that does not fit an int32 is invalid, so the
	// resolved width always converts to int without overflow.
	dim, perr := strconv.ParseInt(text, 10, 32)
	if perr != nil || dim <= 0 {
		return 0, true, invalid
	}
	return dim, true, nil
}

// resolveSpeakerEmbeddingDim resolves the width of the speaker_embedding
// input when the voice is loaded (#1082, docs/spec/inference-input-contract.toml,
// tests/fixtures/config/config_interpretation_cases.json). configDim is
// config.json's raw speaker_embedding_dim (VoiceConfig.SpeakerEmbeddingDim):
//   - no speaker_embedding input: no width (0), whatever the config says;
//   - a config value that is not a positive JSON integer: invalid-config-dim;
//   - a static graph width (graphDim > 0): that width, checked against the
//     config value when there is one (config-dim-mismatch);
//   - a dynamic graph width (graphDim <= 0): the config value, else
//     dim-unknown. No width is assumed.
func resolveSpeakerEmbeddingDim(hasInput bool, graphDim int64, configDim json.RawMessage) (int64, error) {
	if !hasInput {
		return 0, nil
	}
	cfgDim, present, err := parseConfigSpeakerEmbeddingDim(configDim)
	if err != nil {
		return 0, err
	}
	if graphDim > 0 {
		if present && cfgDim != graphDim {
			return 0, &SpeakerEmbeddingError{
				Code:   SpeakerEmbeddingErrConfigDimMismatch,
				Detail: fmt.Sprintf("model declares %d, config speaker_embedding_dim is %d", graphDim, cfgDim),
			}
		}
		return graphDim, nil
	}
	if !present {
		return 0, &SpeakerEmbeddingError{
			Code:   SpeakerEmbeddingErrDimUnknown,
			Detail: "the model's speaker_embedding width is dynamic and config.json has no speaker_embedding_dim",
		}
	}
	return cfgDim, nil
}

// newOnnxEngine creates a new OnnxEngine for the given model and config.
func newOnnxEngine(modelPath string, config *VoiceConfig, sessOpts *ort.SessionOptions, logger *slog.Logger) (*OnnxEngine, error) {
	caps, graphEmbDim, hasMask, err := inspectModel(modelPath)
	if err != nil {
		return nil, err
	}
	embDim, err := resolveSpeakerEmbeddingDim(caps.HasSpeakerEmbedding, graphEmbDim, config.SpeakerEmbeddingDim)
	if err != nil {
		return nil, &ModelLoadError{Path: modelPath, Err: err}
	}

	// Build input names: always include base inputs, conditionally add optional ones.
	inputNames := []string{"input", "input_lengths", "scales"}
	if caps.HasSpeakerID {
		inputNames = append(inputNames, "sid")
	}
	if caps.HasLanguageID {
		inputNames = append(inputNames, "lid")
	}
	if caps.HasProsody {
		inputNames = append(inputNames, "prosody_features")
	}
	if caps.HasSpeakerEmbedding {
		inputNames = append(inputNames, "speaker_embedding")
	}

	// Build output names: always include audio output, conditionally add durations.
	outputNames := []string{"output"}
	if caps.HasDurationOutput {
		outputNames = append(outputNames, "durations")
	}

	session, err := ort.NewDynamicAdvancedSession(modelPath, inputNames, outputNames, sessOpts)
	if err != nil {
		return nil, &ModelLoadError{
			Path: modelPath,
			Err:  fmt.Errorf("failed to create ONNX session: %w", err),
		}
	}

	logger.Info(
		"loaded ONNX model",
		"path", modelPath,
		"has_speaker_id", caps.HasSpeakerID,
		"has_language_id", caps.HasLanguageID,
		"has_prosody", caps.HasProsody,
		"has_duration_output", caps.HasDurationOutput,
		"has_speaker_embedding", caps.HasSpeakerEmbedding,
	)

	hopSize := config.Audio.ResolvedHopSize()

	return &OnnxEngine{
		session:      session,
		capabilities: *caps,
		sampleRate:   config.Audio.SampleRate,
		hopSize:      hopSize,
		inputNames:   inputNames,
		outputNames:  outputNames,
		logger:       logger,

		speakerEmbeddingDim:     embDim,
		hasSpeakerEmbeddingMask: hasMask,
	}, nil
}

// Synthesize runs ONNX inference for the given synthesis request.
func (e *OnnxEngine) Synthesize(ctx context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
	if e.session == nil {
		return nil, ErrModelClosed
	}

	if len(req.PhonemeIDs) == 0 {
		return nil, ErrEmptyPhonemeIDs
	}

	// Cross-field invariants (e.g. speaker_id × speaker_embedding mutual
	// exclusion). Run before any tensor allocation so callers receive a
	// fast, deterministic error matching the Python/Rust runtimes.
	if err := req.Validate(); err != nil {
		return nil, err
	}
	if e.capabilities.HasSpeakerEmbedding && len(req.SpeakerEmbedding) > 0 &&
		int64(len(req.SpeakerEmbedding)) != e.speakerEmbeddingDim {
		return nil, &SpeakerEmbeddingError{
			Code:   SpeakerEmbeddingErrWrongDim,
			Detail: fmt.Sprintf("got %d values, the model takes %d", len(req.SpeakerEmbedding), e.speakerEmbeddingDim),
		}
	}

	// Check for pre-canceled context.
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	originalPhonemeLen := len(req.PhonemeIDs)

	// --- Strategy A: Silence Padding for short phoneme sequences ---
	phonemeIDs := req.PhonemeIDs
	prosodyFeatures := req.ProsodyFeatures
	var wasPadded bool
	var frontPad, backPad int
	phonemeIDs, wasPadded, frontPad, backPad = padPhonemeIDs(phonemeIDs)
	if wasPadded {
		prosodyFeatures = padProsodyFeatures(req.ProsodyFeatures, originalPhonemeLen, len(phonemeIDs))
	}

	// --- Strategy B: Dynamic Scales Adjustment for short phoneme sequences ---
	noiseScale := req.NoiseScale
	noiseW := req.NoiseW
	scalesAdjusted := originalPhonemeLen < minPhonemeIDs
	noiseScale, noiseW = adjustScalesForShortText(originalPhonemeLen, noiseScale, noiseW)

	if summary := shortTextMitigationSummary(originalPhonemeLen, len(phonemeIDs), wasPadded, scalesAdjusted); summary != "" {
		e.logger.Debug(summary)
	}

	phonemeLen := len(phonemeIDs)
	if phonemeLen > maxPhonemeLen {
		return nil, &InferenceError{
			Msg: fmt.Sprintf("phoneme length %d exceeds maximum %d", phonemeLen, maxPhonemeLen),
		}
	}

	// Collect all input tensors for cleanup.
	var tensors []ort.Value

	cleanup := func() {
		for _, t := range tensors {
			_ = t.Destroy()
		}
	}
	defer cleanup()

	// Build input tensors in order matching inputNames.
	inputs := make([]ort.Value, 0, len(e.inputNames))

	// "input": int64 [1, phonemeLen]
	inputTensor, err := ort.NewTensor(ort.NewShape(1, int64(phonemeLen)), phonemeIDs)
	if err != nil {
		return nil, &InferenceError{Msg: "failed to create input tensor", Err: err}
	}
	tensors = append(tensors, inputTensor)
	inputs = append(inputs, inputTensor)

	// "input_lengths": int64 [1]
	lengthsTensor, err := ort.NewTensor(ort.NewShape(1), []int64{int64(phonemeLen)})
	if err != nil {
		return nil, &InferenceError{Msg: "failed to create input_lengths tensor", Err: err}
	}
	tensors = append(tensors, lengthsTensor)
	inputs = append(inputs, lengthsTensor)

	// "scales": float32 [3]
	scalesTensor, err := ort.NewTensor(ort.NewShape(3), []float32{noiseScale, req.LengthScale, noiseW})
	if err != nil {
		return nil, &InferenceError{Msg: "failed to create scales tensor", Err: err}
	}
	tensors = append(tensors, scalesTensor)
	inputs = append(inputs, scalesTensor)

	// "sid": int64 [1] (if HasSpeakerID)
	// In dual-mode models (HasSpeakerID && HasSpeakerEmbedding both true), sid is
	// still sent (as 0 or the requested ID) so the tensor count matches the session
	// registration. The model's ONNX forward ignores sid when speaker_embedding is
	// non-zero. For pure zero-shot models (HasSpeakerID=false), sid is never sent.
	if e.capabilities.HasSpeakerID {
		sidValue := req.SpeakerID
		// When using speaker_embedding on a dual-mode model, always use sid=0.
		if e.capabilities.HasSpeakerEmbedding && len(req.SpeakerEmbedding) > 0 {
			sidValue = 0
		}
		sidTensor, err := ort.NewTensor(ort.NewShape(1), []int64{sidValue})
		if err != nil {
			return nil, &InferenceError{Msg: "failed to create sid tensor", Err: err}
		}
		tensors = append(tensors, sidTensor)
		inputs = append(inputs, sidTensor)
	}

	// "lid": int64 [1] (if HasLanguageID)
	if e.capabilities.HasLanguageID {
		lidTensor, err := ort.NewTensor(ort.NewShape(1), []int64{req.LanguageID})
		if err != nil {
			return nil, &InferenceError{Msg: "failed to create lid tensor", Err: err}
		}
		tensors = append(tensors, lidTensor)
		inputs = append(inputs, lidTensor)
	}

	// "prosody_features": int64 [1, phonemeLen, 3] (if HasProsody)
	if e.capabilities.HasProsody {
		prosodyData := make([]int64, phonemeLen*3)
		for i, pf := range prosodyFeatures {
			if i >= phonemeLen {
				break
			}
			prosodyData[i*3+0] = pf[0]
			prosodyData[i*3+1] = pf[1]
			prosodyData[i*3+2] = pf[2]
		}
		prosodyTensor, err := ort.NewTensor(ort.NewShape(1, int64(phonemeLen), 3), prosodyData)
		if err != nil {
			return nil, &InferenceError{Msg: "failed to create prosody_features tensor", Err: err}
		}
		tensors = append(tensors, prosodyTensor)
		inputs = append(inputs, prosodyTensor)
	}

	// "speaker_embedding": float32 [1, embDim] (if HasSpeakerEmbedding)
	if e.capabilities.HasSpeakerEmbedding {
		if len(req.SpeakerEmbedding) > 0 {
			embDim := len(req.SpeakerEmbedding)
			embTensor, err := ort.NewTensor(ort.NewShape(1, int64(embDim)), req.SpeakerEmbedding)
			if err != nil {
				return nil, &InferenceError{Msg: "failed to create speaker_embedding tensor", Err: err}
			}
			tensors = append(tensors, embTensor)
			inputs = append(inputs, embTensor)
		} else {
			// No embedding provided — warn and send a zero vector of the
			// width resolved at load time as placeholder.
			log.Println("WARNING: Model expects 'speaker_embedding' but none was provided; using zero vector")
			placeholderTensor, err := ort.NewTensor(ort.NewShape(1, e.speakerEmbeddingDim), make([]float32, e.speakerEmbeddingDim))
			if err != nil {
				return nil, &InferenceError{Msg: "failed to create speaker_embedding placeholder", Err: err}
			}
			tensors = append(tensors, placeholderTensor)
			inputs = append(inputs, placeholderTensor)
		}
	}

	// Prepare outputs: nil for auto-allocation.
	outputs := make([]ort.Value, len(e.outputNames))

	// Create RunOptions for context cancellation support.
	runOpts, err := ort.NewRunOptions()
	if err != nil {
		return nil, &InferenceError{Msg: "failed to create run options", Err: err}
	}
	defer func() { _ = runOpts.Destroy() }()

	// Spawn goroutine to watch for context cancellation.
	canceled := make(chan struct{})
	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-ctx.Done():
			e.logger.Debug("context canceled, terminating inference", "reason", ctx.Err())
			_ = runOpts.Terminate()
			close(canceled)
		case <-done:
		}
	}()

	// Run inference.
	start := time.Now()
	if err := e.session.RunWithOptions(inputs, outputs, runOpts); err != nil {
		// Destroy any auto-allocated output tensors on error.
		for i, o := range outputs {
			if o != nil {
				_ = o.Destroy()
				outputs[i] = nil
			}
		}
		// Determine whether the error is from context cancellation or an
		// inference failure. Check the canceled channel (non-blocking) to
		// avoid racing on ctx.Err() alone.
		select {
		case <-canceled:
			e.logger.Info("inference terminated due to context cancellation",
				"elapsed", time.Since(start))
			return nil, ctx.Err()
		default:
		}
		if ctx.Err() != nil {
			e.logger.Info("inference failed with concurrent context cancellation",
				"elapsed", time.Since(start), "err", err)
			return nil, ctx.Err()
		}
		return nil, &InferenceError{Msg: "ONNX inference failed", Err: err}
	}
	inferTime := time.Since(start)

	// Destroy all auto-allocated output tensors when we are done.
	// This prevents memory leaks when type assertions fail or errors occur.
	defer func() {
		for i, o := range outputs {
			if o != nil {
				_ = o.Destroy()
				outputs[i] = nil
			}
		}
	}()

	// Extract audio from the first output tensor.
	audioOutputTensor, ok := outputs[0].(*ort.Tensor[float32])
	if !ok {
		return nil, &InferenceError{Msg: "unexpected output tensor type for audio", Err: nil}
	}
	rawAudio := audioOutputTensor.GetData()
	// Copy data before the deferred Destroy runs.
	audioCopy := make([]float32, len(rawAudio))
	copy(audioCopy, rawAudio)

	// Check for NaN/Inf in audio output which indicates inference failure.
	for i, s := range audioCopy {
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return nil, &InferenceError{
				Msg: fmt.Sprintf("audio output contains NaN/Inf at sample %d", i),
			}
		}
	}

	// Peak-normalize and convert to int16.
	audio := peakNormalize(audioCopy)

	// Extract durations BEFORE post-trim so the precise trimmer can use them.
	// `paddedDurations` keeps the full padded-sequence durations needed by
	// trimPaddingByDurations, while `durations` (returned to callers) is
	// truncated back to the original phoneme length for timing alignment.
	var paddedDurations []float32
	var durations []float32
	if e.capabilities.HasDurationOutput && len(outputs) > 1 && outputs[1] != nil {
		durTensor, ok := outputs[1].(*ort.Tensor[float32])
		if ok {
			rawDur := durTensor.GetData()
			paddedDurations = make([]float32, len(rawDur))
			copy(paddedDurations, rawDur)
			durations = make([]float32, len(rawDur))
			copy(durations, rawDur)
			// Durations stay at the PADDED length. Truncating to the original
			// length takes entries from the FRONT, but the padded layout is
			// [BOS, frontPad.., body.., backPad.., EOS], so the body ends up
			// shifted by frontPad and index-based phoneme-name lookup assigns
			// pad durations to spoken phonemes (#656 / #689). The IDs actually
			// used are returned alongside so callers can line them up.
			if len(durations) != len(phonemeIDs) {
				e.logger.Warn("duration count does not match the padded phoneme length",
					"durations", len(durations), "phoneme_len", len(phonemeIDs))
			}
		} else {
			e.logger.Warn("unexpected tensor type for duration output; durations unavailable")
		}
	}

	// --- Strategy A post-trim: remove padding-induced audio ---
	// Prefer the durations-based precise trim when the model exposes
	// durations (issue #356). Falls back to the legacy RMS trim for older
	// exports without a duration output.
	audio = applyPostTrim(audio, paddedDurations, wasPadded, frontPad, backPad, e.hopSize)

	// Calculate audio duration using integer arithmetic for precision.
	var audioDuration time.Duration
	if len(audio) > 0 && e.sampleRate > 0 {
		audioDuration = time.Duration(int64(len(audio)) * int64(time.Second) / int64(e.sampleRate))
	}

	e.logger.Debug(
		"inference complete",
		"phoneme_len", phonemeLen,
		"audio_samples", len(audio),
		"audio_duration", audioDuration,
		"infer_time", inferTime,
	)

	return &SynthesisResult{
		Audio:      audio,
		SampleRate: e.sampleRate,
		Duration:   audioDuration,
		InferTime:  inferTime,
		Durations:  durations,
		PhonemeIDs: phonemeIDs,
	}, nil
}

// Capabilities returns the detected model capabilities.
func (e *OnnxEngine) Capabilities() ModelCapabilities {
	return e.capabilities
}

// IsZeroShot reports whether the model is zero-shot: it has a
// speaker_embedding input and no speaker_embedding_mask input. The width of
// that input is the one resolved at load time (SpeakerEmbeddingDim); an
// embedding of another width given to Synthesize is wrong-dim (#1082).
func (e *OnnxEngine) IsZeroShot() bool {
	return e.capabilities.HasSpeakerEmbedding && !e.hasSpeakerEmbeddingMask
}

// SpeakerEmbeddingDim returns the width of the speaker_embedding input
// resolved at load time (the graph's static width, else the config's
// speaker_embedding_dim), or 0 when the model has no such input.
func (e *OnnxEngine) SpeakerEmbeddingDim() int {
	return int(e.speakerEmbeddingDim)
}

// Close destroys the ONNX session and releases resources.
func (e *OnnxEngine) Close() error {
	if e.session != nil {
		err := e.session.Destroy()
		e.session = nil
		return err
	}
	return nil
}

// defaultHopSize is the hop length used when config.json has no positive
// audio.hop_size (contract.json trim.default_hop_size).
const defaultHopSize = DefaultHopLength

// applyPostTrim is the Strategy A post-trim applied to the raw int16 output
// of OnnxEngine.Synthesize. When padding was applied it prefers the
// durations-based trim (issue #356) and falls back to the RMS trim
// (trimSilence) for exports without a duration output. Without padding it
// still drops the EOS region when durations exist (issue #499).
func applyPostTrim(audio []int16, paddedDurations []float32, wasPadded bool, frontPad, backPad, hopSize int) []int16 {
	if wasPadded {
		if paddedDurations != nil {
			return trimPaddingByDurations(
				audio,
				paddedDurations,
				frontPad,
				backPad,
				hopSize,
				trimEosMaxFrames,
			)
		}
		return trimSilence(audio)
	}
	if paddedDurations != nil {
		// Tier 1 workaround for Issue #499: even without short-text
		// padding, the EOS region carries decoder leakage that sounds
		// like the final syllable was repeated. Strategy A above already
		// handles this for padded inputs; this branch applies the same
		// EOS-region drop to long-text outputs.
		return trimEosRegion(audio, paddedDurations, hopSize, trimEosMaxFrames)
	}
	return audio
}
