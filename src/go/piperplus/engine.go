package piperplus

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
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
	// speaker_embedding_mask input; it is fed only then, and IsZeroShot
	// reads it.
	hasSpeakerEmbeddingMask bool
	// audioDtype is the declared element type of the "output" (audio)
	// output; anything but float32 is rejected with an *OutputDtypeError.
	audioDtype ort.TensorElementDataType
	// hasAudioOutput is false when the graph has no output named "output";
	// synthesis and warmup then return an *OutputMissingError.
	hasAudioOutput bool
	// graphOutputs lists the outputs the graph declares, in order.
	graphOutputs []string
	// durationsDtype is the element type of a declared "durations" output
	// that is not float32 (0 otherwise). Such durations are treated as
	// absent: HasDurationOutput is false and each synthesis logs
	// durationsDtypeWarning.
	durationsDtype ort.TensorElementDataType
	// noDurationsWarning (WithoutDurationsWarning) drops the per-synthesis
	// durationsDtypeWarning: the caller reports the unusable durations
	// itself (the CLI's --output-timing line).
	noDurationsWarning bool
	// feedObserver, when set (tests only), sees every feed right before the
	// session runs it ("synthesis" or "warmup"), in inputNames order.
	feedObserver func(run string, names []string, values []ort.Value)
	// noEmbeddingWarn logs "model expects 'speaker_embedding' but none was
	// provided" once per engine (that is, per Voice), not per synthesis
	// (docs/spec/inference-input-contract.toml
	// [speaker_embedding.no_embedding_warning]).
	noEmbeddingWarn sync.Once
}

// modelIO is what inspectModel reads from the ONNX graph.
type modelIO struct {
	caps ModelCapabilities
	// speakerEmbeddingDim is the second axis of speaker_embedding: the
	// static width, or -1 when the axis is symbolic or missing; 0 when the
	// model has no speaker_embedding input.
	speakerEmbeddingDim     int64
	hasSpeakerEmbeddingMask bool
	// audioDtype is the element type of the "output" output.
	audioDtype ort.TensorElementDataType
	// hasAudioOutput reports whether the graph has an output named "output".
	hasAudioOutput bool
	// outputs lists the graph's output names in declaration order.
	outputs []string
	// durationsDtype is the element type of a "durations" output that is
	// not float32 (0 when float32 or absent).
	durationsDtype ort.TensorElementDataType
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

// inspectModel reads the model's inputs and outputs: its capabilities, the
// second axis of speaker_embedding (see modelIO), whether it declares
// speaker_embedding_mask, and the element type of the audio output.
func inspectModel(modelPath string) (*modelIO, error) {
	// A path with no file is "piper-plus: model: missing", a file ONNX
	// Runtime cannot read as a model "piper-plus: model: invalid-onnx"
	// (docs/spec/inference-input-contract.toml [model_file]).
	if _, err := os.Stat(modelPath); err != nil && errors.Is(err, fs.ErrNotExist) {
		return nil, &ModelLoadError{Path: modelPath, Err: err, Code: ModelErrMissing}
	}
	inputs, outputs, err := ort.GetInputOutputInfo(modelPath)
	if err != nil {
		return nil, &ModelLoadError{
			Path: modelPath,
			Err:  fmt.Errorf("failed to read model info: %w", err),
			Code: ModelErrInvalidONNX,
		}
	}

	mio := &modelIO{
		caps: ModelCapabilities{
			HasSpeakerID:        containsName(inputs, "sid"),
			HasLanguageID:       containsName(inputs, "lid"),
			HasProsody:          containsName(inputs, "prosody_features"),
			HasDurationOutput:   containsName(outputs, "durations"),
			HasSpeakerEmbedding: containsName(inputs, "speaker_embedding"),
		},
		hasSpeakerEmbeddingMask: containsName(inputs, "speaker_embedding_mask"),
		audioDtype:              ort.TensorElementDataTypeFloat,
	}
	for _, info := range inputs {
		if info.Name != "speaker_embedding" {
			continue
		}
		mio.speakerEmbeddingDim = -1
		if len(info.Dimensions) >= 2 && info.Dimensions[1] > 0 {
			mio.speakerEmbeddingDim = info.Dimensions[1]
		}
	}
	for _, info := range outputs {
		mio.outputs = append(mio.outputs, info.Name)
		switch info.Name {
		case audioOutputName:
			mio.hasAudioOutput = true
			mio.audioDtype = info.DataType
		case durationOutputName:
			if info.DataType != ort.TensorElementDataTypeFloat {
				// Treated as absent (warn-and-ignore): not requested from
				// the session, no timing, no duration-based trim.
				mio.durationsDtype = info.DataType
				mio.caps.HasDurationOutput = false
			}
		}
	}
	return mio, nil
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
// tests/fixtures/config/config_interpretation_cases.json,
// docs/spec/onnx-io-signature.toml [runtime_feed]). configDim is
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

// Output names, read by name (never by position).
const (
	audioOutputName    = "output"
	durationOutputName = "durations"
)

// buildInputNames lists the session inputs: exactly the inputs the graph
// declares (docs/spec/onnx-io-signature.toml [runtime_feed]). The order only
// has to match buildFeed, which walks this list.
func buildInputNames(caps ModelCapabilities, hasSpeakerEmbeddingMask bool) []string {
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
	if hasSpeakerEmbeddingMask {
		inputNames = append(inputNames, "speaker_embedding_mask")
	}
	return inputNames
}

// newOnnxEngine creates a new OnnxEngine for the given model and config.
func newOnnxEngine(modelPath string, config *VoiceConfig, sessOpts *ort.SessionOptions, logger *slog.Logger) (*OnnxEngine, error) {
	mio, err := inspectModel(modelPath)
	if err != nil {
		return nil, err
	}
	caps := &mio.caps
	embDim, err := resolveSpeakerEmbeddingDim(caps.HasSpeakerEmbedding, mio.speakerEmbeddingDim, config.SpeakerEmbeddingDim)
	if err != nil {
		return nil, &ModelLoadError{Path: modelPath, Err: err}
	}

	inputNames := buildInputNames(*caps, mio.hasSpeakerEmbeddingMask)

	// Outputs are requested by name: the audio, and the durations when the
	// graph declares them as float32. A graph without an "output" output
	// still loads (the session needs one output, so it gets the graph's
	// own); synthesis and warmup then return an *OutputMissingError.
	outputNames := []string{audioOutputName}
	if caps.HasDurationOutput {
		outputNames = append(outputNames, durationOutputName)
	}
	if !mio.hasAudioOutput {
		outputNames = append([]string(nil), mio.outputs...)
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
		"has_speaker_embedding_mask", mio.hasSpeakerEmbeddingMask,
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
		hasSpeakerEmbeddingMask: mio.hasSpeakerEmbeddingMask,
		audioDtype:              mio.audioDtype,
		hasAudioOutput:          mio.hasAudioOutput,
		graphOutputs:            mio.outputs,
		durationsDtype:          mio.durationsDtype,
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

	// Cross-field invariants (prosody_features rows). Run before any tensor
	// allocation so callers receive a fast, deterministic error.
	if err := req.Validate(); err != nil {
		return nil, err
	}

	// The audio output must exist and be float32; reject the model before
	// running instead of reading another output or reinterpreting bytes.
	if err := e.checkAudioOutput(); err != nil {
		return nil, err
	}
	// A caller embedding must have the width the graph takes; refuse it
	// before the session runs instead of leaving it to onnxruntime.
	if err := e.checkSpeakerEmbeddingDim(req.SpeakerEmbedding); err != nil {
		return nil, err
	}
	if e.durationsDtype != 0 && !e.noDurationsWarning {
		e.logger.Warn(durationsDtypeWarning + " (durations output is " + dtypeName(e.durationsDtype) +
			", want float32; durations ignored)")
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

	// One tensor per declared input, in e.inputNames order.
	// nil is "no embedding"; an empty, non-nil one was refused above
	// (wrong-dim) on a graph that declares speaker_embedding.
	var embedding []float32
	if req.SpeakerEmbedding != nil {
		embedding = req.SpeakerEmbedding
	} else if e.capabilities.HasSpeakerEmbedding && !e.hasSpeakerEmbeddingMask {
		// A zero-shot graph has no mask to fall back to emb_g(sid); the
		// zero vector is a placeholder, not a speaker.
		e.noEmbeddingWarn.Do(func() {
			e.logger.Warn("model expects 'speaker_embedding' but none was provided; using zero vector")
		})
	}
	var prosodyData []int64
	if e.capabilities.HasProsody {
		prosodyData = make([]int64, phonemeLen*3)
		for i, pf := range prosodyFeatures {
			if i >= phonemeLen {
				break
			}
			prosodyData[i*3+0] = pf[0]
			prosodyData[i*3+1] = pf[1]
			prosodyData[i*3+2] = pf[2]
		}
	}
	inputs, err := e.buildFeed(feedInputs{
		phonemeIDs: phonemeIDs,
		scales:     []float32{noiseScale, req.LengthScale, noiseW},
		// sid is the caller's id, also when an embedding is given.
		speakerID:           req.SpeakerID,
		languageID:          req.LanguageID,
		prosody:             prosodyData,
		speakerEmbedding:    embedding,
		embeddingFromCaller: embedding != nil,
	})
	if err != nil {
		return nil, &InferenceError{Msg: "failed to create input tensors", Err: err}
	}
	defer destroyValues(inputs)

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

	e.observeFeed("synthesis", inputs)

	// Run inference.
	start := time.Now()
	if err := e.session.RunWithOptions(inputs, outputs, runOpts); err != nil {
		// Destroy any auto-allocated output tensors on error.
		destroyValues(outputs)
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
		return nil, &InferenceError{Msg: "ONNX inference failed", Err: err, RunFailed: true}
	}
	inferTime := time.Since(start)

	// Destroy all auto-allocated output tensors when we are done.
	// This prevents memory leaks when type assertions fail or errors occur.
	defer destroyValues(outputs)

	// Read the audio output by name; it must be float32.
	audioOut := outputs[indexOfName(e.outputNames, audioOutputName)]
	audioOutputTensor, ok := audioOut.(*ort.Tensor[float32])
	if !ok {
		return nil, &OutputDtypeError{Output: audioOutputName, Dtype: valueDtype(audioOut)}
	}
	rawAudio := audioOutputTensor.GetData()
	// Copy data before the deferred Destroy runs.
	audioCopy := make([]float32, len(rawAudio))
	copy(audioCopy, rawAudio)

	// Read the durations BEFORE the post-trim, which uses them. They stay at
	// the PADDED length: truncating to the original length takes entries
	// from the FRONT, but the padded layout is [BOS, frontPad.., body..,
	// backPad.., EOS], so the body ends up shifted by frontPad and
	// index-based phoneme-name lookup assigns pad durations to spoken
	// phonemes (#656 / #689). The IDs actually fed are returned alongside so
	// callers can line them up.
	var paddedDurations []float32
	if durIdx := indexOfName(e.outputNames, durationOutputName); durIdx >= 0 && !isNilValue(outputs[durIdx]) {
		durTensor, ok := outputs[durIdx].(*ort.Tensor[float32])
		if ok {
			rawDur := durTensor.GetData()
			paddedDurations = make([]float32, len(rawDur))
			copy(paddedDurations, rawDur)
		} else {
			e.logger.Warn("unexpected tensor type for duration output; durations unavailable")
		}
	}

	return e.finishSynthesis(audioCopy, paddedDurations, phonemeIDs, wasPadded, frontPad, backPad, inferTime)
}

// finishSynthesis turns one inference's model output into its
// SynthesisResult: the NaN/Inf check, the peak normalisation, the Strategy A
// post-trim and the alignment of the fed IDs. modelAudio is the model's
// float32 audio, durations its durations output for fedIDs (nil when the
// model has none), fedIDs the IDs the model was fed (after Strategy A
// padding) and wasPadded / frontPad / backPad what padPhonemeIDs returned
// for them. Synthesize calls it on what the ONNX session returned.
func (e *OnnxEngine) finishSynthesis(
	modelAudio []float32,
	durations []float32,
	fedIDs []int64,
	wasPadded bool,
	frontPad, backPad int,
	inferTime time.Duration,
) (*SynthesisResult, error) {
	// Check for NaN/Inf in audio output which indicates inference failure.
	for i, s := range modelAudio {
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return nil, &InferenceError{
				Msg: fmt.Sprintf("audio output contains NaN/Inf at sample %d", i),
			}
		}
	}

	// Peak-normalize and convert to int16.
	audio := peakNormalize(modelAudio)

	if durations != nil && len(durations) != len(fedIDs) {
		e.logger.Warn("duration count does not match the padded phoneme length",
			"durations", len(durations), "phoneme_len", len(fedIDs))
	}

	// --- Strategy A post-trim: remove padding-induced audio ---
	// Prefer the durations-based precise trim when the model exposes
	// durations (issue #356). Falls back to the legacy RMS trim for older
	// exports without a duration output.
	audio, frontTrim := applyPostTrim(audio, durations, wasPadded, frontPad, backPad, e.hopSize)

	// Calculate audio duration using integer arithmetic for precision.
	var audioDuration time.Duration
	if len(audio) > 0 && e.sampleRate > 0 {
		audioDuration = time.Duration(int64(len(audio)) * int64(time.Second) / int64(e.sampleRate))
	}

	e.logger.Debug(
		"inference complete",
		"phoneme_len", len(fedIDs),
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
		PhonemeIDs: fedIDs,
		// The walk over durations starts at the model's first sample; the
		// timing is shifted back by what the trim cut from the front.
		FrontTrimSamples: frontTrim,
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
//
// The second result is the number of samples cut from the START of audio:
// the durations-based trim's BOS + front-padding cut when it applied, else
// 0 (the EOS-region trim only shortens the tail, and the RMS trim runs only
// without durations, so without timing). It is SynthesisResult's
// FrontTrimSamples (docs/spec/phoneme-timing-contract.toml
// [calculation.post_trim_offset], Issue #1447).
func applyPostTrim(audio []int16, paddedDurations []float32, wasPadded bool, frontPad, backPad, hopSize int) ([]int16, int) {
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
		return trimSilence(audio), 0
	}
	if paddedDurations != nil {
		// Tier 1 workaround for Issue #499: even without short-text
		// padding, the EOS region carries decoder leakage that sounds
		// like the final syllable was repeated. Strategy A above already
		// handles this for padded inputs; this branch applies the same
		// EOS-region drop to long-text outputs.
		return trimEosRegion(audio, paddedDurations, hopSize, trimEosMaxFrames), 0
	}
	return audio, 0
}
