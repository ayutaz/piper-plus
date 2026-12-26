package piperplus

import (
	"fmt"
	"log/slog"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	ort "github.com/yalue/onnxruntime_go"

	"github.com/ayutaz/piper-plus/src/go/piperplus/internal/parallelism"
)

// ORT session contract (docs/spec/ort-session-contract.toml, issue #1081).
// ort_session_contract_test.go compares these constants with
// tests/fixtures/ort_session/contract.json.
const (
	// maxIntraThreads caps the intra-op thread count, both the auto-detected
	// value and an explicit PIPER_PLUS_INTRA_THREADS.
	maxIntraThreads = 4
	// minIntraThreads is the floor; 0 and negative values become 1.
	minIntraThreads = 1
	// interOpThreads: VITS has a linear graph, so 1 is optimal.
	interOpThreads                                    = 1
	graphOptimizationLevel ort.GraphOptimizationLevel = ort.GraphOptimizationLevelEnableAll
	executionMode          ort.ExecutionMode          = ort.ExecutionModeSequential
	enableCPUMemArena                                 = true
	enableMemPattern                                  = true
	// dynamicBlockBase splits intra-op work into finer blocks to reduce
	// latency variance across runs.
	dynamicBlockBaseKey = "session.dynamic_block_base"
	dynamicBlockBase    = 4

	envIntraThreads  = "PIPER_PLUS_INTRA_THREADS"
	envDisableWarmup = "PIPER_PLUS_DISABLE_WARMUP"
)

// Warmup input (the [warmup] table of the contract), the same dummy input as
// Python's warmup_onnx_session.
const (
	defaultWarmupRuns   = 2
	warmupPhonemeLength = 100
	warmupBosToken      = 1
	warmupEosToken      = 2
	warmupDummyPhoneme  = 8
	warmupNoiseScale    = float32(0.4)
	warmupLengthScale   = float32(1.0)
	warmupNoiseW        = float32(0.5)
)

// autoDetectIntraOpThreads returns min(logicalCores/2, maxIntraThreads),
// at least minIntraThreads. Halving the logical count approximates the
// physical core count on SMT machines.
func autoDetectIntraOpThreads(logicalCores int) int {
	n := logicalCores / 2
	if n < minIntraThreads {
		n = minIntraThreads
	}
	if n > maxIntraThreads {
		n = maxIntraThreads
	}
	return n
}

// resolveIntraOpThreads applies PIPER_PLUS_INTRA_THREADS ([env_vars.parsing]
// of the contract). raw and set are the variable's value and whether it is
// set. An integer is clamped to [minIntraThreads, maxIntraThreads]; a value
// that is not an integer is ignored with a warning and autoDetected is used;
// an unset variable uses autoDetected silently.
func resolveIntraOpThreads(raw string, set bool, autoDetected int, logger *slog.Logger) int {
	if !set {
		return autoDetected
	}
	n, ok := parallelism.ParseEnvInt(raw)
	if !ok {
		if logger == nil {
			logger = slog.Default()
		}
		logger.Warn("ignoring invalid "+envIntraThreads+"; using auto-detected thread count",
			"value", raw, "threads", autoDetected)
		return autoDetected
	}
	return parallelism.ClampInt64ToInt(n, minIntraThreads, maxIntraThreads)
}

// applySessionContract sets the contract's thread, optimization, execution
// mode, memory and config-entry options on sessOpts.
func applySessionContract(sessOpts *ort.SessionOptions, logger *slog.Logger) error {
	raw, set := os.LookupEnv(envIntraThreads)
	intra := resolveIntraOpThreads(raw, set, autoDetectIntraOpThreads(runtime.NumCPU()), logger)

	steps := []struct {
		name string
		fn   func() error
	}{
		{"intra-op threads", func() error { return sessOpts.SetIntraOpNumThreads(intra) }},
		{"inter-op threads", func() error { return sessOpts.SetInterOpNumThreads(interOpThreads) }},
		{"graph optimization level", func() error { return sessOpts.SetGraphOptimizationLevel(graphOptimizationLevel) }},
		{"execution mode", func() error { return sessOpts.SetExecutionMode(executionMode) }},
		{"cpu mem arena", func() error { return sessOpts.SetCpuMemArena(enableCPUMemArena) }},
		{"mem pattern", func() error { return sessOpts.SetMemPattern(enableMemPattern) }},
		{dynamicBlockBaseKey, func() error {
			return sessOpts.AddSessionConfigEntry(dynamicBlockBaseKey, strconv.Itoa(dynamicBlockBase))
		}},
	}
	for _, s := range steps {
		if err := s.fn(); err != nil {
			return fmt.Errorf("piperplus: failed to set %s: %w", s.name, err)
		}
	}
	logger.Debug("ONNX Runtime session options configured",
		"intra_op_threads", intra, "inter_op_threads", interOpThreads)
	return nil
}

// envTruthy reports whether an environment value is "1", "true" or "yes"
// (surrounding whitespace trimmed, case-insensitive).
func envTruthy(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes":
		return true
	}
	return false
}

// warmupDisabled reports whether the load-time warmup is skipped: by
// WithNoWarmup (the CLI's --no-warmup) or by a truthy
// PIPER_PLUS_DISABLE_WARMUP.
func warmupDisabled(noWarmup bool) bool {
	return noWarmup || envTruthy(os.Getenv(envDisableWarmup))
}

// WithNoWarmup skips the warmup that LoadVoice otherwise runs after loading
// the model (two dummy inferences that trigger ONNX Runtime's lazy
// optimization and arena allocation, so the first real request is not
// slow). PIPER_PLUS_DISABLE_WARMUP=1 (or true / yes) does the same.
func WithNoWarmup() LoadOption {
	return func(o *LoadOptions) { o.NoWarmup = true }
}

// warmupInputData is the dummy input of one warmup run. Optional inputs are
// nil when the model does not declare them.
type warmupInputData struct {
	phonemeIDs       []int64
	scales           []float32
	prosody          []int64   // [1, warmupPhonemeLength, 3] zeros
	speakerEmbedding []float32 // [1, dim] zeros
}

// newWarmupInputData builds the warmup input for a model with the given
// capabilities. embDim is the speaker_embedding width resolved at load time
// (resolveSpeakerEmbeddingDim); a model with a speaker_embedding input and
// no resolved width is a dim-unknown error, not a guessed width (#1082).
func newWarmupInputData(caps ModelCapabilities, embDim int64) (warmupInputData, error) {
	ids := make([]int64, warmupPhonemeLength)
	for i := range ids {
		ids[i] = warmupDummyPhoneme
	}
	ids[0] = warmupBosToken
	ids[warmupPhonemeLength-1] = warmupEosToken

	d := warmupInputData{
		phonemeIDs: ids,
		scales:     []float32{warmupNoiseScale, warmupLengthScale, warmupNoiseW},
	}
	if caps.HasProsody {
		d.prosody = make([]int64, warmupPhonemeLength*3)
	}
	if caps.HasSpeakerEmbedding {
		if embDim <= 0 {
			return warmupInputData{}, &SpeakerEmbeddingError{
				Code:   SpeakerEmbeddingErrDimUnknown,
				Detail: "warmup needs the speaker_embedding width resolved at load time",
			}
		}
		d.speakerEmbedding = make([]float32, embDim)
	}
	return d, nil
}

// warmup runs runs dummy inferences straight through the session (no
// short-text padding), feeding sid / lid / prosody_features /
// speaker_embedding as zeros only when the model declares them. It mirrors
// Python's warmup_onnx_session.
func (e *OnnxEngine) warmup(runs int) error {
	if e.session == nil {
		return ErrModelClosed
	}
	if runs <= 0 {
		return nil
	}
	d, err := newWarmupInputData(e.capabilities, e.speakerEmbeddingDim)
	if err != nil {
		return err
	}

	var tensors []ort.Value
	defer func() {
		for _, t := range tensors {
			_ = t.Destroy()
		}
	}()
	add := func(v ort.Value, err error) error {
		if err != nil {
			return err
		}
		tensors = append(tensors, v)
		return nil
	}

	// Same order as e.inputNames (newOnnxEngine).
	if err := add(newTensorValue(ort.NewShape(1, warmupPhonemeLength), d.phonemeIDs)); err != nil {
		return err
	}
	if err := add(newTensorValue(ort.NewShape(1), []int64{warmupPhonemeLength})); err != nil {
		return err
	}
	if err := add(newTensorValue(ort.NewShape(3), d.scales)); err != nil {
		return err
	}
	if e.capabilities.HasSpeakerID {
		if err := add(newTensorValue(ort.NewShape(1), []int64{0})); err != nil {
			return err
		}
	}
	if e.capabilities.HasLanguageID {
		if err := add(newTensorValue(ort.NewShape(1), []int64{0})); err != nil {
			return err
		}
	}
	if d.prosody != nil {
		if err := add(newTensorValue(ort.NewShape(1, warmupPhonemeLength, 3), d.prosody)); err != nil {
			return err
		}
	}
	if d.speakerEmbedding != nil {
		if err := add(newTensorValue(ort.NewShape(1, int64(len(d.speakerEmbedding))), d.speakerEmbedding)); err != nil {
			return err
		}
	}
	if len(tensors) != len(e.inputNames) {
		return fmt.Errorf("warmup built %d inputs for %d session inputs", len(tensors), len(e.inputNames))
	}

	for i := 0; i < runs; i++ {
		outputs := make([]ort.Value, len(e.outputNames))
		err := e.session.Run(tensors, outputs)
		for _, o := range outputs {
			if o != nil {
				_ = o.Destroy()
			}
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// newTensorValue wraps ort.NewTensor so the result is an ort.Value.
func newTensorValue[T ort.TensorData](shape ort.Shape, data []T) (ort.Value, error) {
	t, err := ort.NewTensor(shape, data)
	if err != nil {
		return nil, err
	}
	return t, nil
}

// warmupAfterLoad runs the load-time warmup unless it is disabled. A failure
// is logged as a warning and never fails the load.
func warmupAfterLoad(e *OnnxEngine, noWarmup bool, logger *slog.Logger) {
	if warmupDisabled(noWarmup) {
		logger.Debug("ORT warmup skipped")
		return
	}
	start := time.Now()
	if err := e.warmup(defaultWarmupRuns); err != nil {
		logger.Warn("ORT warmup failed (non-fatal)", "error", err)
		return
	}
	logger.Info("ORT warmup completed", "runs", defaultWarmupRuns, "elapsed", time.Since(start))
}
