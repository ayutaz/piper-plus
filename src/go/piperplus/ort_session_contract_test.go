// Package piperplus ORT session contract parity test.
//
// Loads tests/fixtures/ort_session/contract.json and verifies that the Go
// implementation respects the canonical contract values (graph optimization
// level, max intra threads, warmup parameters, cache file extensions, env
// vars). Sister tests in Python/Rust/C# load the same fixture and assert
// their own runtime constants — drift in any of them is caught locally.
//
// The fixture values are compared with the production constants of
// ort_session.go (session options, warmup, env var names), so a change on
// either side fails here. The .opt.onnx cache is not implemented in Go
// ([cache.exceptions] of the TOML), so the cache section only pins the
// fixture.

package piperplus

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

type ortSessionContract struct {
	SchemaVersion int `json:"schema_version"`
	Session       struct {
		GraphOptimizationLevel string `json:"graph_optimization_level"`
		ExecutionMode          string `json:"execution_mode"`
		MaxIntraThreads        int    `json:"max_intra_threads"`
		InterOpThreads         int    `json:"inter_op_threads"`
		EnableCpuMemArena      bool   `json:"enable_cpu_mem_arena"`
		EnableMemoryPattern    bool   `json:"enable_memory_pattern"`
		DynamicBlockBase       int    `json:"dynamic_block_base"`
	} `json:"session"`
	Warmup struct {
		PhonemeLength int     `json:"phoneme_length"`
		BosToken      int     `json:"bos_token"`
		EosToken      int     `json:"eos_token"`
		DummyPhoneme  int     `json:"dummy_phoneme"`
		DefaultRuns   int     `json:"default_runs"`
		NoiseScale    float64 `json:"noise_scale"`
		LengthScale   float64 `json:"length_scale"`
		NoiseW        float64 `json:"noise_w"`
	} `json:"warmup"`
	Cache struct {
		OptimizedExtension    string `json:"optimized_extension"`
		SentinelExtension     string `json:"sentinel_extension"`
		SentinelContent       string `json:"sentinel_content"`
		DeviceLabelCpu        string `json:"device_label_cpu"`
		DeviceLabelCudaFormat string `json:"device_label_cuda_format"`
	} `json:"cache"`
	EnvVars struct {
		DisableWarmup string `json:"disable_warmup"`
		DisableCache  string `json:"disable_cache"`
		IntraThreads  string `json:"intra_threads"`
	} `json:"env_vars"`
}

func loadOrtSessionContract(t *testing.T) ortSessionContract {
	t.Helper()
	// Walk up from src/go/piperplus to repo root, then into tests/fixtures.
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("os.Getwd: %v", err)
	}
	repoRoot := wd
	for i := 0; i < 6; i++ {
		candidate := filepath.Join(repoRoot, "tests", "fixtures", "ort_session", "contract.json")
		if _, err := os.Stat(candidate); err == nil {
			data, err := os.ReadFile(candidate)
			if err != nil {
				t.Fatalf("read %s: %v", candidate, err)
			}
			var fixture ortSessionContract
			if err := json.Unmarshal(data, &fixture); err != nil {
				t.Fatalf("parse %s: %v", candidate, err)
			}
			return fixture
		}
		parent := filepath.Dir(repoRoot)
		if parent == repoRoot {
			break
		}
		repoRoot = parent
	}
	t.Fatalf("could not locate tests/fixtures/ort_session/contract.json starting from %s", wd)
	return ortSessionContract{}
}

func TestOrtSessionContract_FixtureSanity(t *testing.T) {
	c := loadOrtSessionContract(t)
	if c.SchemaVersion != 1 {
		t.Errorf("schema_version: got %d, want 1", c.SchemaVersion)
	}
}

func TestOrtSessionContract_SessionConstants(t *testing.T) {
	c := loadOrtSessionContract(t)
	if got := graphOptimizationLevel.String(); got != c.Session.GraphOptimizationLevel {
		t.Errorf("graphOptimizationLevel = %s, fixture graph_optimization_level = %q",
			got, c.Session.GraphOptimizationLevel)
	}
	// ORT spells the mode ORT_SEQUENTIAL; the fixture drops the prefix.
	if got := executionMode.String(); got != "ORT_"+c.Session.ExecutionMode {
		t.Errorf("executionMode = %s, fixture execution_mode = %q",
			got, c.Session.ExecutionMode)
	}
	if maxIntraThreads != c.Session.MaxIntraThreads {
		t.Errorf("maxIntraThreads = %d, fixture max_intra_threads = %d",
			maxIntraThreads, c.Session.MaxIntraThreads)
	}
	if interOpThreads != c.Session.InterOpThreads {
		t.Errorf("interOpThreads = %d, fixture inter_op_threads = %d",
			interOpThreads, c.Session.InterOpThreads)
	}
	if dynamicBlockBase != c.Session.DynamicBlockBase {
		t.Errorf("dynamicBlockBase = %d, fixture dynamic_block_base = %d",
			dynamicBlockBase, c.Session.DynamicBlockBase)
	}
	if enableCPUMemArena != c.Session.EnableCpuMemArena {
		t.Errorf("enableCPUMemArena = %v, fixture enable_cpu_mem_arena = %v",
			enableCPUMemArena, c.Session.EnableCpuMemArena)
	}
	if enableMemPattern != c.Session.EnableMemoryPattern {
		t.Errorf("enableMemPattern = %v, fixture enable_memory_pattern = %v",
			enableMemPattern, c.Session.EnableMemoryPattern)
	}
}

func TestOrtSessionContract_WarmupConstants(t *testing.T) {
	c := loadOrtSessionContract(t)
	if warmupPhonemeLength != c.Warmup.PhonemeLength {
		t.Errorf("warmupPhonemeLength = %d, fixture phoneme_length = %d",
			warmupPhonemeLength, c.Warmup.PhonemeLength)
	}
	if warmupBosToken != c.Warmup.BosToken {
		t.Errorf("warmupBosToken = %d, fixture bos_token = %d", warmupBosToken, c.Warmup.BosToken)
	}
	if warmupEosToken != c.Warmup.EosToken {
		t.Errorf("warmupEosToken = %d, fixture eos_token = %d", warmupEosToken, c.Warmup.EosToken)
	}
	if warmupDummyPhoneme != c.Warmup.DummyPhoneme {
		t.Errorf("warmupDummyPhoneme = %d, fixture dummy_phoneme = %d",
			warmupDummyPhoneme, c.Warmup.DummyPhoneme)
	}
	if defaultWarmupRuns != c.Warmup.DefaultRuns {
		t.Errorf("defaultWarmupRuns = %d, fixture default_runs = %d",
			defaultWarmupRuns, c.Warmup.DefaultRuns)
	}
}

func TestOrtSessionContract_WarmupScales(t *testing.T) {
	c := loadOrtSessionContract(t)
	// The constants are float32 (the scales tensor type); compare in float32.
	if warmupNoiseScale != float32(c.Warmup.NoiseScale) {
		t.Errorf("warmupNoiseScale = %v, fixture noise_scale = %v", warmupNoiseScale, c.Warmup.NoiseScale)
	}
	if warmupLengthScale != float32(c.Warmup.LengthScale) {
		t.Errorf("warmupLengthScale = %v, fixture length_scale = %v", warmupLengthScale, c.Warmup.LengthScale)
	}
	if warmupNoiseW != float32(c.Warmup.NoiseW) {
		t.Errorf("warmupNoiseW = %v, fixture noise_w = %v", warmupNoiseW, c.Warmup.NoiseW)
	}
}

// The Go runtime has no .opt.onnx cache yet ([cache.exceptions] of
// docs/spec/ort-session-contract.toml), so there are no production
// constants to compare: this only pins the fixture values.
func TestOrtSessionContract_CacheConventions(t *testing.T) {
	c := loadOrtSessionContract(t)
	if c.Cache.OptimizedExtension != "opt.onnx" {
		t.Errorf("cache.optimized_extension: got %q, want %q",
			c.Cache.OptimizedExtension, "opt.onnx")
	}
	if c.Cache.SentinelExtension != "opt.onnx.ok" {
		t.Errorf("cache.sentinel_extension: got %q, want %q",
			c.Cache.SentinelExtension, "opt.onnx.ok")
	}
	if c.Cache.SentinelContent != "ok" {
		t.Errorf("cache.sentinel_content: got %q, want %q",
			c.Cache.SentinelContent, "ok")
	}
	if c.Cache.DeviceLabelCpu != "cpu" {
		t.Errorf("cache.device_label_cpu: got %q, want %q",
			c.Cache.DeviceLabelCpu, "cpu")
	}
}

func TestOrtSessionContract_EnvVarNames(t *testing.T) {
	c := loadOrtSessionContract(t)
	if envDisableWarmup != c.EnvVars.DisableWarmup {
		t.Errorf("envDisableWarmup = %q, fixture disable_warmup = %q",
			envDisableWarmup, c.EnvVars.DisableWarmup)
	}
	if envIntraThreads != c.EnvVars.IntraThreads {
		t.Errorf("envIntraThreads = %q, fixture intra_threads = %q",
			envIntraThreads, c.EnvVars.IntraThreads)
	}
	// PIPER_PLUS_DISABLE_CACHE has no Go reader (no cache, see above).
	if c.EnvVars.DisableCache != "PIPER_PLUS_DISABLE_CACHE" {
		t.Errorf("env_vars.disable_cache: got %q, want %q",
			c.EnvVars.DisableCache, "PIPER_PLUS_DISABLE_CACHE")
	}
}

// NOTE: configureSessionOptions() needs an initialized ONNX Runtime, which
// the unit-test path does not have. The session settings themselves are
// checked against the constants above here; ort_session_integration_test.go
// (build tag `integration`) checks that configureSessionOptions actually
// applies them and that LoadVoice runs the warmup on a real model.

func abs(f float64) float64 {
	if f < 0 {
		return -f
	}
	return f
}
