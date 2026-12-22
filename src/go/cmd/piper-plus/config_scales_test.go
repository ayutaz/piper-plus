package main

// The CLI scale flags (#1071): a flag that is not given must not override
// config.json's inference section. Cases from the fixture shared by every
// runtime, tests/fixtures/config/config_interpretation_cases.json.

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

const configInterpretationFixture = "tests/fixtures/config/config_interpretation_cases.json"

type cliScaleCases struct {
	Scales struct {
		Cases []struct {
			Name            string              `json:"name"`
			ConfigInference *map[string]float64 `json:"config_inference"`
			Explicit        map[string]float64  `json:"explicit"`
			Expected        map[string]float64  `json:"expected"`
		} `json:"cases"`
	} `json:"scales"`
}

func loadCLIScaleCases(t *testing.T) cliScaleCases {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Clean(filepath.Join(filepath.Dir(file), "../../../.."))
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(configInterpretationFixture)))
	if err != nil {
		t.Fatalf("read %s: %v", configInterpretationFixture, err)
	}
	var cases cliScaleCases
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatalf("parse %s: %v", configInterpretationFixture, err)
	}
	if len(cases.Scales.Cases) == 0 {
		t.Fatalf("%s has no scales cases", configInterpretationFixture)
	}
	return cases
}

// resetScaleFlags puts the three scale flags back to their definition-time
// state (and restores it after the test), since rootCmd is shared.
func resetScaleFlags(t *testing.T) {
	t.Helper()
	reset := func() {
		for _, name := range []string{"noise-scale", "length-scale", "noise-w"} {
			fl := rootCmd.Flags().Lookup(name)
			if fl == nil {
				t.Fatalf("flag --%s is not defined", name)
			}
			if err := fl.Value.Set(fl.DefValue); err != nil {
				t.Fatalf("reset --%s: %v", name, err)
			}
			fl.Changed = false
		}
	}
	reset()
	t.Cleanup(reset)
}

// writeScalesConfig writes a config.json with the case's inference section.
func writeScalesConfig(t *testing.T, inference *map[string]float64) string {
	t.Helper()
	cfg := map[string]any{
		"audio":          map[string]any{"sample_rate": 22050},
		"phoneme_id_map": map[string][]int64{"_": {0}, "^": {1}, "$": {2}},
		"num_speakers":   1,
		"phoneme_type":   "multilingual",
	}
	if inference != nil {
		cfg["inference"] = *inference
	}
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func checkScales(t *testing.T, what string, got [3]float32, want map[string]float64) {
	t.Helper()
	names := [3]string{"noise_scale", "length_scale", "noise_w"}
	for i, name := range names {
		if math.Abs(float64(got[i])-want[name]) > 1e-6 {
			t.Errorf("%s %s = %v, want %v", what, name, got[i], want[name])
		}
	}
}

// TestCLI_ScaleFlagsFollowConfig parses the flags each fixture case gives
// (none, some or all) and checks the scales of both CLI synthesis paths:
// text (buildSynthOpts -> Voice.Synthesize) and phoneme IDs (buildRequest ->
// Voice.SynthesizeFromIDs).
func TestCLI_ScaleFlagsFollowConfig(t *testing.T) {
	flagNames := map[string]string{"noise_scale": "--noise-scale", "length_scale": "--length-scale", "noise_w": "--noise-w"}
	for _, tc := range loadCLIScaleCases(t).Scales.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			resetScaleFlags(t)
			var args []string
			for key, v := range tc.Explicit {
				args = append(args, flagNames[key]+"="+strconv.FormatFloat(v, 'g', -1, 64))
			}
			if err := rootCmd.ParseFlags(args); err != nil {
				t.Fatalf("parse %v: %v", args, err)
			}
			cfg, err := piperplus.LoadConfig(writeScalesConfig(t, tc.ConfigInference))
			if err != nil {
				t.Fatalf("LoadConfig: %v", err)
			}

			so := piperplus.ResolveSynthesisOptions(cfg, buildSynthOpts()...)
			checkScales(t, "text path", [3]float32{so.NoiseScale, so.LengthScale, so.NoiseW}, tc.Expected)

			req := buildRequest(cfg, &jsonlInput{PhonemeIDs: []int64{1, 2}})
			checkScales(t, "phoneme-ID path", [3]float32{req.NoiseScale, req.LengthScale, req.NoiseW}, tc.Expected)
		})
	}
}

// TestCLI_ScaleFlagsHaveNoDefault: the help must not promise a fixed default
// that would override the config.
func TestCLI_ScaleFlagsHaveNoDefault(t *testing.T) {
	for _, name := range []string{"noise-scale", "length-scale", "noise-w"} {
		fl := rootCmd.Flags().Lookup(name)
		if fl == nil {
			t.Fatalf("flag --%s is not defined", name)
		}
		if fl.DefValue != "" {
			t.Errorf("--%s has default %q; an unset flag must fall back to the config", name, fl.DefValue)
		}
	}
}
