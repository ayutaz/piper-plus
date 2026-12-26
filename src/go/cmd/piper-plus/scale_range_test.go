package main

// --noise-scale / --length-scale / --noise-w acceptance ranges (Issue #1084).
// Spec: docs/spec/inference-input-contract.toml [scales].

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
)

const scaleRangeCasesFixture = "tests/fixtures/phoneme_input/scale_range_cases.json"

type scaleRangeFixture struct {
	Defaults map[string]float32 `json:"defaults"`
	Cases    []struct {
		Name      string  `json:"name"`
		Scale     string  `json:"scale"`
		Value     float32 `json:"value"`
		Valid     bool    `json:"valid"`
		ErrorCode string  `json:"error_code"`
	} `json:"cases"`
}

var scaleFlagNames = map[string]string{
	"noise_scale":  "--noise-scale",
	"length_scale": "--length-scale",
	"noise_w":      "--noise-w",
}

// runWithScaleFlags runs the root command with no model, so a run that
// passes the scale check stops at "model path required".
func runWithScaleFlags(t *testing.T, args []string) error {
	t.Helper()
	t.Setenv("PIPER_PLUS_DEFAULT_MODEL", "")
	// cobra keeps a flag's value and Changed mark between Execute calls (also
	// those of other tests); start each run without --streaming and with none
	// of the flags --streaming refuses marked as given.
	streaming = false
	for _, name := range append([]string{"streaming"}, streamingRejectedFlagNames()...) {
		if f := rootCmd.Flags().Lookup(name); f != nil {
			f.Changed = false
		}
	}
	var buf bytes.Buffer
	rootCmd.SetArgs(args)
	rootCmd.SetOut(&buf)
	rootCmd.SetErr(&buf)
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		rootCmd.SetOut(nil)
		rootCmd.SetErr(nil)
		noiseScale, lengthScale, noiseW = optionalFloat32{}, optionalFloat32{}, optionalFloat32{}
		streaming = false
		for _, name := range []string{"noise-scale", "length-scale", "noise-w", "streaming"} {
			if f := rootCmd.Flags().Lookup(name); f != nil {
				f.Changed = false
			}
		}
	})
	return rootCmd.Execute()
}

func TestCLI_ScaleRangeFixture(t *testing.T) {
	data, err := os.ReadFile(repoFixturePath(t, scaleRangeCasesFixture))
	if err != nil {
		t.Fatal(err)
	}
	var f scaleRangeFixture
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	if len(f.Cases) == 0 {
		t.Fatalf("%s has no cases", scaleRangeCasesFixture)
	}
	// --streaming (#1089) reads the same flags, so its run stops at the same
	// check, before the model is resolved.
	for _, c := range f.Cases {
		for _, extra := range [][]string{nil, {"--streaming"}} {
			checkScaleFlagCase(t, f.Defaults, c.Name, c.Scale, c.Value, c.Valid, c.ErrorCode, extra)
		}
	}
}

func checkScaleFlagCase(t *testing.T, defaults map[string]float32, name, scale string, value float32, valid bool, errorCode string, extra []string) {
	t.Helper()
	values := map[string]float32{}
	for k, v := range defaults {
		values[k] = v
	}
	values[scale] = value
	args := append([]string(nil), extra...)
	for _, s := range []string{"noise_scale", "length_scale", "noise_w"} {
		args = append(args, fmt.Sprintf("%s=%v", scaleFlagNames[s], values[s]))
	}
	err := runWithScaleFlags(t, args)
	if valid {
		if err == nil || !strings.Contains(err.Error(), "model path required") {
			t.Errorf("%s: %v = %v, want it to reach the model check", name, args, err)
		}
		return
	}
	if err == nil || !strings.Contains(err.Error(), "piper-plus: scales: "+errorCode) {
		t.Errorf("%s: %v = %v, want %q", name, args, err, errorCode)
	}
}

// NaN is not representable in the JSON fixture.
func TestCLI_ScaleRangeRejectsNaN(t *testing.T) {
	err := runWithScaleFlags(t, []string{"--length-scale=NaN"})
	if err == nil || !strings.Contains(err.Error(), "piper-plus: scales: length-scale-out-of-range") {
		t.Fatalf("--length-scale=NaN = %v, want length-scale-out-of-range", err)
	}
}

func streamingRejectedFlagNames() []string {
	names := make([]string, 0, len(streamingRejectedFlags))
	for _, f := range streamingRejectedFlags {
		names = append(names, f.name)
	}
	return names
}
