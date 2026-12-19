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
	var buf bytes.Buffer
	rootCmd.SetArgs(args)
	rootCmd.SetOut(&buf)
	rootCmd.SetErr(&buf)
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		rootCmd.SetOut(nil)
		rootCmd.SetErr(nil)
		noiseScale, lengthScale, noiseW = 0.4, 1.0, 0.5
		for _, name := range []string{"noise-scale", "length-scale", "noise-w"} {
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
	for _, c := range f.Cases {
		values := map[string]float32{}
		for k, v := range f.Defaults {
			values[k] = v
		}
		values[c.Scale] = c.Value
		var args []string
		for _, scale := range []string{"noise_scale", "length_scale", "noise_w"} {
			args = append(args, fmt.Sprintf("%s=%v", scaleFlagNames[scale], values[scale]))
		}
		err := runWithScaleFlags(t, args)
		if c.Valid {
			if err == nil || !strings.Contains(err.Error(), "model path required") {
				t.Errorf("%s: %v = %v, want it to reach the model check", c.Name, args, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), "piper-plus: scales: "+c.ErrorCode) {
			t.Errorf("%s: %v = %v, want %q", c.Name, args, err, c.ErrorCode)
		}
	}
}

// NaN is not representable in the JSON fixture.
func TestCLI_ScaleRangeRejectsNaN(t *testing.T) {
	err := runWithScaleFlags(t, []string{"--length-scale=NaN"})
	if err == nil || !strings.Contains(err.Error(), "piper-plus: scales: length-scale-out-of-range") {
		t.Fatalf("--length-scale=NaN = %v, want length-scale-out-of-range", err)
	}
}
