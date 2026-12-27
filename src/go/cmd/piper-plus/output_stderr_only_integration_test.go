//go:build integration && !windows

package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// docs/spec/output-file-contract.toml [std_device]
// nothing_else_on_that_stream: when the WAV or the timing goes to stderr
// (/dev/stderr; POSIX only, Windows has no stderr name), the CLI writes
// nothing else there: no log line, no model usage notice, no
// "piper-plus: durations:" line. The fixture's dev-stderr case checks only
// that stderr holds the WAV, with the notice disabled and a model that has
// durations; these runs turn on what would print the other lines: the model
// is copied as tsukuyomi.onnx (a file name with a usage notice,
// piperplus.ModelNotice) and int64-durations.onnx has no usable durations
// (tests/fixtures/onnx_io_kinds).
func TestCLI_OutputFileStderrCarriesNothingElse(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	fx := loadOutputFileFixture(t)
	for _, tc := range []struct {
		name, model, config string
		args                []string
		stderrWAV           bool // else stderr is the timing (or nothing)
	}{
		{
			name:      "wav-to-dev-stderr-with-notice",
			model:     fx.Models["ok"].Model,
			config:    fx.Models["ok"].Config,
			args:      []string{"--output-file", "/dev/stderr"},
			stderrWAV: true,
		},
		{
			name:      "wav-to-dev-stderr-durations-unavailable",
			model:     "tests/fixtures/onnx_io_kinds/int64-durations.onnx",
			config:    "tests/fixtures/onnx_io_kinds/int64-durations.onnx.json",
			args:      []string{"--output-file", "/dev/stderr", "--output-timing", "timing.json"},
			stderrWAV: true,
		},
		{
			name:   "timing-to-dev-stderr-durations-unavailable",
			model:  "tests/fixtures/onnx_io_kinds/int64-durations.onnx",
			config: "tests/fixtures/onnx_io_kinds/int64-durations.onnx.json",
			args:   []string{"--output-file", "output.wav", "--output-timing", "/dev/stderr"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			modelDir := t.TempDir()
			modelPath := filepath.Join(modelDir, "tsukuyomi.onnx")
			configPath := filepath.Join(modelDir, "tsukuyomi.onnx.json")
			ofCopyFile(t, repoFixturePath(t, tc.model), modelPath)
			ofCopyFile(t, repoFixturePath(t, tc.config), configPath)
			sampleRate := ofConfigSampleRate(t, configPath)

			self, err := filepath.Abs(os.Args[0])
			if err != nil {
				t.Fatal(err)
			}
			args := append([]string{"-test.run=^TestCLIHelperProcess$", "--",
				"--model", modelPath, "--config", configPath,
				"--text", fx.Input.Text, "--language", fx.Input.Language}, tc.args...)
			cmd := exec.Command(self, args...)
			cmd.Dir = root
			// The notice is on: PIPER_PLUS_DISABLE_MODEL_NOTICE is emptied.
			cmd.Env = append(os.Environ(), cliHelperEnv+"=1", "PIPER_PLUS_DISABLE_MODEL_NOTICE=")
			for k, v := range fx.Env {
				cmd.Env = append(cmd.Env, k+"="+v)
			}
			var stdout, stderr bytes.Buffer
			cmd.Stdout, cmd.Stderr = &stdout, &stderr
			err = cmd.Run()
			var exitErr *exec.ExitError
			if err != nil && !errors.As(err, &exitErr) {
				t.Fatal(err)
			}
			if err != nil {
				t.Fatalf("exit %d, want 0 (stderr:\n%s)", exitErr.ExitCode(), ofPrintable(stderr.Bytes()))
			}
			if stdout.Len() != 0 {
				t.Errorf("stdout has %d bytes, want none: %q", stdout.Len(), ofHead(stdout.Bytes()))
			}
			if tc.stderrWAV {
				// The whole of stderr is the one WAV.
				if err := ofCheckWAV(stderr.Bytes(), sampleRate); err != nil {
					t.Errorf("stderr is not only one complete WAV: %v (stderr:\n%s)", err, ofPrintable(stderr.Bytes()))
				}
			} else if stderr.Len() != 0 {
				// No durations: no timing is written, and no line either.
				t.Errorf("stderr has %d bytes, want none (stderr:\n%s)", stderr.Len(), ofPrintable(stderr.Bytes()))
			}
			if _, err := os.Lstat(filepath.Join(root, "timing.json")); err == nil {
				t.Errorf("timing.json written for a model without usable durations")
			}
		})
	}
}
