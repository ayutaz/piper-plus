package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

type phonemeSilenceFixture struct {
	Cases []struct {
		Args     []string           `json:"args"`
		Expected map[string]float64 `json:"expected"`
	} `json:"cases"`
}

func loadPhonemeSilenceFixture(t *testing.T) phonemeSilenceFixture {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Clean(filepath.Join(filepath.Dir(file), "../../../.."))
	data, err := os.ReadFile(filepath.Join(root, "tests/fixtures/cli/phoneme_silence_args.json"))
	if err != nil {
		t.Fatalf("read shared phoneme-silence fixture: %v", err)
	}
	var fixture phonemeSilenceFixture
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatalf("parse shared phoneme-silence fixture: %v", err)
	}
	return fixture
}

// TestRootCmd_BasicMetadata pins the rootCmd metadata so renaming the binary
// or losing SilenceUsage requires an explicit test update.
func TestRootCmd_BasicMetadata(t *testing.T) {
	if rootCmd.Use != "piper-plus" {
		t.Errorf("rootCmd.Use = %q, want %q", rootCmd.Use, "piper-plus")
	}
	if rootCmd.Short == "" {
		t.Error("rootCmd.Short should not be empty")
	}
	if !rootCmd.SilenceUsage {
		t.Error("rootCmd.SilenceUsage should be true")
	}
}

// TestRootCmd_HelpRunsCleanly invokes --help via the cobra entry point and
// checks the output contains expected sections.
func TestRootCmd_HelpRunsCleanly(t *testing.T) {
	rootCmd.InitDefaultHelpFlag()
	helpFlag := rootCmd.Flags().Lookup("help")
	var helpValue string
	var helpChanged bool
	if helpFlag != nil {
		helpValue = helpFlag.Value.String()
		helpChanged = helpFlag.Changed
	}
	var buf bytes.Buffer
	rootCmd.SetOut(&buf)
	rootCmd.SetErr(&buf)
	rootCmd.SetArgs([]string{"--help"})
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		rootCmd.SetOut(nil)
		rootCmd.SetErr(nil)
		if helpFlag != nil {
			_ = helpFlag.Value.Set(helpValue)
			helpFlag.Changed = helpChanged
		}
	})

	if err := rootCmd.Execute(); err != nil {
		t.Fatalf("rootCmd --help returned error: %v", err)
	}
	out := buf.String()
	for _, want := range []string{"Usage", "Flags"} {
		if !strings.Contains(out, want) {
			t.Errorf("--help output missing %q; got:\n%s", want, out)
		}
	}
}

// TestRootCmd_RejectsInvalidFlag ensures cobra fails with a non-zero error on
// unknown flags so flag-name typos surface immediately.
func TestRootCmd_RejectsInvalidFlag(t *testing.T) {
	rootCmd.SetArgs([]string{"--definitely-not-a-real-flag"})
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
	})

	var buf bytes.Buffer
	rootCmd.SetOut(&buf)
	rootCmd.SetErr(&buf)

	if err := rootCmd.Execute(); err == nil {
		t.Fatal("rootCmd should fail on unknown flag")
	}
}

func TestRootCmd_RejectsPhonemeSilenceWithTiming(t *testing.T) {
	rootCmd.SetArgs([]string{"--phoneme-silence", "a:0.1", "--output-timing", "timing.json"})
	t.Cleanup(func() {
		rootCmd.SetArgs(nil)
		phonemeSilence = nil
		timingOutput = ""
	})

	err := rootCmd.Execute()
	if err == nil || !strings.Contains(err.Error(), "--phoneme-silence cannot be combined with --output-timing") {
		t.Fatalf("expected early segmented timing rejection, got %v", err)
	}
}

// TestRootCmd_PersistentFlags_Defined pins the persistent flag surface that
// applies to both `piper-plus` and `piper-plus serve` so contracts with
// embedders don't drift.
func TestRootCmd_PersistentFlags_Defined(t *testing.T) {
	persistent := []struct {
		name string
	}{
		{"model"},
		{"config"},
		{"device"},
		{"debug"},
		{"quiet"},
		{"custom-dict"},
		{"model-dir"},
	}
	for _, c := range persistent {
		if rootCmd.PersistentFlags().Lookup(c.name) == nil {
			t.Errorf("persistent flag --%s not registered", c.name)
		}
	}
}

// TestRootCmd_LocalFlags_Defined pins the synthesize-mode flags that are
// shared with the Rust / Python / C# CLIs.
func TestRootCmd_LocalFlags_Defined(t *testing.T) {
	flags := []string{
		"text", "language", "speaker", "output-file", "output-dir",
		"noise-scale", "length-scale", "noise-w", "sentence-silence",
		"streaming", "batch", "output-timing", "timing-format",
		"version", "output-raw", "json-input", "list-models",
		"download-model", "phoneme-silence",
		"reference-audio", "speaker-embedding", "speaker-encoder-model",
	}
	for _, name := range flags {
		if rootCmd.Flags().Lookup(name) == nil {
			t.Errorf("local flag --%s not registered", name)
		}
	}
}

func TestPhonemeSilenceArgs_ConsumeSharedFixture(t *testing.T) {
	fixture := loadPhonemeSilenceFixture(t)
	for _, testCase := range fixture.Cases {
		var values []string
		for i, arg := range testCase.Args {
			if (arg == "--phoneme-silence" || arg == "--phoneme_silence") && i+1 < len(testCase.Args) {
				values = append(values, testCase.Args[i+1])
			}
		}
		actual, err := parsePhonemeSilenceArgs(values)
		if err != nil {
			t.Fatalf("fixture case %v: %v", testCase.Args, err)
		}
		if len(actual) != len(testCase.Expected) {
			t.Fatalf("fixture case %v: got %v, want %v", testCase.Args, actual, testCase.Expected)
		}
		for phoneme, expected := range testCase.Expected {
			if actual[phoneme] != expected {
				t.Fatalf("fixture case %v: %s=%v, want %v", testCase.Args, phoneme, actual[phoneme], expected)
			}
		}
	}
}

// TestRootCmd_FlagDefaults pins the defaults that are part of the contract.
func TestRootCmd_FlagDefaults(t *testing.T) {
	cases := []struct {
		flag     string
		expected string
	}{
		// The scale flags have no default: unset falls back to config.json's
		// "inference" section, then 0.4 / 1.0 / 0.5 (#1071,
		// TestCLI_ScaleFlagsFollowConfig).
		{"noise-scale", ""},
		{"length-scale", ""},
		{"noise-w", ""},
		{"sentence-silence", "0.2"},
		{"timing-format", "json"},
		{"output-dir", "."},
		{"device", "cpu"},
	}
	for _, c := range cases {
		f := rootCmd.PersistentFlags().Lookup(c.flag)
		if f == nil {
			f = rootCmd.Flags().Lookup(c.flag)
		}
		if f == nil {
			t.Errorf("flag --%s not registered", c.flag)
			continue
		}
		if f.DefValue != c.expected {
			t.Errorf("flag --%s default = %q, want %q", c.flag, f.DefValue, c.expected)
		}
	}
}

// TestRootCmd_ShortFlags pins the short alias surface for end-user scripts.
func TestRootCmd_ShortFlags(t *testing.T) {
	cases := []struct {
		short string
		long  string
	}{
		{"m", "model"},
		{"c", "config"},
		{"q", "quiet"},
		{"t", "text"},
		{"s", "speaker"},
		{"f", "output-file"},
		{"d", "output-dir"},
	}
	for _, c := range cases {
		f := rootCmd.PersistentFlags().Lookup(c.long)
		if f == nil {
			f = rootCmd.Flags().Lookup(c.long)
		}
		if f == nil {
			t.Errorf("flag --%s not registered", c.long)
			continue
		}
		if f.Shorthand != c.short {
			t.Errorf("flag --%s short alias = %q, want %q", c.long, f.Shorthand, c.short)
		}
	}
}

// TestRootCmd_VersionFlagBoolean confirms --version is a bool flag, not a
// global cobra-managed --version (which would short-circuit before our
// runSynthesize handler).
func TestRootCmd_VersionFlagBoolean(t *testing.T) {
	f := rootCmd.Flags().Lookup("version")
	if f == nil {
		t.Fatal("--version flag not registered")
	}
	if f.Value.Type() != "bool" {
		t.Errorf("--version type = %q, want %q", f.Value.Type(), "bool")
	}
}
