//go:build integration

package main

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The CLI side of B-2 (docs/spec/onnx-io-signature.toml [runtime_feed.cli],
// [runtime_feed.jsonl_ids], [runtime_feed.jsonl_speaker_embedding],
// inference-input-contract.toml, cli-flag-contract.toml
// [speaker_resolution]): every case of
// tests/fixtures/onnx_io_kinds/invalid_input_cases.json whose applies_to
// names "go" runs through the CLI as a child process (runCLI), and the exit
// status, the one "piper-plus: " line, whether the session ran (the
// "onnx feed" debug records of run=synthesis) and the output files are
// compared with the case's expect. The expected values come from the
// fixture, which the training-side infer_onnx generates.

type invalidInputExpect struct {
	Exit             int                    `json:"exit"`
	Code             string                 `json:"code"`
	LinePrefix       string                 `json:"line_prefix"`
	KeyPath          *string                `json:"keypath"`
	StderrErrorLines *int                   `json:"stderr_error_lines"`
	Inference        bool                   `json:"inference"`
	OutputWritten    *bool                  `json:"output_written"`
	QuietStderrLines *int                   `json:"quiet_stderr_lines"`
	JSONLLine        *int                   `json:"jsonl_line"`
	Feed             map[string]cliFeedSpec `json:"feed"`
	ExpectAny        *struct {
		Runtimes     []string `json:"runtimes"`
		LinePrefixes []string `json:"line_prefixes"`
	} `json:"expect_any"`
}

type invalidInputCase struct {
	ID         string             `json:"id"`
	Rule       string             `json:"rule"`
	Model      string             `json:"model"`
	Entry      string             `json:"entry"`
	JSONLText  *string            `json:"jsonl_text"`
	StdinHex   string             `json:"stdin_hex"`
	Text       string             `json:"text"`
	Language   string             `json:"language"`
	Flags      map[string]any     `json:"flags"`
	Config     string             `json:"config"`
	ConfigText *string            `json:"config_text"`
	ConfigDrop []string           `json:"config_drop"`
	ModelFile  string             `json:"model_file"`
	AppliesTo  []string           `json:"applies_to"`
	Expect     invalidInputExpect `json:"expect"`
}

type invalidInputFixture struct {
	FlagNames map[string]map[string]string `json:"flag_names"`
	Cases     []invalidInputCase           `json:"cases"`
}

const invalidInputFixturePath = "tests/fixtures/onnx_io_kinds/invalid_input_cases.json"

// notONNX is the --model file of model_file "not-onnx" (the generator's
// NOT_ONNX bytes).
const notONNX = "this file is not an ONNX model\n"

func loadInvalidInputFixture(t *testing.T) invalidInputFixture {
	t.Helper()
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	raw, err := os.ReadFile(repoFixturePath(t, invalidInputFixturePath))
	if err != nil {
		t.Fatal(err)
	}
	var fx invalidInputFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	if len(fx.Cases) == 0 {
		t.Fatal("no cases")
	}
	return fx
}

func appliesToGo(list []string) bool {
	for _, r := range list {
		if r == "go" {
			return true
		}
	}
	return false
}

// writeNpyEmbedding writes a 1-D float32 .npy of dim values v.
func writeNpyEmbedding(t *testing.T, path string, dim int, v float32) {
	t.Helper()
	header := fmt.Sprintf("{'descr': '<f4', 'fortran_order': False, 'shape': (%d,), }", dim)
	pad := 64 - (10+len(header)+1)%64
	header += strings.Repeat(" ", pad) + "\n"
	buf := []byte("\x93NUMPY\x01\x00")
	buf = binary.LittleEndian.AppendUint16(buf, uint16(len(header)))
	buf = append(buf, header...)
	for i := 0; i < dim; i++ {
		buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
	}
	if err := os.WriteFile(path, buf, 0o600); err != nil {
		t.Fatal(err)
	}
}

// writeSilentWav writes 0.5 s of 16 kHz mono int16 silence.
func writeSilentWav(t *testing.T, path string) {
	t.Helper()
	const n = 8000
	buf := []byte("RIFF")
	buf = binary.LittleEndian.AppendUint32(buf, 36+2*n)
	buf = append(buf, "WAVEfmt "...)
	buf = binary.LittleEndian.AppendUint32(buf, 16)
	buf = binary.LittleEndian.AppendUint16(buf, 1)
	buf = binary.LittleEndian.AppendUint16(buf, 1)
	buf = binary.LittleEndian.AppendUint32(buf, 16000)
	buf = binary.LittleEndian.AppendUint32(buf, 32000)
	buf = binary.LittleEndian.AppendUint16(buf, 2)
	buf = binary.LittleEndian.AppendUint16(buf, 16)
	buf = append(buf, "data"...)
	buf = binary.LittleEndian.AppendUint32(buf, 2*n)
	buf = append(buf, make([]byte, 2*n)...)
	if err := os.WriteFile(path, buf, 0o600); err != nil {
		t.Fatal(err)
	}
}

// invalidInputRun builds the CLI arguments and stdin of a case, as the
// generator builds them for the canonical CLI.
func invalidInputRun(t *testing.T, fx invalidInputFixture, c invalidInputCase, dir string) (args []string, stdin []byte, out string) {
	t.Helper()
	model := repoFixturePath(t, "tests/fixtures/onnx_io_kinds/"+c.Model+".onnx")
	config := repoFixturePath(t, "tests/fixtures/onnx_io_kinds/"+c.Model+".onnx.json")
	if c.ConfigText != nil {
		config = filepath.Join(dir, "config.json")
		if err := os.WriteFile(config, []byte(*c.ConfigText), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if len(c.ConfigDrop) > 0 {
		raw, err := os.ReadFile(config)
		if err != nil {
			t.Fatal(err)
		}
		var data map[string]any
		if err := json.Unmarshal(raw, &data); err != nil {
			t.Fatal(err)
		}
		for _, k := range c.ConfigDrop {
			delete(data, k)
		}
		raw, _ = json.Marshal(data)
		config = filepath.Join(dir, "config.json")
		if err := os.WriteFile(config, raw, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	switch c.ModelFile {
	case "":
	case "not-onnx":
		model = filepath.Join(dir, "model.onnx")
		if err := os.WriteFile(model, []byte(notONNX), 0o600); err != nil {
			t.Fatal(err)
		}
	case "nonexistent":
		model = filepath.Join(dir, "none", "model.onnx")
	default:
		t.Fatalf("unknown model_file %q", c.ModelFile)
	}
	switch c.Config {
	case "":
	case "directory":
		config = filepath.Join(dir, "config.json")
		if err := os.Mkdir(config, 0o700); err != nil {
			t.Fatal(err)
		}
	case "nonexistent":
		config = filepath.Join(dir, "none", "config.json")
	case "absent":
		modelDir := filepath.Join(dir, "model")
		if err := os.Mkdir(modelDir, 0o700); err != nil {
			t.Fatal(err)
		}
		raw, err := os.ReadFile(model)
		if err != nil {
			t.Fatal(err)
		}
		copied := filepath.Join(modelDir, filepath.Base(model))
		if err := os.WriteFile(copied, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		model, config = copied, ""
	default:
		t.Fatalf("unknown config %q", c.Config)
	}
	args = []string{"--model", model}
	if config != "" {
		args = append(args, "--config", config)
	}
	// --debug logs the "onnx feed" records; --no-warmup keeps the only
	// run=synthesis records those of the input.
	args = append(args, "--debug", "--no-warmup")
	flagName := func(abstract string) string {
		name := fx.FlagNames[abstract]["go"]
		if name == "" {
			t.Fatalf("flag_names has no go spelling of %q", abstract)
		}
		return name
	}
	for abstract, value := range c.Flags {
		switch abstract {
		case "speaker":
			n, ok := value.(float64)
			if !ok {
				t.Fatalf("speaker flag %v is not a number", value)
			}
			args = append(args, flagName(abstract), strconv.FormatInt(int64(n), 10))
		case "speaker_embedding_file":
			v := float32(1 / math.Sqrt(192))
			if value == "alternate" {
				v = -v
			}
			emb := filepath.Join(dir, "embedding.npy")
			writeNpyEmbedding(t, emb, 192, v)
			args = append(args, flagName("speaker_embedding"), emb)
		case "speaker_audio":
			audio := filepath.Join(dir, "reference.wav")
			if value == "file" {
				writeSilentWav(t, audio)
			}
			args = append(args, flagName(abstract), audio)
		case "speaker_encoder":
			encoder := filepath.Join(dir, "campplus.onnx")
			if value == "exists" {
				encoder = model
			}
			args = append(args, flagName(abstract), encoder)
		default:
			t.Fatalf("case %s: flag %q has no go spelling", c.ID, abstract)
		}
	}
	switch c.Entry {
	case "text":
		out = filepath.Join(dir, "out.wav")
		args = append(args, "--text", c.Text, "--language", c.Language, "--output-file", out)
	case "jsonl":
		outDir := filepath.Join(dir, "out")
		out = filepath.Join(outDir, "line_001.wav")
		args = append(args, "--json-input", "--output-dir", outDir)
		switch {
		case c.StdinHex != "":
			raw, err := hex.DecodeString(c.StdinHex)
			if err != nil {
				t.Fatal(err)
			}
			stdin = raw
		case c.JSONLText != nil:
			stdin = []byte(*c.JSONLText + "\n")
		default:
			t.Fatalf("case %s: no jsonl_text", c.ID)
		}
	default:
		t.Fatalf("case %s: unknown entry %q", c.ID, c.Entry)
	}
	return args, stdin, out
}

// TestCLI_InvalidInputCases runs every go case of invalid_input_cases.json
// through the CLI: an error case exits 1 with exactly one "piper-plus: "
// line starting with line_prefix (and " [JSONL line N]" for a JSONL line
// error), before the session runs (no run=synthesis feed) unless the case
// says inference, with no audio written and an existing --output-file left
// as it was; under --quiet the line is all of stderr where the case says
// so. A success case exits 0, writes the audio and feeds expect.feed. The
// expectations are read from the fixture, not written here.
func TestCLI_InvalidInputCases(t *testing.T) {
	t.Parallel()
	fx := loadInvalidInputFixture(t)
	n := 0
	for _, c := range fx.Cases {
		if !appliesToGo(c.AppliesTo) {
			continue
		}
		n++
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			args, stdin, out := invalidInputRun(t, fx, c, dir)
			const existing = "existing file, must stay"
			if c.Entry == "text" && c.Expect.Exit != 0 {
				if err := os.WriteFile(out, []byte(existing), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			res := runCLI(t, stdin, args...)
			feeds := feedRecords(t, res.stderr)
			if c.Expect.Exit == 0 {
				if res.code != 0 {
					t.Fatalf("exit %d, want 0:\n%s", res.code, res.stderr)
				}
				if info, err := os.Stat(out); err != nil || info.Size() <= 44 {
					t.Errorf("no audio written to %s (%v)", out, err)
				}
				if len(feeds["synthesis"]) == 0 {
					t.Fatalf("no synthesis feed logged:\n%s", res.stderr)
				}
				for _, f := range feeds["synthesis"] {
					checkCLIFeed(t, c.ID, f, c.Expect.Feed)
				}
				if lines := res.errorLines(); len(lines) != 0 {
					t.Errorf("error lines on a successful run: %q", lines)
				}
				return
			}
			if res.code != c.Expect.Exit {
				t.Errorf("exit %d, want %d (stderr:\n%s)", res.code, c.Expect.Exit, res.stderr)
			}
			prefixes := []string{c.Expect.LinePrefix}
			if a := c.Expect.ExpectAny; a != nil && appliesToGo(a.Runtimes) {
				prefixes = a.LinePrefixes
			}
			lines := res.errorLines()
			matched := false
			for _, p := range prefixes {
				if len(lines) == 1 && strings.HasPrefix(lines[0], p) {
					matched = true
				}
			}
			if !matched {
				t.Errorf("error lines %q, want one line starting with %q (stderr:\n%s)", lines, prefixes, res.stderr)
			}
			// A config value of the wrong type or out of range
			// (inference-input-contract.toml [config_file.wrong_dtype]):
			// the line is line_prefix, one space and the config path read,
			// in brackets, and nothing else.
			if c.Expect.KeyPath != nil && len(lines) == 1 {
				if want := c.Expect.LinePrefix + " [" + argValue(args, "--config") + "]"; lines[0] != want {
					t.Errorf("error line %q, want %q", lines[0], want)
				}
			}
			if c.Expect.JSONLLine != nil && len(lines) == 1 {
				if want := fmt.Sprintf("[JSONL line %d]", *c.Expect.JSONLLine); !strings.HasSuffix(lines[0], want) {
					t.Errorf("error line %q does not end with %q", lines[0], want)
				}
			}
			for _, trace := range []string{"goroutine ", "panic:"} {
				if strings.Contains(res.stderr, trace) {
					t.Errorf("stderr has a stack trace (%q):\n%s", trace, res.stderr)
				}
			}
			// inference false: stopped before the session ran. inference
			// true (the output errors) says the canonical finds the error
			// after its session runs; Go reads the declared outputs at load
			// and refuses the model before running it (checkModelInput), so
			// either is accepted there.
			if ran := len(feeds["synthesis"]) > 0; ran && !c.Expect.Inference {
				t.Errorf("session ran before the error (stderr:\n%s)", res.stderr)
			}
			if len(res.stdout) != 0 {
				t.Errorf("%d bytes on stdout from a failed run", len(res.stdout))
			}
			data, err := os.ReadFile(out)
			switch {
			case c.Entry == "text":
				if string(data) != existing {
					t.Errorf("existing output file changed to %d bytes (%v)", len(data), err)
				}
			case err == nil:
				t.Errorf("failed run left %s (%d bytes)", out, len(data))
			}
			// A config.json error (B-7) is the one stderr line under --quiet
			// too.
			quietLines := c.Expect.QuietStderrLines
			if quietLines == nil && c.Rule == "D-B7" {
				one := 1
				quietLines = &one
			}
			if quietLines != nil {
				qargs := make([]string, 0, len(args))
				for _, a := range args {
					if a != "--debug" {
						qargs = append(qargs, a)
					}
				}
				qdir := filepath.Join(dir, "quiet")
				for i, a := range qargs {
					if a == "--output-dir" {
						qargs[i+1] = qdir
					}
				}
				q := runCLI(t, stdin, append(qargs, "-q")...)
				got := strings.Split(strings.TrimRight(q.stderr, "\n"), "\n")
				if q.code != c.Expect.Exit || len(got) != *quietLines || !strings.HasPrefix(got[0], c.Expect.LinePrefix) {
					t.Errorf("quiet: exit %d, stderr %q; want exit %d and %d line(s) starting with %q",
						q.code, got, c.Expect.Exit, *quietLines, c.Expect.LinePrefix)
				}
			}
		})
	}
	if n == 0 {
		t.Fatal("no case applies to go")
	}
}

// argValue is the value after flag in args ("" when flag is not there).
func argValue(args []string, flag string) string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

// TestServe_ConfigErrorLine: "piper-plus serve" with a config.json value of
// the wrong type stops at startup with the contract line alone, as the
// synthesis CLI does (inference-input-contract.toml [config_file.wrong_dtype]
// entry: an HTTP server stops at startup). The case and its line come from
// the fixture.
func TestServe_ConfigErrorLine(t *testing.T) {
	t.Parallel()
	fx := loadInvalidInputFixture(t)
	var c *invalidInputCase
	for i := range fx.Cases {
		if fx.Cases[i].ID == "config-num-speakers-string" {
			c = &fx.Cases[i]
		}
	}
	if c == nil || c.ConfigText == nil || c.Expect.KeyPath == nil || !appliesToGo(c.AppliesTo) {
		t.Fatal("fixture has no go case config-num-speakers-string with config_text and keypath")
	}
	dir := t.TempDir()
	config := filepath.Join(dir, "config.json")
	if err := os.WriteFile(config, []byte(*c.ConfigText), 0o600); err != nil {
		t.Fatal(err)
	}
	model := repoFixturePath(t, "tests/fixtures/onnx_io_kinds/"+c.Model+".onnx")
	for _, quiet := range []bool{false, true} {
		args := []string{"serve", "--model", model, "--config", config, "--addr", "127.0.0.1:0", "--no-warmup"}
		if quiet {
			args = append(args, "-q")
		}
		res := runCLI(t, nil, args...)
		want := c.Expect.LinePrefix + " [" + config + "]"
		// Under --quiet the line is all of stderr; without it, the one
		// "piper-plus: " line among the log records.
		got := res.errorLines()
		if quiet {
			got = strings.Split(strings.TrimRight(res.stderr, "\n"), "\n")
		}
		if res.code != c.Expect.Exit || len(got) != 1 || got[0] != want {
			t.Errorf("serve (quiet %v): exit %d, stderr %q; want exit %d and the one line %q",
				quiet, res.code, got, c.Expect.Exit, want)
		}
	}
}
