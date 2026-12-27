//go:build integration

package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

// The Go CLI side of docs/spec/output-file-contract.toml: every case of
// tests/fixtures/output_file/output_file_cases.json whose platforms include
// this OS runs the CLI as a child process (the test binary re-run as
// TestCLIHelperProcess, see cli_process_integration_test.go) in a fresh case
// root, with fd 1 set up as the case says, and compares the exit status,
// stderr, stdout and the files with the case's expect block. Nothing here
// derives an expectation from the CLI's own output.

const outputFileCasesFixture = "tests/fixtures/output_file/output_file_cases.json"

// goOutputFileFlags are the flags of the Go CLI in the contract
// ([cli.runtimes.go].flags). A case that requires another flag does not apply.
var goOutputFileFlags = map[string]string{
	"output-file":   "--output-file",
	"output-dir":    "--output-dir",
	"output-timing": "--output-timing",
	"json-input":    "--json-input",
}

type ofSetup struct {
	Op      string `json:"op"`
	Path    string `json:"path"`
	Content string `json:"content"`
	Size    int    `json:"size"`
	Mode    string `json:"mode"`
	Target  string `json:"target"`
}

type ofExpectFile struct {
	Path       string `json:"path"`
	Expect     string `json:"expect"`
	Mode       string `json:"mode"`
	SymlinkTo  string `json:"symlink_to"`
	SameFileAs string `json:"same_file_as"`
}

type ofCase struct {
	ID         string            `json:"id"`
	Platforms  []string          `json:"platforms"`
	SkipAsRoot bool              `json:"skip_as_root"`
	Requires   []string          `json:"requires"`
	Model      string            `json:"model"`
	Input      string            `json:"input"`
	Umask      *string           `json:"umask"`
	Setup      []ofSetup         `json:"setup"`
	Args       map[string]string `json:"args"`
	Stdout     struct {
		Kind   string `json:"kind"`
		Prefix string `json:"prefix"`
	} `json:"stdout"`
	Expect struct {
		ExitCode int `json:"exit_code"`
		Error    *struct {
			Subsystem string `json:"subsystem"`
			Code      string `json:"code"`
		} `json:"error"`
		Stdout            string         `json:"stdout"`
		StderrContainsWAV bool           `json:"stderr_contains_wav"`
		Files             []ofExpectFile `json:"files"`
	} `json:"expect"`
}

type ofFixture struct {
	Models map[string]struct {
		Model  string `json:"model"`
		Config string `json:"config"`
	} `json:"models"`
	Input struct {
		Text     string `json:"text"`
		Language string `json:"language"`
		JSONL    string `json:"jsonl"`
	} `json:"input"`
	Env       map[string]string `json:"env"`
	ErrorLine struct {
		Regex string `json:"regex"`
	} `json:"error_line"`
	ForbiddenStderr []string `json:"forbidden_stderr"`
	ANSIEscapeRegex string   `json:"ansi_escape_regex"`
	Cases           []ofCase `json:"cases"`
}

func loadOutputFileFixture(t *testing.T) ofFixture {
	t.Helper()
	raw, err := os.ReadFile(repoFixturePath(t, outputFileCasesFixture))
	if err != nil {
		t.Fatal(err)
	}
	var fx ofFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	if len(fx.Cases) == 0 {
		t.Fatal("no cases")
	}
	return fx
}

func ofPlatform() string {
	if runtime.GOOS == "windows" {
		return "windows"
	}
	return "posix"
}

// ofApplies reports whether a case runs here: its platform, the user (root
// is not stopped by permission bits) and the Go CLI's flags.
func ofApplies(c ofCase) bool {
	platformOK := false
	for _, p := range c.Platforms {
		if p == ofPlatform() {
			platformOK = true
		}
	}
	if !platformOK {
		return false
	}
	if c.SkipAsRoot && os.Geteuid() == 0 {
		return false
	}
	for _, r := range c.Requires {
		if _, ok := goOutputFileFlags[r]; !ok {
			return false
		}
	}
	return true
}

func TestCLI_OutputFile(t *testing.T) {
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	fx := loadOutputFileFixture(t)
	ran := 0
	for _, c := range fx.Cases {
		if !ofApplies(c) {
			// Not a skip: the case is for another OS, for a non-root user,
			// or for a flag the Go CLI does not have.
			continue
		}
		ran++
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			runOutputFileCase(t, fx, c)
		})
	}
	if ran == 0 {
		t.Fatal("no case applies to the Go CLI on this platform")
	}
}

// ofResolve turns a case path into a path on this machine: relative paths
// are under root; an absolute one is used as written (on Windows, on the
// drive of root).
func ofResolve(root, p string) string {
	if strings.HasPrefix(p, "/") {
		if runtime.GOOS == "windows" {
			return filepath.VolumeName(root) + filepath.FromSlash(p)
		}
		return p
	}
	return filepath.Join(root, filepath.FromSlash(p))
}

func ofCopyFile(t *testing.T, src, dst string) {
	t.Helper()
	data, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func ofParseMode(t *testing.T, s string) os.FileMode {
	t.Helper()
	v, err := strconv.ParseUint(s, 8, 32)
	if err != nil {
		t.Fatalf("mode %q: %v", s, err)
	}
	return os.FileMode(v)
}

func runOutputFileCase(t *testing.T, fx ofFixture, c ofCase) {
	root := t.TempDir()
	scratch := t.TempDir()

	// The model and its config go into their own directory, so the case
	// root holds only what the case writes.
	model := fx.Models[c.Model]
	if model.Model == "" {
		t.Fatalf("unknown model %q", c.Model)
	}
	modelDir := t.TempDir()
	modelPath := filepath.Join(modelDir, filepath.Base(model.Model))
	configPath := filepath.Join(modelDir, filepath.Base(model.Config))
	ofCopyFile(t, repoFixturePath(t, model.Model), modelPath)
	ofCopyFile(t, repoFixturePath(t, model.Config), configPath)
	sampleRate := ofConfigSampleRate(t, configPath)

	// Setup.
	unchanged := map[string][]byte{}
	var fifoPath string
	for _, s := range c.Setup {
		p := ofResolve(root, s.Path)
		switch s.Op {
		case "file":
			data := append([]byte(s.Content), bytes.Repeat([]byte("x"), s.Size)...)
			if err := os.WriteFile(p, data, 0o644); err != nil {
				t.Fatal(err)
			}
			if s.Mode != "" {
				if err := os.Chmod(p, ofParseMode(t, s.Mode)); err != nil {
					t.Fatal(err)
				}
			}
			unchanged[s.Path] = data
		case "dir":
			if err := os.MkdirAll(p, 0o755); err != nil {
				t.Fatal(err)
			}
			if s.Mode != "" {
				mode := ofParseMode(t, s.Mode)
				if err := os.Chmod(p, mode); err != nil {
					t.Fatal(err)
				}
				// Let t.TempDir's cleanup remove what is inside.
				t.Cleanup(func() { _ = os.Chmod(p, 0o755) })
			}
		case "symlink":
			if err := os.Symlink(filepath.FromSlash(s.Target), p); err != nil {
				t.Fatal(err)
			}
		case "hardlink":
			if err := os.Link(ofResolve(root, s.Target), p); err != nil {
				t.Fatal(err)
			}
		case "fifo":
			ofMkfifo(t, p)
			fifoPath = p
		default:
			t.Fatalf("unknown setup op %q", s.Op)
		}
	}

	// Arguments.
	args := []string{"--model", modelPath, "--config", configPath}
	var stdin []byte
	switch c.Input {
	case "default":
		args = append(args, "--text", fx.Input.Text, "--language", fx.Input.Language)
	case "jsonl":
		args = append(args, "--json-input")
		stdin = []byte(fx.Input.JSONL + "\n")
	default:
		t.Fatalf("unknown input %q", c.Input)
	}
	for _, name := range []string{"output-file", "output-dir", "output-timing"} {
		if v, ok := c.Args[name]; ok {
			args = append(args, goOutputFileFlags[name], v)
		}
	}

	self, err := filepath.Abs(os.Args[0])
	if err != nil {
		t.Fatal(err)
	}
	argv := append([]string{self, "-test.run=^TestCLIHelperProcess$", "--"}, args...)
	if c.Umask != nil && runtime.GOOS != "windows" {
		argv = append([]string{"/bin/sh", "-c", `umask "$1"; shift; exec "$@"`, "sh", *c.Umask}, argv...)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	cmd.Dir = root
	cmd.Env = append(os.Environ(), cliHelperEnv+"=1", "PIPER_PLUS_DISABLE_MODEL_NOTICE=1")
	for k, v := range fx.Env {
		cmd.Env = append(cmd.Env, k+"="+v)
	}
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr

	// fd 1.
	prefix := []byte(c.Stdout.Prefix)
	var stdoutDone chan []byte
	var stdoutFile string
	var childEnd io.Closer
	switch c.Stdout.Kind {
	case "", "pipe":
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		cmd.Stdout = w
		childEnd = w
		stdoutDone = ofReadAll(r)
	case "file", "append":
		stdoutFile = filepath.Join(scratch, "stdout.bin")
		if err := os.WriteFile(stdoutFile, prefix, 0o644); err != nil {
			t.Fatal(err)
		}
		flag := os.O_WRONLY
		if c.Stdout.Kind == "append" {
			flag |= os.O_APPEND
		}
		f, err := os.OpenFile(stdoutFile, flag, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.Seek(0, io.SeekEnd); err != nil {
			t.Fatal(err)
		}
		cmd.Stdout = f
		childEnd = f
	case "socket":
		parent, child := ofSocketpair(t)
		cmd.Stdout = child
		childEnd = child
		stdoutDone = ofReadAll(parent)
	case "closed":
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		_ = r.Close()
		cmd.Stdout = w
		childEnd = w
	default:
		t.Fatalf("unknown stdout kind %q", c.Stdout.Kind)
	}

	var fifoDone chan []byte
	if fifoPath != "" {
		fifoDone = make(chan []byte, 1)
		go func() {
			f, err := os.Open(fifoPath) // blocks until a writer opens it
			if err != nil {
				fifoDone <- nil
				return
			}
			data, _ := io.ReadAll(f)
			_ = f.Close()
			fifoDone <- data
		}()
	}

	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	_ = childEnd.Close()
	waitErr := cmd.Wait()
	code := 0
	var exitErr *exec.ExitError
	switch {
	case waitErr == nil:
	case errors.As(waitErr, &exitErr):
		code = exitErr.ExitCode()
	default:
		t.Fatalf("run CLI: %v", waitErr)
	}

	var stdout []byte
	switch {
	case stdoutDone != nil:
		stdout = <-stdoutDone
	case stdoutFile != "":
		stdout, err = os.ReadFile(stdoutFile)
		if err != nil {
			t.Fatal(err)
		}
	}
	var fifoData []byte
	if fifoDone != nil {
		ofUnblockFifo(fifoPath)
		fifoData = <-fifoDone
	}

	errOut := stderr.Bytes()
	label := fmt.Sprintf("%s (exit %d, stderr:\n%s)", c.ID, code, ofPrintable(errOut))

	if code != c.Expect.ExitCode {
		t.Errorf("exit %d, want %d: %s", code, c.Expect.ExitCode, label)
	}

	// stderr: the error line and the forbidden patterns, per line after the
	// ANSI escapes are removed.
	ansi := regexp.MustCompile(fx.ANSIEscapeRegex)
	errRE := regexp.MustCompile(fx.ErrorLine.Regex)
	var forbidden []*regexp.Regexp
	for _, p := range fx.ForbiddenStderr {
		forbidden = append(forbidden, regexp.MustCompile(p))
	}
	var errLines [][]string
	for _, line := range strings.Split(string(errOut), "\n") {
		line = strings.TrimSuffix(ansi.ReplaceAllString(line, ""), "\r")
		if m := errRE.FindStringSubmatch(line); m != nil {
			errLines = append(errLines, m)
		}
		for _, re := range forbidden {
			if re.MatchString(line) {
				t.Errorf("stderr line %q matches forbidden %q: %s", line, re, label)
			}
		}
	}
	if c.Expect.Error == nil {
		if len(errLines) != 0 {
			t.Errorf("error lines %q, want none: %s", errLines, label)
		}
	} else {
		want := c.Expect.Error
		if len(errLines) != 1 {
			t.Errorf("%d error lines, want one %s: %s line: %s", len(errLines), want.Subsystem, want.Code, label)
		} else {
			m := errLines[0]
			if m[1] != want.Subsystem || m[2] != want.Code {
				t.Errorf("error line %q, want %s: %s: %s", m[0], want.Subsystem, want.Code, label)
			}
			if want.Subsystem != "inference" {
				path := c.Args[want.Subsystem]
				if m[3] != path && !strings.HasPrefix(m[3], path+": ") {
					t.Errorf("error line %q does not name the path %q: %s", m[0], path, label)
				}
			}
		}
	}

	// stdout.
	switch c.Expect.Stdout {
	case "any":
	case "empty":
		if len(stdout) != 0 {
			t.Errorf("stdout has %d bytes, want none: %s", len(stdout), label)
		}
	case "wav":
		if err := ofCheckWAV(stdout, sampleRate); err != nil {
			t.Errorf("stdout is not one complete WAV: %v: %s", err, label)
		}
	case "prefix-then-wav":
		if !bytes.HasPrefix(stdout, prefix) {
			t.Errorf("stdout does not start with the prefix %q (first bytes %q): %s", prefix, ofHead(stdout), label)
		} else if err := ofCheckWAV(stdout[len(prefix):], sampleRate); err != nil {
			t.Errorf("stdout after the prefix is not one complete WAV: %v: %s", err, label)
		}
	case "timing":
		if len(stdout) == 0 || bytes.HasPrefix(stdout, []byte("RIFF")) {
			t.Errorf("stdout is not timing (%d bytes, first %q): %s", len(stdout), ofHead(stdout), label)
		}
	default:
		t.Fatalf("unknown stdout expectation %q", c.Expect.Stdout)
	}
	if c.Expect.StderrContainsWAV {
		i := bytes.Index(errOut, []byte("RIFF"))
		if i < 0 || len(errOut) < i+8 {
			t.Errorf("stderr holds no WAV: %s", label)
		} else {
			n := int(binary.LittleEndian.Uint32(errOut[i+4:i+8])) + 8
			if i+n > len(errOut) {
				t.Errorf("stderr holds a cut WAV: %s", label)
			} else if err := ofCheckWAV(errOut[i:i+n], sampleRate); err != nil {
				t.Errorf("stderr WAV: %v: %s", err, label)
			}
		}
	}

	// Files.
	for _, f := range c.Expect.Files {
		p := ofResolve(root, f.Path)
		switch f.Expect {
		case "wav":
			data, err := os.ReadFile(p)
			if err != nil {
				t.Errorf("%s: %v: %s", f.Path, err, label)
			} else if err := ofCheckWAV(data, sampleRate); err != nil {
				t.Errorf("%s is not one complete WAV: %v: %s", f.Path, err, label)
			}
		case "unchanged":
			data, err := os.ReadFile(p)
			if err != nil {
				t.Errorf("%s: %v: %s", f.Path, err, label)
			} else if !bytes.Equal(data, unchanged[f.Path]) {
				t.Errorf("%s changed (%d bytes, first %q): %s", f.Path, len(data), ofHead(data), label)
			}
		case "absent":
			if _, err := os.Lstat(p); err == nil {
				t.Errorf("%s exists, want nothing there: %s", f.Path, label)
			}
		case "timing":
			st, err := os.Stat(p)
			data, rerr := os.ReadFile(p)
			switch {
			case err != nil || rerr != nil:
				t.Errorf("%s: %v %v: %s", f.Path, err, rerr, label)
			case !st.Mode().IsRegular() || len(data) == 0 || bytes.HasPrefix(data, []byte("RIFF")):
				t.Errorf("%s is not a timing file (mode %v, %d bytes, first %q): %s", f.Path, st.Mode(), len(data), ofHead(data), label)
			}
		case "directory":
			if st, err := os.Stat(p); err != nil || !st.IsDir() {
				t.Errorf("%s is no longer a directory (%v): %s", f.Path, err, label)
			}
		case "dir-with-one-wav":
			entries, err := os.ReadDir(p)
			if err != nil {
				t.Errorf("%s: %v: %s", f.Path, err, label)
			} else if len(entries) != 1 || !entries[0].Type().IsRegular() {
				t.Errorf("%s holds %d entries, want one WAV file: %s", f.Path, len(entries), label)
			} else {
				data, err := os.ReadFile(filepath.Join(p, entries[0].Name()))
				if err != nil {
					t.Errorf("%s: %v", f.Path, err)
				} else if err := ofCheckWAV(data, sampleRate); err != nil {
					t.Errorf("%s/%s is not one complete WAV: %v: %s", f.Path, entries[0].Name(), err, label)
				}
			}
		case "fifo-wav":
			if err := ofCheckWAV(fifoData, sampleRate); err != nil {
				t.Errorf("what was read from the named pipe %s is not one complete WAV: %v: %s", f.Path, err, label)
			}
		default:
			t.Fatalf("unknown file expectation %q", f.Expect)
		}
		if f.Mode != "" && runtime.GOOS != "windows" {
			if st, err := os.Stat(p); err != nil {
				t.Errorf("%s: %v", f.Path, err)
			} else if got, want := st.Mode().Perm(), ofParseMode(t, f.Mode); got != want {
				t.Errorf("%s mode %#o, want %#o: %s", f.Path, got, want, label)
			}
		}
		if f.SymlinkTo != "" {
			st, err := os.Lstat(p)
			if err != nil || st.Mode()&os.ModeSymlink == 0 {
				t.Errorf("%s is no longer a symbolic link (%v): %s", f.Path, err, label)
			} else if target, err := os.Readlink(p); err != nil || filepath.ToSlash(target) != f.SymlinkTo {
				t.Errorf("%s links to %q (%v), want %q: %s", f.Path, target, err, f.SymlinkTo, label)
			}
		}
		if f.SameFileAs != "" {
			a, errA := os.Stat(p)
			b, errB := os.Stat(ofResolve(root, f.SameFileAs))
			if errA != nil || errB != nil || !os.SameFile(a, b) {
				t.Errorf("%s is not the same file as %s (%v %v): %s", f.Path, f.SameFileAs, errA, errB, label)
			}
		}
	}
}

func ofReadAll(r io.ReadCloser) chan []byte {
	done := make(chan []byte, 1)
	go func() {
		data, _ := io.ReadAll(r)
		_ = r.Close()
		done <- data
	}()
	return done
}

func ofConfigSampleRate(t *testing.T, path string) int {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cfg struct {
		Audio struct {
			SampleRate int `json:"sample_rate"`
		} `json:"audio"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.Audio.SampleRate <= 0 {
		t.Fatalf("%s has no audio.sample_rate", path)
	}
	return cfg.Audio.SampleRate
}

// ofCheckWAV checks one complete WAV: RIFF/WAVE, RIFF size + 8 = length,
// PCM 16-bit mono at sampleRate, a data chunk that is not empty and ends
// the data.
func ofCheckWAV(data []byte, sampleRate int) error {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return fmt.Errorf("no RIFF/WAVE header (%d bytes, first %q)", len(data), ofHead(data))
	}
	if n := int(binary.LittleEndian.Uint32(data[4:8])) + 8; n != len(data) {
		return fmt.Errorf("RIFF size + 8 = %d, length %d", n, len(data))
	}
	fmtOK := false
	for off := 12; off+8 <= len(data); {
		id := string(data[off : off+4])
		size := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		body := off + 8
		if body+size > len(data) {
			return fmt.Errorf("chunk %q runs past the end", id)
		}
		switch id {
		case "fmt ":
			if size < 16 {
				return fmt.Errorf("fmt chunk of %d bytes", size)
			}
			format := binary.LittleEndian.Uint16(data[body:])
			channels := binary.LittleEndian.Uint16(data[body+2:])
			rate := binary.LittleEndian.Uint32(data[body+4:])
			bits := binary.LittleEndian.Uint16(data[body+14:])
			if format != 1 || channels != 1 || bits != 16 || int(rate) != sampleRate {
				return fmt.Errorf("format %d, %d channels, %d bits, %d Hz; want PCM mono 16-bit %d Hz", format, channels, bits, rate, sampleRate)
			}
			fmtOK = true
		case "data":
			if !fmtOK {
				return errors.New("data chunk before fmt chunk")
			}
			if size == 0 {
				return errors.New("empty data chunk")
			}
			if body+size != len(data) {
				return fmt.Errorf("%d bytes after the data chunk", len(data)-body-size)
			}
			return nil
		}
		off = body + size + size%2
	}
	return errors.New("no data chunk")
}

func ofHead(b []byte) []byte {
	if len(b) > 16 {
		return b[:16]
	}
	return b
}

// ofPrintable shows stderr in a failure message with binary bytes (a WAV
// written to stderr) replaced.
func ofPrintable(b []byte) string {
	return strings.Map(func(r rune) rune {
		if r == '\n' || r == '\t' || (r >= 0x20 && r < 0x7f) || r > 0xa0 {
			return r
		}
		return '.'
	}, string(b))
}
