//go:build integration

package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// The integration tests run the CLI as a child process: the test binary
// re-runs itself with cliHelperEnv set, and TestCLIHelperProcess calls
// main() with the arguments after "--". Each run gets fresh flag variables,
// its own stdout / stderr and a real exit code, so the tests can run with
// t.Parallel() and see exactly what a user sees (the one "piper-plus: "
// error line, no stack trace, the exit status).
const cliHelperEnv = "PIPER_PLUS_GO_CLI_TEST_HELPER"

// TestCLIHelperProcess is not a test: it is the CLI when cliHelperEnv is set.
func TestCLIHelperProcess(t *testing.T) {
	if os.Getenv(cliHelperEnv) != "1" {
		return
	}
	args := os.Args
	for i, a := range args {
		if a == "--" {
			args = args[i+1:]
			break
		}
	}
	os.Args = append([]string{"piper-plus"}, args...)
	main() // os.Exit(1) on error
	os.Exit(0)
}

// cliResult is what one CLI run wrote and returned.
type cliResult struct {
	stdout []byte
	stderr string
	code   int
}

// runCLI runs piper-plus with args (and stdin, when not nil) in a child
// process. The load-time warmup is enabled and the model notice disabled.
func runCLI(t *testing.T, stdin []byte, args ...string) cliResult {
	t.Helper()
	cmd := exec.Command(os.Args[0], append([]string{"-test.run=^TestCLIHelperProcess$", "--"}, args...)...)
	cmd.Env = append(os.Environ(), cliHelperEnv+"=1", "PIPER_PLUS_DISABLE_WARMUP=", "PIPER_PLUS_DISABLE_MODEL_NOTICE=1")
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	res := cliResult{stdout: stdout.Bytes(), stderr: stderr.String()}
	var exitErr *exec.ExitError
	switch {
	case err == nil:
	case errors.As(err, &exitErr):
		res.code = exitErr.ExitCode()
	default:
		t.Fatalf("run piper-plus %v: %v", args, err)
	}
	return res
}

// errorLines returns the stderr lines that start with "piper-plus: " (the
// error line; log records start with "time=").
func (r cliResult) errorLines() []string {
	var out []string
	for _, line := range strings.Split(r.stderr, "\n") {
		if strings.HasPrefix(line, "piper-plus: ") {
			out = append(out, line)
		}
	}
	return out
}

// requireErrorLine checks a failed run: non-zero exit, exactly one stderr
// line starting with "piper-plus: ", starting with prefix, and no stack trace.
func requireErrorLine(t *testing.T, label string, r cliResult, prefix string) {
	t.Helper()
	if r.code == 0 {
		t.Errorf("%s: exit 0, want non-zero (stderr:\n%s)", label, r.stderr)
		return
	}
	lines := r.errorLines()
	if len(lines) != 1 || !strings.HasPrefix(lines[0], prefix) {
		t.Errorf("%s: error lines %q, want one line starting with %q (stderr:\n%s)", label, lines, prefix, r.stderr)
	}
	for _, trace := range []string{"goroutine ", "panic:"} {
		if strings.Contains(r.stderr, trace) {
			t.Errorf("%s: stderr has a stack trace (%q):\n%s", label, trace, r.stderr)
		}
	}
}
