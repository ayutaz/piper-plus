package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// How the CLI writes the files it is asked for (--output-file / -f, a JSONL
// line's output_file, the files of --output-dir, --output-timing) and the
// one stderr line it prints when it cannot (docs/spec/output-file-contract.toml).
//
//   - A regular path is opened only after the synthesis of what goes in it
//     has finished, created if missing and truncated if present, and written
//     from the start without a seek: no temporary file and no rename, so a
//     symlink is followed, an existing file keeps its mode and hard links,
//     and a new file gets 0666 & ~umask.
//   - Its parent directory is not created (--output-dir is).
//   - A std device name ([std_device]) is not opened: the bytes go to fd 1 /
//     fd 2. A reader that went away (EPIPE) ends the run with exit 0 and no
//     message (errBrokenPipe).
//   - A failure is an *outputError, printed as
//     "piper-plus: <subsystem>: <code> (<path>[: <detail>])" with exit 1.

// The subsystems of the error line ([error_line] subsystems).
const (
	subsystemOutputFile   = "output-file"
	subsystemOutputDir    = "output-dir"
	subsystemOutputTiming = "output-timing"
)

// The codes of the error line ([error_line.codes]).
const (
	codeParentMissing    = "parent-missing"
	codeIsDirectory      = "is-directory"
	codeNotADirectory    = "not-a-directory"
	codePermissionDenied = "permission-denied"
	codeOpenFailed       = "open-failed"
	codeWriteFailed      = "write-failed"
)

// outputError is an output that could not be written: its Error is the
// whole error line.
type outputError struct {
	Subsystem string
	Code      string
	Path      string // as the user gave it
	Err       error
}

func (e *outputError) Error() string {
	detail := ""
	if e.Err != nil {
		var pe *fs.PathError
		msg := e.Err.Error()
		if errors.As(e.Err, &pe) {
			msg = pe.Err.Error()
		}
		detail = ": " + strings.Join(strings.Fields(msg), " ")
	}
	return fmt.Sprintf("piper-plus: %s: %s (%s%s)", e.Subsystem, e.Code, e.Path, detail)
}

func (e *outputError) Unwrap() error { return e.Err }

// errBrokenPipe is a std device whose reader closed it before the CLI
// finished writing: main stops with exit 0 and prints nothing
// ([std_device] broken_pipe).
var errBrokenPipe = errors.New("piper-plus: the reader of standard output went away")

// inferenceRunFailedLine returns the error line of a synthesis that failed
// inside ONNX Runtime ("piper-plus: inference: run-failed (<reason>)"), and
// false when err is not one.
func inferenceRunFailedLine(err error) (string, bool) {
	var ie *piperplus.InferenceError
	if !errors.As(err, &ie) || !ie.RunFailed {
		return "", false
	}
	reason := ie.Msg
	if ie.Err != nil {
		reason = ie.Err.Error()
	}
	return "piper-plus: inference: run-failed (" + strings.Join(strings.Fields(reason), " ") + ")", true
}

// stdDevice tells which std stream a path names: 1 (stdout), 2 (stderr) or
// 0 (a regular path). The comparison is on the exact string; on Windows only
// "-" is a std device ([std_device]).
func stdDevice(path string) int {
	if path == "-" {
		return 1
	}
	if runtime.GOOS == "windows" {
		return 0
	}
	switch path {
	case "/dev/stdout", "/dev/fd/1", "/proc/self/fd/1":
		return 1
	case "/dev/stderr", "/dev/fd/2", "/proc/self/fd/2":
		return 2
	}
	return 0
}

// stdStream is a writer on fd 1 or fd 2 that reports a reader gone away
// (EPIPE) as errBrokenPipe.
type stdStream struct{ f *os.File }

func (s stdStream) Write(p []byte) (int, error) {
	n, err := s.f.Write(p)
	if err != nil && isBrokenPipe(err) {
		return n, errBrokenPipe
	}
	return n, err
}

// stdout is the CLI's raw stdout (--output-raw, --streaming): a reader gone
// away ends the run like a std device's.
var stdout io.Writer = stdStream{os.Stdout}

// isBrokenPipe reports whether err is a write to a pipe or socket whose
// reader closed it.
func isBrokenPipe(err error) bool {
	if errors.Is(err, syscall.EPIPE) {
		return true
	}
	return isPlatformBrokenPipe(err)
}

// writeOutput writes the bytes write produces to path for subsystem: to fd 1
// / fd 2 for a std device name, else to the path itself ([regular_path]).
func writeOutput(subsystem, path string, write func(io.Writer) error) error {
	switch stdDevice(path) {
	case 1:
		return writeStd(os.Stdout, subsystem, path, write)
	case 2:
		return writeStd(os.Stderr, subsystem, path, write)
	}
	if err := checkOutputPath(subsystem, path); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o666)
	if err != nil {
		return &outputError{Subsystem: subsystem, Code: openErrorCode(err), Path: path, Err: err}
	}
	bw := bufio.NewWriter(f)
	err = write(bw)
	if err == nil {
		err = bw.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return &outputError{Subsystem: subsystem, Code: codeWriteFailed, Path: path, Err: err}
	}
	return nil
}

// writeStd writes to fd 1 / fd 2 in order, with no open, seek or truncate.
func writeStd(f *os.File, subsystem, path string, write func(io.Writer) error) error {
	bw := bufio.NewWriter(stdStream{f})
	err := write(bw)
	if err == nil {
		err = bw.Flush()
	}
	switch {
	case err == nil:
		return nil
	case errors.Is(err, errBrokenPipe):
		return errBrokenPipe
	default:
		return &outputError{Subsystem: subsystem, Code: codeWriteFailed, Path: path, Err: err}
	}
}

// checkOutputPath tells apart, before the open, the failures the OS reports
// alike (Windows reports a directory as access denied, and a parent that is
// a file as a missing path): the path is a directory, the parent directory
// is missing, or a parent component is a file.
func checkOutputPath(subsystem, path string) error {
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		return &outputError{Subsystem: subsystem, Code: codeIsDirectory, Path: path}
	}
	parent := filepath.Dir(path)
	st, err := os.Stat(parent)
	switch {
	case err == nil && !st.IsDir():
		return &outputError{Subsystem: subsystem, Code: codeNotADirectory, Path: path}
	case err == nil:
		return nil
	case errors.Is(err, syscall.ENOTDIR):
		return &outputError{Subsystem: subsystem, Code: codeNotADirectory, Path: path}
	case errors.Is(err, fs.ErrNotExist):
		// The nearest ancestor that exists: a file there is a parent
		// component that is not a directory, else the parent is missing.
		for dir := filepath.Dir(parent); ; dir = filepath.Dir(dir) {
			if st, err := os.Stat(dir); err == nil {
				if !st.IsDir() {
					return &outputError{Subsystem: subsystem, Code: codeNotADirectory, Path: path}
				}
				break
			}
			if next := filepath.Dir(dir); next == dir {
				break
			}
		}
		return &outputError{Subsystem: subsystem, Code: codeParentMissing, Path: path}
	}
	return nil
}

// openErrorCode is the code of a failed open of an output path.
func openErrorCode(err error) string {
	switch {
	case errors.Is(err, syscall.EISDIR):
		return codeIsDirectory
	case errors.Is(err, syscall.ENOTDIR):
		return codeNotADirectory
	case errors.Is(err, fs.ErrPermission):
		return codePermissionDenied
	case errors.Is(err, fs.ErrNotExist):
		return codeParentMissing
	}
	return codeOpenFailed
}

// ensureOutputDir creates --output-dir with its parents when missing
// ([output_dir] create_missing). A path that exists and is not a directory
// is not-a-directory.
func ensureOutputDir(dir string) error {
	st, err := os.Stat(dir)
	if err == nil {
		if !st.IsDir() {
			return &outputError{Subsystem: subsystemOutputDir, Code: codeNotADirectory, Path: dir}
		}
		return nil
	}
	if err := os.MkdirAll(dir, 0o777); err != nil {
		code := openErrorCode(err)
		if code == codeParentMissing || code == codeIsDirectory {
			code = codeOpenFailed
		}
		return &outputError{Subsystem: subsystemOutputDir, Code: code, Path: dir, Err: err}
	}
	return nil
}

// stderrCarriesOutput reports whether the audio or the timing of this run
// goes to stderr; then the CLI writes nothing else there (no log line,
// [std_device] nothing_else_on_that_stream).
func stderrCarriesOutput(paths ...string) bool {
	for _, p := range paths {
		if stdDevice(p) == 2 {
			return true
		}
	}
	return false
}
