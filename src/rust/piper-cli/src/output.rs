//! How the CLI writes the files it is asked for: `--output-file`, a JSONL
//! line's `output_file`, the files of `--output-dir`, `--output-timing`
//! (`docs/spec/output-file-contract.toml`).
//!
//! - A regular path is opened after the synthesis, created if missing,
//!   truncated if present, and written from the start without a seek; no
//!   temporary file and no rename, so a symlink is followed and an existing
//!   file keeps its mode and hard links ([`write_path`]). The parent
//!   directory is not created.
//! - A path naming the process's own stdout / stderr (`[std_device]`,
//!   compared as an exact string) is not opened: the bytes go to fd 1 / fd 2
//!   ([`std_stream`], [`write_std`]).
//! - A failure is one [`OutputError`] (`piper-plus: <subsystem>: <code>
//!   (<path>: <detail>)`), and a std stream whose reader went away is
//!   [`StreamClosed`] (exit 0, no message).

use std::fmt;
use std::io::{ErrorKind, Write};
use std::path::Path;

/// The flag that named the path (`[error_line]` subsystem).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subsystem {
    /// `--output-file` / `-f`, a JSONL line's `output_file`.
    File,
    /// `--output-dir` and the files in it.
    Dir,
    /// `--output-timing` (and the deprecated `--timing`, which writes to
    /// stderr).
    Timing,
}

impl Subsystem {
    fn name(self) -> &'static str {
        match self {
            Subsystem::File => "output-file",
            Subsystem::Dir => "output-dir",
            Subsystem::Timing => "output-timing",
        }
    }
}

/// The process's own stdout or stderr.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StdStream {
    Stdout,
    Stderr,
}

/// The std stream `path` names (`[std_device]`, exact string): on POSIX
/// `-`, `/dev/stdout`, `/dev/fd/1`, `/proc/self/fd/1` are stdout and
/// `/dev/stderr`, `/dev/fd/2`, `/proc/self/fd/2` stderr; on Windows only `-`
/// (stdout). Any other string, `/dev/null` and `/dev/fd/3` included, is a
/// regular path.
pub fn std_stream(path: &str) -> Option<StdStream> {
    if cfg!(windows) {
        return (path == "-").then_some(StdStream::Stdout);
    }
    match path {
        "-" | "/dev/stdout" | "/dev/fd/1" | "/proc/self/fd/1" => Some(StdStream::Stdout),
        "/dev/stderr" | "/dev/fd/2" | "/proc/self/fd/2" => Some(StdStream::Stderr),
        _ => None,
    }
}

/// An output that could not be written: its `Display` is the contract's one
/// error line, `piper-plus: <subsystem>: <code> (<path>[: <detail>])`.
#[derive(Debug)]
pub struct OutputError {
    subsystem: Subsystem,
    code: &'static str,
    path: String,
    detail: String,
}

impl OutputError {
    pub fn new(subsystem: Subsystem, code: &'static str, path: &str, detail: String) -> Self {
        Self {
            subsystem,
            code,
            path: path.to_string(),
            detail: detail.replace(['\r', '\n'], " "),
        }
    }
}

impl fmt::Display for OutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "piper-plus: {}: {} ({}",
            self.subsystem.name(),
            self.code,
            self.path
        )?;
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        write!(f, ")")
    }
}

impl std::error::Error for OutputError {}

/// The reader of the std stream went away before the CLI finished writing
/// (EPIPE, `| head -c 10`). Not an error: the CLI stops writing, prints
/// nothing and exits 0 (`[std_device]` broken_pipe).
#[derive(Debug)]
pub struct StreamClosed;

impl fmt::Display for StreamClosed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the reader of the output stream closed it")
    }
}

impl std::error::Error for StreamClosed {}

/// Writes `bytes` to the std stream `path` names, else to the path itself.
pub fn write_output(subsystem: Subsystem, path: &str, bytes: &[u8]) -> anyhow::Result<()> {
    match std_stream(path) {
        Some(stream) => write_std(subsystem, stream, path, bytes),
        None => write_path(subsystem, path, bytes),
    }
}

/// Writes `bytes` to fd 1 / fd 2 in order (no open, seek or truncate) and
/// flushes. EPIPE is [`StreamClosed`]; any other failure `write-failed`.
pub fn write_std(
    subsystem: Subsystem,
    stream: StdStream,
    path: &str,
    bytes: &[u8],
) -> anyhow::Result<()> {
    let result = match stream {
        StdStream::Stdout => {
            let mut out = std::io::stdout().lock();
            out.write_all(bytes).and_then(|()| out.flush())
        }
        StdStream::Stderr => {
            let mut out = std::io::stderr().lock();
            out.write_all(bytes).and_then(|()| out.flush())
        }
    };
    result.map_err(|e| stream_write_error(subsystem, path, e))
}

/// The error of a failed write to a std stream: [`StreamClosed`] for EPIPE,
/// else `write-failed`.
pub fn stream_write_error(subsystem: Subsystem, path: &str, e: std::io::Error) -> anyhow::Error {
    if e.kind() == ErrorKind::BrokenPipe {
        anyhow::Error::new(StreamClosed)
    } else {
        OutputError::new(subsystem, "write-failed", path, e.to_string()).into()
    }
}

/// Writes `bytes` to the regular path `path` (`[regular_path]`): open for
/// writing (create, truncate), write from the start, flush, close.
pub fn write_path(subsystem: Subsystem, path: &str, bytes: &[u8]) -> anyhow::Result<()> {
    let p = Path::new(path);
    // Windows reports opening a directory as access denied: tell it apart
    // before opening.
    if std::fs::metadata(p).is_ok_and(|m| m.is_dir()) {
        return Err(OutputError::new(subsystem, "is-directory", path, String::new()).into());
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(p)
        .map_err(|e| {
            OutputError::new(
                subsystem,
                open_error_code(subsystem, p, &e),
                path,
                e.to_string(),
            )
        })?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|e| OutputError::new(subsystem, "write-failed", path, e.to_string()))?;
    Ok(())
}

/// What a parent component of `path` is, walking from the top: the first
/// one missing, or the first one that is not a directory.
enum ParentProblem {
    Missing,
    NotADirectory,
}

fn parent_problem(path: &Path) -> Option<ParentProblem> {
    let parent = path.parent()?;
    let mut ancestors: Vec<&Path> = parent
        .ancestors()
        .filter(|a| !a.as_os_str().is_empty())
        .collect();
    ancestors.reverse();
    for ancestor in ancestors {
        match std::fs::metadata(ancestor) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Some(ParentProblem::NotADirectory),
            Err(e) if e.kind() == ErrorKind::NotADirectory => {
                return Some(ParentProblem::NotADirectory);
            }
            Err(_) => return Some(ParentProblem::Missing),
        }
    }
    None
}

fn open_error_code(subsystem: Subsystem, path: &Path, e: &std::io::Error) -> &'static str {
    match e.kind() {
        ErrorKind::IsADirectory => "is-directory",
        ErrorKind::PermissionDenied => "permission-denied",
        ErrorKind::NotADirectory => "not-a-directory",
        _ => match parent_problem(path) {
            Some(ParentProblem::NotADirectory) => "not-a-directory",
            // --output-dir is created first; a file in it has no missing
            // parent code.
            Some(ParentProblem::Missing) if subsystem != Subsystem::Dir => "parent-missing",
            _ => "open-failed",
        },
    }
}

/// Creates `--output-dir` with its parents when missing (`[output_dir]`). A
/// path that exists and is not a directory is `not-a-directory`.
pub fn create_output_dir(dir: &Path) -> anyhow::Result<()> {
    let given = dir.display().to_string();
    let error = |code, detail: String| -> anyhow::Error {
        OutputError::new(Subsystem::Dir, code, &given, detail).into()
    };
    match std::fs::metadata(dir) {
        Ok(meta) if meta.is_dir() => return Ok(()),
        Ok(_) => return Err(error("not-a-directory", String::new())),
        Err(_) => {}
    }
    std::fs::create_dir_all(dir).map_err(|e| {
        let code = match e.kind() {
            ErrorKind::NotADirectory | ErrorKind::AlreadyExists => "not-a-directory",
            ErrorKind::PermissionDenied => "permission-denied",
            _ => match parent_problem(dir) {
                Some(ParentProblem::NotADirectory) => "not-a-directory",
                _ => "open-failed",
            },
        };
        error(code, e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn std_stream_names_are_exact_strings() {
        assert_eq!(std_stream("-"), Some(StdStream::Stdout));
        for path in [
            "/dev/null",
            "/dev/fd/3",
            "/dev/stdout/",
            "/DEV/STDOUT",
            "--",
            "./-",
        ] {
            assert_eq!(std_stream(path), None, "{path}");
        }
        if cfg!(windows) {
            assert_eq!(std_stream("/dev/stdout"), None);
            assert_eq!(std_stream("/dev/stderr"), None);
        } else {
            for path in ["/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"] {
                assert_eq!(std_stream(path), Some(StdStream::Stdout), "{path}");
            }
            for path in ["/dev/stderr", "/dev/fd/2", "/proc/self/fd/2"] {
                assert_eq!(std_stream(path), Some(StdStream::Stderr), "{path}");
            }
        }
    }

    #[test]
    fn error_line_shape() {
        let e = OutputError::new(
            Subsystem::Timing,
            "parent-missing",
            "a/b.json",
            "x\ny".into(),
        );
        assert_eq!(
            e.to_string(),
            "piper-plus: output-timing: parent-missing (a/b.json: x y)"
        );
        let e = OutputError::new(Subsystem::Dir, "not-a-directory", "taken", String::new());
        assert_eq!(
            e.to_string(),
            "piper-plus: output-dir: not-a-directory (taken)"
        );
    }

    #[test]
    fn broken_pipe_is_stream_closed() {
        let err = stream_write_error(
            Subsystem::File,
            "-",
            std::io::Error::from(ErrorKind::BrokenPipe),
        );
        assert!(err.is::<StreamClosed>());
        let err = stream_write_error(Subsystem::File, "-", std::io::Error::other("disk full"));
        assert!(
            err.to_string()
                .starts_with("piper-plus: output-file: write-failed (-: ")
        );
    }
}
