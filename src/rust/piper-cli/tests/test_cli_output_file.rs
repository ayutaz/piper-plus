//! CLI side of the output file contract (`docs/spec/output-file-contract.toml`)
//! on every case of `tests/fixtures/output_file/output_file_cases.json` that
//! the Rust CLI has the flags for (it has all of them: output-file,
//! output-dir, output-timing, json-input).
//!
//! Each case runs the built `piper-plus-cli` binary in a fresh temporary
//! directory (the case root, also the working directory) with the fixture's
//! model copied next to it, the case's setup, arguments, umask and kind of
//! stdout, and checks what the case expects:
//!
//! - the exit status;
//! - the error line (`piper-plus: <subsystem>: <code> (<path>...)`): none, or
//!   exactly one with the case's subsystem and code and the path as given;
//! - no stderr line matches `forbidden_stderr` (stack traces, ONNX Runtime /
//!   ort log lines), after ANSI sequences are removed;
//! - stdout (`wav`, `prefix-then-wav`, `timing`, `empty`), a WAV on stderr,
//!   and every file the case lists (bytes, mode, symlink, hard link).
//!
//! The expected values are the fixture's; nothing here is copied from a
//! runtime's output.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use predicates::Predicate;
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn fixture() -> &'static Value {
    static DOC: OnceLock<Value> = OnceLock::new();
    DOC.get_or_init(|| {
        let path = repo_root().join("tests/fixtures/output_file/output_file_cases.json");
        let text = std::fs::read_to_string(&path).expect("read output_file_cases.json");
        serde_json::from_str(&text).expect("output_file_cases.json parses")
    })
}

/// The Rust CLI's flags (`[cli.runtimes.rust].flags` of the contract).
const RUST_FLAGS: &[&str] = &["output-file", "output-dir", "output-timing", "json-input"];

fn platform() -> &'static str {
    if cfg!(windows) { "windows" } else { "posix" }
}

fn is_root() -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let dir = tempfile::tempdir().expect("temp dir");
        let probe = dir.path().join("uid-probe");
        std::fs::write(&probe, b"").expect("write probe");
        std::fs::metadata(&probe).expect("stat probe").uid() == 0
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn str_list(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// A path of the case, relative to the case root; an absolute one (a std
/// device, `/dev`) as written.
fn case_path(root: &Path, rel: &str) -> PathBuf {
    let path = Path::new(rel);
    if path.is_absolute() || rel.starts_with('/') {
        #[cfg(windows)]
        {
            // On Windows a path starting with / is on the case root's drive.
            let mut drive = root.components();
            if let Some(prefix) = drive.next() {
                return PathBuf::from(prefix.as_os_str()).join(rel);
            }
        }
        return path.to_path_buf();
    }
    root.join(rel)
}

fn octal(value: &Value) -> Option<u32> {
    value
        .as_str()
        .map(|s| u32::from_str_radix(s, 8).expect("octal mode"))
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).expect("chmod");
}

#[cfg(not(unix))]
fn set_mode(_path: &Path, _mode: u32) {}

/// Bytes a `file` setup step writes.
fn setup_file_bytes(step: &Value) -> Vec<u8> {
    let mut bytes = step["content"].as_str().unwrap_or("").as_bytes().to_vec();
    if let Some(size) = step["size"].as_u64() {
        bytes.extend(std::iter::repeat_n(b'x', size as usize));
    }
    bytes
}

/// Runs the case's setup; returns the FIFO reader threads (path, handle).
fn run_setup(
    root: &Path,
    case: &Value,
) -> Vec<(PathBuf, std::thread::JoinHandle<std::io::Result<Vec<u8>>>)> {
    let mut fifos = Vec::new();
    for step in case["setup"].as_array().into_iter().flatten() {
        let path = case_path(root, step["path"].as_str().expect("setup path"));
        match step["op"].as_str().expect("setup op") {
            "file" => {
                std::fs::write(&path, setup_file_bytes(step)).expect("setup file");
                if let Some(mode) = octal(&step["mode"]) {
                    set_mode(&path, mode);
                }
            }
            "dir" => {
                std::fs::create_dir_all(&path).expect("setup dir");
                if let Some(mode) = octal(&step["mode"]) {
                    set_mode(&path, mode);
                }
            }
            "symlink" => {
                #[cfg(unix)]
                std::os::unix::fs::symlink(step["target"].as_str().expect("target"), &path)
                    .expect("setup symlink");
            }
            "hardlink" => {
                let target = case_path(root, step["target"].as_str().expect("target"));
                std::fs::hard_link(&target, &path).expect("setup hardlink");
            }
            "fifo" => {
                let status = Command::new("mkfifo")
                    .arg(&path)
                    .status()
                    .expect("run mkfifo");
                assert!(status.success(), "mkfifo {}", path.display());
                let reader_path = path.clone();
                let handle = std::thread::spawn(move || {
                    let mut bytes = Vec::new();
                    std::fs::File::open(&reader_path)?.read_to_end(&mut bytes)?;
                    Ok(bytes)
                });
                fifos.push((path, handle));
            }
            other => panic!("unknown setup op {other}"),
        }
    }
    fifos
}

/// Checks `bytes` is one complete WAV: RIFF/WAVE, RIFF size + 8 = length,
/// PCM 16-bit mono at `sample_rate`, a non-empty data chunk.
fn wav_problem(bytes: &[u8], sample_rate: u32) -> Option<String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Some(format!("not a RIFF/WAVE ({} bytes)", bytes.len()));
    }
    let riff = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if riff + 8 != bytes.len() {
        return Some(format!("RIFF size {} + 8 != length {}", riff, bytes.len()));
    }
    let mut pos = 12;
    let mut fmt_ok = false;
    let mut data_len = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        if body + size > bytes.len() {
            return Some(format!(
                "chunk {:?} overruns the file",
                String::from_utf8_lossy(id)
            ));
        }
        if id == b"fmt " {
            let b = &bytes[body..body + size];
            let format = u16::from_le_bytes([b[0], b[1]]);
            let channels = u16::from_le_bytes([b[2], b[3]]);
            let rate = u32::from_le_bytes(b[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([b[14], b[15]]);
            if format != 1 || channels != 1 || rate != sample_rate || bits != 16 {
                return Some(format!(
                    "fmt: format {format} channels {channels} rate {rate} bits {bits}"
                ));
            }
            fmt_ok = true;
        } else if id == b"data" {
            data_len = Some(size);
        }
        pos = body + size + (size & 1);
    }
    if !fmt_ok {
        return Some("no fmt chunk".to_string());
    }
    match data_len {
        Some(n) if n > 0 => None,
        _ => Some("no or empty data chunk".to_string()),
    }
}

/// The length of a complete WAV starting at `start` in `bytes`, if one is
/// there.
fn wav_at(bytes: &[u8], start: usize, sample_rate: u32) -> Option<usize> {
    let rest = &bytes[start..];
    if rest.len() < 12 || &rest[0..4] != b"RIFF" {
        return None;
    }
    let len = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize + 8;
    if len > rest.len() {
        return None;
    }
    wav_problem(&rest[..len], sample_rate)
        .is_none()
        .then_some(len)
}

fn model_sample_rate(config: &Path) -> u32 {
    let text = std::fs::read_to_string(config).expect("read config");
    let config: Value = serde_json::from_str(&text).expect("config parses");
    config["audio"]["sample_rate"]
        .as_u64()
        .expect("sample_rate") as u32
}

struct Run {
    status: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    fifo_reads: Vec<(PathBuf, Vec<u8>)>,
}

fn flag_for(name: &str) -> &'static str {
    match name {
        "output-file" => "--output-file",
        "output-dir" => "--output-dir",
        "output-timing" => "--output-timing",
        other => panic!("unknown arg {other}"),
    }
}

fn run_case(case: &Value, root: &Path, models: &Path) -> Run {
    let doc = fixture();
    let model_key = case["model"].as_str().expect("model");
    let model_rel = doc["models"][model_key]["model"]
        .as_str()
        .expect("model path");
    let config_rel = doc["models"][model_key]["config"]
        .as_str()
        .expect("config path");
    let model_src = repo_root().join(model_rel);
    let model = models.join(model_src.file_name().unwrap());
    let config = PathBuf::from(format!("{}.json", model.display()));
    std::fs::copy(&model_src, &model).expect("copy model");
    std::fs::copy(repo_root().join(config_rel), &config).expect("copy config");

    let fifos = run_setup(root, case);

    let bin = PathBuf::from(env!("CARGO_BIN_EXE_piper-plus-cli"));
    // The fixture's env turns the warmup off (the run-error cases pin the
    // synthesis path, `[[limitations]]` of the contract). The Rust CLI does
    // not read PIPER_PLUS_DISABLE_WARMUP (`docs/spec/ort-session-contract.toml`
    // `[implementation_status.rust]` env_disable_warmup = "no"), so the same
    // is asked with its flag.
    let mut args: Vec<String> = vec![
        "--model".into(),
        model.display().to_string(),
        "--no-warmup".into(),
    ];
    let jsonl = case["input"].as_str() == Some("jsonl");
    if jsonl {
        args.push("--json-input".into());
    } else {
        args.push("--text".into());
        args.push(doc["input"]["text"].as_str().unwrap().into());
        args.push("--language".into());
        args.push(doc["input"]["language"].as_str().unwrap().into());
    }
    for (name, value) in case["args"].as_object().expect("args") {
        args.push(flag_for(name).into());
        args.push(value.as_str().expect("arg value").into());
    }

    let mut cmd = match case["umask"].as_str() {
        #[cfg(unix)]
        Some(mask) => {
            let mut cmd = Command::new("/bin/sh");
            cmd.arg("-c")
                .arg(format!("umask {mask}; exec \"$0\" \"$@\""))
                .arg(&bin)
                .args(&args);
            cmd
        }
        _ => {
            let mut cmd = Command::new(&bin);
            cmd.args(&args);
            cmd
        }
    };
    cmd.current_dir(root)
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1");
    for (key, value) in doc["env"].as_object().expect("env") {
        cmd.env(key, value.as_str().expect("env value"));
    }
    cmd.stdin(if jsonl { Stdio::piped() } else { Stdio::null() });
    cmd.stderr(Stdio::piped());

    let stdout_kind = case["stdout"]["kind"].as_str().unwrap_or("pipe");
    let prefix = case["stdout"]["prefix"].as_str().unwrap_or("").as_bytes();
    let stdout_dir = tempfile::tempdir().expect("stdout dir");
    let stdout_file = stdout_dir.path().join("stdout.bin");
    #[cfg(unix)]
    let mut socket_reader: Option<std::os::unix::net::UnixStream> = None;
    match stdout_kind {
        "pipe" => {
            cmd.stdout(Stdio::piped());
        }
        "file" => {
            use std::io::{Seek, SeekFrom, Write};
            std::fs::write(&stdout_file, prefix).expect("write stdout prefix");
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .open(&stdout_file)
                .expect("open stdout file");
            file.seek(SeekFrom::End(0)).expect("seek stdout file");
            file.flush().unwrap();
            cmd.stdout(Stdio::from(file));
        }
        "append" => {
            std::fs::write(&stdout_file, prefix).expect("write stdout prefix");
            let file = std::fs::OpenOptions::new()
                .append(true)
                .open(&stdout_file)
                .expect("open stdout file");
            cmd.stdout(Stdio::from(file));
        }
        #[cfg(unix)]
        "socket" => {
            let (ours, theirs) = std::os::unix::net::UnixStream::pair().expect("socketpair");
            cmd.stdout(Stdio::from(std::os::fd::OwnedFd::from(theirs)));
            socket_reader = Some(ours);
        }
        "closed" => {
            let (reader, writer) = std::io::pipe().expect("pipe");
            drop(reader);
            cmd.stdout(Stdio::from(writer));
        }
        other => panic!("unknown stdout kind {other}"),
    }

    let mut child = cmd.spawn().expect("spawn piper-plus-cli");
    // The parent's copies of the child's stdout end go with the command.
    drop(cmd);
    if jsonl {
        use std::io::Write;
        let mut stdin = child.stdin.take().expect("stdin");
        let line = format!("{}\n", doc["input"]["jsonl"].as_str().unwrap());
        stdin.write_all(line.as_bytes()).expect("write jsonl");
    }
    #[cfg(unix)]
    let socket_thread = socket_reader.map(|mut sock| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            sock.read_to_end(&mut bytes).map(|_| bytes)
        })
    });
    let output = child.wait_with_output().expect("wait piper-plus-cli");

    let mut stdout = output.stdout;
    if matches!(stdout_kind, "file" | "append") {
        stdout = std::fs::read(&stdout_file).expect("read stdout file");
    }
    #[cfg(unix)]
    if let Some(thread) = socket_thread {
        stdout = thread.join().expect("socket thread").expect("read socket");
    }

    let mut fifo_reads = Vec::new();
    for (path, handle) in fifos {
        // A CLI that never opened the FIFO leaves the reader in open():
        // open it for writing once so the reader sees EOF.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !handle.is_finished() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if !handle.is_finished() {
            drop(std::fs::OpenOptions::new().write(true).open(&path));
        }
        let bytes = handle.join().expect("fifo thread").unwrap_or_default();
        fifo_reads.push((path, bytes));
    }

    Run {
        status: output.status.code(),
        stdout,
        stderr: output.stderr,
        fifo_reads,
    }
}

fn check_case(case: &Value, root: &Path, sample_rate: u32, run: &Run) -> Vec<String> {
    let doc = fixture();
    let expect = &case["expect"];
    let mut problems = Vec::new();

    let exit = expect["exit_code"].as_i64().expect("exit_code") as i32;
    if run.status != Some(exit) {
        problems.push(format!("exit {:?}, expected {exit}", run.status));
    }

    // stderr lines, ANSI removed.
    let ansi_re = doc["ansi_escape_regex"].as_str().unwrap();
    let stderr_text = String::from_utf8_lossy(&run.stderr);
    let lines: Vec<String> = stderr_text
        .lines()
        .map(|line| strip_ansi(line, ansi_re))
        .collect();
    let error_re = predicates::str::is_match(doc["error_line"]["regex"].as_str().unwrap()).unwrap();
    let error_lines: Vec<&String> = lines.iter().filter(|l| error_re.eval(l)).collect();
    match expect["error"].as_object() {
        None => {
            if !error_lines.is_empty() {
                problems.push(format!("unexpected error line(s): {error_lines:?}"));
            }
        }
        Some(want) => {
            let subsystem = want["subsystem"].as_str().unwrap();
            let code = want["code"].as_str().unwrap();
            if error_lines.len() != 1 {
                problems.push(format!(
                    "expected one error line `{subsystem}: {code}`, got {error_lines:?}"
                ));
            } else {
                let line = error_lines[0];
                let head = format!("piper-plus: {subsystem}: {code} (");
                if !line.starts_with(&head) {
                    problems.push(format!("error line {line:?}, expected {head}...)"));
                } else if subsystem != "inference" {
                    let path = case["args"][subsystem].as_str().unwrap_or("");
                    let inner = &line[head.len()..line.len() - 1];
                    if inner != path && !inner.starts_with(&format!("{path}: ")) {
                        problems.push(format!("error line {line:?} does not name path {path:?}"));
                    }
                }
            }
        }
    }
    for pattern in str_list(&doc["forbidden_stderr"]) {
        let re = predicates::str::is_match(format!("(?m){pattern}")).unwrap();
        let hits: Vec<&String> = lines.iter().filter(|l| re.eval(l)).collect();
        if !hits.is_empty() {
            problems.push(format!(
                "forbidden stderr /{pattern}/: {} line(s), first {:?}",
                hits.len(),
                hits[0]
            ));
        }
    }

    // stdout
    let prefix = case["stdout"]["prefix"].as_str().unwrap_or("").as_bytes();
    match expect["stdout"].as_str().unwrap_or("any") {
        "wav" => {
            if let Some(p) = wav_problem(&run.stdout, sample_rate) {
                problems.push(format!("stdout is not one WAV: {p}"));
            }
        }
        "prefix-then-wav" => {
            if !run.stdout.starts_with(prefix) {
                problems.push(format!(
                    "stdout does not start with the prefix: {:?}",
                    String::from_utf8_lossy(&run.stdout[..run.stdout.len().min(32)])
                ));
            } else if let Some(p) = wav_problem(&run.stdout[prefix.len()..], sample_rate) {
                problems.push(format!("stdout after the prefix is not one WAV: {p}"));
            }
        }
        "timing" => {
            if run.stdout.is_empty() || run.stdout.starts_with(b"RIFF") {
                problems.push(format!("stdout is not timing ({} bytes)", run.stdout.len()));
            }
        }
        "empty" => {
            if !run.stdout.is_empty() {
                problems.push(format!("stdout not empty ({} bytes)", run.stdout.len()));
            }
        }
        _ => {}
    }
    if expect["stderr_contains_wav"].as_bool() == Some(true) {
        let found = (0..run.stderr.len())
            .filter(|&i| run.stderr[i..].starts_with(b"RIFF"))
            .any(|i| wav_at(&run.stderr, i, sample_rate).is_some());
        if !found {
            problems.push("stderr holds no complete WAV".to_string());
        }
    }

    for file in expect["files"].as_array().into_iter().flatten() {
        let rel = file["path"].as_str().unwrap();
        let path = case_path(root, rel);
        let what = file["expect"].as_str().unwrap();
        let meta = std::fs::symlink_metadata(&path);
        match what {
            "absent" => {
                if meta.is_ok() {
                    problems.push(format!("{rel}: expected absent, exists"));
                }
                continue;
            }
            "wav" => match std::fs::read(&path) {
                Ok(bytes) => {
                    if let Some(p) = wav_problem(&bytes, sample_rate) {
                        problems.push(format!("{rel}: not a WAV: {p}"));
                    }
                }
                Err(e) => problems.push(format!("{rel}: cannot read: {e}")),
            },
            "unchanged" => {
                let step = case["setup"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|s| s["path"].as_str() == Some(rel))
                    .expect("setup step for unchanged path");
                match std::fs::read(&path) {
                    Ok(bytes) if bytes == setup_file_bytes(step) => {}
                    Ok(bytes) => problems.push(format!("{rel}: changed ({} bytes)", bytes.len())),
                    Err(e) => problems.push(format!("{rel}: cannot read: {e}")),
                }
            }
            "timing" => match std::fs::read(&path) {
                Ok(bytes) if !bytes.is_empty() && !bytes.starts_with(b"RIFF") => {}
                Ok(bytes) => problems.push(format!("{rel}: not timing ({} bytes)", bytes.len())),
                Err(e) => problems.push(format!("{rel}: cannot read: {e}")),
            },
            "directory" => {
                if !path.is_dir() {
                    problems.push(format!("{rel}: no longer a directory"));
                }
            }
            "dir-with-one-wav" => match std::fs::read_dir(&path) {
                Ok(entries) => {
                    let entries: Vec<PathBuf> =
                        entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
                    if entries.len() != 1 {
                        problems.push(format!("{rel}: {} entries, expected 1", entries.len()));
                    } else if let Some(p) = std::fs::read(&entries[0])
                        .ok()
                        .and_then(|b| wav_problem(&b, sample_rate))
                    {
                        problems.push(format!("{rel}: its file is not a WAV: {p}"));
                    }
                }
                Err(e) => problems.push(format!("{rel}: not a directory: {e}")),
            },
            "fifo-wav" => {
                let read = run
                    .fifo_reads
                    .iter()
                    .find(|(p, _)| *p == path)
                    .map(|(_, b)| b.as_slice())
                    .unwrap_or_default();
                if let Some(p) = wav_problem(read, sample_rate) {
                    problems.push(format!("{rel}: what the FIFO gave is not a WAV: {p}"));
                }
            }
            other => panic!("unknown file expectation {other}"),
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            if let Some(mode) = octal(&file["mode"])
                && let Ok(m) = std::fs::metadata(&path)
            {
                let got = m.permissions().mode() & 0o777;
                if got != mode {
                    problems.push(format!("{rel}: mode {got:o}, expected {mode:o}"));
                }
            }
            if let Some(target) = file["symlink_to"].as_str() {
                match std::fs::read_link(&path) {
                    Ok(t) if t == Path::new(target) => {}
                    Ok(t) => problems.push(format!("{rel}: links to {}", t.display())),
                    Err(_) => problems.push(format!("{rel}: no longer a symlink")),
                }
            }
            if let Some(other) = file["same_file_as"].as_str() {
                let a = std::fs::metadata(&path);
                let b = std::fs::metadata(case_path(root, other));
                match (a, b) {
                    (Ok(a), Ok(b)) if a.dev() == b.dev() && a.ino() == b.ino() => {}
                    _ => problems.push(format!("{rel}: not the same file as {other}")),
                }
            }
        }
    }
    problems
}

fn strip_ansi(line: &str, ansi_re: &str) -> String {
    // The fixture's ANSI pattern is ESC [ digits/semicolons letter; remove
    // every such run.
    debug_assert_eq!(ansi_re, "\\x1b\\[[0-9;]*[A-Za-z]");
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            while let Some(&n) = chars.peek() {
                if n.is_ascii_digit() || n == ';' {
                    chars.next();
                } else {
                    break;
                }
            }
            if chars.peek().is_some_and(|n| n.is_ascii_alphabetic()) {
                chars.next();
            }
            continue;
        }
        out.push(c);
    }
    out
}

fn applicable(case: &Value) -> Result<(), String> {
    if !str_list(&case["platforms"]).iter().any(|p| p == platform()) {
        return Err(format!("not on {}", platform()));
    }
    for flag in str_list(&case["requires"]) {
        if !RUST_FLAGS.contains(&flag.as_str()) {
            return Err(format!("needs {flag}"));
        }
    }
    if case["skip_as_root"].as_bool() == Some(true) && is_root() {
        return Err("running as root".to_string());
    }
    Ok(())
}

fn run_fixture_case(id: &str) {
    let case = fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("case {id} not in the fixture"))
        .clone();
    if let Err(why) = applicable(&case) {
        eprintln!("skip {id}: {why}");
        return;
    }
    let root_dir = tempfile::tempdir().expect("case root");
    let models_dir = tempfile::tempdir().expect("models dir");
    let run = run_case(&case, root_dir.path(), models_dir.path());
    let config = models_dir.path().join(format!(
        "{}.json",
        Path::new(
            fixture()["models"][case["model"].as_str().unwrap()]["model"]
                .as_str()
                .unwrap()
        )
        .file_name()
        .unwrap()
        .to_string_lossy()
    ));
    let problems = check_case(&case, root_dir.path(), model_sample_rate(&config), &run);
    // Leave read-only directories removable.
    #[cfg(unix)]
    for step in case["setup"].as_array().into_iter().flatten() {
        if step["op"] == "dir" {
            let p = case_path(root_dir.path(), step["path"].as_str().unwrap());
            set_mode(&p, 0o755);
        }
    }
    if !problems.is_empty() {
        let stderr = String::from_utf8_lossy(&run.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(8).collect();
        panic!(
            "case {id}:\n  - {}\n  stderr ({} lines, last ones reversed): {:?}",
            problems.join("\n  - "),
            stderr.lines().count(),
            tail
        );
    }
}

/// Every case id of the fixture has a test below (a new case fails here
/// until it gets one).
#[test]
fn every_fixture_case_has_a_test() {
    let ids: Vec<String> = fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| c["id"].as_str().unwrap().to_string())
        .collect();
    let missing: Vec<&String> = ids
        .iter()
        .filter(|id| !CASE_IDS.contains(&id.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "fixture cases without a test: {missing:?}"
    );
    for id in CASE_IDS {
        assert!(
            ids.iter().any(|i| i == id),
            "test for a case not in the fixture: {id}"
        );
    }
}

macro_rules! cases {
    ($($name:ident => $id:literal),* $(,)?) => {
        const CASE_IDS: &[&str] = &[$($id),*];
        $(
            #[test]
            fn $name() {
                run_fixture_case($id);
            }
        )*
    };
}

cases! {
    new_file => "new-file",
    new_file_umask_077 => "new-file-umask-077",
    existing_file_truncated_mode_kept => "existing-file-truncated-mode-kept",
    symlink_target_written => "symlink-target-written",
    hardlink_kept => "hardlink-kept",
    fifo_written_in_order => "fifo-written-in-order",
    parent_missing => "parent-missing",
    path_is_directory => "path-is-directory",
    parent_is_file => "parent-is-file",
    parent_not_writable => "parent-not-writable",
    existing_file_not_writable => "existing-file-not-writable",
    run_error_no_file => "run-error-no-file",
    run_error_existing_file_untouched => "run-error-existing-file-untouched",
    run_error_timing_untouched => "run-error-timing-untouched",
    timing_after_wav => "timing-after-wav",
    wav_fails_no_timing => "wav-fails-no-timing",
    wav_fails_timing_untouched => "wav-fails-timing-untouched",
    timing_fails_wav_kept => "timing-fails-wav-kept",
    timing_symlink_target_written => "timing-symlink-target-written",
    output_dir_created => "output-dir-created",
    output_dir_is_file => "output-dir-is-file",
    jsonl_output_file => "jsonl-output-file",
    dash_stdout_pipe => "dash-stdout-pipe",
    dash_stdout_append => "dash-stdout-append",
    dev_stdout_pipe => "dev-stdout-pipe",
    dev_stdout_file => "dev-stdout-file",
    dev_stdout_append => "dev-stdout-append",
    dev_stdout_socket => "dev-stdout-socket",
    dev_fd_1_pipe => "dev-fd-1-pipe",
    proc_self_fd_1_pipe => "proc-self-fd-1-pipe",
    dev_stderr => "dev-stderr",
    timing_to_dev_stdout => "timing-to-dev-stdout",
    dash_stdout_closed_early => "dash-stdout-closed-early",
    dev_stdout_closed_early => "dev-stdout-closed-early",
    windows_dev_stdout_is_a_path => "windows-dev-stdout-is-a-path",
}

// ---------------------------------------------------------------------------
// `[std_device]` nothing_else_on_that_stream: when the audio or the timing
// goes to stderr, the CLI writes nothing else there (no log line, no model
// notice, no warning). The model is copied under a file name that has a
// model notice (`TSUKUYOMI_NOTICE_FILES`), and the control run with a regular
// path shows the notice and the log lines are printed under the same
// conditions.
// ---------------------------------------------------------------------------

/// Runs the CLI on the ok model copied as `tsukuyomi.onnx`, with RUST_LOG
/// set (a user's filter does not bring the lines back) and the notice on.
#[cfg(unix)]
fn run_notice_model(root: &Path, extra: &[&str]) -> std::process::Output {
    let doc = fixture();
    let model = root.join("tsukuyomi.onnx");
    std::fs::copy(
        repo_root().join(doc["models"]["ok"]["model"].as_str().unwrap()),
        &model,
    )
    .expect("copy model");
    std::fs::copy(
        repo_root().join(doc["models"]["ok"]["config"].as_str().unwrap()),
        root.join("tsukuyomi.onnx.json"),
    )
    .expect("copy config");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_piper-plus-cli"));
    cmd.current_dir(root)
        .args(["--model", "tsukuyomi.onnx", "--no-warmup", "--text"])
        .arg(doc["input"]["text"].as_str().unwrap())
        .arg("--language")
        .arg(doc["input"]["language"].as_str().unwrap())
        .args(extra)
        .env("RUST_LOG", "info")
        .env("NO_COLOR", "1")
        .env_remove("PIPER_PLUS_DISABLE_MODEL_NOTICE")
        .stdin(Stdio::null());
    for (key, value) in doc["env"].as_object().expect("env") {
        cmd.env(key, value.as_str().unwrap());
    }
    cmd.output().expect("run piper-plus-cli")
}

#[cfg(unix)]
fn ok_sample_rate() -> u32 {
    model_sample_rate(&repo_root().join(fixture()["models"]["ok"]["config"].as_str().unwrap()))
}

/// Control: with a regular path the notice and the log lines are printed.
#[cfg(unix)]
#[test]
fn regular_output_keeps_notice_and_logs() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_notice_model(dir.path(), &["--output-file", "out.wav"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(
        stderr.contains(piper_plus::model_download::MODEL_NOTICE_FOOTER),
        "the notice is printed for this model name: {stderr}"
    );
    assert!(stderr.contains(" INFO "), "log lines are printed: {stderr}");
}

#[cfg(unix)]
#[test]
fn wav_to_dev_stderr_has_nothing_else_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    for path in ["/dev/stderr", "/dev/fd/2", "/proc/self/fd/2"] {
        let out = run_notice_model(dir.path(), &["--output-file", path]);
        assert_eq!(out.status.code(), Some(0), "{path}");
        assert!(out.stdout.is_empty(), "{path}: stdout not empty");
        if let Some(problem) = wav_problem(&out.stderr, ok_sample_rate()) {
            let text = String::from_utf8_lossy(&out.stderr);
            let head: Vec<&str> = text.lines().take(3).collect();
            panic!("{path}: stderr is not exactly one WAV ({problem}); first lines {head:?}");
        }
    }
}

#[cfg(unix)]
#[test]
fn timing_to_dev_stderr_has_nothing_else_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_notice_model(
        dir.path(),
        &["--output-file", "out.wav", "--output-timing", "/dev/stderr"],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    let timing: Result<Value, _> = serde_json::from_str(&stderr);
    assert!(
        timing.is_ok_and(|t| t.is_object()),
        "stderr is not exactly the JSON timing; first lines {:?}",
        stderr.lines().take(3).collect::<Vec<_>>()
    );
    assert!(
        wav_problem(
            &std::fs::read(dir.path().join("out.wav")).unwrap(),
            ok_sample_rate()
        )
        .is_none()
    );
}

/// The error line still reaches stderr when the run fails.
#[cfg(unix)]
#[test]
fn error_line_still_printed_with_stderr_output() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_notice_model(
        dir.path(),
        &[
            "--output-file",
            "/dev/stderr",
            "--output-timing",
            "missing/t.json",
        ],
    );
    assert_eq!(out.status.code(), Some(1));
    // The WAV (already complete when the timing fails), then the error line.
    let wav_len = wav_at(&out.stderr, 0, ok_sample_rate()).unwrap_or_else(|| {
        let text = String::from_utf8_lossy(&out.stderr);
        panic!(
            "stderr does not start with the WAV; first lines {:?}",
            text.lines().take(3).collect::<Vec<_>>()
        )
    });
    let rest = String::from_utf8_lossy(&out.stderr[wav_len..]);
    assert!(
        rest.starts_with("piper-plus: output-timing: parent-missing (missing/t.json")
            && rest.lines().count() == 1,
        "after the WAV: {rest:?}"
    );
}

/// Runs the CLI on `tests/fixtures/onnx_io_kinds/int64-durations.onnx` (its
/// durations output is int64, so there are no usable durations and no
/// timing): the durations line is not printed on a stderr that holds the
/// audio or the timing.
#[cfg(unix)]
fn run_int64_durations(root: &Path, extra: &[&str]) -> std::process::Output {
    let doc = fixture();
    for name in ["int64-durations.onnx", "int64-durations.onnx.json"] {
        std::fs::copy(
            repo_root().join("tests/fixtures/onnx_io_kinds").join(name),
            root.join(name),
        )
        .expect("copy int64-durations model");
    }
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_piper-plus-cli"));
    cmd.current_dir(root)
        .args(["--model", "int64-durations.onnx", "--no-warmup", "--text"])
        .arg(doc["input"]["text"].as_str().unwrap())
        .args(extra)
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1")
        .stdin(Stdio::null());
    for (key, value) in doc["env"].as_object().expect("env") {
        cmd.env(key, value.as_str().unwrap());
    }
    cmd.output().expect("run piper-plus-cli")
}

/// Control: with regular paths the durations line is printed (one line,
/// exit 0, no timing file).
#[cfg(unix)]
#[test]
fn durations_line_printed_with_regular_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_int64_durations(
        dir.path(),
        &["--output-file", "out.wav", "--output-timing", "t.json"],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(
        stderr.contains("piper-plus: durations: wrong-dtype"),
        "stderr: {stderr}"
    );
    assert!(!dir.path().join("t.json").exists());
}

#[cfg(unix)]
#[test]
fn durations_line_not_on_stderr_holding_the_wav() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_int64_durations(
        dir.path(),
        &["--output-file", "/dev/stderr", "--output-timing", "t.json"],
    );
    assert_eq!(out.status.code(), Some(0));
    let rate = model_sample_rate(&dir.path().join("int64-durations.onnx.json"));
    if let Some(problem) = wav_problem(&out.stderr, rate) {
        let len = wav_at(&out.stderr, 0, rate).unwrap_or(0);
        panic!(
            "stderr is not exactly one WAV ({problem}); after the WAV: {:?}",
            String::from_utf8_lossy(&out.stderr[len..])
        );
    }
    assert!(!dir.path().join("t.json").exists());
}

#[cfg(unix)]
#[test]
fn durations_line_not_on_stderr_named_by_output_timing() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_int64_durations(
        dir.path(),
        &["--output-file", "out.wav", "--output-timing", "/dev/stderr"],
    );
    assert_eq!(out.status.code(), Some(0));
    assert!(
        out.stderr.is_empty(),
        "stderr: {:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rate = model_sample_rate(&dir.path().join("int64-durations.onnx.json"));
    assert!(wav_problem(&std::fs::read(dir.path().join("out.wav")).unwrap(), rate).is_none());
}
