//! OpenJTalk dictionary download manager.
//!
//! Automatically searches for or downloads the OpenJTalk UTF-8 dictionary
//! (MeCab binary format), mirroring the C++ `openjtalk_dictionary_manager.c`
//! and C# `DictionaryManager` behavior.
//!
//! **Note:** This module downloads the OpenJTalk MeCab-format dictionary which is
//! used by C++ and C# implementations. The Rust `jpreprocess` library uses a
//! different binary format (lindera). When the `naist-jdic` feature is enabled
//! (default), jpreprocess bundles its own dictionary and this module is not used
//! for Japanese phonemization. This module is primarily used by the C# CLI's
//! `DictionaryManager` equivalent.
//!
//! ## Dictionary search order
//!
//! 1. `OPENJTALK_DICTIONARY_PATH` environment variable
//! 2. Executable-relative: `<exe_dir>/../share/open_jtalk/dic`
//! 3. System paths (platform-dependent)
//! 4. Managed cache: `<data_dir>/pyopenjtalk_plus-0.4.1.post9`, used only when
//!    all eight MeCab dictionary files are present. An incomplete managed
//!    cache is reported as an error and is never overwritten.
//!
//! ## Download source
//!
//! The dictionary is taken from the pyopenjtalk-plus 0.4.1.post9 sdist on PyPI
//! (SHA-256 pinned), the same source as the C++ and C# runtimes. Only the nine
//! members under `pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/` are
//! extracted; the sdist's sources and Python files never enter the cache.
//! Download, verification and extraction happen in a per-process staging
//! directory under the data directory, and the complete dictionary is
//! published with a single rename. The former r9y9 cache
//! (`<data_dir>/open_jtalk_dic_utf_8-1.11`) is neither read nor deleted.
//!
//! ## Control flags
//!
//! - `PIPER_PLUS_OFFLINE_MODE=1` — disable all downloads
//! - `PIPER_PLUS_AUTO_DOWNLOAD_DICT=0` — disable dictionary auto-download

use std::path::{Path, PathBuf};

use crate::error::PiperError;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Download URL for the pyopenjtalk-plus 0.4.1.post9 sdist, which carries the
/// compiled OpenJTalk UTF-8 dictionary.
#[cfg(feature = "dict-download")]
const DICTIONARY_URL: &str = "https://files.pythonhosted.org/packages/1a/e7/\
     03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/\
     pyopenjtalk_plus-0.4.1.post9.tar.gz";

/// File name of the downloaded archive inside the staging directory.
#[cfg(feature = "dict-download")]
const DICTIONARY_ARCHIVE_FILENAME: &str = "pyopenjtalk_plus-0.4.1.post9.tar.gz";

/// Managed cache directory name under the data directory (versioned).
const DICTIONARY_DIR_NAME: &str = "pyopenjtalk_plus-0.4.1.post9";

/// Archive path prefix of the dictionary members inside the sdist.
#[cfg(feature = "dict-download")]
const DICTIONARY_ARCHIVE_PREFIX: &str = "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/";

/// SHA-256 hash of the sdist archive for integrity verification.
#[cfg(feature = "dict-download")]
const DICTIONARY_SHA256: &str = "cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99";

/// Files that must all be present for the managed cache (or a freshly staged
/// dictionary) to count as complete. Matches C++ `DICTIONARY_FILES`.
const REQUIRED_DICTIONARY_FILES: [&str; 8] = [
    "sys.dic",
    "matrix.bin",
    "char.bin",
    "unk.dic",
    "left-id.def",
    "pos-id.def",
    "rewrite.def",
    "right-id.def",
];

/// The only archive members extracted: the required files plus the license.
#[cfg(feature = "dict-download")]
const DICTIONARY_ARCHIVE_FILES: [&str; 9] = [
    "sys.dic",
    "matrix.bin",
    "char.bin",
    "unk.dic",
    "left-id.def",
    "pos-id.def",
    "rewrite.def",
    "right-id.def",
    "COPYING",
];

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Search for an existing OpenJTalk dictionary without downloading.
///
/// Returns `Some(path)` if found, `None` otherwise.
pub fn find_dictionary() -> Option<PathBuf> {
    // 1. Environment variable override
    if let Ok(path) = std::env::var("OPENJTALK_DICTIONARY_PATH") {
        let p = PathBuf::from(&path);
        if is_valid_dictionary(&p) {
            return Some(p);
        }
    }

    // 2. Executable-relative path: <exe_dir>/../share/open_jtalk/dic
    if let Some(p) = exe_relative_dict_path()
        && is_valid_dictionary(&p)
    {
        return Some(p);
    }

    // 3. System paths
    for p in system_dict_paths() {
        if is_valid_dictionary(&p) {
            return Some(p);
        }
    }

    // 4. Managed post9 cache (complete only)
    managed_dictionary_if_complete()
}

/// Ensure the OpenJTalk dictionary is available, downloading if necessary.
///
/// Search order matches [`find_dictionary`]. If no existing dictionary is
/// found and downloading is permitted, the dictionary is downloaded into a
/// per-process staging directory, its SHA-256 hash is verified, only the
/// dictionary members are extracted, and the result is published to the
/// managed cache with a single rename.
///
/// ## Errors
///
/// Returns `PiperError::DictionaryLoad` when:
/// - The managed cache exists but is incomplete (it is left untouched).
/// - The dictionary cannot be found and downloading is disabled.
/// - The download, hash verification, extraction, or publish fails.
pub fn ensure_dictionary() -> Result<PathBuf, PiperError> {
    // Try to find an existing dictionary first.
    if let Some(p) = find_dictionary() {
        return Ok(p);
    }

    // An incomplete managed cache is never treated as success and is not
    // overwritten (same as the C++ runtime).
    ensure_managed_cache_usable()?;

    // Check control flags before attempting download.
    if is_offline_mode() {
        return Err(PiperError::DictionaryLoad {
            path: "OpenJTalk dictionary not found and PIPER_PLUS_OFFLINE_MODE=1 is set".to_string(),
        });
    }

    if !is_auto_download_enabled() {
        return Err(PiperError::DictionaryLoad {
            path: "OpenJTalk dictionary not found and PIPER_PLUS_AUTO_DOWNLOAD_DICT=0 is set. \
                   Set OPENJTALK_DICTIONARY_PATH or enable auto-download"
                .to_string(),
        });
    }

    // Download to data directory.
    download_and_extract()
}

// ---------------------------------------------------------------------------
// Data directory resolution
// ---------------------------------------------------------------------------

/// Resolve the data directory for storing downloaded dictionaries.
///
/// Search order:
/// - `OPENJTALK_DATA_DIR` environment variable
/// - Windows: `%APPDATA%\piper-plus`
/// - Unix: `$XDG_DATA_HOME/piper-plus` → `$HOME/.local/share/piper-plus` → `/tmp/piper-plus`
fn get_data_dir() -> PathBuf {
    // 1. Explicit override
    if let Ok(dir) = std::env::var("OPENJTALK_DATA_DIR") {
        return PathBuf::from(dir);
    }

    // 2. Platform-specific default
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return PathBuf::from(appdata).join("piper-plus");
        }
        // Fallback: current directory
        PathBuf::from(".").join("data")
    }

    #[cfg(not(target_os = "windows"))]
    {
        // XDG_DATA_HOME/piper-plus
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            return PathBuf::from(xdg).join("piper-plus");
        }
        // $HOME/.local/share/piper-plus
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("piper-plus");
        }
        // Last resort
        PathBuf::from("/tmp/piper-plus")
    }
}

// ---------------------------------------------------------------------------
// Dictionary path helpers
// ---------------------------------------------------------------------------

/// Executable-relative dictionary path: `<exe_dir>/../share/open_jtalk/dic`
fn exe_relative_dict_path() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|exe| {
        exe.parent()
            .and_then(|dir| dir.parent())
            .map(|prefix| prefix.join("share").join("open_jtalk").join("dic"))
    })
}

/// Platform-specific system dictionary paths.
fn system_dict_paths() -> Vec<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        vec![
            PathBuf::from(r"C:\Program Files\open_jtalk\dic"),
            PathBuf::from(r"C:\Program Files (x86)\open_jtalk\dic"),
        ]
    }

    #[cfg(not(target_os = "windows"))]
    {
        vec![
            PathBuf::from("/usr/share/open_jtalk/dic"),
            PathBuf::from("/usr/local/share/open_jtalk/dic"),
            PathBuf::from("/opt/open_jtalk/dic"),
        ]
    }
}

/// Check if a directory looks like a valid OpenJTalk dictionary.
///
/// Used for user-supplied locations (env var, executable-relative, system
/// paths). A valid dictionary directory must exist and contain at least one
/// `.bin` / `.dic` file (the compiled MeCab dictionary entries).
fn is_valid_dictionary(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    // Check for at least one *.bin file (sys.dic, unk.dic, etc.)
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            if let Some(ext) = entry.path().extension()
                && (ext == "bin" || ext == "dic")
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if every file in [`REQUIRED_DICTIONARY_FILES`] exists in
/// `path`. This is the completeness check for the managed cache and for a
/// staged dictionary before it is published.
fn dictionary_files_present(path: &Path) -> bool {
    REQUIRED_DICTIONARY_FILES
        .iter()
        .all(|name| path.join(name).is_file())
}

/// Path of the managed post9 cache under the data directory.
fn managed_dictionary_dir() -> PathBuf {
    get_data_dir().join(DICTIONARY_DIR_NAME)
}

/// The managed cache, if it exists and is complete.
fn managed_dictionary_if_complete() -> Option<PathBuf> {
    let dir = managed_dictionary_dir();
    dictionary_files_present(&dir).then_some(dir)
}

/// Fails when the managed cache exists but is incomplete.
///
/// Such a cache is never used and never overwritten (publishing by rename
/// would fail on it anyway); the user has to remove it to re-download.
fn ensure_managed_cache_usable() -> Result<(), PiperError> {
    let dir = managed_dictionary_dir();
    if dir.exists() && !dictionary_files_present(&dir) {
        return Err(PiperError::DictionaryLoad {
            path: format!(
                "OpenJTalk dictionary cache at {} is incomplete (expected {}); \
                 remove it to re-download",
                dir.display(),
                REQUIRED_DICTIONARY_FILES.join(", ")
            ),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Control flags
// ---------------------------------------------------------------------------

/// Returns `true` if offline mode is enabled (`PIPER_PLUS_OFFLINE_MODE=1`).
fn is_offline_mode() -> bool {
    std::env::var("PIPER_PLUS_OFFLINE_MODE")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Returns `true` if auto-download is enabled (default: true).
///
/// Disabled when `PIPER_PLUS_AUTO_DOWNLOAD_DICT=0`.
fn is_auto_download_enabled() -> bool {
    std::env::var("PIPER_PLUS_AUTO_DOWNLOAD_DICT")
        .map(|v| v != "0")
        .unwrap_or(true)
}

// ---------------------------------------------------------------------------
// Download and extraction (feature-gated)
// ---------------------------------------------------------------------------

/// Download, verify, extract, and publish the dictionary.
///
/// Returns the path to the managed dictionary directory.
#[cfg(feature = "dict-download")]
fn download_and_extract() -> Result<PathBuf, PiperError> {
    let data_dir = get_data_dir();

    std::fs::create_dir_all(&data_dir).map_err(|e| PiperError::DictionaryLoad {
        path: format!(
            "failed to create data directory {}: {e}",
            data_dir.display()
        ),
    })?;

    eprintln!(
        "[piper] Downloading OpenJTalk dictionary from {}",
        DICTIONARY_URL
    );
    let dict_dir = install_dictionary_with(&data_dir, download_archive, DICTIONARY_SHA256)?;
    eprintln!("[piper] Dictionary ready: {}", dict_dir.display());
    Ok(dict_dir)
}

/// Removes a per-process staging directory when dropped (success or error).
#[cfg(feature = "dict-download")]
struct StagingDir(PathBuf);

#[cfg(feature = "dict-download")]
impl Drop for StagingDir {
    fn drop(&mut self) {
        // Best effort. `remove_dir_all` does not follow symlinks.
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Create a fresh `<data_dir>/.staging.<pid>.<seq>` directory.
///
/// The pid separates processes and the sequence separates callers within one
/// process, matching the C# naming. `create_dir` (not `create_dir_all`) makes
/// an existing name a collision that is retried with the next sequence.
#[cfg(feature = "dict-download")]
fn create_staging_dir(data_dir: &Path) -> Result<PathBuf, PiperError> {
    use std::sync::atomic::{AtomicU64, Ordering};

    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let pid = std::process::id();
    let mut last_err = None;
    for _ in 0..100 {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = data_dir.join(format!(".staging.{pid}.{seq:08x}"));
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last_err = Some(e),
            Err(e) => {
                last_err = Some(e);
                break;
            }
        }
    }
    Err(PiperError::DictionaryLoad {
        path: format!(
            "failed to create dictionary staging directory in {}: {}",
            data_dir.display(),
            last_err.map_or_else(|| "unknown error".to_string(), |e| e.to_string())
        ),
    })
}

/// Stage, verify, extract and publish the dictionary.
///
/// `fetch` writes the archive to the given path (the real download in
/// production, a local copy in tests). Everything happens in a private
/// staging directory that is removed on every exit path; the complete
/// dictionary is published to `<data_dir>/pyopenjtalk_plus-0.4.1.post9`
/// with one rename.
#[cfg(feature = "dict-download")]
fn install_dictionary_with<F>(
    data_dir: &Path,
    fetch: F,
    expected_sha256: &str,
) -> Result<PathBuf, PiperError>
where
    F: FnOnce(&Path) -> Result<(), PiperError>,
{
    let staging = StagingDir(create_staging_dir(data_dir)?);

    // 1. Download
    let archive_path = staging.0.join(DICTIONARY_ARCHIVE_FILENAME);
    fetch(&archive_path)?;

    // 2. Verify SHA-256
    eprintln!("[piper] Verifying SHA-256 checksum...");
    verify_sha256(&archive_path, expected_sha256)?;

    // 3. Extract only the dictionary members
    let staged_dict = staging.0.join("dictionary");
    std::fs::create_dir(&staged_dict).map_err(|e| PiperError::DictionaryLoad {
        path: format!("failed to create {}: {e}", staged_dict.display()),
    })?;
    eprintln!("[piper] Extracting dictionary...");
    extract_dictionary_members(&archive_path, &staged_dict)?;

    if !dictionary_files_present(&staged_dict) {
        return Err(PiperError::DictionaryLoad {
            path: format!(
                "verified archive produced an incomplete dictionary (expected {})",
                REQUIRED_DICTIONARY_FILES.join(", ")
            ),
        });
    }

    // 4. Publish
    publish_staged_dictionary(&staged_dict, &data_dir.join(DICTIONARY_DIR_NAME))
}

/// Publish the staged dictionary with a single rename, without a pre-check.
///
/// On POSIX the rename can replace only an empty directory; a non-empty
/// target (complete or not) is left intact. If the rename fails but the
/// target is complete, another process published first: its copy is from the
/// same verified archive, so it is used and ours is discarded.
#[cfg(feature = "dict-download")]
fn publish_staged_dictionary(staged: &Path, final_dir: &Path) -> Result<PathBuf, PiperError> {
    match std::fs::rename(staged, final_dir) {
        Ok(()) => Ok(final_dir.to_path_buf()),
        Err(_) if dictionary_files_present(final_dir) => {
            eprintln!(
                "[piper] OpenJTalk dictionary was installed concurrently by another process; \
                 using the existing copy."
            );
            Ok(final_dir.to_path_buf())
        }
        Err(e) => Err(PiperError::DictionaryLoad {
            path: format!(
                "failed to publish dictionary to {}: {e}",
                final_dir.display()
            ),
        }),
    }
}

/// Download the archive using `reqwest::blocking`.
#[cfg(feature = "dict-download")]
fn download_archive(dest: &Path) -> Result<(), PiperError> {
    use std::io::{Read as _, Write};

    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .timeout(std::time::Duration::from_secs(600))
        .build()
        .map_err(|e| PiperError::Download(format!("HTTP client error: {e}")))?;

    let mut response = client
        .get(DICTIONARY_URL)
        .send()
        .map_err(|e| PiperError::Download(format!("dictionary download failed: {e}")))?;

    if !response.status().is_success() {
        return Err(PiperError::Download(format!(
            "HTTP {} downloading dictionary from {}",
            response.status(),
            DICTIONARY_URL
        )));
    }

    let total_bytes = response.content_length();
    let mut bytes_downloaded: u64 = 0;
    let mut last_pct: u64 = 0;

    let file = std::fs::File::create(dest).map_err(|e| PiperError::DictionaryLoad {
        path: format!("failed to create {}: {e}", dest.display()),
    })?;
    let mut writer = std::io::BufWriter::with_capacity(256 * 1024, file);
    let mut buf = [0u8; 64 * 1024];

    loop {
        let n = response
            .read(&mut buf)
            .map_err(|e| PiperError::Download(format!("read error: {e}")))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .map_err(|e| PiperError::DictionaryLoad {
                path: format!("write error: {e}"),
            })?;
        bytes_downloaded += n as u64;

        // Print progress every 10%
        if let Some(total) = total_bytes
            && total > 0
        {
            let pct = (bytes_downloaded * 100) / total;
            if pct >= last_pct + 10 {
                eprintln!(
                    "[piper] Downloaded {:.1} / {:.1} MB ({}%)",
                    bytes_downloaded as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0,
                    pct
                );
                last_pct = pct;
            }
        }
    }

    writer.flush().map_err(|e| PiperError::DictionaryLoad {
        path: format!("flush error: {e}"),
    })?;

    eprintln!(
        "[piper] Download complete ({:.1} MB)",
        bytes_downloaded as f64 / 1_048_576.0
    );

    Ok(())
}

/// Verify the SHA-256 hash of the downloaded archive against `expected`.
///
/// The archive is removed on mismatch.
#[cfg(feature = "dict-download")]
fn verify_sha256(path: &Path, expected: &str) -> Result<(), PiperError> {
    use sha2::{Digest, Sha256};
    use std::io::Read as _;

    let mut file = std::fs::File::open(path).map_err(|e| PiperError::DictionaryLoad {
        path: format!("failed to open {}: {e}", path.display()),
    })?;

    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| PiperError::DictionaryLoad {
                path: format!("read error during hash: {e}"),
            })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    let hash = format!("{:x}", hasher.finalize());

    if !hash.eq_ignore_ascii_case(expected) {
        // Remove corrupt archive
        let _ = std::fs::remove_file(path);
        return Err(PiperError::DictionaryLoad {
            path: format!(
                "SHA-256 mismatch for {}: expected {}, got {}",
                path.display(),
                expected,
                hash
            ),
        });
    }

    Ok(())
}

/// Map a raw archive entry name to a dictionary member name.
///
/// Returns `Some(name)` only for `<DICTIONARY_ARCHIVE_PREFIX><name>` where
/// `name` is one of [`DICTIONARY_ARCHIVE_FILES`]. Absolute names and names
/// with a `..` component are rejected outright.
#[cfg(feature = "dict-download")]
fn dictionary_member_name(raw: &[u8]) -> Option<&'static str> {
    let name = std::str::from_utf8(raw).ok()?.replace('\\', "/");
    if name.starts_with('/') || name.split('/').any(|c| c == "..") {
        return None;
    }
    let rest = name.strip_prefix(DICTIONARY_ARCHIVE_PREFIX)?;
    DICTIONARY_ARCHIVE_FILES
        .iter()
        .copied()
        .find(|member| *member == rest)
}

/// Extract only the dictionary members of the sdist into `dest_dir` (flat).
///
/// Every other entry is skipped: the sdist's sources and Python files,
/// directories, symlinks / hard links and other non-regular entries, and
/// names that are absolute or contain `..`. Files are written only to
/// `dest_dir/<member>` for the fixed member names, so nothing can land
/// outside `dest_dir`.
#[cfg(feature = "dict-download")]
fn extract_dictionary_members(archive_path: &Path, dest_dir: &Path) -> Result<(), PiperError> {
    use flate2::read::GzDecoder;
    use tar::{Archive, EntryType};

    let extract_err = |e: std::io::Error| PiperError::DictionaryLoad {
        path: format!(
            "failed to extract {} to {}: {e}",
            archive_path.display(),
            dest_dir.display()
        ),
    };

    let file = std::fs::File::open(archive_path).map_err(|e| PiperError::DictionaryLoad {
        path: format!("failed to open archive {}: {e}", archive_path.display()),
    })?;
    let mut archive = Archive::new(GzDecoder::new(file));

    for entry in archive.entries().map_err(extract_err)? {
        let mut entry = entry.map_err(extract_err)?;
        if entry.header().entry_type() != EntryType::Regular {
            continue;
        }
        let Some(member) = dictionary_member_name(&entry.path_bytes()) else {
            continue;
        };
        let mut out = std::fs::File::create(dest_dir.join(member)).map_err(extract_err)?;
        std::io::copy(&mut entry, &mut out).map_err(extract_err)?;
    }

    Ok(())
}

/// Stub when the `dict-download` feature is not enabled.
#[cfg(not(feature = "dict-download"))]
fn download_and_extract() -> Result<PathBuf, PiperError> {
    Err(PiperError::DictionaryLoad {
        path: "OpenJTalk dictionary not found. Auto-download requires the \
               \"dict-download\" feature; rebuild with `--features dict-download` \
               or set OPENJTALK_DICTIONARY_PATH"
            .to_string(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // Pure-logic tests (no env var mutation, safe for parallel execution)
    // -----------------------------------------------------------------------

    #[test]
    fn test_is_valid_dictionary_nonexistent() {
        assert!(!is_valid_dictionary(Path::new("/nonexistent/path/12345")));
    }

    #[test]
    fn test_is_valid_dictionary_empty_dir() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_valid_dictionary(dir.path()));
    }

    #[test]
    fn test_is_valid_dictionary_with_dic_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("sys.dic"), b"fake").unwrap();
        assert!(is_valid_dictionary(dir.path()));
    }

    #[test]
    fn test_is_valid_dictionary_with_bin_extension() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("matrix.bin"), b"fake").unwrap();
        assert!(is_valid_dictionary(dir.path()));
    }

    #[test]
    fn test_is_valid_dictionary_ignores_txt_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("readme.txt"), b"hello").unwrap();
        assert!(!is_valid_dictionary(dir.path()));
    }

    #[test]
    fn test_system_dict_paths_not_empty() {
        let paths = system_dict_paths();
        assert!(!paths.is_empty());
        // All paths should be absolute
        for p in &paths {
            assert!(p.is_absolute(), "system path should be absolute: {p:?}");
        }
    }

    #[test]
    fn test_exe_relative_dict_path_returns_some() {
        let result = exe_relative_dict_path();
        assert!(result.is_some());
        let p = result.unwrap();
        assert!(p.ends_with("dic"));
    }

    #[test]
    fn test_constants_dir_name() {
        // Versioned post9 cache, shared with the C++ / C# runtimes. The old
        // r9y9 cache (`open_jtalk_dic_utf_8-1.11`) is neither read nor removed.
        assert_eq!(DICTIONARY_DIR_NAME, "pyopenjtalk_plus-0.4.1.post9");
    }

    #[test]
    fn test_constants_dictionary_files() {
        assert_eq!(
            REQUIRED_DICTIONARY_FILES,
            [
                "sys.dic",
                "matrix.bin",
                "char.bin",
                "unk.dic",
                "left-id.def",
                "pos-id.def",
                "rewrite.def",
                "right-id.def",
            ]
        );
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_constants_download() {
        assert_eq!(
            DICTIONARY_URL,
            "https://files.pythonhosted.org/packages/1a/e7/\
             03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/\
             pyopenjtalk_plus-0.4.1.post9.tar.gz"
        );
        assert_eq!(
            DICTIONARY_SHA256,
            "cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99"
        );
        assert_eq!(
            DICTIONARY_ARCHIVE_PREFIX,
            "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/"
        );
        assert_eq!(
            DICTIONARY_ARCHIVE_FILES[..REQUIRED_DICTIONARY_FILES.len()],
            REQUIRED_DICTIONARY_FILES
        );
        assert_eq!(DICTIONARY_ARCHIVE_FILES.last(), Some(&"COPYING"));
        assert_eq!(DICTIONARY_ARCHIVE_FILES.len(), 9);
    }

    #[test]
    fn test_dictionary_files_present_requires_all_eight() {
        let dir = tempfile::tempdir().unwrap();
        for name in &REQUIRED_DICTIONARY_FILES[..7] {
            std::fs::write(dir.path().join(name), b"x").unwrap();
        }
        assert!(!dictionary_files_present(dir.path()));
        std::fs::write(dir.path().join("right-id.def"), b"x").unwrap();
        assert!(dictionary_files_present(dir.path()));
    }

    #[test]
    fn test_managed_cache_incomplete_is_not_used() {
        let _lock = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let data = tempfile::tempdir().unwrap();
        let managed = data.path().join(DICTIONARY_DIR_NAME);
        std::fs::create_dir_all(&managed).unwrap();
        // A loose `.dic` file used to be enough for the old cache check.
        std::fs::write(managed.join("sys.dic"), b"x").unwrap();
        // The old r9y9 cache must never be picked up.
        let old = data.path().join("open_jtalk_dic_utf_8-1.11");
        std::fs::create_dir_all(&old).unwrap();
        for name in REQUIRED_DICTIONARY_FILES {
            std::fs::write(old.join(name), b"x").unwrap();
        }

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("OPENJTALK_DATA_DIR", data.path());
        }
        let found = managed_dictionary_if_complete();
        let ensured = ensure_managed_cache_usable();
        unsafe {
            std::env::remove_var("OPENJTALK_DATA_DIR");
        }

        assert_eq!(found, None);
        let err = format!("{}", ensured.unwrap_err());
        assert!(err.contains("incomplete"), "unexpected error: {err}");
        // Neither cache is modified.
        assert!(managed.join("sys.dic").exists());
        assert!(old.join("sys.dic").exists());
    }

    #[test]
    fn test_managed_cache_complete_is_used() {
        let _lock = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let data = tempfile::tempdir().unwrap();
        let managed = data.path().join(DICTIONARY_DIR_NAME);
        std::fs::create_dir_all(&managed).unwrap();
        for name in REQUIRED_DICTIONARY_FILES {
            std::fs::write(managed.join(name), b"x").unwrap();
        }

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("OPENJTALK_DATA_DIR", data.path());
        }
        let found = managed_dictionary_if_complete();
        let ensured = ensure_managed_cache_usable();
        unsafe {
            std::env::remove_var("OPENJTALK_DATA_DIR");
        }

        assert_eq!(found, Some(managed));
        assert!(ensured.is_ok());
    }

    #[test]
    fn test_get_data_dir_returns_non_empty() {
        // get_data_dir() always returns a non-empty path regardless of env
        let dir = get_data_dir();
        assert!(!dir.as_os_str().is_empty());
    }

    #[test]
    fn test_find_dictionary_returns_valid_or_none() {
        // Acquire ENV_MUTEX: concurrent env var tests may set
        // OPENJTALK_DICTIONARY_PATH to a temp dir that gets cleaned up
        // before we validate it, causing a spurious failure.
        let _lock = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        // find_dictionary() should return either None or a valid dictionary
        if let Some(p) = find_dictionary() {
            assert!(
                is_valid_dictionary(&p),
                "find_dictionary returned invalid path: {p:?}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // SHA-256 verification tests (feature-gated, no env mutation)
    // -----------------------------------------------------------------------

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_verify_sha256_bad_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_archive.tar.gz");
        std::fs::write(&path, b"not a real archive").unwrap();
        let result = verify_sha256(&path, DICTIONARY_SHA256);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("SHA-256 mismatch"));
        // Archive should be deleted on mismatch
        assert!(!path.exists());
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_verify_sha256_missing_file() {
        let result = verify_sha256(Path::new("/nonexistent/file.tar.gz"), DICTIONARY_SHA256);
        assert!(result.is_err());
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_verify_sha256_known_hash() {
        // Verify SHA-256 computation with a known input
        use sha2::{Digest, Sha256};
        let data = b"hello world";
        let expected = format!("{:x}", Sha256::digest(data));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("known_hash_test.bin");
        std::fs::write(&path, data).unwrap();

        // This will fail because the hash doesn't match DICTIONARY_SHA256,
        // but the error message should contain the actual hash
        let result = verify_sha256(&path, DICTIONARY_SHA256);
        assert!(result.is_err());
        let err = format!("{}", result.unwrap_err());
        assert!(
            err.contains(&expected),
            "error should contain actual hash: {err}"
        );
    }

    // -----------------------------------------------------------------------
    // Staged extraction / publish tests (feature-gated, no network)
    // -----------------------------------------------------------------------

    #[cfg(feature = "dict-download")]
    enum TestEntry<'a> {
        File(&'a str, &'a [u8]),
        Symlink(&'a str, &'a str),
        Dir(&'a str),
    }

    /// Build a synthetic tar.gz with raw entry names (no path validation by
    /// the builder, so `..` / absolute names can be written as-is).
    #[cfg(feature = "dict-download")]
    fn build_archive(path: &Path, entries: &[TestEntry<'_>]) {
        use flate2::Compression;
        use flate2::write::GzEncoder;

        fn set_raw_name(header: &mut tar::Header, name: &str) {
            let bytes = name.as_bytes();
            let gnu = header.as_gnu_mut().unwrap();
            gnu.name = [0; 100];
            gnu.name[..bytes.len()].copy_from_slice(bytes);
        }

        let file = std::fs::File::create(path).unwrap();
        let mut builder = tar::Builder::new(GzEncoder::new(file, Compression::default()));
        for entry in entries {
            let mut header = tar::Header::new_gnu();
            header.set_mode(0o644);
            match entry {
                TestEntry::File(name, data) => {
                    header.set_entry_type(tar::EntryType::Regular);
                    header.set_size(data.len() as u64);
                    set_raw_name(&mut header, name);
                    header.set_cksum();
                    builder.append(&header, *data).unwrap();
                }
                TestEntry::Symlink(name, target) => {
                    header.set_entry_type(tar::EntryType::Symlink);
                    header.set_size(0);
                    set_raw_name(&mut header, name);
                    header.set_link_name(target).unwrap();
                    header.set_cksum();
                    builder.append(&header, std::io::empty()).unwrap();
                }
                TestEntry::Dir(name) => {
                    header.set_entry_type(tar::EntryType::Directory);
                    header.set_size(0);
                    set_raw_name(&mut header, name);
                    header.set_cksum();
                    builder.append(&header, std::io::empty()).unwrap();
                }
            }
        }
        builder.into_inner().unwrap().finish().unwrap();
    }

    #[cfg(feature = "dict-download")]
    fn sha256_hex(path: &Path) -> String {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(std::fs::read(path).unwrap()))
    }

    #[cfg(feature = "dict-download")]
    fn member(name: &str) -> String {
        format!("{DICTIONARY_ARCHIVE_PREFIX}{name}")
    }

    /// Names in `dir` that are not the given set (sorted, for assertions).
    #[cfg(feature = "dict-download")]
    fn dir_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[cfg(feature = "dict-download")]
    fn staging_leftovers(data_dir: &Path) -> Vec<String> {
        dir_names(data_dir)
            .into_iter()
            .filter(|n| n.starts_with(".staging."))
            .collect()
    }

    /// The nine dictionary members plus the kinds of noise the real post9
    /// sdist carries (sources, nested dirs) and hostile entries.
    #[cfg(feature = "dict-download")]
    fn post9_like_archive(path: &Path, omit: Option<&str>) {
        let names: Vec<String> = DICTIONARY_ARCHIVE_FILES
            .iter()
            .filter(|n| Some(**n) != omit)
            .map(|n| member(n))
            .collect();
        let mut entries: Vec<TestEntry<'_>> = vec![
            TestEntry::Dir("pyopenjtalk_plus-0.4.1.post9/"),
            TestEntry::File("pyopenjtalk_plus-0.4.1.post9/setup.py", b"print('x')"),
            TestEntry::File(
                "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/__init__.py",
                b"# src",
            ),
            TestEntry::File(
                "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/README.md",
                b"not a member",
            ),
            TestEntry::File(
                "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/sub/sys.dic",
                b"nested",
            ),
            TestEntry::File(
                "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/../../../evil.dic",
                b"traversal",
            ),
            TestEntry::File("/tmp/piper-abs-evil.dic", b"absolute"),
            TestEntry::File("pyopenjtalk_plus-0.4.1.post9/../escape.dic", b"escape"),
        ];
        for name in &names {
            entries.push(TestEntry::File(name, name.as_bytes()));
        }
        build_archive(path, &entries);
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_extract_dictionary_members_only_nine_files() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("post9.tar.gz");
        post9_like_archive(&archive, None);
        let out = dir.path().join("out");
        std::fs::create_dir(&out).unwrap();

        extract_dictionary_members(&archive, &out).unwrap();

        let mut expected: Vec<String> = DICTIONARY_ARCHIVE_FILES
            .iter()
            .map(|s| s.to_string())
            .collect();
        expected.sort();
        assert_eq!(dir_names(&out), expected);
        assert_eq!(
            std::fs::read(out.join("sys.dic")).unwrap(),
            member("sys.dic").into_bytes()
        );
        // Nothing escaped the output directory.
        assert!(!dir.path().join("evil.dic").exists());
        assert!(!dir.path().join("escape.dic").exists());
        assert!(!Path::new("/tmp/piper-abs-evil.dic").exists());
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_extract_dictionary_members_skips_symlink_member() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("symlink.tar.gz");
        let target = dir.path().join("outside.txt");
        std::fs::write(&target, b"outside").unwrap();
        let sys = member("sys.dic");
        build_archive(
            &archive,
            &[TestEntry::Symlink(&sys, target.to_str().unwrap())],
        );
        let out = dir.path().join("out");
        std::fs::create_dir(&out).unwrap();

        extract_dictionary_members(&archive, &out).unwrap();

        assert!(dir_names(&out).is_empty(), "symlink must not be extracted");
        assert_eq!(std::fs::read(&target).unwrap(), b"outside");
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_extract_dictionary_members_invalid_archive() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("bad.tar.gz");
        std::fs::write(&archive, b"not a tar.gz file").unwrap();
        let out = dir.path().join("out");
        std::fs::create_dir(&out).unwrap();
        assert!(extract_dictionary_members(&archive, &out).is_err());
    }

    #[cfg(feature = "dict-download")]
    fn fetch_copy(src: &Path) -> impl FnOnce(&Path) -> Result<(), PiperError> + '_ {
        move |dest: &Path| {
            std::fs::copy(src, dest).unwrap();
            Ok(())
        }
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_install_publishes_only_dictionary_and_cleans_staging() {
        let src = tempfile::tempdir().unwrap();
        let archive = src.path().join("post9.tar.gz");
        post9_like_archive(&archive, None);
        let data = tempfile::tempdir().unwrap();

        let published =
            install_dictionary_with(data.path(), fetch_copy(&archive), &sha256_hex(&archive))
                .unwrap();

        assert_eq!(published, data.path().join(DICTIONARY_DIR_NAME));
        let mut expected: Vec<String> = DICTIONARY_ARCHIVE_FILES
            .iter()
            .map(|s| s.to_string())
            .collect();
        expected.sort();
        assert_eq!(dir_names(&published), expected);
        assert_eq!(
            dir_names(data.path()),
            vec![DICTIONARY_DIR_NAME.to_string()]
        );
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_install_missing_member_fails_without_publishing() {
        let src = tempfile::tempdir().unwrap();
        let archive = src.path().join("post9.tar.gz");
        post9_like_archive(&archive, Some("matrix.bin"));
        let data = tempfile::tempdir().unwrap();

        let err = install_dictionary_with(data.path(), fetch_copy(&archive), &sha256_hex(&archive))
            .unwrap_err();

        assert!(format!("{err}").contains("incomplete"), "{err}");
        assert!(!data.path().join(DICTIONARY_DIR_NAME).exists());
        assert!(staging_leftovers(data.path()).is_empty());
        assert!(dir_names(data.path()).is_empty());
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_install_sha_mismatch_fails_and_cleans_staging() {
        let src = tempfile::tempdir().unwrap();
        let archive = src.path().join("post9.tar.gz");
        post9_like_archive(&archive, None);
        let data = tempfile::tempdir().unwrap();

        let err = install_dictionary_with(data.path(), fetch_copy(&archive), &"0".repeat(64))
            .unwrap_err();

        assert!(format!("{err}").contains("SHA-256 mismatch"), "{err}");
        assert!(dir_names(data.path()).is_empty());
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_install_fetch_failure_cleans_staging() {
        let data = tempfile::tempdir().unwrap();
        let err = install_dictionary_with(
            data.path(),
            |_dest: &Path| Err(PiperError::Download("simulated".to_string())),
            DICTIONARY_SHA256,
        )
        .unwrap_err();
        assert!(format!("{err}").contains("simulated"));
        assert!(dir_names(data.path()).is_empty());
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_install_concurrent_winner_is_kept() {
        let src = tempfile::tempdir().unwrap();
        let archive = src.path().join("post9.tar.gz");
        post9_like_archive(&archive, None);
        let data = tempfile::tempdir().unwrap();
        let final_dir = data.path().join(DICTIONARY_DIR_NAME);

        // Another process publishes a complete dictionary while we download.
        let winner = final_dir.clone();
        let fetch = move |dest: &Path| {
            std::fs::create_dir(&winner).unwrap();
            for name in REQUIRED_DICTIONARY_FILES {
                std::fs::write(winner.join(name), b"winner").unwrap();
            }
            std::fs::copy(&archive, dest).unwrap();
            Ok(())
        };
        let sha = sha256_hex(&src.path().join("post9.tar.gz"));

        let published = install_dictionary_with(data.path(), fetch, &sha).unwrap();

        assert_eq!(published, final_dir);
        assert_eq!(std::fs::read(final_dir.join("sys.dic")).unwrap(), b"winner");
        assert!(
            !final_dir.join("COPYING").exists(),
            "winner must not be replaced"
        );
        assert_eq!(
            dir_names(data.path()),
            vec![DICTIONARY_DIR_NAME.to_string()]
        );
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_install_incomplete_existing_target_is_error_and_kept() {
        let src = tempfile::tempdir().unwrap();
        let archive = src.path().join("post9.tar.gz");
        post9_like_archive(&archive, None);
        let data = tempfile::tempdir().unwrap();
        let final_dir = data.path().join(DICTIONARY_DIR_NAME);
        std::fs::create_dir(&final_dir).unwrap();
        std::fs::write(final_dir.join("partial.dic"), b"keep").unwrap();

        let err = install_dictionary_with(data.path(), fetch_copy(&archive), &sha256_hex(&archive))
            .unwrap_err();

        assert!(format!("{err}").contains("publish"), "{err}");
        assert_eq!(dir_names(&final_dir), vec!["partial.dic".to_string()]);
        assert_eq!(
            dir_names(data.path()),
            vec![DICTIONARY_DIR_NAME.to_string()]
        );
    }

    #[cfg(feature = "dict-download")]
    #[test]
    fn test_staging_dir_names_are_unique() {
        let data = tempfile::tempdir().unwrap();
        let a = create_staging_dir(data.path()).unwrap();
        let b = create_staging_dir(data.path()).unwrap();
        assert_ne!(a, b);
        let pid = std::process::id().to_string();
        for p in [&a, &b] {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            assert!(name.starts_with(&format!(".staging.{pid}.")), "{name}");
            assert_eq!(p.parent(), Some(data.path()));
        }
    }

    // -----------------------------------------------------------------------
    // download_and_extract stub test (without dict-download feature)
    // -----------------------------------------------------------------------

    #[test]
    fn test_download_and_extract_stub() {
        // download_and_extract() is an internal function, but we can test it
        // indirectly: if no dictionary is found and flags allow download,
        // ensure_dictionary() will call download_and_extract().
        // On CI without a real dictionary, this tests the error path.
        // Offline mode keeps the unit test from reaching the network.
        let _lock = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("PIPER_PLUS_OFFLINE_MODE", "1");
        }
        let result = ensure_dictionary();
        unsafe {
            std::env::remove_var("PIPER_PLUS_OFFLINE_MODE");
        }
        // Result depends on whether a dictionary exists on this machine.
        // We just verify it doesn't panic.
        let _ = result;
    }

    // -----------------------------------------------------------------------
    // Environment-variable tests (serialized via ENV_MUTEX)
    //
    // `std::env::set_var` / `remove_var` mutate process-wide state and are
    // `unsafe` in Rust 2024 edition.  A shared mutex prevents concurrent
    // env mutations across test threads from racing.
    // -----------------------------------------------------------------------

    use std::sync::Mutex;

    /// Mutex that serializes all env-var-mutating tests so they don't race.
    static ENV_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn test_find_dictionary_env_var_valid() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // Create a temp dir with a .dic file to make it "valid"
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("sys.dic"), b"test").unwrap();

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("OPENJTALK_DICTIONARY_PATH", dir.path());
        }
        let result = find_dictionary();
        unsafe {
            std::env::remove_var("OPENJTALK_DICTIONARY_PATH");
        }

        assert_eq!(result, Some(dir.path().to_path_buf()));
    }

    #[test]
    fn test_find_dictionary_env_var_invalid_skipped() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // Set env var to nonexistent path - should be skipped
        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("OPENJTALK_DICTIONARY_PATH", "/nonexistent/path/dict");
        }
        let result = find_dictionary();
        unsafe {
            std::env::remove_var("OPENJTALK_DICTIONARY_PATH");
        }

        // Should NOT return the invalid path (returns None or another valid path)
        assert_ne!(
            result,
            Some(std::path::PathBuf::from("/nonexistent/path/dict"))
        );
    }

    // -----------------------------------------------------------------------
    // Control flag tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_offline_mode_enabled() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("PIPER_PLUS_OFFLINE_MODE", "1");
        }
        assert!(is_offline_mode());
        unsafe {
            std::env::remove_var("PIPER_PLUS_OFFLINE_MODE");
        }
    }

    #[test]
    fn test_offline_mode_disabled_by_default() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::remove_var("PIPER_PLUS_OFFLINE_MODE");
        }
        assert!(!is_offline_mode());
    }

    #[test]
    fn test_offline_mode_other_values_not_offline() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("PIPER_PLUS_OFFLINE_MODE", "0");
        }
        assert!(!is_offline_mode());
        unsafe {
            std::env::set_var("PIPER_PLUS_OFFLINE_MODE", "true");
        }
        assert!(!is_offline_mode());
        unsafe {
            std::env::remove_var("PIPER_PLUS_OFFLINE_MODE");
        }
    }

    #[test]
    fn test_auto_download_enabled_by_default() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::remove_var("PIPER_PLUS_AUTO_DOWNLOAD_DICT");
        }
        assert!(is_auto_download_enabled());
    }

    #[test]
    fn test_auto_download_disabled() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("PIPER_PLUS_AUTO_DOWNLOAD_DICT", "0");
        }
        assert!(!is_auto_download_enabled());
        unsafe {
            std::env::remove_var("PIPER_PLUS_AUTO_DOWNLOAD_DICT");
        }
    }

    #[test]
    fn test_auto_download_other_values_enabled() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("PIPER_PLUS_AUTO_DOWNLOAD_DICT", "1");
        }
        assert!(is_auto_download_enabled());
        unsafe {
            std::env::set_var("PIPER_PLUS_AUTO_DOWNLOAD_DICT", "false");
        }
        assert!(is_auto_download_enabled());
        unsafe {
            std::env::remove_var("PIPER_PLUS_AUTO_DOWNLOAD_DICT");
        }
    }

    // -----------------------------------------------------------------------
    // Data directory resolution tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_get_data_dir_env_override() {
        let _lock = ENV_MUTEX.lock().unwrap();

        let dir = tempfile::tempdir().unwrap();
        // SAFETY: serialized by ENV_MUTEX; restored immediately.
        unsafe {
            std::env::set_var("OPENJTALK_DATA_DIR", dir.path());
        }
        let result = get_data_dir();
        unsafe {
            std::env::remove_var("OPENJTALK_DATA_DIR");
        }

        assert_eq!(result, dir.path().to_path_buf());
    }
}
