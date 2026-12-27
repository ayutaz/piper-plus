#ifndef PIPER_PLUS_CLI_OUTPUT_FILE_HPP_
#define PIPER_PLUS_CLI_OUTPUT_FILE_HPP_

// How the C++ CLI writes the files it is asked for (docs/spec/output-file-contract.toml):
// --output_file / -f, a JSONL line's output_file, the files of --output_dir
// and --output-timing.
//
// - A regular path is opened only after the bytes are complete, created if
//   missing and truncated if present, and written from the start without a
//   seek: no temporary file and no rename, so a symlink is followed and an
//   existing file keeps its mode and hard links ([regular_path]). The parent
//   directory is not created ([missing_parent]); --output_dir is
//   (ensureOutputDir, [output_dir]).
// - A name of the process's own stdout / stderr ([std_device], compared as an
//   exact string; on Windows only "-") is not opened: the bytes go to fd 1 /
//   fd 2. A reader that went away (EPIPE) throws BrokenPipe, which main()
//   turns into exit 0 with no message; main() ignores SIGPIPE so the write
//   returns EPIPE instead of killing the process.
// - Anything else that fails throws OutputFileError, whose what() is the one
//   "piper-plus: <subsystem>: <code> (<path>: <detail>)" line ([error_line]).

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace piper_plus {

/// The std stream a path names, if any ([std_device]).
enum class StdStream { None, Out, Err };

inline StdStream classifyStdDevice(const std::string& path) {
    if (path == "-") return StdStream::Out;
#ifndef _WIN32
    if (path == "/dev/stdout" || path == "/dev/fd/1" || path == "/proc/self/fd/1") {
        return StdStream::Out;
    }
    if (path == "/dev/stderr" || path == "/dev/fd/2" || path == "/proc/self/fd/2") {
        return StdStream::Err;
    }
#endif
    return StdStream::None;
}

/// One error line of [error_line]; what() is the whole line.
class OutputFileError : public std::runtime_error {
   public:
    OutputFileError(const std::string& subsystem, const std::string& code,
                    const std::string& pathGiven, const std::string& detail)
        : std::runtime_error("piper-plus: " + subsystem + ": " + code + " (" + pathGiven +
                             (detail.empty() ? std::string() : ": " + detail) + ")") {}
};

/// The reader of stdout / stderr went away ([std_device] broken_pipe): stop,
/// print nothing, exit 0.
class BrokenPipe : public std::exception {
   public:
    const char* what() const noexcept override { return "broken pipe"; }
};

/// `text` on one line (line breaks replaced by spaces), for a reason in
/// "piper-plus: inference: run-failed (<reason>)".
inline std::string oneLine(std::string text) {
    for (char& c : text) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    while (!text.empty() && text.back() == ' ') text.pop_back();
    return text;
}

/// The line of a synthesis that failed inside ONNX Runtime.
inline std::string inferenceRunFailedLine(const std::string& reason) {
    return "piper-plus: inference: run-failed (" + oneLine(reason) + ")";
}

namespace detail {

inline std::string errnoText(int err) {
#ifdef _WIN32
    char buffer[256] = {};
    strerror_s(buffer, sizeof(buffer), err);
    return oneLine(buffer);
#else
    return oneLine(std::strerror(err));
#endif
}

inline std::filesystem::path toFsPath(const std::string& path) {
#ifdef _WIN32
    // main() hands the arguments over as UTF-8 (CommandLineToArgvW).
    return std::filesystem::u8path(path);
#else
    return std::filesystem::path(path);
#endif
}

/// The code of an open() that failed with `err`. The path is looked at to
/// tell the cases apart the same way on every OS (Windows reports a directory
/// as access denied and a file used as a directory as not found).
inline std::string openFailureCode(const std::filesystem::path& path, int err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if ((err == EISDIR || err == EACCES) && fs::is_directory(fs::status(path, ec))) {
        return "is-directory";
    }
    if (err == ENOTDIR) return "not-a-directory";
    if (err == ENOENT) {
        // The nearest ancestor that exists: a non-directory there means a
        // parent component is a file.
        fs::path p = fs::absolute(path, ec).parent_path();
        while (!p.empty()) {
            const auto st = fs::status(p, ec);
            if (fs::exists(st)) {
                return fs::is_directory(st) ? "parent-missing" : "not-a-directory";
            }
            const fs::path up = p.parent_path();
            if (up == p) break;
            p = up;
        }
        return "parent-missing";
    }
    if (err == EACCES || err == EPERM) return "permission-denied";
    return "open-failed";
}

}  // namespace detail

/// Write `bytes` to the process's stdout / stderr: no open, seek or truncate.
/// Throws BrokenPipe when the reader went away, OutputFileError (write-failed)
/// for any other failure.
inline void writeStdStream(StdStream stream, const std::string& subsystem,
                           const std::string& pathGiven, const std::string& bytes) {
    // Whatever the iostreams / stdio buffers still hold goes first.
    std::cout.flush();
    std::cerr.flush();
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    HANDLE h = GetStdHandle(stream == StdStream::Err ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
    if (h == nullptr || h == INVALID_HANDLE_VALUE) {
        throw OutputFileError(subsystem, "write-failed", pathGiven, "no standard handle");
    }
    size_t done = 0;
    while (done < bytes.size()) {
        const DWORD chunk = static_cast<DWORD>((std::min<size_t>)(bytes.size() - done, 1u << 20));
        DWORD written = 0;
        if (!WriteFile(h, bytes.data() + done, chunk, &written, nullptr)) {
            const DWORD err = GetLastError();
            if (err == ERROR_NO_DATA || err == ERROR_BROKEN_PIPE) throw BrokenPipe();
            throw OutputFileError(subsystem, "write-failed", pathGiven,
                                  "Windows error " + std::to_string(err));
        }
        done += written;
    }
#else
    const int fd = stream == StdStream::Err ? 2 : 1;
    size_t done = 0;
    while (done < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + done, bytes.size() - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EPIPE) throw BrokenPipe();
            throw OutputFileError(subsystem, "write-failed", pathGiven, detail::errnoText(errno));
        }
        done += static_cast<size_t>(n);
    }
#endif
}

/// Write `bytes` to a regular path ([regular_path]): open (create, truncate),
/// write in order, close. Throws OutputFileError.
inline void writeRegularFile(const std::string& subsystem, const std::string& pathGiven,
                             const std::string& bytes) {
    const std::filesystem::path path = detail::toFsPath(pathGiven);
#ifdef _WIN32
    const int fd = _wopen(path.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY | _O_NOINHERIT,
                          _S_IREAD | _S_IWRITE);
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
#endif
    if (fd < 0) {
        const int err = errno;
        throw OutputFileError(subsystem, detail::openFailureCode(path, err), pathGiven,
                              detail::errnoText(err));
    }
    size_t done = 0;
    while (done < bytes.size()) {
#ifdef _WIN32
        const unsigned chunk =
            static_cast<unsigned>((std::min<size_t>)(bytes.size() - done, 1u << 20));
        const int n = _write(fd, bytes.data() + done, chunk);
#else
        const ssize_t n = ::write(fd, bytes.data() + done, bytes.size() - done);
#endif
        if (n < 0) {
            const int err = errno;
#ifndef _WIN32
            if (err == EINTR) continue;
#endif
#ifdef _WIN32
            _close(fd);
#else
            ::close(fd);
#endif
            throw OutputFileError(subsystem, "write-failed", pathGiven, detail::errnoText(err));
        }
        done += static_cast<size_t>(n);
    }
#ifdef _WIN32
    const int closed = _close(fd);
#else
    const int closed = ::close(fd);
#endif
    if (closed != 0) {
        throw OutputFileError(subsystem, "write-failed", pathGiven, detail::errnoText(errno));
    }
}

/// Write the complete `bytes` of an output the user named: a std device name
/// to its fd, anything else as a regular path.
inline void writeOutput(const std::string& subsystem, const std::string& pathGiven,
                        const std::string& bytes) {
    const StdStream stream = classifyStdDevice(pathGiven);
    if (stream != StdStream::None) {
        writeStdStream(stream, subsystem, pathGiven, bytes);
    } else {
        writeRegularFile(subsystem, pathGiven, bytes);
    }
}

/// --output_dir: created with its parents when missing; a path that exists
/// and is not a directory is not-a-directory. Returns the directory.
inline std::filesystem::path ensureOutputDir(const std::string& dirGiven) {
    namespace fs = std::filesystem;
    const fs::path dir = detail::toFsPath(dirGiven);
    std::error_code ec;
    const auto st = fs::status(dir, ec);
    if (fs::exists(st)) {
        if (!fs::is_directory(st)) {
            throw OutputFileError("output-dir", "not-a-directory", dirGiven, "");
        }
        return dir;
    }
    fs::create_directories(dir, ec);
    if (ec) {
        std::string code = "open-failed";
        if (ec == std::errc::not_a_directory || ec == std::errc::file_exists) {
            code = "not-a-directory";
        } else if (ec == std::errc::permission_denied || ec == std::errc::operation_not_permitted) {
            code = "permission-denied";
        } else if (ec == std::errc::no_such_file_or_directory) {
            // Windows: a parent component is a file.
            code = detail::openFailureCode(dir / "x", ENOENT) == "not-a-directory"
                       ? "not-a-directory"
                       : "open-failed";
        }
        throw OutputFileError("output-dir", code, dirGiven, oneLine(ec.message()));
    }
    return dir;
}

}  // namespace piper_plus

#endif  // PIPER_PLUS_CLI_OUTPUT_FILE_HPP_
