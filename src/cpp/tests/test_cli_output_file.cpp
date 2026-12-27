// The C++ CLI against every case of tests/fixtures/output_file/output_file_cases.json
// (docs/spec/output-file-contract.toml): how --output_file, --output_dir,
// --output-timing and a JSONL line's output file are written, what is printed
// when they cannot be, and the one error line of a synthesis that fails inside
// ONNX Runtime.
//
// Each case starts the real piper-plus binary in a fresh case root (its
// working directory), with fd 1 set up as the case says (a pipe, a file opened
// write-only or with O_APPEND and holding a prefix, a socket, or a pipe whose
// reader is already gone), and compares the exit status, stdout, stderr and the
// files left in the case root with the case's `expect`. The expectations are
// read from the fixture, which scripts/build_output_file_fixtures.py writes
// from the contract, never from a runtime's output.

#include <gtest/gtest.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../json.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#ifndef PIPER_PLUS_CLI_PATH
#error "PIPER_PLUS_CLI_PATH must point at the piper-plus CLI binary"
#endif
#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

const fs::path kRoot = PIPER_PLUS_SOURCE_DIR;

#ifdef _WIN32
const char* const kPlatform = "windows";
#else
const char* const kPlatform = "posix";
#endif

const json& fixture() {
    static const json data = [] {
        std::ifstream in(kRoot / "tests/fixtures/output_file/output_file_cases.json");
        if (!in) {
            ADD_FAILURE() << "cannot read the output file fixture";
            return json::object();
        }
        return json::parse(in);
    }();
    return data;
}

std::string readBytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void writeBytes(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

uint32_t le32(const std::string& b, size_t at) {
    return static_cast<uint32_t>(static_cast<unsigned char>(b[at])) |
           (static_cast<uint32_t>(static_cast<unsigned char>(b[at + 1])) << 8) |
           (static_cast<uint32_t>(static_cast<unsigned char>(b[at + 2])) << 16) |
           (static_cast<uint32_t>(static_cast<unsigned char>(b[at + 3])) << 24);
}

uint16_t le16(const std::string& b, size_t at) {
    return static_cast<uint16_t>(static_cast<unsigned char>(b[at]) |
                                 (static_cast<unsigned char>(b[at + 1]) << 8));
}

// Why `bytes` is not one complete WAV (RIFF/WAVE, RIFF size + 8 = size, PCM
// 16-bit mono at `sampleRate`, data chunk not empty); empty when it is.
std::string wavProblem(const std::string& bytes, int sampleRate) {
    if (bytes.size() < 12 || bytes.compare(0, 4, "RIFF") != 0 || bytes.compare(8, 4, "WAVE") != 0) {
        return "not RIFF/WAVE (" + std::to_string(bytes.size()) + " bytes)";
    }
    if (static_cast<uint64_t>(le32(bytes, 4)) + 8 != bytes.size()) {
        return "RIFF size " + std::to_string(le32(bytes, 4)) +
               " + 8 != " + std::to_string(bytes.size()) + " bytes";
    }
    bool fmtOk = false;
    size_t dataSize = 0;
    bool haveData = false;
    size_t at = 12;
    while (at + 8 <= bytes.size()) {
        const std::string id = bytes.substr(at, 4);
        const size_t size = le32(bytes, at + 4);
        if (at + 8 + size > bytes.size()) return "chunk " + id + " runs past the end";
        if (id == "fmt " && size >= 16) {
            const uint16_t format = le16(bytes, at + 8);
            const uint16_t channels = le16(bytes, at + 10);
            const uint32_t rate = le32(bytes, at + 12);
            const uint16_t bits = le16(bytes, at + 22);
            if (format != 1 || channels != 1 || bits != 16 ||
                rate != static_cast<uint32_t>(sampleRate)) {
                return "fmt is format " + std::to_string(format) + ", " + std::to_string(channels) +
                       " channel(s), " + std::to_string(bits) + " bits, " + std::to_string(rate) +
                       " Hz";
            }
            fmtOk = true;
        } else if (id == "data") {
            haveData = true;
            dataSize = size;
        }
        at += 8 + size + (size & 1);
    }
    if (!fmtOk) return "no PCM fmt chunk";
    if (!haveData || dataSize == 0) return "data chunk missing or empty";
    return "";
}

bool isWav(const std::string& bytes, int sampleRate) {
    return wavProblem(bytes, sampleRate).empty();
}

// stderr holds one complete WAV as a contiguous run of bytes.
bool containsWav(const std::string& bytes, int sampleRate) {
    for (size_t at = bytes.find("RIFF"); at != std::string::npos; at = bytes.find("RIFF", at + 1)) {
        if (at + 8 > bytes.size()) break;
        const uint64_t total = static_cast<uint64_t>(le32(bytes, at + 4)) + 8;
        if (at + total > bytes.size()) continue;
        if (isWav(bytes.substr(at, static_cast<size_t>(total)), sampleRate)) return true;
    }
    return false;
}

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(line);
    }
    return out;
}

// A case's relative path is relative to the case root; an absolute one is
// used as written (on Windows a path starting with / is on the case root's
// drive).
fs::path resolve(const fs::path& caseRoot, const std::string& path) {
#ifdef _WIN32
    if (!path.empty() && (path[0] == '/' || path[0] == '\\')) {
        return caseRoot.root_name() / fs::path(path);
    }
#endif
    fs::path p(path);
    return p.is_absolute() ? p : caseRoot / p;
}

std::string setupBytes(const json& op) {
    std::string bytes = op.value("content", std::string{});
    if (op.contains("size") && !op["size"].is_null()) {
        bytes.append(op["size"].get<size_t>(), 'x');
    }
    return bytes;
}

unsigned octal(const std::string& s) { return static_cast<unsigned>(std::stoul(s, nullptr, 8)); }

struct CliRun {
    int status = -1;   // exit status (128 + signal for a signal)
    std::string out;   // what the test read from fd 1 (pipe / socket / file)
    std::string err;   // fd 2
    std::string fifo;  // what the test read from the case's named pipe
    bool timedOut = false;
};

constexpr auto kRunTimeout = std::chrono::seconds(180);

#ifndef _WIN32

void setCloexec(int fd) { fcntl(fd, F_SETFD, fcntl(fd, F_GETFD) | FD_CLOEXEC); }

std::string drain(int fd) {
    std::string out;
    char buffer[65536];
    for (;;) {
        const ssize_t n = read(fd, buffer, sizeof(buffer));
        if (n > 0) {
            out.append(buffer, static_cast<size_t>(n));
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    return out;
}

CliRun runCli(const std::vector<std::string>& args, const fs::path& cwd, const fs::path& io,
              const std::string& stdinBytes, const json& stdoutSpec, const json& umask,
              const std::optional<fs::path>& fifoPath) {
    CliRun run;
    const std::string kind = stdoutSpec.value("kind", std::string("pipe"));
    const std::string prefix = stdoutSpec.value("prefix", std::string{});

    const fs::path stdinFile = io / "stdin.txt";
    const fs::path stderrFile = io / "stderr.bin";
    const fs::path stdoutFile = io / "stdout.bin";
    writeBytes(stdinFile, stdinBytes);

    int inFd = open(stdinFile.c_str(), O_RDONLY);
    int errFd = open(stderrFile.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int outChild = -1;
    int outParent = -1;
    if (kind == "pipe" || kind == "closed") {
        int fds[2];
        if (pipe(fds) != 0) {
            ADD_FAILURE() << "pipe failed";
            return run;
        }
        outParent = fds[0];
        outChild = fds[1];
    } else if (kind == "socket") {
        int fds[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
            ADD_FAILURE() << "socketpair failed";
            return run;
        }
        outParent = fds[0];
        outChild = fds[1];
    } else if (kind == "file" || kind == "append") {
        writeBytes(stdoutFile, prefix);
        outChild = open(stdoutFile.c_str(), O_WRONLY | (kind == "append" ? O_APPEND : 0));
        if (kind == "file") lseek(outChild, 0, SEEK_END);
    } else {
        ADD_FAILURE() << "unknown stdout kind " << kind;
        return run;
    }
    for (int fd : {inFd, errFd, outChild, outParent}) {
        if (fd >= 0) setCloexec(fd);
    }
    if (kind == "closed") {
        close(outParent);  // every write to fd 1 now fails with EPIPE
        outParent = -1;
    }

    // The named pipe is read from before the CLI starts until EOF.
    std::thread fifoReader;
    std::atomic<bool> fifoOpened{false};
    if (fifoPath) {
        fifoReader = std::thread([&] {
            const int fd = open(fifoPath->c_str(), O_RDONLY);
            fifoOpened = true;
            if (fd >= 0) {
                run.fifo = drain(fd);
                close(fd);
            }
        });
    }
    std::thread outReader;
    if (outParent >= 0) {
        outReader = std::thread([&] { run.out = drain(outParent); });
    }

    // Everything the child needs is built before fork().
    std::vector<std::string> argvStrings{PIPER_PLUS_CLI_PATH};
    argvStrings.insert(argvStrings.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (auto& s : argvStrings) argv.push_back(s.data());
    argv.push_back(nullptr);
    const std::string cwdString = cwd.string();
    const bool setUmask = umask.is_string();
    const mode_t childUmask = setUmask ? static_cast<mode_t>(octal(umask.get<std::string>())) : 0;

    const pid_t pid = fork();
    if (pid == 0) {
        // The child starts with the default SIGPIPE disposition, as a shell
        // and Python's subprocess (restore_signals=True) start it.
        signal(SIGPIPE, SIG_DFL);
        dup2(inFd, 0);
        dup2(outChild, 1);
        dup2(errFd, 2);
        if (chdir(cwdString.c_str()) != 0) _exit(126);
        if (setUmask) ::umask(childUmask);
        execve(argv[0], argv.data(), environ);
        _exit(127);
    }
    close(inFd);
    close(errFd);
    close(outChild);
    if (pid < 0) {
        ADD_FAILURE() << "fork failed";
    } else {
        int status = 0;
        const auto deadline = std::chrono::steady_clock::now() + kRunTimeout;
        for (;;) {
            const pid_t done = waitpid(pid, &status, WNOHANG);
            if (done == pid) break;
            if (std::chrono::steady_clock::now() > deadline) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
                run.timedOut = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        run.status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    }
    if (outReader.joinable()) outReader.join();
    if (outParent >= 0) close(outParent);
    if (fifoReader.joinable()) {
        // A CLI that never opened the pipe leaves the reader blocked in
        // open(); opening the write end lets it see EOF.
        while (!fifoOpened) {
            const int fd = open(fifoPath->c_str(), O_WRONLY | O_NONBLOCK);
            if (fd >= 0) close(fd);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        fifoReader.join();
    }
    if (kind == "file" || kind == "append") run.out = readBytes(stdoutFile);
    run.err = readBytes(stderrFile);
    return run;
}

#else  // _WIN32

std::wstring quoteArg(const std::wstring& arg) {
    // No argument of these cases holds a double quote.
    return L"\"" + arg + L"\"";
}

HANDLE inheritable(HANDLE h) {
    SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    return h;
}

std::string drainHandle(HANDLE h) {
    std::string out;
    char buffer[65536];
    DWORD n = 0;
    while (ReadFile(h, buffer, sizeof(buffer), &n, nullptr) && n > 0) {
        out.append(buffer, n);
    }
    return out;
}

CliRun runCli(const std::vector<std::string>& args, const fs::path& cwd, const fs::path& io,
              const std::string& stdinBytes, const json& stdoutSpec, const json& /*umask*/,
              const std::optional<fs::path>& /*fifoPath*/) {
    CliRun run;
    const std::string kind = stdoutSpec.value("kind", std::string("pipe"));
    const std::string prefix = stdoutSpec.value("prefix", std::string{});
    const fs::path stdinFile = io / "stdin.txt";
    const fs::path stderrFile = io / "stderr.bin";
    const fs::path stdoutFile = io / "stdout.bin";
    writeBytes(stdinFile, stdinBytes);

    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE inH = CreateFileW(stdinFile.c_str(), GENERIC_READ, FILE_SHARE_READ, &sa, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE errH = CreateFileW(stderrFile.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa,
                              CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE outChild = INVALID_HANDLE_VALUE;
    HANDLE outParent = INVALID_HANDLE_VALUE;
    if (kind == "pipe" || kind == "closed") {
        SECURITY_ATTRIBUTES noInherit{sizeof(noInherit), nullptr, FALSE};
        if (!CreatePipe(&outParent, &outChild, &noInherit, 0)) {
            ADD_FAILURE() << "CreatePipe failed";
            return run;
        }
        inheritable(outChild);
        if (kind == "closed") {
            CloseHandle(outParent);  // every write to fd 1 now fails
            outParent = INVALID_HANDLE_VALUE;
        }
    } else if (kind == "file" || kind == "append") {
        writeBytes(stdoutFile, prefix);
        const DWORD access = kind == "append" ? FILE_APPEND_DATA : GENERIC_WRITE;
        outChild = CreateFileW(stdoutFile.c_str(), access, FILE_SHARE_READ, &sa, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (kind == "file") SetFilePointer(outChild, 0, nullptr, FILE_END);
    } else {
        ADD_FAILURE() << "stdout kind " << kind << " has no Windows case";
        return run;
    }

    std::wstring commandLine = quoteArg(fs::path(PIPER_PLUS_CLI_PATH).wstring());
    for (const auto& arg : args) commandLine += L" " + quoteArg(fs::u8path(arg).wstring());

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = inH;
    si.hStdOutput = outChild;
    si.hStdError = errH;
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> mutableCommand(commandLine.begin(), commandLine.end());
    mutableCommand.push_back(L'\0');
    const BOOL started = CreateProcessW(nullptr, mutableCommand.data(), nullptr, nullptr, TRUE, 0,
                                        nullptr, cwd.c_str(), &si, &pi);
    CloseHandle(inH);
    CloseHandle(errH);
    CloseHandle(outChild);
    std::thread outReader;
    if (outParent != INVALID_HANDLE_VALUE) {
        outReader = std::thread([&] { run.out = drainHandle(outParent); });
    }
    if (!started) {
        ADD_FAILURE() << "CreateProcess failed: " << GetLastError();
    } else {
        const DWORD waited = WaitForSingleObject(
            pi.hProcess,
            static_cast<DWORD>(
                std::chrono::duration_cast<std::chrono::milliseconds>(kRunTimeout).count()));
        if (waited == WAIT_TIMEOUT) {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, INFINITE);
            run.timedOut = true;
        }
        DWORD code = 0;
        GetExitCodeProcess(pi.hProcess, &code);
        run.status = static_cast<int>(code);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
    }
    if (outReader.joinable()) outReader.join();
    if (outParent != INVALID_HANDLE_VALUE) CloseHandle(outParent);
    if (kind == "file" || kind == "append") run.out = readBytes(stdoutFile);
    run.err = readBytes(stderrFile);
    return run;
}

#endif  // _WIN32

void setupCase(const fs::path& caseRoot, const json& setup) {
    for (const auto& op : setup) {
        const std::string kind = op.at("op");
        const fs::path path = resolve(caseRoot, op.at("path"));
        if (kind == "file") {
            writeBytes(path, setupBytes(op));
            if (op.contains("mode") && op["mode"].is_string()) {
                fs::permissions(path, static_cast<fs::perms>(octal(op["mode"])),
                                fs::perm_options::replace);
            }
        } else if (kind == "dir") {
            fs::create_directories(path);
            if (op.contains("mode") && op["mode"].is_string()) {
                fs::permissions(path, static_cast<fs::perms>(octal(op["mode"])),
                                fs::perm_options::replace);
            }
        } else if (kind == "symlink") {
            fs::create_symlink(op.at("target").get<std::string>(), path);
        } else if (kind == "hardlink") {
            fs::create_hard_link(resolve(caseRoot, op.at("target")), path);
        } else if (kind == "fifo") {
#ifndef _WIN32
            ASSERT_EQ(mkfifo(path.c_str(), 0644), 0) << "mkfifo " << path;
#else
            FAIL() << "fifo setup on Windows";
#endif
        } else {
            FAIL() << "unknown setup op " << kind;
        }
    }
}

// The bytes a setup op wrote at `path`, for expect = "unchanged".
std::optional<std::string> setupBytesAt(const json& setup, const std::string& path) {
    for (const auto& op : setup) {
        if (op.at("op") == "file" && op.at("path") == path) return setupBytes(op);
    }
    return std::nullopt;
}

bool pathExists(const fs::path& path) {
    std::error_code ec;
    return fs::exists(fs::symlink_status(path, ec));
}

void checkFile(const fs::path& caseRoot, const json& setup, const json& want, const CliRun& run,
               int sampleRate) {
    const std::string rel = want.at("path");
    SCOPED_TRACE("file " + rel);
    const fs::path path = resolve(caseRoot, rel);
    const std::string expect = want.at("expect");
    if (expect == "absent") {
        EXPECT_FALSE(pathExists(path)) << "something was left at " << rel;
    } else if (expect == "directory") {
        EXPECT_TRUE(fs::is_directory(fs::symlink_status(path)));
    } else if (expect == "dir-with-one-wav") {
        ASSERT_TRUE(fs::is_directory(path)) << rel << " is not a directory";
        std::vector<fs::path> entries;
        for (const auto& e : fs::directory_iterator(path)) entries.push_back(e.path());
        ASSERT_EQ(entries.size(), 1u) << rel << " does not hold exactly one file";
        EXPECT_TRUE(fs::is_regular_file(entries[0]));
        EXPECT_EQ(wavProblem(readBytes(entries[0]), sampleRate), "");
    } else if (expect == "fifo-wav") {
        EXPECT_EQ(wavProblem(run.fifo, sampleRate), "") << "read from the named pipe";
    } else if (expect == "wav") {
        ASSERT_TRUE(fs::is_regular_file(path)) << rel << " is not a regular file";
        EXPECT_EQ(wavProblem(readBytes(path), sampleRate), "");
    } else if (expect == "timing") {
        ASSERT_TRUE(fs::is_regular_file(path)) << rel << " is not a regular file";
        const std::string bytes = readBytes(path);
        EXPECT_FALSE(bytes.empty());
        EXPECT_NE(bytes.compare(0, 4, "RIFF"), 0) << rel << " is a WAV";
    } else if (expect == "unchanged") {
        const auto wantBytes = setupBytesAt(setup, rel);
        ASSERT_TRUE(wantBytes.has_value()) << "no setup file at " << rel;
        ASSERT_TRUE(fs::is_regular_file(fs::symlink_status(path))) << rel << " is gone";
        EXPECT_TRUE(readBytes(path) == *wantBytes) << rel << " was changed";
    } else {
        FAIL() << "unknown file expect " << expect;
    }
#ifndef _WIN32
    if (want.contains("mode") && want["mode"].is_string()) {
        struct stat st {};
        ASSERT_EQ(stat(path.c_str(), &st), 0);
        EXPECT_EQ(st.st_mode & 0777, octal(want["mode"])) << "mode of " << rel;
    }
    if (want.contains("symlink_to") && want["symlink_to"].is_string()) {
        ASSERT_TRUE(fs::is_symlink(fs::symlink_status(path))) << rel << " is no longer a symlink";
        EXPECT_EQ(fs::read_symlink(path).string(), want["symlink_to"].get<std::string>());
    }
    if (want.contains("same_file_as") && want["same_file_as"].is_string()) {
        struct stat a {
        }, b{};
        ASSERT_EQ(stat(path.c_str(), &a), 0);
        ASSERT_EQ(stat(resolve(caseRoot, want["same_file_as"]).c_str(), &b), 0);
        EXPECT_TRUE(a.st_dev == b.st_dev && a.st_ino == b.st_ino)
            << rel << " is no longer a hard link of " << want["same_file_as"];
    }
#endif
}

void checkStderr(const json& c, const CliRun& run) {
    const json& fx = fixture();
    const std::regex ansi(fx.at("ansi_escape_regex").get<std::string>());
    const std::regex errorLine(fx.at("error_line").at("regex").get<std::string>());
    std::vector<std::regex> forbidden;
    for (const auto& p : fx.at("forbidden_stderr")) forbidden.emplace_back(p.get<std::string>());

    std::vector<std::smatch> matches;
    std::vector<std::string> cleaned;
    for (const auto& raw : splitLines(run.err))
        cleaned.push_back(std::regex_replace(raw, ansi, ""));
    for (const auto& line : cleaned) {
        for (size_t i = 0; i < forbidden.size(); ++i) {
            EXPECT_FALSE(std::regex_search(line, forbidden[i]))
                << "stderr line matches forbidden pattern " << fx["forbidden_stderr"][i] << ": "
                << line;
        }
    }
    std::vector<std::string> errorLines;
    for (const auto& line : cleaned) {
        if (std::regex_match(line, errorLine)) errorLines.push_back(line);
    }
    const json& want = c.at("expect").at("error");
    if (want.is_null()) {
        EXPECT_TRUE(errorLines.empty()) << "unexpected error line: " << errorLines.front();
        return;
    }
    ASSERT_EQ(errorLines.size(), 1u) << "expected exactly one error line; stderr:\n" << run.err;
    std::smatch m;
    ASSERT_TRUE(std::regex_match(errorLines[0], m, errorLine));
    EXPECT_EQ(m[1].str(), want.at("subsystem").get<std::string>()) << errorLines[0];
    EXPECT_EQ(m[2].str(), want.at("code").get<std::string>()) << errorLines[0];
    const std::string inside = m[3].str();
    const std::string subsystem = want.at("subsystem");
    if (subsystem == "inference") {
        EXPECT_FALSE(inside.empty()) << "no reason in " << errorLines[0];
        return;
    }
    // The path as given, optionally followed by ": <detail>".
    const json& args = c.at("args");
    ASSERT_TRUE(args.contains(subsystem)) << "the case gives no " << subsystem;
    const std::string given = args.at(subsystem);
    EXPECT_TRUE(inside == given || inside.rfind(given + ": ", 0) == 0)
        << "parentheses do not hold the path as given (" << given << "): " << errorLines[0];
}

void checkStdout(const json& c, const CliRun& run, int sampleRate) {
    const std::string want = c.at("expect").at("stdout");
    const std::string prefix = c.at("stdout").value("prefix", std::string{});
    if (want == "wav") {
        EXPECT_EQ(wavProblem(run.out, sampleRate), "") << "stdout is not exactly one WAV";
    } else if (want == "prefix-then-wav") {
        ASSERT_EQ(run.out.compare(0, prefix.size(), prefix), 0) << "the prefix on stdout is gone";
        EXPECT_EQ(wavProblem(run.out.substr(prefix.size()), sampleRate), "")
            << "stdout after the prefix is not exactly one WAV";
    } else if (want == "timing") {
        EXPECT_FALSE(run.out.empty()) << "no timing on stdout";
        EXPECT_NE(run.out.compare(0, 4, "RIFF"), 0) << "stdout is a WAV";
    } else if (want == "empty") {
        EXPECT_TRUE(run.out.empty()) << "stdout is not empty: " << run.out.substr(0, 200);
    } else {
        EXPECT_EQ(want, "any");
    }
}

class OutputFileCase : public ::testing::TestWithParam<std::string> {};

std::vector<std::string> caseIds() {
    std::vector<std::string> ids;
    for (const auto& c : fixture().at("cases")) ids.push_back(c.at("id"));
    return ids;
}

const json& caseById(const std::string& id) {
    for (const auto& c : fixture().at("cases")) {
        if (c.at("id") == id) return c;
    }
    static const json none;
    ADD_FAILURE() << "no case " << id;
    return none;
}

// The C++ CLI's spelling of each fixture flag (contract [cli.runtimes.cpp]).
std::string cliFlag(const std::string& flag) {
    if (flag == "output-file") return "--output_file";
    if (flag == "output-dir") return "--output_dir";
    if (flag == "output-timing") return "--output-timing";
    ADD_FAILURE() << "unknown flag " << flag;
    return flag;
}

TEST_P(OutputFileCase, MatchesFixture) {
    const json& c = caseById(GetParam());
    ASSERT_TRUE(c.is_object());
    bool onPlatform = false;
    for (const auto& p : c.at("platforms")) onPlatform |= p == kPlatform;
    if (!onPlatform) GTEST_SKIP() << "case is not for " << kPlatform;
#ifndef _WIN32
    if (c.value("skip_as_root", false) && geteuid() == 0) {
        GTEST_SKIP() << "permission bits do not stop root";
    }
#endif

    const json& fx = fixture();
    // The fixture's env (warmup and the optimized-model cache off), inherited
    // by the CLI.
    for (auto it = fx.at("env").begin(); it != fx.at("env").end(); ++it) {
#ifdef _WIN32
        _putenv_s(it.key().c_str(), it.value().get<std::string>().c_str());
#else
        setenv(it.key().c_str(), it.value().get<std::string>().c_str(), 1);
#endif
    }
    const json& model = fx.at("models").at(c.at("model").get<std::string>());
    const fs::path modelSrc = kRoot / model.at("model").get<std::string>();
    const fs::path configSrc = kRoot / model.at("config").get<std::string>();
    const int sampleRate =
        json::parse(readBytes(configSrc)).at("audio").at("sample_rate").get<int>();

    const fs::path base =
        fs::temp_directory_path() /
        ("piper-plus-output-file-" + GetParam() + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path caseRoot = base / "root";
    const fs::path modelDir = base / "model";
    const fs::path io = base / "io";
    fs::create_directories(caseRoot);
    fs::create_directories(modelDir);
    fs::create_directories(io);
    // The model and config go outside the case root (the optimized-model
    // cache would be written next to the model).
    fs::copy_file(modelSrc, modelDir / modelSrc.filename());
    fs::copy_file(configSrc, modelDir / configSrc.filename());

    setupCase(caseRoot, c.at("setup"));
    if (HasFatalFailure()) return;

    std::vector<std::string> args{"--model", (modelDir / modelSrc.filename()).string(), "--config",
                                  (modelDir / configSrc.filename()).string()};
    std::string stdinBytes;
    if (c.at("input") == "jsonl") {
        args.push_back("--json-input");
        stdinBytes = fx.at("input").at("jsonl").get<std::string>() + "\n";
    } else {
        args.push_back("--text");
        args.push_back(fx.at("input").at("text"));
        args.push_back("--language");
        args.push_back(fx.at("input").at("language"));
    }
    for (auto it = c.at("args").begin(); it != c.at("args").end(); ++it) {
        args.push_back(cliFlag(it.key()));
        args.push_back(it.value().get<std::string>());
    }

    std::optional<fs::path> fifoPath;
    for (const auto& op : c.at("setup")) {
        if (op.at("op") == "fifo") fifoPath = resolve(caseRoot, op.at("path"));
    }

    const CliRun run =
        runCli(args, caseRoot, io, stdinBytes, c.at("stdout"), c.at("umask"), fifoPath);
    ASSERT_FALSE(run.timedOut) << "the CLI did not finish";

    const json& expect = c.at("expect");
    EXPECT_EQ(run.status, expect.at("exit_code").get<int>()) << "stderr:\n" << run.err;
    checkStderr(c, run);
    checkStdout(c, run, sampleRate);
    EXPECT_EQ(containsWav(run.err, sampleRate), expect.at("stderr_contains_wav").get<bool>())
        << "WAV on stderr";
    for (const auto& want : expect.at("files")) {
        checkFile(caseRoot, c.at("setup"), want, run, sampleRate);
    }

    if (!HasFailure()) {
        // Permission bits set by the setup would stop remove_all.
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(base, ec);
             it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (!fs::is_symlink(it->symlink_status())) {
                fs::permissions(it->path(), fs::perms::owner_all, fs::perm_options::add, ec);
            }
        }
        fs::remove_all(base, ec);
    }
}

INSTANTIATE_TEST_SUITE_P(Fixture, OutputFileCase, ::testing::ValuesIn(caseIds()),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             std::string name;
                             for (char ch : info.param) {
                                 name += std::isalnum(static_cast<unsigned char>(ch)) ? ch : '_';
                             }
                             return name;
                         });

// Every case of the fixture reaches the parameterized test above, and the
// fixture is the one the contract names.
TEST(OutputFileFixture, HasTheContractCases) {
    const json& fx = fixture();
    EXPECT_EQ(fx.at("contract").get<std::string>(), "docs/spec/output-file-contract.toml");
    EXPECT_GE(fx.at("cases").size(), 30u);
}

}  // namespace
