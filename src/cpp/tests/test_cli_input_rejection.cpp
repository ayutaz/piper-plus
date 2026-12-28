// The C++ CLI against every case of
// tests/fixtures/onnx_io_kinds/invalid_input_cases.json whose applies_to names
// "cpp" (docs/spec/onnx-io-signature.toml [runtime_feed.invalid_input],
// [runtime_feed.cli], [runtime_feed.jsonl_ids],
// [runtime_feed.jsonl_speaker_embedding]; inference-input-contract.toml;
// cli-flag-contract.toml [speaker_resolution]).
//
// Each case starts the real piper-plus binary once, the way the fixture's
// description says (the model and its config, or a config / model file made
// for the case; a JSONL line on stdin, or --text with --language; the
// abstract flags spelled as flag_names.cpp gives them), with --output-dir
// and --no-warmup, and --debug so the feeds handed to ORT Run() are logged
// ("ORT feed (<stage>): <json>", piper.cpp). The expectations come from the
// fixture, which build_invalid_input_cases.py records from the training-side
// infer_onnx, never from this runtime's output:
//
//   - an error: exit 1; exactly stderr_error_lines stderr lines start with
//     "piper-plus: ", and the first starts with line_prefix (or, for a
//     runtime that expect_any names, one of its line_prefixes), ending with
//     " [JSONL line N]" when the case gives jsonl_line; every other stderr
//     line is a line of the CLI's logger (which --quiet turns off), so no
//     second line printed by the runtime itself (WARNING:, the JSON parser's
//     text, an abort); no ORT run when inference is false; no WAV written.
//     A case with quiet_stderr_lines also runs with --quiet, where the error
//     line is the whole of stderr.
//   - a success: exit 0, one WAV, and one synthesis run fed exactly `feed`
//     (the cases.json form: sid / lid / speaker_embedding / mask).
//   - a config.json value of the wrong type or range (a case with `keypath`,
//     inference-input-contract.toml [config_file.wrong_dtype]): the error
//     line is line_prefix, one space and "[<the --config path>]", and under
//     --quiet it is the whole of stderr.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "../json.hpp"

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#else
#include <sys/wait.h>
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
const fs::path kFixtureDir = kRoot / "tests/fixtures/onnx_io_kinds";
const char* const kRuntime = "cpp";
const std::string kErrorPrefix = "piper-plus: ";
const std::string kFeedMarker = "ORT feed (";

const json& fixture() {
    static const json data = [] {
        std::ifstream in(kFixtureDir / "invalid_input_cases.json", std::ios::binary);
        if (!in) return json::object();
        std::stringstream buf;
        buf << in.rdbuf();
        return json::parse(buf.str());
    }();
    return data;
}

bool appliesHere(const json& c) {
    if (!c.contains("applies_to")) return false;
    for (const auto& r : c.at("applies_to")) {
        if (r.get<std::string>() == kRuntime) return true;
    }
    return false;
}

// The ids of the cases this runtime runs, in fixture order.
std::vector<std::string> caseIds() {
    std::vector<std::string> out;
    if (!fixture().contains("cases")) return {"fixture-missing"};
    for (const auto& c : fixture().at("cases")) {
        if (appliesHere(c)) out.push_back(c.at("id").get<std::string>());
    }
    return out;
}

const json& caseById(const std::string& id) {
    for (const auto& c : fixture().at("cases")) {
        if (c.at("id").get<std::string>() == id) return c;
    }
    throw std::runtime_error("no case " + id);
}

std::string quote(const std::string& s) {
#ifdef _WIN32
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    return out + "'";
#endif
}

std::string readBytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void writeBytes(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::vector<std::string> lines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) out.push_back(line);
    }
    return out;
}

bool startsWith(const std::string& s, const std::string& prefix) {
    return s.compare(0, prefix.size(), prefix) == 0;
}

bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// A line of the CLI's spdlog logger (main.cpp sets the logger "piper"; its
// default pattern starts with the time and the logger name). --quiet turns
// all of them off.
bool isLoggerLine(const std::string& line) {
    static const std::regex pattern(
        R"(^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}\] \[piper\] \[[a-z]+\] )");
    return std::regex_search(line, pattern);
}

struct CliResult {
    int status = -1;
    std::string out;
    std::string err;
};

CliResult runCli(const std::vector<std::string>& args, const fs::path& stdinPath,
                 const fs::path& stderrPath) {
    for (const auto& arg : args) {
        // cmd.exe would split an argument holding a double quote (see
        // test_onnx_io_kinds_cli.cpp); none of these arguments has one.
        if (arg.find('"') != std::string::npos) {
            ADD_FAILURE() << "argument with a double quote: " << arg;
            return CliResult{};
        }
    }
    std::string command = quote(PIPER_PLUS_CLI_PATH);
    for (const auto& arg : args) command += " " + quote(arg);
    command += " < " + quote(stdinPath.string()) + " 2> " + quote(stderrPath.string());
#ifdef _WIN32
    command = "\"" + command + "\"";
    FILE* pipe = popen(command.c_str(), "rb");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    CliResult result;
    if (pipe == nullptr) {
        ADD_FAILURE() << "popen failed for: " << command;
        return result;
    }
    char buffer[4096];
    size_t n;
    while ((n = fread(buffer, 1, sizeof(buffer), pipe)) > 0) result.out.append(buffer, n);
    const int status = pclose(pipe);
#ifdef _WIN32
    result.status = status;
#else
    result.status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
    result.err = readBytes(stderrPath);
    return result;
}

// An .npy file (version 1.0, little-endian float32, shape (n,)) with `value`
// in every element: the fixture's "caller" / "alternate" embedding files.
void writeNpy(const fs::path& path, size_t n, float value) {
    std::string header =
        "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(n) + ",), }";
    const size_t unpadded = 10 + header.size() + 1;
    header.append((64 - unpadded % 64) % 64, ' ');
    header += '\n';
    std::string bytes = "\x93NUMPY";
    bytes += '\x01';
    bytes += '\x00';
    bytes += static_cast<char>(header.size() & 0xff);
    bytes += static_cast<char>((header.size() >> 8) & 0xff);
    bytes += header;
    for (size_t i = 0; i < n; ++i) {
        unsigned char b[4];
        std::memcpy(b, &value, 4);  // the test hosts are little-endian
        bytes.append(reinterpret_cast<const char*>(b), 4);
    }
    writeBytes(path, bytes);
}

std::string hexToBytes(const std::string& hex) {
    std::string out;
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        out += static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16));
    }
    return out;
}

// The feeds the --debug log reports for `stage`.
std::vector<json> loggedFeeds(const std::string& err, const std::string& stage) {
    std::vector<json> out;
    const std::string marker = kFeedMarker + stage + "): ";
    for (const auto& line : lines(err)) {
        const auto at = line.find(marker);
        if (at != std::string::npos) out.push_back(json::parse(line.substr(at + marker.size())));
    }
    return out;
}

size_t ortRuns(const std::string& err) {
    size_t n = 0;
    for (const auto& line : lines(err)) n += line.find(kFeedMarker) != std::string::npos;
    return n;
}

// A logged feed equals the expected one (cases.json form), value for value.
void expectFeed(const json& want, const json& got) {
    std::vector<std::string> wantNames, gotNames;
    for (auto it = want.begin(); it != want.end(); ++it) wantNames.push_back(it.key());
    for (auto it = got.begin(); it != got.end(); ++it) gotNames.push_back(it.key());
    EXPECT_EQ(gotNames, wantNames);  // nlohmann::json objects iterate sorted
    for (auto it = want.begin(); it != want.end(); ++it) {
        if (!got.contains(it.key())) continue;
        SCOPED_TRACE(it.key());
        const json& w = it.value();
        const json& g = got.at(it.key());
        EXPECT_EQ(g.at("dtype"), w.at("dtype"));
        EXPECT_EQ(g.at("shape"), w.at("shape"));
        size_t count = 1;
        for (const auto& d : w.at("shape")) count *= d.get<size_t>();
        const auto values = g.at("values").get<std::vector<double>>();
        ASSERT_EQ(values.size(), count);
        const std::vector<double> expected =
            w.contains("fill") ? std::vector<double>(count, w.at("fill").get<double>())
                               : w.at("values").get<std::vector<double>>();
        size_t mismatches = 0;
        size_t first = 0;
        for (size_t i = 0; i < count; ++i) {
            if (std::fabs(values[i] - expected[i]) > 1e-6 && mismatches++ == 0) first = i;
        }
        EXPECT_EQ(mismatches, 0u) << "first mismatch at " << first << ": fed " << values[first]
                                  << ", expected " << expected[first];
    }
}

std::vector<fs::path> wavsUnder(const fs::path& dir) {
    std::vector<fs::path> out;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.path().extension() == ".wav") out.push_back(entry.path());
    }
    return out;
}

// The line prefixes this runtime may print for the case's error.
std::vector<std::string> acceptedPrefixes(const json& expect) {
    std::vector<std::string> out{expect.at("line_prefix").get<std::string>()};
    if (expect.contains("expect_any")) {
        const auto& any = expect.at("expect_any");
        for (const auto& r : any.at("runtimes")) {
            if (r.get<std::string>() != kRuntime) continue;
            for (const auto& p : any.at("line_prefixes")) out.push_back(p.get<std::string>());
        }
    }
    return out;
}

class CliInputRejection : public ::testing::TestWithParam<std::string> {
   protected:
    void SetUp() override {
        std::string name = GetParam();
        dir_ = fs::temp_directory_path() / ("piper_cli_input_rejection_" + name);
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    // The CLI arguments of the case (without the log flag) and its stdin file.
    std::vector<std::string> buildArgs(const json& c, fs::path& stdinPath) {
        const std::string model = c.at("model").get<std::string>();
        fs::path modelPath = kFixtureDir / (model + ".onnx");
        fs::path configPath = kFixtureDir / (model + ".onnx.json");
        bool passConfig = true;
        if (c.contains("config_text")) {
            configPath = dir_ / "config.json";
            writeBytes(configPath, c.at("config_text").get<std::string>());
        }
        if (c.contains("config_drop")) {
            json data = json::parse(readBytes(configPath));
            for (const auto& key : c.at("config_drop")) data.erase(key.get<std::string>());
            configPath = dir_ / "config.json";
            writeBytes(configPath, data.dump());
        }
        const std::string modelFile = c.value("model_file", std::string{});
        if (modelFile == "not-onnx") {
            modelPath = dir_ / "model.onnx";
            writeBytes(modelPath, "this file is not an ONNX model\n");
        } else if (modelFile == "nonexistent") {
            modelPath = dir_ / "none" / "model.onnx";
        }
        const std::string config = c.value("config", std::string{});
        if (config == "directory") {
            configPath = dir_ / "config.json";
            fs::create_directories(configPath);
        } else if (config == "nonexistent") {
            configPath = dir_ / "none" / "config.json";
        } else if (config == "absent") {
            const fs::path modelDir = dir_ / "model";
            fs::create_directories(modelDir);
            const fs::path copied = modelDir / modelPath.filename();
            fs::copy_file(modelPath, copied, fs::copy_options::overwrite_existing);
            modelPath = copied;
            passConfig = false;
        }

        configPath_ = configPath;

        const json& names = fixture().at("flag_names");
        std::vector<std::string> args{"--model", modelPath.string()};
        if (passConfig) {
            args.push_back("--config");
            args.push_back(configPath.string());
        }
        args.push_back("--output-dir");
        args.push_back(outDir().string());
        const json flags = c.value("flags", json::object());
        if (flags.contains("speaker")) {
            args.push_back(names.at("speaker").at(kRuntime).get<std::string>());
            args.push_back(std::to_string(flags.at("speaker").get<long long>()));
        }
        if (flags.contains("speaker_embedding_file")) {
            const auto& files = fixture().at("embedding_files");
            const size_t width = files.at("width").get<size_t>();
            const float caller = 1.0f / std::sqrt(static_cast<float>(width));
            const bool alternate =
                flags.at("speaker_embedding_file").get<std::string>() == "alternate";
            const fs::path emb = dir_ / "embedding.npy";
            writeNpy(emb, width, alternate ? -caller : caller);
            args.push_back(names.at("speaker_embedding").at(kRuntime).get<std::string>());
            args.push_back(emb.string());
        }

        stdinPath = dir_ / "stdin";
        if (c.at("entry").get<std::string>() == "text") {
            args.push_back("--text");
            args.push_back(c.at("text").get<std::string>());
            args.push_back(names.at("language").at(kRuntime).get<std::string>());
            args.push_back(c.at("language").get<std::string>());
            writeBytes(stdinPath, "");
        } else if (c.contains("stdin_hex")) {
            args.push_back("--json-input");
            writeBytes(stdinPath, hexToBytes(c.at("stdin_hex").get<std::string>()));
        } else {
            args.push_back("--json-input");
            writeBytes(stdinPath, c.at("jsonl_text").get<std::string>() + "\n");
        }
        args.push_back("--no-warmup");
        return args;
    }

    fs::path outDir() const { return dir_ / "out"; }

    fs::path dir_;
    // The config.json path buildArgs passed with --config.
    fs::path configPath_;
};

TEST_P(CliInputRejection, RunsAsTheFixtureSays) {
    if (GetParam() == "fixture-missing") {
        FAIL() << "cannot read " << (kFixtureDir / "invalid_input_cases.json").string();
    }
    const json& c = caseById(GetParam());
    const json& expect = c.at("expect");
    fs::path stdinPath;
    std::vector<std::string> args = buildArgs(c, stdinPath);
    args.push_back("--debug");
    const CliResult r = runCli(args, stdinPath, dir_ / "stderr");
    const auto wavs = wavsUnder(outDir());

    if (expect.at("exit").get<int>() == 0) {
        EXPECT_EQ(r.status, 0) << r.err;
        EXPECT_EQ(wavs.size(), 1u) << r.err;
        const auto feeds = loggedFeeds(r.err, "synthesis");
        ASSERT_EQ(feeds.size(), 1u) << r.err;
        expectFeed(expect.at("feed"), feeds.front());
        return;
    }

    EXPECT_EQ(r.status, expect.at("exit").get<int>()) << r.err;
    std::vector<std::string> errorLines;
    std::vector<std::string> strayLines;
    for (const auto& line : lines(r.err)) {
        if (startsWith(line, kErrorPrefix)) {
            errorLines.push_back(line);
        } else if (!isLoggerLine(line)) {
            strayLines.push_back(line);
        }
    }
    ASSERT_EQ(errorLines.size(), expect.at("stderr_error_lines").get<size_t>()) << r.err;
    const std::string& line = errorLines.front();
    const auto prefixes = acceptedPrefixes(expect);
    EXPECT_TRUE(std::any_of(prefixes.begin(), prefixes.end(),
                            [&](const std::string& p) { return startsWith(line, p); }))
        << "error line: " << line << "\nexpected prefix: " << prefixes.front();
    if (expect.contains("jsonl_line")) {
        const std::string suffix =
            " [JSONL line " + std::to_string(expect.at("jsonl_line").get<int>()) + "]";
        EXPECT_TRUE(endsWith(line, suffix))
            << "error line: " << line << "\nexpected suffix" << suffix;
    }
    EXPECT_TRUE(strayLines.empty()) << "stderr lines besides the error line and the logger:\n"
                                    << r.err;
    if (expect.at("inference").get<bool>()) {
        EXPECT_GE(ortRuns(r.err), 1u) << r.err;
    } else {
        EXPECT_EQ(ortRuns(r.err), 0u) << "the session ran before the error\n" << r.err;
    }
    EXPECT_TRUE(wavs.empty()) << "a failed synthesis wrote " << wavs.front().string();

    // [config_file.wrong_dtype]: the whole line, ending with the config path,
    // and the same one line under --quiet (nlohmann's type_error used to go
    // to the logger, leaving stderr empty with --quiet).
    if (expect.contains("keypath")) {
        const std::string want =
            expect.at("line_prefix").get<std::string>() + " [" + configPath_.string() + "]";
        EXPECT_EQ(line, want);
        std::error_code ec;
        fs::remove_all(outDir(), ec);
        std::vector<std::string> quietArgs = buildArgs(c, stdinPath);
        quietArgs.push_back("--quiet");
        const CliResult q = runCli(quietArgs, stdinPath, dir_ / "stderr-quiet");
        EXPECT_EQ(q.status, expect.at("exit").get<int>()) << q.err;
        EXPECT_EQ(lines(q.err), std::vector<std::string>{want}) << q.err;
        EXPECT_TRUE(wavsUnder(outDir()).empty());
    }

    if (expect.contains("quiet_stderr_lines")) {
        std::error_code ec;
        fs::remove_all(outDir(), ec);
        std::vector<std::string> quietArgs = buildArgs(c, stdinPath);
        quietArgs.push_back("--quiet");
        const CliResult q = runCli(quietArgs, stdinPath, dir_ / "stderr-quiet");
        EXPECT_EQ(q.status, expect.at("exit").get<int>()) << q.err;
        const auto quietLines = lines(q.err);
        EXPECT_EQ(quietLines.size(), expect.at("quiet_stderr_lines").get<size_t>()) << q.err;
        ASSERT_FALSE(quietLines.empty());
        EXPECT_TRUE(startsWith(quietLines.front(), expect.at("line_prefix").get<std::string>()))
            << q.err;
    }
}

std::string paramName(const ::testing::TestParamInfo<std::string>& info) {
    std::string name = info.param;
    std::replace(name.begin(), name.end(), '-', '_');
    return name;
}

INSTANTIATE_TEST_SUITE_P(InvalidInputCases, CliInputRejection, ::testing::ValuesIn(caseIds()),
                         paramName);

// The fixture lists cases for this runtime (a fixture that drops them all, or
// a typo in the runtime key, would otherwise pass with nothing run).
TEST(CliInputRejectionFixture, HasCasesForThisRuntime) {
    ASSERT_TRUE(fixture().contains("cases"));
    EXPECT_GT(caseIds().size(), 50u);
}

}  // namespace
