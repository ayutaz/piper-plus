// The C++ CLI against every model kind of tests/fixtures/onnx_io_kinds
// (docs/spec/onnx-io-signature.toml [runtime_feed], [runtime_feed.cli],
// [runtime_feed.jsonl_ids]), by starting the real binary with the warmup on,
// so both the warmup feed and the synthesis feed go through main.cpp the way
// a user runs it.
//
// The values fed to ORT are read from the CLI's own --debug log: one
// "ORT feed (<stage>): <json>" line per Run() with the sid / lid /
// speaker_embedding / speaker_embedding_mask tensors read back from what Run()
// was given; they are compared with cases.json `expected_feed`.
//
//   - expect = "audio": exit 0 and a WAV with samples.
//   - expect = "error": exit != 0, one stderr line that starts with the case's
//     error ("piper-plus: output: wrong-dtype" / "piper-plus: output:
//     missing"), and no output file left behind (an existing one untouched).
//   - a non-float32 durations output: audio, a "piper-plus: durations:
//     wrong-dtype" warning and no timing file.
//   - a JSONL "speaker_embedding" whose width is not the graph's, or a
//     --speaker-embedding of the wrong width for a model with a mask: one
//     "piper-plus: speaker_embedding: wrong-dim" line.
//   - a JSONL speaker_id / language_id that is not a JSON integer >= 0: one
//     "piper-plus: speaker_id: wrong-dtype" / "...: out-of-range" line.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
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
const std::string kWrongDim = "piper-plus: speaker_embedding: wrong-dim";
const std::string kEmbeddingError = "piper-plus: speaker_embedding: ";
const std::string kDurationsWarning = "piper-plus: durations: wrong-dtype";
const std::string kFeedMarker = "ORT feed (";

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

struct CliResult {
    int status = -1;  // the exit code
    std::string out;  // stdout
    std::string err;  // stderr
};

// On Windows popen() runs the command through cmd.exe and quote() only wraps
// an argument in double quotes, so an argument that holds a double quote is
// split there (`time="100ms"` reached the CLI as `time=100ms`, an SSML that no
// longer parses). Such an argument goes on stdin instead; runCli refuses it on
// every platform, so a macOS / Linux run catches it before Windows does.
bool unquotableOnWindows(const std::string& arg) { return arg.find('"') != std::string::npos; }

CliResult runCli(const std::vector<std::string>& args, const fs::path& stdinPath,
                 const fs::path& stderrPath) {
    for (const auto& arg : args) {
        if (unquotableOnWindows(arg)) {
            ADD_FAILURE() << "argument with a double quote cannot reach the CLI intact through "
                             "cmd.exe on Windows; pass it on stdin: "
                          << arg;
            return CliResult{};
        }
    }
    std::string command = quote(PIPER_PLUS_CLI_PATH);
    for (const auto& arg : args) {
        command += " " + quote(arg);
    }
    command += " < " + quote(stdinPath.string()) + " 2> " + quote(stderrPath.string());
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    CliResult result;
#ifdef _WIN32
    FILE* pipe = popen(command.c_str(), "rb");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    if (pipe == nullptr) {
        ADD_FAILURE() << "popen failed for: " << command;
        return result;
    }
    char buffer[4096];
    size_t n;
    while ((n = fread(buffer, 1, sizeof(buffer), pipe)) > 0) {
        result.out.append(buffer, n);
    }
    const int status = pclose(pipe);
#ifdef _WIN32
    result.status = status;
#else
    result.status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
    result.err = readBytes(stderrPath);
    return result;
}

std::vector<std::string> lines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(line);
    }
    return out;
}

size_t linesStartingWith(const std::string& text, const std::string& prefix) {
    size_t n = 0;
    for (const auto& line : lines(text)) n += line.compare(0, prefix.size(), prefix) == 0;
    return n;
}

// The feeds the --debug log reports for `stage` ("warmup" / "synthesis").
std::vector<json> loggedFeeds(const std::string& err, const std::string& stage) {
    std::vector<json> out;
    const std::string marker = kFeedMarker + stage + "): ";
    for (const auto& line : lines(err)) {
        const auto at = line.find(marker);
        if (at != std::string::npos) out.push_back(json::parse(line.substr(at + marker.size())));
    }
    return out;
}

// A logged feed equals the expected_feed entry, value for value.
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
        std::vector<double> expected = w.contains("fill")
                                           ? std::vector<double>(count, w.at("fill").get<double>())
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

// The warmup feed: the default scenario's inputs, every value 0.
json zeroedFeed(const json& defaultFeed) {
    json out = json::object();
    for (auto it = defaultFeed.begin(); it != defaultFeed.end(); ++it) {
        json t = it.value();
        t.erase("values");
        t["fill"] = 0;
        out[it.key()] = t;
    }
    return out;
}

json loadCases() {
    std::ifstream in(kRoot / "tests/fixtures/onnx_io_kinds/cases.json", std::ios::binary);
    if (!in) throw std::runtime_error("cannot open tests/fixtures/onnx_io_kinds/cases.json");
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

const json* findCase(const json& fixture, const std::string& name) {
    for (const auto& c : fixture.at("cases")) {
        if (c.at("name").get<std::string>() == name) return &c;
    }
    return nullptr;
}

bool expectsAudio(const json& c) { return c.at("expect").get<std::string>() == "audio"; }

// A case whose voice does not load (no expected_feed): checked by
// LoadErrorCasesExitWithOneLine, skipped by the feed tests.
bool expectsLoadError(const json& c) { return c.at("expect").get<std::string>() == "load-error"; }

std::string expectedError(const json& fixture, const json& c) {
    return fixture.at("errors").at(c.at("error").get<std::string>()).get<std::string>();
}

std::optional<size_t> embeddingWidth(const json& c) {
    if (!c.contains("speaker_embedding_width") || c.at("speaker_embedding_width").is_null()) {
        return std::nullopt;
    }
    return c.at("speaker_embedding_width").get<size_t>();
}

std::vector<float> callerEmbedding(size_t width) {
    return std::vector<float>(width, 1.0f / std::sqrt(static_cast<float>(width)));
}

// The first case of each distinct classOf(case) value, in fixture order ("" =
// not a candidate). The representatives are picked by property rather than by
// name, so a kind added to cases.json is run when it brings a new value.
template <class ClassOf>
std::vector<const json*> firstOfEachClass(const json& fixture, ClassOf classOf) {
    std::vector<const json*> out;
    std::vector<std::string> seen;
    for (const auto& c : fixture.at("cases")) {
        const std::string cls = classOf(c);
        if (cls.empty() || std::find(seen.begin(), seen.end(), cls) != seen.end()) continue;
        seen.push_back(cls);
        out.push_back(&c);
    }
    return out;
}

// What decides how the CLI handles durations: whether the graph has a
// durations output, its dtype, and whether it is declared before the audio
// (read by name, not by index). sid / lid / mask / embedding width do not.
std::string durationsClass(const json& c) {
    if (!expectsAudio(c)) return "";
    if (!c.at("outputs").contains("durations")) return "missing";
    if (c.value("warning", "") == "durations-dtype") return "wrong-dtype";
    return c.at("output_order").front().get<std::string>() == "output" ? "float32"
                                                                       : "float32-durations-first";
}

// How a text run ends: audio, or one of the error kinds (an fp16 output is
// refused after the run, a missing output before it).
std::string outcomeClass(const json& c) {
    if (expectsLoadError(c)) return "";
    return expectsAudio(c) ? "audio" : "error:" + c.at("error").get<std::string>();
}

class OnnxIoKindsCli : public ::testing::Test {
   protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("piper_onnx_io_kinds_" +
                std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_);
        fixture_ = loadCases();
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    std::vector<std::string> modelArgs(const json& c) const {
        return {"--model", (kRoot / c.at("model").get<std::string>()).string(), "--config",
                (kRoot / c.at("config").get<std::string>()).string()};
    }

    // One JSONL line: the fixture's phoneme ids, the case's language id (when
    // it has one) and `extra` fields, run with `args` at deterministic scales
    // and --debug (the feed log), warmup on.
    CliResult jsonl(const json& c, const std::string& stem, const std::vector<std::string>& args,
                    const json& extra = json::object(), bool debug = true) {
        json line = extra;
        line["phoneme_ids"] = fixture_.at("phoneme_ids");
        if (!line.contains("language_id") && c.contains("language_id") &&
            !c.at("language_id").is_null()) {
            line["language_id"] = c.at("language_id");
        }
        const fs::path input = dir_ / (stem + ".jsonl");
        std::ofstream(input, std::ios::binary) << line.dump() << "\n";
        std::vector<std::string> all = modelArgs(c);
        all.push_back("--json-input");
        all.insert(all.end(), args.begin(), args.end());
        for (const char* a : {"--noise-scale", "0", "--noise-w", "0"}) all.push_back(a);
        if (debug) all.push_back("--debug");
        return runCli(all, input, dir_ / (stem + ".stderr"));
    }

    // Text input (`--text`), the text / SSML / streaming path of main.cpp:
    // an inline phoneme block of the fixture's 1-character phoneme_id_map keys.
    CliResult text(const json& c, const std::string& stem, const std::vector<std::string>& args,
                   const std::string& input_text = "[[ a b c d e f g ]]", bool debug = true) {
        return textRun(c, stem, args, input_text, debug, false);
    }

    // The same text on stdin (one line) instead of `--text`, for an input
    // with a double quote, such as SSML attributes (see unquotableOnWindows).
    CliResult stdinText(const json& c, const std::string& stem,
                        const std::vector<std::string>& args, const std::string& input_text,
                        bool debug = true) {
        return textRun(c, stem, args, input_text, debug, true);
    }

    CliResult textRun(const json& c, const std::string& stem, const std::vector<std::string>& args,
                      const std::string& input_text, bool debug, bool onStdin) {
        const fs::path input = dir_ / (stem + (onStdin ? ".txt" : ".empty"));
        std::ofstream(input, std::ios::binary) << (onStdin ? input_text + "\n" : "");
        std::vector<std::string> all = modelArgs(c);
        if (!onStdin) {
            all.push_back("--text");
            all.push_back(input_text);
        }
        if (c.contains("language_id") && !c.at("language_id").is_null()) {
            all.push_back("--language");
            all.push_back(std::to_string(c.at("language_id").get<int>()));
        }
        all.insert(all.end(), args.begin(), args.end());
        for (const char* a : {"--noise-scale", "0", "--noise-w", "0"}) all.push_back(a);
        if (debug) all.push_back("--debug");
        return runCli(all, input, dir_ / (stem + ".stderr"));
    }

    // The JSONL fields of an expected_feed scenario.
    json scenarioFields(const json& c, const std::string& scenario) const {
        json extra = json::object();
        if (scenario == "with_embedding") {
            extra["speaker_embedding"] = callerEmbedding(*embeddingWidth(c));
        } else if (scenario == "with_speaker_id_1") {
            extra["speaker_id"] = 1;
        }
        return extra;
    }

    // An audio case: exit 0, a WAV with samples, the warmup and synthesis
    // feeds as expected. An error case: the error line, exit 1, no file.
    void expectRun(const json& c, const std::string& scenario, const CliResult& r,
                   const fs::path& wav) {
        if (expectsAudio(c)) {
            EXPECT_EQ(r.status, 0) << r.err;
            ASSERT_TRUE(fs::exists(wav)) << r.err;
            EXPECT_GT(fs::file_size(wav), 44u) << r.err;
        } else {
            EXPECT_EQ(r.status, 1) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, expectedError(fixture_, c)), 1u) << r.err;
            EXPECT_FALSE(fs::exists(wav)) << "a failed synthesis must leave no file\n" << r.err;
        }
        const auto warmups = loggedFeeds(r.err, "warmup");
        ASSERT_EQ(warmups.size(), 2u) << r.err;
        for (const auto& feed : warmups) {
            expectFeed(zeroedFeed(c.at("expected_feed").at("default")), feed);
        }
        const auto feeds = loggedFeeds(r.err, "synthesis");
        ASSERT_EQ(feeds.size(), 1u) << r.err;
        expectFeed(c.at("expected_feed").at(scenario), feeds.front());
    }

    fs::path dir_;
    json fixture_;
};

}  // namespace

// Every case and scenario through JSONL phoneme_ids (--output_file): the fed
// values, the exit code, the error line and the output file.
TEST_F(OnnxIoKindsCli, EveryKindAndScenarioThroughJsonl) {
    ASSERT_EQ(fixture_.at("cases").size(), 13u);
    for (const auto& c : fixture_.at("cases")) {
        if (expectsLoadError(c)) continue;
        const auto& scenarios = c.at("expected_feed");
        for (auto it = scenarios.begin(); it != scenarios.end(); ++it) {
            const std::string name = c.at("name").get<std::string>();
            const std::string stem = name + "-" + it.key();
            SCOPED_TRACE(stem);
            const fs::path wav = dir_ / (stem + ".wav");
            const auto r =
                jsonl(c, stem, {"--output_file", wav.string()}, scenarioFields(c, it.key()));
            expectRun(c, it.key(), r, wav);
        }
    }
}

// The text path (--text with an inline phoneme block) through --output_file,
// --output_dir, --output_raw and --streaming feeds the default scenario's
// values; an error case ends each with its one error line and exit 1.
//
// Every kind runs through --output_file and --streaming: main.cpp reaches the
// feed through textToAudio for the first and textToAudioStreaming for the
// second. --output_dir and --output_raw go through the same textToAudio as
// --output_file and differ only in where the audio is written, so they run
// with one kind per outcome (audio, each error kind: outcomeClass). Not
// caught: a fault that only shows for a given kind's inputs under
// --output_dir / --output_raw.
TEST_F(OnnxIoKindsCli, EveryKindThroughTextOutputModes) {
    const auto representatives = firstOfEachClass(fixture_, outcomeClass);
    ASSERT_EQ(representatives.size(), 3u);  // audio, output-dtype, output-missing
    const auto isRepresentative = [&](const json& c) {
        return std::find(representatives.begin(), representatives.end(), &c) !=
               representatives.end();
    };
    size_t runs = 0;
    for (const auto& c : fixture_.at("cases")) {
        if (expectsLoadError(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        const bool everyMode = isRepresentative(c);
        {
            SCOPED_TRACE(name + " output_file");
            const fs::path wav = dir_ / (name + "-text.wav");
            const auto r = text(c, name + "-text", {"--output_file", wav.string()});
            ++runs;
            expectRun(c, "default", r, wav);
        }
        if (everyMode) {
            SCOPED_TRACE(name + " output_dir");
            const fs::path outDir = dir_ / (name + "-dir");
            fs::create_directories(outDir);
            const auto r = text(c, name + "-dir", {"--output_dir", outDir.string()});
            ++runs;
            expectRun(c, "default", r, outDir / "output.wav");
            if (!expectsAudio(c)) {
                EXPECT_TRUE(fs::is_empty(outDir)) << "--output_dir must stay empty\n" << r.err;
            }
        }
        std::vector<std::vector<std::string>> modes = {{"--streaming"}};
        if (everyMode) modes.insert(modes.begin(), {"--output_raw"});
        for (const auto& mode : modes) {
            SCOPED_TRACE(name + " " + mode.front());
            const auto r = text(c, name + mode.front(), mode);
            ++runs;
            if (expectsAudio(c)) {
                EXPECT_EQ(r.status, 0) << r.err;
                EXPECT_FALSE(r.out.empty());
            } else {
                EXPECT_EQ(r.status, 1) << r.err;
                EXPECT_EQ(linesStartingWith(r.err, expectedError(fixture_, c)), 1u) << r.err;
            }
            const auto feeds = loggedFeeds(r.err, "synthesis");
            ASSERT_EQ(feeds.size(), 1u) << r.err;
            expectFeed(c.at("expected_feed").at("default"), feeds.front());
        }
    }
    EXPECT_EQ(runs, 30u);  // 12 kinds x (output_file, streaming) + 3 x (output_dir, raw)
}

// A failed synthesis does not truncate an existing output file
// ([runtime_feed.cli].leave_output_on_failure).
TEST_F(OnnxIoKindsCli, FailedSynthesisKeepsAnExistingOutputFile) {
    size_t errorCases = 0;
    for (const auto& c : fixture_.at("cases")) {
        if (expectsAudio(c) || expectsLoadError(c)) continue;
        ++errorCases;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const fs::path wav = dir_ / (name + "-existing.wav");
        std::ofstream(wav, std::ios::binary) << "previous contents";
        const auto r = jsonl(c, name + "-existing", {"--output_file", wav.string()});
        EXPECT_EQ(r.status, 1) << r.err;
        EXPECT_EQ(readBytes(wav), "previous contents");
    }
    EXPECT_GT(errorCases, 0u);
}

// The durations warning is one line on stderr that starts with
// "piper-plus: durations: " ([runtime_feed].durations_dtype_warning):
//   - int64 durations: "piper-plus: durations: wrong-dtype (...)"; with
//     --output-timing the same line ends "; no timing written to <path>".
//   - a graph without durations and --output-timing:
//     "piper-plus: durations: missing (...); no timing written to <path>".
// The audio is written, the timing file is not created (an existing one is
// left as it is) and the exit code is 0; no other warning about the timing.
// With --output-timing the line is printed under --quiet too (the only notice
// that the requested file was not written); without it --quiet hides the
// int64 warning. A float32 durations output writes the timing file and logs
// nothing.
//
// It runs one audio kind per durationsClass (float32 declared after the
// audio, float32 declared before it, int64, no durations): the rest of the
// inputs (sid / lid / mask / embedding width) do not reach the durations
// handling. Not caught: a fault that only shows for one of the other six
// audio kinds' inputs with --output-timing or --quiet.
TEST_F(OnnxIoKindsCli, DurationsWarningIsOneLine) {
    const std::string kDurationsPrefix = "piper-plus: durations: ";
    const auto representatives = firstOfEachClass(fixture_, durationsClass);
    ASSERT_EQ(representatives.size(), 4u);
    size_t unusable = 0;
    for (const json* kind : representatives) {
        const json& c = *kind;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const bool hasDurations = c.at("outputs").contains("durations");
        const bool wrongDtype = c.value("warning", "") == "durations-dtype";
        const bool usable = hasDurations && !wrongDtype;
        for (const std::string mode :
             {"timing", "timing-existing", "no-timing", "timing-quiet", "no-timing-quiet"}) {
            SCOPED_TRACE(mode);
            const std::string stem = name + "-" + mode;
            const fs::path wav = dir_ / (stem + ".wav");
            const fs::path timing = dir_ / (stem + ".json");
            const bool quiet = mode.find("-quiet") != std::string::npos;
            const bool timingRequested = mode.rfind("no-timing", 0) != 0;
            std::vector<std::string> args = {"--output_file", wav.string()};
            if (timingRequested) args.insert(args.end(), {"--output-timing", timing.string()});
            if (quiet) args.push_back("--quiet");
            if (mode == "timing-existing") {
                std::ofstream(timing, std::ios::binary) << "previous timing";
            }
            const auto r = jsonl(c, stem, args, json::object(), /*debug=*/!quiet);
            EXPECT_EQ(r.status, 0) << r.err;
            EXPECT_TRUE(fs::exists(wav)) << r.err;
            std::vector<std::string> durationLines;
            size_t otherTimingWarnings = 0;
            for (const auto& line : lines(r.err)) {
                if (line.compare(0, kDurationsPrefix.size(), kDurationsPrefix) == 0) {
                    durationLines.push_back(line);
                }
                otherTimingWarnings += line.find("[warning] --output-timing") != std::string::npos;
                otherTimingWarnings +=
                    line.find("[warning] piper-plus: durations") != std::string::npos;
            }
            EXPECT_EQ(otherTimingWarnings, 0u) << r.err;
            std::string want;  // the expected line's start, "" = no line
            if (wrongDtype && (timingRequested || !quiet)) {
                want = kDurationsWarning;
            } else if (!hasDurations && timingRequested) {
                want = "piper-plus: durations: missing";
            }
            if (want.empty()) {
                EXPECT_TRUE(durationLines.empty()) << r.err;
            } else {
                ASSERT_EQ(durationLines.size(), 1u) << r.err;
                EXPECT_EQ(durationLines.front().compare(0, want.size(), want), 0) << r.err;
                const std::string tail = "; no timing written to " + timing.string();
                const bool endsWithTail =
                    durationLines.front().size() >= tail.size() &&
                    durationLines.front().compare(durationLines.front().size() - tail.size(),
                                                  tail.size(), tail) == 0;
                EXPECT_EQ(endsWithTail, timingRequested) << durationLines.front();
            }
            if (!timingRequested) continue;
            if (usable) {
                ASSERT_TRUE(fs::exists(timing)) << r.err;
                EXPECT_NE(readBytes(timing), "previous timing");
            } else if (mode == "timing-existing") {
                EXPECT_EQ(readBytes(timing), "previous timing");
            } else {
                EXPECT_FALSE(fs::exists(timing)) << r.err;
            }
        }
        unusable += usable ? 0 : 1;
    }
    EXPECT_EQ(unusable, 2u);  // int64-durations and legacy-upstream-multispeaker
}

// A JSONL speaker_embedding is never fitted to the model: wrong_dim_width is
// refused for every kind that declares speaker_embedding (mask or not,
// symbolic width included) with one wrong-dim line, exit 1 and no file.
TEST_F(OnnxIoKindsCli, JsonlEmbeddingOfWrongWidthIsRejected) {
    size_t checked = 0;
    for (const auto& c : fixture_.at("cases")) {
        if (!c.contains("wrong_dim_width")) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const fs::path wav = dir_ / (name + "-wrongdim.wav");
        const auto width = c.at("wrong_dim_width").get<size_t>();
        const auto r = jsonl(c, name + "-wrongdim", {"--output_file", wav.string()},
                             json{{"speaker_embedding", std::vector<float>(width, 0.05f)}});
        EXPECT_EQ(r.status, 1) << r.err;
        EXPECT_EQ(linesStartingWith(r.err, kWrongDim), 1u) << r.err;
        EXPECT_FALSE(fs::exists(wav)) << r.err;
        EXPECT_TRUE(loggedFeeds(r.err, "synthesis").empty()) << "refused before the run";
        ++checked;
    }
    EXPECT_GT(checked, 0u);
}

namespace {

void writeRawEmbedding(const fs::path& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
}

}  // namespace

// --speaker-embedding: a model with a mask takes exactly its graph width
// (another width is one wrong-dim line before any synthesis); a zero-shot
// model pads / truncates to its width (config.json speaker_embedding_dim when
// the graph axis is symbolic), so the run goes on
// and the padded embedding is what is fed. An unreadable file is one
// "piper-plus: speaker_embedding: ..." line.
TEST_F(OnnxIoKindsCli, SpeakerEmbeddingFileWidthRule) {
    for (const auto& c : fixture_.at("cases")) {
        if (!c.contains("wrong_dim_width") || !expectsAudio(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const auto wrongWidth = c.at("wrong_dim_width").get<size_t>();
        const fs::path emb = dir_ / (name + ".bin");
        std::vector<float> values(wrongWidth, 0.0f);
        const auto width = *embeddingWidth(c);
        const auto caller = callerEmbedding(width);
        std::copy(caller.begin(), caller.end(), values.begin());  // extra value(s) 0
        writeRawEmbedding(emb, values);
        const fs::path wav = dir_ / (name + "-embfile.wav");
        const auto r = jsonl(c, name + "-embfile",
                             {"--output_file", wav.string(), "--speaker-embedding", emb.string()});
        if (c.at("inputs").contains("speaker_embedding_mask")) {
            EXPECT_EQ(r.status, 1) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, kWrongDim), 1u) << r.err;
            EXPECT_FALSE(fs::exists(wav)) << r.err;
            EXPECT_TRUE(loggedFeeds(r.err, "synthesis").empty());
        } else {
            EXPECT_EQ(r.status, 0) << r.err;
            const auto feeds = loggedFeeds(r.err, "synthesis");
            ASSERT_EQ(feeds.size(), 1u) << r.err;
            expectFeed(c.at("expected_feed").at("with_embedding"), feeds.front());
        }
    }
}

// A --speaker-embedding file that cannot be used is one line and exit 1, no
// output file: "piper-plus: speaker_embedding: file-not-found" when it does
// not exist, "piper-plus: speaker_embedding: unreadable" when it cannot be
// read as an embedding (a directory, a raw file whose size is not a multiple
// of 4, an .npy file of another dtype or with fewer values than its shape, a
// file with no values: 0 bytes of raw, an .npy of shape (0,)). A file with no
// values is never padded to zeros, for a zero-shot model or one with a mask.
TEST_F(OnnxIoKindsCli, SpeakerEmbeddingFileErrorCodes) {
    const json* zeroShot = findCase(fixture_, "zero-shot-multilingual-prosody");
    const json* withMask = findCase(fixture_, "v1.12-voice-cloning-multilingual-prosody");
    ASSERT_NE(zeroShot, nullptr);
    ASSERT_NE(withMask, nullptr);
    const auto npy = [](const std::string& descr, const std::string& shape, size_t dataBytes) {
        std::string header =
            "{'descr': '" + descr + "', 'fortran_order': False, 'shape': (" + shape + "), }";
        while ((10 + header.size() + 1) % 64 != 0) header += ' ';
        header += '\n';
        std::string bytes = "\x93NUMPY";
        bytes += '\x01';
        bytes += '\x00';
        bytes += static_cast<char>(header.size() & 0xFF);
        bytes += static_cast<char>((header.size() >> 8) & 0xFF);
        return bytes + header + std::string(dataBytes, '\0');
    };
    const fs::path directory = dir_ / "a-directory";
    fs::create_directories(directory);
    struct Bad {
        std::string name;
        fs::path path;
        bool write;  // write `contents` to `path` (a missing path / a directory: no)
        std::string contents;
        std::string code;
    };
    const std::vector<Bad> bad = {
        {"missing", dir_ / "does-not-exist.bin", false, "", "file-not-found"},
        {"directory", directory, false, "", "unreadable"},
        {"raw-size", dir_ / "five-bytes.bin", true, "12345", "unreadable"},
        {"npy-dtype", dir_ / "int32.npy", true, npy("<i4", "192,", 192 * 4), "unreadable"},
        {"npy-truncated", dir_ / "truncated.npy", true, npy("<f4", "192,", 10 * 4), "unreadable"},
        {"raw-empty", dir_ / "empty.bin", true, "", "unreadable"},
        {"npy-empty", dir_ / "empty.npy", true, npy("<f4", "0,", 0), "unreadable"},
    };
    for (const json* c : {zeroShot, withMask}) {
        for (const auto& b : bad) {
            const std::string stem = c->at("name").get<std::string>() + "-" + b.name;
            SCOPED_TRACE(stem);
            if (b.write) std::ofstream(b.path, std::ios::binary) << b.contents;
            const fs::path wav = dir_ / (stem + ".wav");
            const auto r =
                jsonl(*c, "embfile-" + stem,
                      {"--output_file", wav.string(), "--speaker-embedding", b.path.string()});
            EXPECT_EQ(r.status, 1) << r.err;
            // "file-not-found (<path>...)" / "unreadable (<path>: <reason>)"
            const std::string head = kEmbeddingError + b.code + " (" + b.path.string() +
                                     (b.code == "unreadable" ? ": " : "");
            EXPECT_EQ(linesStartingWith(r.err, head), 1u) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, kEmbeddingError), 1u) << "one line only\n" << r.err;
            EXPECT_FALSE(fs::exists(wav)) << r.err;
            EXPECT_TRUE(loggedFeeds(r.err, "synthesis").empty()) << "stopped before synthesis";
        }
    }
}

// -s 1 reaches a graph with sid even when the config says num_speakers 1.
TEST_F(OnnxIoKindsCli, SpeakerFlagIsFedWhateverTheConfigSpeakerCount) {
    const json* c = findCase(fixture_, "sid-single-speaker-config");
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->at("config_num_speakers").get<int>(), 1);
    const fs::path wav = dir_ / "speaker-flag.wav";
    const auto r = jsonl(*c, "speaker-flag", {"--output_file", wav.string(), "--speaker", "1"});
    expectRun(*c, "with_speaker_id_1", r, wav);
}

// JSONL speaker_id / language_id ([runtime_feed.jsonl_ids]): a JSON integer
// >= 0; a string, a float or a boolean is one wrong-dtype line, a negative
// integer one out-of-range line (exit 1, no file, no synthesis); null means
// "not given". language_id is judged so on a model with a language_id_map and
// on one without (lid-without-language-map), where a well-formed id would
// only warn: the type and sign come first.
TEST_F(OnnxIoKindsCli, JsonlIdsMustBeNonNegativeIntegers) {
    struct Target {
        const char* caseName;
        const char* key;
    };
    for (const auto& target : {Target{"fixture-426-sid-mask", "speaker_id"},
                               Target{"multilingual-prosody", "language_id"},
                               Target{"lid-without-language-map", "language_id"}}) {
        const json* c = findCase(fixture_, target.caseName);
        ASSERT_NE(c, nullptr);
        const std::string key = target.key;
        SCOPED_TRACE(target.caseName);
        const std::vector<std::pair<json, std::string>> refused = {
            {json("1"), "wrong-dtype"},        {json(1.5), "wrong-dtype"},
            {json(1.0), "wrong-dtype"},        {json(true), "wrong-dtype"},
            {json::array({1}), "wrong-dtype"}, {json(-1), "out-of-range"},
        };
        int i = 0;
        for (const auto& [value, code] : refused) {
            SCOPED_TRACE(key + " = " + value.dump());
            const std::string stem =
                std::string(target.caseName) + "-" + key + "-" + std::to_string(i++);
            const fs::path wav = dir_ / (stem + ".wav");
            const auto r = jsonl(*c, stem, {"--output_file", wav.string()}, json{{key, value}});
            EXPECT_EQ(r.status, 1) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, "piper-plus: " + key + ": " + code), 1u) << r.err;
            EXPECT_FALSE(fs::exists(wav)) << r.err;
            EXPECT_TRUE(loggedFeeds(r.err, "synthesis").empty()) << r.err;
        }
        SCOPED_TRACE(key + " = null");
        const std::string nullStem = std::string(target.caseName) + "-" + key + "-null";
        const fs::path wav = dir_ / (nullStem + ".wav");
        const auto r = jsonl(*c, nullStem, {"--output_file", wav.string()}, json{{key, nullptr}});
        EXPECT_EQ(r.status, 0) << r.err;
        const auto feeds = loggedFeeds(r.err, "synthesis");
        ASSERT_EQ(feeds.size(), 1u) << r.err;
        // null = not given: sid 0 / lid 0.
        EXPECT_EQ(feeds.front().at(key == "speaker_id" ? "sid" : "lid").at("values"),
                  json::array({0}));
    }
}

// --language N and a JSONL language_id follow the --language rules of
// docs/spec/cli-flag-contract.toml [language_resolution] (#1417,
// language_code.hpp); the id they resolve to is fed as is ([runtime_feed].lid,
// the engine does not narrow it):
//   - a config without language_id_map / num_languages whose graph declares
//     lid (lid-without-language-map): a warning that the id is not passed,
//     then synthesis with lid 0 -- the load is not refused
//     ([runtime_feed].config_gates_load = false);
//   - a config with a map of six and a stale num_languages 2 on a 6-language
//     graph: the map's values are the languages, so id 4 is fed and id 6 is
//     one "out of range" error line, exit 1, no file.
TEST_F(OnnxIoKindsCli, LanguageIdFollowsTheLanguageResolutionRules) {
    const json* c = findCase(fixture_, "lid-without-language-map");
    ASSERT_NE(c, nullptr);
    for (const bool viaFlag : {true, false}) {
        const std::string stem = std::string("lid-no-map-") + (viaFlag ? "flag" : "jsonl");
        SCOPED_TRACE(stem);
        const fs::path wav = dir_ / (stem + ".wav");
        std::vector<std::string> args = {"--output_file", wav.string()};
        json extra = json{{"language_id", 1}};
        if (viaFlag) {
            args.insert(args.end(), {"--language", "1"});
            extra = json{{"language_id", nullptr}};  // not given: --language applies
        }
        const auto r = jsonl(*c, stem, args, extra);
        EXPECT_EQ(r.status, 0) << r.err;
        EXPECT_TRUE(fs::exists(wav)) << r.err;
        EXPECT_NE(r.err.find("no language_id_map"), std::string::npos) << r.err;
        const auto feeds = loggedFeeds(r.err, "synthesis");
        ASSERT_EQ(feeds.size(), 1u) << r.err;
        EXPECT_EQ(feeds.front().at("lid").at("values"), json::array({0})) << r.err;
    }

    // A map of six with a stale num_languages 2: the map's values are the
    // languages ([language_resolution] language_set; before B-3 id 4 was
    // refused as outside [0, 2)), so 4 is fed and 6 is out of range.
    json sixLang = json::parse(readBytes(kRoot / "test/models/multilingual-test-medium.onnx.json"));
    sixLang["num_languages"] = 2;
    const fs::path sixLangConfig = dir_ / "num-languages-2.onnx.json";
    std::ofstream(sixLangConfig, std::ios::binary) << sixLang.dump();
    json sixLangCase = json::object();
    sixLangCase["model"] = (kRoot / "test/models/multilingual-test-medium.onnx").string();
    sixLangCase["config"] = sixLangConfig.string();
    for (const int64_t id : {4, 6}) {
        for (const bool viaFlag : {true, false}) {
            const std::string stem = "lid-" + std::to_string(id) + "-of-map-6-num-languages-2-" +
                                     (viaFlag ? "flag" : "jsonl");
            SCOPED_TRACE(stem);
            const fs::path wav = dir_ / (stem + ".wav");
            std::vector<std::string> args = {"--output_file", wav.string()};
            json extra = json{{"language_id", id}};
            if (viaFlag) {
                args.insert(args.end(), {"--language", std::to_string(id)});
                extra = json::object();
            }
            const auto r = jsonl(sixLangCase, stem, args, extra);
            if (id == 4) {
                EXPECT_EQ(r.status, 0) << r.err;
                EXPECT_TRUE(fs::exists(wav)) << r.err;
                const auto feeds = loggedFeeds(r.err, "synthesis");
                ASSERT_EQ(feeds.size(), 1u) << r.err;
                EXPECT_EQ(feeds.front().at("lid").at("values"), json::array({4})) << r.err;
                continue;
            }
            EXPECT_EQ(r.status, 1) << r.err;
            EXPECT_FALSE(fs::exists(wav)) << r.err;
            // The same line from the flag and from the JSONL line (which adds
            // " [JSONL line N]"): language-code.hpp's LanguageCodeError.
            const std::string head =
                "piper-plus: language_id: out-of-range (language id 6 is out of range [0, 6))";
            EXPECT_EQ(linesStartingWith(r.err, head), 1u) << r.err;
            EXPECT_TRUE(loggedFeeds(r.err, "synthesis").empty()) << r.err;
        }
    }
}

// The rest of [language_resolution] at the CLI entry points, on the fixture
// models (lid-without-language-map: lid in the graph, no language_id_map and
// no num_languages in the config):
//   - a code (--language en) or a numeric id (--language 1, JSONL
//     language_id 1): one "no language_id_map" warning line, exit 0, the id
//     is not passed and lid 0 is fed; --quiet removes the warning and keeps
//     the audio.
TEST_F(OnnxIoKindsCli, LanguageOnAModelWithoutAMapWarnsAndFeedsLidZero) {
    const json* c = findCase(fixture_, "lid-without-language-map");
    ASSERT_NE(c, nullptr);
    ASSERT_FALSE(c->at("config_has_language_id_map").get<bool>());
    struct Variant {
        const char* stem;
        std::vector<std::string> flag;  // --language ... (or none)
        json extra;                     // the JSONL fields
    };
    const std::vector<Variant> variants = {
        {"code-flag", {"--language", "en"}, json{{"language_id", nullptr}}},
        {"id-flag", {"--language", "1"}, json{{"language_id", nullptr}}},
        {"id-jsonl", {}, json{{"language_id", 1}}},
    };
    for (const auto& v : variants) {
        for (const bool quiet : {false, true}) {
            const std::string stem = std::string(v.stem) + (quiet ? "-quiet" : "");
            SCOPED_TRACE(stem);
            const fs::path wav = dir_ / (stem + ".wav");
            std::vector<std::string> args = {"--output_file", wav.string()};
            args.insert(args.end(), v.flag.begin(), v.flag.end());
            if (quiet) args.push_back("--quiet");
            // --debug turns logging back on, so the --quiet runs go without it.
            const auto r = jsonl(*c, stem, args, v.extra, /*debug=*/!quiet);
            EXPECT_EQ(r.status, 0) << r.err;
            ASSERT_TRUE(fs::exists(wav)) << r.err;
            EXPECT_GT(fs::file_size(wav), 44u) << r.err;
            size_t warnings = 0;
            for (const auto& line : lines(r.err)) {
                warnings += line.find("no language_id_map") != std::string::npos;
            }
            EXPECT_EQ(warnings, quiet ? 0u : 1u) << r.err;
            if (!quiet) {
                const auto feeds = loggedFeeds(r.err, "synthesis");
                ASSERT_EQ(feeds.size(), 1u) << r.err;
                EXPECT_EQ(feeds.front().at("lid").at("values"), json::array({0})) << r.err;
            }
        }
    }
}

// On the fixture model with a language_id_map {ja: 0, en: 1} and
// num_languages 2 (multilingual-prosody):
//   - JSONL language_id 1: exit 0, lid 1 fed;
//   - JSONL language_id 4 / --language 4 (outside [0, 2)): one "out of
//     range" line, exit 1, no output file (an existing one untouched), no
//     synthesis run;
//   - a code the map lacks (--language pt, JSONL "language": "pt"): one
//     "unknown-language-code" line, exit 1, no output file, no synthesis run.
TEST_F(OnnxIoKindsCli, LanguageOnAModelWithAMapStaysInsideIt) {
    const json* c = findCase(fixture_, "multilingual-prosody");
    ASSERT_NE(c, nullptr);
    ASSERT_TRUE(c->at("config_has_language_id_map").get<bool>());
    {
        const fs::path wav = dir_ / "id-1.wav";
        const auto r = jsonl(*c, "id-1", {"--output_file", wav.string()}, json{{"language_id", 1}});
        EXPECT_EQ(r.status, 0) << r.err;
        EXPECT_TRUE(fs::exists(wav)) << r.err;
        const auto feeds = loggedFeeds(r.err, "synthesis");
        ASSERT_EQ(feeds.size(), 1u) << r.err;
        EXPECT_EQ(feeds.front().at("lid").at("values"), json::array({1})) << r.err;
    }
    struct Refused {
        const char* stem;
        std::vector<std::string> flag;
        json extra;
        std::string line;  // the one error line
    };
    const std::vector<Refused> refused = {
        {"id-4-jsonl",
         {},
         json{{"language_id", 4}},
         "piper-plus: language_id: out-of-range (language id 4 is out of range [0, 2)) [JSONL line "
         "1]"},
        {"id-4-flag",
         {"--language", "4"},
         json{{"language_id", nullptr}},
         "piper-plus: language_id: out-of-range (language id 4 is out of range [0, 2))"},
        {"code-pt-flag",
         {"--language", "pt"},
         json{{"language_id", nullptr}},
         "piper-plus: language_id: unknown-language-code ('pt'; available: en, ja)"},
        {"code-pt-jsonl",
         {},
         json{{"language_id", nullptr}, {"language", "pt"}},
         "piper-plus: language_id: unknown-language-code ('pt'; available: en, ja) [JSONL line 1]"},
    };
    for (const auto& v : refused) {
        for (const bool existing : {false, true}) {
            const std::string stem = std::string(v.stem) + (existing ? "-existing" : "");
            SCOPED_TRACE(stem);
            const fs::path wav = dir_ / (stem + ".wav");
            const std::string kept = "not a wav: must stay as it is";
            if (existing) std::ofstream(wav, std::ios::binary) << kept;
            std::vector<std::string> args = {"--output_file", wav.string()};
            args.insert(args.end(), v.flag.begin(), v.flag.end());
            const auto r = jsonl(*c, stem, args, v.extra);
            EXPECT_EQ(r.status, 1) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, "piper-plus: "), 1u) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, v.line), 1u) << r.err;
            if (existing) {
                EXPECT_EQ(readBytes(wav), kept) << r.err;
            } else {
                EXPECT_FALSE(fs::exists(wav)) << r.err;
            }
            EXPECT_TRUE(loggedFeeds(r.err, "synthesis").empty()) << r.err;
        }
    }
}

namespace {

// The "piper-plus: durations: " lines of a run.
std::vector<std::string> durationLines(const std::string& err) {
    const std::string prefix = "piper-plus: durations: ";
    std::vector<std::string> out;
    for (const auto& line : lines(err)) {
        if (line.compare(0, prefix.size(), prefix) == 0) out.push_back(line);
    }
    return out;
}

bool endsWith(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

}  // namespace

// SSML with --output-timing (the segment loop of ssml_synth.cpp):
//   - float32 durations and phonemes in every text segment: the timing file is
//     written and no durations line is printed;
//   - float32 durations but no phoneme timing for the document (only a
//     <break>): one "piper-plus: durations: unavailable (...); no timing
//     written to <path>" line, also under --quiet, the audio written, exit 0;
//   - int64 durations: one wrong-dtype line for the whole document, not one
//     per segment; a graph without durations: one missing line.
// No spdlog line about the timing in any of them.
TEST_F(OnnxIoKindsCli, SsmlOutputTimingWithoutUsableDurations) {
    const json* aligned = findCase(fixture_, "multilingual-prosody");
    const json* int64Durations = findCase(fixture_, "int64-durations");
    const json* noDurations = findCase(fixture_, "legacy-upstream-multispeaker");
    ASSERT_NE(aligned, nullptr);
    ASSERT_NE(int64Durations, nullptr);
    ASSERT_NE(noDurations, nullptr);
    const std::string twoSegments = "<speak>[[ a b c ]]<break time=\"50ms\"/>[[ d e f g ]]</speak>";
    const std::string breakOnly = "<speak><break time=\"100ms\"/></speak>";
    struct Row {
        const char* stem;
        const json* c;
        std::string ssml;
        bool quiet;
        std::string want;  // the line's start; "" = no line and a timing file
    };
    const std::vector<Row> rows = {
        {"aligned", aligned, twoSegments, false, ""},
        {"break-only", aligned, breakOnly, false, "piper-plus: durations: unavailable ("},
        {"break-only-quiet", aligned, breakOnly, true, "piper-plus: durations: unavailable ("},
        {"int64", int64Durations, twoSegments, false, kDurationsWarning + " ("},
        {"int64-quiet", int64Durations, twoSegments, true, kDurationsWarning + " ("},
        {"no-durations", noDurations, twoSegments, false, "piper-plus: durations: missing ("},
        {"no-durations-quiet", noDurations, twoSegments, true, "piper-plus: durations: missing ("},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.stem);
        const fs::path wav = dir_ / (std::string(row.stem) + ".wav");
        const fs::path timing = dir_ / (std::string(row.stem) + ".json");
        std::vector<std::string> args = {"--output_file", wav.string(), "--output-timing",
                                         timing.string()};
        if (row.quiet) args.push_back("--quiet");
        // On stdin: the attribute quotes do not survive cmd.exe as an argument.
        const auto r =
            stdinText(*row.c, std::string("ssml-") + row.stem, args, row.ssml, !row.quiet);
        EXPECT_EQ(r.status, 0) << r.err;
        EXPECT_TRUE(fs::exists(wav)) << r.err;
        const auto found = durationLines(r.err);
        EXPECT_EQ(r.err.find("[warning] --output-timing"), std::string::npos) << r.err;
        EXPECT_EQ(r.err.find("] piper-plus: durations"), std::string::npos) << r.err;
        if (row.want.empty()) {
            EXPECT_TRUE(found.empty()) << r.err;
            ASSERT_TRUE(fs::exists(timing)) << r.err;
            EXPECT_GT(fs::file_size(timing), 0u);
            continue;
        }
        // EXPECT + continue, not ASSERT: an ASSERT here left the later rows unrun.
        EXPECT_EQ(found.size(), 1u) << r.err;
        if (found.size() != 1u) continue;
        EXPECT_EQ(found.front().compare(0, row.want.size(), row.want), 0) << found.front();
        EXPECT_TRUE(endsWith(found.front(), "; no timing written to " + timing.string()))
            << found.front();
        EXPECT_FALSE(fs::exists(timing)) << r.err;
    }
}

// expect = "load-error" (symbolic-embedding-width-no-config-dim) and the other
// load-time width codes: the CLI prints one line that starts with the code
// ("piper-plus: speaker_embedding: dim-unknown / config-dim-mismatch /
// invalid-config-dim"), with or without --quiet, exits 1 and writes nothing.
TEST_F(OnnxIoKindsCli, LoadErrorCasesExitWithOneLine) {
    struct Row {
        std::string stem;
        json c;
        std::string want;
    };
    std::vector<Row> rows;
    for (const auto& c : fixture_.at("cases")) {
        if (!expectsLoadError(c)) continue;
        rows.push_back({c.at("name").get<std::string>(), c, expectedError(fixture_, c)});
    }
    ASSERT_EQ(rows.size(), 1u);
    // Copies of fixed-width / symbolic configs with a bad speaker_embedding_dim.
    const auto withDim = [this](const json& c, const json& dim, const std::string& stem) {
        json config = json::parse(readBytes(kRoot / c.at("config").get<std::string>()));
        config["speaker_embedding_dim"] = dim;
        const fs::path path = dir_ / (stem + ".onnx.json");
        std::ofstream(path, std::ios::binary) << config.dump();
        json out = c;
        out["config"] = path.string();  // absolute: kRoot / absolute = absolute
        return out;
    };
    const json* fixed = findCase(fixture_, "zero-shot-multilingual-prosody");
    const json* symbolic = findCase(fixture_, "symbolic-embedding-width");
    ASSERT_NE(fixed, nullptr);
    ASSERT_NE(symbolic, nullptr);
    const auto fixedWidth = fixed->at("speaker_embedding_width").get<int>();
    rows.push_back({"mismatch", withDim(*fixed, fixedWidth + 1, "mismatch"),
                    "piper-plus: speaker_embedding: config-dim-mismatch ("});
    rows.push_back({"string-dim", withDim(*symbolic, "192", "string-dim"),
                    "piper-plus: speaker_embedding: invalid-config-dim ("});
    for (const auto& row : rows) {
        for (const bool quiet : {false, true}) {
            const std::string stem = row.stem + (quiet ? "-quiet" : "");
            SCOPED_TRACE(stem);
            const fs::path wav = dir_ / (stem + ".wav");
            std::vector<std::string> args = {"--output_file", wav.string()};
            if (quiet) args.push_back("--quiet");
            const auto r = jsonl(row.c, stem, args, json::object(), /*debug=*/!quiet);
            EXPECT_EQ(r.status, 1) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, row.want), 1u) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, kEmbeddingError), 1u) << "one line only\n" << r.err;
            EXPECT_EQ(r.err.find("] piper-plus: speaker_embedding"), std::string::npos) << r.err;
            EXPECT_FALSE(fs::exists(wav)) << r.err;
            EXPECT_TRUE(loggedFeeds(r.err, "warmup").empty()) << "no warmup after a failed load";
        }
    }
}

namespace {

json loadJsonlLanguageIdCases() {
    const fs::path file = kRoot / "tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json";
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + file.string());
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

size_t linesContaining(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (const auto& line : lines(text)) n += line.find(needle) != std::string::npos;
    return n;
}

}  // namespace

// A JSONL language_id or language code read against the model's config
// (a sparse or empty language_id_map, num_languages / num_speakers 0, absent
// or disagreeing with the map), every case of
// tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json
// (docs/spec/cli-flag-contract.toml [language_resolution.jsonl_language_id]),
// through the JSONL entry with --output_file and with --streaming. Each case's
// <model>.onnx and <model>.onnx.json (after config_patch; a null value removes
// the key) are copied into the test's temporary directory:
//   - warn: one "no language_id_map" warning line (none with --quiet), exit 0,
//     audio, lid expect.lid (0) fed;
//   - pass: no such warning, exit 0, audio, lid expect.lid fed;
//   - error: one line that starts with expect.line_prefix
//     ("piper-plus: language_id: out-of-range" / "... unknown-language-code")
//     and ends with "[JSONL line 1]", exit 1, no audio (an existing --output_file untouched,
//     nothing on stdout under --streaming) and no synthesis run.
TEST_F(OnnxIoKindsCli, JsonlLanguageIdCasesOfTheSharedFixture) {
    const json cases = loadJsonlLanguageIdCases();
    ASSERT_FALSE(cases.at("cases").empty());
    const fs::path fixtureDir = kRoot / "tests/fixtures/onnx_io_kinds";
    for (const auto& c : cases.at("cases")) {
        const std::string id = c.at("id").get<std::string>();
        const std::string model = c.at("model").get<std::string>();
        const std::string result = c.at("expect").at("result").get<std::string>();
        SCOPED_TRACE(id);

        const fs::path caseDir = dir_ / id;
        fs::create_directories(caseDir);
        const fs::path modelPath = caseDir / (model + ".onnx");
        const fs::path configPath = caseDir / (model + ".onnx.json");
        fs::copy_file(fixtureDir / (model + ".onnx"), modelPath);
        json config = json::parse(readBytes(fixtureDir / (model + ".onnx.json")));
        for (auto it = c.at("config_patch").begin(); it != c.at("config_patch").end(); ++it) {
            if (it.value().is_null()) {
                config.erase(it.key());
            } else {
                config[it.key()] = it.value();
            }
        }
        std::ofstream(configPath, std::ios::binary) << config.dump();
        const fs::path input = caseDir / "line.jsonl";
        std::ofstream(input, std::ios::binary) << c.at("jsonl").dump() << "\n";

        struct Mode {
            std::string stem;
            bool streaming;
            bool quiet;
            bool existing;  // an --output_file that is already there
        };
        std::vector<Mode> modes;
        for (const bool streaming : {false, true}) {
            const std::string base = streaming ? "streaming" : "output-file";
            modes.push_back({base, streaming, false, false});
            if (result == "warn") modes.push_back({base + "-quiet", streaming, true, false});
            if (result == "error" && !streaming) {
                modes.push_back({base + "-existing", streaming, false, true});
            }
        }
        for (const auto& mode : modes) {
            SCOPED_TRACE(mode.stem);
            const fs::path wav = caseDir / (mode.stem + ".wav");
            const std::string kept = "not a wav: must stay as it is";
            if (mode.existing) std::ofstream(wav, std::ios::binary) << kept;
            std::vector<std::string> args = {"--model", modelPath.string(), "--config",
                                             configPath.string(), "--json-input"};
            if (mode.streaming) {
                args.push_back("--streaming");
            } else {
                args.insert(args.end(), {"--output_file", wav.string()});
            }
            for (const char* a : {"--noise-scale", "0", "--noise-w", "0"}) args.push_back(a);
            if (mode.quiet) args.push_back("--quiet");
            // --debug turns logging back on, so the --quiet runs go without it.
            if (!mode.quiet) args.push_back("--debug");
            const auto r = runCli(args, input, caseDir / (mode.stem + ".stderr"));

            if (result == "error") {
                // The fixture's line prefix ("piper-plus: language_id:
                // out-of-range" / "... unknown-language-code"), then this
                // runtime's own details in parentheses and the line number.
                const std::string prefix = c.at("expect").at("line_prefix").get<std::string>();
                EXPECT_EQ(r.status, 1) << r.err;
                EXPECT_EQ(linesStartingWith(r.err, "piper-plus: "), 1u) << r.err;
                EXPECT_EQ(linesStartingWith(r.err, prefix + " ("), 1u) << r.err;
                EXPECT_EQ(linesContaining(r.err, ") [JSONL line 1]"), 1u) << r.err;
                if (mode.streaming) {
                    EXPECT_TRUE(r.out.empty()) << r.err;
                } else if (mode.existing) {
                    EXPECT_EQ(readBytes(wav), kept) << r.err;
                } else {
                    EXPECT_FALSE(fs::exists(wav)) << r.err;
                }
                EXPECT_EQ(loggedFeeds(r.err, "warmup").size(), 2u) << r.err;
                EXPECT_TRUE(loggedFeeds(r.err, "synthesis").empty()) << r.err;
                continue;
            }

            ASSERT_TRUE(result == "warn" || result == "pass") << result;
            EXPECT_EQ(r.status, 0) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, "piper-plus: "), 0u) << r.err;
            if (mode.streaming) {
                EXPECT_FALSE(r.out.empty()) << r.err;
            } else {
                ASSERT_TRUE(fs::exists(wav)) << r.err;
                EXPECT_GT(fs::file_size(wav), 44u) << r.err;
            }
            const size_t wantWarnings = (result == "warn" && !mode.quiet) ? 1u : 0u;
            // One line about the missing map, the line's own: the load adds no
            // second one (the former "Multilingual model missing
            // language_id_map, defaulting to ja+en"), cli-flag-contract.toml
            // [language_resolution] library_no_map_warning.
            EXPECT_EQ(linesContaining(r.err, "no language_id_map"), wantWarnings) << r.err;
            EXPECT_EQ(linesContaining(r.err, "missing language_id_map"), 0u) << r.err;
            if (!mode.quiet) {
                const auto feeds = loggedFeeds(r.err, "synthesis");
                ASSERT_EQ(feeds.size(), 1u) << r.err;
                EXPECT_EQ(feeds.front().at("lid").at("values"),
                          json::array({c.at("expect").at("lid")}))
                    << r.err;
            }
        }
    }
}
