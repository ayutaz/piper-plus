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

CliResult runCli(const std::vector<std::string>& args, const fs::path& stdinPath,
                 const fs::path& stderrPath) {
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
                    const json& extra = json::object()) {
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
        for (const char* a : {"--noise-scale", "0", "--noise-w", "0", "--debug"}) all.push_back(a);
        return runCli(all, input, dir_ / (stem + ".stderr"));
    }

    // Text input (`--text`), the text / SSML / streaming path of main.cpp:
    // an inline phoneme block of the fixture's 1-character phoneme_id_map keys.
    CliResult text(const json& c, const std::string& stem, const std::vector<std::string>& args) {
        const fs::path input = dir_ / (stem + ".empty");
        std::ofstream(input, std::ios::binary) << "";
        std::vector<std::string> all = modelArgs(c);
        for (const char* a : {"--text", "[[ a b c d e f g ]]"}) all.push_back(a);
        if (c.contains("language_id") && !c.at("language_id").is_null()) {
            all.push_back("--language");
            all.push_back(std::to_string(c.at("language_id").get<int>()));
        }
        all.insert(all.end(), args.begin(), args.end());
        for (const char* a : {"--noise-scale", "0", "--noise-w", "0", "--debug"}) all.push_back(a);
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
    ASSERT_EQ(fixture_.at("cases").size(), 12u);
    for (const auto& c : fixture_.at("cases")) {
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
TEST_F(OnnxIoKindsCli, EveryKindThroughTextOutputModes) {
    for (const auto& c : fixture_.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        {
            SCOPED_TRACE(name + " output_file");
            const fs::path wav = dir_ / (name + "-text.wav");
            const auto r = text(c, name + "-text", {"--output_file", wav.string()});
            expectRun(c, "default", r, wav);
        }
        {
            SCOPED_TRACE(name + " output_dir");
            const fs::path outDir = dir_ / (name + "-dir");
            fs::create_directories(outDir);
            const auto r = text(c, name + "-dir", {"--output_dir", outDir.string()});
            expectRun(c, "default", r, outDir / "output.wav");
            if (!expectsAudio(c)) {
                EXPECT_TRUE(fs::is_empty(outDir)) << "--output_dir must stay empty\n" << r.err;
            }
        }
        for (const auto& mode :
             std::vector<std::vector<std::string>>{{"--output_raw"}, {"--streaming"}}) {
            SCOPED_TRACE(name + " " + mode.front());
            const auto r = text(c, name + mode.front(), mode);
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
}

// A failed synthesis does not truncate an existing output file
// ([runtime_feed.cli].leave_output_on_failure).
TEST_F(OnnxIoKindsCli, FailedSynthesisKeepsAnExistingOutputFile) {
    size_t errorCases = 0;
    for (const auto& c : fixture_.at("cases")) {
        if (expectsAudio(c)) continue;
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
// A float32 durations output writes the timing file and logs nothing.
TEST_F(OnnxIoKindsCli, DurationsWarningIsOneLine) {
    const std::string kDurationsPrefix = "piper-plus: durations: ";
    size_t unusable = 0;
    for (const auto& c : fixture_.at("cases")) {
        if (!expectsAudio(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const bool hasDurations = c.at("outputs").contains("durations");
        const bool wrongDtype = c.value("warning", "") == "durations-dtype";
        const bool usable = hasDurations && !wrongDtype;
        for (const std::string mode : {"timing", "timing-existing", "no-timing"}) {
            SCOPED_TRACE(mode);
            const std::string stem = name + "-" + mode;
            const fs::path wav = dir_ / (stem + ".wav");
            const fs::path timing = dir_ / (stem + ".json");
            std::vector<std::string> args = {"--output_file", wav.string()};
            if (mode != "no-timing") args.insert(args.end(), {"--output-timing", timing.string()});
            if (mode == "timing-existing") {
                std::ofstream(timing, std::ios::binary) << "previous timing";
            }
            const auto r = jsonl(c, stem, args);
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
            const bool timingRequested = mode != "no-timing";
            std::string want;  // the expected line's start, "" = no line
            if (wrongDtype) {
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
// model pads / truncates to its width (192 when symbolic), so the run goes on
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
// of 4, an .npy file of another dtype or with fewer values than its shape).
TEST_F(OnnxIoKindsCli, SpeakerEmbeddingFileErrorCodes) {
    const json* c = findCase(fixture_, "zero-shot-multilingual-prosody");
    ASSERT_NE(c, nullptr);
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
        std::string contents;  // written unless empty and the path is missing / a directory
        std::string code;
    };
    const std::vector<Bad> bad = {
        {"missing", dir_ / "does-not-exist.bin", "", "file-not-found"},
        {"directory", directory, "", "unreadable"},
        {"raw-size", dir_ / "five-bytes.bin", "12345", "unreadable"},
        {"npy-dtype", dir_ / "int32.npy", npy("<i4", "192,", 192 * 4), "unreadable"},
        {"npy-truncated", dir_ / "truncated.npy", npy("<f4", "192,", 10 * 4), "unreadable"},
    };
    for (const auto& b : bad) {
        SCOPED_TRACE(b.name);
        if (!b.contents.empty()) std::ofstream(b.path, std::ios::binary) << b.contents;
        const fs::path wav = dir_ / (b.name + ".wav");
        const auto r =
            jsonl(*c, "embfile-" + b.name,
                  {"--output_file", wav.string(), "--speaker-embedding", b.path.string()});
        EXPECT_EQ(r.status, 1) << r.err;
        EXPECT_EQ(linesStartingWith(r.err, kEmbeddingError + b.code), 1u) << r.err;
        EXPECT_EQ(linesStartingWith(r.err, kEmbeddingError), 1u) << "one line only\n" << r.err;
        EXPECT_FALSE(fs::exists(wav)) << r.err;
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
// integer one out-of-range line (exit 1, no file); null means "not given".
TEST_F(OnnxIoKindsCli, JsonlIdsMustBeNonNegativeIntegers) {
    struct Target {
        const char* caseName;
        const char* key;
    };
    for (const auto& target : {Target{"fixture-426-sid-mask", "speaker_id"},
                               Target{"multilingual-prosody", "language_id"}}) {
        const json* c = findCase(fixture_, target.caseName);
        ASSERT_NE(c, nullptr);
        const std::string key = target.key;
        const std::vector<std::pair<json, std::string>> refused = {
            {json("1"), "wrong-dtype"},        {json(1.5), "wrong-dtype"},
            {json(1.0), "wrong-dtype"},        {json(true), "wrong-dtype"},
            {json::array({1}), "wrong-dtype"}, {json(-1), "out-of-range"},
        };
        int i = 0;
        for (const auto& [value, code] : refused) {
            SCOPED_TRACE(key + " = " + value.dump());
            const std::string stem = key + "-" + std::to_string(i++);
            const fs::path wav = dir_ / (stem + ".wav");
            const auto r = jsonl(*c, stem, {"--output_file", wav.string()}, json{{key, value}});
            EXPECT_EQ(r.status, 1) << r.err;
            EXPECT_EQ(linesStartingWith(r.err, "piper-plus: " + key + ": " + code), 1u) << r.err;
            EXPECT_FALSE(fs::exists(wav)) << r.err;
        }
        SCOPED_TRACE(key + " = null");
        const fs::path wav = dir_ / (key + "-null.wav");
        const auto r =
            jsonl(*c, key + "-null", {"--output_file", wav.string()}, json{{key, nullptr}});
        EXPECT_EQ(r.status, 0) << r.err;
        const auto feeds = loggedFeeds(r.err, "synthesis");
        ASSERT_EQ(feeds.size(), 1u) << r.err;
        // null = not given: sid 0 / lid 0.
        EXPECT_EQ(feeds.front().at(key == "speaker_id" ? "sid" : "lid").at("values"),
                  json::array({0}));
    }
}

// lid is the caller's language id whatever the config's num_languages says
// ([runtime_feed].lid): --language N and a JSONL language_id reach the graph
// as given, also when the config has no num_languages (lid-without-language-map,
// lid 1) or a smaller one (num_languages 2, lid 4 on a 6-language graph).
TEST_F(OnnxIoKindsCli, LanguageIdIsNotGatedOnConfigNumLanguages) {
    const json* c = findCase(fixture_, "lid-without-language-map");
    ASSERT_NE(c, nullptr);
    json sixLang = json::parse(readBytes(kRoot / "test/models/multilingual-test-medium.onnx.json"));
    sixLang["num_languages"] = 2;
    const fs::path sixLangConfig = dir_ / "num-languages-2.onnx.json";
    std::ofstream(sixLangConfig, std::ios::binary) << sixLang.dump();
    json sixLangCase = json::object();
    sixLangCase["model"] = (kRoot / "test/models/multilingual-test-medium.onnx").string();
    sixLangCase["config"] = sixLangConfig.string();

    struct Target {
        const json* c;
        int lid;
    };
    for (const auto& t : {Target{c, 1}, Target{&sixLangCase, 4}}) {
        const std::string lid = std::to_string(t.lid);
        for (const bool viaFlag : {true, false}) {
            const std::string stem = "lid-" + lid + (viaFlag ? "-flag" : "-jsonl");
            SCOPED_TRACE(stem);
            const fs::path wav = dir_ / (stem + ".wav");
            std::vector<std::string> args = {"--output_file", wav.string()};
            json extra = json{{"language_id", t.lid}};
            if (viaFlag) {
                args.insert(args.end(), {"--language", lid});
                extra = json{{"language_id", nullptr}};  // not given: --language applies
            }
            const auto r = jsonl(*t.c, stem, args, extra);
            EXPECT_EQ(r.status, 0) << r.err;
            EXPECT_TRUE(fs::exists(wav)) << r.err;
            const auto feeds = loggedFeeds(r.err, "synthesis");
            ASSERT_EQ(feeds.size(), 1u) << r.err;
            EXPECT_EQ(feeds.front().at("lid").at("values"), json::array({t.lid})) << r.err;
        }
    }
}
