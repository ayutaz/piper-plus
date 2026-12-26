// The C++ CLI against every model kind of tests/fixtures/onnx_io_kinds
// (docs/spec/onnx-io-signature.toml [runtime_feed]), by starting the real
// binary: JSONL phoneme_ids with the warmup on, so both the warmup feed and
// the synthesis feed go through main.cpp the way a user runs it.
//
//   - expect = "audio": exit 0 and a WAV with samples.
//   - expect = "error" (FP16 audio output): exit != 0 and a line starting
//     with "piper-plus: output: wrong-dtype", no WAV.
//
// The JSONL "speaker_embedding" follows the --speaker-embedding rule: a model
// with speaker_embedding_mask needs the width its graph declares (256 for the
// v1.12 voice-cloning kind) and a wrong width is an error; it used to be
// resized to 192 and then dropped for the zero fallback (mask 0) silently.

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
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
const std::string kWrongDtype = "piper-plus: output: wrong-dtype";
const std::string kEmbMismatch = "piper-plus: speaker_embedding: dimension-mismatch";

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

struct CliResult {
    int status;
    std::string output;  // stdout and stderr together
};

CliResult runCli(const std::vector<std::string>& args, const fs::path& stdinPath) {
    std::string command = quote(PIPER_PLUS_CLI_PATH);
    for (const auto& arg : args) {
        command += " " + quote(arg);
    }
    command += " < " + quote(stdinPath.string()) + " 2>&1";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    CliResult result{0, ""};
    FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        ADD_FAILURE() << "popen failed for: " << command;
        result.status = -1;
        return result;
    }
    char buffer[4096];
    size_t n;
    while ((n = fread(buffer, 1, sizeof(buffer), pipe)) > 0) {
        result.output.append(buffer, n);
    }
    result.status = pclose(pipe);
    return result;
}

bool hasLineStartingWith(const std::string& output, const std::string& prefix) {
    std::istringstream in(output);
    std::string line;
    while (std::getline(in, line)) {
        if (line.compare(0, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

std::string readBytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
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

class OnnxIoKindsCli : public ::testing::Test {
   protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("piper_onnx_io_kinds_" +
                std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        fs::create_directories(dir_);
        fixture_ = loadCases();
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    // One JSONL line of the fixture's phoneme ids (plus `extra` fields) for
    // case `c`, synthesized to `wav` at deterministic scales, warmup on.
    CliResult synthesize(const json& c, const fs::path& wav, const json& extra = json::object()) {
        return synthesizeWith(c, wav.stem().string(), {"--output_file", wav.string()}, extra);
    }

    // The same JSONL line with the output flags `outputArgs` (e.g.
    // --output_raw, --streaming); `stem` names the input file.
    CliResult synthesizeWith(const json& c, const std::string& stem,
                             const std::vector<std::string>& outputArgs,
                             const json& extra = json::object()) {
        json line = extra;
        line["phoneme_ids"] = fixture_.at("phoneme_ids");
        if (c.contains("language_id") && !c.at("language_id").is_null()) {
            line["language_id"] = c.at("language_id");
        }
        const fs::path input = dir_ / (stem + ".jsonl");
        std::ofstream(input) << line.dump() << "\n";
        std::vector<std::string> args = {
            "--model", (kRoot / c.at("model").get<std::string>()).string(), "--config",
            (kRoot / c.at("config").get<std::string>()).string(), "--json-input"};
        args.insert(args.end(), outputArgs.begin(), outputArgs.end());
        for (const char* scale : {"--noise-scale", "0", "--noise-w", "0"}) args.push_back(scale);
        return runCli(args, input);
    }

    fs::path dir_;
    json fixture_;
};

}  // namespace

TEST_F(OnnxIoKindsCli, EveryKindThroughJsonlPhonemeIds) {
    ASSERT_FALSE(fixture_.at("cases").empty());
    for (const auto& c : fixture_.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const fs::path wav = dir_ / (name + ".wav");
        const auto result = synthesize(c, wav);
        if (c.at("expect").get<std::string>() == "audio") {
            EXPECT_EQ(result.status, 0) << result.output;
            EXPECT_NE(result.output.find("Warmup completed (2 runs"), std::string::npos)
                << result.output;
            ASSERT_TRUE(fs::exists(wav)) << result.output;
            EXPECT_GT(fs::file_size(wav), 44u) << result.output;
        } else {
            EXPECT_NE(result.status, 0) << result.output;
            EXPECT_TRUE(hasLineStartingWith(result.output, kWrongDtype)) << result.output;
        }
    }
}

// v1.12 voice cloning (256 + mask): an embedding of the graph width reaches
// the model with mask 1 and changes the voice.
TEST_F(OnnxIoKindsCli, JsonlEmbeddingOfGraphWidthIsUsedByMaskModel) {
    const json* c = findCase(fixture_, "v1.12-voice-cloning-multilingual-prosody");
    ASSERT_NE(c, nullptr);
    const int64_t dim = c->at("speaker_embedding_dim").get<int64_t>();
    std::vector<float> emb(static_cast<size_t>(dim));
    for (size_t i = 0; i < emb.size(); ++i) emb[i] = (i % 2 == 0 ? 0.0625f : -0.0625f);

    const fs::path plainWav = dir_ / "plain.wav";
    const auto plain = synthesize(*c, plainWav);
    ASSERT_EQ(plain.status, 0) << plain.output;
    const fs::path embWav = dir_ / "emb.wav";
    const auto withEmb = synthesize(*c, embWav, json{{"speaker_embedding", emb}});
    ASSERT_EQ(withEmb.status, 0) << withEmb.output;
    // A bool, so a failure does not print both WAV files byte by byte.
    const bool differs = readBytes(plainWav) != readBytes(embWav);
    EXPECT_TRUE(differs) << "a 256-wide embedding must be fed with mask 1\n" << withEmb.output;
}

// v1.12 voice cloning (256 + mask): a 192-wide embedding is an error, not a
// silent zero fallback.
TEST_F(OnnxIoKindsCli, JsonlEmbeddingOfWrongWidthIsRejectedByMaskModel) {
    const json* c = findCase(fixture_, "v1.12-voice-cloning-multilingual-prosody");
    ASSERT_NE(c, nullptr);
    const fs::path wav = dir_ / "wrong.wav";
    const auto result =
        synthesize(*c, wav, json{{"speaker_embedding", std::vector<float>(192, 0.05f)}});
    EXPECT_NE(result.status, 0) << result.output;
    EXPECT_TRUE(hasLineStartingWith(result.output, kEmbMismatch)) << result.output;
}

// --output_raw and --streaming hand the audio to an output thread; a
// wrong-dtype error from the synthesis used to unwind past that joinable
// thread, so std::terminate aborted the CLI (exit 134) without the error
// line. Both now end like --output_file: the line and EXIT_FAILURE.
TEST_F(OnnxIoKindsCli, WrongDtypeEndsRawAndStreamingOutputWithTheErrorLine) {
    size_t errorCases = 0;
    for (const auto& c : fixture_.at("cases")) {
        if (c.at("expect").get<std::string>() != "error") continue;
        ++errorCases;
        const std::string name = c.at("name").get<std::string>();
        const std::vector<std::pair<std::string, std::vector<std::string>>> modes = {
            {"raw", {"--output_raw"}},
            {"streaming", {"--output_raw", "--streaming"}},
            {"streaming-only", {"--streaming"}},
        };
        for (const auto& [mode, outputArgs] : modes) {
            SCOPED_TRACE(name + " " + mode);
            const auto result = synthesizeWith(c, name + "-" + mode, outputArgs);
            EXPECT_TRUE(hasLineStartingWith(result.output, kWrongDtype)) << result.output;
#ifdef _WIN32
            EXPECT_EQ(result.status, 1) << result.output;
#else
            ASSERT_TRUE(WIFEXITED(result.status)) << "status " << result.status << "\n"
                                                  << result.output;
            EXPECT_EQ(WEXITSTATUS(result.status), 1) << result.output;
#endif
        }
    }
    EXPECT_GT(errorCases, 0u);
}
