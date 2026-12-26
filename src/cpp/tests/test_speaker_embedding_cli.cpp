// --speaker-embedding in the C++ CLI (issue #1422), checked by starting the
// real binary.
//
// The file is read once, as a NumPy .npy file (told by its magic) or as raw
// float32 little-endian, like the Rust, Go and C# CLIs. The CLI used to read
// it twice and keep the second read, which took every file as raw: a .npy
// file gave its header bytes as values (224 floats for a 192-float file) and
// the zero-shot model aborted on the dimension. The tests synthesize JSONL
// phoneme_ids with test/models/zero-shot-test.onnx and deterministic scales,
// so the same values give the same WAV bytes whatever the file format, and
// other values give another WAV.
//
// The CLI also warns that --speaker-embedding is ignored only for a model that
// has no speaker_embedding input.
//
// A model reads the embedding through a speaker_embedding input, with a
// speaker_embedding_mask (voice cloning with an emb_g fallback) or without
// one (zero-shot). The CLI used to decide the warning from the mask variant
// alone, so test/models/zero-shot-test.onnx, which uses the embedding, was
// told it would be ignored. A model without the input
// (test/models/multilingual-test-medium.onnx) is still warned, once.
//
// main.cpp has its own main(), so the test starts the real piper-plus binary
// (PIPER_PLUS_CLI_PATH). The warning tests close stdin: the model is loaded
// and the warnings are printed, then no line is synthesized.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

#ifndef PIPER_PLUS_CLI_PATH
#error "PIPER_PLUS_CLI_PATH must point at the piper-plus CLI binary"
#endif
#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

namespace fs = std::filesystem;

const fs::path kModels = fs::path(PIPER_PLUS_SOURCE_DIR) / "test" / "models";
constexpr const char* kIgnored = "will be ignored";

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

// Runs the CLI with stdin read from `stdinPath` (closed when empty).
CliResult runCli(const std::vector<std::string>& args, const fs::path& stdinPath = {}) {
    std::string command = quote(PIPER_PLUS_CLI_PATH);
    for (const auto& arg : args) {
        command += " " + quote(arg);
    }
#ifdef _WIN32
    command +=
        " < " + (stdinPath.empty() ? std::string("NUL") : quote(stdinPath.string())) + " 2>&1";
    command = "\"" + command + "\"";
#else
    command += " < " + (stdinPath.empty() ? std::string("/dev/null") : quote(stdinPath.string())) +
               " 2>&1";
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

size_t countOf(const std::string& haystack, const std::string& needle) {
    size_t count = 0;
    for (size_t pos = haystack.find(needle); pos != std::string::npos;
         pos = haystack.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}

void writeRaw(const fs::path& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
}

// A NumPy .npy file (format version `major`, 1 or 2) of float32 `values`, as
// numpy.save writes it: the header is padded with spaces so that the data
// starts at a multiple of 64 bytes.
void writeNpy(const fs::path& path, const std::vector<float>& values, int major) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                         std::to_string(values.size()) + ",), }";
    const std::size_t prefix = major >= 2 ? 12 : 10;
    while ((prefix + header.size() + 1) % 64 != 0) {
        header += ' ';
    }
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY", 6);
    out.put(static_cast<char>(major));
    out.put(0);
    const auto len = static_cast<std::uint32_t>(header.size());
    out.put(static_cast<char>(len & 0xff));
    out.put(static_cast<char>((len >> 8) & 0xff));
    if (major >= 2) {
        out.put(static_cast<char>((len >> 16) & 0xff));
        out.put(static_cast<char>((len >> 24) & 0xff));
    }
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
}

std::string readBytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<float> ramp(std::size_t n) {
    std::vector<float> values(n);
    for (std::size_t i = 0; i < n; ++i) {
        values[i] = (static_cast<float>(i) - 96.0f) / 200.0f;
    }
    return values;
}

class SpeakerEmbeddingCliWarningTest : public ::testing::Test {
   protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("piper_spk_warn_" +
                std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        fs::create_directories(dir_);
        // 192 float32 (raw little-endian), the CLI's --speaker-embedding format.
        embedding_ = dir_ / "embedding.bin";
        std::ofstream out(embedding_, std::ios::binary);
        const std::vector<float> values(192, 0.05f);
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    CliResult runWithEmbedding(const std::string& model) {
        const fs::path onnx = kModels / (model + ".onnx");
        if (!fs::exists(onnx)) {
            return {-1, ""};
        }
        return runCli({"--model", onnx.string(), "--config", onnx.string() + ".json",
                       "--speaker-embedding", embedding_.string(), "--output_file",
                       (dir_ / "out.wav").string(), "--no-warmup"});
    }

    fs::path dir_;
    fs::path embedding_;
};

// speaker_embedding without a mask: the embedding is used, so no warning.
TEST_F(SpeakerEmbeddingCliWarningTest, ZeroShotModelIsNotWarned) {
    if (!fs::exists(kModels / "zero-shot-test.onnx")) {
        GTEST_SKIP() << "test/models/zero-shot-test.onnx not found";
    }
    const auto result = runWithEmbedding("zero-shot-test");
    EXPECT_EQ(result.status, 0) << result.output;
    EXPECT_NE(result.output.find("Loaded speaker embedding"), std::string::npos) << result.output;
    EXPECT_EQ(countOf(result.output, kIgnored), 0u) << result.output;
}

// No speaker_embedding input: warned that the embedding is ignored, once.
TEST_F(SpeakerEmbeddingCliWarningTest, ModelWithoutTheInputIsWarnedOnce) {
    if (!fs::exists(kModels / "multilingual-test-medium.onnx")) {
        GTEST_SKIP() << "test/models/multilingual-test-medium.onnx not found";
    }
    const auto result = runWithEmbedding("multilingual-test-medium");
    EXPECT_EQ(result.status, 0) << result.output;
    EXPECT_EQ(countOf(result.output, kIgnored), 1u) << result.output;
    EXPECT_NE(result.output.find("speaker_embedding input"), std::string::npos) << result.output;
}

// ---------------------------------------------------------------------------
// The values that reach the model
// ---------------------------------------------------------------------------

class SpeakerEmbeddingCliFileTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!fs::exists(kModels / "zero-shot-test.onnx")) {
            GTEST_SKIP() << "test/models/zero-shot-test.onnx not found";
        }
        dir_ = fs::temp_directory_path() /
               ("piper_spk_file_" +
                std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        fs::create_directories(dir_);
        // One utterance of phoneme ids of the zero-shot test model's map.
        input_ = dir_ / "input.jsonl";
        std::ofstream(input_) << "{\"phoneme_ids\": [1, 0, 10, 0, 57, 0, 14, 0, 10, 0, 2]}\n";
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    // Synthesizes the input with `embedding`; returns the WAV bytes ("" on
    // failure) and keeps the CLI output in `output`.
    std::string synthesize(const fs::path& embedding, std::string& output) {
        const fs::path onnx = kModels / "zero-shot-test.onnx";
        const fs::path wav = dir_ / (embedding.filename().string() + ".wav");
        const auto result =
            runCli({"--model", onnx.string(), "--config", onnx.string() + ".json",
                    "--speaker-embedding", embedding.string(), "--json-input", "--output_file",
                    wav.string(), "--noise-scale", "0", "--noise-w", "0", "--no-warmup"},
                   input_);
        output = result.output;
        EXPECT_EQ(result.status, 0) << result.output;
        EXPECT_EQ(countOf(result.output, "Loaded speaker embedding"), 1u)
            << "the file is read once\n"
            << result.output;
        return fs::exists(wav) ? readBytes(wav) : std::string();
    }

    fs::path dir_;
    fs::path input_;
};

// A .npy file (format 1.0 and 2.0) and a raw file of the same 192 values give
// the model the same embedding.
TEST_F(SpeakerEmbeddingCliFileTest, NpyAndRawGiveTheSameEmbedding) {
    const auto values = ramp(192);
    writeRaw(dir_ / "ramp.bin", values);
    writeNpy(dir_ / "ramp_v1.npy", values, 1);
    writeNpy(dir_ / "ramp_v2.npy", values, 2);

    std::string out;
    const auto raw = synthesize(dir_ / "ramp.bin", out);
    EXPECT_NE(out.find("192 values"), std::string::npos) << out;
    ASSERT_GT(raw.size(), 44u) << "no audio for the raw file\n" << out;
    for (const char* npy : {"ramp_v1.npy", "ramp_v2.npy"}) {
        SCOPED_TRACE(npy);
        const auto got = synthesize(dir_ / npy, out);
        EXPECT_NE(out.find("192 values"), std::string::npos) << out;
        EXPECT_TRUE(got == raw) << "the .npy file gave the model other values\n" << out;
    }
}

// Other values give another voice: the embedding reaches the model.
TEST_F(SpeakerEmbeddingCliFileTest, OtherValuesGiveAnotherVoice) {
    auto values = ramp(192);
    writeRaw(dir_ / "ramp.bin", values);
    std::reverse(values.begin(), values.end());
    writeNpy(dir_ / "reversed.npy", values, 1);

    std::string out;
    const auto a = synthesize(dir_ / "ramp.bin", out);
    const auto b = synthesize(dir_ / "reversed.npy", out);
    ASSERT_GT(a.size(), 44u);
    ASSERT_GT(b.size(), 44u) << out;
    EXPECT_FALSE(a == b);
}

// A file of another length than the voice's speaker_embedding width is an
// error, not padded with zeros or truncated (#1082): a zero-padded embedding
// sounds like a different speaker instead of failing.
TEST_F(SpeakerEmbeddingCliFileTest, ShortNpyIsRejectedAsWrongDim) {
    writeNpy(dir_ / "short.npy", ramp(100), 1);
    const fs::path onnx = kModels / "zero-shot-test.onnx";
    const fs::path wav = dir_ / "short.wav";
    const auto result = runCli({"--model", onnx.string(), "--config", onnx.string() + ".json",
                                "--speaker-embedding", (dir_ / "short.npy").string(),
                                "--json-input", "--output_file", wav.string(), "--no-warmup"},
                               input_);
    EXPECT_NE(result.status, 0) << result.output;
    EXPECT_NE(result.output.find("piper-plus: speaker_embedding: wrong-dim"), std::string::npos)
        << result.output;
    EXPECT_EQ(result.output.find("padding/truncating"), std::string::npos) << result.output;
    EXPECT_FALSE(fs::exists(wav));
}

}  // namespace
