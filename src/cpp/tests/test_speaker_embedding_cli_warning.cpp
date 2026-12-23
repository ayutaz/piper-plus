// The C++ CLI warns that --speaker-embedding is ignored only for a model that
// has no speaker_embedding input (issue #1422).
//
// A model reads the embedding through a speaker_embedding input, with a
// speaker_embedding_mask (voice cloning with an emb_g fallback) or without
// one (zero-shot). The CLI used to decide the warning from the mask variant
// alone, so test/models/zero-shot-test.onnx, which uses the embedding, was
// told it would be ignored. A model without the input
// (test/models/multilingual-test-medium.onnx) is still warned, once.
//
// main.cpp has its own main(), so the test starts the real piper-plus binary
// (PIPER_PLUS_CLI_PATH) with stdin closed: the model is loaded and the
// warnings are printed, then no line is synthesized.

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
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

CliResult runCli(const std::vector<std::string>& args) {
    std::string command = quote(PIPER_PLUS_CLI_PATH);
    for (const auto& arg : args) {
        command += " " + quote(arg);
    }
#ifdef _WIN32
    command += " < NUL 2>&1";
    command = "\"" + command + "\"";
#else
    command += " < /dev/null 2>&1";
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

}  // namespace
