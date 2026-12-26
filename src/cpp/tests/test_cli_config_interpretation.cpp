// The piper-plus CLI side of the config.json rules (Issues #1071 / #1082):
// runs the built binary (PIPER_PLUS_CLI_PATH) on the in-tree zero-shot model
// with a config written per case.
//
//   * scales: a --noise-scale / --length-scale / --noise-w flag wins, even with
//     the fallback value; a flag left out is taken from the config's
//     `inference` section (noise_w, else the legacy noise_scale_w), then
//     0.4 / 1.0 / 0.5. With noise 0 the model is deterministic, so the WAV
//     bytes tell which scales were used.
//   * every unsupported phoneme_type (null and a number included) and every
//     speaker_embedding_dim error with an in-tree model (a fraction, a string
//     and a boolean included) makes the CLI exit non-zero with the code.
//
// Codes and cases come from tests/fixtures/config/config_interpretation_cases.json.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "json.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif
#ifndef PIPER_PLUS_CLI_PATH
#error "PIPER_PLUS_CLI_PATH must point at the piper-plus binary"
#endif

const fs::path kSourceDir(PIPER_PLUS_SOURCE_DIR);
const fs::path kCli(PIPER_PLUS_CLI_PATH);
const fs::path kModel = kSourceDir / "test/models/zero-shot-test.onnx";
const fs::path kNoInputModel = kSourceDir / "test/models/multilingual-test-medium.onnx";

json readJson(const fs::path& p) {
    std::ifstream s(p);
    json j;
    s >> j;
    return j;
}

const json& fixture() {
    static const json f =
        readJson(kSourceDir / "tests/fixtures/config/config_interpretation_cases.json");
    return f;
}

fs::path workDir() {
    const auto dir = fs::temp_directory_path() / "piper_plus_cli_config_interpretation";
    fs::create_directories(dir);
    return dir;
}

// Native separators: cmd.exe does not take "C:/..." as the program to run.
std::string quoted(fs::path p) { return "\"" + p.make_preferred().string() + "\""; }

std::string readFile(const fs::path& p) {
    std::ifstream s(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(s), {});
}

struct CliRun {
    int status = -1;
    std::string wav;  // bytes of the output WAV ("" if not written)
    std::string log;  // what the CLI wrote to stderr
};

CliRun runCli(const json& config, const std::string& stem, const std::string& flags,
              const fs::path& model = kModel) {
    const auto dir = workDir();
    const auto cfgPath = dir / (stem + ".onnx.json");
    const auto wavPath = dir / (stem + ".wav");
    const auto errPath = dir / (stem + ".stderr");
    {
        std::ofstream out(cfgPath);
        out << config.dump(2);
    }
    fs::remove(wavPath);
    std::ostringstream cmd;
    cmd << quoted(kCli) << " --model " << quoted(model) << " --config " << quoted(cfgPath)
        << " --no-warmup --text \"a no.\" --output_file " << quoted(wavPath) << " " << flags
        << " 2> " << quoted(errPath);
#ifdef _WIN32
    // cmd.exe strips one pair of outer quotes from the whole line.
    const std::string line = "\"" + cmd.str() + "\"";
#else
    const std::string line = cmd.str();
#endif
    CliRun r;
    r.status = std::system(line.c_str());
    if (fs::exists(wavPath)) r.wav = readFile(wavPath);
    r.log = readFile(errPath);
    return r;
}

// The keys a phoneme_type case writes into config.json next to phoneme_type
// (`config`, e.g. num_languages / language_id_map). None when it has no
// `config`.
void addCaseConfig(const json& c, json& cfg) {
    if (!c.contains("config")) return;
    for (const auto& [key, value] : c.at("config").items()) {
        cfg[key] = value;
    }
}

class CliConfigInterpretation : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!fs::exists(kModel)) GTEST_SKIP() << "test/models/zero-shot-test.onnx not found";
        ASSERT_TRUE(fs::exists(kCli)) << "piper-plus binary not built at " << kCli;
    }
    json baseConfig() const { return readJson(fs::path(kModel.string() + ".json")); }
};

}  // namespace

TEST_F(CliConfigInterpretation, FlagsLeftOutComeFromTheConfigInferenceSection) {
    auto cfg = baseConfig();
    // The legacy key: noise_w is absent, so noise_scale_w (0) must be read.
    cfg["inference"] = {{"noise_scale", 0.0}, {"length_scale", 2.0}, {"noise_scale_w", 0.0}};

    const auto fromConfig = runCli(cfg, "from_config", "");
    ASSERT_EQ(fromConfig.status, 0) << fromConfig.log;
    ASSERT_GT(fromConfig.wav.size(), 44u) << fromConfig.log;
    const auto again = runCli(cfg, "from_config_again", "");
    ASSERT_EQ(again.status, 0) << again.log;
    EXPECT_EQ(fromConfig.wav, again.wav)
        << "noise 0 / noise_w 0 from the config must make the output repeatable";

    const auto sameExplicit =
        runCli(cfg, "same_explicit", "--noise-scale 0 --length-scale 2.0 --noise-w 0");
    ASSERT_EQ(sameExplicit.status, 0) << sameExplicit.log;
    EXPECT_EQ(fromConfig.wav, sameExplicit.wav);

    // explicit_equal_to_fallback_still_wins: --length-scale 1.0 beats the config's 2.0.
    const auto fallbackLength =
        runCli(cfg, "fallback_length", "--noise-scale 0 --length-scale 1.0 --noise-w 0");
    ASSERT_EQ(fallbackLength.status, 0) << fallbackLength.log;
    EXPECT_LT(fallbackLength.wav.size(), fromConfig.wav.size());
}

TEST_F(CliConfigInterpretation, UnsupportedPhonemeTypeStopsTheCli) {
    const auto& section = fixture().at("phoneme_type");
    int checked = 0;
    for (const auto& c : section.at("cases")) {
        if (!c.contains("expected_error")) continue;
        const auto name = c.at("name").get<std::string>();
        const auto want = section.at("error_prefix").get<std::string>() +
                          c.at("expected_error").get<std::string>();
        auto cfg = baseConfig();
        cfg["phoneme_type"] = c.at("value");
        addCaseConfig(c, cfg);
        const auto r = runCli(cfg, "phoneme_type_" + name, "");
        EXPECT_NE(r.status, 0) << name;
        EXPECT_TRUE(r.wav.empty()) << name;
        EXPECT_NE(r.log.find(want), std::string::npos) << name << ": " << r.log;
        ++checked;
    }
    EXPECT_GE(checked, 7);
}

// Every speaker_embedding_dim case whose model is in the tree: a static 192
// axis (zero-shot-test.onnx) and no speaker_embedding input
// (multilingual-test-medium.onnx). The dynamic-axis cases have no in-tree
// model (test_config_interpretation covers them).
TEST_F(CliConfigInterpretation, SpeakerEmbeddingWidthFollowsEveryFixtureCaseWithAnInTreeModel) {
    const auto& section = fixture().at("speaker_embedding_dim");
    const auto key = section.at("config_key").get<std::string>();
    const bool haveNoInputModel = fs::exists(kNoInputModel);
    int checked = 0;
    for (const auto& c : section.at("cases")) {
        const auto name = c.at("name").get<std::string>();
        const auto& g = c.at("graph_dim");
        fs::path model;
        if (g.is_number_integer() && g.get<int64_t>() == 192) {
            model = kModel;
        } else if (g.is_null() && haveNoInputModel) {
            model = kNoInputModel;
        } else {
            continue;
        }
        auto cfg = readJson(fs::path(model.string() + ".json"));
        cfg.erase(key);
        if (!c.at("config_dim").is_null()) cfg[key] = c.at("config_dim");
        ++checked;

        const auto r = runCli(cfg, "dim_" + name, "", model);
        if (c.contains("expected_error")) {
            const auto want = section.at("error_prefix").get<std::string>() +
                              c.at("expected_error").get<std::string>();
            EXPECT_NE(r.status, 0) << name;
            EXPECT_TRUE(r.wav.empty()) << name;
            EXPECT_NE(r.log.find(want), std::string::npos) << name << ": " << r.log;
            continue;
        }
        EXPECT_EQ(r.status, 0) << name << ": " << r.log;
        EXPECT_GT(r.wav.size(), 44u) << name << ": " << r.log;
    }
    // 7 cases have a static 192 axis; 2 more have no input when that model exists.
    EXPECT_GE(checked, haveNoInputModel ? 9 : 7);
}
