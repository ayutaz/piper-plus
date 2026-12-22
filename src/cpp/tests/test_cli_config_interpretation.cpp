// The piper-plus CLI side of the config.json rules (Issues #1071 / #1082):
// runs the built binary (PIPER_PLUS_CLI_PATH) on the in-tree zero-shot model
// with a config written per case.
//
//   * scales: a --noise-scale / --length-scale / --noise-w flag wins, even with
//     the fallback value; a flag left out is taken from the config's
//     `inference` section (noise_w, else the legacy noise_scale_w), then
//     0.4 / 1.0 / 0.5. With noise 0 the model is deterministic, so the WAV
//     bytes tell which scales were used.
//   * an unsupported phoneme_type makes the CLI exit non-zero with the code.
//
// Codes and cases come from tests/fixtures/config/config_interpretation_cases.json.

#include <gtest/gtest.h>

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
    std::string wav;     // bytes of the output WAV ("" if not written)
    std::string log;  // what the CLI wrote to stderr
};

CliRun runCli(const json& config, const std::string& stem, const std::string& flags) {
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
    cmd << quoted(kCli) << " --model " << quoted(kModel) << " --config " << quoted(cfgPath)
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
    const auto want = section.at("error_prefix").get<std::string>() +
                      section.at("error_code").get<std::string>();
    auto cfg = baseConfig();
    cfg["phoneme_type"] = "espeak";
    const auto r = runCli(cfg, "espeak", "");
    EXPECT_NE(r.status, 0);
    EXPECT_TRUE(r.wav.empty());
    EXPECT_NE(r.log.find(want), std::string::npos) << r.log;
}
