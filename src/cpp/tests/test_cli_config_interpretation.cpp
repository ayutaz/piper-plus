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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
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

// `stdinText`: the text is written to a file and read from stdin instead of
// --text, as UTF-8 bytes (std::system hands a Windows command line over in
// the ANSI code page, which would garble a non-ASCII --text).
CliRun runCli(const json& config, const std::string& stem, const std::string& flags,
              const fs::path& model = kModel, const std::string& text = "a no.",
              bool stdinText = false) {
    const auto dir = workDir();
    const auto cfgPath = dir / (stem + ".onnx.json");
    const auto wavPath = dir / (stem + ".wav");
    const auto errPath = dir / (stem + ".stderr");
    const auto textPath = dir / (stem + ".txt");
    {
        std::ofstream out(cfgPath);
        out << config.dump(2);
    }
    if (stdinText) {
        std::ofstream out(textPath, std::ios::binary);
        out << text << "\n";
    }
    fs::remove(wavPath);
    std::ostringstream cmd;
    cmd << quoted(kCli) << " --model " << quoted(model) << " --config " << quoted(cfgPath)
        << " --no-warmup";
    if (stdinText) {
        cmd << " < " << quoted(textPath);
    } else {
        cmd << " --text \"" << text << "\"";
    }
    cmd << " --output_file " << quoted(wavPath) << " " << flags << " 2> " << quoted(errPath);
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

// ===========================================================================
// default_languages (#1442)
// ===========================================================================

namespace {

std::string utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return out;
}

// The name the timing output gives a phoneme: a PUA codepoint is named by its
// pua.json token (docs/spec/phoneme-timing-contract.toml
// [reverse_map.pua_handling]), any other phoneme by itself.
std::string timingName(const std::string& phoneme) {
    static const std::map<std::string, std::string> names = [] {
        std::map<std::string, std::string> m;
        const auto pua = readJson(kSourceDir / "src/python/g2p/piper_plus_g2p/data/pua.json");
        for (const auto& e : pua.at("entries")) {
            const auto cp = std::stoul(e.at("codepoint").get<std::string>(), nullptr, 16);
            m[utf8(static_cast<uint32_t>(cp))] = e.at("token").get<std::string>();
        }
        return m;
    }();
    const auto it = names.find(phoneme);
    return it == names.end() ? phoneme : it->second;
}

}  // namespace

// A config without a language_id_map given --language reads Latin-script text
// with that code's rules (es, fr, pt / pt-BR, pt-PT European, sv) when it is
// "multilingual" (phoneme_type absent included); "bilingual" reads it as
// English. The text of default_languages.latin_texts a case reads:
//   * latin_language has an entry: that entry, and the phonemes of the timing
//     output are its phonemes;
//   * else the code has one (bilingual: es / pt-PT / sv): that entry, and the
//     phonemes are not its phonemes;
//   * else, without --language: swedish_text, not read with the Swedish rules.
// The en / ja codes pin nothing. The text goes in on stdin (garçon is not
// ASCII). The timing names a PUA token by its pua.json
// token. The config's `language` block (en_GB / en_US) is not read and does
// not stop the run. The zero-shot model's phoneme_id_map gets ids for the
// entry's tokens: a phoneme the map lacks is not fed to the model and so not
// in the timing.
TEST_F(CliConfigInterpretation, LatinTextIsReadWithTheRulesOfTheLanguageFlag) {
    const auto& section = fixture().at("default_languages");
    const auto& texts = section.at("latin_texts");
    const std::string sj = "\xC9\xA7";  // U+0267, the Swedish sj-sound
    int pinnedCases = 0;
    int unpinnedCases = 0;
    for (const auto& c : section.at("cases")) {
        const auto name = c.at("name").get<std::string>();
        const auto language = c.value("language", std::string());
        const auto latin = c.value("latin_language", std::string());
        std::string key;
        bool pinned = false;
        if (!latin.empty() && texts.contains(latin)) {
            key = latin;
            pinned = true;
        } else if (!language.empty() && texts.contains(language)) {
            key = language;
        } else if (!language.empty()) {
            continue;  // en / ja: not pinned
        }
        const auto& entry = key.empty() ? section.at("swedish_text") : texts.at(key);
        const auto text = entry.at("text").get<std::string>();
        const auto phonemes = entry.at("phonemes").get<std::vector<std::string>>();
        std::vector<std::string> names;
        for (const auto& token : phonemes) names.push_back(timingName(token));
        (pinned ? pinnedCases : unpinnedCases)++;

        auto cfg = baseConfig();
        for (const char* k : {"phoneme_type", "language", "language_id_map", "num_languages"}) {
            cfg.erase(k);
        }
        addCaseConfig(c, cfg);
        // An id of its own for each token (the timing names a phoneme by its
        // id), below the model's num_symbols 128.
        int nextId = 100;
        for (const auto& token : phonemes) {
            if (!cfg["phoneme_id_map"].contains(token)) cfg["phoneme_id_map"][token] = {nextId++};
        }

        const auto timingPath = workDir() / ("default_languages_" + name + ".json");
        fs::remove(timingPath);
        std::string flags = "--output-timing " + quoted(timingPath) + " --timing-format json";
        if (!language.empty()) flags += " --language " + language;
        const auto r = runCli(cfg, "default_languages_" + name, flags, kModel, text, true);
        ASSERT_EQ(r.status, 0) << name << ": " << r.log;
        ASSERT_TRUE(fs::exists(timingPath)) << name << ": no timing written\n" << r.log;

        const auto timing = readJson(timingPath);
        std::vector<std::string> got;
        for (const auto& p : timing.at("phonemes")) {
            got.push_back(p.at("phoneme").get<std::string>());
        }
        std::string gotText;
        for (const auto& t : got) gotText += (gotText.empty() ? "" : " ") + t;
        if (pinned) {
            EXPECT_EQ(got, names) << name << ": '" << text << "' read as '" << gotText
                                  << "', want the " << key;
        } else {
            EXPECT_NE(got, names) << name << ": '" << text << "' read with the rules of '"
                                  << language << "': '" << gotText << "'";
            if (key.empty() || key == "sv") {
                EXPECT_EQ(std::find(got.begin(), got.end(), sj), got.end())
                    << name << ": '" << text << "' read with the Swedish rules: '" << gotText
                    << "'";
            }
        }
    }
    // sv x3, es x2, fr x2, pt / pt-BR, pt-PT; bilingual es / pt-PT / sv and
    // the 6 cases without a code.
    EXPECT_EQ(pinnedCases, 10);
    EXPECT_EQ(unpinnedCases, 9);
}
