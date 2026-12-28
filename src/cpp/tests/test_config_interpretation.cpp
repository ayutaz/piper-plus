// How the C++ runtime reads config.json (Issues #1071 / #1082): the scales
// precedence, phoneme_type and the speaker_embedding width.
//
// Every case comes from the cross-runtime fixture
// tests/fixtures/config/config_interpretation_cases.json (canonical reader:
// the Python runtime, src/python_run/piper_plus/config.py), so the expected
// values are the contract's, not this runtime's output copied back.
//
// The parts are checked twice: through the resolvers in
// config_interpretation.hpp, and through the production entry points that
// use them -- parsePhonemizeConfig / parseSynthesisConfig (what loadVoice
// runs) and loadVoice itself against the in-tree zero-shot model, whose
// speaker_embedding input is a static 192.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../config_interpretation.hpp"
#include "../language_code.hpp"
#include "../piper.hpp"
#include "json.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace piper {
// Defined in piper.cpp, not declared in piper.hpp (as in test_phonemize_config.cpp).
void parsePhonemizeConfig(json& configRoot, PhonemizeConfig& phonemizeConfig);
void parseSynthesisConfig(json& configRoot, SynthesisConfig& synthesisConfig);
void parseModelConfig(json& configRoot, ModelConfig& modelConfig);
}  // namespace piper

namespace {

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

const fs::path kSourceDir(PIPER_PLUS_SOURCE_DIR);

json loadFixture() {
    std::ifstream stream(kSourceDir / "tests/fixtures/config/config_interpretation_cases.json");
    if (!stream.good()) {
        throw std::runtime_error("config_interpretation_cases.json not found");
    }
    json fixture;
    stream >> fixture;
    return fixture;
}

const json& fixture() {
    static const json f = loadFixture();
    return f;
}

constexpr float kTolerance = 1e-6f;

// A config.json with the case's `inference` section (none when it is null).
json configWithInference(const json& c) {
    json cfg = json::object();
    if (!c.at("config_inference").is_null()) {
        cfg["inference"] = c.at("config_inference");
    }
    return cfg;
}

piper::ScaleOverrides overridesOf(const json& c) {
    piper::ScaleOverrides o;
    const auto& e = c.at("explicit");
    if (e.contains("noise_scale")) o.noiseScale = e.at("noise_scale").get<float>();
    if (e.contains("length_scale")) o.lengthScale = e.at("length_scale").get<float>();
    if (e.contains("noise_w")) o.noiseW = e.at("noise_w").get<float>();
    return o;
}

void expectScales(const json& expected, float noiseScale, float lengthScale, float noiseW,
                  const std::string& name) {
    EXPECT_NEAR(noiseScale, expected.at("noise_scale").get<float>(), kTolerance) << name;
    EXPECT_NEAR(lengthScale, expected.at("length_scale").get<float>(), kTolerance) << name;
    EXPECT_NEAR(noiseW, expected.at("noise_w").get<float>(), kTolerance) << name;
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

// What the error of a failed load must contain: "<prefix><code>".
std::string expectedErrorText(const json& section, const std::string& code) {
    return section.at("error_prefix").get<std::string>() + code;
}

}  // namespace

// ===========================================================================
// scales (#1071)
// ===========================================================================

TEST(ConfigScales, FallbackMatchesFixture) {
    const auto& fb = fixture().at("scales").at("fallback");
    EXPECT_FLOAT_EQ(piper::DEFAULT_NOISE_SCALE, fb.at("noise_scale").get<float>());
    EXPECT_FLOAT_EQ(piper::DEFAULT_LENGTH_SCALE, fb.at("length_scale").get<float>());
    EXPECT_FLOAT_EQ(piper::DEFAULT_NOISE_W, fb.at("noise_w").get<float>());
}

TEST(ConfigScales, ResolverFollowsEveryFixtureCase) {
    const auto& cases = fixture().at("scales").at("cases");
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        const auto name = c.at("name").get<std::string>();
        const auto s = piper::resolveInferenceScales(configWithInference(c), overridesOf(c));
        expectScales(c.at("expected"), s.noiseScale, s.lengthScale, s.noiseW, name);
    }
}

// loadVoice fills voice.synthesisConfig with parseSynthesisConfig; with
// nothing explicit that is the value every synthesis uses.
TEST(ConfigScales, ParseSynthesisConfigFollowsConfigOnlyCases) {
    int checked = 0;
    for (const auto& c : fixture().at("scales").at("cases")) {
        if (!c.at("explicit").empty()) continue;
        auto cfg = configWithInference(c);
        piper::SynthesisConfig sc;
        piper::parseSynthesisConfig(cfg, sc);
        expectScales(c.at("expected"), sc.noiseScale, sc.lengthScale, sc.noiseW,
                     c.at("name").get<std::string>());
        ++checked;
    }
    EXPECT_GE(checked, 7);
}

// ===========================================================================
// phoneme_type (#1082)
// ===========================================================================

TEST(ConfigPhonemeType, ParsePhonemizeConfigFollowsEveryFixtureCase) {
    const auto& section = fixture().at("phoneme_type");
    const auto& cases = section.at("cases");
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        const auto name = c.at("name").get<std::string>();
        json cfg = json::object();
        if (c.at("present").get<bool>()) {
            cfg["phoneme_type"] = c.at("value");
        }
        addCaseConfig(c, cfg);
        piper::PhonemizeConfig pc;
        if (c.contains("expected_error")) {
            const auto want = expectedErrorText(section, c.at("expected_error").get<std::string>());
            try {
                piper::parsePhonemizeConfig(cfg, pc);
                ADD_FAILURE() << name << ": no error; want one containing '" << want << "'";
            } catch (const std::exception& e) {
                EXPECT_NE(std::string(e.what()).find(want), std::string::npos)
                    << name << ": error '" << e.what() << "' lacks '" << want << "'";
            }
            continue;
        }
        ASSERT_NO_THROW(piper::parsePhonemizeConfig(cfg, pc)) << name;
        const auto kind = c.at("expected_kind").get<std::string>();
        if (kind == "openjtalk") {
            EXPECT_EQ(pc.phonemeType, piper::OpenJTalkPhonemes) << name;
            EXPECT_FALSE(pc.interspersePad) << name;
        } else {
            ASSERT_EQ(kind, "multilingual") << name;
            EXPECT_EQ(pc.phonemeType, piper::MultilingualPhonemes) << name;
            EXPECT_TRUE(pc.interspersePad) << name;
        }
    }
}

// ===========================================================================
// default_languages (#1442)
// ===========================================================================

// The languages a config without a language_id_map is phonemized over, and
// the language that reads Latin-script text, as loadVoice reads the config
// (parsePhonemizeConfig / parseModelConfig) and the CLI / C API apply a
// language code (resolveTextLanguageCode -> applyLanguageSelection). The
// config's `language` block is read by nothing here: the upstream en_GB /
// en_US cases get the same set as the others. The fixture names European
// Portuguese "pt-PT"; here it is "pt" with SynthesisConfig::europeanPortuguese.
// A case with a code and no latin_language (the code ja) pins no Latin
// language.
TEST(ConfigDefaultLanguages, MultilingualLanguagesFollowEveryFixtureCase) {
    const auto& cases = fixture().at("default_languages").at("cases");
    ASSERT_EQ(cases.size(), 22u);
    for (const auto& c : cases) {
        const auto name = c.at("name").get<std::string>();
        json cfg = json::object();
        addCaseConfig(c, cfg);
        piper::PhonemizeConfig pc;
        piper::ModelConfig mc;
        ASSERT_NO_THROW(piper::parsePhonemizeConfig(cfg, pc)) << name;
        ASSERT_NO_THROW(piper::parseModelConfig(cfg, mc)) << name;
        ASSERT_EQ(pc.phonemeType, piper::MultilingualPhonemes) << name;

        piper::SynthesisConfig sc;
        if (c.contains("language")) {
            const auto selection =
                piper::resolveTextLanguageCode(c.at("language").get<std::string>(), mc);
            EXPECT_FALSE(selection.warning.empty()) << name << ": a model with a map";
            piper::applyLanguageSelection(sc, selection);
        }
        auto got = piper::multilingualLanguages(pc, mc, sc);
        const auto dialect = [&](const std::string& lang) {
            return lang == "pt" && sc.europeanPortuguese ? std::string("pt-PT") : lang;
        };
        for (auto& lang : got.languages) lang = dialect(lang);
        std::sort(got.languages.begin(), got.languages.end());
        EXPECT_EQ(got.languages, c.at("expected_languages").get<std::vector<std::string>>())
            << name;
        if (c.contains("latin_language") || !c.contains("language")) {
            EXPECT_EQ(dialect(got.latin), c.value("latin_language", std::string("en"))) << name;
        }
    }
}

// ===========================================================================
// speaker_embedding width (#1082)
// ===========================================================================

TEST(ConfigSpeakerEmbeddingDim, ResolverFollowsEveryFixtureCase) {
    const auto& section = fixture().at("speaker_embedding_dim");
    const auto key = section.at("config_key").get<std::string>();
    const auto& cases = section.at("cases");
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        const auto name = c.at("name").get<std::string>();
        json cfg = json::object();
        if (!c.at("config_dim").is_null()) cfg[key] = c.at("config_dim");

        // A dynamic axis reaches the runtime as -1 (ORT's symbolic dim) or 0.
        std::vector<std::optional<int64_t>> graphs;
        const auto& g = c.at("graph_dim");
        if (g.is_null()) {
            graphs.push_back(std::nullopt);
        } else if (g.is_string()) {
            ASSERT_EQ(g.get<std::string>(), "dynamic") << name;
            graphs.push_back(int64_t{-1});
            graphs.push_back(int64_t{0});
        } else {
            graphs.push_back(g.get<int64_t>());
        }

        for (const auto& graph : graphs) {
            if (c.contains("expected_error")) {
                const auto want =
                    expectedErrorText(section, c.at("expected_error").get<std::string>());
                try {
                    (void)piper::resolveSpeakerEmbeddingDim(graph, cfg);
                    ADD_FAILURE() << name << ": no error; want '" << want << "'";
                } catch (const std::exception& e) {
                    EXPECT_NE(std::string(e.what()).find(want), std::string::npos)
                        << name << ": error '" << e.what() << "' lacks '" << want << "'";
                }
                continue;
            }
            const auto got = piper::resolveSpeakerEmbeddingDim(graph, cfg);
            if (c.at("expected").is_null()) {
                EXPECT_FALSE(got.has_value()) << name;
            } else {
                ASSERT_TRUE(got.has_value()) << name;
                EXPECT_EQ(*got, c.at("expected").get<int64_t>()) << name;
            }
        }
    }
}

// ===========================================================================
// value types (B-7, docs/spec/inference-input-contract.toml
// [config_file.wrong_dtype])
// ===========================================================================
//
// The cases of the cross-runtime fixture (rule D-B7 of
// tests/fixtures/onnx_io_kinds/invalid_input_cases.json) run through the CLI
// (test_cli_input_rejection.cpp) and piper_plus_create
// (test_onnx_io_kinds.cpp). These are the parts the fixture has no case for:
// inference.phoneme_silence, which C++ alone reads (known difference
// cpp-phoneme-silence), the map-key escaping of the keypath, and the upper
// bound of audio.hop_size.

namespace {

std::string dtypeError(const json& config) {
    try {
        piper::checkConfigDtypes(config);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST(ConfigDtypes, PhonemeSilenceIsAnObjectOfNumbers) {
    const std::string prefix = "piper-plus: config: wrong-dtype (";
    const std::vector<std::pair<json, std::string>> errors = {
        {json("x"), "inference.phoneme_silence is string, expected object)"},
        {json::array(), "inference.phoneme_silence is array, expected object)"},
        {json{{"a", "0.5"}}, "inference.phoneme_silence[\"a\"] is string, expected number)"},
        {json{{"a", true}}, "inference.phoneme_silence[\"a\"] is boolean, expected number)"},
        {json{{"a", nullptr}}, "inference.phoneme_silence[\"a\"] is null, expected number)"},
        {json{{"a", json::array()}}, "inference.phoneme_silence[\"a\"] is array, expected number)"},
    };
    for (const auto& [silence, want] : errors) {
        const json config = {{"inference", {{"phoneme_silence", silence}}}};
        EXPECT_EQ(dtypeError(config), prefix + want) << silence.dump();
    }
    for (const json& silence : {json(nullptr), json::object(), json{{"a", 0.25}, {"b", 1}}}) {
        const json config = {{"inference", {{"phoneme_silence", silence}}}};
        EXPECT_EQ(dtypeError(config), "") << silence.dump();
    }
}

// A map key is written as a JSON string: only '"', '\\' and U+0000..U+001F
// escaped (lower-case \u00xx), every other character as is.
TEST(ConfigDtypes, MapKeyIsAJsonStringInTheKeypath) {
    const json config = {{"language_id_map", {{"a\"b\\c\n\t\x01\x1f\xc3\xa9/\x7f", "0"}}}};
    EXPECT_EQ(dtypeError(config),
              "piper-plus: config: wrong-dtype (language_id_map[\"a\\\"b\\\\c\\n\\t\\u0001\\u001f"
              "\xc3\xa9/\x7f\"] is string, expected integer)");
}

// hop_size has no lower bound (0 and below fall back to 256) but the same
// upper bound as every integer.
TEST(ConfigDtypes, HopSizeIsAtMostInt32Max) {
    EXPECT_EQ(dtypeError(json::parse(R"({"audio": {"hop_size": -5}})")), "");
    EXPECT_EQ(dtypeError(json::parse(R"({"audio": {"hop_size": 2147483647}})")), "");
    EXPECT_EQ(dtypeError(json::parse(R"({"audio": {"hop_size": 2147483648}})")),
              "piper-plus: config: out-of-range (audio.hop_size is 2147483648, expected at "
              "most 2147483647)");
    EXPECT_EQ(dtypeError(json::parse(R"({"num_symbols": 18446744073709551615})")),
              "piper-plus: config: out-of-range (num_symbols is 18446744073709551615, "
              "expected 0 to 2147483647)");
}

// A sample_rate of null is the absent key: the 22050 default, not nlohmann's
// type_error.
TEST(ConfigDtypes, NullSampleRateIsTheDefault) {
    for (const char* text : {R"({"audio": {"sample_rate": null}})", R"({"audio": null})"}) {
        json config = json::parse(text);
        EXPECT_EQ(dtypeError(config), "") << text;
        piper::SynthesisConfig synthesisConfig;
        ASSERT_NO_THROW(piper::parseSynthesisConfig(config, synthesisConfig)) << text;
        EXPECT_EQ(synthesisConfig.sampleRate, 22050) << text;
    }
}

// resolveInferenceScales() on a config that did not go through loadVoice
// gives the same wrong-dtype line for a scale.
TEST(ConfigDtypes, ScaleResolverGivesTheWrongDtypeLine) {
    try {
        piper::resolveInferenceScales(json::parse(R"({"inference": {"noise_w": true}})"));
        ADD_FAILURE() << "no error";
    } catch (const std::runtime_error& e) {
        EXPECT_EQ(std::string(e.what()),
                  "piper-plus: config: wrong-dtype (inference.noise_w is boolean, expected "
                  "number)");
    }
}

// ===========================================================================
// Production entry: loadVoice against the in-tree models
// ===========================================================================

namespace {

const fs::path kZeroShotModel = kSourceDir / "test/models/zero-shot-test.onnx";
const fs::path kMultilingualModel = kSourceDir / "test/models/multilingual-test-medium.onnx";

json readJson(const fs::path& p) {
    std::ifstream s(p);
    json j;
    s >> j;
    return j;
}

// Writes `config` next to nothing else: the model path stays the in-tree one.
fs::path writeTempConfig(const json& config, const std::string& stem) {
    const auto dir = fs::temp_directory_path() / "piper_plus_config_interpretation";
    fs::create_directories(dir);
    const auto path = dir / (stem + ".onnx.json");
    std::ofstream out(path);
    out << config.dump(2);
    return path;
}

void loadWith(const fs::path& model, const json& config, const std::string& stem,
              piper::Voice& voice) {
    piper::PiperConfig pc;
    std::optional<piper::SpeakerId> speakerId;
    const auto cfgPath = writeTempConfig(config, stem);
    piper::loadVoice(pc, model.string(), cfgPath.string(), voice, speakerId, "cpu", 0, 1);
}

std::string loadError(const fs::path& model, const json& config, const std::string& stem) {
    piper::Voice voice;
    try {
        loadWith(model, config, stem, voice);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

class ConfigLoadVoice : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!fs::exists(kZeroShotModel)) {
            GTEST_SKIP() << "test/models/zero-shot-test.onnx not found";
        }
    }
    static void TearDownTestSuite() { voices().clear(); }
    json zeroShotConfig() const { return readJson(fs::path(kZeroShotModel.string() + ".json")); }

    // A voice that loaded, shared by every test that loads the same model
    // with the same config. A load reads the CMU and pinyin dictionaries
    // (about 7 s each in a Windows Debug build), so loading each combination
    // once keeps the suite inside ctest's timeout; a different config still
    // gets its own load. A load that throws is not kept.
    static piper::Voice& loadShared(const fs::path& model, const json& config,
                                    const std::string& stem) {
        auto& cache = voices();
        const auto key = model.string() + "\n" + config.dump();
        auto it = cache.find(key);
        if (it == cache.end()) {
            auto voice = std::make_unique<piper::Voice>();
            loadWith(model, config, stem, *voice);
            it = cache.emplace(key, std::move(voice)).first;
        }
        return *it->second;
    }

   private:
    static std::map<std::string, std::unique_ptr<piper::Voice>>& voices() {
        static std::map<std::string, std::unique_ptr<piper::Voice>> cache;
        return cache;
    }
};

}  // namespace

// zs-v1's config has inference {0.667, 1.0, 0.8}; with nothing explicit the
// voice synthesizes with those, not 0.4 / 0.5.
TEST_F(ConfigLoadVoice, ScalesComeFromTheConfigInferenceSection) {
    for (const auto& c : fixture().at("scales").at("cases")) {
        if (!c.at("explicit").empty()) continue;
        auto cfg = zeroShotConfig();
        cfg.erase("inference");
        if (!c.at("config_inference").is_null()) cfg["inference"] = c.at("config_inference");
        piper::Voice* voice = nullptr;
        ASSERT_NO_THROW(voice = &loadShared(kZeroShotModel, cfg, "scales"));
        expectScales(c.at("expected"), voice->synthesisConfig.noiseScale,
                     voice->synthesisConfig.lengthScale, voice->synthesisConfig.noiseW,
                     c.at("name").get<std::string>());
    }
}

// loadVoice() refuses a wrong inference.phoneme_silence before the model
// loads, with the config path after the line (known difference
// cpp-phoneme-silence).
TEST_F(ConfigLoadVoice, WrongPhonemeSilenceFailsTheLoad) {
    auto cfg = zeroShotConfig();
    cfg["inference"]["phoneme_silence"] = {{"a", "0.5"}};
    const auto path = writeTempConfig(cfg, "phoneme_silence");
    piper::PiperConfig pc;
    piper::Voice voice;
    std::optional<piper::SpeakerId> speakerId;
    try {
        piper::loadVoice(pc, kZeroShotModel.string(), path.string(), voice, speakerId, "cpu", 0, 1);
        ADD_FAILURE() << "no error";
    } catch (const std::exception& e) {
        EXPECT_EQ(std::string(e.what()),
                  "piper-plus: config: wrong-dtype (inference.phoneme_silence[\"a\"] is string, "
                  "expected number) [" +
                      path.string() + "]");
    }
}

TEST_F(ConfigLoadVoice, UnsupportedPhonemeTypeFailsTheLoad) {
    const auto& section = fixture().at("phoneme_type");
    for (const auto& c : section.at("cases")) {
        if (!c.contains("expected_error")) continue;
        auto cfg = zeroShotConfig();
        cfg["phoneme_type"] = c.at("value");
        addCaseConfig(c, cfg);
        const auto err = loadError(kZeroShotModel, cfg, "phoneme_type");
        const auto want = expectedErrorText(section, c.at("expected_error").get<std::string>());
        EXPECT_NE(err.find(want), std::string::npos)
            << c.at("name").get<std::string>() << ": load error was '" << err << "'";
    }
}

// A phoneme_type case with `config` keys (openjtalk with num_languages 2 and a
// language_id_map): phoneme_type alone chooses the phonemizer and the ID
// layout, as in the Python runtime. loadVoice still reads num_languages (the
// model's lid input defaults to 0), but phonemizeText must not split the text
// by language or detect one, and the IDs carry no PAD.
//
// "[[ a ]]" needs no OpenJTalk dictionary, so the layout is checked exactly.
// "[[ a ]] hello" has a Latin word the multilingual path would detect as
// English; the openjtalk path hands it to the Japanese phonemizer and detects
// nothing.
TEST_F(ConfigLoadVoice, PhonemeTypeAloneChoosesThePhonemizerAndTheIdLayout) {
    int checked = 0;
    for (const auto& c : fixture().at("phoneme_type").at("cases")) {
        if (c.contains("expected_error") || !c.contains("config")) continue;
        const auto name = c.at("name").get<std::string>();
        auto cfg = zeroShotConfig();
        if (c.at("present").get<bool>()) {
            cfg["phoneme_type"] = c.at("value");
        } else {
            cfg.erase("phoneme_type");
        }
        addCaseConfig(c, cfg);
        piper::Voice* voice = nullptr;
        ASSERT_NO_THROW(voice = &loadShared(kZeroShotModel, cfg, "phoneme_type_" + name)) << name;
        ++checked;

        const bool openjtalk = c.at("expected_kind").get<std::string>() == "openjtalk";
        const auto& pc = voice->phonemizeConfig;
        EXPECT_EQ(pc.phonemeType,
                  openjtalk ? piper::OpenJTalkPhonemes : piper::MultilingualPhonemes)
            << name;
        EXPECT_EQ(pc.interspersePad, !openjtalk) << name;

        // The case's language keys reached the voice, so the num_languages
        // branch of loadVoice ran (it defaults the lid input to 0).
        const auto& caseConfig = c.at("config");
        const int numLanguages = caseConfig.value("num_languages", 1);
        EXPECT_EQ(voice->modelConfig.numLanguages, numLanguages) << name;
        if (numLanguages > 1) {
            ASSERT_TRUE(voice->synthesisConfig.languageId.has_value()) << name;
            EXPECT_EQ(*voice->synthesisConfig.languageId, 0) << name;
        }
        if (caseConfig.contains("language_id_map")) {
            ASSERT_TRUE(voice->modelConfig.languageIdMap.has_value()) << name;
            EXPECT_EQ(voice->modelConfig.languageIdMap->size(),
                      caseConfig.at("language_id_map").size())
                << name;
        }

        const auto idOf = [&](piper::Phoneme p) {
            const auto it = pc.phonemeIdMap.find(p);
            EXPECT_NE(it, pc.phonemeIdMap.end())
                << name << ": no id for U+" << std::hex << static_cast<uint32_t>(p);
            return it == pc.phonemeIdMap.end() ? piper::PhonemeId{-1} : it->second.front();
        };
        // The IDs textToAudio sends for a sentence of phonemizeText.
        const auto idsOf = [&](const piper::PhonemizeResult& r, std::size_t i) {
            auto idConfig = piper::phonemeIdConfigFor(pc, r.eos.at(i));
            std::vector<piper::PhonemeId> ids;
            std::map<piper::Phoneme, std::size_t> missing;
            piper::phonemes_to_ids(r.phonemes.at(i), idConfig, ids, missing);
            return ids;
        };

        piper::PhonemizeResult inlineOnly;
        piper::phonemizeText(*voice, "[[ a ]]", inlineOnly);
        ASSERT_EQ(inlineOnly.phonemes.size(), 1u) << name;
        std::vector<piper::PhonemeId> want;
        if (openjtalk) {
            // openjtalk frames the phonemes itself, with no PAD.
            EXPECT_EQ(inlineOnly.phonemes[0], (std::vector<piper::Phoneme>{U'^', U'a', U'$'}))
                << name;
            want = {idOf(U'^'), idOf(U'a'), idOf(U'$')};
        } else {
            EXPECT_EQ(inlineOnly.phonemes[0], (std::vector<piper::Phoneme>{U'a'})) << name;
            want = {idOf(U'^'), pc.idPad, idOf(U'a'), pc.idPad, idOf(U'$')};
        }
        EXPECT_EQ(idsOf(inlineOnly, 0), want) << name;

        piper::PhonemizeResult mixed;
        piper::phonemizeText(*voice, "[[ a ]] hello", mixed);
        ASSERT_EQ(mixed.phonemes.size(), 1u) << name;
        if (openjtalk) {
            EXPECT_FALSE(mixed.detectedLanguageId.has_value())
                << name << ": openjtalk detected language id "
                << mixed.detectedLanguageId.value_or(-1);
            ASSERT_FALSE(mixed.phonemes[0].empty()) << name;
            EXPECT_EQ(mixed.phonemes[0].front(), U'^') << name;
            // The Japanese phonemizer reads "hello" (or drops it without an
            // OpenJTalk dictionary); the English G2P would write its schwa.
            EXPECT_EQ(std::count(mixed.phonemes[0].begin(), mixed.phonemes[0].end(), U'\u0259'), 0)
                << name << ": the English G2P read the Latin word";
            const auto ids = idsOf(mixed, 0);
            ASSERT_GE(ids.size(), 3u) << name;
            EXPECT_EQ(ids.front(), idOf(U'^')) << name;
            EXPECT_EQ(ids[1], idOf(U'a')) << name << ": a PAD after BOS";
            EXPECT_EQ(std::count(ids.begin(), ids.end(), pc.idPad), 0) << name << ": PAD in IDs";
        } else if (caseConfig.contains("language_id_map") &&
                   caseConfig.at("language_id_map").contains("en")) {
            ASSERT_TRUE(mixed.detectedLanguageId.has_value()) << name;
            EXPECT_EQ(*mixed.detectedLanguageId,
                      caseConfig.at("language_id_map").at("en").get<int64_t>())
                << name;
        }
    }
    EXPECT_GE(checked, 1) << "no phoneme_type case with config keys";
}

TEST_F(ConfigLoadVoice, SpeakerEmbeddingWidthComesFromTheModelInput) {
    piper::Voice* voice = nullptr;
    ASSERT_NO_THROW(voice = &loadShared(kZeroShotModel, zeroShotConfig(), "dim_graph"));
    EXPECT_EQ(voice->session.speakerEmbeddingDim, 192);

    auto cfg = zeroShotConfig();
    cfg["speaker_embedding_dim"] = 192;
    piper::Voice* same = nullptr;
    ASSERT_NO_THROW(same = &loadShared(kZeroShotModel, cfg, "dim_same"));
    EXPECT_EQ(same->session.speakerEmbeddingDim, 192);
}

// Every fixture case whose model is in the tree goes through loadVoice: a
// static 192 axis (zero-shot-test.onnx) and no speaker_embedding input
// (multilingual-test-medium.onnx). The dynamic-axis cases have no in-tree
// model; the resolver test above covers them with -1 and 0.
TEST_F(ConfigLoadVoice, SpeakerEmbeddingWidthFollowsEveryFixtureCaseWithAnInTreeModel) {
    const auto& section = fixture().at("speaker_embedding_dim");
    const auto key = section.at("config_key").get<std::string>();
    const bool haveNoInputModel = fs::exists(kMultilingualModel);
    int checked = 0;
    for (const auto& c : section.at("cases")) {
        const auto name = c.at("name").get<std::string>();
        const auto& g = c.at("graph_dim");
        fs::path model;
        if (g.is_number_integer() && g.get<int64_t>() == 192) {
            model = kZeroShotModel;
        } else if (g.is_null() && haveNoInputModel) {
            model = kMultilingualModel;
        } else {
            continue;
        }
        auto cfg = readJson(fs::path(model.string() + ".json"));
        cfg.erase(key);
        if (!c.at("config_dim").is_null()) cfg[key] = c.at("config_dim");
        ++checked;

        if (c.contains("expected_error")) {
            const auto want = expectedErrorText(section, c.at("expected_error").get<std::string>());
            const auto err = loadError(model, cfg, "dim_" + name);
            EXPECT_NE(err.find(want), std::string::npos)
                << name << ": load error was '" << err << "', want '" << want << "'";
            continue;
        }
        piper::Voice* voice = nullptr;
        ASSERT_NO_THROW(voice = &loadShared(model, cfg, "dim_" + name)) << name;
        const int64_t want = c.at("expected").is_null() ? 0 : c.at("expected").get<int64_t>();
        EXPECT_EQ(voice->session.speakerEmbeddingDim, want) << name;
    }
    // 7 cases have a static 192 axis; 2 more have no input when that model exists.
    EXPECT_GE(checked, haveNoInputModel ? 9 : 7);
}

// The resolved width is the one the caller's embedding is checked against.
TEST_F(ConfigLoadVoice, EmbeddingOfAnotherWidthIsRejected) {
    piper::Voice* shared = nullptr;
    ASSERT_NO_THROW(shared = &loadShared(kZeroShotModel, zeroShotConfig(), "wrong_dim"));
    piper::Voice& voice = *shared;
    // The voice is shared: give back the synthesis settings this test changes.
    const auto savedSynthesisConfig = voice.synthesisConfig;
    struct Restore {
        piper::Voice& voice;
        const piper::SynthesisConfig& saved;
        ~Restore() { voice.synthesisConfig = saved; }
    } restore{voice, savedSynthesisConfig};
    piper::PiperConfig pc;
    piper::initialize(pc);
    const std::vector<piper::Phoneme> phonemes = {U'a', U'n', U'o'};

    voice.synthesisConfig.speakerEmbedding = std::vector<float>(256, 0.01f);
    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    try {
        piper::phonemesToAudio(pc, voice, phonemes, audio, result);
        ADD_FAILURE() << "a 256-wide embedding was accepted by a 192-wide model";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("piper-plus: speaker_embedding: wrong-dim"),
                  std::string::npos)
            << e.what();
    }

    voice.synthesisConfig.speakerEmbedding = std::vector<float>(192, 0.01f);
    audio.clear();
    ASSERT_NO_THROW(piper::phonemesToAudio(pc, voice, phonemes, audio, result));
    EXPECT_FALSE(audio.empty());

    // No embedding: the zero vector fed in its place has the resolved width.
    voice.synthesisConfig.speakerEmbedding.reset();
    audio.clear();
    ASSERT_NO_THROW(piper::phonemesToAudio(pc, voice, phonemes, audio, result));
    EXPECT_FALSE(audio.empty());
    piper::terminate(pc);
}

// warmupModel feeds the zero-shot input a vector of the resolved width.
TEST_F(ConfigLoadVoice, WarmupUsesTheResolvedWidth) {
    piper::Voice* voice = nullptr;
    ASSERT_NO_THROW(voice = &loadShared(kZeroShotModel, zeroShotConfig(), "warmup"));
    EXPECT_EQ(piper::warmupModel(voice->session, 1), 1);
}
