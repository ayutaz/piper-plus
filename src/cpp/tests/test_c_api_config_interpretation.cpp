// The C API side of the config.json rules (Issues #1071 / #1082), driven
// through piper_plus_create / piper_plus_synthesize / the streaming entry
// points with the in-tree zero-shot model.
//
//   * scales: a value the caller sets in PiperPlusSynthOptions wins, even
//     when it equals the fallback; a value left as piper_plus_default_options()
//     returns it (or as 0 for length_scale in a zero-initialised struct) is
//     taken from the config's `inference` section, then 0.4 / 1.0 / 0.5.
//     Seen through the audio: with noise 0 the model is deterministic, so
//     "from the config" must give exactly the samples of the same values
//     passed explicitly, and length_scale changes the length.
//   * phoneme_type / speaker_embedding_dim errors fail piper_plus_create with
//     PIPER_PLUS_ERR_CONFIG and a message carrying the contract's code: every
//     phoneme_type case (null and a number included), and every
//     speaker_embedding_dim case with an in-tree model (a fraction, a string
//     and a boolean included).
//
// Expected values and codes come from
// tests/fixtures/config/config_interpretation_cases.json.

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"
#include "piper_plus.h"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

const fs::path kSourceDir(PIPER_PLUS_SOURCE_DIR);
const fs::path kModel = kSourceDir / "test/models/zero-shot-test.onnx";
const fs::path kNoInputModel = kSourceDir / "test/models/multilingual-test-medium.onnx";
const char* kText = "a no.";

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

fs::path writeTempConfig(const json& config, const std::string& stem) {
    const auto dir = fs::temp_directory_path() / "piper_plus_c_api_config_interpretation";
    fs::create_directories(dir);
    const auto path = dir / (stem + ".onnx.json");
    std::ofstream out(path);
    out << config.dump(2);
    return path;
}

struct CreateResult {
    PiperPlusStatus status = PIPER_PLUS_ERR;
    PiperPlusEngine* engine = nullptr;
    std::string error;
};

CreateResult create(const json& config, const std::string& stem,
                    const fs::path& modelPath = kModel) {
    const auto cfgPath = writeTempConfig(config, stem);
    const std::string model = modelPath.string();
    const std::string cfg = cfgPath.string();
    PiperPlusConfig c;
    std::memset(&c, 0, sizeof(c));
    c.model_path = model.c_str();
    c.config_path = cfg.c_str();
    c.provider = "cpu";
    c.num_threads = 1;
    CreateResult r;
    r.status = piper_plus_create(&c, &r.engine);
    if (const char* e = piper_plus_get_last_error()) r.error = e;
    return r;
}

std::vector<float> synthesize(PiperPlusEngine* engine, const PiperPlusSynthOptions* opts) {
    float* samples = nullptr;
    int32_t n = 0, rate = 0;
    const auto rc = piper_plus_synthesize(engine, kText, opts, &samples, &n, &rate);
    EXPECT_EQ(rc, PIPER_PLUS_OK) << piper_plus_get_last_error();
    std::vector<float> out;
    if (samples && n > 0) out.assign(samples, samples + n);
    piper_plus_free_audio(samples);
    return out;
}

std::vector<float> synthesizeIterator(PiperPlusEngine* engine, const PiperPlusSynthOptions* opts) {
    std::vector<float> out;
    EXPECT_EQ(piper_plus_synth_start(engine, kText, opts), PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    for (;;) {
        PiperPlusAudioChunk chunk;
        std::memset(&chunk, 0, sizeof(chunk));
        const auto rc = piper_plus_synth_next(engine, &chunk);
        if (rc == PIPER_PLUS_OK || rc == PIPER_PLUS_DONE) {
            if (chunk.samples && chunk.num_samples > 0) {
                out.insert(out.end(), chunk.samples, chunk.samples + chunk.num_samples);
            }
        }
        if (rc != PIPER_PLUS_OK || chunk.is_last) break;
    }
    return out;
}

void appendChunk(const float* samples, int32_t n, int32_t /*rate*/, void* user) {
    auto* out = static_cast<std::vector<float>*>(user);
    if (samples && n > 0) out->insert(out->end(), samples, samples + n);
}

std::vector<float> synthesizeCallback(PiperPlusEngine* engine, const PiperPlusSynthOptions* opts) {
    std::vector<float> out;
    EXPECT_EQ(piper_plus_synthesize_streaming(engine, kText, opts, appendChunk, &out),
              PIPER_PLUS_OK)
        << piper_plus_get_last_error();
    return out;
}

PiperPlusSynthOptions explicitScales(float noiseScale, float lengthScale, float noiseW) {
    PiperPlusSynthOptions o = piper_plus_default_options();
    o.noise_scale = noiseScale;
    o.length_scale = lengthScale;
    o.noise_w = noiseW;
    return o;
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

class CApiConfigInterpretation : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!fs::exists(kModel)) GTEST_SKIP() << "test/models/zero-shot-test.onnx not found";
    }
    json baseConfig() const { return readJson(fs::path(kModel.string() + ".json")); }
};

}  // namespace

// Noise 0 makes the model deterministic, so the samples tell which scales were
// used. The config asks for length_scale 2.0 (and the legacy noise_scale_w key).
TEST_F(CApiConfigInterpretation, UnsetScalesComeFromTheConfigInferenceSection) {
    auto cfg = baseConfig();
    cfg["inference"] = {{"noise_scale", 0.0}, {"length_scale", 2.0}, {"noise_scale_w", 0.0}};
    auto r = create(cfg, "scales");
    ASSERT_EQ(r.status, PIPER_PLUS_OK) << r.error;

    const auto defaults = piper_plus_default_options();
    const auto fromConfig = synthesize(r.engine, &defaults);
    ASSERT_FALSE(fromConfig.empty());
    const auto again = synthesize(r.engine, &defaults);
    EXPECT_EQ(fromConfig, again) << "noise 0 from the config must make the output repeatable";

    const auto sameExplicit = explicitScales(0.0f, 2.0f, 0.0f);
    EXPECT_EQ(fromConfig, synthesize(r.engine, &sameExplicit));

    // NULL options are the defaults.
    EXPECT_EQ(fromConfig, synthesize(r.engine, nullptr));

    // A zero-initialised struct: length_scale 0 is "not set", noise 0 is set.
    PiperPlusSynthOptions zeroed;
    std::memset(&zeroed, 0, sizeof(zeroed));
    zeroed.language_id = -1;
    zeroed.sentence_silence_sec = defaults.sentence_silence_sec;  // not a scale
    EXPECT_EQ(fromConfig, synthesize(r.engine, &zeroed));

    // The fallback value given explicitly still beats the config
    // (explicit_equal_to_fallback_still_wins).
    const auto fallbackLength = explicitScales(0.0f, 1.0f, 0.0f);
    const auto shorter = synthesize(r.engine, &fallbackLength);
    ASSERT_FALSE(shorter.empty());
    EXPECT_LT(shorter.size(), fromConfig.size());

    piper_plus_free(r.engine);
}

TEST_F(CApiConfigInterpretation, StreamingEntryPointsResolveTheSameWay) {
    auto cfg = baseConfig();
    cfg["inference"] = {{"noise_scale", 0.0}, {"length_scale", 2.0}, {"noise_w", 0.0}};
    auto r = create(cfg, "streaming");
    ASSERT_EQ(r.status, PIPER_PLUS_OK) << r.error;

    const auto defaults = piper_plus_default_options();
    const auto sameExplicit = explicitScales(0.0f, 2.0f, 0.0f);
    const auto fallbackLength = explicitScales(0.0f, 1.0f, 0.0f);

    const auto iterDefault = synthesizeIterator(r.engine, &defaults);
    ASSERT_FALSE(iterDefault.empty());
    EXPECT_EQ(iterDefault, synthesizeIterator(r.engine, &sameExplicit));
    EXPECT_LT(synthesizeIterator(r.engine, &fallbackLength).size(), iterDefault.size());

    const auto cbDefault = synthesizeCallback(r.engine, &defaults);
    ASSERT_FALSE(cbDefault.empty());
    EXPECT_EQ(cbDefault, synthesizeCallback(r.engine, &sameExplicit));
    EXPECT_LT(synthesizeCallback(r.engine, &fallbackLength).size(), cbDefault.size());

    piper_plus_free(r.engine);
}

TEST_F(CApiConfigInterpretation, UnsupportedPhonemeTypeFailsCreate) {
    const auto& section = fixture().at("phoneme_type");
    for (const auto& c : section.at("cases")) {
        if (!c.contains("expected_error")) continue;
        auto cfg = baseConfig();
        cfg["phoneme_type"] = c.at("value");
        addCaseConfig(c, cfg);
        auto r = create(cfg, "phoneme_type");
        const auto name = c.at("name").get<std::string>();
        EXPECT_EQ(r.status, PIPER_PLUS_ERR_CONFIG) << name << ": " << r.error;
        EXPECT_EQ(r.engine, nullptr) << name;
        const auto want = section.at("error_prefix").get<std::string>() +
                          c.at("expected_error").get<std::string>();
        EXPECT_NE(r.error.find(want), std::string::npos) << name << ": " << r.error;
        if (r.engine) piper_plus_free(r.engine);
    }
}

// A phoneme_type case with `config` keys (openjtalk with num_languages 2 and a
// language_id_map) phonemizes through piper_plus_phonemize as phoneme_type
// says, whatever the language keys: openjtalk frames the phonemes itself
// ('^' first) and detects no language, so the Latin word of "[[ a ]] hello"
// does not make the result English. The multilingual path would start with
// the block's 'a' and report "en".
TEST_F(CApiConfigInterpretation, PhonemeTypeWithLanguageKeysPhonemizesAsPhonemeTypeSays) {
    int checked = 0;
    for (const auto& c : fixture().at("phoneme_type").at("cases")) {
        if (c.contains("expected_error") || !c.contains("config")) continue;
        const auto name = c.at("name").get<std::string>();
        auto cfg = baseConfig();
        if (c.at("present").get<bool>()) {
            cfg["phoneme_type"] = c.at("value");
        } else {
            cfg.erase("phoneme_type");
        }
        addCaseConfig(c, cfg);
        auto r = create(cfg, "phoneme_type_" + name);
        ASSERT_EQ(r.status, PIPER_PLUS_OK) << name << ": " << r.error;
        ++checked;

        const bool openjtalk = c.at("expected_kind").get<std::string>() == "openjtalk";
        const auto numLanguages = c.at("config").value("num_languages", 1);
        EXPECT_EQ(piper_plus_num_languages(r.engine), numLanguages) << name;

        PiperPlusPhonemeResult result;
        std::memset(&result, 0, sizeof(result));
        ASSERT_EQ(piper_plus_phonemize(r.engine, "[[ a ]] hello", nullptr, &result), PIPER_PLUS_OK)
            << name << ": " << piper_plus_get_last_error();
        ASSERT_NE(result.phonemes, nullptr) << name;
        ASSERT_NE(result.language, nullptr) << name;
        const std::string phonemes = result.phonemes;
        const std::string language = result.language;
        if (openjtalk) {
            EXPECT_EQ(phonemes.rfind("^ a", 0), 0u) << name << ": phonemes '" << phonemes << "'";
            EXPECT_NE(language, "en") << name << ": openjtalk detected a language";
            // The Japanese phonemizer reads "hello" (or drops it without an
            // OpenJTalk dictionary); the English G2P would write its schwa
            // (U+0259, "\xC9\x99" in UTF-8).
            EXPECT_EQ(phonemes.find("\xC9\x99"), std::string::npos)
                << name << ": the English G2P read the Latin word: '" << phonemes << "'";
        } else {
            EXPECT_EQ(phonemes.rfind("a", 0), 0u) << name << ": phonemes '" << phonemes << "'";
        }
        piper_plus_free(r.engine);
    }
    EXPECT_GE(checked, 1) << "no phoneme_type case with config keys";
}

// Every fixture case whose model is in the tree goes through
// piper_plus_create: a static 192 axis (zero-shot-test.onnx) and no
// speaker_embedding input (multilingual-test-medium.onnx). A width the case
// expects is the one a caller's embedding must have. The dynamic-axis cases
// have no in-tree model (test_config_interpretation covers them).
TEST_F(CApiConfigInterpretation, SpeakerEmbeddingWidthFollowsEveryFixtureCaseWithAnInTreeModel) {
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

        auto r = create(cfg, "dim_" + name, model);
        if (c.contains("expected_error")) {
            const auto want = section.at("error_prefix").get<std::string>() +
                              c.at("expected_error").get<std::string>();
            EXPECT_EQ(r.status, PIPER_PLUS_ERR_CONFIG) << name << ": " << r.error;
            EXPECT_EQ(r.engine, nullptr) << name;
            EXPECT_NE(r.error.find(want), std::string::npos) << name << ": " << r.error;
            if (r.engine) piper_plus_free(r.engine);
            continue;
        }
        ASSERT_EQ(r.status, PIPER_PLUS_OK) << name << ": " << r.error;
        if (!c.at("expected").is_null()) {
            std::vector<float> emb(c.at("expected").get<size_t>(), 0.01f);
            auto opts = piper_plus_default_options();
            opts.speaker_embedding = emb.data();
            opts.speaker_embedding_dim = static_cast<int32_t>(emb.size());
            EXPECT_FALSE(synthesize(r.engine, &opts).empty()) << name;
        }
        piper_plus_free(r.engine);
    }
    // 7 cases have a static 192 axis; 2 more have no input when that model exists.
    EXPECT_GE(checked, haveNoInputModel ? 9 : 7);
}

TEST_F(CApiConfigInterpretation, EmbeddingOfAnotherWidthIsRejected) {
    auto r = create(baseConfig(), "wrong_dim");
    ASSERT_EQ(r.status, PIPER_PLUS_OK) << r.error;

    std::vector<float> emb(256, 0.01f);
    auto opts = piper_plus_default_options();
    opts.speaker_embedding = emb.data();
    opts.speaker_embedding_dim = static_cast<int32_t>(emb.size());
    float* samples = nullptr;
    int32_t n = 0, rate = 0;
    const auto rc = piper_plus_synthesize(r.engine, kText, &opts, &samples, &n, &rate);
    EXPECT_NE(rc, PIPER_PLUS_OK);
    const char* err = piper_plus_get_last_error();
    ASSERT_NE(err, nullptr);
    EXPECT_NE(std::string(err).find("piper-plus: speaker_embedding: wrong-dim"), std::string::npos)
        << err;
    piper_plus_free_audio(samples);

    std::vector<float> ok(192, 0.01f);
    opts.speaker_embedding = ok.data();
    opts.speaker_embedding_dim = static_cast<int32_t>(ok.size());
    EXPECT_FALSE(synthesize(r.engine, &opts).empty());

    piper_plus_free(r.engine);
}

// ===========================================================================
// default_languages (#1442)
// ===========================================================================

namespace {

// The case's config: the zero-shot model's config without the keys that
// decide the languages, then the case's own keys (`config`), as the fixture's
// "minimal config" (no phoneme_type key unless the case lists one).
json defaultLanguagesConfig(const json& base, const json& c) {
    json cfg = base;
    for (const char* key : {"phoneme_type", "language", "language_id_map", "num_languages"}) {
        cfg.erase(key);
    }
    addCaseConfig(c, cfg);
    return cfg;
}

// piper_plus_phonemize's space-separated phonemes as tokens.
std::vector<std::string> tokensOf(const char* phonemes) {
    std::vector<std::string> out;
    std::string cur;
    for (const char* p = phonemes; p && *p; ++p) {
        if (*p == ' ') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur += *p;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// The phonemes of `text` through piper_plus_phonemize (language NULL when "").
std::vector<std::string> phonemizeTokens(PiperPlusEngine* engine, const std::string& text,
                                         const std::string& language, const std::string& name) {
    PiperPlusPhonemeResult result;
    std::memset(&result, 0, sizeof(result));
    const auto rc = piper_plus_phonemize(engine, text.c_str(),
                                         language.empty() ? nullptr : language.c_str(), &result);
    EXPECT_EQ(rc, PIPER_PLUS_OK) << name << ": " << piper_plus_get_last_error();
    if (rc != PIPER_PLUS_OK) return {};
    return tokensOf(result.phonemes);
}

std::string joined(const std::vector<std::string>& tokens) {
    std::string out;
    for (const auto& t : tokens) out += (out.empty() ? "" : " ") + t;
    return out;
}

}  // namespace

// The text of default_languages.latin_texts a case reads, and whether it must
// be read as that entry's phonemes:
//   * latin_language has an entry: that entry, read as its phonemes;
//   * else the case's code has one (bilingual: es / pt-PT / sv): that entry,
//     not read as its phonemes;
//   * else (en, ja, no code): none.
struct LatinCheck {
    std::string key;  // "" when the case reads none
    bool pinned = false;
};

LatinCheck latinCheck(const json& section, const json& c) {
    const auto& texts = section.at("latin_texts");
    const auto latin = c.value("latin_language", std::string());
    if (!latin.empty() && texts.contains(latin)) return {latin, true};
    const auto code = c.value("language", std::string());
    if (!code.empty() && texts.contains(code)) return {code, false};
    return {};
}

// A config without a language_id_map given a language code reads Latin-script
// text with that code's rules (es, fr, pt / pt-BR, pt-PT European, sv) when it
// is "multilingual" (phoneme_type absent included); "bilingual" reads it as
// English. Through the code of piper_plus_phonemize and through
// piper_plus_set_language, each case's latin_texts entry is its phonemes
// (latinCheck). A case without a code does not read swedish_text with the
// Swedish rules.
//
// Each case is its own test (CApiDefaultLanguages/<case>), so the ctest shards
// of this binary split the cases: every case creates an engine, which loads the
// CMU and pinyin dictionaries (about 4 s on the Windows Debug job), and the
// cases in one test took the binary past its 300 s TIMEOUT.
class CApiDefaultLanguages : public CApiConfigInterpretation,
                             public ::testing::WithParamInterface<std::string> {
   protected:
    static const json& section() { return fixture().at("default_languages"); }
    static const json& caseNamed(const std::string& name) {
        for (const auto& c : section().at("cases")) {
            if (c.at("name").get<std::string>() == name) return c;
        }
        throw std::runtime_error("no default_languages case named " + name);
    }
};

namespace {

std::vector<std::string> defaultLanguageCaseNames() {
    std::vector<std::string> names;
    for (const auto& c : fixture().at("default_languages").at("cases")) {
        names.push_back(c.at("name").get<std::string>());
    }
    return names;
}

std::string testNameOf(const ::testing::TestParamInfo<std::string>& info) {
    std::string out;
    for (const char ch : info.param) {
        out += std::isalnum(static_cast<unsigned char>(ch)) ? ch : '_';
    }
    return out;
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(Cases, CApiDefaultLanguages,
                         ::testing::ValuesIn(defaultLanguageCaseNames()), testNameOf);

// Which cases the Latin test pins: sv x3, es x2, fr x2, pt / pt-BR, pt-PT;
// bilingual es / pt-PT / sv and the 6 cases without a code are read but not
// pinned; en / ja are not read.
TEST_F(CApiConfigInterpretation, LatinTextCasesAreCounted) {
    const auto& section = fixture().at("default_languages");
    int pinnedCases = 0;
    int unpinnedCases = 0;
    for (const auto& c : section.at("cases")) {
        const auto check = latinCheck(section, c);
        if (check.key.empty() && !c.value("language", std::string()).empty()) continue;
        (check.pinned ? pinnedCases : unpinnedCases)++;
    }
    EXPECT_EQ(pinnedCases, 10);
    EXPECT_EQ(unpinnedCases, 9);
}

TEST_P(CApiDefaultLanguages, LatinTextIsReadWithTheRulesOfTheCode) {
    const std::string sj = "\xC9\xA7";  // U+0267, the Swedish sj-sound
    const auto& c = caseNamed(GetParam());
    {
        const auto name = c.at("name").get<std::string>();
        const auto language = c.value("language", std::string());
        const auto check = latinCheck(section(), c);
        if (check.key.empty() && !language.empty()) return;  // en / ja: not pinned (counted above)
        const auto& entry = check.key.empty() ? section().at("swedish_text")
                                              : section().at("latin_texts").at(check.key);
        const auto text = entry.at("text").get<std::string>();
        const auto phonemes = entry.at("phonemes").get<std::vector<std::string>>();

        auto r = create(defaultLanguagesConfig(baseConfig(), c), "default_languages_" + name);
        ASSERT_EQ(r.status, PIPER_PLUS_OK) << name << ": " << r.error;
        std::vector<std::vector<std::string>> reads;
        reads.push_back(phonemizeTokens(r.engine, text, language, name + " (phonemize code)"));
        if (!language.empty()) {
            ASSERT_EQ(piper_plus_set_language(r.engine, language.c_str()), PIPER_PLUS_OK)
                << name << ": " << piper_plus_get_last_error();
            reads.push_back(phonemizeTokens(r.engine, text, "", name + " (set_language)"));
        }
        for (const auto& got : reads) {
            if (check.pinned) {
                EXPECT_EQ(got, phonemes)
                    << name << ": '" << text << "' read as '" << joined(got) << "', want the "
                    << check.key << " '" << joined(phonemes) << "'";
            } else {
                EXPECT_NE(got, phonemes)
                    << name << ": '" << text << "' read with the rules of '" << language << "'";
                if (check.key.empty() || check.key == "sv") {
                    EXPECT_EQ(std::find(got.begin(), got.end(), sj), got.end())
                        << name << ": '" << text << "' read with the Swedish rules: '"
                        << joined(got) << "'";
                }
            }
        }
        piper_plus_free(r.engine);
    }
}

// The language set of every case is expected_languages: the engine without a
// map reads each probe text as an engine whose language_id_map holds exactly
// those languages (given the case's code when the map has it). A set of ja/en
// (the old fallback) reads the Chinese and the accented Latin words otherwise.
TEST_P(CApiDefaultLanguages, LanguagesWithoutAMapAreTheFixtureSet) {
    const std::vector<std::string> probes = {
        "\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF",  // こんにちは
        "\xE4\xBD\xA0\xE5\xA5\xBD",                                      // 你好
        "hello world",
        "se\xC3\xB1or",        // señor
        "a\xC3\xA7\xC3\xA3o",  // ação
        "gar\xC3\xA7on",       // garçon
        "sjuk och hej",
        section().at("swedish_text").at("text").get<std::string>(),
    };
    {
        const auto& c = caseNamed(GetParam());
        const auto name = c.at("name").get<std::string>();
        const auto expected = c.at("expected_languages").get<std::vector<std::string>>();
        const auto language = c.value("language", std::string());

        auto noMap = create(defaultLanguagesConfig(baseConfig(), c), "languages_nomap_" + name);
        ASSERT_EQ(noMap.status, PIPER_PLUS_OK) << name << ": " << noMap.error;

        json mapCfg = defaultLanguagesConfig(baseConfig(), c);
        // The fixture's "pt-PT" is the map's "pt" (the code pt-PT picks the
        // dialect); pt-BR / pt-PT are looked up as "pt".
        const auto key = [](const std::string& code) {
            return code.rfind("pt-", 0) == 0 ? std::string("pt") : code;
        };
        json idMap = json::object();
        for (std::size_t i = 0; i < expected.size(); ++i) idMap[key(expected[i])] = i;
        mapCfg["language_id_map"] = idMap;
        mapCfg["num_languages"] = expected.size();
        auto withMap = create(mapCfg, "languages_map_" + name);
        ASSERT_EQ(withMap.status, PIPER_PLUS_OK) << name << ": " << withMap.error;
        const bool mapHasCode = !language.empty() && idMap.contains(key(language));

        for (const auto& probe : probes) {
            const auto got = phonemizeTokens(noMap.engine, probe, language, name);
            const auto want =
                phonemizeTokens(withMap.engine, probe, mapHasCode ? language : "", name + " (map)");
            EXPECT_EQ(got, want) << name << ": '" << probe << "' read as '" << joined(got)
                                 << "', the languages of the fixture read '" << joined(want) << "'";
        }
        piper_plus_free(noMap.engine);
        piper_plus_free(withMap.engine);
    }
}
