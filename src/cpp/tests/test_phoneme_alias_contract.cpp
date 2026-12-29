/**
 * test_phoneme_alias_contract.cpp — phoneme aliases (docs/spec/phoneme-alias-contract.toml)
 * through the C API, the voice loader and the piper-plus CLI.
 *
 * A model trained with phoneme aliases has extra phoneme_id_map keys (the
 * word-boundary space, `, . ! ; : —`, pt `ã`, es `ʝ`, fr `ɥ`) that point at the
 * ids of a key the table already had, and lists them in phoneme_id_aliases
 * ({alias key: canonical key}). The config these tests load is the in-tree
 * test/models/multilingual-test-medium.onnx.json with its phoneme_id_map and
 * num_symbols replaced by the fixture's (the zs-v1 table with the aliases,
 * 173 ids like the test model) and the fixture's phoneme_id_aliases added.
 *
 *   * token_cases: tokens -> ids with the voice loadVoice() reads (the loader
 *     of the CLI and of piper_plus_create), encoded as phonemesToAudio (the
 *     CLI's --raw-phonemes) does.
 *   * text_cases: piper_plus_synthesize with the case's language; the ids
 *     the runtime hands to the model are read from the debug line of the
 *     synthesis unit ("Converted N phoneme(s) to M phoneme id(s): ...").
 *   * reverse_map_collisions: the names piper_plus_get_phoneme_timing gives
 *     those ids (PAD, id 0, never gets a timing entry, so the voice's
 *     reverse map is also checked directly for every collision).
 *   * [config] invalid: a phoneme_id_aliases that is not an object of string
 *     -> string, names a key phoneme_id_map lacks, gives an alias other ids
 *     than its canonical key, or names a canonical key that is itself an
 *     alias (an alias pointing at itself, a chain) fails piper_plus_create
 *     (PIPER_PLUS_ERR_CONFIG)
 *     and the CLI with "piper-plus: config: phoneme_id_aliases: ".
 *   * phoneme_silence_aliases: `--phoneme-silence <alias key> SECONDS` stops
 *     the CLI before synthesis with
 *     "piper-plus: phoneme-silence: '<key>' is an alias of '<canonical>' in
 *     this model". The C API has no phoneme silence option.
 *
 * Expected values come from tests/fixtures/phoneme_aliases/cases.json, which
 * scripts/build_phoneme_alias_fixture.py writes from the training side.
 */

#include <gtest/gtest.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "json.hpp"
#include "piper.hpp"
#include "piper_plus.h"
#include "timing_helpers.hpp"
#include "utf8.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;
using Ids = std::vector<int64_t>;

namespace {

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif
#ifndef PIPER_PLUS_CLI_PATH
#error "PIPER_PLUS_CLI_PATH must point at the piper-plus binary"
#endif

const fs::path kSourceDir(PIPER_PLUS_SOURCE_DIR);
const fs::path kCli(PIPER_PLUS_CLI_PATH);
const fs::path kModel = kSourceDir / "test/models/multilingual-test-medium.onnx";

const char* const kConfigError = "piper-plus: config: phoneme_id_aliases: ";

json readJson(const fs::path& p) {
    std::ifstream s(p, std::ios::binary);
    json j;
    s >> j;
    return j;
}

std::string readFile(const fs::path& p) {
    std::ifstream s(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(s), {});
}

const json& fixture() {
    static const json f = readJson(kSourceDir / "tests/fixtures/phoneme_aliases/cases.json");
    return f;
}

fs::path workDir() {
    const auto dir = fs::temp_directory_path() / "piper_plus_phoneme_alias_contract";
    fs::create_directories(dir);
    return dir;
}

// The test model's config with the fixture's table and aliases.
json aliasConfig() {
    json config = readJson(fs::path(kModel.string() + ".json"));
    config["phoneme_id_map"] = fixture().at("phoneme_id_map");
    config["num_symbols"] = fixture().at("num_symbols");
    config["phoneme_id_aliases"] = fixture().at("phoneme_id_aliases");
    return config;
}

fs::path writeConfig(const json& config, const std::string& stem) {
    const auto path = workDir() / (stem + ".onnx.json");
    std::ofstream out(path, std::ios::binary);
    out << config.dump(2);
    return path;
}

std::vector<char32_t> codepoints(const std::string& s) {
    std::vector<char32_t> out;
    auto it = s.begin();
    while (it != s.end()) {
        out.push_back(static_cast<char32_t>(utf8::next(it, s.end())));
    }
    return out;
}

// ---------------------------------------------------------------------------
// The ids each synthesis unit hands to the model, read from its debug line
// (as test_phoneme_ids_layout.cpp does).
// ---------------------------------------------------------------------------

class UnitIdsCapture {
   public:
    UnitIdsCapture() {
        auto logger = spdlog::default_logger();
        previousLevel_ = logger->level();
        for (auto& sink : logger->sinks()) {
            otherSinks_.emplace_back(sink, sink->level());
            sink->set_level(std::max(previousLevel_, sink->level()));
        }
        sink_ = std::make_shared<spdlog::sinks::ostream_sink_mt>(stream_);
        sink_->set_pattern("%v");
        sink_->set_level(spdlog::level::debug);
        logger->sinks().push_back(sink_);
        logger->set_level(spdlog::level::debug);
    }

    ~UnitIdsCapture() {
        auto logger = spdlog::default_logger();
        auto& sinks = logger->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
        for (auto& [sink, level] : otherSinks_) {
            sink->set_level(level);
        }
        logger->set_level(previousLevel_);
    }

    std::vector<Ids> units() {
        std::vector<Ids> result;
        std::istringstream lines(stream_.str());
        std::string line;
        const std::string marker = "phoneme id(s): ";
        while (std::getline(lines, line)) {
            auto pos = line.find(marker);
            if (line.rfind("Converted ", 0) != 0 || pos == std::string::npos) {
                continue;
            }
            Ids ids;
            std::istringstream numbers(line.substr(pos + marker.size()));
            std::string token;
            while (std::getline(numbers, token, ',')) {
                if (token.find_first_not_of(" \t\r\n") != std::string::npos) {
                    ids.push_back(std::stoll(token));
                }
            }
            result.push_back(std::move(ids));
        }
        return result;
    }

   private:
    std::ostringstream stream_;
    std::shared_ptr<spdlog::sinks::ostream_sink_mt> sink_;
    std::vector<std::pair<spdlog::sink_ptr, spdlog::level::level_enum>> otherSinks_;
    spdlog::level::level_enum previousLevel_ = spdlog::level::info;
};

// ---------------------------------------------------------------------------
// C API helpers
// ---------------------------------------------------------------------------

struct CreateResult {
    PiperPlusStatus status = PIPER_PLUS_ERR;
    PiperPlusEngine* engine = nullptr;
    std::string error;
};

CreateResult create(const fs::path& configPath) {
    const std::string model = kModel.string();
    const std::string cfg = configPath.string();
    PiperPlusConfig c;
    std::memset(&c, 0, sizeof(c));
    c.model_path = model.c_str();
    c.config_path = cfg.c_str();
    c.provider = "cpu";
    c.num_threads = 1;
    CreateResult r;
    r.status = piper_plus_create(&c, &r.engine);
    if (r.status != PIPER_PLUS_OK) {
        if (const char* e = piper_plus_get_last_error()) r.error = e;
    }
    return r;
}

// ---------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------

// Native separators: cmd.exe does not take "C:/..." as the program to run.
std::string quoted(fs::path p) { return "\"" + p.make_preferred().string() + "\""; }

struct CliRun {
    int status = -1;
    bool wavWritten = false;
    std::string log;  // what the CLI wrote to stderr
};

// Runs the CLI with `args` (already quoted where needed). The command line is
// handed to the shell as UTF-16 on Windows (_wsystem): std::system would pass
// it in the ANSI code page and garble the non-ASCII alias keys, and the CLI
// reads its arguments with GetCommandLineW.
CliRun runCli(const fs::path& configPath, const std::string& stem, const std::string& args) {
    const auto dir = workDir();
    const auto wavPath = dir / (stem + ".wav");
    const auto errPath = dir / (stem + ".stderr");
    fs::remove(wavPath);
    std::ostringstream cmd;
    cmd << quoted(kCli) << " --model " << quoted(kModel) << " --config " << quoted(configPath)
        << " --no-warmup --output_file " << quoted(wavPath) << " " << args << " 2> "
        << quoted(errPath);
    CliRun r;
#ifdef _WIN32
    // cmd.exe strips one pair of outer quotes from the whole line.
    const std::string line = "\"" + cmd.str() + "\"";
    const int wideLength =
        MultiByteToWideChar(CP_UTF8, 0, line.c_str(), static_cast<int>(line.size()), nullptr, 0);
    std::wstring wide(static_cast<std::size_t>(wideLength), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, line.c_str(), static_cast<int>(line.size()), wide.data(),
                        wideLength);
    r.status = _wsystem(wide.c_str());
#else
    r.status = std::system(cmd.str().c_str());
#endif
    r.wavWritten = fs::exists(wavPath);
    r.log = readFile(errPath);
    return r;
}

// A shell argument: double quotes keep a space or a ';' one argument on
// POSIX shells and cmd.exe alike; none of the fixture's keys is a quote.
std::string shellArg(const std::string& s) { return "\"" + s + "\""; }

class PhonemeAliasContract : public ::testing::Test {
   protected:
    void SetUp() override {
        ASSERT_TRUE(fs::exists(kModel)) << kModel;
#ifdef _WIN32
        _putenv_s("PIPER_PLUS_DISABLE_WARMUP", "1");
#else
        setenv("PIPER_PLUS_DISABLE_WARMUP", "1", 1);
#endif
    }
};

}  // namespace

// ===========================================================================
// token_cases: tokens -> ids with the loaded voice
// ===========================================================================

TEST_F(PhonemeAliasContract, TokenCasesEncodeAsTraining) {
    const auto configPath = writeConfig(aliasConfig(), "alias");
    piper::PiperConfig piperConfig;
    piper::Voice voice;
    std::optional<piper::SpeakerId> speakerId;
    piper::loadVoice(piperConfig, kModel.string(), configPath.string(), voice, speakerId);

    const auto& cases = fixture().at("token_cases");
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        std::vector<piper::Phoneme> phonemes;
        for (const auto& token : c.at("tokens")) {
            const auto cps = codepoints(token.get<std::string>());
            ASSERT_EQ(cps.size(), 1u) << c.at("name") << ": token " << token;
            phonemes.push_back(cps[0]);
        }
        // What phonemesToAudio (--raw-phonemes) feeds the model.
        std::vector<piper::PhonemeId> ids;
        std::map<piper::Phoneme, std::size_t> missing;
        piper::PhonemeIdConfig idConfig = piper::phonemeIdConfigFor(voice.phonemizeConfig);
        piper::phonemes_to_ids(phonemes, idConfig, ids, missing);
        EXPECT_TRUE(missing.empty()) << c.at("name");
        EXPECT_EQ(Ids(ids.begin(), ids.end()), c.at("phoneme_ids").get<Ids>()) << c.at("name");
    }
}

// ===========================================================================
// text_cases + reverse_map_collisions: piper_plus_synthesize and its timing
// ===========================================================================

TEST_F(PhonemeAliasContract, TextCasesThroughTheCApi) {
    const auto configPath = writeConfig(aliasConfig(), "alias");
    auto created = create(configPath);
    ASSERT_EQ(created.status, PIPER_PLUS_OK) << created.error;
    PiperPlusEngine* engine = created.engine;

    std::map<int64_t, std::string> collisions;
    for (const auto& [id, name] : fixture().at("reverse_map_collisions").items()) {
        collisions[std::stoll(id)] = name.get<std::string>();
    }
    std::set<int64_t> namedCollisions;

    const auto& cases = fixture().at("text_cases");
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        const auto language = c.at("language").get<std::string>();
        const auto text = c.at("text").get<std::string>();
        const auto label = language + ": " + text;
        auto opts = piper_plus_default_options();
        opts.language_id = piper_plus_language_id(engine, language.c_str());
        ASSERT_GE(opts.language_id, 0) << label;

        std::vector<Ids> units;
        {
            UnitIdsCapture capture;
            float* samples = nullptr;
            int32_t numSamples = 0, sampleRate = 0;
            ASSERT_EQ(piper_plus_synthesize(engine, text.c_str(), &opts, &samples, &numSamples,
                                            &sampleRate),
                      PIPER_PLUS_OK)
                << label << ": " << piper_plus_get_last_error();
            piper_plus_free_audio(samples);
            units = capture.units();
        }
        const auto expected = c.at("phoneme_ids").get<Ids>();
        ASSERT_EQ(units.size(), 1u) << label;
        EXPECT_EQ(units[0], expected) << label;

        // One timing entry per id that is not PAD / BOS / EOS, in order.
        PiperPlusTimingResult timing{};
        ASSERT_EQ(piper_plus_get_phoneme_timing(engine, &timing), PIPER_PLUS_OK)
            << label << ": " << piper_plus_get_last_error();
        std::vector<int64_t> named;
        for (const int64_t id : units[0]) {
            if (id != 0 && id != 1 && id != 2) named.push_back(id);
        }
        ASSERT_EQ(static_cast<std::size_t>(timing.count), named.size()) << label;
        for (std::size_t i = 0; i < named.size(); ++i) {
            const auto it = collisions.find(named[i]);
            if (it == collisions.end()) continue;
            namedCollisions.insert(named[i]);
            EXPECT_EQ(std::string(timing.entries[i].phoneme), it->second)
                << label << ": timing entry " << i << " (id " << named[i] << ")";
        }
    }
    piper_plus_free(engine);

    // Every collision but PAD is named by some text case.
    for (const auto& [id, name] : collisions) {
        if (id == 0) continue;
        EXPECT_TRUE(namedCollisions.count(id) > 0)
            << "no text case gives id " << id << " ('" << name << "') a timing entry";
    }
}

// The voice's reverse map (the one the timing entries are named from) for
// every collision, PAD included.
TEST_F(PhonemeAliasContract, ReverseMapNamesTheCanonicalKey) {
    const auto configPath = writeConfig(aliasConfig(), "alias");
    piper::PiperConfig piperConfig;
    piper::Voice voice;
    std::optional<piper::SpeakerId> speakerId;
    piper::loadVoice(piperConfig, kModel.string(), configPath.string(), voice, speakerId);

    const auto names = piper::buildPhonemeIdToStringMap(piper::withoutAliasKeys(
        voice.phonemizeConfig.phonemeIdMap, voice.phonemizeConfig.phonemeIdAliases));
    for (const auto& [id, name] : fixture().at("reverse_map_collisions").items()) {
        const auto it = names.find(static_cast<piper::PhonemeId>(std::stoll(id)));
        ASSERT_NE(it, names.end()) << "id " << id;
        EXPECT_EQ(it->second, name.get<std::string>()) << "id " << id;
    }
}

// ===========================================================================
// [config]: absent loads; the four invalid kinds fail the load
// ===========================================================================

namespace {

struct InvalidCase {
    std::string name;
    json aliases;
};

std::vector<InvalidCase> invalidCases() {
    return {
        // Not an object of string -> string.
        {"not_an_object", json::array({",", "_"})},
        {"value_not_a_string", json{{",", 0}}},
        // Names a key phoneme_id_map lacks (alias key, then canonical key).
        {"alias_key_missing", json{{"\xe2\x82\xac", "_"}}},
        {"canonical_key_missing", json{{",", "\xe2\x82\xac"}}},
        // An alias with other ids than its canonical key.
        {"ids_differ", json{{",", "a"}}},
        // A canonical key that is itself an alias (the ids match, so only
        // that check refuses these): pointing at itself, and a chain.
        {"alias_points_at_itself", json{{"#", "#"}}},
        {"alias_chain", json{{",", "."}, {".", "_"}}},
    };
}

}  // namespace

TEST_F(PhonemeAliasContract, ConfigWithoutAliasesLoads) {
    json config = aliasConfig();
    config.erase("phoneme_id_aliases");
    auto created = create(writeConfig(config, "no_aliases"));
    ASSERT_EQ(created.status, PIPER_PLUS_OK) << created.error;
    piper_plus_free(created.engine);
}

TEST_F(PhonemeAliasContract, InvalidAliasesFailPiperPlusCreate) {
    for (const auto& c : invalidCases()) {
        json config = aliasConfig();
        config["phoneme_id_aliases"] = c.aliases;
        auto created = create(writeConfig(config, "invalid_" + c.name));
        EXPECT_EQ(created.status, PIPER_PLUS_ERR_CONFIG) << c.name << ": " << created.error;
        EXPECT_EQ(created.error.rfind(kConfigError, 0), 0u) << c.name << ": " << created.error;
        if (created.engine) piper_plus_free(created.engine);
    }
}

TEST_F(PhonemeAliasContract, InvalidAliasesFailTheCli) {
    ASSERT_TRUE(fs::exists(kCli)) << "piper-plus binary not built at " << kCli;
    for (const auto& c : invalidCases()) {
        json config = aliasConfig();
        config["phoneme_id_aliases"] = c.aliases;
        const auto run = runCli(writeConfig(config, "cli_invalid_" + c.name),
                                "cli_invalid_" + c.name, "--language en --text \"a\"");
        EXPECT_NE(run.status, 0) << c.name << ": " << run.log;
        EXPECT_NE(run.log.find(kConfigError), std::string::npos) << c.name << ": " << run.log;
        EXPECT_FALSE(run.wavWritten) << c.name;
    }
}

// ===========================================================================
// phoneme_silence_aliases: --phoneme-silence <alias key> is refused
// ===========================================================================

TEST_F(PhonemeAliasContract, PhonemeSilenceOnAnAliasKeyStopsTheCli) {
    ASSERT_TRUE(fs::exists(kCli)) << "piper-plus binary not built at " << kCli;
    const auto configPath = writeConfig(aliasConfig(), "cli_alias");
    const auto& aliases = fixture().at("phoneme_id_aliases");

    // A canonical key is still accepted.
    {
        const auto run =
            runCli(configPath, "cli_silence_canonical",
                   "--language en --text \"a, b\" --phoneme-silence " + shellArg("_") + " 0.1");
        EXPECT_EQ(run.status, 0) << run.log;
        EXPECT_TRUE(run.wavWritten);
    }

    const auto& keys = fixture().at("phoneme_silence_aliases");
    ASSERT_FALSE(keys.empty());
    int n = 0;
    for (const auto& keyValue : keys) {
        const auto key = keyValue.get<std::string>();
        const auto canonical = aliases.at(key).get<std::string>();
        const std::string want = "piper-plus: phoneme-silence: '" + key + "' is an alias of '" +
                                 canonical + "' in this model";
        // The legacy PHONEME SECONDS form: the canonical PHONEME:SECONDS takes
        // the first ':' as the separator, so it cannot name the key ':'.
        const auto stem = "cli_silence_" + std::to_string(n++);
        const auto run =
            runCli(configPath, stem,
                   "--language en --text \"a\" --phoneme-silence " + shellArg(key) + " 0.1");
        EXPECT_NE(run.status, 0) << "key '" << key << "': " << run.log;
        EXPECT_NE(run.log.find(want), std::string::npos)
            << "key '" << key << "': want \"" << want << "\" in\n"
            << run.log;
        EXPECT_FALSE(run.wavWritten) << "key '" << key << "'";
    }
}
