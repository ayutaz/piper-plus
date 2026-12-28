/**
 * Test: the C++ runtime feeds each kind of exported ONNX graph exactly the
 * inputs it declares, with the values tests/fixtures/onnx_io_kinds/cases.json
 * `expected_feed` lists, and reads the outputs by name.
 *
 * Contract: docs/spec/onnx-io-signature.toml [runtime_feed].
 * Cases:    tests/fixtures/onnx_io_kinds/cases.json (one small ONNX + config
 *           per model kind, built by build_fixtures.py from export_onnx.py;
 *           expected_feed computed with the training-side reference
 *           piper_train.ort_utils.build_conditioning_feed).
 *
 * Every case goes through the production entry points:
 *   - warmupModel()          (run by the CLI and by piper_plus_create)
 *   - phonemeIdsToAudio()    (int16 path: CLI JSONL / phoneme ids input)
 *   - phonemesToAudioFloat() (float path: the C API synthesis loop)
 *   - piper_plus_create() / piper_plus_synthesize() /
 *     piper_plus_synthesize_streaming() / piper_plus_synth_start() (C API)
 * The sid / lid / speaker_embedding / speaker_embedding_mask tensors handed
 * to ORT Run() are read back through piper::setConditioningFeedObserver and
 * compared with expected_feed for each scenario (default / with_embedding /
 * with_speaker_id_1). A case with expect = "audio" must produce audio;
 * expect = "error" must fail with the message of its `error` code; a
 * non-float32 durations output (`warning`) is a warning and no timing.
 * expect = "load-error" (symbolic-embedding-width-no-config-dim) has no feed:
 * loadVoice() and piper_plus_create() fail with the message of its `error`
 * code ("piper-plus: speaker_embedding: dim-unknown"), and the
 * speaker_embedding width is resolved at load from the graph and
 * config.json's speaker_embedding_dim (config_interpretation.hpp).
 */

#include <gtest/gtest.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../json.hpp"
#include "../piper.hpp"
#include "piper_plus.h"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;

const std::string kRoot = PIPER_PLUS_SOURCE_DIR;
// docs/spec/onnx-io-signature.toml [runtime_feed].speaker_embedding_width_error
const std::string kWrongDim = "piper-plus: speaker_embedding: wrong-dim";
// [runtime_feed].durations_dtype_warning
const std::string kDurationsWarning = "piper-plus: durations: wrong-dtype";

json loadCases() {
    std::ifstream in(kRoot + "/tests/fixtures/onnx_io_kinds/cases.json", std::ios::binary);
    if (!in) throw std::runtime_error("cannot open tests/fixtures/onnx_io_kinds/cases.json");
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

bool startsWith(const std::string& s, const std::string& prefix) {
    return s.compare(0, prefix.size(), prefix) == 0;
}

struct LoadedCase {
    piper::PiperConfig config;
    piper::Voice voice;
};

void loadCase(const json& c, LoadedCase& out) {
    std::optional<piper::SpeakerId> speakerId;
    piper::loadVoice(out.config, kRoot + "/" + c.at("model").get<std::string>(),
                     kRoot + "/" + c.at("config").get<std::string>(), out.voice, speakerId, "cpu");
    piper::initialize(out.config);
    if (c.contains("language_id") && !c.at("language_id").is_null()) {
        out.voice.synthesisConfig.languageId = c.at("language_id").get<piper::LanguageId>();
    }
}

std::vector<piper::PhonemeId> fixtureIds(const json& fixture) {
    return fixture.at("phoneme_ids").get<std::vector<piper::PhonemeId>>();
}

bool expectsAudio(const json& c) { return c.at("expect").get<std::string>() == "audio"; }

// A case whose voice does not load (no expected_feed): checked by
// LoadErrorCasesFailToLoad, skipped by the feed tests.
bool expectsLoadError(const json& c) { return c.at("expect").get<std::string>() == "load-error"; }

// The message prefix of the case's expected error (cases.json `errors`).
std::string expectedError(const json& fixture, const json& c) {
    return fixture.at("errors").at(c.at("error").get<std::string>()).get<std::string>();
}

std::optional<int64_t> embeddingWidth(const json& c) {
    if (!c.contains("speaker_embedding_width") || c.at("speaker_embedding_width").is_null()) {
        return std::nullopt;
    }
    return c.at("speaker_embedding_width").get<int64_t>();
}

// The caller embedding of the with_embedding scenario: 1/sqrt(width) in every
// element (cases.json `caller_embedding`).
std::vector<float> callerEmbedding(int64_t width) {
    return std::vector<float>(static_cast<size_t>(width),
                              1.0f / std::sqrt(static_cast<float>(width)));
}

// Apply a scenario of expected_feed to the synthesis config.
void applyScenario(const json& c, const std::string& scenario, piper::SynthesisConfig& config) {
    if (scenario == "with_embedding") {
        config.speakerEmbedding = callerEmbedding(*embeddingWidth(c));
    } else if (scenario == "with_speaker_id_1") {
        config.speakerId = 1;
    }
}

// Checks one fed tensor against its expected_feed entry.
void expectTensor(const std::string& name, const json& want, const piper::FedTensor& got) {
    SCOPED_TRACE(name);
    EXPECT_EQ(got.dtype, want.at("dtype").get<std::string>());
    const auto shape = want.at("shape").get<std::vector<int64_t>>();
    EXPECT_EQ(got.shape, shape);
    size_t count = 1;
    for (auto d : shape) count *= static_cast<size_t>(d);
    std::vector<double> values;
    if (got.dtype == "int64") {
        values.assign(got.ints.begin(), got.ints.end());
    } else {
        values.assign(got.floats.begin(), got.floats.end());
    }
    ASSERT_EQ(values.size(), count);
    std::vector<double> expected;
    if (want.contains("fill")) {
        expected.assign(count, want.at("fill").get<double>());
    } else {
        expected = want.at("values").get<std::vector<double>>();
    }
    ASSERT_EQ(expected.size(), count);
    size_t mismatches = 0;
    size_t first = 0;
    for (size_t i = 0; i < count; ++i) {
        if (std::fabs(values[i] - expected[i]) > 1e-6) {
            if (mismatches++ == 0) first = i;
        }
    }
    EXPECT_EQ(mismatches, 0u) << "first mismatch at " << first << ": fed "
                              << (count ? values[first] : 0.0) << ", expected "
                              << (count ? expected[first] : 0.0);
}

// The fed conditioning inputs are exactly the expected ones, value for value.
void expectFeed(const json& want, const piper::ConditioningFeed& got) {
    std::vector<std::string> wantNames;
    for (auto it = want.begin(); it != want.end(); ++it) wantNames.push_back(it.key());
    std::vector<std::string> gotNames;
    for (const auto& [name, t] : got) gotNames.push_back(name);
    std::sort(wantNames.begin(), wantNames.end());
    EXPECT_EQ(gotNames, wantNames);
    for (const auto& [name, t] : got) {
        if (want.contains(name)) expectTensor(name, want.at(name), t);
    }
}

// The warmup feed: the inputs of the default scenario, every value 0 (sid 0,
// lid 0, zero embedding of the graph width, mask 0).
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

// Records every ORT Run() feed while alive.
struct FeedRecorder {
    FeedRecorder() {
        piper::setConditioningFeedObserver(
            [this](const std::string& stage, const piper::ConditioningFeed& feed) {
                runs.emplace_back(stage, feed);
            });
    }
    ~FeedRecorder() { piper::setConditioningFeedObserver({}); }
    std::vector<piper::ConditioningFeed> stage(const std::string& name) const {
        std::vector<piper::ConditioningFeed> out;
        for (const auto& [s, f] : runs)
            if (s == name) out.push_back(f);
        return out;
    }
    std::vector<std::pair<std::string, piper::ConditioningFeed>> runs;
};

// Captures what spdlog logs at warning level and above while alive.
class WarningCapture {
   public:
    WarningCapture() {
        sink_ = std::make_shared<spdlog::sinks::ostream_sink_mt>(stream_);
        sink_->set_pattern("%v");
        sink_->set_level(spdlog::level::warn);
        spdlog::default_logger()->sinks().push_back(sink_);
    }
    ~WarningCapture() {
        auto& sinks = spdlog::default_logger()->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
    }
    size_t linesStartingWith(const std::string& prefix) const {
        std::istringstream in(stream_.str());
        std::string line;
        size_t n = 0;
        while (std::getline(in, line)) n += startsWith(line, prefix) ? 1 : 0;
        return n;
    }
    std::string text() const { return stream_.str(); }

   private:
    std::ostringstream stream_;
    std::shared_ptr<spdlog::sinks::ostream_sink_mt> sink_;
};

std::vector<std::string> scenarios(const json& c) {
    std::vector<std::string> out;
    for (auto it = c.at("expected_feed").begin(); it != c.at("expected_feed").end(); ++it)
        out.push_back(it.key());
    return out;
}

}  // namespace

// The session learns the speaker_embedding width at load (the graph's fixed
// axis, else config.json's speaker_embedding_dim: 192 for
// symbolic-embedding-width) for every kind that declares it, and the outputs
// by name. A model without the input has width 0.
TEST(OnnxIoKinds, SessionReadsDeclaredSignature) {
    const json fixture = loadCases();
    ASSERT_EQ(fixture.at("schema_version").get<int>(), 2);
    ASSERT_EQ(fixture.at("cases").size(), 13u);
    for (const auto& c : fixture.at("cases")) {
        if (expectsLoadError(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        LoadedCase lc;
        ASSERT_NO_THROW(loadCase(c, lc));
        const auto& inputs = c.at("inputs");
        const auto& session = lc.voice.session;
        EXPECT_EQ(session.hasMultiSpeaker, inputs.contains("sid"));
        EXPECT_EQ(session.hasLidInput, inputs.contains("lid"));
        EXPECT_EQ(session.hasProsodyInput, inputs.contains("prosody_features"));
        const bool hasEmb = inputs.contains("speaker_embedding");
        const bool hasMask = inputs.contains("speaker_embedding_mask");
        EXPECT_EQ(session.hasSpeakerEmbeddingInput, hasEmb && hasMask);
        EXPECT_EQ(session.hasSpeakerEmbedding, hasEmb && !hasMask);
        if (auto width = embeddingWidth(c)) {
            EXPECT_EQ(session.speakerEmbeddingDim, *width);
        } else if (!hasEmb) {
            EXPECT_EQ(session.speakerEmbeddingDim, 0);
        }
        EXPECT_EQ(session.hasAudioOutput, c.at("outputs").contains("output"));
        EXPECT_EQ(session.hasDurationOutput, c.at("outputs").contains("durations"));
        EXPECT_EQ(session.outputNames, c.at("output_order").get<std::vector<std::string>>());
        piper::terminate(lc.config);
    }
}

// warmupModel() completes both runs for every kind (a graph without "output"
// included: the warmup does not read the outputs, it logs the error) and
// feeds the declared inputs with zeros: sid 0, lid 0, a zero embedding of the
// graph width, mask 0.
TEST(OnnxIoKinds, WarmupFeedsZerosOfTheDeclaredInputs) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        if (expectsLoadError(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        FeedRecorder rec;
        WarningCapture warnings;
        EXPECT_EQ(piper::warmupModel(lc.voice.session, 2), 2) << warnings.text();
        const auto feeds = rec.stage("warmup");
        ASSERT_EQ(feeds.size(), 2u);
        const json want = zeroedFeed(c.at("expected_feed").at("default"));
        for (const auto& feed : feeds) expectFeed(want, feed);
        if (c.value("error", "") == "output-missing") {
            EXPECT_EQ(warnings.linesStartingWith(expectedError(fixture, c)), 1u) << warnings.text();
        }
        piper::terminate(lc.config);
    }
}

// int16 path (synthesize, the CLI's): every case and scenario feeds the
// expected values; audio, the case's error, or audio without durations.
TEST(OnnxIoKinds, PhonemeIdsToAudioInt16FeedsExpectedValues) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        if (expectsLoadError(c)) continue;
        for (const auto& scenario : scenarios(c)) {
            const std::string name = c.at("name").get<std::string>();
            SCOPED_TRACE(name + " / " + scenario);
            LoadedCase lc;
            loadCase(c, lc);
            applyScenario(c, scenario, lc.voice.synthesisConfig);
            auto ids = fixtureIds(fixture);
            std::vector<int16_t> audio;
            piper::SynthesisResult result;
            FeedRecorder rec;
            WarningCapture warnings;
            if (expectsAudio(c)) {
                EXPECT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result));
                EXPECT_FALSE(audio.empty());
                const bool durationsAbsent =
                    c.value("durations", "") == "absent" || !c.at("outputs").contains("durations");
                EXPECT_EQ(result.hasTimingInfo, !durationsAbsent);
                EXPECT_EQ(warnings.linesStartingWith(kDurationsWarning),
                          c.value("warning", "") == "durations-dtype" ? 1u : 0u)
                    << warnings.text();
            } else {
                const std::string want = expectedError(fixture, c);
                try {
                    piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result);
                    ADD_FAILURE() << "expected " << want << ", got " << audio.size() << " samples";
                } catch (const std::exception& e) {
                    EXPECT_TRUE(startsWith(e.what(), want)) << e.what();
                }
            }
            const auto feeds = rec.stage("synthesis");
            ASSERT_EQ(feeds.size(), 1u);
            expectFeed(c.at("expected_feed").at(scenario), feeds.front());
            piper::terminate(lc.config);
        }
    }
}

// float path (synthesizeFloat), the one the C API synthesis goes through.
TEST(OnnxIoKinds, PhonemesToAudioFloatFeedsExpectedValues) {
    const json fixture = loadCases();
    // 1-character keys of the fixture's phoneme_id_map (a..g = ids 4..10).
    const std::vector<piper::Phoneme> phonemes = {U'a', U'b', U'c', U'd', U'e', U'f', U'g'};
    for (const auto& c : fixture.at("cases")) {
        if (expectsLoadError(c)) continue;
        for (const auto& scenario : scenarios(c)) {
            const std::string name = c.at("name").get<std::string>();
            SCOPED_TRACE(name + " / " + scenario);
            LoadedCase lc;
            loadCase(c, lc);
            applyScenario(c, scenario, lc.voice.synthesisConfig);
            std::vector<float> audio;
            piper::SynthesisResult result;
            FeedRecorder rec;
            WarningCapture warnings;
            if (expectsAudio(c)) {
                EXPECT_NO_THROW(piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr,
                                                            audio, result));
                EXPECT_FALSE(audio.empty());
                for (float s : audio) {
                    ASSERT_TRUE(std::isfinite(s));
                }
                const bool durationsAbsent =
                    c.value("durations", "") == "absent" || !c.at("outputs").contains("durations");
                EXPECT_EQ(result.hasTimingInfo, !durationsAbsent);
                EXPECT_EQ(warnings.linesStartingWith(kDurationsWarning),
                          c.value("warning", "") == "durations-dtype" ? 1u : 0u)
                    << warnings.text();
            } else {
                const std::string want = expectedError(fixture, c);
                try {
                    piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr, audio,
                                                result);
                    ADD_FAILURE() << "expected " << want << ", got " << audio.size() << " samples";
                } catch (const std::exception& e) {
                    EXPECT_TRUE(startsWith(e.what(), want)) << e.what();
                }
            }
            const auto feeds = rec.stage("synthesis");
            ASSERT_EQ(feeds.size(), 1u);
            expectFeed(c.at("expected_feed").at(scenario), feeds.front());
            piper::terminate(lc.config);
        }
    }
}

// For a mask kind the caller embedding goes in with mask 1, so the audio
// differs from the zero fallback (mask 0) at deterministic scales.
TEST(OnnxIoKinds, EmbeddingWithMaskChangesTheAudio) {
    const json fixture = loadCases();
    size_t checked = 0;
    for (const auto& c : fixture.at("cases")) {
        if (!c.at("inputs").contains("speaker_embedding_mask") || !expectsAudio(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        lc.voice.synthesisConfig.noiseScale = 0.0f;
        lc.voice.synthesisConfig.noiseW = 0.0f;
        auto ids = fixtureIds(fixture);
        std::vector<int16_t> fallback;
        piper::SynthesisResult r1;
        ASSERT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, fallback, r1));
        std::vector<float> emb(static_cast<size_t>(*embeddingWidth(c)));
        for (size_t i = 0; i < emb.size(); ++i) {
            emb[i] = (i % 2 == 0 ? 1.0f : -1.0f) / std::sqrt(static_cast<float>(emb.size()));
        }
        lc.voice.synthesisConfig.speakerEmbedding = emb;
        ids = fixtureIds(fixture);
        std::vector<int16_t> withEmb;
        piper::SynthesisResult r2;
        ASSERT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, withEmb, r2));
        const bool differs = fallback != withEmb;  // a bool: no sample dump on failure
        EXPECT_TRUE(differs) << "embedding with mask=1 must change the audio";
        ++checked;
        piper::terminate(lc.config);
    }
    EXPECT_GT(checked, 0u);
}

// An embedding whose length is not the graph width (wrong_dim_width) is
// refused with "piper-plus: speaker_embedding: wrong-dim" before ORT runs,
// on both core paths, never a silent zero fallback (mask 0).
TEST(OnnxIoKinds, EmbeddingOfWrongWidthIsRejectedBeforeTheRun) {
    const json fixture = loadCases();
    const std::vector<piper::Phoneme> phonemes = {U'a', U'b', U'c', U'd', U'e', U'f', U'g'};
    size_t checked = 0;
    for (const auto& c : fixture.at("cases")) {
        if (!c.contains("wrong_dim_width")) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const auto wrong = c.at("wrong_dim_width").get<size_t>();
        LoadedCase lc;
        loadCase(c, lc);
        lc.voice.synthesisConfig.speakerEmbedding = std::vector<float>(wrong, 0.05f);
        const auto runsBefore = piper::synthesisRunCount();
        FeedRecorder rec;
        auto ids = fixtureIds(fixture);
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        try {
            piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result);
            ADD_FAILURE() << "an embedding of " << wrong << " values must be rejected";
        } catch (const std::exception& e) {
            EXPECT_TRUE(startsWith(e.what(), kWrongDim)) << e.what();
        }
        std::vector<float> faudio;
        try {
            piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr, faudio, result);
            ADD_FAILURE() << "an embedding of " << wrong << " values must be rejected";
        } catch (const std::exception& e) {
            EXPECT_TRUE(startsWith(e.what(), kWrongDim)) << e.what();
        }
        EXPECT_EQ(piper::synthesisRunCount(), runsBefore);
        EXPECT_TRUE(rec.runs.empty());
        ++checked;
        piper::terminate(lc.config);
    }
    EXPECT_GT(checked, 0u);
}

// C API: piper_plus_create loads and warms up (2 runs) every kind.
TEST(OnnxIoKinds, CApiCreateWarmsUpEveryKind) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        if (expectsLoadError(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const std::string model = kRoot + "/" + c.at("model").get<std::string>();
        const std::string config = kRoot + "/" + c.at("config").get<std::string>();
        PiperPlusConfig cfg{};
        cfg.model_path = model.c_str();
        cfg.config_path = config.c_str();
        const auto before = piper::warmupRunCount();
        PiperPlusEngine* engine = nullptr;
        ASSERT_EQ(piper_plus_create(&cfg, &engine), PIPER_PLUS_OK) << piper_plus_get_last_error();
        EXPECT_EQ(piper::warmupRunCount() - before, 2u);
        piper_plus_free(engine);
    }
}

namespace {

struct CApiEngine {
    explicit CApiEngine(const json& c)
        : model(kRoot + "/" + c.at("model").get<std::string>()),
          config(kRoot + "/" + c.at("config").get<std::string>()) {
        PiperPlusConfig cfg{};
        cfg.model_path = model.c_str();
        cfg.config_path = config.c_str();
        status = piper_plus_create(&cfg, &engine);
    }
    ~CApiEngine() { piper_plus_free(engine); }
    std::string model;
    std::string config;
    PiperPlusEngine* engine = nullptr;
    PiperPlusStatus status = PIPER_PLUS_ERR;
};

// The options of a scenario: no speaker id (-1) and no embedding by default,
// the case's language id when it has one (auto-detect otherwise).
PiperPlusSynthOptions scenarioOptions(const json& c, const std::string& scenario,
                                      std::vector<float>& embeddingStorage) {
    PiperPlusSynthOptions opts = piper_plus_default_options();
    opts.speaker_id = -1;
    if (c.contains("language_id") && !c.at("language_id").is_null()) {
        opts.language_id = c.at("language_id").get<int32_t>();
    }
    if (scenario == "with_embedding") {
        embeddingStorage = callerEmbedding(*embeddingWidth(c));
        opts.speaker_embedding = embeddingStorage.data();
        opts.speaker_embedding_dim = static_cast<int32_t>(embeddingStorage.size());
    } else if (scenario == "with_speaker_id_1") {
        opts.speaker_id = 1;
    }
    return opts;
}

struct Collected {
    size_t samples = 0;
};

PiperPlusStatus streamCollect(PiperPlusEngine* engine, const char* text,
                              const PiperPlusSynthOptions& opts, Collected& collected) {
    return piper_plus_synthesize_streaming(
        engine, text, &opts,
        [](const float*, int32_t n, int32_t, void* user) {
            static_cast<Collected*>(user)->samples += static_cast<size_t>(n);
        },
        &collected);
}

// An inline phoneme block of the fixture's 1-character phoneme_id_map keys,
// so no G2P is needed.
const char* kInlineText = "[[ a b c d e f g ]]";

}  // namespace

// C API one-shot and streaming synthesis feed the expected values of every
// case and scenario (opts.speaker_embedding of the graph width with mask 1,
// opts.speaker_id 1 also for a config with num_speakers 1); audio for every
// kind that has it, PIPER_PLUS_ERR with the case's error otherwise.
TEST(OnnxIoKinds, CApiSynthesizeFeedsExpectedValues) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        if (expectsLoadError(c)) continue;
        CApiEngine e(c);
        ASSERT_EQ(e.status, PIPER_PLUS_OK) << piper_plus_get_last_error();
        for (const auto& scenario : scenarios(c)) {
            const std::string name = c.at("name").get<std::string>();
            SCOPED_TRACE(name + " / " + scenario);
            std::vector<float> embedding;
            const PiperPlusSynthOptions opts = scenarioOptions(c, scenario, embedding);

            FeedRecorder rec;
            float* samples = nullptr;
            int32_t numSamples = 0;
            int32_t sampleRate = 0;
            const PiperPlusStatus st = piper_plus_synthesize(e.engine, kInlineText, &opts, &samples,
                                                             &numSamples, &sampleRate);
            const std::string err = st == PIPER_PLUS_OK ? "" : piper_plus_get_last_error();
            const auto oneShotFeeds = rec.stage("synthesis");
            rec.runs.clear();

            Collected collected;
            const PiperPlusStatus streamSt = streamCollect(e.engine, kInlineText, opts, collected);
            const std::string streamErr =
                streamSt == PIPER_PLUS_OK ? "" : piper_plus_get_last_error();
            const auto streamFeeds = rec.stage("synthesis");

            if (expectsAudio(c)) {
                EXPECT_EQ(st, PIPER_PLUS_OK) << err;
                EXPECT_GT(numSamples, 0);
                EXPECT_EQ(streamSt, PIPER_PLUS_OK) << streamErr;
                EXPECT_GT(collected.samples, 0u);
            } else {
                const std::string want = expectedError(fixture, c);
                EXPECT_EQ(st, PIPER_PLUS_ERR);
                EXPECT_EQ(samples, nullptr);
                EXPECT_TRUE(startsWith(err, want)) << err;
                EXPECT_EQ(streamSt, PIPER_PLUS_ERR);
                EXPECT_TRUE(startsWith(streamErr, want)) << streamErr;
            }
            ASSERT_EQ(oneShotFeeds.size(), 1u);
            expectFeed(c.at("expected_feed").at(scenario), oneShotFeeds.front());
            ASSERT_EQ(streamFeeds.size(), 1u);
            expectFeed(c.at("expected_feed").at(scenario), streamFeeds.front());
            piper_plus_free_audio(samples);
        }
    }
}

// C API: opts.speaker_embedding of wrong_dim_width is refused before any ORT
// run with PIPER_PLUS_ERR and "piper-plus: speaker_embedding: wrong-dim", by
// piper_plus_synthesize, piper_plus_synthesize_streaming and
// piper_plus_synth_start; the engine stays usable (the next call with the
// graph width synthesizes).
TEST(OnnxIoKinds, CApiEmbeddingOfWrongWidthIsRejectedBeforeTheRun) {
    const json fixture = loadCases();
    size_t checked = 0;
    for (const auto& c : fixture.at("cases")) {
        if (!c.contains("wrong_dim_width")) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        CApiEngine e(c);
        ASSERT_EQ(e.status, PIPER_PLUS_OK) << piper_plus_get_last_error();
        std::vector<float> wrong(c.at("wrong_dim_width").get<size_t>(), 0.05f);
        PiperPlusSynthOptions opts = piper_plus_default_options();
        if (c.contains("language_id") && !c.at("language_id").is_null()) {
            opts.language_id = c.at("language_id").get<int32_t>();
        }
        opts.speaker_embedding = wrong.data();
        opts.speaker_embedding_dim = static_cast<int32_t>(wrong.size());

        const auto runsBefore = piper::synthesisRunCount();
        float* samples = nullptr;
        int32_t numSamples = 0;
        int32_t sampleRate = 0;
        EXPECT_EQ(
            piper_plus_synthesize(e.engine, kInlineText, &opts, &samples, &numSamples, &sampleRate),
            PIPER_PLUS_ERR);
        EXPECT_TRUE(startsWith(piper_plus_get_last_error(), kWrongDim))
            << piper_plus_get_last_error();
        EXPECT_EQ(samples, nullptr);

        Collected collected;
        EXPECT_EQ(streamCollect(e.engine, kInlineText, opts, collected), PIPER_PLUS_ERR);
        EXPECT_TRUE(startsWith(piper_plus_get_last_error(), kWrongDim))
            << piper_plus_get_last_error();
        EXPECT_EQ(collected.samples, 0u);

        EXPECT_EQ(piper_plus_synth_start(e.engine, kInlineText, &opts), PIPER_PLUS_ERR);
        EXPECT_TRUE(startsWith(piper_plus_get_last_error(), kWrongDim))
            << piper_plus_get_last_error();
        EXPECT_EQ(piper::synthesisRunCount(), runsBefore);

        if (expectsAudio(c)) {
            std::vector<float> right = callerEmbedding(*embeddingWidth(c));
            opts.speaker_embedding = right.data();
            opts.speaker_embedding_dim = static_cast<int32_t>(right.size());
            EXPECT_EQ(piper_plus_synthesize(e.engine, kInlineText, &opts, &samples, &numSamples,
                                            &sampleRate),
                      PIPER_PLUS_OK)
                << piper_plus_get_last_error();
            EXPECT_GT(numSamples, 0);
            piper_plus_free_audio(samples);
        }
        ++checked;
    }
    EXPECT_GT(checked, 0u);
}

namespace {

// The lid a synthesis fed (the only entry of the feed that matters here).
std::vector<int64_t> fedLid(const std::vector<piper::ConditioningFeed>& feeds) {
    std::vector<int64_t> out;
    for (const auto& feed : feeds) {
        auto it = feed.find("lid");
        out.push_back(it == feed.end() ? -1 : it->second.ints.at(0));
    }
    return out;
}

// test/models/multilingual-test-medium.onnx (6 languages in its graph) with a
// copy of its config that says num_languages 2: an id the graph has (4) but
// the config's count does not. Returns the config path, in `dir`.
std::string sixLangConfigSayingTwoLanguages(const std::filesystem::path& dir) {
    std::ifstream in(kRoot + "/test/models/multilingual-test-medium.onnx.json", std::ios::binary);
    json config = json::parse(in);
    config["num_languages"] = 2;
    std::filesystem::create_directories(dir);
    const auto path = dir / "num-languages-2.onnx.json";
    std::ofstream(path, std::ios::binary) << config.dump();
    return path.string();
}

}  // namespace

// The engine layer (the core int16 / float paths, where the lid tensor is
// built, and PiperPlusSynthOptions.language_id of the C API) feeds the
// caller's language id as given, whatever the config's num_languages says
// (docs/spec/onnx-io-signature.toml [runtime_feed].lid, config_gates_load =
// false): not replaced by 0 when the config has no num_languages
// (lid-without-language-map, lid 1) and not narrowed when the config's count
// is smaller (num_languages 2, lid 4 on a 6-language graph). An id the graph
// itself lacks (lid 4 on multilingual-prosody, a 2-language graph) is fed too
// and fails in ORT with ORT's error, not with a range check of the engine.
// The --language / JSONL entry points check ids against the config
// ([language_resolution], test_onnx_io_kinds_cli.cpp); this layer does not.
TEST(OnnxIoKinds, LanguageIdIsNotGatedOnConfigNumLanguages) {
    const json fixture = loadCases();
    const std::vector<piper::Phoneme> phonemes = {U'a', U'b', U'c', U'd', U'e', U'f', U'g'};
    const json* c = nullptr;
    for (const auto& k : fixture.at("cases"))
        if (k.at("name") == "lid-without-language-map") c = &k;
    ASSERT_NE(c, nullptr);
    ASSERT_FALSE(c->at("config_has_language_id_map").get<bool>());

    struct Target {
        std::string model;
        std::string config;
        int64_t lid;
        bool graphHasId = true;  // false: ORT refuses the id
    };
    const auto tmp = std::filesystem::temp_directory_path() / "piper_onnx_io_kinds_lid";
    const std::vector<Target> targets = {
        {kRoot + "/" + c->at("model").get<std::string>(),
         kRoot + "/" + c->at("config").get<std::string>(), 1},
        {kRoot + "/test/models/multilingual-test-medium.onnx", sixLangConfigSayingTwoLanguages(tmp),
         4},
        {kRoot + "/tests/fixtures/onnx_io_kinds/multilingual-prosody.onnx",
         kRoot + "/tests/fixtures/onnx_io_kinds/multilingual-prosody.onnx.json", 4, false},
    };
    for (const auto& t : targets) {
        SCOPED_TRACE(t.config + " lid " + std::to_string(t.lid));
        {
            LoadedCase lc;
            std::optional<piper::SpeakerId> speakerId;
            piper::loadVoice(lc.config, t.model, t.config, lc.voice, speakerId, "cpu");
            piper::initialize(lc.config);
            ASSERT_LE(lc.voice.modelConfig.numLanguages, t.lid);  // the config's count is smaller
            lc.voice.synthesisConfig.languageId = t.lid;
            FeedRecorder rec;
            auto ids = fixtureIds(fixture);
            std::vector<int16_t> audio;
            piper::SynthesisResult result;
            std::vector<float> faudio;
            if (t.graphHasId) {
                EXPECT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result));
                EXPECT_NO_THROW(piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr,
                                                            faudio, result));
            } else {
                EXPECT_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result),
                             Ort::Exception);
                EXPECT_THROW(piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr,
                                                         faudio, result),
                             Ort::Exception);
            }
            EXPECT_EQ(fedLid(rec.stage("synthesis")), (std::vector<int64_t>{t.lid, t.lid}));
            piper::terminate(lc.config);
        }
        {
            PiperPlusConfig cfg{};
            cfg.model_path = t.model.c_str();
            cfg.config_path = t.config.c_str();
            PiperPlusEngine* engine = nullptr;
            ASSERT_EQ(piper_plus_create(&cfg, &engine), PIPER_PLUS_OK)
                << piper_plus_get_last_error();
            PiperPlusSynthOptions opts = piper_plus_default_options();
            opts.language_id = static_cast<int32_t>(t.lid);
            FeedRecorder rec;
            float* samples = nullptr;
            int32_t numSamples = 0;
            int32_t sampleRate = 0;
            const PiperPlusStatus status = piper_plus_synthesize(
                engine, kInlineText, &opts, &samples, &numSamples, &sampleRate);
            if (t.graphHasId) {
                EXPECT_EQ(status, PIPER_PLUS_OK) << piper_plus_get_last_error();
                EXPECT_GT(numSamples, 0);
            } else {
                // ORT's own error for the Gather of the language table, not
                // the "Language id ... out of range" of the entry points.
                const std::string error = piper_plus_get_last_error();
                EXPECT_NE(status, PIPER_PLUS_OK);
                EXPECT_EQ(numSamples, 0);
                EXPECT_NE(error.find("Gather"), std::string::npos) << error;
                EXPECT_EQ(error.find("Language id"), std::string::npos) << error;
            }
            EXPECT_EQ(fedLid(rec.stage("synthesis")), (std::vector<int64_t>{t.lid}));
            piper_plus_free_audio(samples);
            piper_plus_free(engine);
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}

namespace {

// "piper-plus: speaker_embedding: <code>" (docs/spec/inference-input-contract.toml
// [speaker_embedding.*], the codes of resolveSpeakerEmbeddingDim).
std::string embeddingCode(const std::string& code) {
    return "piper-plus: speaker_embedding: " + code;
}

const json& caseNamed(const json& fixture, const std::string& name) {
    for (const auto& c : fixture.at("cases"))
        if (c.at("name") == name) return c;
    throw std::runtime_error("no case " + name);
}

// What loading `model` with `config` gives through loadVoice() and through
// piper_plus_create(): the error message ("" when it loaded) and the width.
struct LoadOutcome {
    std::string loadVoiceError;
    int64_t width = -1;
    PiperPlusStatus createStatus = PIPER_PLUS_OK;
    std::string createError;
    bool engineCreated = false;
};

LoadOutcome loadBothWays(const std::string& model, const std::string& config) {
    LoadOutcome out;
    {
        LoadedCase lc;
        std::optional<piper::SpeakerId> speakerId;
        try {
            piper::loadVoice(lc.config, model, config, lc.voice, speakerId, "cpu");
            out.width = lc.voice.session.speakerEmbeddingDim;
        } catch (const std::exception& e) {
            out.loadVoiceError = e.what();
        }
    }
    PiperPlusConfig cfg{};
    cfg.model_path = model.c_str();
    cfg.config_path = config.c_str();
    PiperPlusEngine* engine = nullptr;
    out.createStatus = piper_plus_create(&cfg, &engine);
    if (out.createStatus != PIPER_PLUS_OK) {
        const char* err = piper_plus_get_last_error();
        out.createError = err ? err : "";
    }
    out.engineCreated = engine != nullptr;
    piper_plus_free(engine);
    return out;
}

// A copy of a case's config with speaker_embedding_dim set to `dim` (removed
// when `dim` is a discarded json), written under `dir`.
std::string configWithDim(const json& c, const json& dim, const std::filesystem::path& dir,
                          const std::string& stem) {
    std::ifstream in(kRoot + "/" + c.at("config").get<std::string>(), std::ios::binary);
    json config = json::parse(in);
    config.erase("speaker_embedding_dim");
    if (!dim.is_discarded()) config["speaker_embedding_dim"] = dim;
    std::filesystem::create_directories(dir);
    const auto path = dir / (stem + ".onnx.json");
    std::ofstream(path, std::ios::binary) << config.dump();
    return path.string();
}

}  // namespace

// expect = "load-error": loadVoice() throws, and piper_plus_create() fails
// with no engine, with one message that starts with the case's error
// (symbolic-embedding-width-no-config-dim: "piper-plus: speaker_embedding:
// dim-unknown") -- no width is guessed, no warmup runs.
TEST(OnnxIoKinds, LoadErrorCasesFailToLoad) {
    const json fixture = loadCases();
    size_t checked = 0;
    for (const auto& c : fixture.at("cases")) {
        if (!expectsLoadError(c)) continue;
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        ASSERT_FALSE(c.contains("expected_feed"));
        const std::string want = expectedError(fixture, c);
        const auto warmupsBefore = piper::warmupRunCount();
        const auto r = loadBothWays(kRoot + "/" + c.at("model").get<std::string>(),
                                    kRoot + "/" + c.at("config").get<std::string>());
        EXPECT_TRUE(startsWith(r.loadVoiceError, want))
            << "loadVoice: '" << r.loadVoiceError << "'";
        EXPECT_EQ(r.loadVoiceError.find('\n'), std::string::npos) << r.loadVoiceError;
        EXPECT_NE(r.createStatus, PIPER_PLUS_OK);
        EXPECT_FALSE(r.engineCreated);
        EXPECT_TRUE(startsWith(r.createError, want))
            << "piper_plus_get_last_error: '" << r.createError << "'";
        EXPECT_EQ(piper::warmupRunCount(), warmupsBefore);
        ++checked;
    }
    EXPECT_EQ(checked, 1u);
}

// The speaker_embedding width is resolved when the voice loads
// (resolveSpeakerEmbeddingDim, the rule of #1082), through loadVoice() and
// piper_plus_create():
//   - a fixed graph axis is the width; config.json's speaker_embedding_dim,
//     when given, must equal it (else config-dim-mismatch);
//   - a symbolic axis takes speaker_embedding_dim, and without it the load
//     fails with dim-unknown (no 192 / 256 assumed);
//   - speaker_embedding_dim that is not a positive JSON integer is
//     invalid-config-dim, not a JSON type error;
//   - a model without the input ignores the key (width 0).
TEST(OnnxIoKinds, SpeakerEmbeddingWidthIsResolvedAtLoad) {
    const json fixture = loadCases();
    const json& symbolic = caseNamed(fixture, "symbolic-embedding-width");
    const json& fixed = caseNamed(fixture, "zero-shot-multilingual-prosody");
    const json& fixedMask = caseNamed(fixture, "v1.12-voice-cloning-multilingual-prosody");
    const json& noInput = caseNamed(fixture, "multilingual-prosody");
    ASSERT_EQ(symbolic.at("speaker_embedding_dim"), "embedding_dim");
    ASSERT_FALSE(noInput.at("inputs").contains("speaker_embedding"));
    const auto fixedWidth = fixed.at("speaker_embedding_width").get<int64_t>();
    const auto maskWidth = fixedMask.at("speaker_embedding_width").get<int64_t>();
    const json absent = json(json::value_t::discarded);

    struct Row {
        const json* c;
        json dim;
        std::string code;  // "" = loads
        int64_t width;     // when it loads
    };
    const std::vector<Row> rows = {
        {&symbolic, 192, "", 192},
        {&symbolic, 300, "", 300},  // the config decides; the graph does not check
        {&symbolic, absent, "dim-unknown", 0},
        {&symbolic, nullptr, "dim-unknown", 0},  // null = not given
        {&symbolic, 0, "invalid-config-dim", 0},
        {&symbolic, -192, "invalid-config-dim", 0},
        {&symbolic, 192.5, "invalid-config-dim", 0},
        {&symbolic, 192.0, "invalid-config-dim", 0},
        {&symbolic, "192", "invalid-config-dim", 0},
        {&symbolic, true, "invalid-config-dim", 0},
        {&fixed, absent, "", fixedWidth},
        {&fixed, fixedWidth, "", fixedWidth},
        {&fixed, fixedWidth + 1, "config-dim-mismatch", 0},
        {&fixed, "192", "invalid-config-dim", 0},
        {&fixedMask, maskWidth, "", maskWidth},
        {&fixedMask, 192, maskWidth == 192 ? "" : "config-dim-mismatch", maskWidth},
        {&noInput, absent, "", 0},
        {&noInput, "not a width", "", 0},
        {&noInput, 0, "", 0},
    };
    const auto tmp = std::filesystem::temp_directory_path() / "piper_onnx_io_kinds_width";
    int i = 0;
    for (const auto& row : rows) {
        const std::string label = row.c->at("name").get<std::string>() + " speaker_embedding_dim " +
                                  (row.dim.is_discarded() ? "absent" : row.dim.dump());
        SCOPED_TRACE(label);
        const std::string config = configWithDim(*row.c, row.dim, tmp, "w" + std::to_string(i++));
        const auto r = loadBothWays(kRoot + "/" + row.c->at("model").get<std::string>(), config);
        if (row.code.empty()) {
            EXPECT_EQ(r.loadVoiceError, "");
            EXPECT_EQ(r.width, row.width);
            EXPECT_EQ(r.createStatus, PIPER_PLUS_OK) << r.createError;
        } else {
            EXPECT_TRUE(startsWith(r.loadVoiceError, embeddingCode(row.code) + " ("))
                << "loadVoice: '" << r.loadVoiceError << "'";
            EXPECT_NE(r.createStatus, PIPER_PLUS_OK);
            EXPECT_FALSE(r.engineCreated);
            EXPECT_TRUE(startsWith(r.createError, embeddingCode(row.code) + " ("))
                << "piper_plus_get_last_error: '" << r.createError << "'";
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}

// The width from config.json reaches the warmup's zero vector, a synthesis
// without an embedding and the wrong-dim check: symbolic-embedding-width with
// speaker_embedding_dim 192 feeds 192 zeros and refuses 193 values (the
// fixture's expected_feed, checked by the feed tests above); here a config
// that says 300 makes the same graph get 300 zeros in the warmup and refuse
// 192 values, so the width comes from the config, not from a constant.
TEST(OnnxIoKinds, ConfigWidthReachesWarmupAndTheWidthCheck) {
    const json fixture = loadCases();
    const json& symbolic = caseNamed(fixture, "symbolic-embedding-width");
    const auto tmp = std::filesystem::temp_directory_path() / "piper_onnx_io_kinds_width300";
    const std::string config = configWithDim(symbolic, 300, tmp, "w300");
    LoadedCase lc;
    std::optional<piper::SpeakerId> speakerId;
    ASSERT_NO_THROW(piper::loadVoice(lc.config,
                                     kRoot + "/" + symbolic.at("model").get<std::string>(), config,
                                     lc.voice, speakerId, "cpu"));
    piper::initialize(lc.config);
    FeedRecorder rec;
    WarningCapture warnings;
    piper::warmupModel(lc.voice.session, 1);  // the graph needs 192: ORT refuses, logged
    const auto feeds = rec.stage("warmup");
    ASSERT_EQ(feeds.size(), 1u);
    ASSERT_EQ(feeds.front().count("speaker_embedding"), 1u);
    EXPECT_EQ(feeds.front().at("speaker_embedding").shape, (std::vector<int64_t>{1, 300}));

    lc.voice.synthesisConfig.speakerEmbedding = std::vector<float>(192, 0.05f);
    auto ids = fixtureIds(fixture);
    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    try {
        piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result);
        ADD_FAILURE() << "192 values must be refused for a width of 300";
    } catch (const std::exception& e) {
        EXPECT_TRUE(startsWith(e.what(), kWrongDim)) << e.what();
    }
    piper::terminate(lc.config);
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}

namespace {

json loadInvalidInputCases() {
    std::ifstream in(kRoot + "/tests/fixtures/onnx_io_kinds/invalid_input_cases.json",
                     std::ios::binary);
    if (!in) {
        throw std::runtime_error(
            "cannot open tests/fixtures/onnx_io_kinds/invalid_input_cases.json");
    }
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

bool appliesToCApi(const json& c) {
    for (const auto& r : c.at("applies_to"))
        if (r.get<std::string>() == "c_api") return true;
    return false;
}

struct CApiModel {
    // `configPath`: the config.json to load with (empty: the model's own).
    explicit CApiModel(const std::string& name, const std::string& configPath = {})
        : model(kRoot + "/tests/fixtures/onnx_io_kinds/" + name + ".onnx"),
          config(configPath.empty() ? model + ".json" : configPath) {
        PiperPlusConfig cfg{};
        cfg.model_path = model.c_str();
        cfg.config_path = config.c_str();
        status = piper_plus_create(&cfg, &engine);
    }
    ~CApiModel() { piper_plus_free(engine); }
    std::string model;
    std::string config;
    PiperPlusEngine* engine = nullptr;
    PiperPlusStatus status = PIPER_PLUS_ERR;
};

// The options of an api_cases `call`: speaker_id as given (the C API's
// default 0 when the call has none), "caller" as the caller embedding of the
// fixture's width (embedding_files.width).
PiperPlusSynthOptions apiCallOptions(const json& call, int64_t width,
                                     std::vector<float>& embeddingStorage) {
    PiperPlusSynthOptions opts = piper_plus_default_options();
    if (call.contains("speaker_id")) opts.speaker_id = call.at("speaker_id").get<int32_t>();
    if (call.contains("speaker_embedding")) {
        EXPECT_EQ(call.at("speaker_embedding"), "caller");
        embeddingStorage = callerEmbedding(width);
        opts.speaker_embedding = embeddingStorage.data();
        opts.speaker_embedding_dim = static_cast<int32_t>(embeddingStorage.size());
    }
    return opts;
}

}  // namespace

// docs/spec/onnx-io-signature.toml [runtime_feed.invalid_input]: every
// api_cases entry of tests/fixtures/onnx_io_kinds/invalid_input_cases.json
// that applies to c_api, through piper_plus_synthesize,
// piper_plus_synthesize_streaming and piper_plus_synth_start. A case with
// `config_text` loads that text as config.json; one of them with an error
// ([config_file.wrong_dtype], api-config-*) fails piper_plus_create itself
// with PIPER_PLUS_ERR_CONFIG, no engine, and piper_plus_get_last_error() the
// case's line_prefix, one space and "[<config path>]". Any other error case
// returns PIPER_PLUS_ERR_TEXT (the ABI's code for a speaker_id out of range)
// with piper_plus_get_last_error() starting with the case's line_prefix and no
// ORT run; a success case feeds `feed`. Each case first synthesizes with
// speaker_id 1 on the same engine (where the model has a second speaker), so
// a speaker_id of -1 ("not given") must give the default speaker 0, not the
// previous call's.
TEST(OnnxIoKinds, CApiInvalidInputCases) {
    const json fixture = loadInvalidInputCases();
    size_t checked = 0;
    for (const auto& c : fixture.at("api_cases")) {
        if (!appliesToCApi(c)) continue;
        const std::string id = c.at("id").get<std::string>();
        SCOPED_TRACE(id);
        const json& expect = c.at("expect");
        std::string configPath;
        if (c.contains("config_text")) {
            const auto dir = std::filesystem::temp_directory_path() / ("piper_c_api_" + id);
            std::filesystem::create_directories(dir);
            configPath = (dir / "config.json").string();
            // As written: parsing it again would turn 2.0 into 2.
            std::ofstream(configPath, std::ios::binary | std::ios::trunc)
                << c.at("config_text").get<std::string>();
        }
        CApiModel m(c.at("model").get<std::string>(), configPath);
        if (!configPath.empty() && !expect.contains("feed")) {
            EXPECT_EQ(m.status, PIPER_PLUS_ERR_CONFIG);
            EXPECT_EQ(m.engine, nullptr);
            EXPECT_EQ(std::string(piper_plus_get_last_error()),
                      expect.at("line_prefix").get<std::string>() + " [" + configPath + "]");
            ++checked;
            continue;
        }
        ASSERT_EQ(m.status, PIPER_PLUS_OK) << piper_plus_get_last_error();
        std::vector<float> embedding;
        const PiperPlusSynthOptions opts = apiCallOptions(
            c.at("call"), fixture.at("embedding_files").at("width").get<int64_t>(), embedding);

        // The previous call of the engine: speaker 1, which every model of
        // these cases accepts (num_speakers 2, or 1 with no upper bound).
        {
            PiperPlusSynthOptions previous = piper_plus_default_options();
            previous.speaker_id = 1;
            float* samples = nullptr;
            int32_t numSamples = 0;
            int32_t sampleRate = 0;
            ASSERT_EQ(piper_plus_synthesize(m.engine, kInlineText, &previous, &samples, &numSamples,
                                            &sampleRate),
                      PIPER_PLUS_OK)
                << piper_plus_get_last_error();
            piper_plus_free_audio(samples);
        }

        FeedRecorder rec;
        float* samples = nullptr;
        int32_t numSamples = 0;
        int32_t sampleRate = 0;
        const PiperPlusStatus st =
            piper_plus_synthesize(m.engine, kInlineText, &opts, &samples, &numSamples, &sampleRate);
        const std::string err = st == PIPER_PLUS_OK ? "" : piper_plus_get_last_error();
        const auto oneShotFeeds = rec.stage("synthesis");
        rec.runs.clear();
        Collected collected;
        const PiperPlusStatus streamSt = streamCollect(m.engine, kInlineText, opts, collected);
        const std::string streamErr = streamSt == PIPER_PLUS_OK ? "" : piper_plus_get_last_error();
        const auto streamFeeds = rec.stage("synthesis");
        piper_plus_free_audio(samples);

        if (expect.contains("feed")) {
            EXPECT_EQ(st, PIPER_PLUS_OK) << err;
            EXPECT_EQ(streamSt, PIPER_PLUS_OK) << streamErr;
            ASSERT_EQ(oneShotFeeds.size(), 1u);
            expectFeed(expect.at("feed"), oneShotFeeds.front());
            ASSERT_EQ(streamFeeds.size(), 1u);
            expectFeed(expect.at("feed"), streamFeeds.front());
        } else {
            const std::string want = expect.at("line_prefix").get<std::string>();
            EXPECT_EQ(st, PIPER_PLUS_ERR_TEXT);
            EXPECT_TRUE(startsWith(err, want)) << err;
            EXPECT_EQ(streamSt, PIPER_PLUS_ERR_TEXT);
            EXPECT_TRUE(startsWith(streamErr, want)) << streamErr;
            EXPECT_TRUE(oneShotFeeds.empty());
            EXPECT_TRUE(streamFeeds.empty());
            rec.runs.clear();
            EXPECT_EQ(piper_plus_synth_start(m.engine, kInlineText, &opts), PIPER_PLUS_ERR_TEXT);
            EXPECT_TRUE(startsWith(piper_plus_get_last_error(), want))
                << piper_plus_get_last_error();
            EXPECT_TRUE(rec.runs.empty());
        }
        ++checked;
    }
    EXPECT_GE(checked, 14u);
}

// piper_plus_set_language with a code the model's language_id_map lacks keeps
// PIPER_PLUS_ERR_TEXT and gives the contract line through
// piper_plus_get_last_error() (docs/spec/inference-input-contract.toml
// [language_id.error_codes], B-2 D9; it had no "piper-plus: " prefix).
TEST(OnnxIoKinds, CApiSetLanguageUnknownCodeIsTheContractLine) {
    CApiModel m("multilingual-prosody");
    ASSERT_EQ(m.status, PIPER_PLUS_OK) << piper_plus_get_last_error();
    EXPECT_EQ(piper_plus_set_language(m.engine, "de"), PIPER_PLUS_ERR_TEXT);
    EXPECT_TRUE(
        startsWith(piper_plus_get_last_error(), "piper-plus: language_id: unknown-language-code"))
        << piper_plus_get_last_error();
}

namespace {

// A copy of a fixture model's config after `patch` (a null value removes the
// key), as tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json writes
// its config_patch. Returns the config's path.
std::string patchedConfig(const std::string& model, const json& patch, const std::string& stem) {
    std::ifstream in(kRoot + "/tests/fixtures/onnx_io_kinds/" + model + ".onnx.json",
                     std::ios::binary);
    if (!in) throw std::runtime_error("cannot open the config of " + model);
    std::stringstream buf;
    buf << in.rdbuf();
    json config = json::parse(buf.str());
    for (auto it = patch.begin(); it != patch.end(); ++it) {
        if (it.value().is_null()) {
            config.erase(it.key());
        } else {
            config[it.key()] = it.value();
        }
    }
    const auto path =
        (std::filesystem::temp_directory_path() / ("piper_plus_b3_" + stem + ".onnx.json"))
            .string();
    std::ofstream(path, std::ios::binary) << config.dump();
    return path;
}

struct PatchedCApiModel {
    PatchedCApiModel(const std::string& name, const json& patch, const std::string& stem)
        : model(kRoot + "/tests/fixtures/onnx_io_kinds/" + name + ".onnx"),
          config(patchedConfig(name, patch, stem)) {
        PiperPlusConfig cfg{};
        cfg.model_path = model.c_str();
        cfg.config_path = config.c_str();
        status = piper_plus_create(&cfg, &engine);
    }
    ~PatchedCApiModel() {
        piper_plus_free(engine);
        std::filesystem::remove(config);
    }
    std::string model;
    std::string config;
    PiperPlusEngine* engine = nullptr;
    PiperPlusStatus status = PIPER_PLUS_ERR;
};

json loadJsonlLanguageIdCases() {
    std::ifstream in(kRoot + "/tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json",
                     std::ios::binary);
    if (!in) throw std::runtime_error("cannot open jsonl_language_id_cases.json");
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

}  // namespace

// Every config of tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json
// (num_speakers 0 or absent, num_languages 0, absent or disagreeing with the
// map, a sparse or empty map) loads through piper_plus_create
// (docs/spec/cli-flag-contract.toml [language_resolution] config_counts);
// before B-3 a config without num_speakers failed with nlohmann's
// "[json.exception.type_error.302]". An absent num_speakers reads as 1, and an
// empty language_id_map ({}) is no map (empty_map): no code has an index.
TEST(OnnxIoKinds, CApiLoadsEveryConfigOfTheLanguageIdCases) {
    const json cases = loadJsonlLanguageIdCases();
    size_t checked = 0;
    for (const auto& c : cases.at("cases")) {
        const std::string id = c.at("id").get<std::string>();
        SCOPED_TRACE(id);
        PatchedCApiModel m(c.at("model").get<std::string>(), c.at("config_patch"), id);
        ASSERT_EQ(m.status, PIPER_PLUS_OK) << piper_plus_get_last_error();
        const auto& patch = c.at("config_patch");
        if (patch.contains("num_speakers") && patch.at("num_speakers").is_null()) {
            EXPECT_EQ(piper_plus_num_speakers(m.engine), 1);
        }
        if (patch.contains("language_id_map") && patch.at("language_id_map").empty()) {
            EXPECT_EQ(piper_plus_language_id(m.engine, "en"), -1);
            const char* languages = piper_plus_available_languages(m.engine);
            EXPECT_TRUE(languages == nullptr || std::string(languages).empty())
                << (languages ? languages : "");
        }
        ++checked;
    }
    EXPECT_GE(checked, 31u);
}

// A library voice given a language code for a model without a map (or with
// an empty one) warns once per engine, whichever call gives the code
// ([language_resolution] library_no_map_warning: piper_plus_set_language
// warned on every call before B-3, piper_plus_phonemize once per process). A
// code no phonemizer reads ("xx") is PIPER_PLUS_ERR_TEXT with the contract
// line, as the CLI's text input (no_map_unknown_text_code), and leaves the
// engine's language as it was.
TEST(OnnxIoKinds, CApiCodeWithoutAMapWarnsOncePerEngine) {
    for (const json& patch :
         {json{{"num_languages", nullptr}}, json{{"language_id_map", json::object()}}}) {
        SCOPED_TRACE(patch.dump());
        WarningCapture warnings;
        for (int engineNo = 0; engineNo < 2; ++engineNo) {
            PatchedCApiModel m("lid-without-language-map", patch,
                               "no-map-warn-" + std::to_string(engineNo));
            ASSERT_EQ(m.status, PIPER_PLUS_OK) << piper_plus_get_last_error();
            EXPECT_EQ(piper_plus_set_language(m.engine, "en"), PIPER_PLUS_OK);
            EXPECT_EQ(piper_plus_set_language(m.engine, "pt-PT"), PIPER_PLUS_OK);
            PiperPlusPhonemeResult result{};
            EXPECT_EQ(piper_plus_phonemize(m.engine, "hello", "en", &result), PIPER_PLUS_OK)
                << piper_plus_get_last_error();

            EXPECT_EQ(piper_plus_set_language(m.engine, "xx"), PIPER_PLUS_ERR_TEXT);
            EXPECT_TRUE(startsWith(piper_plus_get_last_error(),
                                   "piper-plus: language_id: unknown-language-code ('xx'"))
                << piper_plus_get_last_error();
            EXPECT_EQ(piper_plus_phonemize(m.engine, "hello", "xx", &result), PIPER_PLUS_ERR_TEXT);
            EXPECT_TRUE(startsWith(piper_plus_get_last_error(),
                                   "piper-plus: language_id: unknown-language-code ('xx'"))
                << piper_plus_get_last_error();
        }
        // One line per engine: two engines, two lines.
        size_t lines = 0;
        std::istringstream in(warnings.text());
        for (std::string line; std::getline(in, line);) {
            lines += line.find("no language_id_map") != std::string::npos;
        }
        EXPECT_EQ(lines, 2u) << warnings.text();
    }
}

// speaker_embedding_mask is fed whenever the graph declares it, also without
// a speaker_embedding input: (1, 1) int64, 1 when the caller gives an
// embedding, else 0, as the training side's ort_utils.fill_declared_inputs
// and the Rust (engine.rs), Go (onnx_feed.go), C# and npm feeds do. No
// fixture model declares the mask alone, so the feed is read from
// conditioningFeedOf on a session with those input flags (before B-3 the mask
// was fed only inside the speaker_embedding + mask path, and such a graph got
// "Required inputs missing").
TEST(OnnxIoKinds, MaskWithoutEmbeddingIsFed) {
    piper::ModelSession session;
    session.hasSpeakerEmbeddingMask = true;
    piper::InferenceInputs inputs;
    inputs.phonemeIds = {1, 8, 9, 10, 2};

    auto feed = piper::conditioningFeedOf(inputs, session);
    ASSERT_EQ(feed.count("speaker_embedding_mask"), 1u);
    EXPECT_EQ(feed.count("speaker_embedding"), 0u);
    const auto& mask = feed.at("speaker_embedding_mask");
    EXPECT_EQ(mask.dtype, "int64");
    EXPECT_EQ(mask.shape, (std::vector<int64_t>{1, 1}));
    EXPECT_EQ(mask.ints, (std::vector<int64_t>{0}));

    // A graph without the mask gets none.
    piper::ModelSession none;
    EXPECT_EQ(piper::conditioningFeedOf(inputs, none).count("speaker_embedding_mask"), 0u);

    // speaker_embedding + mask (Issue #426): both, mask 0 without an embedding
    // and 1 with one.
    piper::ModelSession both;
    both.hasSpeakerEmbeddingInput = true;
    both.hasSpeakerEmbeddingMask = true;
    both.speakerEmbeddingDim = 4;
    feed = piper::conditioningFeedOf(inputs, both);
    EXPECT_EQ(feed.at("speaker_embedding").shape, (std::vector<int64_t>{1, 4}));
    EXPECT_EQ(feed.at("speaker_embedding_mask").ints, (std::vector<int64_t>{0}));
    inputs.speakerEmbedding = {0.1f, 0.2f, 0.3f, 0.4f};
    feed = piper::conditioningFeedOf(inputs, both);
    EXPECT_EQ(feed.at("speaker_embedding_mask").ints, (std::vector<int64_t>{1}));
}

// The loaded session records the mask the graph declares
// (fixture-426-sid-mask: speaker_embedding + mask; multilingual-prosody:
// neither).
TEST(OnnxIoKinds, SessionRecordsTheDeclaredMask) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        if (expectsLoadError(c)) continue;
        SCOPED_TRACE(c.at("name").get<std::string>());
        LoadedCase loaded;
        loadCase(c, loaded);
        EXPECT_EQ(loaded.voice.session.hasSpeakerEmbeddingMask,
                  c.at("inputs").contains("speaker_embedding_mask"));
    }
}
