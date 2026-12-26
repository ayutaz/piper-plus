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

// The session learns the speaker_embedding width from the graph (192 when the
// axis is symbolic) for every kind that declares it, and the outputs by name.
// No config stops a model from loading (config_gates_load = false).
TEST(OnnxIoKinds, SessionReadsDeclaredSignature) {
    const json fixture = loadCases();
    ASSERT_EQ(fixture.at("schema_version").get<int>(), 2);
    ASSERT_EQ(fixture.at("cases").size(), 12u);
    for (const auto& c : fixture.at("cases")) {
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

// lid is the caller's language id whatever the config's num_languages says
// (docs/spec/onnx-io-signature.toml [runtime_feed].lid, config_gates_load =
// false): not replaced by 0 when the config has no num_languages
// (lid-without-language-map, lid 1) or a smaller one (num_languages 2, lid 4
// on a 6-language graph), on the core int16 / float paths and the C API.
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
    };
    const auto tmp = std::filesystem::temp_directory_path() / "piper_onnx_io_kinds_lid";
    const std::vector<Target> targets = {
        {kRoot + "/" + c->at("model").get<std::string>(),
         kRoot + "/" + c->at("config").get<std::string>(), 1},
        {kRoot + "/test/models/multilingual-test-medium.onnx", sixLangConfigSayingTwoLanguages(tmp),
         4},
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
            EXPECT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result));
            std::vector<float> faudio;
            EXPECT_NO_THROW(piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr,
                                                        faudio, result));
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
            EXPECT_EQ(piper_plus_synthesize(engine, kInlineText, &opts, &samples, &numSamples,
                                            &sampleRate),
                      PIPER_PLUS_OK)
                << piper_plus_get_last_error();
            EXPECT_GT(numSamples, 0);
            EXPECT_EQ(fedLid(rec.stage("synthesis")), (std::vector<int64_t>{t.lid}));
            piper_plus_free_audio(samples);
            piper_plus_free(engine);
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}
