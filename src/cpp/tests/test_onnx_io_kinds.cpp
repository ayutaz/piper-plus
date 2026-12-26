/**
 * Test: the C++ runtime feeds each kind of exported ONNX graph exactly the
 * inputs it declares, and reads the audio output by name as float32.
 *
 * Contract: docs/spec/onnx-io-signature.toml [runtime_feed].
 * Cases:    tests/fixtures/onnx_io_kinds/cases.json (one small ONNX + config
 *           per model kind, built by build_fixtures.py from export_onnx.py).
 *
 * Every case goes through the production entry points:
 *   - warmupModel()         (run by the CLI and by piper_plus_create)
 *   - phonemeIdsToAudio()   (int16 path: CLI JSONL / phoneme ids input)
 *   - phonemesToAudioFloat() (float path: the C API synthesis loop)
 *   - piper_plus_create()   (C API, which always warms up)
 * A case with expect = "audio" must produce audio; expect = "error" (an FP16
 * audio output) must fail with a message starting with the contract's
 * audio_dtype_error instead of reinterpreting the bytes as float32.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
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
// docs/spec/onnx-io-signature.toml [runtime_feed].audio_dtype_error
const std::string kWrongDtype = "piper-plus: output: wrong-dtype";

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

std::optional<int64_t> declaredEmbeddingDim(const json& c) {
    if (!c.contains("speaker_embedding_dim") || c.at("speaker_embedding_dim").is_null()) {
        return std::nullopt;
    }
    return c.at("speaker_embedding_dim").get<int64_t>();
}

}  // namespace

// The session learns the speaker_embedding width from the graph for every
// kind that declares it (zero-shot without a mask as well as the mask kinds),
// and the durations output by name.
TEST(OnnxIoKinds, SessionReadsDeclaredSignature) {
    const json fixture = loadCases();
    ASSERT_FALSE(fixture.at("cases").empty());
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        const auto& inputs = c.at("inputs");
        const auto& session = lc.voice.session;
        EXPECT_EQ(session.hasMultiSpeaker, inputs.contains("sid"));
        EXPECT_EQ(session.hasLidInput, inputs.contains("lid"));
        EXPECT_EQ(session.hasProsodyInput, inputs.contains("prosody_features"));
        const bool hasEmb = inputs.contains("speaker_embedding");
        const bool hasMask = inputs.contains("speaker_embedding_mask");
        EXPECT_EQ(session.hasSpeakerEmbeddingInput, hasEmb && hasMask);
        EXPECT_EQ(session.hasSpeakerEmbedding, hasEmb && !hasMask);
        if (auto dim = declaredEmbeddingDim(c); hasEmb && dim) {
            EXPECT_EQ(session.speakerEmbeddingDim, *dim);
        }
        EXPECT_EQ(session.hasDurationOutput, c.at("outputs").contains("durations"));
        piper::terminate(lc.config);
    }
}

// warmupModel() feeds the declared inputs (zero embedding of the graph width,
// mask 0, sid / lid 0) and completes both runs for every kind.
TEST(OnnxIoKinds, WarmupCompletesForEveryKind) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        EXPECT_EQ(piper::warmupModel(lc.voice.session, 2), 2);
        piper::terminate(lc.config);
    }
}

// int16 path (synthesize): phoneme ids from the fixture, no embedding given.
TEST(OnnxIoKinds, PhonemeIdsToAudioInt16) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        auto ids = fixtureIds(fixture);
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        if (expectsAudio(c)) {
            EXPECT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result));
            EXPECT_FALSE(audio.empty());
        } else {
            try {
                piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result);
                ADD_FAILURE() << "expected " << kWrongDtype << ", got " << audio.size()
                              << " samples";
            } catch (const std::exception& e) {
                EXPECT_TRUE(startsWith(e.what(), kWrongDtype)) << e.what();
            }
        }
        piper::terminate(lc.config);
    }
}

// float path (synthesizeFloat), the one the C API synthesis goes through.
TEST(OnnxIoKinds, PhonemesToAudioFloat) {
    const json fixture = loadCases();
    // 1-character keys of the fixture's phoneme_id_map (a..g = ids 4..10).
    const std::vector<piper::Phoneme> phonemes = {U'a', U'b', U'c', U'd', U'e', U'f', U'g'};
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        std::vector<float> audio;
        piper::SynthesisResult result;
        if (expectsAudio(c)) {
            EXPECT_NO_THROW(
                piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr, audio, result));
            EXPECT_FALSE(audio.empty());
            for (float s : audio) {
                ASSERT_TRUE(std::isfinite(s));
            }
        } else {
            try {
                piper::phonemesToAudioFloat(lc.config, lc.voice, phonemes, nullptr, audio, result);
                ADD_FAILURE() << "expected " << kWrongDtype << ", got " << audio.size()
                              << " samples";
            } catch (const std::exception& e) {
                EXPECT_TRUE(startsWith(e.what(), kWrongDtype)) << e.what();
            }
        }
        piper::terminate(lc.config);
    }
}

// With an embedding of the graph width the kinds that declare
// speaker_embedding synthesize; for a mask kind the embedding is fed with
// mask 1, so the audio differs from the zero fallback (mask 0) at
// deterministic scales.
TEST(OnnxIoKinds, EmbeddingOfGraphWidthIsFed) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const auto dim = declaredEmbeddingDim(c);
        if (!dim || !c.at("inputs").contains("speaker_embedding") || !expectsAudio(c)) {
            continue;
        }
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        lc.voice.synthesisConfig.noiseScale = 0.0f;
        lc.voice.synthesisConfig.noiseW = 0.0f;

        auto ids = fixtureIds(fixture);
        std::vector<int16_t> fallback;
        piper::SynthesisResult r1;
        ASSERT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, fallback, r1));

        std::vector<float> emb(static_cast<size_t>(*dim));
        for (size_t i = 0; i < emb.size(); ++i) {
            emb[i] = (i % 2 == 0 ? 1.0f : -1.0f) / std::sqrt(static_cast<float>(emb.size()));
        }
        lc.voice.synthesisConfig.speakerEmbedding = emb;
        ids = fixtureIds(fixture);
        std::vector<int16_t> withEmb;
        piper::SynthesisResult r2;
        ASSERT_NO_THROW(piper::phonemeIdsToAudio(lc.config, lc.voice, ids, withEmb, r2));
        EXPECT_FALSE(withEmb.empty());
        if (c.at("inputs").contains("speaker_embedding_mask")) {
            const bool differs = fallback != withEmb;  // a bool: no sample dump on failure
            EXPECT_TRUE(differs) << "embedding with mask=1 must change the audio";
        }
        piper::terminate(lc.config);
    }
}

// An embedding whose length is not the graph width is an error at the core
// (C API) entry, never a silent zero fallback with mask 0.
TEST(OnnxIoKinds, EmbeddingOfWrongWidthIsRejected) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const auto dim = declaredEmbeddingDim(c);
        if (!dim || !c.at("inputs").contains("speaker_embedding") || !expectsAudio(c)) {
            continue;
        }
        SCOPED_TRACE(name);
        LoadedCase lc;
        loadCase(c, lc);
        // 192 for a 256-wide graph, 256 for a 192-wide one.
        const size_t wrong = *dim == 192 ? 256 : 192;
        lc.voice.synthesisConfig.speakerEmbedding = std::vector<float>(wrong, 0.1f);
        auto ids = fixtureIds(fixture);
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        try {
            piper::phonemeIdsToAudio(lc.config, lc.voice, ids, audio, result);
            ADD_FAILURE() << "an embedding of " << wrong << " values for a " << *dim
                          << "-wide graph must be rejected";
        } catch (const std::exception& e) {
            EXPECT_TRUE(startsWith(e.what(), "piper-plus: speaker_embedding:")) << e.what();
        }
        piper::terminate(lc.config);
    }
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

// C API one-shot and streaming synthesis: an inline phoneme block of the
// fixture's 1-character phoneme_id_map keys, so no G2P is needed. Audio for
// every kind, PIPER_PLUS_ERR with the wrong-dtype message for an FP16 output.
TEST(OnnxIoKinds, CApiSynthesizeEveryKind) {
    const json fixture = loadCases();
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const std::string model = kRoot + "/" + c.at("model").get<std::string>();
        const std::string config = kRoot + "/" + c.at("config").get<std::string>();
        PiperPlusConfig cfg{};
        cfg.model_path = model.c_str();
        cfg.config_path = config.c_str();
        PiperPlusEngine* engine = nullptr;
        ASSERT_EQ(piper_plus_create(&cfg, &engine), PIPER_PLUS_OK) << piper_plus_get_last_error();
        PiperPlusSynthOptions opts = piper_plus_default_options();
        if (c.contains("language_id") && !c.at("language_id").is_null()) {
            opts.language_id = c.at("language_id").get<int32_t>();
        }
        const char* text = "[[ a b c d e f g ]]";

        float* samples = nullptr;
        int32_t numSamples = 0;
        int32_t sampleRate = 0;
        const PiperPlusStatus st =
            piper_plus_synthesize(engine, text, &opts, &samples, &numSamples, &sampleRate);

        struct Collected {
            size_t samples = 0;
        } collected;
        const PiperPlusStatus streamSt = piper_plus_synthesize_streaming(
            engine, text, &opts,
            [](const float*, int32_t n, int32_t, void* user) {
                static_cast<Collected*>(user)->samples += static_cast<size_t>(n);
            },
            &collected);
        const std::string streamErr = streamSt == PIPER_PLUS_OK ? "" : piper_plus_get_last_error();

        if (expectsAudio(c)) {
            EXPECT_EQ(st, PIPER_PLUS_OK) << piper_plus_get_last_error();
            EXPECT_GT(numSamples, 0);
            EXPECT_EQ(streamSt, PIPER_PLUS_OK) << streamErr;
            EXPECT_GT(collected.samples, 0u);
        } else {
            EXPECT_NE(st, PIPER_PLUS_OK);
            EXPECT_EQ(samples, nullptr);
            EXPECT_TRUE(startsWith(piper_plus_get_last_error(), kWrongDtype))
                << piper_plus_get_last_error();
            EXPECT_NE(streamSt, PIPER_PLUS_OK);
            EXPECT_TRUE(startsWith(streamErr, kWrongDtype)) << streamErr;
        }
        piper_plus_free_audio(samples);
        piper_plus_free(engine);
    }
}
