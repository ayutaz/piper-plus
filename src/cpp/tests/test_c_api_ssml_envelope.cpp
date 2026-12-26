/**
 * test_c_api_ssml_envelope.cpp — the C API streaming entry keeps an SSML
 * document as one unit (Issue #1080, docs/spec/ssml-contract.toml
 * [ssml_envelope]).
 *
 * piper_plus_synth_start split its text into sentences with no SSML check,
 * so `<speak>A. B.</speak>` became the two units `<speak>A.` and
 * `B.</speak>` and the tags were read out as text. The units now come from
 * piper::ssml::splitKeepingSsml: an envelope (leading Unicode White_Space,
 * then the lowercase `<speak` followed by White_Space, `>` or `/`) is one unit
 * synthesized as SSML, anything else is split into sentences as before.
 *
 * Cases: `envelope_cases` of tests/fixtures/ssml/contract.json, read here
 * directly. whole_unit=true -> synth_next yields exactly one chunk;
 * whole_unit=false -> two or more (every case's body is two sentences).
 * A case whose text holds a control character (`leading_info_separator`,
 * U+001C) is checked against what synth_start sees after the input-sanitize
 * contract removed it: `<speak>A. B.</speak>`, one unit.
 * piper_plus_synthesize_streaming is driven by synth_start / synth_next, so it
 * is checked the same way.
 *
 * The one-shot piper_plus_synthesize read an SSML document as plain text too
 * (tags spoken, no <break> silence). It now detects SSML with
 * piper::ssml::isSsml, synthesizes it per segment, and rejects a document over
 * the size limit with PIPER_PLUS_ERR_TEXT; one `synthesis_cases` entry checks
 * the break and final sentence silence sample counts.
 *
 * Requires the test model at test/models/multilingual-test-medium.onnx.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../json.hpp"
#include "../ssml.hpp"
#include "../text_sanitize.hpp"
#include "piper_plus.h"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;

const std::string kRoot = PIPER_PLUS_SOURCE_DIR;

json loadSsmlFixture() {
    std::ifstream in(kRoot + "/tests/fixtures/ssml/contract.json", std::ios::binary);
    if (!in) throw std::runtime_error("cannot open tests/fixtures/ssml/contract.json");
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

class CApiSsmlEnvelope : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        const std::string model = kRoot + "/test/models/multilingual-test-medium.onnx";
        PiperPlusConfig config = {};
        config.model_path = model.c_str();
        config.provider = "cpu";
        config.num_threads = 1;
        if (piper_plus_create(&config, &engine_) != PIPER_PLUS_OK) {
            engine_ = nullptr;
            return;
        }
        opts_ = piper_plus_default_options();
        opts_.noise_scale = 0.0f;
        opts_.noise_w = 0.0f;
        opts_.language_id = piper_plus_language_id(engine_, "es");
    }
    static void TearDownTestSuite() {
        piper_plus_free(engine_);
        engine_ = nullptr;
    }
    void SetUp() override {
        ASSERT_NE(engine_, nullptr) << piper_plus_get_last_error();
        ASSERT_GE(opts_.language_id, 0);
    }

    // Number of non-empty chunks synth_next yields for `text`.
    static int streamedChunks(const std::string& text) {
        const PiperPlusStatus start = piper_plus_synth_start(engine_, text.c_str(), &opts_);
        EXPECT_EQ(start, PIPER_PLUS_OK) << piper_plus_get_last_error();
        if (start != PIPER_PLUS_OK) return -1;
        int chunks = 0;
        PiperPlusAudioChunk chunk{};
        while (true) {
            const PiperPlusStatus rc = piper_plus_synth_next(engine_, &chunk);
            if (rc != PIPER_PLUS_OK && rc != PIPER_PLUS_DONE) {
                ADD_FAILURE() << "synth_next: " << piper_plus_get_last_error();
                return -1;
            }
            if (chunk.num_samples > 0) ++chunks;
            if (rc == PIPER_PLUS_DONE) break;
        }
        return chunks;
    }

    static inline PiperPlusEngine* engine_ = nullptr;
    static inline PiperPlusSynthOptions opts_{};
};

TEST_F(CApiSsmlEnvelope, FixtureEnvelopeCasesThroughSynthStart) {
    const json root = loadSsmlFixture();
    const json& cases = root["envelope_cases"];
    ASSERT_TRUE(cases.is_array()) << "fixture has no \"envelope_cases\" array";
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        const std::string id = c["id"].get<std::string>();
        const std::string text = c["text"].get<std::string>();
        const bool wholeUnit = c["whole_unit"].get<bool>();
        SCOPED_TRACE("envelope case id=" + id);
        // The helper the entry uses agrees with the fixture.
        EXPECT_EQ(piper::ssml::isSsmlEnvelope(text), wholeUnit) << "case " << id;
        const int chunks = streamedChunks(text);
        if (piper::stripControlChars(text) != text) {
            // synth_start removes Unicode Cc before it splits
            // (docs/spec/input-sanitize-contract.toml), so a leading U+001C
            // is gone by the time the envelope is checked: the entry sees
            // `<speak>A. B.</speak>` and keeps it whole.
            EXPECT_TRUE(piper::ssml::isSsmlEnvelope(piper::stripControlChars(text)))
                << "case " << id;
            EXPECT_EQ(chunks, 1) << "case " << id;
        } else if (wholeUnit) {
            EXPECT_EQ(chunks, 1) << "case " << id << ": the SSML document was cut";
        } else {
            EXPECT_GE(chunks, 2) << "case " << id << ": plain text was not split";
        }
    }
}

// The callback API runs on synth_start / synth_next: one callback for the
// whole document.
TEST_F(CApiSsmlEnvelope, SynthesizeStreamingDeliversOneChunk) {
    struct Count {
        int calls = 0;
    } count;
    auto cb = [](const float*, int32_t numSamples, int32_t, void* user) {
        if (numSamples > 0) ++static_cast<Count*>(user)->calls;
    };
    const PiperPlusStatus rc = piper_plus_synthesize_streaming(
        engine_, "<speak>Hola. <break time=\"100ms\"/>Adios.</speak>", &opts_, cb, &count);
    ASSERT_TRUE(rc == PIPER_PLUS_OK || rc == PIPER_PLUS_DONE) << piper_plus_get_last_error();
    EXPECT_EQ(count.calls, 1);
}

// An SSML document over the size limit is rejected by synth_start with
// PIPER_PLUS_ERR_TEXT, and the engine stays usable.
TEST_F(CApiSsmlEnvelope, OversizedSsmlIsRejectedBySynthStart) {
    const std::string open = "<speak>";
    const std::string close = "</speak>";
    const std::string text =
        open + std::string(piper::ssml::kMaxSsmlCodePoints - open.size() - close.size() + 1, 'a') +
        close;
    EXPECT_EQ(piper_plus_synth_start(engine_, text.c_str(), &opts_), PIPER_PLUS_ERR_TEXT);
    const std::string error = piper_plus_get_last_error();
    EXPECT_NE(error.find("SSML input too large"), std::string::npos) << error;
    EXPECT_EQ(streamedChunks("<speak>Hola.</speak>"), 1);
}

// One-shot synthesis of `text` with `opts`; returns the samples.
std::vector<float> oneShot(PiperPlusEngine* engine, const std::string& text,
                           const PiperPlusSynthOptions& opts, PiperPlusStatus* status = nullptr) {
    float* samples = nullptr;
    int32_t n = 0;
    int32_t sr = 0;
    const PiperPlusStatus rc =
        piper_plus_synthesize(engine, text.c_str(), &opts, &samples, &n, &sr);
    if (status) *status = rc;
    std::vector<float> out;
    if (rc == PIPER_PLUS_OK && samples) out.assign(samples, samples + n);
    piper_plus_free_audio(samples);
    return out;
}

// piper_plus_synthesize reads an SSML document as SSML (#1080): the tags are
// not spoken. A one-segment document is the plain text plus the one final
// sentence silence, so it has exactly the plain one-shot's length; reading
// `<speak>` / `</speak>` as text would make it longer.
TEST_F(CApiSsmlEnvelope, OneShotDoesNotReadTags) {
    PiperPlusStatus rc = PIPER_PLUS_ERR;
    const std::vector<float> plain = oneShot(engine_, "Hola.", opts_, &rc);
    ASSERT_EQ(rc, PIPER_PLUS_OK) << piper_plus_get_last_error();
    const std::vector<float> ssml = oneShot(engine_, "<speak>Hola.</speak>", opts_, &rc);
    ASSERT_EQ(rc, PIPER_PLUS_OK) << piper_plus_get_last_error();
    ASSERT_FALSE(plain.empty());
    EXPECT_EQ(ssml.size(), plain.size());
}

// One `synthesis_cases` entry through the one-shot entry: the segments are
// synthesized without sentence silence, the <break> adds
// round_half_even(30 ms * 22050) = 662 samples, and the final sentence
// silence round_half_even(0.2 * 22050) = 4410 comes once at the end.
TEST_F(CApiSsmlEnvelope, OneShotSynthesisCaseBreakSamples) {
    const json root = loadSsmlFixture();
    const json* found = nullptr;
    for (const auto& c : root["synthesis_cases"]) {
        if (c["id"] == "break_30ms_rounds_up") found = &c;
    }
    ASSERT_NE(found, nullptr) << "fixture has no synthesis case break_30ms_rounds_up";
    const json& c = *found;
    const std::string ssmlText = c["ssml"].get<std::string>();
    const json& expected = c["expected"];
    ASSERT_EQ(expected.size(), 4u);
    const std::string first = expected[0]["speech"].get<std::string>();
    const std::size_t breakSamples = expected[1]["silence"].get<std::size_t>();
    const std::string second = expected[2]["speech"].get<std::string>();
    const std::size_t tailSamples = expected[3]["silence"].get<std::size_t>();

    PiperPlusSynthOptions noSilence = opts_;
    noSilence.sentence_silence_sec = 0.0f;
    PiperPlusStatus rc = PIPER_PLUS_ERR;
    const std::vector<float> a = oneShot(engine_, first, noSilence, &rc);
    ASSERT_EQ(rc, PIPER_PLUS_OK) << piper_plus_get_last_error();
    const std::vector<float> b = oneShot(engine_, second, noSilence, &rc);
    ASSERT_EQ(rc, PIPER_PLUS_OK) << piper_plus_get_last_error();
    ASSERT_FALSE(a.empty());
    ASSERT_FALSE(b.empty());

    PiperPlusSynthOptions withSilence = opts_;
    withSilence.sentence_silence_sec = c["sentence_silence"].get<float>();
    ASSERT_EQ(c["sample_rate"].get<int>(), 22050);
    const std::vector<float> ssml = oneShot(engine_, ssmlText, withSilence, &rc);
    ASSERT_EQ(rc, PIPER_PLUS_OK) << piper_plus_get_last_error();
    ASSERT_EQ(ssml.size(), a.size() + breakSamples + b.size() + tailSamples);
    for (std::size_t i = a.size(); i < a.size() + breakSamples; ++i) {
        ASSERT_EQ(ssml[i], 0.0f) << "break sample " << i;
    }
    for (std::size_t i = ssml.size() - tailSamples; i < ssml.size(); ++i) {
        ASSERT_EQ(ssml[i], 0.0f) << "tail sample " << i;
    }
}

// The one-shot entry rejects an SSML document over the size limit with
// PIPER_PLUS_ERR_TEXT and the parser's message.
TEST_F(CApiSsmlEnvelope, OversizedSsmlIsRejectedByOneShot) {
    const std::string open = "<speak>";
    const std::string close = "</speak>";
    const std::string text =
        open + std::string(piper::ssml::kMaxSsmlCodePoints - open.size() - close.size() + 1, 'a') +
        close;
    PiperPlusStatus rc = PIPER_PLUS_OK;
    oneShot(engine_, text, opts_, &rc);
    EXPECT_EQ(rc, PIPER_PLUS_ERR_TEXT);
    const std::string error = piper_plus_get_last_error();
    EXPECT_NE(error.find("SSML input too large"), std::string::npos) << error;
}

}  // namespace
