/**
 * test_rms_trim_entry.cpp -- the RMS silence trim through the real entry
 * points (issue #1084).
 *
 * trimSilenceInt16 / trimSilenceFloat are the Strategy A post-trim for models
 * WITHOUT a `durations` output. The in-tree fixture model declares that
 * output, so synthesize() / synthesizeFloat() never reach them through a
 * model-driven test. ModelSession::hasDurationOutput is a public field, and
 * with it cleared synthesize() asks ORT for "output" only and takes the
 * `haveDurations == false` branch -- exactly what a durations-less model does.
 *
 * The decoder is made deterministic with noise_scale = noise_w = 0 (the
 * RandomNormalLike nodes are multiplied by them), so two inferences of the
 * same ids give the same samples. That lets the test obtain the untrimmed
 * audio of a padded unit: feeding the already padded ids (>= MIN_PHONEME_IDS)
 * runs no padding and, without durations, no trim. The trimmed unit must then
 * be exactly trimSilenceInt16 of that raw audio -- the helper whose ranges
 * tests/fixtures/short_text/rms_trim_cases.json pins (test_short_text_contract).
 *
 * The float path (synthesizeFloat, used by the C API iterator) has no ids
 * entry point, so it is compared with the int16 path for the same phonemes:
 * the RMS trim decides on the int16 values, so both must keep the same range.
 *
 * Requires test/models/multilingual-test-medium.onnx; auto-skips if absent
 * (the anti-vacuity gate lives in test_synthesize_append_scope.cpp).
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "piper.hpp"
#include "trim_helpers.hpp"

namespace fs = std::filesystem;

namespace {

constexpr std::size_t kPrefixCount = 777;

int16_t prefixAt(std::size_t i) { return static_cast<int16_t>((i * 37) % 30000 - 15000); }

std::string findModel() {
    const std::vector<std::string> searchPaths = {
        "test/models/multilingual-test-medium.onnx",
        "../test/models/multilingual-test-medium.onnx",
        "../../test/models/multilingual-test-medium.onnx",
    };
    for (const auto& path : searchPaths) {
        if (fs::exists(path) && fs::exists(path + ".json")) {
            return path;
        }
    }
    return {};
}

}  // namespace

class RmsTrimEntryTest : public ::testing::Test {
   protected:
    piper::PiperConfig config;
    piper::Voice voice;
    bool loaded = false;

    void SetUp() override {
        const std::string model = findModel();
        if (model.empty()) {
            GTEST_SKIP() << "Test model not found; skipping RMS trim entry tests";
        }
        std::optional<piper::SpeakerId> speakerId;
        loadVoice(config, model, model + ".json", voice, speakerId, "cpu");
        piper::initialize(config);
        loaded = true;

        if (!voice.modelConfig.languageIdMap || voice.modelConfig.languageIdMap->count("es") == 0) {
            GTEST_SKIP() << "fixture model declares no 'es' language id";
        }
        voice.synthesisConfig.languageId = voice.modelConfig.languageIdMap->at("es");
        voice.synthesisConfig.noiseScale = 0.0f;
        voice.synthesisConfig.noiseW = 0.0f;
        voice.synthesisConfig.sentenceSilenceSeconds = 0.0f;
        // Behave like a model without a `durations` output.
        voice.session.hasDurationOutput = false;
    }

    void TearDown() override {
        if (loaded) {
            piper::terminate(config);
        }
    }

    std::vector<piper::Phoneme> phonemesOf(const std::string& text) {
        piper::PhonemizeResult phonResult;
        piper::phonemizeText(voice, text, phonResult);
        if (phonResult.phonemes.empty()) {
            return {};
        }
        return phonResult.phonemes.front();
    }

    std::vector<piper::PhonemeId> idsOf(const std::vector<piper::Phoneme>& phonemes) {
        auto idConfig = piper::phonemeIdConfigFor(voice.phonemizeConfig);
        std::vector<piper::PhonemeId> ids;
        std::map<piper::Phoneme, std::size_t> missing;
        piper::phonemes_to_ids(phonemes, idConfig, ids, missing);
        return ids;
    }
};

TEST_F(RmsTrimEntryTest, PaddedInt16UnitIsTheHelperTrimOfTheRawAudio) {
    const auto ids = idsOf(phonemesOf("Sol"));
    ASSERT_GE(ids.size(), 5u) << "body below MIN_BODY_FOR_STRATEGY_A: no padding";
    ASSERT_LT(ids.size(), static_cast<std::size_t>(piper::MIN_PHONEME_IDS))
        << "no padding would be applied, so no trim runs";

    // The ids synthesize() builds internally for this short input.
    std::vector<piper::PhonemeId> padded = ids;
    ASSERT_TRUE(piper::padPhonemeIds(padded, piper::SHORT_TEXT_PAD_ID));
    ASSERT_GE(padded.size(), static_cast<std::size_t>(piper::MIN_PHONEME_IDS));

    // Raw audio: already padded ids are not padded again, and without
    // durations nothing trims them.
    std::vector<int16_t> raw;
    {
        auto in = padded;
        piper::SynthesisResult r;
        piper::phonemeIdsToAudio(config, voice, in, raw, r);
    }
    std::vector<int16_t> rawAgain;
    {
        auto in = padded;
        piper::SynthesisResult r;
        piper::phonemeIdsToAudio(config, voice, in, rawAgain, r);
    }
    ASSERT_EQ(raw, rawAgain) << "decoder not deterministic with zero noise; "
                                "the comparison below would be meaningless";
    ASSERT_GT(static_cast<int>(raw.size()), piper::TRIM_MIN_SAMPLES)
        << "raw unit too short for the RMS trim to do anything";

    std::vector<int16_t> expectedUnit = raw;
    piper::trimSilenceInt16(expectedUnit);

    // Padded + trimmed, appended after a caller prefix (issue #655 scope).
    std::vector<int16_t> audio;
    for (std::size_t i = 0; i < kPrefixCount; ++i) audio.push_back(prefixAt(i));
    piper::SynthesisResult result;
    {
        auto in = ids;
        piper::phonemeIdsToAudio(config, voice, in, audio, result);
    }

    ASSERT_GE(audio.size(), kPrefixCount);
    for (std::size_t i = 0; i < kPrefixCount; ++i) {
        ASSERT_EQ(audio[i], prefixAt(i)) << "caller prefix sample " << i << " changed";
    }
    const std::vector<int16_t> unit(audio.begin() + kPrefixCount, audio.end());
    EXPECT_EQ(unit.size(), expectedUnit.size())
        << "raw " << raw.size() << " samples; the helper keeps " << expectedUnit.size()
        << ", synthesize() kept " << unit.size();
    EXPECT_TRUE(unit == expectedUnit);
    EXPECT_NEAR(result.audioSeconds,
                static_cast<double>(unit.size()) / voice.synthesisConfig.sampleRate,
                1.0 / voice.synthesisConfig.sampleRate);
    // Report whether this input actually exercised a cut (not asserted: the
    // pad tokens of a given model may or may not decode to silence).
    RecordProperty("raw_samples", static_cast<int>(raw.size()));
    RecordProperty("kept_samples", static_cast<int>(unit.size()));
}

TEST_F(RmsTrimEntryTest, FloatPathKeepsTheSameRangeAsInt16Path) {
    const auto phonemes = phonemesOf("Sol");
    const auto ids = idsOf(phonemes);
    ASSERT_GE(ids.size(), 5u);
    ASSERT_LT(ids.size(), static_cast<std::size_t>(piper::MIN_PHONEME_IDS));

    std::vector<int16_t> i16;
    piper::SynthesisResult r16;
    piper::phonemesToAudio(config, voice, phonemes, i16, r16);

    std::vector<float> f32;
    piper::SynthesisResult rf;
    piper::phonemesToAudioFloat(config, voice, phonemes, nullptr, f32, rf);

    ASSERT_FALSE(i16.empty());
    ASSERT_EQ(f32.size(), i16.size())
        << "the float path kept a different range than the int16 path";
    for (std::size_t i = 0; i < f32.size(); ++i) {
        const int diff = static_cast<int>(piper::audioSampleToInt16(f32[i], piper::kMaxWavValue)) -
                         static_cast<int>(i16[i]);
        ASSERT_LE(std::abs(diff), 1) << "sample " << i << " is not the same audio";
    }
}
