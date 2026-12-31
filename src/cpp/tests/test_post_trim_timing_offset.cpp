// test_post_trim_timing_offset.cpp -- the phoneme timing of one trimmed
// inference points into the audio the caller receives (issue #1447).
//
// Contract: docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset]
// Fixture:  tests/fixtures/phoneme_timing/post_trim_offset_cases.json
//           (scripts/regenerate_post_trim_timing_fixture.py computes the
//           expected values from the contract's formulas, not from a runtime)
//
// Strategy A feeds [BOS, PAD x front, body, PAD x back, EOS] and the
// durations-based post-trim cuts BOS + the front pads from the START of the
// unit's audio. The cursor walk counts positions in the MODEL's audio, so
// before #1447 every entry of a padded short sentence read late by that cut
// (19-85 ms on the fixture's 「はい。」 / "Hola.").
//
// synthesize() / synthesizeFloat() (piper.cpp) need an ONNX session, and the
// fixture's durations cannot be fed through a real model, so this test drives
// the production pieces they are made of, in the order they call them:
//
//   1. padPhonemeIds                  (trim_helpers.hpp) -- the ids fed
//   2. appendUnitAsInt16 /
//      appendUnitAsNormalisedFloat    (trim_helpers.hpp) -- the post-trim; its
//                                     return value is front_trim_samples
//   3. computePhonemeTimings /
//      walkTimingSpans                (timing_helpers.hpp) -- the walk, with
//                                     that front trim; piper.cpp's
//                                     extractTimingsFromDurations wraps it
//   4. appendUnitTimings              (phoneme_timing_concat.hpp) -- the shift
//                                     by the samples already emitted
//
// piper.cpp passes the return value of step 2 straight into step 3 on both the
// int16 and float paths (`frontTrimSamples`), and every aggregating entry point
// (phrase / sentence / streaming / inline phoneme / C API) goes through those
// two functions, so the shift reaches all of them.
//
// Precision. PhonemeInfo stores float seconds (it is part of the exported
// SynthesisResult, so it cannot widen), which cannot hold 1e-6 ms. The walk
// itself is double (walkTimingSpans) and is compared with the fixture at the
// fixture's tolerance; the stored float entries are compared at the float32
// storage bound of the value.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "audio_int16.hpp"
#include "json.hpp"
#include "phoneme_timing_concat.hpp"
#include "timing_helpers.hpp"
#include "trim_helpers.hpp"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

fs::path findFixturePath() {
    if (const char* env = std::getenv("PIPER_PLUS_POST_TRIM_TIMING_FIXTURE")) {
        return fs::path(env);
    }
    const fs::path needle =
        fs::path("tests") / "fixtures" / "phoneme_timing" / "post_trim_offset_cases.json";
    fs::path cwd = fs::current_path();
    for (int depth = 0; depth < 8; ++depth) {
        const fs::path candidate = cwd / needle;
        if (fs::exists(candidate)) {
            return candidate;
        }
        if (!cwd.has_parent_path() || cwd == cwd.parent_path()) {
            break;
        }
        cwd = cwd.parent_path();
    }
    return needle;
}

json loadFixture() {
    const fs::path path = findFixturePath();
    std::ifstream stream(path);
    EXPECT_TRUE(stream.is_open()) << "Cannot open " << path << " (cwd=" << fs::current_path()
                                  << "). Set PIPER_PLUS_POST_TRIM_TIMING_FIXTURE.";
    std::stringstream buffer;
    buffer << stream.rdbuf();
    return json::parse(buffer.str());
}

// What synthesize() fills in, with the two fields appendUnitTimings reads.
struct FakeResult {
    bool hasTimingInfo = false;
    std::vector<piper::TimingEntry> phonemeTimings;
};

std::vector<piper::PhonemeId> idsOf(const json& array) {
    std::vector<piper::PhonemeId> out;
    for (const auto& v : array) out.push_back(v.get<piper::PhonemeId>());
    return out;
}

std::vector<float> durationsOf(const json& array) {
    std::vector<float> out;
    for (const auto& v : array) out.push_back(v.get<float>());
    return out;
}

// A model output of `n` distinct, non-silent samples. The trims under test cut
// by durations, so the content only lets the test see WHICH samples were kept.
std::vector<float> fakeModelAudio(std::size_t n) {
    std::vector<float> audio(n);
    for (std::size_t i = 0; i < n; ++i) {
        audio[i] = 0.05f + 0.9f * static_cast<float>(i + 1) / static_cast<float>(n);
    }
    return audio;
}

// The float32 storage bound of `seconds`, in ms: the walk value, the cursor
// offset and their sum are each rounded once to float.
double floatStorageTolMs(double seconds) {
    const float f = static_cast<float>(std::fabs(seconds)) + 1e-3f;
    const float ulp = std::nextafter(f, std::numeric_limits<float>::infinity()) - f;
    return 2.0 * static_cast<double>(ulp) * 1000.0;
}

// The C++ walk resolves names; the fixture compares ids. An empty map makes
// every id below 128 its own ASCII character, so the id is readable back.
const piper::PhonemeIdMap kEmptyIdMap{};

constexpr std::int16_t kSentinel = 12345;

}  // namespace

TEST(PostTrimTimingOffset, FixtureHasCases) {
    const json fixture = loadFixture();
    ASSERT_EQ(fixture["schema_version"].get<int>(), 1);
    ASSERT_GE(fixture["cases"].size(), 1u);
    bool sawFrontCut = false;
    for (const auto& c : fixture["cases"]) {
        if (c["expected"]["front_trim_samples"].get<long long>() > 0) sawFrontCut = true;
    }
    // Anti-vacuity: without a case that cuts the front, the shift is never tested.
    EXPECT_TRUE(sawFrontCut);
}

TEST(PostTrimTimingOffset, EveryCaseMatchesTheFixture) {
    const json fixture = loadFixture();
    const double tolMs = fixture["tolerance_ms"].get<double>();

    for (const auto& c : fixture["cases"]) {
        const std::string name = c["name"].get<std::string>();
        SCOPED_TRACE("case=" + name);
        const json& in = c["inputs"];
        const json& ex = c["expected"];

        const int sampleRate = in["sample_rate"].get<int>();
        const int hop = in["hop_length"].get<int>();
        const auto unitOffset = in["unit_offset_samples"].get<std::size_t>();
        const std::vector<float> durations = durationsOf(in["durations"]);

        // 1. Strategy A padding: the ids the model is fed.
        std::vector<piper::PhonemeId> fed = idsOf(in["phoneme_ids"]);
        int frontPad = 0;
        int backPad = 0;
        const bool wasPadded =
            piper::padPhonemeIds(fed, piper::SHORT_TEXT_PAD_ID, &frontPad, &backPad);
        ASSERT_EQ(fed, idsOf(ex["phoneme_ids_fed"]));
        ASSERT_EQ(wasPadded, ex["was_padded"].get<bool>());
        ASSERT_EQ(frontPad, ex["front_pad"].get<int>());
        ASSERT_EQ(backPad, ex["back_pad"].get<int>());
        ASSERT_EQ(durations.size(), fed.size());

        // 2. The post-trim, appended after `unitOffset` samples of earlier units.
        const auto modelSamples = ex["model_audio_samples"].get<std::size_t>();
        const std::vector<float> model = fakeModelAudio(modelSamples);
        std::vector<std::int16_t> whole;
        piper::appendAudioFloatAsInt16(model.data(), model.size(), whole);

        std::vector<std::int16_t> stream(unitOffset, kSentinel);
        const std::size_t frontTrim = piper::appendUnitAsInt16(
            model.data(), model.size(), &durations, wasPadded, frontPad, backPad, hop, stream);
        EXPECT_EQ(frontTrim, ex["front_trim_samples"].get<std::size_t>());
        const std::size_t delivered = stream.size() - unitOffset;
        ASSERT_EQ(delivered, ex["unit_audio_samples"].get<std::size_t>());
        for (std::size_t i = 0; i < unitOffset; ++i) {
            ASSERT_EQ(stream[i], kSentinel) << "earlier unit's sample " << i << " was touched";
        }
        // The delivered audio starts `frontTrim` samples into the model's audio.
        for (std::size_t i = 0; i < delivered; ++i) {
            ASSERT_EQ(stream[unitOffset + i], whole[frontTrim + i]) << "delivered sample " << i;
        }

        std::vector<float> streamF(unitOffset, 0.0f);
        const std::size_t frontTrimF = piper::appendUnitAsNormalisedFloat(
            model.data(), model.size(), &durations, wasPadded, frontPad, backPad, hop, streamF);
        EXPECT_EQ(frontTrimF, frontTrim) << "float path cut the front differently";
        EXPECT_EQ(streamF.size() - unitOffset, delivered);

        // 3a. The walk in double, at the fixture's tolerance.
        const std::vector<piper::TimingSpan> spans =
            piper::walkTimingSpans(durations, fed, hop, sampleRate, frontTrim);
        const json& entries = ex["entries"];
        ASSERT_EQ(spans.size(), entries.size());
        const double offsetMs =
            static_cast<double>(unitOffset) / static_cast<double>(sampleRate) * 1000.0;
        const double shiftMs = (static_cast<double>(unitOffset) - static_cast<double>(frontTrim)) /
                               static_cast<double>(sampleRate) * 1000.0;
        const double frameMs = static_cast<double>(hop) / static_cast<double>(sampleRate) * 1000.0;
        for (std::size_t i = 0; i < spans.size(); ++i) {
            SCOPED_TRACE("entry[" + std::to_string(i) + "]");
            const json& e = entries[i];
            EXPECT_EQ(spans[i].id, e["phoneme_id"].get<piper::PhonemeId>());
            const double startMs = spans[i].start_time * 1000.0 + offsetMs;
            const double endMs = spans[i].end_time * 1000.0 + offsetMs;
            EXPECT_NEAR(startMs, e["start_ms"].get<double>(), tolMs);
            EXPECT_NEAR(endMs, e["end_ms"].get<double>(), tolMs);
            EXPECT_NEAR(endMs - startMs, e["duration_ms"].get<double>(), tolMs);

            // Frames (advisory): the ceil'd frames before the entry, minus
            // front_trim // hop.
            const long long framesBefore =
                std::llround((e["start_ms"].get<double>() - shiftMs) / frameMs);
            const long long frontFrames =
                static_cast<long long>(frontTrim / static_cast<std::size_t>(hop));
            EXPECT_EQ(spans[i].start_frame, framesBefore - frontFrames);
            EXPECT_EQ(spans[i].end_frame - spans[i].start_frame,
                      std::llround(e["duration_ms"].get<double>() / frameMs));
        }

        // 3b + 4. What synthesize() stores (float seconds) and what the
        // aggregators append: shifted by the samples already emitted.
        FakeResult unit;
        unit.phonemeTimings = piper::computePhonemeTimings(durations, fed, kEmptyIdMap, hop,
                                                           sampleRate, false, frontTrim);
        unit.hasTimingInfo = true;
        FakeResult out;
        piper_plus::timing::ConcatCursor cursor;
        cursor.samples = unitOffset;
        cursor.sampleRate = sampleRate;
        cursor.channels = 1;
        cursor.hopSize = hop;
        piper_plus::timing::appendUnitTimings(out, unit, cursor);

        ASSERT_EQ(out.phonemeTimings.size(), entries.size());
        const double unitStartMs = ex["unit_start_ms"].get<double>();
        const double unitEndMs = ex["unit_end_ms"].get<double>();
        for (std::size_t i = 0; i < out.phonemeTimings.size(); ++i) {
            SCOPED_TRACE("stored entry[" + std::to_string(i) + "]");
            const auto& got = out.phonemeTimings[i];
            const json& e = entries[i];
            const double expStart = e["start_ms"].get<double>();
            const double expEnd = e["end_ms"].get<double>();
            EXPECT_EQ(got.phoneme, std::string(1, static_cast<char>(e["phoneme_id"].get<int>())));
            EXPECT_NEAR(static_cast<double>(got.start_time) * 1000.0, expStart,
                        floatStorageTolMs(expStart / 1000.0));
            EXPECT_NEAR(static_cast<double>(got.end_time) * 1000.0, expEnd,
                        floatStorageTolMs(expEnd / 1000.0));
            // Inside the audio this unit delivered.
            EXPECT_GE(static_cast<double>(got.start_time) * 1000.0,
                      unitStartMs - floatStorageTolMs(unitStartMs / 1000.0));
            EXPECT_LE(static_cast<double>(got.end_time) * 1000.0,
                      unitEndMs + floatStorageTolMs(unitEndMs / 1000.0));
            EXPECT_EQ(got.start_frame,
                      static_cast<int>(spans[i].start_frame) + static_cast<int>(cursor.frames()));
        }
    }
}

// The shift is the whole cut: a unit whose post-trim cut nothing from the
// front walks from 0 (single-inference output unchanged for unpadded text).
TEST(PostTrimTimingOffset, ZeroFrontTrimIsTheOldWalk) {
    const std::vector<float> durations{1.5f, 0.25f, 3.75f, 2.5f};
    const std::vector<piper::PhonemeId> ids{1, 0, 40, 2};
    const auto a = piper::walkTimingSpans(durations, ids, 256, 22050, 0);
    const auto b = piper::walkTimingSpans(durations, ids, 256, 22050);
    ASSERT_EQ(a.size(), 1u);
    ASSERT_EQ(b.size(), 1u);
    EXPECT_EQ(a[0].start_time, b[0].start_time);
    EXPECT_EQ(a[0].start_frame, 3);  // ceil(1.5) + ceil(0.25)
}
