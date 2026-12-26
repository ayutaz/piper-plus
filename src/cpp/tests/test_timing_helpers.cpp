// Direct tests for the PRODUCTION phoneme timing cursor walk
// (src/cpp/timing_helpers.hpp, called by piper.cpp:extractTimingsFromDurations).
//
// Why this file exists: until it did, the C++ timing arithmetic had no test at
// all. test_phoneme_timing_parity.cpp reads the cross-runtime golden fixture
// but re-implements the spec algorithm in its own translation unit -- it said
// so in a comment -- because piper.cpp pulls in onnxruntime and the parity test
// cannot link it. Every other runtime's parity test calls its production
// function, so C++ was the only column of the matrix asserting nothing about
// shipped behaviour.
//
// The fixture STILL cannot drive production directly, and that is a finding
// rather than an oversight: the fixture is token-based ("^", "k", "o", ...,
// "$") while production is id-based and skips PAD/BOS/EOS (ids 0/1/2) without
// emitting entries. The fixture's own `basic_konnichiwa` case contains "^" and
// "$", which a real model maps to ids 1 and 2. Python canonical emits entries
// for them; C++ production does not. That 4-vs-2 split across runtimes is
// issue #697 and is deliberately NOT papered over here.
//
// So: this file pins what production actually does, at the level of individual
// arithmetic decisions, so that changing any of them is a visible diff.

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "hop_size.hpp"
#include "json.hpp"
#include "timing_helpers.hpp"

namespace {

using piper::computePhonemeTimings;
using piper::formatPuaFallback;
using piper::isPuaCodepoint;
using piper::PhonemeId;
using piper::PhonemeIdMap;
using piper::TimingEntry;

constexpr int kHop = 256;
constexpr int kRate = 22050;

// Seconds per frame at the canonical hop/rate.
double frameSeconds() {
  return static_cast<double>(kHop) / static_cast<double>(kRate);
}

// A map with one single-codepoint phoneme per id. Ids start at 3 so nothing
// collides with PAD/BOS/EOS.
PhonemeIdMap simpleIdMap() {
  PhonemeIdMap m;
  m[U'a'] = {3};
  m[U'k'] = {4};
  m[U'o'] = {5};
  return m;
}

}  // namespace

// ---------------------------------------------------------------------------
// PAD / BOS / EOS handling
// ---------------------------------------------------------------------------

TEST(TimingHelpers, SkipsPadBosEosButStillAdvancesTheCursor) {
  // ids 1 (BOS) and 2 (EOS) bracket one real phoneme. Only the real one is
  // emitted, and it must start AFTER the BOS duration -- if the cursor did not
  // advance, start_time would be 0.
  const std::vector<float> durations = {3.0f, 5.0f, 4.0f};
  const std::vector<PhonemeId> ids = {1, 3, 2};

  const auto out = computePhonemeTimings(durations, ids, simpleIdMap(), kHop,
                                         kRate, /*applyJapanese=*/false);

  ASSERT_EQ(out.size(), 1u) << "BOS/EOS must not produce entries";
  EXPECT_EQ(out[0].phoneme, "a");
  EXPECT_NEAR(out[0].start_time, 3.0 * frameSeconds(), 1e-6);
  EXPECT_NEAR(out[0].end_time, 8.0 * frameSeconds(), 1e-6);
  EXPECT_EQ(out[0].start_frame, 3);
  EXPECT_EQ(out[0].end_frame, 8);
}

TEST(TimingHelpers, PadIdZeroIsSkippedToo) {
  // Strategy A interspersed padding uses id 0. It occupies real audio frames,
  // so the cursor advances, but it is not a phoneme anyone can lip-sync to.
  const std::vector<float> durations = {2.0f, 6.0f};
  const std::vector<PhonemeId> ids = {0, 4};

  const auto out = computePhonemeTimings(durations, ids, simpleIdMap(), kHop,
                                         kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, "k");
  EXPECT_NEAR(out[0].start_time, 2.0 * frameSeconds(), 1e-6);
}

// ---------------------------------------------------------------------------
// Duration arithmetic -- the values issue #653 will change
// ---------------------------------------------------------------------------

TEST(TimingHelpers, FractionalDurationsAreCeiled) {
  // #653: the ONNX `durations` output is exported BEFORE `torch.ceil`, but the
  // decoder allocates ceil(d_i) frames to phoneme i (generate_path differences
  // cumsum(w_ceil)). Using the raw value reports an utterance systematically
  // short -- measured 73-76% of the emitted audio.
  const std::vector<float> durations = {2.5f, 3.5f};
  const std::vector<PhonemeId> ids = {3, 4};

  const auto out = computePhonemeTimings(durations, ids, simpleIdMap(), kHop,
                                         kRate, false);

  ASSERT_EQ(out.size(), 2u);
  EXPECT_NEAR(out[0].end_time, 3.0 * frameSeconds(), 1e-6)
      << "ceil(2.5) = 3, not the raw 2.5";
  EXPECT_NEAR(out[1].end_time, 7.0 * frameSeconds(), 1e-6)
      << "ceil(2.5)+ceil(3.5) = 7, not the raw 6.0";
}

TEST(TimingHelpers, FrameIndicesAndTimesShareTheCeilBasis) {
  // Before #653 these disagreed: start_frame/end_frame accumulated
  // `static_cast<long long>(duration)` (truncation) while start_time/end_time
  // accumulated the raw value, so 2.7 frames gave frame 2 but time 2.7. Both
  // now quantise the same way, which is what makes end_frame usable as a
  // sample offset (`end_frame * hop`).
  const std::vector<float> durations = {2.7f};
  const std::vector<PhonemeId> ids = {3};

  const auto out = computePhonemeTimings(durations, ids, simpleIdMap(), kHop,
                                         kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].end_frame, 3) << "ceil(2.7) = 3";
  EXPECT_NEAR(out[0].end_time, 3.0 * frameSeconds(), 1e-6);
  // The two representations must now agree exactly.
  EXPECT_NEAR(static_cast<double>(out[0].end_frame) * frameSeconds(),
              static_cast<double>(out[0].end_time), 1e-6);
}

TEST(TimingHelpers, NegativeDurationsClampToZeroBeforeCeil) {
  // docs/spec/phoneme-timing-contract.toml [calculation.negative_handling]:
  // clamp to 0, then quantise. C++ used to add the negative value outright,
  // moving the cursor BACKWARDS so that end_ms < start_ms.
  //
  // The order matters and this case pins it: ceil(-2.0) is -2.0, so
  // quantising before clamping would leave the backwards motion intact.
  const std::vector<float> durations = {5.0f, -2.0f, 5.0f};
  const std::vector<PhonemeId> ids = {3, 4, 5};

  const auto out = computePhonemeTimings(durations, ids, simpleIdMap(), kHop,
                                         kRate, false);

  ASSERT_EQ(out.size(), 3u);
  EXPECT_NEAR(out[1].end_time, 5.0 * frameSeconds(), 1e-6)
      << "the negative contributes 0 frames, so the cursor holds at 5";
  EXPECT_NEAR(out[1].start_time, out[1].end_time, 1e-6)
      << "zero-length span, not a backwards one";
  EXPECT_GE(out[1].end_time, out[1].start_time);
  EXPECT_EQ(out[1].end_frame, 5);
}

// ---------------------------------------------------------------------------
// Accumulator width
// ---------------------------------------------------------------------------

TEST(TimingHelpers, AccumulatorIsDoubleNotFloat) {
  // The cursor used to be a float. Accumulating ~1150 frames of float32 drifts
  // ~2e-3 ms from the float64 reference that Python/Rust/Go/JS produce, which
  // is above the 1e-6 ms tolerance the cross-runtime parity test declares.
  // Storage stays float (PhonemeInfo is ABI-exported), so only the final
  // rounding remains -- one rounding per entry, not compounded.
  const std::size_t n = 400;
  std::vector<float> durations(n, 3.0f);
  std::vector<PhonemeId> ids(n, 3);

  const auto out = computePhonemeTimings(durations, ids, simpleIdMap(), kHop,
                                         kRate, false);
  ASSERT_EQ(out.size(), n);

  // Reference computed the same way Python does: one float64 accumulator.
  double reference = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    reference += 3.0 * frameSeconds();
  }

  // A float32 accumulator over this many steps lands well outside 1e-6 s.
  EXPECT_NEAR(out[n - 1].end_time, reference, 1e-6)
      << "float32 accumulation would miss this";
}

// ---------------------------------------------------------------------------
// Phoneme name resolution
// ---------------------------------------------------------------------------

TEST(TimingHelpers, UnknownIdFallsBackToQuestionMark) {
  const std::vector<float> durations = {4.0f};
  const std::vector<PhonemeId> ids = {9999};

  const auto out =
      computePhonemeTimings(durations, ids, simpleIdMap(), kHop, kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, "?");
}

TEST(TimingHelpers, PrintableAsciiIdDecodesToItsOwnCharacter) {
  // An id in (2, 128) with no map entry is treated as its own ASCII char.
  const std::vector<float> durations = {4.0f};
  const std::vector<PhonemeId> ids = {static_cast<PhonemeId>('z')};

  const auto out =
      computePhonemeTimings(durations, ids, simpleIdMap(), kHop, kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, "z");
}

TEST(TimingHelpers, AsciiFallbackMasksUnmappedIdsWithControlCharacters) {
  // PINS A SHARP EDGE. The "id > 2 && id < 128 -> that ASCII char" fallback
  // runs BEFORE the "?" fallback, so an unmapped id in that range yields a
  // control character rather than an obvious unknown marker. Id 7 becomes BEL.
  // Harmless for shipped models (ids 3..127 are all mapped) but it silently
  // produces an unprintable phoneme name for any that are not.
  const std::vector<float> durations = {4.0f};
  const std::vector<PhonemeId> ids = {7};

  const auto out =
      computePhonemeTimings(durations, ids, simpleIdMap(), kHop, kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, std::string(1, '\a'))
      << "not \"?\": the ASCII branch wins for 2 < id < 128";
}

TEST(TimingHelpers, EveryIdOfAMultiIdKeyResolves) {
  // [reverse_map]: the contract's own example is {"b": [6, 7]} ->
  // {6: 'b', 7: 'b'}. buildPhonemeIdToStringMap registered ids[0] only until
  // issue #656's C++ half, so the remaining ids fell back to "?".
  //
  // Ids are >= 128 on purpose: for 2 < id < 128 the walk falls back to
  // decoding the id as its own ASCII character, which would mask the defect
  // behind a plausible-looking (but wrong) single-char name. Id 7 rendered as
  // BEL, not "?" -- verified by running this test with {6, 7}.
  PhonemeIdMap m;
  m[U'b'] = {200, 201};
  const std::vector<float> durations = {4.0f, 4.0f};
  const std::vector<PhonemeId> ids = {200, 201};

  const auto out = computePhonemeTimings(durations, ids, m, kHop, kRate, false);

  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].phoneme, "b");
  EXPECT_EQ(out[1].phoneme, "b")
      << "the second id of the same key must resolve to the same name";
}

// [reverse_map.collision_resolution]: first wins. Iteration order over an
// unordered_map is unspecified, so the build sorts keys by codepoint to make
// "first" mean something; without that this test would be flaky rather than
// wrong.
TEST(TimingHelpers, CollidingIdsResolveToTheLowerCodepointKey) {
  PhonemeIdMap m;
  m[U'b'] = {200};
  m[U'a'] = {200};  // same id, lower codepoint

  const auto out =
      computePhonemeTimings({4.0f}, {200}, m, kHop, kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, "a");
}

// The PUA -> token rename used to be gated on the Japanese adjustment pass,
// so the same model and the same id produced "N_m" or a raw U+E019 glyph
// depending on what the caller asked for. The table is not
// Japanese-specific -- U+E01D "rr" and U+E01E "y_vowel" are multilingual --
// and the canonical implementation resolves unconditionally.
TEST(TimingHelpers, PuaNamesResolveRegardlessOfJapaneseAdjustments) {
  PhonemeIdMap m;
  m[static_cast<char32_t>(0xE019)] = {10};  // N_m
  const std::vector<float> durations = {4.0f};
  const std::vector<PhonemeId> ids = {10};

  const auto off = computePhonemeTimings(durations, ids, m, kHop, kRate, false);
  ASSERT_EQ(off.size(), 1u);
  EXPECT_EQ(off[0].phoneme, "N_m");

  const auto on = computePhonemeTimings(durations, ids, m, kHop, kRate, true);
  ASSERT_EQ(on.size(), 1u);
  EXPECT_EQ(on[0].phoneme, "N_m");
}

// A multilingual PUA token, to show the table is not language-gated.
TEST(TimingHelpers, MultilingualPuaTokenResolvesWithAdjustmentsOff) {
  PhonemeIdMap m;
  m[static_cast<char32_t>(0xE01D)] = {11};  // rr (Spanish trill)

  const auto out = computePhonemeTimings({4.0f}, {11}, m, kHop, kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, "rr");
}

// Every PUA codepoint in the canonical table has a display name, and that
// name is the pua.json token -- the same table Python, Rust and Go use for
// timing. The C++ table used to stop at the 31 Japanese and shared entries,
// so the Chinese, Korean, French, Swedish and v2 tokens came out as "U+E047"
// and the like (issue #1084). pua.json is the source of truth
// (docs/spec/pua-contract.toml), so the test reads it rather than a copy.
TEST(TimingHelpers, PuaNamesMatchCanonicalPuaJson) {
    std::ifstream stream("src/python/g2p/piper_plus_g2p/data/pua.json");
    ASSERT_TRUE(stream.is_open()) << "pua.json not found; the test runs from the repository root";
    const auto canonical = nlohmann::json::parse(stream);
    const auto& entries = canonical.at("entries");
    ASSERT_GE(entries.size(), 99u);

    const auto& table = piper::puaToPhonemeMap();
    for (const auto& entry : entries) {
        const std::string token = entry.at("token").get<std::string>();
        const auto cp = static_cast<char32_t>(
            std::stoul(entry.at("codepoint").get<std::string>(), nullptr, 16));
        SCOPED_TRACE("token=" + token);
        const auto it = table.find(cp);
        ASSERT_NE(it, table.end()) << "no display name for this PUA codepoint";
        EXPECT_EQ(it->second, token);
        EXPECT_EQ(piper::phonemeDisplayName(cp), token);
    }
    // And nothing beyond pua.json: an extra entry would name a codepoint no
    // model can carry.
    EXPECT_EQ(table.size(), entries.size());
}

// [reverse_map.pua_handling]: a PUA codepoint with no name renders as
// "U+XXXX" in uppercase hex. C++ emitted the raw codepoint -- an unprintable
// glyph that identifies nothing -- which is the defect C# carried until issue
// #656. The gate that should have caught it was matching the "U+0029"-style
// codepoint comments in isClosingPunctuation instead of any output format.
TEST(TimingHelpers, UnnamedPuaCodepointRendersAsUPlusHex) {
  PhonemeIdMap m;
  m[static_cast<char32_t>(0xE7FF)] = {12};  // far outside the fixed table

  const auto out = computePhonemeTimings({4.0f}, {12}, m, kHop, kRate, false);

  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, "U+E7FF");
}

// Uppercase hex, 4 digits, zero-padded -- the contract's fallback_format is
// "U+{HEX:04X}", and the canonical Python produces "U+E019" not "U+e019".
TEST(TimingHelpers, PuaFallbackUsesUppercaseFourDigitHex) {
  EXPECT_EQ(formatPuaFallback(0xE000), "U+E000");
  EXPECT_EQ(formatPuaFallback(0xE7FF), "U+E7FF");
  EXPECT_EQ(formatPuaFallback(0xF8FF), "U+F8FF");
}

// The range bounds are inclusive, and a non-PUA codepoint must NOT be
// rewritten -- otherwise ordinary phonemes would come out as "U+0061".
TEST(TimingHelpers, PuaRangeBoundsAreInclusiveAndExcludeOrdinaryCodepoints) {
  EXPECT_TRUE(isPuaCodepoint(0xE000));
  EXPECT_TRUE(isPuaCodepoint(0xF8FF));
  EXPECT_FALSE(isPuaCodepoint(0xDFFF));
  EXPECT_FALSE(isPuaCodepoint(0xF900));
  EXPECT_FALSE(isPuaCodepoint(U'a'));

  PhonemeIdMap m;
  m[U'a'] = {200};
  const auto out = computePhonemeTimings({4.0f}, {200}, m, kHop, kRate, false);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].phoneme, "a");
}

TEST(TimingHelpers, GeminateOverlapMovesTheBoundaryBackwards) {
  // 'cl' (促音) bleeds 30% of its own span into the previous phoneme: the
  // previous entry's end and the geminate's start both move later by that
  // amount, so the boundary between them shifts.
  PhonemeIdMap m;
  m[U'a'] = {3};
  m[static_cast<char32_t>(0xE005)] = {11};  // cl
  const std::vector<float> durations = {10.0f, 10.0f};
  const std::vector<PhonemeId> ids = {3, 11};

  const auto plain = computePhonemeTimings(durations, ids, m, kHop, kRate, false);
  const auto adjusted = computePhonemeTimings(durations, ids, m, kHop, kRate, true);
  ASSERT_EQ(plain.size(), 2u);
  ASSERT_EQ(adjusted.size(), 2u);

  const double span = 10.0 * frameSeconds();
  const double overlap = span * 0.3;
  EXPECT_NEAR(adjusted[0].end_time, plain[0].end_time + overlap, 1e-6);
  EXPECT_NEAR(adjusted[1].start_time, plain[1].start_time + overlap, 1e-6);
  // The geminate's END is untouched, so its span shrinks.
  EXPECT_NEAR(adjusted[1].end_time, plain[1].end_time, 1e-6);
}

// ---------------------------------------------------------------------------
// Degenerate inputs
// ---------------------------------------------------------------------------

TEST(TimingHelpers, NonPositiveRateOrHopReturnsEmpty) {
  const std::vector<float> durations = {4.0f};
  const std::vector<PhonemeId> ids = {3};
  EXPECT_TRUE(
      computePhonemeTimings(durations, ids, simpleIdMap(), kHop, 0, false).empty());
  EXPECT_TRUE(
      computePhonemeTimings(durations, ids, simpleIdMap(), 0, kRate, false).empty());
}

TEST(TimingHelpers, WalkStopsAtTheShorterOfIdsAndDurations) {
  // Strategy A can leave the two out of step; the walk must not read past
  // either end.
  const std::vector<float> durations = {4.0f, 4.0f, 4.0f};
  const std::vector<PhonemeId> ids = {3, 4};

  const auto out =
      computePhonemeTimings(durations, ids, simpleIdMap(), kHop, kRate, false);
  EXPECT_EQ(out.size(), 2u);
}

TEST(TimingHelpers, EmptyInputProducesNoEntries) {
  EXPECT_TRUE(computePhonemeTimings({}, {}, simpleIdMap(), kHop, kRate, false)
                  .empty());
}

// ---------------------------------------------------------------------------
// Anti-vacuity: the suite must fail if the helper stops doing anything.
// ---------------------------------------------------------------------------

TEST(TimingHelpersGate, HelperProducesNonTrivialOutput) {
  // A stub returning {} would satisfy several assertions above by accident
  // (the ASSERT_EQ size checks catch it, but only if they run). This is a
  // bare TEST so no fixture SetUp can skip it.
  const std::vector<float> durations = {1.0f, 2.0f, 3.0f};
  const std::vector<PhonemeId> ids = {3, 4, 5};
  const auto out =
      computePhonemeTimings(durations, ids, simpleIdMap(), kHop, kRate, false);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_GT(out[2].end_time, 0.0f);
  EXPECT_GT(out[2].end_time, out[0].end_time);
}

// ---------------------------------------------------------------------------
// configHopSize (src/cpp/hop_size.hpp, issue #1084 item 2): the hop the CLI
// writes as frame_shift_ms and the SSML loop uses for segment offsets.
// docs/spec/phoneme-timing-contract.toml [calculation]: audio.hop_size when it
// is a positive integer, else default_hop_length (256).
// ---------------------------------------------------------------------------

TEST(ConfigHopSize, ReadsAudioHopSize) {
    const auto config = nlohmann::json::parse(R"({"audio": {"hop_size": 512}})");
    EXPECT_EQ(piper::configHopSize(config), 512);
}

TEST(ConfigHopSize, FallsBackToTheContractDefault) {
    EXPECT_EQ(piper::kDefaultHopSize, 256);
    for (const char* text :
         {R"({})", R"({"audio": {}})", R"({"audio": {"hop_size": 0}})",
          R"({"audio": {"hop_size": -256}})", R"({"audio": {"hop_size": "512"}})",
          R"({"audio": {"hop_size": 512.5}})", R"({"audio": 3})", R"([])"}) {
        EXPECT_EQ(piper::configHopSize(nlohmann::json::parse(text)), 256) << text;
    }
}
