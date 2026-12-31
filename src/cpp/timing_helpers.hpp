// Phoneme timing cursor walk, shared by src/cpp/piper.cpp and
// src/cpp/tests/test_phoneme_timing_parity.cpp.
//
// This lived inside piper.cpp, whose translation unit pulls in onnxruntime via
// piper.hpp. Linking it from a test therefore meant linking ORT, so
// test_phoneme_timing_parity.cpp took the other route and re-implemented the
// spec algorithm in its own file -- it said so in a comment:
//
//     To stay self-contained (no onnxruntime/espeak link), this test
//     re-implements the spec algorithm
//
// Every other runtime's parity test calls its production function (Python
// durations_to_timing, Rust durations_to_timing, Go DurationsToTiming, JS
// durationsToTiming, C# TimingWriter.CalculateTiming). C++ was the only one
// checking a copy, so the C++ column of the cross-runtime parity matrix
// asserted nothing about shipped behaviour. A change to piper.cpp's cursor
// walk -- or a failure to make one, which is what issue #653 is -- could not
// be detected here.
//
// Extracting it makes the existing parity fixture test the real thing. The
// header depends only on phoneme_ids.hpp (which is ORT-free) plus the standard
// library, so the test links no model runtime.
//
// The PUA display table and the two UTF-8 helpers come along because the walk
// resolves phoneme names as it goes; they are the same definitions piper.cpp
// used, moved rather than copied.

#ifndef PIPER_PLUS_TIMING_HELPERS_HPP
#define PIPER_PLUS_TIMING_HELPERS_HPP

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "phoneme_ids.hpp"
#include "utf8.h"

namespace piper {

// One phoneme's span. Times are seconds, frames are hop-sized indices.
//
// The fields are float because piper.hpp's PhonemeInfo is float and this
// struct has to stay layout-compatible with it: PhonemeInfo is reachable from
// SynthesisResult, which the shared library exports, and widening it would
// change the struct layout that the `ABI diff (libpiper_plus.so head vs base)`
// gate compares via abi-dumper's DWARF records.
//
// The ACCUMULATOR is double regardless (see computePhonemeTimings). Only the
// per-entry store rounds to float, so the error is one rounding per entry
// instead of one per entry compounded across the whole utterance.
struct TimingEntry {
  std::string phoneme;
  float start_time = 0.0f;
  float end_time = 0.0f;
  int start_frame = 0;
  int end_frame = 0;
};

// Fallback display for an id with no entry in the model's phoneme_id_map.
inline const std::string kUnknownPhoneme = "?";

// Fraction of a geminate's own span that bleeds into the preceding phoneme.
inline constexpr double kJapaneseClOverlapRatio = 0.3;

// PUA codepoint -> display name. The name is the pua.json token, the same
// table Python, Rust and Go resolve timing names from, in pua.json's order.
// Every entry of src/python/g2p/piper_plus_g2p/data/pua.json is here: the
// table used to stop at the 31 Japanese and shared entries, so Chinese,
// Korean, French, Swedish and the v2 tokens came out as "U+E047" and the like
// (issue #1084). scripts/check_pua_consistency.py compares this table with
// pua.json, and test_timing_helpers reads pua.json, so edit pua.json first
// (docs/spec/pua-contract.toml).
inline const std::unordered_map<char32_t, std::string> &puaToPhonemeMap() {
    static const std::unordered_map<char32_t, std::string> kMap = {
        // ja
        {0xE000, "a:"},
        {0xE001, "i:"},
        {0xE002, "u:"},
        {0xE003, "e:"},
        {0xE004, "o:"},
        {0xE005, "cl"},
        {0xE006, "ky"},
        {0xE007, "kw"},
        {0xE008, "gy"},
        {0xE009, "gw"},
        {0xE00A, "ty"},
        {0xE00B, "dy"},
        {0xE00C, "py"},
        {0xE00D, "by"},
        {0xE00E, "ch"},
        {0xE00F, "ts"},
        {0xE010, "sh"},
        {0xE011, "zy"},
        {0xE012, "hy"},
        {0xE013, "ny"},
        {0xE014, "my"},
        {0xE015, "ry"},
        {0xE016, "?!"},
        {0xE017, "?."},
        {0xE018, "?~"},
        {0xE019, "N_m"},
        {0xE01A, "N_n"},
        {0xE01B, "N_ng"},
        {0xE01C, "N_uvular"},
        // shared
        {0xE01D, "rr"},
        {0xE01E, "y_vowel"},
        // zh
        {0xE020, "p\u02B0"},        // pʰ
        {0xE021, "t\u02B0"},        // tʰ
        {0xE022, "k\u02B0"},        // kʰ
        {0xE023, "t\u0255"},        // tɕ
        {0xE024, "t\u0255\u02B0"},  // tɕʰ
        {0xE025, "t\u0282"},        // tʂ
        {0xE026, "t\u0282\u02B0"},  // tʂʰ
        {0xE027, "ts\u02B0"},       // tsʰ
        {0xE028, "a\u026A"},        // aɪ
        {0xE029, "e\u026A"},        // eɪ
        {0xE02A, "a\u028A"},        // aʊ
        {0xE02B, "o\u028A"},        // oʊ
        {0xE02C, "an"},
        {0xE02D, "\u0259n"},       // ən
        {0xE02E, "a\u014B"},       // aŋ
        {0xE02F, "\u0259\u014B"},  // əŋ
        {0xE030, "u\u014B"},       // uŋ
        {0xE031, "ia"},
        {0xE032, "i\u025B"},  // iɛ
        {0xE033, "iou"},
        {0xE034, "ia\u028A"},  // iaʊ
        {0xE035, "i\u025Bn"},  // iɛn
        {0xE036, "in"},
        {0xE037, "ia\u014B"},  // iaŋ
        {0xE038, "i\u014B"},   // iŋ
        {0xE039, "iu\u014B"},  // iuŋ
        {0xE03A, "ua"},
        {0xE03B, "uo"},
        {0xE03C, "ua\u026A"},  // uaɪ
        {0xE03D, "ue\u026A"},  // ueɪ
        {0xE03E, "uan"},
        {0xE03F, "u\u0259n"},       // uən
        {0xE040, "ua\u014B"},       // uaŋ
        {0xE041, "u\u0259\u014B"},  // uəŋ
        {0xE042, "y\u025B"},        // yɛ
        {0xE043, "y\u025Bn"},       // yɛn
        {0xE044, "yn"},
        {0xE045, "\u027B\u0329"},  // ɻ̩
        {0xE046, "tone1"},
        {0xE047, "tone2"},
        {0xE048, "tone3"},
        {0xE049, "tone4"},
        {0xE04A, "tone5"},
        // ko
        {0xE04B, "p\u0348"},        // p͈
        {0xE04C, "t\u0348"},        // t͈
        {0xE04D, "k\u0348"},        // k͈
        {0xE04E, "s\u0348"},        // s͈
        {0xE04F, "t\u0348\u0255"},  // t͈ɕ
        {0xE050, "k\u031A"},        // k̚
        {0xE051, "t\u031A"},        // t̚
        {0xE052, "p\u031A"},        // p̚
        // es
        {0xE054, "t\u0283"},  // tʃ
        {0xE055, "d\u0292"},  // dʒ
        // fr
        {0xE056, "\u025B\u0303"},  // ɛ̃
        {0xE057, "\u0251\u0303"},  // ɑ̃
        {0xE058, "\u0254\u0303"},  // ɔ̃
        // sv
        {0xE059, "i\u02D0"},       // iː
        {0xE05A, "y\u02D0"},       // yː
        {0xE05B, "e\u02D0"},       // eː
        {0xE05C, "\u025B\u02D0"},  // ɛː
        {0xE05D, "\u00F8\u02D0"},  // øː
        {0xE05E, "\u0251\u02D0"},  // ɑː
        {0xE05F, "o\u02D0"},       // oː
        {0xE060, "u\u02D0"},       // uː
        {0xE061, "\u0289\u02D0"},  // ʉː
        // en
        {0xE062, "\u0254\u026A"},  // ɔɪ
        // fr
        {0xE063, "\u0153\u0303"},  // œ̃
        // pt
        {0xE064, "\u0250\u0303"},  // ɐ̃
    };
    return kMap;
}

// True if the string is a single UTF-8 codepoint.
inline bool isSingleCodepointUtf8(const std::string &s) {
  return utf8::distance(s.begin(), s.end()) == 1;
}

// First UTF-8 codepoint of a string. Undefined for an empty string.
inline char32_t firstCodepointUtf8(const std::string &s) {
  utf8::iterator<std::string::const_iterator> it(s.begin(), s.begin(), s.end());
  return static_cast<char32_t>(*it);
}

// docs/spec/phoneme-timing-contract.toml [reverse_map.pua_handling]:
// a PUA codepoint (U+E000..U+F8FF) with no explicit name renders as
// "U+XXXX" in uppercase hex.
inline constexpr char32_t kPuaLower = 0xE000;
inline constexpr char32_t kPuaUpper = 0xF8FF;

inline bool isPuaCodepoint(char32_t c) {
  return c >= kPuaLower && c <= kPuaUpper;
}

inline std::string formatPuaFallback(char32_t c) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "U+%04X", static_cast<unsigned>(c));
  return std::string(buf);
}

// Display name for one phoneme_id_map key.
//
// The key is a codepoint, and for multi-character tokens (a:, cl, ky, N_m,
// ?!, rr, ...) it is a PUA codepoint standing in for the token. Resolving it
// is unconditional, matching the canonical implementation
// (src/python_run/piper_plus/timing.py): the PUA table is not
// Japanese-specific -- U+E01D "rr" and U+E01E "y_vowel" are multilingual --
// and a name that depended on which language the caller asked for would not
// be a name.
inline std::string phonemeDisplayName(char32_t phonemeChar) {
  if (isPuaCodepoint(phonemeChar)) {
    const auto &pua = puaToPhonemeMap();
    const auto it = pua.find(phonemeChar);
    if (it != pua.end()) {
      return it->second;
    }
    // An unnamed PUA codepoint. Emitting the raw character would hand the
    // consumer an unprintable glyph that identifies nothing; "U+E7FF" at
    // least says which id is unknown.
    return formatPuaFallback(phonemeChar);
  }
  std::string utf8Str;
  utf8::append(static_cast<uint32_t>(phonemeChar), std::back_inserter(utf8Str));
  return utf8Str;
}

// Build "phoneme id -> display string" from the model's phoneme_id_map.
//
// EVERY id of a key is registered, per [reverse_map]: the contract's own
// example is {"b": [6, 7]} -> {6: 'b', 7: 'b'}. piper.cpp registered only
// ids[0], so a phoneme mapped to several ids resolved for its first id and
// fell back to "?" for the rest -- the same defect C# carried until issue
// #656, left for C++ because the gate that should have caught it was matching
// the codepoint comments in isClosingPunctuation rather than any output
// format.
//
// Collisions are first-wins ([reverse_map.collision_resolution]). Iteration
// order over an unordered_map is unspecified, so keys are visited in
// codepoint order to make "first" deterministic; see `key_order` in the
// contract, which records that the six runtimes do not agree on this and that
// no shipped model has a collision.
inline std::unordered_map<PhonemeId, std::string>
buildPhonemeIdToStringMap(const PhonemeIdMap &idMap) {
  std::vector<char32_t> keys;
  keys.reserve(idMap.size());
  for (const auto &entry : idMap) {
    keys.push_back(entry.first);
  }
  std::sort(keys.begin(), keys.end());

  std::unordered_map<PhonemeId, std::string> out;
  for (const char32_t phonemeChar : keys) {
    const auto &ids = idMap.at(phonemeChar);
    if (ids.empty()) {
      continue;
    }
    const std::string display = phonemeDisplayName(phonemeChar);
    for (const PhonemeId id : ids) {
      out.emplace(id, display);  // emplace = first wins
    }
  }
  return out;
}

// The phoneme_id_map without the keys of the config's phoneme_id_aliases
// (docs/spec/phoneme-alias-contract.toml [reverse_map]): the map the reverse
// map is built from, so an id shows its canonical key. The alias keys sort
// first for id 0 (`!` before `_`), the `#` id (a space) and the ɐ̃ id (`ã`).
inline PhonemeIdMap withoutAliasKeys(const PhonemeIdMap& idMap, const PhonemeIdAliases& aliases) {
    PhonemeIdMap out;
    for (const auto& entry : idMap) {
        if (aliases.count(entry.first) == 0) out.insert(entry);
    }
    return out;
}

// PUA display rename + geminate overlap. Split out so a test can drive it
// directly instead of having to construct an OpenJTalk voice.
inline void applyJapanesePhonemeAdjustments(std::vector<TimingEntry> &timings) {
  for (std::size_t i = 0; i < timings.size(); ++i) {
    // The PUA -> token rename used to happen here, gated on the caller asking
    // for Japanese adjustments. It is now unconditional in
    // phonemeDisplayName, so by the time entries reach this function "cl" is
    // already spelled out; only the geminate timing shift is language-specific.

    // 促音 (geminate) overlaps backwards into the previous phoneme.
    if (timings[i].phoneme == "cl" && i > 0) {
      const double overlap =
          (static_cast<double>(timings[i].end_time) - timings[i].start_time) *
          kJapaneseClOverlapRatio;
      timings[i - 1].end_time =
          static_cast<float>(timings[i - 1].end_time + overlap);
      timings[i].start_time = static_cast<float>(timings[i].start_time + overlap);
    }
  }
}

// One phoneme's span before it is stored: double seconds, so a test can
// compare the walk itself with the cross-runtime fixtures to 1e-6 ms. The
// float TimingEntry / PhonemeInfo (ABI, see TimingEntry) rounds it once.
struct TimingSpan {
    std::size_t index = 0;  // position in the ids the model was fed
    PhonemeId id = 0;
    double start_time = 0.0;
    double end_time = 0.0;
    long long start_frame = 0;
    long long end_frame = 0;
};

// Walk the durations, emitting one span per non-special phoneme.
//
// PAD (0), BOS (1) and EOS (2) advance the cursor without producing a span,
// per docs/spec/phoneme-timing-contract.toml [concatenation]
// forbidden_offset_sources: "the cursor walk advances over pad/bos/eos ids
// without emitting entries for them".
//
// `phonemeIds` are the ids the model was FED (after Strategy A padding) and
// `durations` its durations for them, paired one to one (#689).
//
// `durations` are frame counts straight from the ONNX `durations` output.
// They are exported pre-`torch.ceil`, while the decoder allocates `ceil(d_i)`
// frames to phoneme i (generate_path differences `cumsum(w_ceil)`), so each
// value is quantised here before it moves the cursor -- see
// docs/spec/phoneme-timing-contract.toml [calculation.frame_quantization].
// Using the raw value reported 73-76% of the emitted audio length.
//
// `frontTrimSamples` is what the unit's post-trim cut from the START of the
// model's audio (trim_helpers.hpp appendUnitAsInt16's return value). The walk
// counts positions in the model's audio, so the cursor starts that far
// before 0 and every span points into the audio the caller receives
// ([calculation.post_trim_offset], issue #1447). The frame cursor starts at
// -(frontTrimSamples / hopSize), integer division (advisory frames). The
// first real phoneme never goes negative: the cut sums the RAW durations of
// BOS + the front pads, and the walk advances by their ceil'd frames.
inline std::vector<TimingSpan> walkTimingSpans(const std::vector<float>& durations,
                                               const std::vector<PhonemeId>& phonemeIds,
                                               int hopSize, int sampleRate,
                                               std::size_t frontTrimSamples = 0) {
    std::vector<TimingSpan> spans;
    if (sampleRate <= 0 || hopSize <= 0) {
        return spans;
    }

    const double frameLength = static_cast<double>(hopSize) / static_cast<double>(sampleRate);
    double currentTime = -static_cast<double>(frontTrimSamples) / static_cast<double>(sampleRate);
    long long currentFrame =
        -static_cast<long long>(frontTrimSamples / static_cast<std::size_t>(hopSize));

    const std::size_t n = std::min(phonemeIds.size(), durations.size());
    for (std::size_t i = 0; i < n; ++i) {
        const PhonemeId id = phonemeIds[i];
        // Clamp first, then quantise -- ceil(-2.0) is -2.0, so quantising a
        // negative before clamping would leave the cursor free to run backwards
        // (docs/spec/phoneme-timing-contract.toml [calculation.negative_handling]
        // `order = "clamp_then_ceil"`).
        const double duration = std::ceil(std::max(0.0, static_cast<double>(durations[i])));

        // Skip special tokens (PAD, BOS, EOS): advance the cursor only.
        if (id == 0 || id == 1 || id == 2) {
            currentFrame += static_cast<long long>(duration);
            currentTime += duration * frameLength;
            continue;
        }

        TimingSpan span;
        span.index = i;
        span.id = id;
        span.start_time = currentTime;
        span.start_frame = currentFrame;

        currentFrame += static_cast<long long>(duration);
        currentTime += duration * frameLength;

        span.end_time = currentTime;
        span.end_frame = currentFrame;
        spans.push_back(span);
    }
    return spans;
}

// The spans of walkTimingSpans with their display names, stored as float
// seconds (double accumulator, float storage -- see the TimingEntry comment).
//
// `applyJapaneseAdjustments` controls the PUA rename + geminate overlap pass,
// which piper.cpp runs only for OpenJTalk phoneme types.
inline std::vector<TimingEntry> computePhonemeTimings(const std::vector<float>& durations,
                                                      const std::vector<PhonemeId>& phonemeIds,
                                                      const PhonemeIdMap& idMap, int hopSize,
                                                      int sampleRate, bool applyJapaneseAdjustments,
                                                      std::size_t frontTrimSamples = 0) {
    std::vector<TimingEntry> timings;
    const std::vector<TimingSpan> spans =
        walkTimingSpans(durations, phonemeIds, hopSize, sampleRate, frontTrimSamples);
    if (spans.empty()) {
        return timings;
    }

    const std::unordered_map<PhonemeId, std::string> idToString = buildPhonemeIdToStringMap(idMap);

    timings.reserve(spans.size());
    for (const TimingSpan& span : spans) {
        std::string phonemeStr = kUnknownPhoneme;
        auto it = idToString.find(span.id);
        if (it != idToString.end()) {
            phonemeStr = it->second;
        } else if (span.id > 2 && span.id < 128) {
            // Printable ASCII ids double as their own character.
            phonemeStr = std::string(1, static_cast<char>(span.id));
        }

        TimingEntry info;
        info.phoneme = std::move(phonemeStr);
        info.start_time = static_cast<float>(span.start_time);
        info.end_time = static_cast<float>(span.end_time);
        info.start_frame = static_cast<int>(span.start_frame);
        info.end_frame = static_cast<int>(span.end_frame);
        timings.push_back(std::move(info));
    }

    if (applyJapaneseAdjustments) {
        applyJapanesePhonemeAdjustments(timings);
    }

    return timings;
}

}  // namespace piper

#endif  // PIPER_PLUS_TIMING_HELPERS_HPP
