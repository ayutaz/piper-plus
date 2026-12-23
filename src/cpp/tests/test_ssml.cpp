// SSML parser unit tests + cross-runtime contract parity.
//
// Mirrors the test matrix in src/rust/piper-plus-g2p/src/ssml.rs and the
// canonical Python implementation. Self-contained: only links gtest + the
// json.hpp header for fixture parsing, plus ../ssml.cpp.

#include <gtest/gtest.h>

#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"
#include "sentence_split.hpp"
#include "ssml.hpp"

namespace fs = std::filesystem;
using nlohmann::json;
using piper::ssml::isSsml;
using piper::ssml::parse;
using piper::ssml::parseBreakTime;
using piper::ssml::parseRate;
using piper::ssml::breakStrengthMs;
using piper::ssml::SsmlSegment;

namespace {

constexpr float kEps = 0.01f;

bool floatNear(float a, float b, float eps = kEps) {
  float d = a - b;
  if (d < 0) d = -d;
  return d < eps;
}

// ---------- is_ssml detection ----------

TEST(SsmlDetection, SpeakTag) {
  EXPECT_TRUE(isSsml("<speak>Hello</speak>"));
}

TEST(SsmlDetection, LeadingWhitespace) {
  EXPECT_TRUE(isSsml("  \n <speak>Hello</speak>"));
}

TEST(SsmlDetection, WithAttributes) {
  EXPECT_TRUE(isSsml("<speak version=\"1.0\" xml:lang=\"ja-JP\">Hi</speak>"));
}

TEST(SsmlDetection, PlainText) {
  EXPECT_FALSE(isSsml("Hello, world!"));
}

TEST(SsmlDetection, NonSpeakXml) {
  EXPECT_FALSE(isSsml("<root>Hello</root>"));
}

TEST(SsmlDetection, Empty) {
  EXPECT_FALSE(isSsml(""));
}

// Contract pin: detection is case-sensitive.
TEST(SsmlDetection, UppercaseNotDetected) {
  EXPECT_FALSE(isSsml("<SPEAK>Hi</SPEAK>"));
}

// Contract pin: `<speakers>` must NOT be detected as SSML (trailing `[\s>]`).
TEST(SsmlDetection, SpeakersTagNotMatched) {
  EXPECT_FALSE(isSsml("<speakers>Hi</speakers>"));
}

// ---------- Plain text fallback ----------

TEST(SsmlParse, PlainText) {
  auto segs = parse("Hello, world!");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_EQ(segs[0].text, "Hello, world!");
  EXPECT_EQ(segs[0].breakMs, 0u);
  EXPECT_TRUE(floatNear(segs[0].rate, 1.0f));
}

// ---------- Break with time ----------

TEST(SsmlParse, BreakTimeMs) {
  auto segs = parse(R"(<speak>Hello<break time="500ms"/>world</speak>)");
  ASSERT_EQ(segs.size(), 3u);
  EXPECT_EQ(segs[0].text, "Hello");
  EXPECT_EQ(segs[1].text, "");
  EXPECT_EQ(segs[1].breakMs, 500u);
  EXPECT_EQ(segs[2].text, "world");
}

TEST(SsmlParse, BreakTimeSeconds) {
  auto segs = parse(R"(<speak>Hello<break time="1.5s"/>world</speak>)");
  bool found = false;
  for (const auto &s : segs) {
    if (s.breakMs > 0) {
      EXPECT_EQ(s.breakMs, 1500u);
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

TEST(SsmlParse, BreakTimeBareNumber) {
  auto segs = parse(R"(<speak>Hello<break time="750"/>world</speak>)");
  bool found = false;
  for (const auto &s : segs) {
    if (s.breakMs > 0) {
      EXPECT_EQ(s.breakMs, 750u);
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

TEST(SsmlParse, BreakTimeInvalidFilteredOut) {
  // Invalid time parses to 0ms, which is filtered out by merge.
  auto segs = parse(R"(<speak>Hello<break time="abc"/>world</speak>)");
  ASSERT_EQ(segs.size(), 2u);
  EXPECT_EQ(segs[0].text, "Hello");
  EXPECT_EQ(segs[1].text, "world");
}

// ---------- Break with strength ----------

TEST(SsmlParse, BreakStrengthNoneDropped) {
  auto segs = parse(R"(<speak>Hello<break strength="none"/>world</speak>)");
  ASSERT_EQ(segs.size(), 2u);
  EXPECT_EQ(segs[0].text, "Hello");
  EXPECT_EQ(segs[1].text, "world");
}

TEST(SsmlParse, BreakStrengthMedium) {
  auto segs = parse(R"(<speak>Hello<break strength="medium"/>world</speak>)");
  bool found = false;
  for (const auto &s : segs) {
    if (s.breakMs > 0) {
      EXPECT_EQ(s.breakMs, 400u);
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

TEST(SsmlParse, BreakStrengthXStrong) {
  auto segs = parse(R"(<speak>Hello<break strength="x-strong"/>world</speak>)");
  bool found = false;
  for (const auto &s : segs) {
    if (s.breakMs > 0) {
      EXPECT_EQ(s.breakMs, 1000u);
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

TEST(SsmlParse, BreakBareDefaultsMedium) {
  auto segs = parse(R"(<speak>Hello<break/>world</speak>)");
  bool found = false;
  for (const auto &s : segs) {
    if (s.breakMs > 0) {
      EXPECT_EQ(s.breakMs, 400u);
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

// ---------- Prosody rate (named) ----------

TEST(SsmlParse, ProsodyRateSlow) {
  auto segs = parse(R"(<speak><prosody rate="slow">Hello</prosody></speak>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_TRUE(floatNear(segs[0].rate, 1.25f));
}

TEST(SsmlParse, ProsodyRateFast) {
  auto segs = parse(R"(<speak><prosody rate="fast">Hello</prosody></speak>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_TRUE(floatNear(segs[0].rate, 0.8f));
}

TEST(SsmlParse, ProsodyRateXSlow) {
  auto segs = parse(R"(<speak><prosody rate="x-slow">Hello</prosody></speak>)");
  EXPECT_TRUE(floatNear(segs[0].rate, 1.5f));
}

TEST(SsmlParse, ProsodyRateXFast) {
  auto segs = parse(R"(<speak><prosody rate="x-fast">Hello</prosody></speak>)");
  EXPECT_TRUE(floatNear(segs[0].rate, 0.6f));
}

// ---------- Prosody rate (percentage / bare float) ----------

TEST(SsmlParse, ProsodyRatePercent120) {
  auto segs = parse(R"(<speak><prosody rate="120%">Hello</prosody></speak>)");
  EXPECT_TRUE(floatNear(segs[0].rate, 100.0f / 120.0f));
}

TEST(SsmlParse, ProsodyRatePercent50) {
  auto segs = parse(R"(<speak><prosody rate="50%">Hello</prosody></speak>)");
  EXPECT_TRUE(floatNear(segs[0].rate, 2.0f));
}

TEST(SsmlParse, ProsodyRatePercentZeroFallback) {
  auto segs = parse(R"(<speak><prosody rate="0%">Hello</prosody></speak>)");
  EXPECT_TRUE(floatNear(segs[0].rate, 1.0f));
}

TEST(SsmlParse, ProsodyRateBareFloat) {
  auto segs = parse(R"(<speak><prosody rate="1.3">Hello</prosody></speak>)");
  EXPECT_TRUE(floatNear(segs[0].rate, 1.3f));
}

// ---------- Nested elements ----------

TEST(SsmlParse, NestedProsodyAndBreak) {
  auto segs = parse(
      R"(<speak><prosody rate="slow">Hello<break time="300ms"/>world</prosody></speak>)");
  ASSERT_EQ(segs.size(), 3u);
  EXPECT_EQ(segs[0].text, "Hello");
  EXPECT_TRUE(floatNear(segs[0].rate, 1.25f));
  EXPECT_EQ(segs[1].breakMs, 300u);
  EXPECT_EQ(segs[2].text, "world");
  EXPECT_TRUE(floatNear(segs[2].rate, 1.25f));
}

TEST(SsmlParse, NestedProsodyRateOverride) {
  auto segs = parse(
      R"(<speak><prosody rate="slow"><prosody rate="fast">inner</prosody></prosody></speak>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_TRUE(floatNear(segs[0].rate, 0.8f));
}

TEST(SsmlParse, TextOutsideAndInsideProsody) {
  auto segs = parse(
      R"(<speak>before <prosody rate="fast">inside</prosody> after</speak>)");
  ASSERT_GE(segs.size(), 3u);
  // Locate each named segment
  const SsmlSegment *before = nullptr;
  const SsmlSegment *inside = nullptr;
  const SsmlSegment *after = nullptr;
  for (const auto &s : segs) {
    if (s.text == "before") before = &s;
    else if (s.text == "inside") inside = &s;
    else if (s.text == "after") after = &s;
  }
  ASSERT_NE(before, nullptr);
  ASSERT_NE(inside, nullptr);
  ASSERT_NE(after, nullptr);
  EXPECT_TRUE(floatNear(before->rate, 1.0f));
  EXPECT_TRUE(floatNear(inside->rate, 0.8f));
  EXPECT_TRUE(floatNear(after->rate, 1.0f));
}

// ---------- Unknown tags ----------

TEST(SsmlParse, UnknownTagExtractsText) {
  auto segs = parse(R"(<speak><emphasis>important</emphasis></speak>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_EQ(segs[0].text, "important");
}

// ---------- XML error fallback ----------

TEST(SsmlParse, XmlErrorFallbackMismatchedTags) {
  auto segs = parse(R"(<speak>Hello</wrong>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_FALSE(segs[0].text.empty());
  // Tags should be stripped
  EXPECT_EQ(segs[0].text.find('<'), std::string::npos);
}

// ---------- Edge cases ----------

TEST(SsmlParse, EmptySpeak) {
  auto segs = parse("<speak></speak>");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_TRUE(segs[0].text.empty());
}

TEST(SsmlParse, SpeakOnlyWhitespace) {
  auto segs = parse("<speak>   \n  </speak>");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_TRUE(segs[0].text.empty());
}

TEST(SsmlParse, MultipleBreaksInSequence) {
  auto segs = parse(
      R"(<speak>Hello<break time="200ms"/><break time="300ms"/>world</speak>)");
  uint32_t first = 0, second = 0;
  int idx = 0;
  for (const auto &s : segs) {
    if (s.breakMs > 0) {
      if (idx == 0) first = s.breakMs;
      else if (idx == 1) second = s.breakMs;
      ++idx;
    }
  }
  EXPECT_EQ(first, 200u);
  EXPECT_EQ(second, 300u);
}

TEST(SsmlParse, ProsodyRateUnrecognizedName) {
  auto segs = parse(
      R"(<speak><prosody rate="unknown_name">text</prosody></speak>)");
  EXPECT_TRUE(floatNear(segs[0].rate, 1.0f));
}

TEST(SsmlParse, ProsodyWithoutRateAttribute) {
  auto segs = parse(
      R"(<speak><prosody volume="loud">text</prosody></speak>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_TRUE(floatNear(segs[0].rate, 1.0f));
}

// ---------- Japanese (UTF-8) ----------

TEST(SsmlParse, JapaneseText) {
  auto segs = parse(R"(<speak>こんにちは<break time="500ms"/>世界</speak>)");
  ASSERT_EQ(segs.size(), 3u);
  EXPECT_EQ(segs[0].text, "こんにちは");
  EXPECT_EQ(segs[1].breakMs, 500u);
  EXPECT_EQ(segs[2].text, "世界");
}

TEST(SsmlParse, JapaneseWithProsody) {
  auto segs = parse(
      R"(<speak><prosody rate="slow">ゆっくり話します</prosody></speak>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_EQ(segs[0].text, "ゆっくり話します");
  EXPECT_TRUE(floatNear(segs[0].rate, 1.25f));
}

// ---------- All strengths / rates (canonical tables) ----------

TEST(SsmlParse, AllBreakStrengths) {
  struct Row { const char *name; uint32_t ms; };
  static const Row rows[] = {
      {"none", 0},   {"x-weak", 100}, {"weak", 200},
      {"medium", 400}, {"strong", 700}, {"x-strong", 1000},
  };
  for (const auto &r : rows) {
    std::ostringstream ss;
    ss << R"(<speak>a<break strength=")" << r.name << R"("/>b</speak>)";
    auto segs = parse(ss.str());
    if (r.ms == 0) {
      ASSERT_EQ(segs.size(), 2u) << "strength=" << r.name;
    } else {
      bool found = false;
      for (const auto &s : segs) {
        if (s.breakMs > 0) {
          EXPECT_EQ(s.breakMs, r.ms) << "strength=" << r.name;
          found = true;
        }
      }
      EXPECT_TRUE(found) << "strength=" << r.name;
    }
  }
}

TEST(SsmlParse, AllNamedRates) {
  struct Row { const char *name; float rate; };
  static const Row rows[] = {
      {"x-slow", 1.5f}, {"slow", 1.25f}, {"medium", 1.0f},
      {"fast", 0.8f},   {"x-fast", 0.6f},
  };
  for (const auto &r : rows) {
    std::ostringstream ss;
    ss << R"(<speak><prosody rate=")" << r.name
       << R"(">text</prosody></speak>)";
    auto segs = parse(ss.str());
    ASSERT_FALSE(segs.empty()) << "rate=" << r.name;
    EXPECT_TRUE(floatNear(segs[0].rate, r.rate))
        << "rate=" << r.name << " got=" << segs[0].rate;
  }
}

// ---------- Break time sanitization ----------

TEST(SsmlParseBreakTime, NegativeClampedToZero) {
  EXPECT_EQ(parseBreakTime("-500ms"), 0u);
  EXPECT_EQ(parseBreakTime("-1s"), 0u);
  EXPECT_EQ(parseBreakTime("-1000"), 0u);

  auto segs = parse(R"(<speak>Hello<break time="-500ms"/>world</speak>)");
  for (const auto &s : segs) {
    EXPECT_EQ(s.breakMs, 0u);
    EXPECT_LT(s.breakMs, 4000000000u); // no wrap-cast
  }
}

TEST(SsmlParseBreakTime, OverflowClampedToMax) {
  constexpr uint32_t kMax = piper::ssml::kMaxBreakMs;
  EXPECT_EQ(parseBreakTime("999999s"), kMax);
  EXPECT_EQ(parseBreakTime("99999999999ms"), kMax);
  EXPECT_EQ(parseBreakTime("60001"), kMax);
  EXPECT_EQ(parseBreakTime("60000ms"), kMax);
  EXPECT_EQ(parseBreakTime("59999ms"), 59999u);
}

// Numbers are strict decimals (docs/spec/ssml-contract.toml [number], #1080):
// an exponent is not part of the grammar, so these are unparseable (0 ms).
// Before #1080 std::stod accepted them and "1e10ms" was clamped to 60 s.
TEST(SsmlParseBreakTime, ScientificNotationRejected) {
    EXPECT_EQ(parseBreakTime("1e10ms"), 0u);
    EXPECT_EQ(parseBreakTime("1e30ms"), 0u);
    EXPECT_EQ(parseBreakTime("-1e5ms"), 0u);
    EXPECT_EQ(parseBreakTime("1e2ms"), 0u);
    EXPECT_EQ(parseBreakTime("1e10x"), 0u);
}

// The number grammar `^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$` must match
// in full. std::stod / strtod read a prefix and accept hex, exponents,
// "inf" and leading whitespace, so none of those may get through.
TEST(SsmlParseBreakTime, StrictNumberGrammar) {
    EXPECT_EQ(parseBreakTime("+300ms"), 300u);
    EXPECT_EQ(parseBreakTime(".5s"), 500u);
    EXPECT_EQ(parseBreakTime("2.s"), 2000u);
    EXPECT_EQ(parseBreakTime("250.9ms"), 250u);
    EXPECT_EQ(parseBreakTime("5O0ms"), 0u);
    EXPECT_EQ(parseBreakTime("0x10ms"), 0u);
    EXPECT_EQ(parseBreakTime("1_000ms"), 0u);
    EXPECT_EQ(parseBreakTime("200 ms"), 0u);
    EXPECT_EQ(parseBreakTime("+-1ms"), 0u);
    EXPECT_EQ(parseBreakTime("."), 0u);
    EXPECT_EQ(parseBreakTime("ms"), 0u);
    EXPECT_EQ(parseBreakTime("s"), 0u);
    EXPECT_EQ(parseBreakTime("\xEF\xBC\x95\xEF\xBC\x90\xEF\xBC\x90ms"), 0u);  // full-width 500
    // Too many digits for binary64: +inf, which is clamped to the ceiling;
    // with a minus sign it is -inf, which is clamped to 0.
    const std::string huge(400, '9');
    EXPECT_EQ(parseBreakTime(huge + "ms"), piper::ssml::kMaxBreakMs);
    EXPECT_EQ(parseBreakTime("-" + huge + "ms"), 0u);
    // Many fraction digits underflow toward 0, they do not overflow.
    EXPECT_EQ(parseBreakTime("0." + std::string(400, '0') + "1ms"), 0u);

    EXPECT_TRUE(floatNear(parseRate("1.5x"), 1.0f));
    EXPECT_TRUE(floatNear(parseRate("2e0"), 1.0f));
    EXPECT_TRUE(floatNear(parseRate("inf"), 1.0f));
    EXPECT_TRUE(floatNear(parseRate("nan"), 1.0f));
    EXPECT_TRUE(floatNear(parseRate("5O%"), 1.0f));
    EXPECT_TRUE(floatNear(parseRate(huge), 1.0f));        // +inf -> default
    EXPECT_TRUE(floatNear(parseRate(huge + "%"), 1.0f));  // 100/inf = 0 -> default
    EXPECT_TRUE(floatNear(parseRate("10"), 5.0f));        // clamped to max_rate
    EXPECT_TRUE(floatNear(parseRate("10%"), 5.0f));       // 100/10 = 10 -> 5
}

namespace {
// A ',' decimal separator for the C++ global locale. It needs no installed
// locale, so the C++ half of LocaleIndependent runs on every runner.
struct CommaDecimal : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};
}  // namespace

// The numbers are parsed independently of the C and C++ global locales. Under
// a locale whose decimal separator is ',' strtod / std::stod read "1.5" as 1,
// and std::locale::global also changes the default locale of streams. The C++
// global locale always gets a ',' separator from a facet; the C locale also
// switches when the runner has such a locale installed (stock Ubuntu runners
// have none, and a skip there failed the skip allowlist gate).
TEST(SsmlParseBreakTime, LocaleIndependent) {
    const char* candidates[] = {"de_DE.UTF-8",         "de_DE.utf8",  "de_DE",
                                "German_Germany.1252", "fr_FR.UTF-8", "fr_FR.utf8"};
    const std::string previousC = std::setlocale(LC_ALL, nullptr);
    const char* chosenC = nullptr;
    for (const char* name : candidates) {
        if (std::setlocale(LC_ALL, name) != nullptr) {
            chosenC = name;
            break;
        }
    }
    const std::locale previousCpp =
        std::locale::global(std::locale(std::locale::classic(), new CommaDecimal));
    const std::string where = std::string("C locale ") + (chosenC ? chosenC : "(unchanged)");

    const uint32_t seconds = parseBreakTime("1.5s");
    const uint32_t millis = parseBreakTime("250.9ms");
    const float rate = parseRate("1.5");
    const float pct = parseRate("50.0%");

    std::locale::global(previousCpp);
    std::setlocale(LC_ALL, previousC.c_str());

    EXPECT_EQ(seconds, 1500u) << where;
    EXPECT_EQ(millis, 250u) << where;
    EXPECT_TRUE(floatNear(rate, 1.5f)) << where << " got " << rate;
    EXPECT_TRUE(floatNear(pct, 2.0f)) << where << " got " << pct;
}

TEST(SsmlParseBreakTime, InfNanRejected) {
  EXPECT_EQ(parseBreakTime("inf"), 0u);
  EXPECT_EQ(parseBreakTime("infms"), 0u);
  EXPECT_EQ(parseBreakTime("-infms"), 0u);
  EXPECT_EQ(parseBreakTime("nan"), 0u);
  EXPECT_EQ(parseBreakTime("NaNms"), 0u);
  EXPECT_EQ(parseBreakTime("INF"), 0u);
}

TEST(SsmlParseBreakTime, ZeroPassthrough) {
  EXPECT_EQ(parseBreakTime("0ms"), 0u);
  EXPECT_EQ(parseBreakTime("0s"), 0u);
  EXPECT_EQ(parseBreakTime("0"), 0u);
  EXPECT_EQ(parseBreakTime("0.0ms"), 0u);

  EXPECT_EQ(parseBreakTime("500x"), 0u);
  EXPECT_EQ(parseBreakTime(""), 0u);
  EXPECT_EQ(parseBreakTime("abc"), 0u);
}

// ---------- Large input + stress ----------

TEST(SsmlParse, LargeText) {
  std::string big;
  big.reserve(50000);
  big += "<speak>";
  for (int i = 0; i < 5000; ++i) {
    big += "hello ";
  }
  big += "</speak>";
  auto segs = parse(big);
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_GT(segs[0].text.size(), 10000u);
}

// ---------- XML entity decoding ----------

TEST(SsmlParse, EntityDecodingInText) {
  auto segs = parse(R"(<speak>Tom &amp; Jerry</speak>)");
  ASSERT_EQ(segs.size(), 1u);
  EXPECT_EQ(segs[0].text, "Tom & Jerry");
}

// ---------- Fixture parity (forward-compat) ----------
//
// Asserts the C++ constants match the canonical contract fixture. If
// docs/spec/ssml-contract.toml + tests/fixtures/ssml/contract.json drift
// from the C++ values, this test fails — guarding against silent breakage
// of cross-runtime byte-for-byte parity.

namespace {

fs::path resolveFixturePath() {
  // 1) PIPER_PLUS_SSML_FIXTURE env override
  if (const char *env = std::getenv("PIPER_PLUS_SSML_FIXTURE")) {
    return fs::path(env);
  }
  // 2) Search upwards from the current working directory for
  //    tests/fixtures/ssml/contract.json. The CTest WORKING_DIRECTORY is
  //    set to ${CMAKE_SOURCE_DIR} for most tests, but in standalone runs
  //    the test binary may live a few levels deep — walk upwards a bit.
  fs::path cwd = fs::current_path();
  for (int depth = 0; depth < 8; ++depth) {
    fs::path candidate = cwd / "tests" / "fixtures" / "ssml" / "contract.json";
    if (fs::exists(candidate)) {
      return candidate;
    }
    if (!cwd.has_parent_path()) break;
    cwd = cwd.parent_path();
  }
  return fs::path();
}

json loadFixture(const fs::path& fixturePath) {
    std::ifstream f(fixturePath);
    std::stringstream buf;
    buf << f.rdbuf();
    return json::parse(buf.str());
}

} // namespace

TEST(SsmlContract, FixtureMatchesCppConstants) {
  fs::path fixturePath = resolveFixturePath();
  if (fixturePath.empty() || !fs::exists(fixturePath)) {
    GTEST_SKIP() << "SSML contract fixture not found (set PIPER_PLUS_SSML_FIXTURE "
                    "or run from repo root)";
  }

  json root = loadFixture(fixturePath);

  // break_strength.map: every entry must match breakStrengthMs().
  for (auto &el : root["break_strength"]["map"].items()) {
    uint32_t expected = el.value().get<uint32_t>();
    EXPECT_EQ(breakStrengthMs(el.key()), expected)
        << "strength=" << el.key();
  }
  // default_ms == medium == 400
  EXPECT_EQ(breakStrengthMs("medium"),
            root["break_strength"]["default_ms"].get<uint32_t>());
  // unknown_strength_fallback_ms
  EXPECT_EQ(
      breakStrengthMs("definitely-not-a-strength"),
      root["break_strength"]["unknown_strength_fallback_ms"].get<uint32_t>());

  // prosody_rate.named_map: every entry must match parseRate().
  for (auto &el : root["prosody_rate"]["named_map"].items()) {
    float expected = el.value().get<float>();
    EXPECT_TRUE(floatNear(parseRate(el.key()), expected))
        << "rate=" << el.key();
  }
  // default_rate == 1.0
  EXPECT_TRUE(floatNear(parseRate("not-a-rate"),
                        root["prosody_rate"]["default_rate"].get<float>()));

  // break_time fallback: unparseable -> 0 ms
  EXPECT_EQ(parseBreakTime("garbage"),
            root["break_time"]["unparseable_fallback_ms"].get<uint32_t>());

  // segment_defaults: confirm SsmlSegment default-constructs to the
  // contract values.
  SsmlSegment def{};
  EXPECT_EQ(def.text, root["segment_defaults"]["text"].get<std::string>());
  EXPECT_EQ(def.breakMs,
            root["segment_defaults"]["break_ms"].get<uint32_t>());
  EXPECT_TRUE(floatNear(def.rate,
                        root["segment_defaults"]["rate"].get<float>()));

  // detection: leading Unicode White_Space, then `<speak` followed by XML
  // whitespace or `>`; anchored at the start, case-sensitive.
  ASSERT_TRUE(root["detection"]["case_sensitive"].get<bool>());
  EXPECT_TRUE(isSsml(" \n<speak>Hi</speak>"));
  EXPECT_FALSE(isSsml("<SPEAK>Hi</SPEAK>"));
  EXPECT_FALSE(isSsml("x<speak>Hi</speak>"));
  EXPECT_FALSE(isSsml("<speakers>Hi</speakers>"));
  EXPECT_FALSE(isSsml("<speak"));

  // Ceilings and the empty `time` value (#1080).
  EXPECT_EQ(piper::ssml::kMaxBreakMs, root["break_time"]["max_ms"].get<uint32_t>());
  EXPECT_EQ(parseBreakTime(""), root["break_time"]["empty_value_ms"].get<uint32_t>());
  EXPECT_EQ(static_cast<double>(piper::ssml::kMaxRate),
            root["prosody_rate"]["max_rate"].get<double>());
  EXPECT_EQ(piper::ssml::kMaxSsmlCodePoints,
            root["size_limit"]["max_code_points"].get<std::size_t>());
  EXPECT_EQ(root["size_limit"]["unit"].get<std::string>(), "unicode_code_points");
}

// UTF-8 encoding of one code point (test helper).
std::string utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// Every code point of `whitespace.code_points` (Unicode White_Space) is
// skipped before `<speak` and trimmed from attribute values. Code points
// that a language's own whitespace class accepts but White_Space does not
// (U+FEFF, U+001C..U+001F, U+200B, U+180E) are not.
TEST(SsmlContract, FixtureWhitespaceSet) {
    fs::path fixturePath = resolveFixturePath();
    ASSERT_FALSE(fixturePath.empty() || !fs::exists(fixturePath))
        << "tests/fixtures/ssml/contract.json not found";
    json root = loadFixture(fixturePath);
    const json& cps = root["whitespace"]["code_points"];
    ASSERT_TRUE(cps.is_array());
    EXPECT_EQ(cps.size(), 25u);
    EXPECT_EQ(root["whitespace"]["property"].get<std::string>(), "White_Space");

    for (const auto& v : cps) {
        const uint32_t cp = v.get<uint32_t>();
        const std::string ws = utf8(cp);
        SCOPED_TRACE("code point U+" + std::to_string(cp));
        EXPECT_TRUE(isSsml(ws + "<speak>Hi</speak>"));
        EXPECT_TRUE(isSsml(ws + ws + "<speak>Hi</speak>"));
        auto segs = parse(ws + "<speak>Hi<break time=\"300ms\"/>yo</speak>");
        ASSERT_EQ(segs.size(), 3u);
        EXPECT_EQ(segs[0].text, "Hi");
        EXPECT_EQ(segs[1].breakMs, 300u);
        EXPECT_EQ(segs[2].text, "yo");
        EXPECT_EQ(parseBreakTime(ws + "300ms" + ws), 300u);
        EXPECT_TRUE(floatNear(parseRate(ws + "slow" + ws), 1.25f));
        EXPECT_TRUE(floatNear(parseRate(ws + "50%" + ws), 2.0f));
    }

    // After `<speak` detection accepts any White_Space code point (multi-byte
    // UTF-8 included) or `>`, and nothing else (not `/`, not a letter).
    for (const auto& v : cps) {
        const uint32_t cp = v.get<uint32_t>();
        SCOPED_TRACE("after tag name U+" + std::to_string(cp));
        EXPECT_TRUE(isSsml("<speak" + utf8(cp) + ">Hello</speak>"));
    }
    EXPECT_TRUE(isSsml("<speak>Hello</speak>"));
    EXPECT_FALSE(isSsml("<speak/>"));
    EXPECT_FALSE(isSsml("<speakers>Hello</speakers>"));
    EXPECT_FALSE(isSsml("<speak"));

    for (uint32_t cp : {0xFEFFu, 0x1Cu, 0x1Du, 0x1Eu, 0x1Fu, 0x200Bu, 0x180Eu}) {
        SCOPED_TRACE("non-whitespace U+" + std::to_string(cp));
        for (const auto& v : cps) {
            ASSERT_NE(v.get<uint32_t>(), cp);
        }
        const std::string other = utf8(cp);
        EXPECT_FALSE(isSsml(other + "<speak>Hi</speak>"));
        EXPECT_FALSE(isSsml("<speak" + other + ">Hi</speak>"));
        EXPECT_EQ(parseBreakTime(other + "300ms"), 0u);
        EXPECT_TRUE(floatNear(parseRate(other + "slow"), 1.0f));
    }
}

// `walk_semantics`: the four rules every runtime implements.
TEST(SsmlContract, FixtureWalkSemantics) {
    fs::path fixturePath = resolveFixturePath();
    ASSERT_FALSE(fixturePath.empty() || !fs::exists(fixturePath))
        << "tests/fixtures/ssml/contract.json not found";
    json root = loadFixture(fixturePath);
    const json& walk = root["walk_semantics"];

    ASSERT_TRUE(walk["tail_inherits_parent_rate"].get<bool>());
    auto tail = parse(
        R"(<speak><prosody rate="slow">A<prosody rate="fast">B</prosody>C</prosody></speak>)");
    ASSERT_EQ(tail.size(), 3u);
    EXPECT_TRUE(floatNear(tail[2].rate, 1.25f));

    ASSERT_TRUE(walk["merge_drops_empty_zero_break"].get<bool>());
    auto merged = parse(R"(<speak>A<break time="0ms"/><break time="5ms"/>B</speak>)");
    ASSERT_EQ(merged.size(), 3u);
    EXPECT_EQ(merged[1].breakMs, 5u);

    ASSERT_EQ(walk["empty_result_replacement"].get<std::string>(), "single empty segment");
    auto empty = parse("<speak> </speak>");
    ASSERT_EQ(empty.size(), 1u);
    EXPECT_EQ(empty[0].text, root["segment_defaults"]["text"].get<std::string>());
    EXPECT_EQ(empty[0].breakMs, root["segment_defaults"]["break_ms"].get<uint32_t>());
    EXPECT_TRUE(floatNear(empty[0].rate, root["segment_defaults"]["rate"].get<float>()));

    ASSERT_TRUE(walk["strip_xml_namespace_for_tag_match"].get<bool>());
    auto ns = parse(
        R"(<speak xmlns="http://www.w3.org/2001/10/synthesis"><prosody rate="fast">A</prosody></speak>)");
    ASSERT_EQ(ns.size(), 1u);
    EXPECT_TRUE(floatNear(ns[0].rate, 0.8f));
}

// `size_cases`: an SSML input longer than `size_limit.max_code_points` code
// points makes parse() throw std::length_error; at the limit it parses. Plain
// text (no `<speak`) is never checked. The astral cases count one code point
// per 4-byte UTF-8 sequence, not bytes.
TEST(SsmlContract, FixtureSizeCases) {
    fs::path fixturePath = resolveFixturePath();
    ASSERT_FALSE(fixturePath.empty() || !fs::exists(fixturePath))
        << "tests/fixtures/ssml/contract.json not found";
    json root = loadFixture(fixturePath);
    const json& sizeCases = root["size_cases"];
    ASSERT_TRUE(sizeCases.is_array()) << "fixture has no \"size_cases\" array";
    ASSERT_FALSE(sizeCases.empty());

    for (const auto& c : sizeCases) {
        const std::string id = c["id"].get<std::string>();
        const json& parts = c["ssml_parts"];
        const std::string repeat = parts["repeat"].get<std::string>();
        const std::size_t count = parts["count"].get<std::size_t>();
        std::string body;
        body.reserve(repeat.size() * count);
        for (std::size_t i = 0; i < count; ++i) {
            body += repeat;
        }
        const std::string input =
            parts["prefix"].get<std::string>() + body + parts["suffix"].get<std::string>();
        SCOPED_TRACE("size case id=" + id);

        if (c["error"].get<bool>()) {
            EXPECT_THROW(parse(input), std::length_error) << "case " << id;
        } else {
            std::vector<SsmlSegment> segs;
            ASSERT_NO_THROW(segs = parse(input)) << "case " << id;
            ASSERT_EQ(segs.size(), 1u) << "case " << id;
            EXPECT_TRUE(segs[0].text == body) << "case " << id << ": text differs";
            EXPECT_EQ(segs[0].breakMs, 0u) << "case " << id;
            EXPECT_TRUE(floatNear(segs[0].rate, 1.0f)) << "case " << id;
        }
    }
}

// Parse every entry of one fixture list (`cases` or `xml_cases`) and compare
// with the expected segments (count, text and break_ms exact; rate within
// 1e-5). The expected values come from the canonical Python parser, and every
// runtime agrees on every case (#1080). EXPECT + continue (not ASSERT) so one
// bad case does not hide the ones after it.
void expectFixtureListParsesIdentically(const char* key) {
    fs::path fixturePath = resolveFixturePath();
    ASSERT_FALSE(fixturePath.empty() || !fs::exists(fixturePath))
        << "tests/fixtures/ssml/contract.json not found (set "
           "PIPER_PLUS_SSML_FIXTURE or run from repo root)";

    json root = loadFixture(fixturePath);
    const json& cases = root[key];
    ASSERT_TRUE(cases.is_array()) << "fixture has no \"" << key << "\" array";
    ASSERT_GE(cases.size(), 20u) << "fixture \"" << key << "\" unexpectedly small";

    for (const auto& c : cases) {
        const std::string id = c["id"].get<std::string>();
        const std::string input = c["ssml"].get<std::string>();
        const json& expected = c["expected"];
        auto segs = parse(input);

        std::ostringstream actual;
        for (const auto& s : segs) {
            actual << "{text=\"" << s.text << "\", break_ms=" << s.breakMs << ", rate=" << s.rate
                   << "} ";
        }
        SCOPED_TRACE(std::string(key) + " case id=" + id + "\n  expected: " + expected.dump() +
                     "\n  actual:   " + actual.str());

        EXPECT_EQ(segs.size(), expected.size()) << "segment count, case " << id;
        if (segs.size() != expected.size()) {
            continue;
        }
        for (size_t i = 0; i < segs.size(); ++i) {
            const json& e = expected[i];
            EXPECT_EQ(segs[i].text, e["text"].get<std::string>())
                << "case " << id << " segment " << i << " text";
            EXPECT_EQ(segs[i].breakMs, e["break_ms"].get<uint32_t>())
                << "case " << id << " segment " << i << " break_ms";
            const double expRate = e["rate"].get<double>();
            EXPECT_LE(std::fabs(static_cast<double>(segs[i].rate) - expRate), 1e-5)
                << "case " << id << " segment " << i << " rate: expected " << expRate << ", actual "
                << segs[i].rate;
        }
    }
}

// SSML walk semantics and trimming (`cases`).
TEST(SsmlContract, FixtureCasesParseIdentically) { expectFixtureListParsesIdentically("cases"); }

// XML well-formedness as ElementTree (expat) decides it, and how text joins
// around comments, CDATA and PIs (`xml_cases`).
TEST(SsmlContract, FixtureXmlCasesParseIdentically) {
    expectFixtureListParsesIdentically("xml_cases");
}

// `envelope_cases`: the sentence-split entry points hand an SSML envelope on
// as ONE unit. The units come from piper::ssml::splitKeepingSsml, the helper
// that textToAudioStreaming and the C API's piper_plus_synth_start split
// with, around the same header-only sentence splitter they use
// (splitTextToSentencesIn, default chunk size). Each text is a complete
// envelope with two sentences ("A. B."): whole_unit=true gives one unit (the
// text itself, so equal after trimming White_Space too), false gives two or
// more.
TEST(SsmlContract, FixtureEnvelopeCasesKeepOneUnit) {
    fs::path fixturePath = resolveFixturePath();
    ASSERT_FALSE(fixturePath.empty() || !fs::exists(fixturePath))
        << "tests/fixtures/ssml/contract.json not found";
    json root = loadFixture(fixturePath);
    const json& envelopeCases = root["envelope_cases"];
    ASSERT_TRUE(envelopeCases.is_array()) << "fixture has no \"envelope_cases\" array";
    ASSERT_FALSE(envelopeCases.empty());

    const json& env = root["ssml_envelope"];
    EXPECT_EQ(env["prefix"].get<std::string>(), "<speak");
    EXPECT_TRUE(env["case_sensitive"].get<bool>());
    EXPECT_TRUE(env["tag_name_boundary_required"].get<bool>());

    for (const auto& c : envelopeCases) {
        const std::string id = c["id"].get<std::string>();
        const std::string text = c["text"].get<std::string>();
        const bool wholeUnit = c["whole_unit"].get<bool>();
        SCOPED_TRACE("envelope case id=" + id);

        EXPECT_EQ(piper::ssml::isSsmlEnvelope(text), wholeUnit) << "case " << id;
        const auto units = piper::ssml::splitKeepingSsml(text, [](const std::string& t) {
            return piper::splitTextToSentencesIn(t, piper::SentenceSplitMode::Multilingual, 0);
        });
        if (wholeUnit) {
            ASSERT_EQ(units.size(), 1u) << "case " << id;
            EXPECT_EQ(units[0], text) << "case " << id;
        } else {
            EXPECT_GE(units.size(), 2u) << "case " << id;
        }
    }

    // `<speak/>` is an envelope (one unit) but not SSML for the parser.
    EXPECT_TRUE(piper::ssml::isSsmlEnvelope("<speak/>A. B.</speak>"));
    EXPECT_FALSE(isSsml("<speak/>A. B.</speak>"));
    EXPECT_FALSE(piper::ssml::isSsmlEnvelope("<speak"));
    EXPECT_FALSE(piper::ssml::isSsmlEnvelope("<speaker>A. B.</speak>"));
}

} // namespace
