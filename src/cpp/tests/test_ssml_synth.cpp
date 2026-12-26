/**
 * test_ssml_synth.cpp — SSML segment synthesis produces audio (model required).
 *
 * Issue #659: `synthesizeSsmlToBuffer` passed a do-nothing lambda as
 * `textToAudio`'s audioCallback. `textToAudio` clears the output buffer after
 * every sentence when a callback is installed, on the contract that the
 * callback has already copied the samples out; a `[](){}` satisfies the
 * `if (audioCallback)` test without copying anything, so the per-segment
 * buffer came back empty and every SSML CLI invocation wrote a WAV holding
 * only the `<break>` silence. Measured on dev before the fix:
 * `<speak>Hola mundo</speak>` -> 0 frames, and
 * `<speak>Hola<break time="200ms"/>mundo</speak>` -> 4410 frames, i.e. exactly
 * the 200 ms break and no speech at all.
 *
 * `src/cpp/tests/test_ssml.cpp` could not catch this: it covers the parser
 * only, and the parser was correct throughout. These tests drive the
 * synthesis loop itself, which is why it now lives in its own translation
 * unit (`src/cpp/ssml_synth.cpp`) instead of being a `static` function inside
 * main.cpp that no test can reach.
 *
 * Assertions are on SAMPLE COUNTS and on the presence of non-zero samples,
 * never on waveform content: the decoder is stochastic, so two runs of the
 * same text agree on length but not on samples.
 *
 * Requires the test model at test/models/multilingual-test-medium.onnx.
 * Auto-skips if it is absent.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../json.hpp"
#include "../piper.hpp"
#include "../ssml.hpp"
#include "../ssml_synth.hpp"

namespace fs = std::filesystem;

static std::string g_ssml_model_path;
static std::string g_ssml_config_path;
static bool g_ssml_model_found = false;

namespace {

// Does the buffer hold anything other than silence? A fix that restored the
// sample COUNT but appended zeros would still be broken, so every
// audio-producing assertion checks this rather than just `!empty()`.
bool hasNonZeroSample(const std::vector<int16_t> &audio) {
    return std::any_of(audio.begin(), audio.end(),
                       [](int16_t s) { return s != 0; });
}

} // namespace

class SsmlSynthTest : public ::testing::Test {
protected:
    piper::PiperConfig config;
    piper::Voice voice;

    static void SetUpTestSuite() {
        std::vector<std::string> searchPaths = {
            "test/models/multilingual-test-medium.onnx",
            "../test/models/multilingual-test-medium.onnx",
            "../../test/models/multilingual-test-medium.onnx",
        };
        for (const auto &path : searchPaths) {
            if (fs::exists(path)) {
                std::string configPath = path + ".json";
                if (fs::exists(configPath)) {
                    g_ssml_model_path = path;
                    g_ssml_config_path = configPath;
                    g_ssml_model_found = true;
                }
                break;
            }
        }
    }

    void SetUp() override {
        if (!g_ssml_model_found) {
            GTEST_SKIP() << "Test model not found; skipping SSML synthesis test";
        }

        std::optional<piper::SpeakerId> speakerId;
        loadVoice(config, g_ssml_model_path, g_ssml_config_path, voice,
                  speakerId, "cpu");
        piper::initialize(config);

        // Pin the Latin-script G2P the way the CLI's `--language es` does, so
        // the fixture text does not route through the English CMU path.
        if (!voice.modelConfig.languageIdMap ||
            voice.modelConfig.languageIdMap->count("es") == 0) {
            GTEST_SKIP() << "fixture model declares no 'es' language id; "
                            "skipping the Spanish-text SSML assertions";
        }
        voice.synthesisConfig.languageId =
            voice.modelConfig.languageIdMap->at("es");
    }

    void TearDown() override {
        if (g_ssml_model_found) {
            piper::terminate(config);
        }
    }

    int sampleRate() const { return voice.synthesisConfig.sampleRate; }

    // Run one SSML document through the production synthesis loop.
    std::size_t synthesizeSsml(const std::string &ssml,
                               std::vector<int16_t> &audio,
                               piper::SynthesisResult &result) {
        audio.clear();
        piper::synthesizeSsmlToBuffer(ssml, config, voice, result, audio);
        return audio.size();
    }
};

// The fixture is only meaningful while it can actually synthesize. Without
// this the whole suite could degrade to a silent pass if the model went
// missing — the same "the gate goes green when its subject disappears" shape
// that let #659 ship behind a parser-only test suite.
// Declared OUTSIDE the fixture on purpose. The fixture's SetUp() calls
// GTEST_SKIP() when the model is missing, and gtest applies a SetUp skip before
// the test body, so a gate written as TEST_F can never fail: with no model the
// suite reports `[ PASSED ] 0 tests` and exit code 0, which ctest calls a pass.
// Measured by running the binary from a directory where the relative model path
// does not resolve.
TEST(SsmlSynthGate, FixtureModelIsPresent) {
    bool found = false;
    for (const auto &path : {"test/models/multilingual-test-medium.onnx",
                             "../test/models/multilingual-test-medium.onnx",
                             "../../test/models/multilingual-test-medium.onnx"}) {
        if (fs::exists(path) && fs::exists(std::string(path) + ".json")) {
            found = true;
            break;
        }
    }
    EXPECT_TRUE(found)
        << "test/models/multilingual-test-medium.onnx (+ .json) must be "
           "present, otherwise every SSML synthesis case skips and the suite "
           "reports success while testing nothing";
}

// The #659 reproducer. RED on dev: audio.size() == 0.
TEST_F(SsmlSynthTest, SpeakOnlyDocumentProducesAudio) {
    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    const std::size_t samples =
        synthesizeSsml("<speak>Hola mundo</speak>", audio, result);

    ASSERT_GT(samples, 0u) << "SSML synthesis emitted no samples at all";
    EXPECT_TRUE(hasNonZeroSample(audio))
        << "SSML synthesis emitted " << samples << " samples of pure silence";
}

// A single-segment SSML document must carry the same audio as the same text
// submitted directly, since it runs the identical textToAudio call. RED on
// dev: the SSML side is 0 while the direct call is not.
TEST_F(SsmlSynthTest, SingleSegmentMatchesDirectTextToAudio) {
    std::vector<int16_t> ssmlAudio;
    piper::SynthesisResult ssmlResult;
    synthesizeSsml("<speak>Hola mundo</speak>", ssmlAudio, ssmlResult);

    std::vector<int16_t> directAudio;
    piper::SynthesisResult directResult;
    piper::textToAudio(config, voice, "Hola mundo", directAudio, directResult,
                       nullptr, nullptr);

    ASSERT_FALSE(directAudio.empty()) << "direct textToAudio produced nothing; "
                                        "the fixture itself is broken";
    EXPECT_EQ(ssmlAudio.size(), directAudio.size())
        << "SSML segment audio length diverged from the direct call";
}

// A <break> on a segment must add exactly its silence and nothing else. Both
// documents hold ONE segment with the same text, so the only difference is
// the break: no extra sentence boundary is introduced, which keeps this an
// exact assertion.
TEST_F(SsmlSynthTest, BreakAddsExactlyItsSilence) {
    std::vector<int16_t> withoutBreak;
    piper::SynthesisResult r1;
    synthesizeSsml("<speak>Hola</speak>", withoutBreak, r1);

    std::vector<int16_t> withBreak;
    piper::SynthesisResult r2;
    synthesizeSsml("<speak>Hola<break time=\"200ms\"/></speak>", withBreak, r2);

    ASSERT_GT(withoutBreak.size(), 0u);
    const std::size_t expectedSilence =
        static_cast<std::size_t>(0.2 * static_cast<double>(sampleRate()));
    ASSERT_GE(withBreak.size(), withoutBreak.size());
    EXPECT_EQ(withBreak.size() - withoutBreak.size(), expectedSilence);

    // The added tail must be the silence itself.
    for (std::size_t i = withoutBreak.size(); i < withBreak.size(); ++i) {
        ASSERT_EQ(withBreak[i], 0) << "break silence sample " << i
                                   << " is not zero";
    }
}

// Two text segments separated by a break must both be present. RED on dev:
// the result was 4410 samples = the break alone.
TEST_F(SsmlSynthTest, BothSidesOfABreakAreSynthesized) {
    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    const std::size_t samples = synthesizeSsml(
        "<speak>Hola<break time=\"200ms\"/>mundo</speak>", audio, result);

    const std::size_t breakSamples =
        static_cast<std::size_t>(0.2 * static_cast<double>(sampleRate()));
    ASSERT_GT(samples, breakSamples)
        << "output is not longer than the break silence, so at least one "
           "segment emitted nothing";
    EXPECT_TRUE(hasNonZeroSample(audio));

    // Speech must exist on BOTH sides of the silence run, not just one.
    const auto firstVoiced =
        std::find_if(audio.begin(), audio.end(),
                     [](int16_t s) { return s != 0; });
    const auto lastVoiced =
        std::find_if(audio.rbegin(), audio.rend(),
                     [](int16_t s) { return s != 0; });
    ASSERT_NE(firstVoiced, audio.end());
    const std::size_t firstIdx =
        static_cast<std::size_t>(std::distance(audio.begin(), firstVoiced));
    const std::size_t lastIdx =
        samples - 1 -
        static_cast<std::size_t>(std::distance(audio.rbegin(), lastVoiced));
    EXPECT_GT(lastIdx, firstIdx + breakSamples)
        << "voiced samples do not span a gap at least as wide as the break, "
           "so the two segments were not both synthesized";
}

// The reported audioSeconds must describe what the caller actually received.
// Before the fix it was accumulated from segResult.audioSeconds while the
// buffer stayed empty, so the CLI logged `audio=0.476 sec` for a 0-frame WAV.
TEST_F(SsmlSynthTest, ReportedAudioSecondsMatchesEmittedSamples) {
    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    const std::size_t samples = synthesizeSsml(
        "<speak>Hola<break time=\"200ms\"/>mundo</speak>", audio, result);

    ASSERT_GT(samples, 0u);
    const double emittedSeconds =
        static_cast<double>(samples) / static_cast<double>(sampleRate());
    EXPECT_NEAR(result.audioSeconds, emittedSeconds,
                1.0 / static_cast<double>(sampleRate()));
}

// lengthScale must be restored even though each segment multiplies it by its
// <prosody rate>, otherwise the rate of one document leaks into the next.
TEST_F(SsmlSynthTest, LengthScaleIsRestoredAfterSynthesis) {
    const float before = voice.synthesisConfig.lengthScale;

    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    synthesizeSsml("<speak><prosody rate=\"1.5\">Hola</prosody></speak>", audio,
                   result);

    EXPECT_FLOAT_EQ(voice.synthesisConfig.lengthScale, before);
}

// Each segment's timings are shifted by the audio already in the buffer, and
// the frame part of that shift divides by the model's hop size. It was the
// constant 256, while the segment's own frames come from the config's
// audio.hop_size, so a hop-512 model got a frame offset twice too large from
// the second segment on (issue #1084). Every entry's start_frame must stay
// where its start_time puts it.
TEST_F(SsmlSynthTest, SegmentFrameOffsetsUseTheConfigHopSize) {
    constexpr int kHop = 512;
    voice.configRoot["audio"]["hop_size"] = kHop;

    std::vector<int16_t> audio;
    piper::SynthesisResult result;
    synthesizeSsml("<speak>Hola<break time=\"200ms\"/>mundo</speak>", audio, result);

    ASSERT_TRUE(result.hasTimingInfo);
    ASSERT_FALSE(result.phonemeTimings.empty());
    const float lastStart = result.phonemeTimings.back().start_time;
    ASSERT_GT(lastStart, 0.2f) << "the last entry should belong to the segment after the break";
    for (const auto& entry : result.phonemeTimings) {
        const double framesFromTime = static_cast<double>(entry.start_time) *
                                      static_cast<double>(sampleRate()) / static_cast<double>(kHop);
        EXPECT_NEAR(static_cast<double>(entry.start_frame), framesFromTime, 2.0)
            << "phoneme " << entry.phoneme << " at " << entry.start_time << " s";
    }
}

// The production synthesis loop rejects an SSML document longer than
// `size_limit.max_code_points` (docs/spec/ssml-contract.toml, #1080) with
// std::length_error, which main.cpp reports to the user. It must not swallow
// the error and emit audio of a truncated or plain-text document, and nothing
// is appended to the buffer or left changed in the voice.
TEST_F(SsmlSynthTest, OversizedSsmlThrowsLengthError) {
    const std::string open = "<speak>";
    const std::string close = "</speak>";
    // One code point over the limit; each "\xC3\xA9" (U+00E9) is two UTF-8
    // bytes but one code point, so a byte count would already reject the
    // at-limit document below.
    const std::size_t atLimitBody = piper::ssml::kMaxSsmlCodePoints - open.size() - close.size();
    std::string body;
    for (std::size_t i = 0; i < atLimitBody; ++i) {
        body += "\xC3\xA9";
    }
    const std::string atLimit = open + body + close;
    const std::string overLimit = open + body + "a" + close;

    // At the limit the parser accepts it (not synthesized here: 100k
    // characters would take minutes on the CPU runner).
    EXPECT_NO_THROW(piper::ssml::parse(atLimit));

    const float lengthScale = voice.synthesisConfig.lengthScale;
    std::vector<int16_t> audio{1, 2, 3};
    piper::SynthesisResult result;
    EXPECT_THROW(piper::synthesizeSsmlToBuffer(overLimit, config, voice, result, audio),
                 std::length_error);
    EXPECT_EQ(audio, (std::vector<int16_t>{1, 2, 3}));
    EXPECT_EQ(voice.synthesisConfig.lengthScale, lengthScale);

    // The CLI checks before it opens the output file, with the same rule.
    EXPECT_THROW(piper::ssml::checkInputSize(overLimit), std::length_error);
    EXPECT_NO_THROW(piper::ssml::checkInputSize(atLimit));
    // Plain text is not SSML and is never checked.
    EXPECT_NO_THROW(piper::ssml::checkInputSize(std::string(200000, 'a')));
}

// ---------------------------------------------------------------------------
// `synthesis_cases` (tests/fixtures/ssml/contract.json, `[synthesis]` in
// docs/spec/ssml-contract.toml, #1080): the SSML synthesis loop follows the
// Python runtime (PiperVoice._synthesize_ssml_segments). Each case runs the
// production loop of synthesizeSsmlToBuffer through its internal seam with a
// fake model that records the text and rate of every segment and returns a
// short marker of non-zero samples. The recorded steps and the zero runs in
// the buffer must match `expected`: {"speech": text, "rate": r} per
// synthesized segment, {"silence": samples} per break and for the sentence
// silence that ends the document once. Adjacent silences (a break right
// before the sentence silence) are one zero run in the buffer, so they are
// compared summed. Needs no model.
// ---------------------------------------------------------------------------

namespace {

std::filesystem::path findSsmlFixture() {
    if (const char* env = std::getenv("PIPER_PLUS_SSML_FIXTURE")) {
        return std::filesystem::path(env);
    }
    std::filesystem::path dir = std::filesystem::current_path();
    for (int depth = 0; depth < 8; ++depth) {
        const auto candidate = dir / "tests" / "fixtures" / "ssml" / "contract.json";
        if (std::filesystem::exists(candidate)) {
            return candidate;
        }
        if (!dir.has_parent_path() || dir.parent_path() == dir) {
            break;
        }
        dir = dir.parent_path();
    }
    return {};
}

struct Step {
    bool speech;
    std::string text;         // speech
    double rate = 0.0;        // speech
    std::size_t samples = 0;  // silence
};

std::string describe(const std::vector<Step>& steps) {
    std::ostringstream out;
    for (const auto& st : steps) {
        if (st.speech) {
            out << "{speech \"" << st.text << "\" rate " << st.rate << "} ";
        } else {
            out << "{silence " << st.samples << "} ";
        }
    }
    return out.str();
}

}  // namespace

TEST(SsmlSynthContract, FixtureSynthesisCases) {
    const auto fixturePath = findSsmlFixture();
    ASSERT_FALSE(fixturePath.empty()) << "tests/fixtures/ssml/contract.json not found (set "
                                         "PIPER_PLUS_SSML_FIXTURE or run from the repo root)";
    std::ifstream in(fixturePath);
    std::stringstream buf;
    buf << in.rdbuf();
    const auto root = nlohmann::json::parse(buf.str());
    const auto& cases = root["synthesis_cases"];
    ASSERT_TRUE(cases.is_array()) << "fixture has no \"synthesis_cases\" array";
    ASSERT_FALSE(cases.empty());

    constexpr std::size_t kMarkerSamples = 7;

    for (const auto& c : cases) {
        const std::string id = c["id"].get<std::string>();
        SCOPED_TRACE("synthesis case id=" + id);

        piper::Voice voice;
        voice.synthesisConfig.sampleRate = c["sample_rate"].get<int>();
        voice.synthesisConfig.channels = 1;
        voice.synthesisConfig.lengthScale = 1.0f;
        voice.synthesisConfig.sentenceSilenceSeconds = c["sentence_silence"].get<float>();
        const float sentenceSilence = voice.synthesisConfig.sentenceSilenceSeconds;

        std::vector<Step> calls;
        int16_t marker = 0;
        auto fakeModel = [&](const std::string& text, std::vector<int16_t>& out,
                             piper::SynthesisResult&) {
            // No per-segment sentence silence: the loop turns it off.
            EXPECT_EQ(voice.synthesisConfig.sentenceSilenceSeconds, 0.0f) << "case " << id;
            calls.push_back({true, text, voice.synthesisConfig.lengthScale, 0});
            ++marker;
            out.assign(kMarkerSamples, marker);
        };

        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        piper::internal::synthesizeSsmlToBufferWith(c["ssml"].get<std::string>(), voice, result,
                                                    audio, fakeModel);
        EXPECT_EQ(voice.synthesisConfig.sentenceSilenceSeconds, sentenceSilence) << "restored";
        EXPECT_EQ(voice.synthesisConfig.lengthScale, 1.0f) << "restored";

        // The buffer as steps: each marker run is one speech call, each zero
        // run one (summed) silence.
        std::vector<Step> actual;
        std::size_t callIdx = 0;
        for (std::size_t i = 0; i < audio.size();) {
            std::size_t j = i;
            while (j < audio.size() && audio[j] == audio[i]) {
                ++j;
            }
            if (audio[i] == 0) {
                actual.push_back({false, "", 0.0, j - i});
            } else {
                ASSERT_LT(callIdx, calls.size()) << "case " << id << ": audio without a call";
                EXPECT_EQ(j - i, kMarkerSamples) << "case " << id << ": marker cut or padded";
                actual.push_back(calls[callIdx++]);
            }
            i = j;
        }
        EXPECT_EQ(callIdx, calls.size()) << "case " << id << ": a call left no audio";

        std::vector<Step> expected;
        for (const auto& e : c["expected"]) {
            if (e.contains("speech")) {
                expected.push_back(
                    {true, e["speech"].get<std::string>(), e["rate"].get<double>(), 0});
            } else if (!expected.empty() && !expected.back().speech) {
                expected.back().samples += e["silence"].get<std::size_t>();
            } else {
                expected.push_back({false, "", 0.0, e["silence"].get<std::size_t>()});
            }
        }

        SCOPED_TRACE("expected: " + describe(expected) + "\n  actual:   " + describe(actual));
        ASSERT_EQ(actual.size(), expected.size()) << "case " << id;
        for (std::size_t k = 0; k < expected.size(); ++k) {
            EXPECT_EQ(actual[k].speech, expected[k].speech) << "case " << id << " step " << k;
            if (expected[k].speech) {
                EXPECT_EQ(actual[k].text, expected[k].text) << "case " << id << " step " << k;
                EXPECT_NEAR(actual[k].rate, expected[k].rate, 1e-5)
                    << "case " << id << " step " << k;
            } else {
                EXPECT_EQ(actual[k].samples, expected[k].samples) << "case " << id << " step " << k;
            }
        }
    }
}

// Break silence is round_half_even(sample_rate * break_ms / 1000): at
// 22050 Hz 10 ms is 220.5 -> 220 and 30 ms is 661.5 -> 662 (it used to be
// truncated to 661). Checked through the same seam, without sentence silence.
TEST(SsmlSynthContract, BreakSamplesRoundHalfToEven) {
    for (const auto& row : {std::pair<int, std::size_t>{10, 220}, {30, 662}}) {
        piper::Voice voice;
        voice.synthesisConfig.sampleRate = 22050;
        voice.synthesisConfig.channels = 1;
        voice.synthesisConfig.sentenceSilenceSeconds = 0.0f;
        std::vector<int16_t> audio;
        piper::SynthesisResult result;
        piper::internal::synthesizeSsmlToBufferWith(
            "<speak><break time=\"" + std::to_string(row.first) + "ms\"/></speak>", voice, result,
            audio, [](const std::string&, std::vector<int16_t>&, piper::SynthesisResult&) {});
        EXPECT_EQ(audio.size(), row.second) << row.first << " ms";
    }
}

// ---------------------------------------------------------------------------
// Plain-text sentence silence (#1080, `plain_sentence_silence_cases` of
// tests/fixtures/ssml/contract.json, contract `[synthesis]`
// plain_sentence_silence_samples / sentence_silence_float).
//
// Outside SSML the silence after each sentence is
// trunc(sentence_silence * sample_rate) samples, the product taken in binary64
// with the float sentence_silence read as its shortest decimal (0.03f is
// 0.03, not 0.0299999993). The old float product gave 0.251f * 16000 = 4015.99
// -> 4015 and 1.001f * 16000 = 16016 where Python has 4016 and 16015.
//
// Each case runs the production plain paths with the fixture's sample rate:
// textToAudio (CLI), textToAudioFloat (C API one-shot) and
// phonemesToAudioFloat (C API synth_next). The same text is synthesized with
// sentence silence 0 and with the case's value; the difference is the
// silence, and it is all zeros at the end. noise is 0 so both runs have the
// same speech length. The sample rate only scales the silence here; the
// model's output is unchanged.
// ---------------------------------------------------------------------------
TEST_F(SsmlSynthTest, PlainSentenceSilenceCases) {
    const auto fixturePath = findSsmlFixture();
    ASSERT_FALSE(fixturePath.empty()) << "tests/fixtures/ssml/contract.json not found";
    std::ifstream in(fixturePath);
    std::stringstream buf;
    buf << in.rdbuf();
    const auto root = nlohmann::json::parse(buf.str());
    const auto& cases = root["plain_sentence_silence_cases"];
    ASSERT_TRUE(cases.is_array()) << "fixture has no \"plain_sentence_silence_cases\" array";
    ASSERT_FALSE(cases.empty());

    voice.synthesisConfig.noiseScale = 0.0f;
    voice.synthesisConfig.noiseW = 0.0f;

    // The three plain paths, each returning the sample count for `text`.
    auto viaInt16 = [&](const std::string& text, std::vector<int16_t>& out) {
        piper::SynthesisResult r;
        out.clear();
        piper::textToAudio(config, voice, text, out, r, nullptr);
    };
    auto viaFloat = [&](const std::string& text, std::vector<float>& out) {
        piper::SynthesisResult r;
        out.clear();
        piper::textToAudioFloat(config, voice, text, out, r, nullptr);
    };
    auto viaPhonemes = [&](const std::string& text, std::vector<float>& out) {
        piper::PhonemizeResult pr;
        piper::phonemizeText(voice, text, pr);
        out.clear();
        for (std::size_t i = 0; i < pr.phonemes.size(); ++i) {
            const std::vector<piper::ProsodyFeature>* prosody =
                i < pr.prosody.size() && !pr.prosody[i].empty() ? &pr.prosody[i] : nullptr;
            piper::SynthesisResult r;
            piper::phonemesToAudioFloat(config, voice, pr.phonemes[i], prosody, out, r, nullptr,
                                        i < pr.eos.size() ? pr.eos[i] : U'$');
        }
    };

    for (const auto& c : cases) {
        const std::string id = c["id"].get<std::string>();
        const std::string text = c["text"].get<std::string>();
        const std::size_t expected = c["silence_samples"].get<std::size_t>();
        SCOPED_TRACE("plain case id=" + id);
        voice.synthesisConfig.sampleRate = c["sample_rate"].get<int>();

        auto check = [&](const char* path, auto run) {
            using Buffer =
                std::vector<std::conditional_t<std::is_same_v<decltype(run), decltype(viaInt16)>,
                                               int16_t, float>>;
            Buffer without;
            Buffer with;
            voice.synthesisConfig.sentenceSilenceSeconds = 0.0f;
            run(text, without);
            voice.synthesisConfig.sentenceSilenceSeconds = c["sentence_silence"].get<float>();
            run(text, with);
            ASSERT_FALSE(without.empty()) << path;
            ASSERT_GE(with.size(), without.size()) << path;
            EXPECT_EQ(with.size() - without.size(), expected) << path;
            for (std::size_t i = without.size(); i < with.size(); ++i) {
                ASSERT_EQ(with[i], 0) << path << ": silence sample " << i;
            }
        };
        check("textToAudio", viaInt16);
        check("textToAudioFloat", viaFloat);
        check("phonemesToAudioFloat", viaPhonemes);
    }
}
