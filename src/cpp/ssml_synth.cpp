#include "ssml_synth.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <exception>

#include "phoneme_timing_concat.hpp"
#include "ssml.hpp"

namespace piper {

namespace {

// The model's hop size, read the way piper.cpp's resolveHopSize does:
// audio.hop_size in the voice config, else 256. The SSML loop used the
// constant 256, so a model with another hop got segment frame offsets that
// disagreed with the frames inside each segment (issue #1084).
int ssmlHopSize(const Voice& voice) {
    constexpr int kDefaultHopSize = 256;
    const auto& root = voice.configRoot;
    if (root.contains("audio") && root["audio"].contains("hop_size") &&
        root["audio"]["hop_size"].is_number_integer()) {
        const int hop = root["audio"]["hop_size"].get<int>();
        if (hop > 0) {
            return hop;
        }
    }
    return kDefaultHopSize;
}

// Round half to even, as Python's round() does (`[synthesis]` in
// docs/spec/ssml-contract.toml): 220.5 -> 220, 661.5 -> 662. Written out
// rather than std::nearbyint so it does not depend on the floating-point
// environment's rounding mode.
double roundHalfEven(double x) {
    const double r = std::round(x);  // half away from zero
    if (std::fabs(x - std::trunc(x)) == 0.5) {
        return 2.0 * std::round(x / 2.0);
    }
    return r;
}

// Samples of silence for `seconds` at `sampleRate`, interleaved for
// `channels`: round_half_even(seconds * sample_rate) frames.
std::size_t silenceSamples(double seconds, int sampleRate, int channels) {
    const double frames = roundHalfEven(seconds * static_cast<double>(sampleRate));
    if (!(frames > 0.0)) {
        return 0;
    }
    return static_cast<std::size_t>(frames) * static_cast<std::size_t>(std::max(1, channels));
}

}  // namespace

// The segment loop, shared by the int16 (CLI) and float32 (C API) outputs.
// `synthText` synthesizes one segment's text into a buffer of `Sample`.
//
// Follows the Python runtime (PiperVoice._synthesize_ssml_segments; contract
// `[synthesis]`, #1080): each segment's text is synthesized at the caller's
// length_scale x the segment's rate WITHOUT the sentence silence (the voice's
// sentenceSilenceSeconds is 0 while a segment is synthesized); a <break> adds
// round_half_even(sample_rate * break_ms / 1000) samples of silence; and when
// anything was output, round_half_even(sentence_silence * sample_rate)
// samples of silence end the document, once. Callers must not add sentence
// silence on top.
template <typename Sample, typename SynthText>
void synthesizeSsmlSegments(const std::string& ssmlText, Voice& voice, SynthesisResult& result,
                            std::vector<Sample>& audioBuffer, SynthText&& synthText) {
    auto segments = piper::ssml::parse(ssmlText);
    spdlog::info("SSML: parsed {} segment(s)", segments.size());

    const float originalLengthScale = voice.synthesisConfig.lengthScale;
    const float originalSentenceSilence = voice.synthesisConfig.sentenceSilenceSeconds;
    const int sampleRate = voice.synthesisConfig.sampleRate;
    const int channels = voice.synthesisConfig.channels;
    const int hopSize = ssmlHopSize(voice);
    bool anyOutput = false;

    for (std::size_t segIdx = 0; segIdx < segments.size(); ++segIdx) {
        const auto& seg = segments[segIdx];

        if (!seg.text.empty()) {
            anyOutput = true;
            voice.synthesisConfig.lengthScale = originalLengthScale * seg.rate;
            voice.synthesisConfig.sentenceSilenceSeconds = 0.0f;
            std::vector<Sample> segAudio;
            SynthesisResult segResult;
            try {
                // synthText MUST pass a null audioCallback. textToAudio clears the output
                // buffer after every sentence when a callback is installed, on the
                // contract that the callback has already copied the samples out. A
                // do-nothing lambda satisfies the `if (audioCallback)` test without
                // copying anything, so segAudio came back empty and this whole path
                // emitted silence (issue #659).
                synthText(seg.text, segAudio, segResult);
            } catch (const std::exception& e) {
                spdlog::warn("SSML segment {} synthesis failed: {}", segIdx, e.what());
                voice.synthesisConfig.lengthScale = originalLengthScale;
                voice.synthesisConfig.sentenceSilenceSeconds = originalSentenceSilence;
                continue;
            }
            voice.synthesisConfig.sentenceSilenceSeconds = originalSentenceSilence;
            // Publish this segment's timing BEFORE its audio lands in the
            // buffer, shifted by what the buffer already holds. That offset is the
            // position the segment occupies in the stream the caller receives, so
            // it has to be read before the insert -- exactly the rule the five
            // aggregating paths in piper.cpp follow.
            //
            // Without this the per-segment timings were dropped and
            // result.hasTimingInfo stayed false, so main.cpp's write gate never
            // fired and `--ssml --output-timing FILE` produced no file at all
            // (issue #692). Same omission as #652; the SSML path was still inside
            // main.cpp when those five were fixed.
            {
                piper_plus::timing::ConcatCursor cursor;
                cursor.samples = audioBuffer.size();
                cursor.sampleRate = sampleRate;
                cursor.channels = std::max(1, voice.synthesisConfig.channels);
                cursor.hopSize = hopSize;
                piper_plus::timing::appendUnitTimings(result, segResult, cursor);
            }

            audioBuffer.insert(audioBuffer.end(), segAudio.begin(), segAudio.end());
            result.inferSeconds += segResult.inferSeconds;
            // Measure the segment as the samples it actually contributed rather
            // than trusting segResult.audioSeconds, which the trim branches of
            // synthesize() re-assign from the whole accumulated buffer (issue
            // #654). For a single-phrase segment the two agree; for a segment
            // holding several sentences they do not.
            result.audioSeconds +=
                static_cast<double>(segAudio.size()) / static_cast<double>(sampleRate);
        }

        if (seg.breakMs > 0) {
            anyOutput = true;
            // round_half_even(sample_rate * break_ms / 1000); it used to be
            // truncated (22050 Hz, 30 ms: 661 instead of 662).
            const std::size_t breakSamples =
                silenceSamples(static_cast<double>(seg.breakMs) / 1000.0, sampleRate, channels);
            audioBuffer.insert(audioBuffer.end(), breakSamples, Sample{0});
            result.audioSeconds += static_cast<double>(breakSamples) /
                                   static_cast<double>(sampleRate * std::max(1, channels));
        }
    }

    // The sentence silence ends the document once, when anything was output
    // (an empty `<speak></speak>` stays empty).
    if (anyOutput && originalSentenceSilence > 0.0f) {
        const std::size_t tailSamples =
            silenceSamples(floatAsShortestDecimal(originalSentenceSilence), sampleRate, channels);
        audioBuffer.insert(audioBuffer.end(), tailSamples, Sample{0});
        result.audioSeconds += static_cast<double>(tailSamples) /
                               static_cast<double>(sampleRate * std::max(1, channels));
    }

    voice.synthesisConfig.lengthScale = originalLengthScale;
    voice.synthesisConfig.sentenceSilenceSeconds = originalSentenceSilence;
    result.realTimeFactor =
        (result.audioSeconds > 0.0) ? (result.inferSeconds / result.audioSeconds) : 0.0;
}

namespace internal {

void synthesizeSsmlToBufferWith(const std::string& ssmlText, Voice& voice, SynthesisResult& result,
                                std::vector<int16_t>& audioBuffer,
                                const SsmlSegmentSynth& synthText) {
    synthesizeSsmlSegments(ssmlText, voice, result, audioBuffer, synthText);
}

}  // namespace internal

void synthesizeSsmlToBuffer(const std::string& ssmlText, PiperConfig& config, Voice& voice,
                            SynthesisResult& result, std::vector<int16_t>& audioBuffer) {
    internal::synthesizeSsmlToBufferWith(
        ssmlText, voice, result, audioBuffer,
        [&](const std::string& text, std::vector<int16_t>& out, SynthesisResult& segResult) {
            // The audioCallback MUST be null (issue #659): see the
            // comment at the call site in synthesizeSsmlSegments.
            textToAudio(config, voice, text, out, segResult, nullptr /* audioCallback */, nullptr);
        });
}

void synthesizeSsmlToFloatBuffer(const std::string& ssmlText, PiperConfig& config, Voice& voice,
                                 SynthesisResult& result, std::vector<float>& audioBuffer) {
    synthesizeSsmlSegments(
        ssmlText, voice, result, audioBuffer,
        [&](const std::string& text, std::vector<float>& out, SynthesisResult& segResult) {
            textToAudioFloat(config, voice, text, out, segResult, nullptr /* audioCallback */,
                             nullptr);
        });
}

} // namespace piper
