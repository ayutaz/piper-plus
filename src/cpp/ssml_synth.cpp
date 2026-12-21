#include "ssml_synth.hpp"

#include <algorithm>
#include <exception>

#include <spdlog/spdlog.h>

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

}  // namespace

void synthesizeSsmlToBuffer(const std::string &ssmlText, PiperConfig &config,
                            Voice &voice, SynthesisResult &result,
                            std::vector<int16_t> &audioBuffer) {
  auto segments = piper::ssml::parse(ssmlText);
  spdlog::info("SSML: parsed {} segment(s)", segments.size());

  const float originalLengthScale = voice.synthesisConfig.lengthScale;
  const int sampleRate = voice.synthesisConfig.sampleRate;
  const int hopSize = ssmlHopSize(voice);

  for (std::size_t segIdx = 0; segIdx < segments.size(); ++segIdx) {
    const auto &seg = segments[segIdx];

    if (!seg.text.empty()) {
      voice.synthesisConfig.lengthScale = originalLengthScale * seg.rate;
      std::vector<int16_t> segAudio;
      SynthesisResult segResult;
      try {
        // The audioCallback MUST be null here. textToAudio clears the output
        // buffer after every sentence when a callback is installed, on the
        // contract that the callback has already copied the samples out. A
        // do-nothing lambda satisfies the `if (audioCallback)` test without
        // copying anything, so segAudio came back empty and this whole path
        // emitted silence (issue #659).
        textToAudio(config, voice, seg.text, segAudio, segResult,
                    nullptr /* audioCallback */, nullptr);
      } catch (const std::exception &e) {
        spdlog::warn("SSML segment {} synthesis failed: {}", segIdx, e.what());
        voice.synthesisConfig.lengthScale = originalLengthScale;
        continue;
      }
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
      result.audioSeconds += static_cast<double>(segAudio.size()) /
                             static_cast<double>(sampleRate);
    }

    if (seg.breakMs > 0) {
      const std::size_t silenceSamples =
          static_cast<std::size_t>((static_cast<double>(seg.breakMs) / 1000.0) *
                                   static_cast<double>(sampleRate));
      audioBuffer.insert(audioBuffer.end(), silenceSamples, int16_t{0});
      result.audioSeconds +=
          static_cast<double>(silenceSamples) / static_cast<double>(sampleRate);
    }
  }

  voice.synthesisConfig.lengthScale = originalLengthScale;
  result.realTimeFactor = (result.audioSeconds > 0.0)
                              ? (result.inferSeconds / result.audioSeconds)
                              : 0.0;
}

} // namespace piper
