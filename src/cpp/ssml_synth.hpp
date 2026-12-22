// SSML segment synthesis (issue #659).
//
// Lives in its own translation unit rather than inside main.cpp so the
// SSML -> audio path can be driven from a test. The bug this file exists to
// prevent was invisible to src/cpp/tests/test_ssml.cpp, which covers only the
// parser: the parser produced correct segments while the synthesis loop
// emitted zero samples, so every SSML CLI invocation wrote a silent WAV.

#ifndef PIPER_PLUS_SSML_SYNTH_HPP
#define PIPER_PLUS_SSML_SYNTH_HPP

#include <functional>
#include <string>
#include <vector>

#include "piper.hpp"

namespace piper {

// Parse `ssmlText` and append the synthesized audio of every segment to
// `audioBuffer`, inserting each segment's <break> silence after it and
// applying its <prosody rate> as a length-scale multiplier. Follows the
// Python runtime (`[synthesis]` in docs/spec/ssml-contract.toml, #1080):
// segments are synthesized without the sentence silence, a break is
// round_half_even(sample_rate * break_ms / 1000) samples, and the sentence
// silence (round_half_even(sentenceSilenceSeconds * sample_rate) samples)
// ends the document once when anything was output. Callers must not add it
// again. Throws std::length_error for an oversized SSML document.
//
// `result` accumulates inferSeconds / audioSeconds across segments and gets
// realTimeFactor recomputed at the end. `voice.synthesisConfig.lengthScale`
// is restored before returning, including on the per-segment failure path.
void synthesizeSsmlToBuffer(const std::string &ssmlText, PiperConfig &config,
                            Voice &voice, SynthesisResult &result,
                            std::vector<int16_t> &audioBuffer);

// Float32 variant of synthesizeSsmlToBuffer for the C API, whose chunks are
// float32 (textToAudioFloat per segment, zeros for each <break>). Same
// segment loop, same std::length_error for an oversized SSML document.
void synthesizeSsmlToFloatBuffer(const std::string& ssmlText, PiperConfig& config, Voice& voice,
                                 SynthesisResult& result, std::vector<float>& audioBuffer);

namespace internal {

// Synthesizes one segment's text (at voice.synthesisConfig.lengthScale, which
// the loop sets to the caller's length_scale x the segment's rate) into `out`.
using SsmlSegmentSynth = std::function<void(const std::string& text, std::vector<int16_t>& out,
                                            SynthesisResult& segResult)>;

// Test seam, not public API: the segment loop of synthesizeSsmlToBuffer with
// the per-segment text synthesis replaced, so a test can run the loop with a
// fake model (tests/fixtures/ssml/contract.json `synthesis_cases`).
void synthesizeSsmlToBufferWith(const std::string& ssmlText, Voice& voice, SynthesisResult& result,
                                std::vector<int16_t>& audioBuffer,
                                const SsmlSegmentSynth& synthText);

}  // namespace internal

} // namespace piper

#endif // PIPER_PLUS_SSML_SYNTH_HPP
