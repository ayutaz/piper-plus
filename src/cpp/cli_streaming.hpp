#ifndef PIPER_PLUS_CLI_STREAMING_HPP_
#define PIPER_PLUS_CLI_STREAMING_HPP_

// The C++ CLI's --streaming flag (issue #1089).
//
// --streaming splits the input into sentences (text-splitter rules), infers
// one sentence at a time and writes each sentence's audio to stdout as raw
// PCM int16 little-endian mono, without a WAV header (the --output-raw
// format), before the next sentence is synthesized. It selects that output
// by itself; with --output-raw it is allowed and wins.
//
// It is refused while the arguments are parsed, so before the model loads,
// together with an output option the user wrote: -f/--output-file,
// -d/--output-dir, --output-timing and --test-mode. Only flags on the command
// line count: the default output directory (the working directory) is no
// reason to refuse. The message starts with
// "--streaming cannot be combined with --<flag>", as in the other CLIs.
//
// Units: a text line is split into sentences; a JSONL phoneme_ids line, a
// --raw-phonemes line and an SSML document (--ssml or a <speak> envelope,
// synthesized by the same SSML path as without --streaming) are one chunk
// each. Every chunk ends with --sentence-silence seconds of silence, the last
// one too: textToAudio() folds it into each sentence and each SSML segment,
// and the phoneme_ids / raw-phoneme chunks get it from appendSentenceSilence().

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace piper_plus {

inline constexpr const char* kStreamingConflictPrefix = "--streaming cannot be combined with ";

/// Output options the user wrote on the command line (not their defaults).
struct StreamingExplicitFlags {
    bool outputFile = false;    // -f / --output-file / --output_file
    bool outputDir = false;     // -d / --output-dir / --output_dir
    bool outputTiming = false;  // --output-timing / --output_timing
    bool testMode = false;      // --test-mode
};

/// The canonical name of the first given flag --streaming refuses, or nullptr.
inline const char* streamingConflictingFlag(const StreamingExplicitFlags& flags) {
    if (flags.outputFile) {
        return "--output-file";
    }
    if (flags.outputDir) {
        return "--output-dir";
    }
    if (flags.outputTiming) {
        return "--output-timing";
    }
    if (flags.testMode) {
        return "--test-mode";
    }
    return nullptr;
}

/// Whether the run writes raw PCM to stdout sentence by sentence.
/// Throws std::invalid_argument when --streaming comes with a refused flag.
inline bool cliStreamingSelectsRawStdout(bool streaming, const StreamingExplicitFlags& flags) {
    if (!streaming) {
        return false;
    }
    if (const char* flag = streamingConflictingFlag(flags)) {
        throw std::invalid_argument(std::string(kStreamingConflictPrefix) + flag +
                                    "; --streaming writes raw PCM to stdout");
    }
    return true;
}

/// Interleaved samples of `seconds` of silence, counted as textToAudio() does
/// (piper::plainSentenceSilenceSamples): trunc(seconds * sampleRate) frames,
/// the product in binary64 with `seconds` read as the decimal it was written
/// as (its shortest round-trip form, so 0.251f gives 4016 frames at 16000 Hz,
/// not 4015), times `channels` (docs/spec/ssml-contract.toml [synthesis]
/// plain_sentence_silence_samples, #1080). Header-only so the CLI test needs
/// no model library.
inline std::size_t sentenceSilenceSampleCount(float seconds, int sampleRate, int channels) {
    if (!(seconds > 0.0f) || sampleRate <= 0 || !std::isfinite(seconds)) {
        return 0;
    }
    double decimal = static_cast<double>(seconds);
    char buf[32];
    for (int precision = 1; precision <= 9; ++precision) {
        std::snprintf(buf, sizeof(buf), "%.*g", precision, static_cast<double>(seconds));
        const double d = std::strtod(buf, nullptr);
        if (static_cast<float>(d) == seconds) {
            decimal = d;
            break;
        }
    }
    const double frames = std::trunc(decimal * static_cast<double>(sampleRate));
    if (!(frames > 0.0)) {
        return 0;
    }
    return static_cast<std::size_t>(frames) * static_cast<std::size_t>(channels > 0 ? channels : 1);
}

/// Append the sentence silence to a chunk that textToAudio() did not make.
inline void appendSentenceSilence(std::vector<int16_t>& audio, float seconds, int sampleRate,
                                  int channels) {
    audio.insert(audio.end(), sentenceSilenceSampleCount(seconds, sampleRate, channels),
                 static_cast<int16_t>(0));
}

}  // namespace piper_plus

#endif  // PIPER_PLUS_CLI_STREAMING_HPP_
