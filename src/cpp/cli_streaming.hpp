#ifndef PIPER_PLUS_CLI_STREAMING_HPP_
#define PIPER_PLUS_CLI_STREAMING_HPP_

// The C++ CLI's --streaming flag (issue #1089).
//
// --streaming splits the input into sentences (text-splitter rules), infers
// one sentence at a time and writes each sentence's audio to stdout as raw
// PCM int16 little-endian mono, without a WAV header (the --output-raw
// format), before the next sentence is synthesized. It selects that output
// by itself, as the C# CLI does; it used to take effect only together with
// --output-raw and was silently ignored otherwise.
//
// Combined with --output-timing it is refused, as in the C# CLI.

#include <stdexcept>

namespace piper_plus {

inline constexpr const char *kStreamingOutputTimingConflict =
    "--output-timing cannot be combined with --streaming; use ordinary WAV output.";

/// Whether the run writes raw PCM to stdout sentence by sentence.
/// Throws std::invalid_argument for --streaming with --output-timing.
inline bool cliStreamingSelectsRawStdout(bool streaming, bool outputTimingRequested) {
  if (!streaming) {
    return false;
  }
  if (outputTimingRequested) {
    throw std::invalid_argument(kStreamingOutputTimingConflict);
  }
  return true;
}

}  // namespace piper_plus

#endif  // PIPER_PLUS_CLI_STREAMING_HPP_
