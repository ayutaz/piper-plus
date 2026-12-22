// The C++ CLI's --streaming flag (issue #1089).
//
// --streaming used to take effect only together with --output-raw and was
// silently ignored otherwise; it was also accepted with --output-timing. It
// now selects raw PCM on stdout by itself and refuses --output-timing, as
// the C# CLI does. main.cpp calls cliStreamingSelectsRawStdout() right after
// the flag loop; scripts/test_cpp_cli_timing.py checks the same two rules on
// the built binary (streaming_alone_writes_raw_pcm_per_sentence,
// streaming_refuses_output_timing).

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "cli_streaming.hpp"

TEST(CliStreamingTest, StreamingAloneSelectsRawStdout) {
    EXPECT_TRUE(piper_plus::cliStreamingSelectsRawStdout(true, false));
}

TEST(CliStreamingTest, WithoutStreamingTheOutputOptionsDecide) {
    EXPECT_FALSE(piper_plus::cliStreamingSelectsRawStdout(false, false));
    // --output-timing without --streaming stays allowed (any sink).
    EXPECT_FALSE(piper_plus::cliStreamingSelectsRawStdout(false, true));
}

TEST(CliStreamingTest, StreamingRefusesOutputTiming) {
    try {
        piper_plus::cliStreamingSelectsRawStdout(true, true);
        FAIL() << "--streaming with --output-timing must be refused";
    } catch (const std::invalid_argument &e) {
        // The C# CLI's message (PiperPlus.Cli/Program.cs).
        EXPECT_EQ(std::string(e.what()),
                  "--output-timing cannot be combined with --streaming; use ordinary WAV output.");
    }
}
