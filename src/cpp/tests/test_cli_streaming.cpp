// The C++ CLI's --streaming flag (issue #1089).
//
// --streaming used to take effect only together with --output-raw and was
// silently ignored otherwise. It now selects raw PCM on stdout by itself and
// is refused, before the model loads, with each output option the user
// writes: --output-file (-f), --output-dir (-d), --output-timing and
// --test-mode. main.cpp calls cliStreamingSelectsRawStdout() right after the
// flag loop and appendSentenceSilence() on the one-chunk paths;
// scripts/test_cpp_cli_timing.py checks the same rules on the built binary
// (the streaming_* cases).

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_streaming.hpp"

using piper_plus::StreamingExplicitFlags;

namespace {

std::string refusal(const StreamingExplicitFlags& flags) {
    try {
        piper_plus::cliStreamingSelectsRawStdout(true, flags);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

bool startsWith(const std::string& text, const std::string& prefix) {
    return text.rfind(prefix, 0) == 0;
}

}  // namespace

TEST(CliStreamingTest, StreamingAloneSelectsRawStdout) {
    // No output option written: the default output directory is no reason to
    // refuse, and --output-raw (not part of the flags) is allowed.
    EXPECT_TRUE(piper_plus::cliStreamingSelectsRawStdout(true, StreamingExplicitFlags{}));
}

TEST(CliStreamingTest, WithoutStreamingTheOutputOptionsDecide) {
    StreamingExplicitFlags all;
    all.outputFile = all.outputDir = all.outputTiming = all.testMode = true;
    EXPECT_FALSE(piper_plus::cliStreamingSelectsRawStdout(false, StreamingExplicitFlags{}));
    // Without --streaming every output option stays allowed.
    EXPECT_FALSE(piper_plus::cliStreamingSelectsRawStdout(false, all));
}

TEST(CliStreamingTest, StreamingRefusesOutputFile) {
    StreamingExplicitFlags flags;
    flags.outputFile = true;  // -f / --output-file / --output_file
    EXPECT_TRUE(startsWith(refusal(flags), "--streaming cannot be combined with --output-file"))
        << refusal(flags);
}

TEST(CliStreamingTest, StreamingRefusesOutputDir) {
    StreamingExplicitFlags flags;
    flags.outputDir = true;  // -d / --output-dir / --output_dir
    EXPECT_TRUE(startsWith(refusal(flags), "--streaming cannot be combined with --output-dir"))
        << refusal(flags);
}

TEST(CliStreamingTest, StreamingRefusesOutputTiming) {
    StreamingExplicitFlags flags;
    flags.outputTiming = true;
    EXPECT_TRUE(startsWith(refusal(flags), "--streaming cannot be combined with --output-timing"))
        << refusal(flags);
}

TEST(CliStreamingTest, StreamingRefusesTestMode) {
    StreamingExplicitFlags flags;
    flags.testMode = true;
    EXPECT_TRUE(startsWith(refusal(flags), "--streaming cannot be combined with --test-mode"))
        << refusal(flags);
}

TEST(CliStreamingTest, SentenceSilenceIsCountedAsTextToAudioCountsIt) {
    EXPECT_EQ(piper_plus::sentenceSilenceSampleCount(0.2f, 22050, 1), 4410u);
    EXPECT_EQ(piper_plus::sentenceSilenceSampleCount(0.5f, 22050, 2), 22050u);
    EXPECT_EQ(piper_plus::sentenceSilenceSampleCount(0.0f, 22050, 1), 0u);
    EXPECT_EQ(piper_plus::sentenceSilenceSampleCount(-1.0f, 22050, 1), 0u);
    // tests/fixtures/ssml/contract.json plain_sentence_silence_cases: the
    // product is taken in binary64 from the decimal the float was written as.
    EXPECT_EQ(piper_plus::sentenceSilenceSampleCount(0.251f, 16000, 1), 4016u);
    EXPECT_EQ(piper_plus::sentenceSilenceSampleCount(0.03f, 22050, 1), 661u);
    EXPECT_EQ(piper_plus::sentenceSilenceSampleCount(1.001f, 16000, 1), 16015u);
}

TEST(CliStreamingTest, AppendSentenceSilenceAddsZerosAfterTheChunk) {
    std::vector<int16_t> chunk = {7, -7, 7};
    piper_plus::appendSentenceSilence(chunk, 0.001f, 22050, 1);  // 22 samples
    ASSERT_EQ(chunk.size(), 3u + 22u);
    EXPECT_EQ(chunk[0], 7);
    EXPECT_EQ(chunk[2], 7);
    for (std::size_t i = 3; i < chunk.size(); ++i) {
        EXPECT_EQ(chunk[i], 0) << "sample " << i;
    }
}
