#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

#include "../json.hpp"
#include "../phoneme_silence.hpp"

namespace {

using json = nlohmann::json;

json loadFixture() {
#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif
    std::ifstream stream(std::filesystem::path(PIPER_PLUS_SOURCE_DIR) /
                         "tests/fixtures/cli/phoneme_silence_args.json");
    EXPECT_TRUE(stream.good());
    json fixture;
    stream >> fixture;
    return fixture;
}

TEST(PhonemeSilenceCliTest, CanonicalValueDoesNotConsumeFollowingFlag) {
    const std::string canonical = "_:0.25";
    const std::string nextFlag = "--phoneme-silence";
    ASSERT_TRUE(piper::phonemeSilenceUsesCanonicalValue(canonical, &nextFlag));

    const auto value = piper::parsePhonemeSilenceValue(canonical, nullptr);
    EXPECT_EQ(value.phoneme, "_");
    EXPECT_FLOAT_EQ(value.seconds, 0.25f);
}

TEST(PhonemeSilenceCliTest, CanonicalAndLegacyValuesCanBeMixed) {
    const std::string canonical = "a:0.5";
    const auto canonicalValue = piper::parsePhonemeSilenceValue(canonical, nullptr);
    const std::string legacySeconds = "0.25";
    const auto legacyValue = piper::parsePhonemeSilenceValue("a:b", &legacySeconds);

    EXPECT_EQ(canonicalValue.phoneme, "a");
    EXPECT_FLOAT_EQ(canonicalValue.seconds, 0.5f);
    EXPECT_EQ(legacyValue.phoneme, "a:b");
    EXPECT_FLOAT_EQ(legacyValue.seconds, 0.25f);
}

TEST(PhonemeSilenceCliTest, CanonicalFixtureIsRepeatable) {
    const auto fixture = loadFixture();
    const auto& args = fixture.at("cases").at(0).at("args");
    std::map<std::string, float> parsed;

    for (std::size_t i = 0; i < args.size(); ++i) {
        ASSERT_EQ(args.at(i).get<std::string>(), "--phoneme-silence");
        ASSERT_LT(i + 1, args.size());
        const auto first = args.at(++i).get<std::string>();
        const auto next = (i + 1 < args.size())
                              ? std::optional<std::string>(args.at(i + 1).get<std::string>())
                              : std::nullopt;
        ASSERT_TRUE(piper::phonemeSilenceUsesCanonicalValue(first, next ? &next.value() : nullptr));
        const auto value = piper::parsePhonemeSilenceValue(first, nullptr);
        parsed[value.phoneme] = value.seconds;
    }

    ASSERT_EQ(parsed.size(), 2U);
    EXPECT_FLOAT_EQ(parsed.at("_"), 0.25f);
    EXPECT_FLOAT_EQ(parsed.at("a"), 0.5f);
}

TEST(PhonemeSilenceCliTest, InvalidCanonicalPhonemeRemainsInvalid) {
    const auto value = piper::parsePhonemeSilenceValue("ab:0.5", nullptr);
    EXPECT_NE(value.phoneme.size(), 1U);
}

TEST(PhonemeSilenceCliTest, MissingCanonicalSeparatorIsRejected) {
    EXPECT_THROW(piper::parsePhonemeSilenceValue("a", nullptr), std::invalid_argument);
}

TEST(PhonemeSilenceCliTest, SharedFixtureUsesCanonicalAndLegacyShapes) {
    const auto fixture = loadFixture();
    ASSERT_EQ(fixture.at("schema_version"), 1);
    ASSERT_TRUE(fixture.at("repeatable"));
    ASSERT_EQ(fixture.at("canonical_syntax"), "PHONEME:SECONDS");

    const auto& canonicalCase = fixture.at("cases").at(0);
    const auto canonical =
        piper::parsePhonemeSilenceValue(canonicalCase.at("args").at(1).get<std::string>(), nullptr);
    EXPECT_EQ(canonical.phoneme, "_");
    EXPECT_FLOAT_EQ(canonical.seconds, 0.25f);

    const auto& legacyCase = fixture.at("cases").at(1);
    // The shared fixture records the legacy value as one portable string.  The
    // C++ CLI deliberately keeps its historical two-argv form, covered above.
    const std::string legacySeconds = "0.25";
    const auto legacy = piper::parsePhonemeSilenceValue("_", &legacySeconds);
    EXPECT_EQ(legacy.phoneme, "_");
    EXPECT_FLOAT_EQ(legacy.seconds, 0.25f);
    EXPECT_EQ(legacyCase.at("expected").at("_"), 0.25f);
}

}  // namespace
