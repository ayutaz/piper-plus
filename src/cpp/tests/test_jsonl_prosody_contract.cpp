/**
 * Test: the CLI's JSONL `prosody_features` reader follows the contract every
 * JSONL reader shares (Issue #1086).
 *
 * Spec: docs/spec/inference-input-contract.toml [prosody_features.jsonl].
 * Cases: tests/fixtures/phoneme_input/jsonl_prosody_cases.json, read here
 * directly so a new case reaches C++ without a copy.
 *
 *   * valid[]: the line decodes to `expected` (one [a1, a2, a3] row per
 *     phoneme id), or to "no prosody" when `expected` is null.
 *   * invalid[]: the line is rejected with a JsonlProsodyError whose message
 *     starts with "piper-plus: prosody_features: " and contains the case's
 *     `error_code`.
 *
 * The CLI end-to-end check (tests/fixtures/audio-corpus/parity/
 * prosody_phoneme_ids.jsonl through build/piper-plus) lives in
 * tests/scripts/test_cpp_cli_jsonl_prosody.py.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../json.hpp"
#include "../jsonl_prosody.hpp"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;

const std::string kFixture =
    std::string(PIPER_PLUS_SOURCE_DIR) + "/tests/fixtures/phoneme_input/jsonl_prosody_cases.json";

const json& cases() {
    static const json doc = [] {
        std::ifstream in(kFixture, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + kFixture);
        std::stringstream buf;
        buf << in.rdbuf();
        return json::parse(buf.str());
    }();
    return doc;
}

std::size_t phonemeIdCount(const json& line) { return line.at("phoneme_ids").size(); }

TEST(JsonlProsodyContract, FixtureHasCases) {
    EXPECT_FALSE(cases().at("valid").empty());
    EXPECT_FALSE(cases().at("invalid").empty());
}

TEST(JsonlProsodyContract, ValidCasesDecodeToExpectedRows) {
    for (const auto& c : cases().at("valid")) {
        const std::string name = c.at("name").get<std::string>();
        SCOPED_TRACE(name);
        const json line = json::parse(c.at("line").get<std::string>());
        try {
            const auto rows = piper::parseJsonlProsody(line, phonemeIdCount(line));
            if (c.at("expected").is_null()) {
                EXPECT_FALSE(rows.has_value()) << name << ": expected no prosody";
                continue;
            }
            ASSERT_TRUE(rows.has_value()) << name << ": expected rows, got no prosody";
            const auto& expected = c.at("expected");
            ASSERT_EQ(rows->size(), expected.size()) << name;
            for (std::size_t i = 0; i < expected.size(); ++i) {
                for (std::size_t k = 0; k < 3; ++k) {
                    EXPECT_EQ((*rows)[i][k], expected[i][k].get<int>())
                        << name << " row " << i << " col " << k;
                }
            }
        } catch (const std::exception& e) {
            ADD_FAILURE() << name << ": unexpected exception: " << e.what();
        }
    }
}

TEST(JsonlProsodyContract, InvalidCasesRaiseTheirErrorCode) {
    for (const auto& c : cases().at("invalid")) {
        const std::string name = c.at("name").get<std::string>();
        const std::string code = c.at("error_code").get<std::string>();
        SCOPED_TRACE(name);
        const json line = json::parse(c.at("line").get<std::string>());
        try {
            (void)piper::parseJsonlProsody(line, phonemeIdCount(line));
            ADD_FAILURE() << name << ": accepted, expected " << code;
        } catch (const piper::JsonlProsodyError& e) {
            const std::string msg = e.what();
            EXPECT_EQ(e.code(), code) << name << ": " << msg;
            EXPECT_EQ(msg.rfind("piper-plus: prosody_features: ", 0), 0u) << name << ": " << msg;
            EXPECT_NE(msg.find(code), std::string::npos) << name << ": " << msg;
        } catch (const std::exception& e) {
            ADD_FAILURE() << name << ": wrong exception type (expected " << code
                          << "): " << e.what();
        }
    }
}

// The length check runs at parse time, before short-text padding and whether
// or not the model has the input, so it needs only the id count.
TEST(JsonlProsodyContract, LengthCheckedAgainstGivenIdCount) {
    const json line =
        json::parse(R"({"phoneme_ids": [1, 2, 3], "prosody_features": [null, null]})");
    EXPECT_THROW((void)piper::parseJsonlProsody(line, 3), piper::JsonlProsodyError);
    EXPECT_NO_THROW((void)piper::parseJsonlProsody(line, 2));
}

TEST(JsonlProsodyContract, ValueOutsideIntIsInvalidElement) {
    const json line =
        json::parse(R"({"phoneme_ids": [1], "prosody_features": [[0, 0, 9999999999]]})");
    try {
        (void)piper::parseJsonlProsody(line, 1);
        ADD_FAILURE() << "accepted an out-of-range value";
    } catch (const piper::JsonlProsodyError& e) {
        EXPECT_EQ(e.code(), "invalid-element") << e.what();
    }
}

TEST(JsonlProsodyContract, BooleanIsNotAnInteger) {
    const json line = json::parse(R"({"phoneme_ids": [1], "prosody_features": [[0, true, 0]]})");
    try {
        (void)piper::parseJsonlProsody(line, 1);
        ADD_FAILURE() << "accepted a boolean";
    } catch (const piper::JsonlProsodyError& e) {
        EXPECT_EQ(e.code(), "invalid-element") << e.what();
    }
}

}  // namespace
