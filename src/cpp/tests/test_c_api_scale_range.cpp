/**
 * Test: the C API rejects synthesis scales outside the accepted range before
 * inference, in every entry point that takes PiperPlusSynthOptions.
 *
 * Contract: docs/spec/inference-input-contract.toml [scales] (Issue #1084).
 * Cases: tests/fixtures/phoneme_input/scale_range_cases.json, read here
 * directly. Each case sets one scale to `value` and leaves the other two at
 * the fixture defaults.
 *
 * The one exception is the zero-init rule of PiperPlusSynthOptions: a
 * length_scale of exactly 0 is replaced by 1.0 (ABI promise in piper_plus.h),
 * so the C API accepts that case.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../json.hpp"
#include "../scale_range.hpp"
#include "piper_plus.h"

#ifndef PIPER_PLUS_SOURCE_DIR
#error "PIPER_PLUS_SOURCE_DIR must point at the repository root"
#endif

namespace {

using nlohmann::json;

const std::string kRoot = PIPER_PLUS_SOURCE_DIR;

json loadScaleCases() {
    std::ifstream in(kRoot + "/tests/fixtures/phoneme_input/scale_range_cases.json",
                     std::ios::binary);
    if (!in) throw std::runtime_error("cannot open scale_range_cases.json");
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str());
}

void setScale(PiperPlusSynthOptions& opts, const std::string& scale, float value) {
    if (scale == "noise_scale") {
        opts.noise_scale = value;
    } else if (scale == "length_scale") {
        opts.length_scale = value;
    } else if (scale == "noise_w") {
        opts.noise_w = value;
    } else {
        FAIL() << "unknown scale " << scale;
    }
}

// ---------------------------------------------------------------------------
// The shared helper (also used by the CLI), no engine needed.
// ---------------------------------------------------------------------------

TEST(ScaleRangeHelper, FixtureCases) {
    const json fixture = loadScaleCases();
    const json& defaults = fixture.at("defaults");
    ASSERT_FALSE(fixture.at("cases").empty());
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const std::string scale = c.at("scale").get<std::string>();
        float noise = defaults.at("noise_scale").get<float>();
        float length = defaults.at("length_scale").get<float>();
        float noiseW = defaults.at("noise_w").get<float>();
        const float value = c.at("value").get<float>();
        if (scale == "noise_scale") {
            noise = value;
        } else if (scale == "length_scale") {
            length = value;
        } else {
            ASSERT_EQ(scale, "noise_w") << name;
            noiseW = value;
        }
        const auto err = piper::checkScales(noise, length, noiseW);
        if (c.at("valid").get<bool>()) {
            EXPECT_FALSE(err.has_value()) << name << ": " << err.value_or("");
        } else {
            ASSERT_TRUE(err.has_value()) << name;
            EXPECT_EQ(err->rfind("piper-plus: scales: ", 0), 0u) << *err;
            EXPECT_NE(err->find(c.at("error_code").get<std::string>()), std::string::npos)
                << name << ": " << *err;
        }
    }
}

TEST(ScaleRangeHelper, RejectsNanAndInfinity) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (float bad : {nan, inf, -inf}) {
        auto err = piper::checkScales(bad, 1.0f, 0.5f);
        ASSERT_TRUE(err.has_value());
        EXPECT_NE(err->find("noise-scale-out-of-range"), std::string::npos) << *err;
        err = piper::checkScales(0.4f, bad, 0.5f);
        ASSERT_TRUE(err.has_value());
        EXPECT_NE(err->find("length-scale-out-of-range"), std::string::npos) << *err;
        err = piper::checkScales(0.4f, 1.0f, bad);
        ASSERT_TRUE(err.has_value());
        EXPECT_NE(err->find("noise-w-out-of-range"), std::string::npos) << *err;
    }
}

TEST(ScaleRangeHelper, MessageNamesValueAndRange) {
    const auto err = piper::checkScales(0.4f, 5.01f, 0.5f);
    ASSERT_TRUE(err.has_value());
    EXPECT_EQ(*err,
              "piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])");
}

// ---------------------------------------------------------------------------
// Engine (piper_plus_synthesize / synth_start / synthesize_streaming[_ex])
// ---------------------------------------------------------------------------

int discardChunk(const float*, int32_t, int32_t, void*) { return 0; }
void discardChunkVoid(const float*, int32_t, int32_t, void*) {}

class ScaleRangeEngine : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        const std::string model = kRoot + "/test/models/multilingual-test-medium.onnx";
        PiperPlusConfig config = {};
        config.model_path = model.c_str();
        config.provider = "cpu";
        config.num_threads = 1;
        if (piper_plus_create(&config, &engine_) != PIPER_PLUS_OK) {
            engine_ = nullptr;
        }
    }
    static void TearDownTestSuite() {
        piper_plus_free(engine_);
        engine_ = nullptr;
    }
    void SetUp() override { ASSERT_NE(engine_, nullptr) << piper_plus_get_last_error(); }

    static PiperPlusSynthOptions baseOptions(const json& defaults) {
        PiperPlusSynthOptions opts = piper_plus_default_options();
        opts.noise_scale = defaults.at("noise_scale").get<float>();
        opts.length_scale = defaults.at("length_scale").get<float>();
        opts.noise_w = defaults.at("noise_w").get<float>();
        opts.language_id = piper_plus_language_id(engine_, "es");
        return opts;
    }

    static PiperPlusStatus synthesize(const PiperPlusSynthOptions& opts) {
        float* samples = nullptr;
        int32_t n = 0, rate = 0;
        const PiperPlusStatus rc =
            piper_plus_synthesize(engine_, kText, &opts, &samples, &n, &rate);
        piper_plus_free_audio(samples);
        return rc;
    }

    // synth_start, then drain the iterator when it was accepted.
    static PiperPlusStatus iterate(const PiperPlusSynthOptions& opts) {
        const PiperPlusStatus rc = piper_plus_synth_start(engine_, kText, &opts);
        if (rc != PIPER_PLUS_OK) return rc;
        PiperPlusAudioChunk chunk{};
        while (true) {
            const PiperPlusStatus next = piper_plus_synth_next(engine_, &chunk);
            if (next == PIPER_PLUS_DONE) return PIPER_PLUS_OK;
            if (next != PIPER_PLUS_OK) return next;
        }
    }

    static void expectRejected(PiperPlusStatus rc, const std::string& code,
                               const std::string& label) {
        EXPECT_EQ(rc, PIPER_PLUS_ERR_TEXT) << label;
        const char* err = piper_plus_get_last_error();
        ASSERT_NE(err, nullptr) << label;
        const std::string msg = err;
        EXPECT_EQ(msg.rfind("piper-plus: scales: ", 0), 0u) << label << ": " << msg;
        EXPECT_NE(msg.find(code), std::string::npos) << label << ": " << msg;
    }

    static constexpr const char* kText = "Hola.";
    static PiperPlusEngine* engine_;
};

PiperPlusEngine* ScaleRangeEngine::engine_ = nullptr;

TEST_F(ScaleRangeEngine, FixtureCasesInEveryEntryPoint) {
    const json fixture = loadScaleCases();
    const json& defaults = fixture.at("defaults");
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const std::string scale = c.at("scale").get<std::string>();
        const float value = c.at("value").get<float>();
        PiperPlusSynthOptions opts = baseOptions(defaults);
        setScale(opts, scale, value);

        // Zero-init rule (piper_plus.h): length_scale == 0 means "default".
        const bool zeroInitLength = scale == "length_scale" && value == 0.0f;
        if (c.at("valid").get<bool>() || zeroInitLength) {
            EXPECT_EQ(synthesize(opts), PIPER_PLUS_OK)
                << name << ": " << piper_plus_get_last_error();
            EXPECT_EQ(iterate(opts), PIPER_PLUS_OK) << name << ": " << piper_plus_get_last_error();
            continue;
        }
        const std::string code = c.at("error_code").get<std::string>();
        expectRejected(synthesize(opts), code, name + " synthesize");
        expectRejected(iterate(opts), code, name + " synth_start");
        expectRejected(
            piper_plus_synthesize_streaming(engine_, kText, &opts, discardChunkVoid, nullptr), code,
            name + " synthesize_streaming");
        expectRejected(
            piper_plus_synthesize_streaming_ex(engine_, kText, &opts, discardChunk, nullptr), code,
            name + " synthesize_streaming_ex");
    }
}

TEST_F(ScaleRangeEngine, RejectsNanAndInfinity) {
    const json defaults = loadScaleCases().at("defaults");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<std::pair<std::string, std::string>> scales = {
        {"noise_scale", "noise-scale-out-of-range"},
        {"length_scale", "length-scale-out-of-range"},
        {"noise_w", "noise-w-out-of-range"},
    };
    for (const auto& [scale, code] : scales) {
        for (float bad : {nan, inf, -inf}) {
            PiperPlusSynthOptions opts = baseOptions(defaults);
            setScale(opts, scale, bad);
            const std::string label = scale + "=" + std::to_string(bad);
            expectRejected(synthesize(opts), code, label + " synthesize");
            expectRejected(iterate(opts), code, label + " synth_start");
        }
    }
}

TEST_F(ScaleRangeEngine, RejectionLeavesEngineUsable) {
    const json defaults = loadScaleCases().at("defaults");
    PiperPlusSynthOptions bad = baseOptions(defaults);
    bad.length_scale = 5.01f;
    expectRejected(synthesize(bad), "length-scale-out-of-range", "synthesize");
    expectRejected(iterate(bad), "length-scale-out-of-range", "synth_start");
    // The rejected options must not stick: a valid call goes through.
    EXPECT_EQ(synthesize(baseOptions(defaults)), PIPER_PLUS_OK) << piper_plus_get_last_error();
    EXPECT_EQ(iterate(baseOptions(defaults)), PIPER_PLUS_OK) << piper_plus_get_last_error();
}

}  // namespace
