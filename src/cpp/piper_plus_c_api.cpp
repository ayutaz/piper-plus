/**
 * piper_plus_c_api.cpp — C API implementation for piper-plus shared library.
 *
 * Wraps the C++ piper API (piper.hpp) with an extern "C" interface
 * for FFI consumers (Flutter/Dart, Godot, Swift, etc.).
 *
 * TDD Green Phase: implements the functions declared in piper_plus.h
 * to satisfy the tests in test_c_api.cpp.
 */

#include <spdlog/spdlog.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "chinese_loanword.hpp"
#include "chinese_phonemize.hpp"
#include "custom_dictionary.hpp"
#include "english_phonemize.hpp"
#include "g2p_parallelism.hpp"
#include "language_code.hpp"
#include "library_path.h"
#include "openjtalk_dictionary_manager.h"
#include "piper.hpp"
#include "piper_plus.h"
#include "scale_range.hpp"
#include "ssml.hpp"
#include "ssml_synth.hpp"
#include "text_sanitize.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#endif

// ===== ABI safety: enum must be int32_t-sized =====
static_assert(sizeof(PiperPlusStatus) == sizeof(int32_t),
              "PiperPlusStatus must be the same size as int32_t");

// ===== Thread-local error message =====

static thread_local std::string g_last_error;

static void set_error(const char *msg) {
    g_last_error = msg ? msg : "Unknown error";
}

static void set_error(const std::string &msg) {
    g_last_error = msg;
}

// ===== Iterator state for streaming synthesis =====

struct IteratorState {
    std::vector<std::string> sentences;
    size_t currentIndex = 0;
    std::vector<float> currentChunkSamples;
    bool active = false;
    piper::SynthesisConfig configSnapshot_;  // saved by synth_start, restored by finish()

    // Phase 1 of issue #383: pre-phonemized sentence data filled in synth_start.
    // When usePrePhonemes==true, synth_next bypasses textToAudioFloat's
    // internal phonemizeText() call and instead feeds these phonemes
    // directly to piper::phonemesToAudioFloat. parallelism is recorded for
    // diagnostics only.
    std::vector<std::vector<piper::Phoneme>> prePhonemes;
    std::vector<std::vector<piper::ProsodyFeature>> preProsody;
    // Each sentence's EOS (PhonemizeResult::eos), for phonemesToAudioFloat.
    std::vector<piper::Phoneme> preEos;
    // Each sentence's detected language (PhonemizeResult::detectedLanguageId),
    // used for that sentence when the caller set no language (issue #1422).
    std::vector<std::optional<int64_t>> preLanguageIds;
    // The language after synth_start applied the options: the caller's, or
    // none. Every sentence starts from it.
    std::optional<piper::LanguageId> callerLanguageId;
    bool usePrePhonemes = false;
    int parallelism = 1;
    // True when the only unit is an SSML envelope (#1080): synth_next
    // synthesizes it as SSML instead of as one sentence of plain text.
    bool ssmlUnit = false;

    // M5-3: crossfade between sentence chunks
    static constexpr size_t CROSSFADE_SAMPLES = 220; // 10ms @ 22050Hz
    std::vector<float> prevTail; // previous chunk's tail samples for crossfade

    /// Restore synthesisConfig from snapshot, mark inactive, release inProgress.
    void finish(piper::SynthesisConfig &liveConfig, std::atomic<bool> &inProgress) {
        liveConfig = configSnapshot_;
        active = false;
        prevTail.clear();
        prePhonemes.clear();
        preProsody.clear();
        preEos.clear();
        preLanguageIds.clear();
        callerLanguageId.reset();
        usePrePhonemes = false;
        ssmlUnit = false;
        inProgress.store(false, std::memory_order_release);
    }
};

// ===== Opaque engine structure =====

struct PiperPlusEngine {
    piper::PiperConfig config;
    piper::Voice voice;
    std::atomic<bool> inProgress{false};
    IteratorState iterState;          // Phase 2: streaming state

    // M4-1: Custom dictionary
    std::unique_ptr<piper::CustomDictionary> customDict;

    // M4-2: Phoneme timing cache
    piper::SynthesisResult lastSynthResult;
    std::vector<PiperPlusPhonemeInfo> cachedTimings;
    std::vector<std::string> timingStrings;  // storage for phoneme string pointers

    // M4-3: G2P cache
    std::string g2pPhonemeStr;
    std::string g2pLanguage;
    std::string availableLanguagesStr;

    // piper_plus_set_language: the language id (none without a
    // language_id_map, or when nothing is set) and the Portuguese dialect of
    // later synthesis. Kept apart from voice.synthesisConfig, which the
    // per-call guards restore.
    piper::LanguageSelection language;

    // Whether this engine already logged that its model has no
    // language_id_map for a language code given to it: once per engine
    // (docs/spec/cli-flag-contract.toml [language_resolution]
    // library_no_map_warning).
    bool warnedNoLanguageMap = false;
};

namespace {

void warnNoLanguageMapOnce(PiperPlusEngine& engine, const std::string& warning) {
    if (!warning.empty() && !engine.warnedNoLanguageMap) {
        engine.warnedNoLanguageMap = true;
        spdlog::warn("{}", warning);
    }
}

}  // namespace

// ===== RAII guards (M5-1) =====

namespace {

/// Saves a SynthesisConfig on construction and restores it on destruction.
/// Guarantees config is restored even if an exception is thrown.
class ConfigGuard {
public:
    ConfigGuard(piper::SynthesisConfig &config)
        : config_(config), saved_(config) {}
    ~ConfigGuard() { config_ = saved_; }

    ConfigGuard(const ConfigGuard &) = delete;
    ConfigGuard &operator=(const ConfigGuard &) = delete;

private:
    piper::SynthesisConfig &config_;
    piper::SynthesisConfig  saved_;
};

/// Acquires an atomic bool flag (CAS) on construction, releases on destruction.
/// Construction fails with std::runtime_error if the flag is already set.
/// Call disarm() to prevent the destructor from releasing (e.g. synth_start
/// keeps inProgress=true so that synth_next can continue).
class BusyGuard {
public:
    BusyGuard(std::atomic<bool> &flag) : flag_(flag), armed_(true) {
        bool expected = false;
        if (!flag_.compare_exchange_strong(expected, true)) {
            throw std::runtime_error("Engine is busy");
        }
    }
    ~BusyGuard() {
        if (armed_) flag_.store(false, std::memory_order_release);
    }

    /// Prevent the destructor from releasing the flag.
    void disarm() { armed_ = false; }

    BusyGuard(const BusyGuard &) = delete;
    BusyGuard &operator=(const BusyGuard &) = delete;

private:
    std::atomic<bool> &flag_;
    bool armed_;
};

} // anonymous namespace

// ===== Text length limit =====

// Maximum text input length (bytes). Prevents excessive memory allocation
// and unbounded synthesis time from very large inputs.
static constexpr size_t MAX_TEXT_LENGTH = 1024 * 1024; // 1 MB

// ===== Shared helper: apply synthesis options =====

/// A scale option the caller set, or std::nullopt for one left to the voice:
/// exactly PIPER_PLUS_SCALE_FROM_CONFIG, and 0 for length_scale (a
/// zero-initialised struct; 0 would silence the audio). noise_scale = 0 and
/// noise_w = 0 are set values (deterministic inference). Any other value,
/// including another negative value, NaN or +/-Inf, is kept as set, so
/// validateSynthScales rejects it (docs/spec/inference-input-contract.toml
/// [scales]).
static std::optional<float> givenScale(float value, bool zeroIsUnset) {
    if (value == PIPER_PLUS_SCALE_FROM_CONFIG) return std::nullopt;
    if (zeroIsUnset && value == 0.0f) return std::nullopt;
    return value;
}

static void applySynthOptions(piper::Voice& voice, const PiperPlusSynthOptions* opts,
                              const piper::LanguageSelection& engineLanguage) {
    piper::SynthesisConfig& synthConfig = voice.synthesisConfig;
    PiperPlusSynthOptions effectiveOpts;
    if (opts) {
        effectiveOpts = *opts;
    } else {
        effectiveOpts = piper_plus_default_options();
    }

    // speaker_id -1 is "not given" (the ABI's mark): the engine's own speaker
    // stays, the default loadVoice set (0 for a multi-speaker config), since
    // every call restores the config it changed. Any other value is kept as
    // given, and validateSynthIds refuses -2 and below, and an id at or above
    // a num_speakers > 1, before any ORT run
    // (docs/spec/inference-input-contract.toml [speaker_id] c_api_not_given).
    if (effectiveOpts.speaker_id != -1) {
        synthConfig.speakerId = effectiveOpts.speaker_id;
    }
    // language_id -1 takes the language of piper_plus_set_language (if any);
    // an id >= 0 wins and keeps that language's dialect only when it is the
    // same language (piper_plus.h, language_code.hpp synthesisLanguage).
    piper::applyLanguageSelection(
        synthConfig, piper::synthesisLanguage(engineLanguage, effectiveOpts.language_id));
    // Scales (#1071): the option the caller set > the config's `inference`
    // section > 0.4 / 1.0 / 0.5, with the resolver loadVoice and the CLI use.
    piper::ScaleOverrides given;
    given.noiseScale = givenScale(effectiveOpts.noise_scale, /*zeroIsUnset=*/false);
    given.lengthScale = givenScale(effectiveOpts.length_scale, /*zeroIsUnset=*/true);
    given.noiseW = givenScale(effectiveOpts.noise_w, /*zeroIsUnset=*/false);
    const piper::InferenceScales scales = piper::resolveInferenceScales(voice.configRoot, given);
    synthConfig.noiseScale = scales.noiseScale;
    synthConfig.lengthScale = scales.lengthScale;
    synthConfig.noiseW = scales.noiseW;
    synthConfig.sentenceSilenceSeconds = effectiveOpts.sentence_silence_sec;

    // Voice cloning: speaker embedding
    if (effectiveOpts.speaker_embedding && effectiveOpts.speaker_embedding_dim > 0) {
        synthConfig.speakerEmbedding = std::vector<float>(
            effectiveOpts.speaker_embedding,
            effectiveOpts.speaker_embedding + effectiveOpts.speaker_embedding_dim);
    } else {
        synthConfig.speakerEmbedding.reset();
    }
}

// ===== Range validation for the synthesis scales =====

/// Reject noise_scale / length_scale / noise_w outside the accepted range
/// (docs/spec/inference-input-contract.toml [scales]). Runs after
/// applySynthOptions, so the zero-init rule (length_scale == 0 -> the config,
/// else 1.0) and the config fallback for PIPER_PLUS_SCALE_FROM_CONFIG (#1071)
/// have already been applied. Returns PIPER_PLUS_ERR_TEXT with set_error, like
/// the speaker_id / language_id range checks below.
static PiperPlusStatus validateSynthScales(const PiperPlusEngine* engine) {
    const auto& synthConfig = engine->voice.synthesisConfig;
    if (auto err = piper::checkScales(synthConfig.noiseScale, synthConfig.lengthScale,
                                      synthConfig.noiseW)) {
        set_error(*err);
        return PIPER_PLUS_ERR_TEXT;
    }
    return PIPER_PLUS_OK;
}

// ===== Boundary validation for speaker_id / language_id / embedding width =====

/// Validate that the current synthesisConfig speaker_id is within the
/// model's valid range (language_id is not bounded by the config, see
/// below; the speaker embedding width is validateSynthEmbedding's). Returns
/// PIPER_PLUS_OK on success, or an error status (with set_error) if out of
/// range.
///
/// speaker_id (piper::checkSpeakerId): negative (-2 and below; -1 is "not
/// given" and dropped by applySynthOptions) is out of range; the upper bound
/// is num_speakers only for a multi-speaker config (num_speakers > 1),
/// whether or not the graph declares `sid`. With num_speakers 1 or missing, a
/// graph that declares `sid` is still fed the caller's id
/// (docs/spec/onnx-io-signature.toml [runtime_feed].sid, case
/// sid-single-speaker-config). The return code stays PIPER_PLUS_ERR_TEXT;
/// the message is the contract line "piper-plus: speaker_id: out-of-range
/// (...)" (docs/spec/inference-input-contract.toml [speaker_id]).
/// language_id == -1 means auto-detect and is always valid.
static PiperPlusStatus validateSynthIds(const PiperPlusEngine *engine) {
    const auto &synthConfig = engine->voice.synthesisConfig;
    const auto &modelConfig = engine->voice.modelConfig;

    if (synthConfig.speakerId.has_value()) {
        try {
            piper::checkSpeakerId(static_cast<int64_t>(synthConfig.speakerId.value()), modelConfig);
        } catch (const std::invalid_argument& e) {
            set_error(e.what());
            return PIPER_PLUS_ERR_TEXT;
        }
    }

    // language_id is not checked against the config's num_languages: a graph
    // that declares `lid` is fed the caller's id as given
    // (docs/spec/onnx-io-signature.toml [runtime_feed].lid), the config's count
    // may be missing or smaller than the graph's language table. -1 (auto) is
    // dropped by applySynthOptions before this.

    return PIPER_PLUS_OK;
}

// ===== Width of opts.speaker_embedding =====

/// opts.speaker_embedding must have the width resolved when the voice was
/// loaded (ModelSession::speakerEmbeddingDim: the graph's fixed axis, else
/// config.json's speaker_embedding_dim; piper_plus_create fails with
/// "piper-plus: speaker_embedding: dim-unknown" when neither gives it);
/// another width is refused before any phonemization or ORT run
/// with PIPER_PLUS_ERR and "piper-plus: speaker_embedding: wrong-dim (...)"
/// (docs/spec/onnx-io-signature.toml [runtime_feed]). A model without a
/// speaker_embedding input ignores the embedding, as before.
static PiperPlusStatus validateSynthEmbedding(const PiperPlusEngine* engine) {
    const auto& session = engine->voice.session;
    const auto& embedding = engine->voice.synthesisConfig.speakerEmbedding;
    if (!embedding || !(session.hasSpeakerEmbeddingInput || session.hasSpeakerEmbedding)) {
        return PIPER_PLUS_OK;
    }
    try {
        piper::checkSpeakerEmbeddingWidth(*embedding, session);
    } catch (const std::exception& e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    }
    return PIPER_PLUS_OK;
}

// ===== API implementation =====

extern "C" {

PIPER_PLUS_API const char *piper_plus_version(void) {
    try {
        static std::string ver = piper::getVersion();
        return ver.c_str();
    } catch (...) {
        return "unknown";
    }
}

PIPER_PLUS_API int32_t piper_plus_api_version(void) {
    return PIPER_PLUS_API_VERSION;
}

PIPER_PLUS_API const char *piper_plus_get_last_error(void) {
    if (g_last_error.empty()) {
        return nullptr;
    }
    return g_last_error.c_str();
}

PIPER_PLUS_API PiperPlusSynthOptions piper_plus_default_options(void) {
    PiperPlusSynthOptions opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.speaker_id = 0;
    opts.language_id = -1;
    // Left to the voice: the config's `inference` section, else 0.4 / 1.0 /
    // 0.5 (#1071). Set a field to choose the value yourself.
    opts.noise_scale = PIPER_PLUS_SCALE_FROM_CONFIG;
    opts.length_scale = PIPER_PLUS_SCALE_FROM_CONFIG;
    opts.noise_w = PIPER_PLUS_SCALE_FROM_CONFIG;
    opts.sentence_silence_sec = 0.2f;
    return opts;
}

PIPER_PLUS_API PiperPlusStatus piper_plus_create(
    const PiperPlusConfig *config,
    PiperPlusEngine      **out_engine)
{
    if (!out_engine) {
        set_error("out_engine is NULL");
        return PIPER_PLUS_ERR;
    }
    *out_engine = nullptr;

    if (!config) {
        set_error("config is NULL");
        return PIPER_PLUS_ERR;
    }
    if (!config->model_path || config->model_path[0] == '\0') {
        set_error("model_path is NULL or empty");
        return PIPER_PLUS_ERR_MODEL;
    }

    try {
        auto engine = std::make_unique<PiperPlusEngine>();

        // Mutex to protect setenv + loadVoice (setenv is not thread-safe)
        static std::mutex g_create_mutex;
        std::lock_guard<std::mutex> lock(g_create_mutex);

        piper::initialize(engine->config);

        // dict_dir: explicit path or auto-detect from library location
        std::string dictPath;
        if (config->dict_dir && config->dict_dir[0] != '\0') {
            dictPath = config->dict_dir;
        } else {
            // Try to auto-detect from library path: ../share/open_jtalk/dic
            char libDir[4096];
            if (piper_plus_get_library_dir(libDir, sizeof(libDir)) == 0) {
                std::string candidate = std::string(libDir) + "/../share/open_jtalk/dic";
                struct stat st;
                if (stat(candidate.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                    dictPath = candidate;
                }
            }
        }

        if (!dictPath.empty()) {
#ifdef _WIN32
            _putenv_s("OPENJTALK_DICTIONARY_PATH", dictPath.c_str());
#else
            setenv("OPENJTALK_DICTIONARY_PATH", dictPath.c_str(), 1);
#endif
        }

        // Determine config path
        std::string modelPath = config->model_path;
        std::string configPath;
        if (config->config_path && config->config_path[0] != '\0') {
            configPath = config->config_path;
        } else {
            configPath = modelPath + ".json";
        }

        // Determine provider and GPU device
        std::string provider = (config->provider && config->provider[0] != '\0')
                               ? config->provider : "cpu";
        int gpuDeviceId = config->gpu_device_id;
        int numThreads = (config->num_threads < 0) ? 0 : config->num_threads;

        std::optional<piper::SpeakerId> speakerId;  // loadVoice sets default

        piper::loadVoice(engine->config, modelPath, configPath,
                         engine->voice, speakerId, provider, gpuDeviceId,
                         numThreads);

        // ORT warmup (docs/spec/ort-session-contract.toml [warmup], #1073).
        // PiperPlusConfig is part of the ABI, so there is no option here:
        // PIPER_PLUS_DISABLE_WARMUP=1 turns it off (checked in warmupModel).
        // Failures are logged and ignored; the engine works without it.
        // Kept inside the lock: warmupModel() reads that variable with
        // getenv(), which must not run while another create is in setenv().
        // loadVoice() already serialises creates, so this adds the two dummy
        // inferences to that, not a new wait.
        piper::warmupModel(engine->voice.session);

        *out_engine = engine.release();  // Transfer ownership to caller
        return PIPER_PLUS_OK;

    } catch (const std::exception &e) {
        std::string msg = e.what();

        // A contract error from the load (e.g. "piper-plus: speaker_embedding:
        // dim-unknown (...)", config_interpretation.hpp) is reported as is, so
        // piper_plus_get_last_error() starts with its code like every runtime's
        // load error. The model file's own errors ("piper-plus: model: missing
        // / invalid-onnx", piper.cpp loadModel) keep PIPER_PLUS_ERR_MODEL.
        if (msg.rfind("piper-plus: model: ", 0) == 0) {
            set_error(msg);
            return PIPER_PLUS_ERR_MODEL;
        }
        if (msg.rfind("piper-plus: ", 0) == 0) {
            set_error(msg);
            return PIPER_PLUS_ERR_CONFIG;
        }

        // Classify exception by message content
        if (msg.find("onnxruntime") != std::string::npos ||
            msg.find("OrtException") != std::string::npos ||
            msg.find("ORT ") != std::string::npos ||
            msg.find("InferenceSession") != std::string::npos ||
            msg.find("SessionOptions") != std::string::npos) {
            set_error("ORT error: " + msg);
            return PIPER_PLUS_ERR_ORT;
        }
        if (msg.find("model") != std::string::npos ||
            msg.find("onnx") != std::string::npos ||
            msg.find("ONNX") != std::string::npos ||
            msg.find("No such file") != std::string::npos ||
            msg.find("not found") != std::string::npos ||
            msg.find("Failed to open") != std::string::npos) {
            set_error("Model error: " + msg);
            return PIPER_PLUS_ERR_MODEL;
        }
        if (msg.find("config") != std::string::npos ||
            msg.find("json") != std::string::npos ||
            msg.find("JSON") != std::string::npos) {
            set_error("Config error: " + msg);
            return PIPER_PLUS_ERR_CONFIG;
        }
        set_error(msg);
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error during engine creation");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API void piper_plus_free(PiperPlusEngine *engine) {
    if (!engine) return;
    try {
        piper::terminate(engine->config);
    } catch (...) {
        // Ignore errors during cleanup
    }
    delete engine;
}

PIPER_PLUS_API PiperPlusStatus piper_plus_synthesize(
    PiperPlusEngine *engine,
    const char *text,
    const PiperPlusSynthOptions *opts,
    float **out_samples,
    int32_t *out_num_samples,
    int32_t *out_sample_rate)
{
    // NULL safety checks
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    if (!text) {
        set_error("text is NULL");
        return PIPER_PLUS_ERR_TEXT;
    }
    // Text length limit
    if (std::strlen(text) > MAX_TEXT_LENGTH) {
        set_error("text exceeds maximum length (1 MB)");
        return PIPER_PLUS_ERR_TEXT;
    }
    if (!out_samples || !out_num_samples || !out_sample_rate) {
        set_error("output parameter is NULL");
        return PIPER_PLUS_ERR;
    }

    try {
        BusyGuard busy(engine->inProgress);
        ConfigGuard cfgGuard(engine->voice.synthesisConfig);

        // Apply options
        applySynthOptions(engine->voice, opts, engine->language);

        // Validate the scale ranges and the speaker_id / language_id bounds
        PiperPlusStatus idCheck = validateSynthScales(engine);
        if (idCheck == PIPER_PLUS_OK) idCheck = validateSynthIds(engine);
        if (idCheck == PIPER_PLUS_OK) idCheck = validateSynthEmbedding(engine);
        if (idCheck != PIPER_PLUS_OK) return idCheck;

        // Before the custom dictionary (docs/spec/input-sanitize-contract.toml).
        std::string processedText = piper::stripControlChars(text);
        if (engine->customDict) {
            processedText = engine->customDict->applyToText(processedText);
        }

        // Synthesize directly to float32 (avoids int16 intermediate conversion).
        // An SSML document is synthesized as SSML, per segment (rate /
        // <break>); one over the size limit is rejected before any work
        // (docs/spec/ssml-contract.toml [detection] / [size_limit], #1080).
        std::vector<float> audioBuffer;
        piper::SynthesisResult result;
        if (piper::ssml::isSsml(processedText)) {
            try {
                piper::ssml::checkInputSize(processedText);
            } catch (const std::length_error& e) {
                set_error(e.what());
                return PIPER_PLUS_ERR_TEXT;
            }
            piper::synthesizeSsmlToFloatBuffer(processedText, engine->config, engine->voice, result,
                                               audioBuffer);
        } else {
            piper::textToAudioFloat(engine->config, engine->voice, processedText, audioBuffer,
                                    result, nullptr);
        }

        // M4-2: Cache timing info from last synthesis
        engine->lastSynthResult = result;

        // Copy to malloc'd buffer for caller
        if (audioBuffer.empty()) {
            *out_samples = nullptr;
            *out_num_samples = 0;
        } else if (audioBuffer.size() > static_cast<size_t>(INT32_MAX)) {
            *out_samples = nullptr;
            *out_num_samples = 0;
        } else {
            *out_num_samples = static_cast<int32_t>(audioBuffer.size());
            *out_samples = static_cast<float*>(std::malloc(audioBuffer.size() * sizeof(float)));
            if (*out_samples) {
                std::memcpy(*out_samples, audioBuffer.data(), audioBuffer.size() * sizeof(float));
            } else {
                *out_num_samples = 0;
            }
        }
        *out_sample_rate = engine->voice.synthesisConfig.sampleRate;

        return PIPER_PLUS_OK;

    } catch (const std::runtime_error &e) {
        // BusyGuard throws runtime_error when engine is busy
        if (std::string(e.what()) == "Engine is busy") {
            set_error("Engine is busy (synthesis in progress)");
            return PIPER_PLUS_ERR_BUSY;
        }
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error during synthesis");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API void piper_plus_free_audio(float *samples) {
    if (samples) {
        std::free(samples);
    }
}

PIPER_PLUS_API int32_t piper_plus_sample_rate(const PiperPlusEngine *engine) {
    if (!engine) return 0;
    return engine->voice.synthesisConfig.sampleRate;
}

PIPER_PLUS_API int32_t piper_plus_num_speakers(const PiperPlusEngine *engine) {
    if (!engine) return 0;
    return engine->voice.modelConfig.numSpeakers;
}

PIPER_PLUS_API int32_t piper_plus_num_languages(const PiperPlusEngine *engine) {
    if (!engine) return 0;
    return engine->voice.modelConfig.numLanguages;
}

PIPER_PLUS_API int32_t piper_plus_language_id(
    const PiperPlusEngine *engine,
    const char *language_name)
{
    if (!engine || !language_name) return -1;

    const auto &langMap = engine->voice.modelConfig.languageIdMap;
    if (!langMap) return -1;

    // pt-BR / pt-PT and the rest of docs/spec/pt-dialect-contract.toml
    // [language_codes] give the id of "pt" (Issue #1399).
    auto it = langMap->find(piper::normalizeLanguageCode(language_name).key);
    if (it == langMap->end()) return -1;

    return static_cast<int32_t>(it->second);
}

PIPER_PLUS_API PiperPlusStatus piper_plus_set_language(PiperPlusEngine* engine,
                                                       const char* language) {
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    // NULL or "": no language, back to auto-detection.
    if (!language || language[0] == '\0') {
        engine->language = piper::LanguageSelection{};
        return PIPER_PLUS_OK;
    }
    try {
        // Resolved before anything changes: an error leaves the engine's
        // language as it was (Issue #1019 / #1399, language_code.hpp).
        // A code no phonemizer reads ("xx") is an error also without a map:
        // the engine reads text (no_map_unknown_text_code).
        auto selection = piper::resolveTextLanguageCode(language, engine->voice.modelConfig);
        warnNoLanguageMapOnce(*engine, selection.warning);
        selection.warning.clear();
        engine->language = std::move(selection);
        return PIPER_PLUS_OK;
    } catch (const piper::LanguageCodeError& e) {
        set_error(e.what());
        return PIPER_PLUS_ERR_TEXT;
    } catch (const std::exception& e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    }
}

// ===== ZH-EN code-switching dispatch toggle (Issue #384) =====

PIPER_PLUS_API PiperPlusStatus piper_plus_set_zh_en_dispatch(
    PiperPlusEngine *engine,
    int32_t enabled)
{
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    engine->voice.enableZhEnDispatch = (enabled != 0);
    return PIPER_PLUS_OK;
}

PIPER_PLUS_API int32_t piper_plus_is_zh_en_dispatch_enabled(
    const PiperPlusEngine *engine)
{
    if (!engine) {
        set_error("engine is NULL");
        return -1;
    }
    return engine->voice.enableZhEnDispatch ? 1 : 0;
}

// ===== Iterator / Streaming synthesis =====

PIPER_PLUS_API PiperPlusStatus piper_plus_synth_start(
    PiperPlusEngine *engine,
    const char *text,
    const PiperPlusSynthOptions *opts)
{
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    // An empty text is a text with no sentence, not an error (see below).
    if (!text) {
        set_error("text is NULL");
        return PIPER_PLUS_ERR_TEXT;
    }
    // Text length limit
    if (std::strlen(text) > MAX_TEXT_LENGTH) {
        set_error("text exceeds maximum length (1 MB)");
        return PIPER_PLUS_ERR_TEXT;
    }

    try {
        BusyGuard busy(engine->inProgress);

        // Save config BEFORE applying options (so we can restore in synth_next)
        engine->iterState.configSnapshot_ = engine->voice.synthesisConfig;

        // Apply options
        applySynthOptions(engine->voice, opts, engine->language);

        // Validate the scale ranges and the speaker_id / language_id bounds
        PiperPlusStatus idCheck = validateSynthScales(engine);
        if (idCheck == PIPER_PLUS_OK) idCheck = validateSynthIds(engine);
        if (idCheck == PIPER_PLUS_OK) idCheck = validateSynthEmbedding(engine);
        if (idCheck != PIPER_PLUS_OK) {
            // Restore config before returning (ConfigGuard not used here)
            engine->voice.synthesisConfig = engine->iterState.configSnapshot_;
            return idCheck;
        }

        // Before the custom dictionary (docs/spec/input-sanitize-contract.toml).
        std::string processedText = piper::stripControlChars(text);
        if (engine->customDict) {
            processedText = engine->customDict->applyToText(processedText);
        }

        // An SSML document over the size limit is rejected here, before any
        // work, with the parser's message (docs/spec/ssml-contract.toml
        // [size_limit], #1080).
        try {
            piper::ssml::checkInputSize(processedText);
        } catch (const std::length_error& e) {
            engine->voice.synthesisConfig = engine->iterState.configSnapshot_;
            set_error(e.what());
            return PIPER_PLUS_ERR_TEXT;
        }

        // Split text into sentences. An SSML envelope stays one unit and is
        // synthesized as SSML by synth_next; it is never cut at a sentence end
        // inside the document (docs/spec/ssml-contract.toml [ssml_envelope]).
        engine->iterState.sentences =
            piper::ssml::splitKeepingSsml(processedText, [engine](const std::string& t) {
                return piper::splitTextToSentences(t, engine->voice.phonemizeConfig.phonemeType, 0);
            });
        engine->iterState.ssmlUnit =
            engine->iterState.sentences.size() == 1 &&
            piper::ssml::isSsmlEnvelope(engine->iterState.sentences.front());

        engine->iterState.currentIndex = 0;
        engine->iterState.currentChunkSamples.clear();
        engine->iterState.prevTail.clear();  // M5-3: reset crossfade state
        engine->iterState.active = true;
        engine->iterState.prePhonemes.clear();
        engine->iterState.preProsody.clear();
        engine->iterState.preEos.clear();
        engine->iterState.preLanguageIds.clear();
        engine->iterState.callerLanguageId = engine->voice.synthesisConfig.languageId;
        engine->iterState.usePrePhonemes = false;
        engine->iterState.parallelism = 1;

        // A text with no sentence (empty, only control characters, or emptied
        // by the custom dictionary) keeps an iterator with nothing in it, so
        // the first synth_next returns PIPER_PLUS_DONE with an empty last
        // chunk and finish() restores the options, as after the last chunk of
        // any text (docs/spec/streaming-api-contract.toml [empty_input]).
        if (!engine->iterState.sentences.empty() && !engine->iterState.ssmlUnit) {
            // Phase 1 (issue #383): phonemize all sentences in parallel
            // before yielding any audio. Each sentence is fed through
            // piper::phonemizeText, which is "pure" w.r.t. voice (per its
            // docstring) and runs each language's phonemizer in isolation.
            // synth_next then uses piper::phonemesToAudioFloat with the
            // cached results, skipping the redundant phonemize step.
            //
            // If anything throws during parallel phonemize we fall back
            // gracefully to the per-sentence textToAudioFloat path.
            const size_t nSentences = engine->iterState.sentences.size();
            const int parallelism = piper_plus::resolveG2pParallelism(nSentences);
            engine->iterState.parallelism = parallelism;

            try {
                engine->iterState.prePhonemes.resize(nSentences);
                engine->iterState.preProsody.resize(nSentences);
                engine->iterState.preEos.assign(nSentences, U'$');
                engine->iterState.preLanguageIds.assign(nSentences, std::nullopt);

                auto phonemizeOne = [&engine](size_t idx, const std::string& sentenceText) {
                    piper::PhonemizeResult res;
                    piper::phonemizeText(engine->voice, sentenceText, res, nullptr);
                    engine->iterState.preLanguageIds[idx] = res.detectedLanguageId;
                    if (!res.phonemes.empty()) {
                        engine->iterState.prePhonemes[idx] = std::move(res.phonemes.front());
                    }
                    if (!res.prosody.empty()) {
                        engine->iterState.preProsody[idx] = std::move(res.prosody.front());
                    }
                    if (!res.eos.empty()) {
                        engine->iterState.preEos[idx] = res.eos.front();
                    }
                };

                if (parallelism <= 1 || nSentences == 1) {
                    for (size_t i = 0; i < nSentences; ++i) {
                        phonemizeOne(i, engine->iterState.sentences[i]);
                    }
                } else {
                    // Run a wave of `parallelism` futures at a time so we
                    // never spawn more threads than allowed. std::async with
                    // launch::async forces a real thread; the destructor of
                    // each future joins it, so exceptions surface as throw
                    // on .get() below.
                    for (size_t base = 0; base < nSentences; base += parallelism) {
                        const size_t end = std::min(base + static_cast<size_t>(parallelism),
                                                    nSentences);
                        std::vector<std::future<void>> futures;
                        futures.reserve(end - base);
                        for (size_t i = base; i < end; ++i) {
                            futures.emplace_back(std::async(
                                std::launch::async,
                                phonemizeOne, i, std::cref(engine->iterState.sentences[i])));
                        }
                        for (auto &f : futures) {
                            f.get();
                        }
                    }
                }

                // Each sentence's detected language is applied in synth_next,
                // to that sentence only (issue #1422).
                engine->iterState.usePrePhonemes = true;
            } catch (const std::exception &exc) {
                // Best-effort: fall back to the legacy per-sentence path.
                spdlog::warn(
                    "Phase 1 parallel phonemize failed (falling back to serial): {}",
                    exc.what());
                engine->iterState.prePhonemes.clear();
                engine->iterState.preProsody.clear();
                engine->iterState.preEos.clear();
                engine->iterState.preLanguageIds.clear();
                engine->iterState.usePrePhonemes = false;
            }
        }

        // Keep inProgress=true for synth_next; its last call releases it.
        busy.disarm();

        return PIPER_PLUS_OK;

    } catch (const std::runtime_error &e) {
        if (std::string(e.what()) == "Engine is busy") {
            set_error("Engine is busy (synthesis in progress)");
            return PIPER_PLUS_ERR_BUSY;
        }
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in synth_start");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API PiperPlusStatus piper_plus_synth_next(
    PiperPlusEngine *engine,
    PiperPlusAudioChunk *out_chunk)
{
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    if (!out_chunk) {
        set_error("out_chunk is NULL");
        return PIPER_PLUS_ERR;
    }
    if (!engine->iterState.active) {
        set_error("synth_start() was not called or iterator already finished");
        return PIPER_PLUS_ERR;
    }

    auto &state = engine->iterState;

    try {
        // All sentences done?
        if (state.currentIndex >= state.sentences.size()) {
            state.finish(engine->voice.synthesisConfig, engine->inProgress);

            out_chunk->samples = nullptr;
            out_chunk->num_samples = 0;
            out_chunk->sample_rate = engine->voice.synthesisConfig.sampleRate;
            out_chunk->is_last = 1;
            return PIPER_PLUS_DONE;
        }

        // Synthesize current sentence directly to float32. Phase 1 of
        // issue #383: if we successfully pre-phonemized in synth_start,
        // feed those phonemes straight into phonemesToAudioFloat and skip
        // the per-sentence phonemize work that textToAudioFloat would
        // otherwise repeat.
        const std::string &sentence = state.sentences[state.currentIndex];
        std::vector<float> audioBuffer;
        piper::SynthesisResult synthResult;

        // The sentence's language: the caller's, else the one detected from
        // this sentence alone, never one left by an earlier sentence (issue
        // #1422). textToAudioFloat detects it itself when none is set.
        engine->voice.synthesisConfig.languageId = state.callerLanguageId;
        if (!state.callerLanguageId.has_value() && state.usePrePhonemes &&
            state.currentIndex < state.preLanguageIds.size()) {
            engine->voice.synthesisConfig.languageId = state.preLanguageIds[state.currentIndex];
        }

        if (state.ssmlUnit) {
            // The whole SSML document, per segment (rate / <break>), in one
            // chunk (#1080).
            piper::synthesizeSsmlToFloatBuffer(sentence, engine->config, engine->voice, synthResult,
                                               audioBuffer);
        } else if (state.usePrePhonemes && state.currentIndex < state.prePhonemes.size()) {
            const auto &phonemes = state.prePhonemes[state.currentIndex];
            const std::vector<piper::ProsodyFeature> *prosodyPtr = nullptr;
            if (state.currentIndex < state.preProsody.size() &&
                !state.preProsody[state.currentIndex].empty()) {
                prosodyPtr = &state.preProsody[state.currentIndex];
            }
            const piper::Phoneme eos =
                state.currentIndex < state.preEos.size() ? state.preEos[state.currentIndex] : U'$';
            piper::phonemesToAudioFloat(engine->config, engine->voice, phonemes, prosodyPtr,
                                        audioBuffer, synthResult, nullptr, eos);
        } else {
            piper::textToAudioFloat(engine->config, engine->voice, sentence,
                                    audioBuffer, synthResult, nullptr);
        }

        // M4-2: Cache timing info from last synthesis
        engine->lastSynthResult = synthResult;

        state.currentIndex++;
        bool isLast = (state.currentIndex >= state.sentences.size());

        // M5-3: Apply crossfade between sentence chunks
        // Step 1: Crossfade prevTail with the beginning of audioBuffer
        if (!state.prevTail.empty() &&
            audioBuffer.size() >= IteratorState::CROSSFADE_SAMPLES) {
            for (size_t i = 0; i < IteratorState::CROSSFADE_SAMPLES; ++i) {
                float alpha = static_cast<float>(i) / IteratorState::CROSSFADE_SAMPLES;
                audioBuffer[i] = state.prevTail[i] * (1.0f - alpha)
                               + audioBuffer[i] * alpha;
            }
            state.prevTail.clear();
        }

        // Step 2: Save tail / append prevTail depending on last-chunk status
        if (!isLast) {
            // Non-final chunk: save tail for next crossfade, trim from output
            if (audioBuffer.size() >= IteratorState::CROSSFADE_SAMPLES) {
                state.prevTail.assign(
                    audioBuffer.end() - static_cast<std::ptrdiff_t>(IteratorState::CROSSFADE_SAMPLES),
                    audioBuffer.end());
                audioBuffer.resize(audioBuffer.size() - IteratorState::CROSSFADE_SAMPLES);
            } else {
                state.prevTail.clear();
            }
        } else {
            // Final chunk: flush any remaining prevTail into output
            if (!state.prevTail.empty()) {
                // prevTail was not consumed by crossfade (e.g. audioBuffer was short)
                // Prepend it to the output
                audioBuffer.insert(audioBuffer.begin(),
                                   state.prevTail.begin(),
                                   state.prevTail.end());
                state.prevTail.clear();
            }
        }

        // Move to chunk buffer
        state.currentChunkSamples = std::move(audioBuffer);

        // Fill output chunk
        if (state.currentChunkSamples.size() > static_cast<size_t>(INT32_MAX)) {
            set_error("Audio chunk too large");
            state.finish(engine->voice.synthesisConfig, engine->inProgress);
            return PIPER_PLUS_ERR;
        }
        out_chunk->samples = state.currentChunkSamples.data();
        out_chunk->num_samples = static_cast<int32_t>(state.currentChunkSamples.size());
        out_chunk->sample_rate = engine->voice.synthesisConfig.sampleRate;
        out_chunk->is_last = isLast ? 1 : 0;

        if (isLast) {
            state.finish(engine->voice.synthesisConfig, engine->inProgress);
        }

        return isLast ? PIPER_PLUS_DONE : PIPER_PLUS_OK;

    } catch (const std::exception &e) {
        set_error(e.what());
        state.finish(engine->voice.synthesisConfig, engine->inProgress);
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in synth_next");
        state.finish(engine->voice.synthesisConfig, engine->inProgress);
        return PIPER_PLUS_ERR;
    }
}

// Issue #1416: a caller that stops before the last chunk frees the engine
// here. Only an active iterator is touched: with none (never started, already
// finished, or cancelled before) this is a no-op, and it never releases a
// piper_plus_synthesize() that holds inProgress without an iterator.
PIPER_PLUS_API PiperPlusStatus piper_plus_synth_cancel(PiperPlusEngine* engine) {
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    auto& state = engine->iterState;
    if (!state.active) {
        return PIPER_PLUS_OK;
    }
    // Drop the sentences not yet synthesized and the last chunk's samples
    // (their lifetime ends here, as documented in piper_plus.h).
    state.sentences.clear();
    state.currentIndex = 0;
    state.currentChunkSamples.clear();
    state.finish(engine->voice.synthesisConfig, engine->inProgress);
    return PIPER_PLUS_OK;
}

PIPER_PLUS_API PiperPlusStatus piper_plus_synthesize_streaming(
    PiperPlusEngine *engine,
    const char *text,
    const PiperPlusSynthOptions *opts,
    PiperPlusAudioCallback callback,
    void *user_data)
{
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    // An empty text is a text with no sentence, not an error (see below).
    if (!text) {
        set_error("text is NULL");
        return PIPER_PLUS_ERR_TEXT;
    }
    if (!callback) {
        set_error("callback is NULL");
        return PIPER_PLUS_ERR;
    }

    // Start iterator (handles busy check internally)
    PiperPlusStatus rc = piper_plus_synth_start(engine, text, opts);
    if (rc != PIPER_PLUS_OK) {
        return rc;
    }

    // Drive iterator to completion
    try {
        PiperPlusAudioChunk chunk;
        for (;;) {
            rc = piper_plus_synth_next(engine, &chunk);

            if (rc == PIPER_PLUS_ERR) {
                return PIPER_PLUS_ERR;
            }

            // Deliver chunk via callback
            if (chunk.num_samples > 0) {
                try {
                    callback(chunk.samples, chunk.num_samples,
                             chunk.sample_rate, user_data);
                } catch (...) {
                    // Callback threw - clean up via finish()
                    engine->iterState.finish(engine->voice.synthesisConfig,
                                             engine->inProgress);
                    set_error("callback threw an exception");
                    return PIPER_PLUS_ERR;
                }
            }

            if (rc == PIPER_PLUS_DONE) {
                break;
            }
        }

        return PIPER_PLUS_OK;

    } catch (const std::exception &e) {
        set_error(e.what());
        engine->iterState.finish(engine->voice.synthesisConfig, engine->inProgress);
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in synthesize_streaming");
        engine->iterState.finish(engine->voice.synthesisConfig, engine->inProgress);
        return PIPER_PLUS_ERR;
    }
}

// ===== M5-7: Cancellable streaming callback =====

PIPER_PLUS_API PiperPlusStatus piper_plus_synthesize_streaming_ex(
    PiperPlusEngine *engine,
    const char *text,
    const PiperPlusSynthOptions *opts,
    PiperPlusAudioCallbackEx callback,
    void *user_data)
{
    if (!engine) {
        set_error("engine is NULL");
        return PIPER_PLUS_ERR;
    }
    // An empty text is a text with no sentence, not an error (see below).
    if (!text) {
        set_error("text is NULL");
        return PIPER_PLUS_ERR_TEXT;
    }
    if (!callback) {
        set_error("callback is NULL");
        return PIPER_PLUS_ERR;
    }

    // Start iterator (handles busy check internally)
    PiperPlusStatus rc = piper_plus_synth_start(engine, text, opts);
    if (rc != PIPER_PLUS_OK) {
        return rc;
    }

    // Drive iterator, checking callback return value for abort
    try {
        PiperPlusAudioChunk chunk;
        for (;;) {
            rc = piper_plus_synth_next(engine, &chunk);

            if (rc == PIPER_PLUS_ERR) {
                return PIPER_PLUS_ERR;
            }

            // Deliver chunk via callback
            if (chunk.num_samples > 0) {
                int cbResult;
                try {
                    cbResult = callback(chunk.samples, chunk.num_samples,
                                        chunk.sample_rate, user_data);
                } catch (...) {
                    // Callback threw - clean up via finish()
                    engine->iterState.finish(engine->voice.synthesisConfig,
                                             engine->inProgress);
                    set_error("callback threw an exception");
                    return PIPER_PLUS_ERR;
                }

                // Caller requested abort
                if (cbResult != 0) {
                    // If synth_next already marked done, state is already cleaned up
                    if (rc != PIPER_PLUS_DONE) {
                        engine->iterState.finish(engine->voice.synthesisConfig,
                                                 engine->inProgress);
                    }
                    return PIPER_PLUS_OK;  // Not an error
                }
            }

            if (rc == PIPER_PLUS_DONE) {
                break;
            }
        }

        return PIPER_PLUS_OK;

    } catch (const std::exception &e) {
        set_error(e.what());
        engine->iterState.finish(engine->voice.synthesisConfig, engine->inProgress);
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in synthesize_streaming_ex");
        engine->iterState.finish(engine->voice.synthesisConfig, engine->inProgress);
        return PIPER_PLUS_ERR;
    }
}

// ===== M4-1: Custom dictionary =====

PIPER_PLUS_API PiperPlusStatus piper_plus_load_custom_dict(
    PiperPlusEngine *engine, const char *dict_path) {
    if (!engine) { set_error("engine is NULL"); return PIPER_PLUS_ERR; }
    if (!dict_path) { set_error("dict_path is NULL"); return PIPER_PLUS_ERR; }

    try {
        if (!engine->customDict) {
            engine->customDict = std::make_unique<piper::CustomDictionary>();
        }
        engine->customDict->loadDictionary(dict_path);
        return PIPER_PLUS_OK;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error loading dictionary");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API PiperPlusStatus piper_plus_clear_custom_dict(PiperPlusEngine *engine) {
    if (!engine) { set_error("engine is NULL"); return PIPER_PLUS_ERR; }
    engine->customDict.reset();
    return PIPER_PLUS_OK;
}

PIPER_PLUS_API PiperPlusStatus piper_plus_add_dict_word(
    PiperPlusEngine *engine, const char *word,
    const char *pronunciation, int32_t priority) {
    if (!engine) { set_error("engine is NULL"); return PIPER_PLUS_ERR; }
    if (!word || !pronunciation) { set_error("word or pronunciation is NULL"); return PIPER_PLUS_ERR; }

    try {
        if (!engine->customDict) {
            engine->customDict = std::make_unique<piper::CustomDictionary>();
        }
        engine->customDict->addWord(word, pronunciation, static_cast<int>(priority));
        return PIPER_PLUS_OK;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error adding dictionary word");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API int32_t piper_plus_dict_entry_count(const PiperPlusEngine *engine) {
    if (!engine || !engine->customDict) return 0;
    auto stats = engine->customDict->getStats();
    return static_cast<int32_t>(stats.totalEntries);
}

// ===== M4-2: Phoneme timing =====

PIPER_PLUS_API PiperPlusStatus piper_plus_get_phoneme_timing(
    PiperPlusEngine *engine, PiperPlusTimingResult *out_timing) {
    if (!engine) { set_error("engine is NULL"); return PIPER_PLUS_ERR; }
    if (!out_timing) { set_error("out_timing is NULL"); return PIPER_PLUS_ERR; }

    if (!engine->lastSynthResult.hasTimingInfo ||
        engine->lastSynthResult.phonemeTimings.empty()) {
        set_error("No timing information available (model may not support duration output)");
        out_timing->entries = nullptr;
        out_timing->count = 0;
        return PIPER_PLUS_ERR;
    }

    // Build C-compatible timing array (cached in engine state)
    const auto &timings = engine->lastSynthResult.phonemeTimings;

    engine->timingStrings.clear();
    engine->cachedTimings.clear();
    engine->timingStrings.reserve(timings.size());
    engine->cachedTimings.reserve(timings.size());

    for (const auto &t : timings) {
        engine->timingStrings.push_back(t.phoneme);
        PiperPlusPhonemeInfo info;
        info.phoneme = engine->timingStrings.back().c_str();
        info.start_time = t.start_time;
        info.end_time = t.end_time;
        engine->cachedTimings.push_back(info);
    }

    out_timing->entries = engine->cachedTimings.data();
    out_timing->count = static_cast<int32_t>(engine->cachedTimings.size());
    return PIPER_PLUS_OK;
}

// ===== M4-3: G2P / Phonemization =====

PIPER_PLUS_API PiperPlusStatus piper_plus_phonemize(
    PiperPlusEngine *engine, const char *text,
    const char *language, PiperPlusPhonemeResult *out_result) {
    if (!engine) { set_error("engine is NULL"); return PIPER_PLUS_ERR; }
    if (!text) { set_error("text is NULL"); return PIPER_PLUS_ERR_TEXT; }
    if (!out_result) { set_error("out_result is NULL"); return PIPER_PLUS_ERR; }

    try {
        BusyGuard busy(engine->inProgress);
        ConfigGuard cfgGuard(engine->voice.synthesisConfig);

        // Resolve explicit language to ID (affects defaultLatin selection
        // inside phonemizeText) and the Portuguese dialect. A code the
        // model's language_id_map lacks is an error; a model without a map
        // warns once per engine, and fails a code no phonemizer reads
        // (Issue #1019 / #1399, language_code.hpp). ConfigGuard
        // restores both after the call.
        std::optional<int64_t> explicitLangId;
        if (language && language[0] != '\0') {
            piper::LanguageSelection selection;
            try {
                selection = piper::resolveTextLanguageCode(language, engine->voice.modelConfig);
            } catch (const piper::LanguageCodeError& e) {
                set_error(e.what());
                return PIPER_PLUS_ERR_TEXT;
            }
            warnNoLanguageMapOnce(*engine, selection.warning);
            if (selection.languageId) {
                explicitLangId = *selection.languageId;
            }
            piper::applyLanguageSelection(engine->voice.synthesisConfig, selection);
        } else {
            // No language (NULL or ""): the one of piper_plus_set_language,
            // as synthesis reads it; auto-detection when none is set.
            if (engine->language.languageId) {
                explicitLangId = *engine->language.languageId;
            }
            piper::applyLanguageSelection(engine->voice.synthesisConfig, engine->language);
        }

        // Before the custom dictionary (docs/spec/input-sanitize-contract.toml).
        std::string processedText = piper::stripControlChars(text);
        if (engine->customDict) {
            processedText = engine->customDict->applyToText(processedText);
        }

        piper::PhonemizeResult phonResult;
        piper::phonemizeText(engine->voice, processedText, phonResult);

        // Determine effective language ID: explicit > auto-detected > current config
        std::optional<int64_t> effectiveLangId = explicitLangId;
        if (!effectiveLangId && phonResult.detectedLanguageId) {
            effectiveLangId = phonResult.detectedLanguageId;
        }
        if (!effectiveLangId) {
            effectiveLangId = engine->voice.synthesisConfig.languageId;
        }

        // Reverse-lookup language code from effective ID
        engine->g2pLanguage = "unknown";
        if (effectiveLangId && engine->voice.modelConfig.languageIdMap) {
            for (const auto &[code, id] : *engine->voice.modelConfig.languageIdMap) {
                if (id == *effectiveLangId) {
                    engine->g2pLanguage = code;
                    break;
                }
            }
        }

        // Build space-separated phoneme string from codepoints
        engine->g2pPhonemeStr.clear();
        int32_t count = 0;
        for (const auto &sentence : phonResult.phonemes) {
            for (auto ph : sentence) {
                if (!engine->g2pPhonemeStr.empty()) engine->g2pPhonemeStr += ' ';
                // Convert char32_t codepoint to UTF-8
                if (ph < 0x80) {
                    engine->g2pPhonemeStr += static_cast<char>(ph);
                } else if (ph < 0x800) {
                    engine->g2pPhonemeStr += static_cast<char>(0xC0 | (ph >> 6));
                    engine->g2pPhonemeStr += static_cast<char>(0x80 | (ph & 0x3F));
                } else if (ph < 0x10000) {
                    engine->g2pPhonemeStr += static_cast<char>(0xE0 | (ph >> 12));
                    engine->g2pPhonemeStr += static_cast<char>(0x80 | ((ph >> 6) & 0x3F));
                    engine->g2pPhonemeStr += static_cast<char>(0x80 | (ph & 0x3F));
                } else {
                    engine->g2pPhonemeStr += static_cast<char>(0xF0 | (ph >> 18));
                    engine->g2pPhonemeStr += static_cast<char>(0x80 | ((ph >> 12) & 0x3F));
                    engine->g2pPhonemeStr += static_cast<char>(0x80 | ((ph >> 6) & 0x3F));
                    engine->g2pPhonemeStr += static_cast<char>(0x80 | (ph & 0x3F));
                }
                count++;
            }
        }

        out_result->phonemes = engine->g2pPhonemeStr.c_str();
        out_result->language = engine->g2pLanguage.c_str();
        out_result->num_phonemes = count;
        std::memset(out_result->_reserved, 0, sizeof(out_result->_reserved));

        return PIPER_PLUS_OK;

    } catch (const std::runtime_error &e) {
        if (std::string(e.what()) == "Engine is busy") {
            set_error("Engine is busy");
            return PIPER_PLUS_ERR_BUSY;
        }
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in phonemize");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API const char *piper_plus_available_languages(PiperPlusEngine *engine) {
    if (!engine) return "";

    if (!engine->voice.modelConfig.languageIdMap) {
        engine->availableLanguagesStr = "";
        return engine->availableLanguagesStr.c_str();
    }

    // Sort language codes for deterministic output
    std::vector<std::string> codes;
    for (const auto &[code, id] : *engine->voice.modelConfig.languageIdMap) {
        codes.push_back(code);
    }
    std::sort(codes.begin(), codes.end());

    engine->availableLanguagesStr.clear();
    for (const auto &code : codes) {
        if (!engine->availableLanguagesStr.empty())
            engine->availableLanguagesStr += ',';
        engine->availableLanguagesStr += code;
    }
    return engine->availableLanguagesStr.c_str();
}

// ===== Speaker Encoder (EXPERIMENTAL -- not yet implemented) =====

struct PiperPlusSpeakerEncoder {
    // EXPERIMENTAL: Placeholder for speaker encoder ONNX session.
    // The API surface is reserved for forward compatibility.
    std::string model_path;
};

PIPER_PLUS_API PiperPlusSpeakerEncoder* piper_plus_speaker_encoder_create(
    const char *model_path)
{
    if (!model_path || model_path[0] == '\0') {
        set_error("model_path is NULL or empty");
        return nullptr;
    }

    // Verify file exists
    struct stat st;
    if (stat(model_path, &st) != 0) {
        set_error("Speaker encoder model not found: " + std::string(model_path));
        return nullptr;
    }

    try {
        auto encoder = new PiperPlusSpeakerEncoder();
        encoder->model_path = model_path;
        return encoder;
    } catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("Unknown error creating speaker encoder");
        return nullptr;
    }
}

PIPER_PLUS_API int32_t piper_plus_speaker_encoder_encode(
    PiperPlusSpeakerEncoder *encoder,
    const float *audio_samples,
    int32_t num_samples,
    int32_t sample_rate,
    float *embedding_out,
    int32_t embedding_dim)
{
    if (!encoder) {
        set_error("encoder is NULL");
        return -1;
    }
    if (!audio_samples || num_samples <= 0) {
        set_error("audio_samples is NULL or empty");
        return -1;
    }
    if (!embedding_out || embedding_dim <= 0) {
        set_error("embedding_out is NULL or embedding_dim <= 0");
        return -1;
    }
    if (sample_rate <= 0) {
        set_error("sample_rate must be positive");
        return -1;
    }

    // EXPERIMENTAL: Speaker encoder is not yet implemented in C API.
    // The API surface is reserved for forward compatibility.
    set_error("Speaker encoder is not yet implemented in C API");
    return -1;
}

PIPER_PLUS_API void piper_plus_speaker_encoder_destroy(
    PiperPlusSpeakerEncoder *encoder)
{
    if (encoder) {
        delete encoder;
    }
}

/* ===== ZH-EN code-switching loanword (Issue #384, TICKET-05 P4) ===== */

/// Internal handle structure: holds the parsed loanword data and a
/// per-handle output buffer for the most recent phonemize call (so callers
/// can read the BORROWED phoneme string until the next call on the handle).
struct PiperPlusLoanwordHandle {
    std::shared_ptr<const piper::LoanwordData> data;
    std::string last_phonemes;
    std::string last_language;
};

PIPER_PLUS_API PiperPlusLoanwordHandle *piper_plus_loanword_load_default(void)
{
    try {
        auto data = piper::getDefaultLoanwordData();
        if (!data) {
            const auto &err = piper::getDefaultLoanwordError();
            set_error(("loanword default-load failed: " + err).c_str());
            return nullptr;
        }
        auto *h = new PiperPlusLoanwordHandle{};
        h->data = std::move(data);
        h->last_language = "zh";
        return h;
    } catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("Unknown error in piper_plus_loanword_load_default");
        return nullptr;
    }
}

PIPER_PLUS_API PiperPlusLoanwordHandle *piper_plus_loanword_load_from_path(
    const char *path)
{
    if (!path) {
        set_error("path is NULL");
        return nullptr;
    }
    try {
        auto data = piper::loadLoanwordDataFromPath(path);
        auto *h = new PiperPlusLoanwordHandle{};
        h->data = std::move(data);
        h->last_language = "zh";
        return h;
    } catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("Unknown error in piper_plus_loanword_load_from_path");
        return nullptr;
    }
}

PIPER_PLUS_API void piper_plus_loanword_free(PiperPlusLoanwordHandle *handle)
{
    if (handle) {
        delete handle;
    }
}

PIPER_PLUS_API PiperPlusStatus piper_plus_phonemize_embedded_english(
    PiperPlusLoanwordHandle *handle,
    const char              *text,
    PiperPlusPhonemeResult  *out_result)
{
    if (!handle) {
        set_error("handle is NULL");
        return PIPER_PLUS_ERR;
    }
    if (!text) {
        set_error("text is NULL");
        return PIPER_PLUS_ERR;
    }
    if (!out_result) {
        set_error("out_result is NULL");
        return PIPER_PLUS_ERR;
    }

    try {
        std::vector<piper::Phoneme> tokens;
        piper::phonemizeEmbeddedEnglish(text, tokens, *handle->data);

        // Convert UTF-32 phoneme codepoints to a UTF-8 space-separated string.
        // (PUA codepoints in U+E020..E04A are encoded as 3-byte UTF-8.)
        handle->last_phonemes.clear();
        handle->last_phonemes.reserve(tokens.size() * 4);
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i > 0) handle->last_phonemes.push_back(' ');
            uint32_t cp = static_cast<uint32_t>(tokens[i]);
            if (cp < 0x80) {
                handle->last_phonemes.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                handle->last_phonemes.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                handle->last_phonemes.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                handle->last_phonemes.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                handle->last_phonemes.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                handle->last_phonemes.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x110000) {
                handle->last_phonemes.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                handle->last_phonemes.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                handle->last_phonemes.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                handle->last_phonemes.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }

        std::memset(out_result, 0, sizeof(*out_result));
        out_result->phonemes = handle->last_phonemes.c_str();
        out_result->language = handle->last_language.c_str();
        out_result->num_phonemes = static_cast<int32_t>(tokens.size());
        return PIPER_PLUS_OK;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in piper_plus_phonemize_embedded_english");
        return PIPER_PLUS_ERR;
    }
}

// ===== Engine-less G2P (Issue #388) =====

struct PiperPlusG2pHandle {
    piper::Voice voice;  // ONNX session intentionally uninitialized.
                         // phonemizeText() reads only modelConfig / phonemizeConfig
                         // / cmuDict / pinyin* / enableZhEnDispatch — not session.
    std::unique_ptr<piper::CustomDictionary> customDict;
    std::string g2pPhonemeStr;
    std::string g2pLanguage;
    std::string availableLanguagesStr;
};

namespace {

// Encode a Unicode codepoint as UTF-8 onto `out`. Mirrors piper_plus_phonemize().
void appendUtf8(std::string &out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x110000) {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Lookup a dictionary file in the engine-less G2P search path:
//   1. <dictDir>/<filename>   if dictDir is non-empty
//   2. PIPER_PLUS_DICTIONARIES_PATH/<filename>
// Returns "" when not found. Engine-less callers don't have an exe-relative
// share/piper-plus/dicts path, so we skip that branch.
std::string findG2pDictFile(const std::string &filename,
                             const std::string &dictDir) {
    namespace fs = std::filesystem;
    if (!dictDir.empty()) {
        fs::path p = fs::path(dictDir) / filename;
        std::error_code ec;
        if (fs::exists(p, ec) && !ec) return p.string();
    }
    const char *envPath = std::getenv("PIPER_PLUS_DICTIONARIES_PATH");
    if (envPath && envPath[0] != '\0') {
        fs::path p = fs::path(envPath) / filename;
        std::error_code ec;
        if (fs::exists(p, ec) && !ec) return p.string();
    }
    return {};
}

} // anonymous namespace

PIPER_PLUS_API PiperPlusG2pHandle *piper_plus_g2p_create(const char *dict_dir) {
    try {
        auto handle = std::make_unique<PiperPlusG2pHandle>();

        // Configure the embedded Voice as an engine-less multilingual phonemizer.
        handle->voice.phonemizeConfig.phonemeType = piper::MultilingualPhonemes;
        handle->voice.enableZhEnDispatch = true;  // Issue #384 default
        // session.hasProsodyInput stays false → phonemizeText skips prosody path.

        // Built-in 8-language ID map. Order matches the trained 6lang model
        // (ja=0, en=1, zh=2, es=3, fr=4, pt=5) plus ko=6, sv=7 for the two
        // languages with code-only support (FR-CAPI-2).
        std::map<std::string, piper::LanguageId> langMap = {
            {"ja", 0}, {"en", 1}, {"zh", 2}, {"es", 3},
            {"fr", 4}, {"pt", 5}, {"ko", 6}, {"sv", 7},
        };
        handle->voice.modelConfig.languageIdMap = std::move(langMap);
        handle->voice.modelConfig.numLanguages = 8;

        std::string dictDir = (dict_dir && dict_dir[0]) ? dict_dir : std::string();

        // Resolve OpenJTalk dictionary location. Accept either the dict dir
        // itself or a parent that contains an `open_jtalk_dic/` subdirectory.
        if (!dictDir.empty()) {
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::path nested = fs::path(dictDir) / "open_jtalk_dic";
            std::string ojDir = (fs::is_directory(nested, ec) && !ec)
                                  ? nested.string() : dictDir;
            force_openjtalk_dictionary_path(ojDir.c_str());
        }

        // Optional dictionaries. Without them only the embedded loanword data
        // remains, so most English words and Chinese characters produce no
        // phonemes (see piper_plus_g2p_create in piper_plus.h).
        std::string cmuPath = findG2pDictFile("cmudict_data.json", dictDir);
        if (!cmuPath.empty()) {
            piper::loadCmuDict(cmuPath, handle->voice.cmuDict);
        }
        std::string pyS = findG2pDictFile("pinyin_single.json", dictDir);
        std::string pyP = findG2pDictFile("pinyin_phrases.json", dictDir);
        if (!pyS.empty()) {
            piper::loadPinyinDicts(pyS, pyP,
                                   handle->voice.pinyinSingleDict,
                                   handle->voice.pinyinPhraseDict);
        }

        return handle.release();
    } catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("Unknown error in piper_plus_g2p_create");
        return nullptr;
    }
}

PIPER_PLUS_API void piper_plus_g2p_free(PiperPlusG2pHandle *handle) {
    delete handle;
}

PIPER_PLUS_API PiperPlusStatus piper_plus_g2p_phonemize(
    PiperPlusG2pHandle *handle, const char *text,
    const char *language, PiperPlusPhonemeResult *out_result) {
    if (!handle)     { set_error("handle is NULL");     return PIPER_PLUS_ERR; }
    if (!out_result) { set_error("out_result is NULL"); return PIPER_PLUS_ERR; }

    const std::string inText = text ? text : "";

    try {
        // Snapshot synthesisConfig so an explicit language hint doesn't leak
        // across calls. (No BusyGuard needed — the contract is single-threaded.)
        ConfigGuard cfgGuard(handle->voice.synthesisConfig);

        // pt-PT / pt-pt pick the European phonemizer with the id of "pt"
        // (docs/spec/pt-dialect-contract.toml [language_codes], Issue #1399).
        std::optional<int64_t> explicitLangId;
        if (language && language[0] != '\0') {
            piper::LanguageSelection selection;
            try {
                selection = piper::resolveLanguageCode(language, handle->voice.modelConfig);
            } catch (const piper::LanguageCodeError& e) {
                set_error(e.what());
                return PIPER_PLUS_ERR_TEXT;
            }
            if (selection.languageId) {
                explicitLangId = *selection.languageId;
            }
            piper::applyLanguageSelection(handle->voice.synthesisConfig, selection);
        }

        // Before the custom dictionary (docs/spec/input-sanitize-contract.toml).
        std::string processedText = piper::stripControlChars(inText);
        if (handle->customDict) {
            processedText = handle->customDict->applyToText(processedText);
        }

        piper::PhonemizeResult phonResult;
        piper::phonemizeText(handle->voice, processedText, phonResult);

        std::optional<int64_t> effectiveLangId = explicitLangId;
        if (!effectiveLangId && phonResult.detectedLanguageId) {
            effectiveLangId = phonResult.detectedLanguageId;
        }
        if (!effectiveLangId) {
            effectiveLangId = handle->voice.synthesisConfig.languageId;
        }

        handle->g2pLanguage = "unknown";
        if (effectiveLangId && handle->voice.modelConfig.languageIdMap) {
            for (const auto &[code, id] : *handle->voice.modelConfig.languageIdMap) {
                if (id == *effectiveLangId) {
                    handle->g2pLanguage = code;
                    break;
                }
            }
        }

        handle->g2pPhonemeStr.clear();
        int32_t count = 0;
        for (const auto &sentence : phonResult.phonemes) {
            for (auto ph : sentence) {
                if (!handle->g2pPhonemeStr.empty()) handle->g2pPhonemeStr += ' ';
                appendUtf8(handle->g2pPhonemeStr, static_cast<uint32_t>(ph));
                count++;
            }
        }

        std::memset(out_result, 0, sizeof(*out_result));
        out_result->phonemes     = handle->g2pPhonemeStr.c_str();
        out_result->language     = handle->g2pLanguage.c_str();
        out_result->num_phonemes = count;
        return PIPER_PLUS_OK;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in piper_plus_g2p_phonemize");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API const char *piper_plus_g2p_available_languages(
    PiperPlusG2pHandle *handle) {
    if (!handle) return "";
    if (!handle->voice.modelConfig.languageIdMap) {
        handle->availableLanguagesStr.clear();
        return handle->availableLanguagesStr.c_str();
    }
    std::vector<std::string> codes;
    codes.reserve(handle->voice.modelConfig.languageIdMap->size());
    for (const auto &[code, id] : *handle->voice.modelConfig.languageIdMap) {
        codes.push_back(code);
    }
    std::sort(codes.begin(), codes.end());

    handle->availableLanguagesStr.clear();
    for (const auto &code : codes) {
        if (!handle->availableLanguagesStr.empty())
            handle->availableLanguagesStr += ',';
        handle->availableLanguagesStr += code;
    }
    return handle->availableLanguagesStr.c_str();
}

PIPER_PLUS_API PiperPlusStatus piper_plus_g2p_load_custom_dict(
    PiperPlusG2pHandle *handle, const char *dict_path) {
    if (!handle)    { set_error("handle is NULL");    return PIPER_PLUS_ERR; }
    if (!dict_path) { set_error("dict_path is NULL"); return PIPER_PLUS_ERR; }
    try {
        handle->customDict =
            std::make_unique<piper::CustomDictionary>(std::string(dict_path));
        return PIPER_PLUS_OK;
    } catch (const std::exception &e) {
        set_error(e.what());
        return PIPER_PLUS_ERR;
    } catch (...) {
        set_error("Unknown error in piper_plus_g2p_load_custom_dict");
        return PIPER_PLUS_ERR;
    }
}

PIPER_PLUS_API PiperPlusStatus piper_plus_g2p_set_zh_en_dispatch(
    PiperPlusG2pHandle *handle, int32_t enabled) {
    if (!handle) { set_error("handle is NULL"); return PIPER_PLUS_ERR; }
    handle->voice.enableZhEnDispatch = (enabled != 0);
    return PIPER_PLUS_OK;
}

PIPER_PLUS_API int32_t piper_plus_g2p_is_zh_en_dispatch_enabled(
    const PiperPlusG2pHandle *handle) {
    if (!handle) { set_error("handle is NULL"); return -1; }
    return handle->voice.enableZhEnDispatch ? 1 : 0;
}

} // extern "C"
