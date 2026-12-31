#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#ifdef __APPLE__
#include <coreml_provider_factory.h>
#endif
#ifdef _WIN32
#if __has_include(<dml_provider_factory.h>)
#include <dml_provider_factory.h>
#define PIPER_HAS_DIRECTML 1
#endif
#endif
#include <spdlog/spdlog.h>

// Self-contained phoneme ID conversion
#include "audio_int16.hpp"
#include "chinese_loanword.hpp"
#include "chinese_phonemize.hpp"
#include "config_interpretation.hpp"
#include "dictionary_search.hpp"
#include "english_phonemize.hpp"
#include "french_phonemize.hpp"
#include "hop_size.hpp"
#include "inline_phoneme_assembly.hpp"
#include "json.hpp"
#include "korean_phonemize.hpp"
#include "language_detector.hpp"
#include "library_path.h"
#include "openjtalk_phonemize.hpp"
#include "openjtalk_phonemize_utils.hpp"
#include "ort_session_constants.hpp"
#include "phoneme_ids.hpp"
#include "phoneme_parser.hpp"
#include "phoneme_timing_concat.hpp"
#include "piper.hpp"
#include "portuguese_phonemize.hpp"
#include "safe_path.hpp"
#include "sentence_split.hpp"
#include "spanish_phonemize.hpp"
#include "ssml.hpp"
#include "ssml_synth.hpp"
#include "swedish_phonemize.hpp"
#include "text_sanitize.hpp"
#include "timing_format.hpp"
#include "timing_helpers.hpp"
#include "trim_helpers.hpp"
#include "utf8.h"
#include "utf8_utils.hpp"
#include "wavfile.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using json = nlohmann::json;


namespace piper {

#ifdef _PIPER_VERSION
// https://stackoverflow.com/questions/47346133/how-to-use-a-define-inside-a-format-string
#define _STR(x) #x
#define STR(x) _STR(x)
const std::string VERSION = STR(_PIPER_VERSION);
#else
const std::string VERSION = "";
#endif

// MAX_INTRA_THREADS / INTER_OP_THREADS / DYNAMIC_BLOCK_BASE and the warmup
// values live in src/cpp/ort_session_constants.hpp so
// src/cpp/tests/test_ort_session_contract.cpp reads the values used here
// (issue #1073).

// Short-text mitigation constants (keep in sync with other runtimes —
// docs/spec/short-text-contract.toml).
//
// Issue #356: MIN_PHONEME_IDS was 40 but tsukuyomi 6lang testing shows
// synthesis is stable down to ~8 IDs. 40 caused Strategy A to fire on
// already-stable inputs and leak padding artifacts. 15 keeps Strategy A
// active for genuinely tiny inputs only. MIN_BODY_FOR_STRATEGY_A = 3
// additionally bypasses Strategy A when the body (= phoneme IDs minus
// BOS/EOS) is too small for padding to outweigh content (e.g. 「あ。」).
// MIN_PHONEME_IDS / MIN_BODY_FOR_STRATEGY_A / TRIM_* now live in
// src/cpp/trim_helpers.hpp next to the helpers that consume them.
// Maximum EOS frames retained by the durations-based Strategy A trim.
// VITS predicts an inflated EOS under the padded context that emits an
// audible artifact otherwise. 0 = drop the entire EOS region.


// Convert phoneme to readable string for logging
static std::string phonemeToString(Phoneme ph) {
    // Check if it's a PUA character
    if (ph >= 0xE000 && ph <= 0xF8FF) {
        const auto &pua = puaToPhonemeMap();
        auto it = pua.find(ph);
        if (it != pua.end()) {
            return it->second;
        }
    }

    // Convert regular character to string
    std::string result;
    utf8::append(ph, std::back_inserter(result));
    return result;
}

const std::string instanceName{"piper"};

std::string getVersion() { return VERSION; }

double floatAsShortestDecimal(float f) {
    if (!std::isfinite(f)) {
        return static_cast<double>(f);
    }
    // snprintf and strtod read the same (current) locale's radix, so the round
    // trip holds under any LC_NUMERIC.
    char buf[32];
    for (int precision = 1; precision <= 9; ++precision) {
        std::snprintf(buf, sizeof(buf), "%.*g", precision, static_cast<double>(f));
        const double d = std::strtod(buf, nullptr);
        if (static_cast<float>(d) == f) {
            return d;
        }
    }
    return static_cast<double>(f);
}

std::size_t plainSentenceSilenceSamples(float seconds, int sampleRate, int channels) {
    if (!(seconds > 0.0f) || sampleRate <= 0) {
        return 0;
    }
    const double frames =
        std::trunc(floatAsShortestDecimal(seconds) * static_cast<double>(sampleRate));
    if (!(frames > 0.0)) {
        return 0;
    }
    return static_cast<std::size_t>(frames) * static_cast<std::size_t>(std::max(1, channels));
}

// True if the string is a single UTF-8 codepoint.
// Exported via piper.hpp; the implementation lives in timing_helpers.hpp so
// the timing walk can use it without linking this translation unit.
bool isSingleCodepoint(std::string s) { return isSingleCodepointUtf8(s); }

// Get the first UTF-8 codepoint of a string
Phoneme getCodepoint(std::string s) {
  return static_cast<Phoneme>(firstCodepointUtf8(s));
}

// Public base configs retain these raw IPA tokens. Their internal PUA values
// come from src/python/g2p/piper_plus_g2p/data/pua.json; model IDs stay intact.
// Do not split arbitrary strings or silently take their first codepoint.
static Phoneme configPhonemeCodepoint(const std::string &token) {
  if (isSingleCodepoint(token)) {
    return getCodepoint(token);
  }
  static const std::unordered_map<std::string, Phoneme> knownTokens = {
      {"\u0254\u026A", 0xE062}, // English OY
      {"\u0153\u0303", 0xE063}, // French nasal vowel
      {"\u0250\u0303", 0xE064}, // Portuguese nasal vowel
  };
  auto known = knownTokens.find(token);
  if (known != knownTokens.end()) {
    return known->second;
  }
  throw std::runtime_error("Unknown multi-codepoint phoneme in phoneme id map: " + token);
}

// Load JSON config information for phonemization
void parsePhonemizeConfig(json &configRoot, PhonemizeConfig &phonemizeConfig) {
  // {
  //     "phoneme_type": "<openjtalk or multilingual>",
  //     "phoneme_map": {
  //         "<from phoneme>": ["<to phoneme 1>", "<to phoneme 2>", ...]
  //     },
  //     "phoneme_id_map": {
  //         "<phoneme>": [<id1>, <id2>, ...]
  //     }
  // }

  // Absent = multilingual; "bilingual" is phonemized as multilingual. Any
  // other value ("espeak", "text", a typo, another case) fails the load with
  // "piper-plus: config: unsupported-phoneme-type" (#1082) instead of being
  // phonemized as something the model was not trained on.
  phonemizeConfig.phonemeType = parsePhonemeType(configRoot);
  {
      const auto it = configRoot.find("phoneme_type");
      phonemizeConfig.bilingual =
          it != configRoot.end() && it->is_string() && it->get<std::string>() == "bilingual";
  }
  // OpenJTalk models don't use padding between phonemes; multilingual ones do.
  phonemizeConfig.interspersePad = phonemizeConfig.phonemeType != OpenJTalkPhonemes;

  // phoneme to [id] map
  // Maps phonemes to one or more phoneme ids (required).
  if (configRoot.contains("phoneme_id_map")) {
    auto phonemeIdMapValue = configRoot["phoneme_id_map"];
    for (auto &fromPhonemeItem : phonemeIdMapValue.items()) {
      std::string fromPhoneme = fromPhonemeItem.key();
      auto fromCodepoint = configPhonemeCodepoint(fromPhoneme);
      auto ids = fromPhonemeItem.value().get<std::vector<PhonemeId>>();
      auto existing = phonemizeConfig.phonemeIdMap.find(fromCodepoint);
      if (existing != phonemizeConfig.phonemeIdMap.end() && existing->second != ids) {
        throw std::runtime_error("Conflicting phoneme ID aliases: " + fromPhoneme);
      }
      phonemizeConfig.phonemeIdMap[fromCodepoint] = std::move(ids);
    }
  }

  // phoneme_id_aliases: {alias key: canonical key}, both phoneme_id_map keys
  // with the same ids (checkConfigDtypes() refused anything else). An alias
  // key that names the canonical key's own codepoint (ɐ̃ written both ways)
  // is not an alias here: skipping it would hide the canonical key.
  if (const auto* aliases = config_detail::presentMember(configRoot, PHONEME_ID_ALIASES_KEY)) {
      for (const auto& item : aliases->items()) {
          const Phoneme alias = configPhonemeCodepoint(item.key());
          const std::string canonical = item.value().get<std::string>();
          if (alias != configPhonemeCodepoint(canonical)) {
              phonemizeConfig.phonemeIdAliases[alias] = canonical;
          }
      }
  }

  // phoneme to [phoneme] map
  // Maps phonemes to one or more other phonemes (not normally used).
  if (configRoot.contains("phoneme_map")) {
    if (!phonemizeConfig.phonemeMap) {
      phonemizeConfig.phonemeMap.emplace();
    }

    auto phonemeMapValue = configRoot["phoneme_map"];
    for (auto &fromPhonemeItem : phonemeMapValue.items()) {
      std::string fromPhoneme = fromPhonemeItem.key();
      if (!isSingleCodepoint(fromPhoneme)) {
        spdlog::error("\"{}\" is not a single codepoint", fromPhoneme);
        throw std::runtime_error(
            "Phonemes must be one codepoint (phoneme map)");
      }

      auto fromCodepoint = getCodepoint(fromPhoneme);
      for (auto &toPhonemeValue : fromPhonemeItem.value()) {
        std::string toPhoneme = toPhonemeValue.get<std::string>();
        if (!isSingleCodepoint(toPhoneme)) {
          throw std::runtime_error(
              "Phonemes must be one codepoint (phoneme map)");
        }

        auto toCodepoint = getCodepoint(toPhoneme);
        (*phonemizeConfig.phonemeMap)[fromCodepoint].push_back(toCodepoint);
      }
    }
  }

} /* parsePhonemizeConfig */

// Load JSON config for audio synthesis
void parseSynthesisConfig(json &configRoot, SynthesisConfig &synthesisConfig) {
  // {
  //     "audio": {
  //         "sample_rate": 22050
  //     },
  //     "inference": {
  //         "noise_scale": 0.4,
  //         "length_scale": 1,
  //         "noise_w": 0.5,
  //         "phoneme_silence": {
  //           "<phoneme>": <seconds of silence>,
  //           ...
  //         }
  //     }
  // }

  // checkConfigDtypes() (loadVoice) let through an object or null for
  // audio and an integer >= 1 or null for sample_rate; null is the absent
  // key (an audio of null contains nothing).
  if (configRoot.contains("audio")) {
    auto audioValue = configRoot["audio"];
    if (audioValue.contains("sample_rate") && !audioValue["sample_rate"].is_null()) {
        // Default sample rate is 22050 Hz
        synthesisConfig.sampleRate = audioValue.value("sample_rate", 22050);
    }
  }

  // Scales with nothing explicit: the config's `inference` section, then
  // 0.4 / 1.0 / 0.5 (#1071). The CLI and the C API apply the caller's values
  // over this with the same resolver.
  const InferenceScales scales = resolveInferenceScales(configRoot);
  synthesisConfig.noiseScale = scales.noiseScale;
  synthesisConfig.lengthScale = scales.lengthScale;
  synthesisConfig.noiseW = scales.noiseW;

  if (configRoot.contains("inference")) {
      auto inferenceValue = configRoot["inference"];
      if (inferenceValue.contains("phoneme_silence")) {
          // phoneme -> seconds of silence to add after
          synthesisConfig.phonemeSilenceSeconds.emplace();
          auto phonemeSilenceValue = inferenceValue["phoneme_silence"];
          for (auto& phonemeItem : phonemeSilenceValue.items()) {
              std::string phonemeStr = phonemeItem.key();
              if (!isSingleCodepoint(phonemeStr)) {
                  spdlog::error("\"{}\" is not a single codepoint", phonemeStr);
                  throw std::runtime_error("Phonemes must be one codepoint (phoneme silence)");
              }

              auto phoneme = getCodepoint(phonemeStr);
              (*synthesisConfig.phonemeSilenceSeconds)[phoneme] = phonemeItem.value().get<float>();
          }

      }  // if phoneme_silence

  }  // if inference

} /* parseSynthesisConfig */

void parseModelConfig(json &configRoot, ModelConfig &modelConfig) {
    // num_speakers / num_languages, absent (or null) or 0, never stop a config
    // from loading: the graph says which inputs it takes
    // (docs/spec/cli-flag-contract.toml [language_resolution] config_counts).
    // An absent num_speakers reads as 1, as the training side's config does.
    if (configRoot.contains("num_speakers") && !configRoot["num_speakers"].is_null()) {
        modelConfig.numSpeakers = configRoot["num_speakers"].get<SpeakerId>();
    } else {
        modelConfig.numSpeakers = 1;
    }

  if (configRoot.contains("speaker_id_map")) {
    if (!modelConfig.speakerIdMap) {
      modelConfig.speakerIdMap.emplace();
    }

    auto speakerIdMapValue = configRoot["speaker_id_map"];
    for (auto &speakerItem : speakerIdMapValue.items()) {
      std::string speakerName = speakerItem.key();
      (*modelConfig.speakerIdMap)[speakerName] =
          speakerItem.value().get<SpeakerId>();
    }
  }

  // Parse num_languages (default: 1 for monolingual models)
  if (configRoot.contains("num_languages") && !configRoot["num_languages"].is_null()) {
      modelConfig.numLanguages = configRoot["num_languages"].get<int>();
  }

  // Parse language_id_map: {"ja": 0, "en": 1, ...}. An empty map ({}) is no
  // map ([language_resolution] empty_map): a model without languages, not
  // one whose every code is unknown.
  if (configRoot.contains("language_id_map") && !configRoot["language_id_map"].is_null()) {
      std::map<std::string, LanguageId> languageIdMap;
      for (auto& langItem : configRoot["language_id_map"].items()) {
          languageIdMap[langItem.key()] = langItem.value().get<LanguageId>();
      }
      if (!languageIdMap.empty()) {
          modelConfig.languageIdMap = std::move(languageIdMap);
      }
  }

} /* parseModelConfig */

// Constants for phoneme timing
// Resolve hop_size from the voice config with configHopSize
// (src/cpp/hop_size.hpp): audio.hop_size when it is a positive integer, else
// kDefaultHopSize (256), as the CLI timing JSON and the SSML loop read it.
// Used by the aggregating entry points to convert a sample cursor into
// decoder frames.
static int resolveHopSize(const Voice *voice) {
    return voice ? configHopSize(voice->configRoot) : kDefaultHopSize;
}

// Concatenate one inference unit's phoneme timings onto an aggregate result,
// shifted by how much audio the caller has already emitted (issue #652).
// The generator keeps emitting 0-based per-unit values; the shift lives
// entirely here, so a zero cursor is the identity and single-unit output is
// unchanged.
static void appendUnitTimings(SynthesisResult &out, const SynthesisResult &unit,
                              const piper_plus::timing::ConcatCursor &cursor) {
  piper_plus::timing::appendUnitTimings(out, unit, cursor);
}

// Extract phoneme timings from duration information.
//
// The walk itself lives in timing_helpers.hpp so that
// tests/test_phoneme_timing_parity.cpp can exercise the real arithmetic --
// this translation unit pulls in onnxruntime, which the parity test cannot
// link, so it used to check a hand-written copy of the algorithm instead.
std::vector<PhonemeInfo> extractTimingsFromDurations(const std::vector<float>& durations,
                                                     const std::vector<PhonemeId>& phonemeIds,
                                                     const PhonemeIdMap& idMap, int hopSize,
                                                     int sampleRate, PhonemeType phonemeType,
                                                     std::size_t frontTrimSamples = 0) {
    // `frontTrimSamples`: what the post-trim cut from the start of this
    // unit's audio (appendUnitAsInt16 / appendUnitAsNormalisedFloat), so the
    // entries point into the audio the caller receives (issue #1447).
    const std::vector<TimingEntry> entries =
        computePhonemeTimings(durations, phonemeIds, idMap, hopSize, sampleRate,
                              usesOpenJTalk(phonemeType), frontTrimSamples);

    // TimingEntry and PhonemeInfo are layout-identical but distinct types:
    // PhonemeInfo is part of the exported SynthesisResult, so it stays in
    // piper.hpp (which the ABI gate diffs) rather than being replaced by the
    // helper's type.
    std::vector<PhonemeInfo> timings;
    timings.reserve(entries.size());
    for (const auto& e : entries) {
        PhonemeInfo info;
        info.phoneme = e.phoneme;
        info.start_time = e.start_time;
        info.end_time = e.end_time;
        info.start_frame = e.start_frame;
        info.end_frame = e.end_frame;
        timings.push_back(std::move(info));
    }
    return timings;
}

void initialize(PiperConfig &config) {
  spdlog::info("Initialized piper");
}

void terminate(PiperConfig &config) {
  spdlog::info("Terminated piper");
}

void loadModel(std::string modelPath, ModelSession &session,
               const std::string &provider, int gpuDeviceId = 0,
               int numThreads = 0) {
  spdlog::debug("loadModel called with path: {}", modelPath);
  spdlog::debug("Creating ONNX Runtime environment");
  try {
      // ONNX Runtime's own log lines ("[E:onnxruntime:, ...]") stay off
      // stderr: a failed run reaches the user once, as the CLI's
      // "piper-plus: inference: run-failed (...)" line
      // (docs/spec/output-file-contract.toml [ort_log]).
      session.env = Ort::Env(OrtLoggingLevel::ORT_LOGGING_LEVEL_FATAL, instanceName.c_str());
      session.env.DisableTelemetryEvents();
  } catch (const std::exception& e) {
    spdlog::error("Failed to create ONNX Runtime environment: {}", e.what());
    throw;
  }

  // Execution provider selection
  if (provider == "cuda") {
    // Use CUDA provider
    OrtCUDAProviderOptions cuda_options{};
    cuda_options.device_id = gpuDeviceId;
    cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
    session.options.AppendExecutionProvider_CUDA(cuda_options);
    spdlog::info("Using CUDA execution provider with GPU device ID: {}", gpuDeviceId);
  } else if (provider == "coreml") {
#ifdef __APPLE__
    Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CoreML(session.options, 0));
    spdlog::info("Using CoreML execution provider");
#else
    throw std::runtime_error("CoreML is only available on macOS/iOS");
#endif
  } else if (provider == "directml") {
#ifdef PIPER_HAS_DIRECTML
    Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(session.options, gpuDeviceId));
    spdlog::info("Using DirectML execution provider with device ID: {}", gpuDeviceId);
#elif defined(_WIN32)
    throw std::runtime_error("DirectML support requires the DirectML ONNX Runtime package");
#else
    throw std::runtime_error("DirectML is only available on Windows");
#endif
  } else if (!provider.empty() && provider != "cpu") {
    throw std::runtime_error("Unknown provider: " + provider);
  }

  // Compute effective intra-op thread count.
  // Formula: min(logical_cores / 2, MAX_INTRA_THREADS) — matches Rust/C#/Python.
  int effectiveThreads = numThreads;
  if (effectiveThreads <= 0) {
    unsigned int hwThreads = std::thread::hardware_concurrency();
    if (hwThreads == 0) hwThreads = 2;  // fallback when detection fails
    effectiveThreads = std::min(static_cast<int>(hwThreads / 2),
                                MAX_INTRA_THREADS);
    if (effectiveThreads < 1) effectiveThreads = 1;
  }
  effectiveThreads = std::min(effectiveThreads, MAX_INTRA_THREADS);
  session.options.SetIntraOpNumThreads(effectiveThreads);
  // Session log severity 4 (fatal), with the environment's ([ort_log]).
  session.options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_FATAL);
  spdlog::info("Set IntraOpNumThreads to {} (requested={}, hw_concurrency={})",
               effectiveThreads, numThreads,
               std::thread::hardware_concurrency());

  // Roughly doubles load time for no visible inference benefit
  // session.options.SetGraphOptimizationLevel(
  //     GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

  session.options.SetGraphOptimizationLevel(
      GraphOptimizationLevel::ORT_ENABLE_ALL);

  // CPU memory arena and memory pattern are enabled by default (ORT defaults).
  // This trades higher memory usage for ~10-15% faster inference.
  // To reduce memory in constrained environments, uncomment:
  // session.options.DisableCpuMemArena();
  // session.options.DisableMemPattern();

  // VITS は単一グラフで並列サブグラフがない — Sequential が最適
  session.options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  session.options.SetInterOpNumThreads(INTER_OP_THREADS);

  // 動的ブロックサイズ: intra-op スレッドの作業分割を細粒度化しレイテンシ分散を低減
  session.options.AddConfigEntry("session.dynamic_block_base",
                                 std::to_string(DYNAMIC_BLOCK_BASE).c_str());

  session.options.DisableProfiling();

  auto startTime = std::chrono::steady_clock::now();

#ifdef _WIN32
  auto modelPathW = std::filesystem::path(modelPath).wstring();
  auto modelPathStr = modelPathW.c_str();
#else
  auto modelPathStr = modelPath.c_str();
#endif

  // A model file that is not there, or that onnxruntime cannot load, is one
  // contract line (docs/spec/inference-input-contract.toml [model_file]):
  // "piper-plus: model: missing (<path>)" / "...: invalid-onnx (<path>:
  // <reason>)". The C API returns it with PIPER_PLUS_ERR_MODEL.
  {
      std::error_code existsError;
      if (!std::filesystem::exists(std::filesystem::path(modelPath), existsError)) {
          throw std::runtime_error("piper-plus: model: missing (" + modelPath + ")");
      }
  }
  try {
      session.onnx = Ort::Session(session.env, modelPathStr, session.options);
  } catch (const Ort::Exception& e) {
      throw std::runtime_error("piper-plus: model: invalid-onnx (" + modelPath + ": " + e.what() +
                               ")");
  }

  auto endTime = std::chrono::steady_clock::now();
  spdlog::debug("Loaded onnx model in {} second(s)",
                std::chrono::duration<double>(endTime - startTime).count());

  // Audio and duration outputs are found by name, not by position
  // (docs/spec/onnx-io-signature.toml [runtime_feed]). A graph without an
  // output named "output" loads; synthesis throws "piper-plus: output:
  // missing" rather than read another output as the audio.
  size_t numOutputNodes = session.onnx.GetOutputCount();
  session.outputNames.clear();
  session.hasAudioOutput = false;
  session.hasDurationOutput = false;
  for (size_t i = 0; i < numOutputNodes; i++) {
      auto outputName = session.onnx.GetOutputNameAllocated(i, session.allocator);
      const std::string name(outputName.get());
      session.outputNames.push_back(name);
      if (name == "output") {
          session.hasAudioOutput = true;
      } else if (name == "durations") {
          session.hasDurationOutput = true;
          spdlog::debug("Model supports duration output for phoneme timing");
      }
  }

  // Check model inputs for optional features.
  //
  // Pass 1: detect each input name (sid / speaker_embedding / mask / etc.)
  // Pass 2: disambiguate the two "speaker_embedding" code paths based on
  //   whether speaker_embedding_mask is ALSO declared:
  //
  //   - speaker_embedding only          → hasSpeakerEmbedding   (zero-shot
  //                                       CSM path, no fallback to emb_g)
  //   - speaker_embedding + ..._mask    → hasSpeakerEmbeddingInput (Issue #426
  //                                       voice-cloning path with mask-based
  //                                       fallback to emb_g(sid))
  //
  // The previous if/else if chain set both branches on the same name string
  // making the second branch unreachable and hasSpeakerEmbeddingInput never
  // set even for dual-input models (regression from PR #320 / Issue #426).
  size_t numInputNodes = session.onnx.GetInputCount();
  bool hasSpeakerEmbeddingTensor = false;
  bool hasSpeakerEmbeddingMaskTensor = false;
  size_t speakerEmbeddingInputIndex = 0;
  for (size_t i = 0; i < numInputNodes; i++) {
    auto inputName = session.onnx.GetInputNameAllocated(i, session.allocator);
    std::string name(inputName.get());
    if (name == "prosody_features") {
      session.hasProsodyInput = true;
      spdlog::debug("Model supports prosody features input (A1/A2/A3)");
    } else if (name == "sid") {
      session.hasMultiSpeaker = true;
      spdlog::debug("Model supports multi-speaker (sid input)");
    } else if (name == "speaker_embedding") {
      hasSpeakerEmbeddingTensor = true;
      speakerEmbeddingInputIndex = i;
    } else if (name == "speaker_embedding_mask") {
      hasSpeakerEmbeddingMaskTensor = true;
    } else if (name == "lid") {
      session.hasLidInput = true;
      spdlog::debug("Model supports language ID (lid input)");
    }
  }

  session.hasSpeakerEmbeddingMask = hasSpeakerEmbeddingMaskTensor;
  session.speakerEmbeddingGraphDim.reset();
  session.speakerEmbeddingDim = 0;
  if (hasSpeakerEmbeddingTensor) {
      // The second axis as the graph declares it; loadVoice() resolves the
      // width from it and config.json (resolveSpeakerEmbeddingDim). A
      // symbolic (ORT: -1) or missing axis is "dynamic".
      auto type_info = session.onnx.GetInputTypeInfo(speakerEmbeddingInputIndex);
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      auto shape = tensor_info.GetShape();
      session.speakerEmbeddingGraphDim = shape.size() >= 2 ? shape[1] : int64_t{-1};
  }
  if (hasSpeakerEmbeddingTensor && hasSpeakerEmbeddingMaskTensor) {
      // Issue #426 dual-input path: voice cloning with mask-based emb_g fallback
      session.hasSpeakerEmbeddingInput = true;
      spdlog::debug("Model supports speaker_embedding + mask (Issue #426 path)");
  } else if (hasSpeakerEmbeddingTensor) {
      // Zero-shot CSM path (no fallback)
      session.hasSpeakerEmbedding = true;
      spdlog::debug("Model supports zero-shot speaker embedding");
  }
}

// Get the directory containing the running executable.
// Delegates to piper_plus_get_exe_dir() in library_path.c.
// Returns empty path on failure.
static std::filesystem::path getExeDir() {
  char buf[4096];
  if (piper_plus_get_exe_dir(buf, sizeof(buf)) == 0) {
    return std::filesystem::path(buf);
  }
  return {};
}

// Search for a dictionary file in multiple locations:
//   1. modelDir/<filename>              (model-local)
//   2. <exe_dir>/../share/piper-plus/dicts/<filename>  (installed)
//   3. PIPER_PLUS_DICTIONARIES_PATH/<filename>          (env override)
// Returns the first path that exists, or empty string if not found.
// Dictionary search. The 3-tier algorithm lives in dictionary_search.hpp so
// that tests/test_multilingual_g2p.cpp can exercise the real search ORDER --
// it used to carry a hand-written copy, which cannot detect a reordering
// (issue #703). This wrapper supplies the two pieces of ambient state the
// header takes as parameters.
static std::string findDictionaryFile(const std::string &filename,
                                      const std::string &modelDir) {
  const auto result = findDictionaryFileIn(
      filename, modelDir, [] { return getExeDir(); },
      std::getenv("PIPER_PLUS_DICTIONARIES_PATH"));

  switch (result.tier) {
  case DictionaryTier::ModelDir:
    spdlog::debug("Dictionary '{}' found in model dir: {}", filename,
                  result.path);
    break;
  case DictionaryTier::ExeRelative:
    spdlog::debug("Dictionary '{}' found in exe-relative dir: {}", filename,
                  result.path);
    break;
  case DictionaryTier::EnvironmentVar:
    spdlog::debug("Dictionary '{}' found via PIPER_PLUS_DICTIONARIES_PATH: {}",
                  filename, result.path);
    break;
  case DictionaryTier::NotFound:
    spdlog::debug("Dictionary '{}' not found in any search path", filename);
    break;
  }
  return result.path;
}

// Load Onnx model and JSON config file
void loadVoice(PiperConfig &config, std::string modelPath,
               std::string modelConfigPath, Voice &voice,
               std::optional<SpeakerId> &speakerId,
               const std::string &provider,
               int gpuDeviceId, int numThreads) {
  spdlog::debug("loadVoice called with modelPath={}, configPath={}", modelPath, modelConfigPath);
  spdlog::debug("Parsing voice config at {}", modelConfigPath);
  std::ifstream modelConfigFile(modelConfigPath);
  if (!modelConfigFile.is_open()) {
    throw std::runtime_error("Failed to open model config file: " + modelConfigPath);
  }
  // A config.json that is not JSON is one contract line
  // (docs/spec/inference-input-contract.toml [config_file.error_codes]
  // invalid-json), not nlohmann's own text: the CLI prints it as its one
  // error line and the C API returns it with PIPER_PLUS_ERR_CONFIG.
  try {
      voice.configRoot = json::parse(modelConfigFile);
  } catch (const json::parse_error& e) {
      throw std::runtime_error("piper-plus: config: invalid-json (" + modelConfigPath + ": " +
                               e.what() + ")");
  }
  if (!voice.configRoot.is_object()) {
      throw std::runtime_error("piper-plus: config: invalid-json (" + modelConfigPath +
                               ": the top level is " + voice.configRoot.type_name() +
                               ", expected an object)");
  }
  // A value of the wrong JSON type or range is one contract line ending with
  // the config path ([config_file.wrong_dtype]), checked before any value is
  // read: nlohmann's get<>() would truncate 2.5, read true as 1, or throw its
  // own type_error text.
  try {
      checkConfigDtypes(voice.configRoot);
  } catch (const std::runtime_error& e) {
      throw std::runtime_error(std::string(e.what()) + " [" + modelConfigPath + "]");
  }

  parsePhonemizeConfig(voice.configRoot, voice.phonemizeConfig);
  parseSynthesisConfig(voice.configRoot, voice.synthesisConfig);
  parseModelConfig(voice.configRoot, voice.modelConfig);

  // A speaker id given by the caller is kept whatever the config's
  // num_speakers says: the graph decides whether `sid` is fed
  // (docs/spec/onnx-io-signature.toml [runtime_feed].sid, case
  // sid-single-speaker-config). Without one, a multi-speaker config defaults
  // to speaker 0 (a graph with `sid` gets 0 either way).
  if (speakerId) {
      voice.synthesisConfig.speakerId = speakerId;
  } else if (voice.modelConfig.numSpeakers > 1) {
      voice.synthesisConfig.speakerId = 0;
  }

  // Multi-language model: set default language to 0
  if (voice.modelConfig.numLanguages > 1) {
    if (!voice.synthesisConfig.languageId) {
      voice.synthesisConfig.languageId = 0;
    }
    spdlog::debug("Voice contains {} language(s)", voice.modelConfig.numLanguages);
  }

  // A multilingual phoneme_type without a language_id_map segments text into
  // its default languages (multilingualLanguages). Not a warning: the run that gives a language
  // warns once that it is not passed as an id
  // ([language_resolution] no_map / library_no_map_warning), and a run
  // without a language gets no warning (no_map).
  if (voice.phonemizeConfig.phonemeType == MultilingualPhonemes &&
      !voice.modelConfig.languageIdMap) {
      spdlog::debug(
          "Multilingual phoneme_type without a language map: text is segmented "
          "into {}",
          voice.phonemizeConfig.bilingual ? "ja and en" : "ja, en, zh, es, fr and pt");
  }

  spdlog::debug("Voice contains {} speaker(s)", voice.modelConfig.numSpeakers);

  loadModel(modelPath, voice.session, provider, gpuDeviceId, numThreads);

  // The speaker_embedding width (#1082): the graph's static axis, checked
  // against config.json's speaker_embedding_dim, or that key for a dynamic
  // axis. Fails the load rather than guessing 192 or 256. Resolved before
  // the language dictionaries are read, so a config that cannot load fails
  // without the seconds the CMU / pinyin dictionaries take.
  voice.session.speakerEmbeddingDim =
      resolveSpeakerEmbeddingDim(voice.session.speakerEmbeddingGraphDim, voice.configRoot)
          .value_or(0);
  if (voice.session.speakerEmbeddingDim > 0) {
      spdlog::debug("speaker_embedding width: {}", voice.session.speakerEmbeddingDim);
  }

  // Load language-specific dictionaries for multilingual models
  // Search order: model dir -> exe-relative -> PIPER_PLUS_DICTIONARIES_PATH
  std::string modelDir = std::filesystem::path(modelPath).parent_path().string();

  // English: CMU dictionary. sanitizeCliPath rejects `..` paths; treat
  // nullopt as a hard skip (no fallback) so CodeQL sees the taint barrier
  // for cpp/path-injection.
  std::string cmuPath = findDictionaryFile("cmudict_data.json", modelDir);
  if (!cmuPath.empty()) {
    auto safeCmuPath = piper_plus::sanitizeCliPath(cmuPath);
    if (!safeCmuPath) {
      spdlog::warn("Skipping CMU dictionary at unsafe path: {}", cmuPath);
    } else if (loadCmuDict(safeCmuPath->string(), voice.cmuDict)) {
      spdlog::info("Loaded CMU dictionary ({} entries) from {}",
                   voice.cmuDict.size(), safeCmuPath->string());
    }
  }

  // Chinese: pypinyin dictionaries. Same hard-reject pattern.
  std::string pinyinSinglePath = findDictionaryFile("pinyin_single.json", modelDir);
  std::string pinyinPhrasePath = findDictionaryFile("pinyin_phrases.json", modelDir);
  if (!pinyinSinglePath.empty()) {
    if (pinyinPhrasePath.empty()) {
      spdlog::warn("pinyin_single.json found but pinyin_phrases.json is missing; "
                   "Chinese phrase-level G2P will be degraded");
    }
    auto safeSinglePath = piper_plus::sanitizeCliPath(pinyinSinglePath);
    if (!safeSinglePath) {
      spdlog::warn("Skipping pinyin_single dictionary at unsafe path: {}", pinyinSinglePath);
    } else {
      std::string phraseToLoad;
      if (!pinyinPhrasePath.empty()) {
        auto safePhrasePath = piper_plus::sanitizeCliPath(pinyinPhrasePath);
        if (safePhrasePath) {
          phraseToLoad = safePhrasePath->string();
        } else {
          spdlog::warn("Skipping pinyin_phrases dictionary at unsafe path: {}", pinyinPhrasePath);
        }
      }
      if (loadPinyinDicts(safeSinglePath->string(), phraseToLoad,
                          voice.pinyinSingleDict, voice.pinyinPhraseDict)) {
        spdlog::info("Loaded pinyin dictionaries (single={}, phrases={}) from {}",
                     voice.pinyinSingleDict.size(), voice.pinyinPhraseDict.size(),
                     safeSinglePath->parent_path().string());
      }
    }
  }
} /* loadVoice */

// ---------------------------------------------------------------------------
// Short-text mitigation: Strategy A helpers
// The Strategy A / EOS / silence post-trim helpers live in
// src/cpp/trim_helpers.hpp so src/cpp/tests/test_short_text_mitigation.cpp
// can assert their exact sample counts against the real implementation
// instead of a hand-written copy. See that header for why.

// ---------------------------------------------------------------------------
// buildInputTensors — shared tensor construction for synthesize / warmupModel
// ---------------------------------------------------------------------------
// Outputs are requested by name ("output", "durations") and must be float32
// (docs/spec/onnx-io-signature.toml [runtime_feed].audio_dtype). Any other
// dtype is an error with the contract's message prefix: GetTensorData<float>
// does not check the element type, so an FP16 output would otherwise be read
// as garbage float32 samples.
static const char* onnxElementTypeName(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            return "float32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
            return "float16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
            return "bfloat16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
            return "float64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            return "int64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            return "int32";
        default:
            return "non-float32";
    }
}

static const float* float32AudioData(const Ort::Value& tensor) {
    const auto type = tensor.GetTensorTypeAndShapeInfo().GetElementType();
    if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error(std::string("piper-plus: output: wrong-dtype (output is ") +
                                 onnxElementTypeName(type) + ", expected float32)");
    }
    return tensor.GetTensorData<float>();
}

// A graph without an output named "output" (docs/spec/onnx-io-signature.toml
// [runtime_feed].audio_missing_error): no other output is read as the audio.
static void requireAudioOutput(const ModelSession& session) {
    if (!session.hasAudioOutput) {
        std::string declared;
        for (const auto& name : session.outputNames) {
            declared += (declared.empty() ? "" : ", ") + name;
        }
        throw std::runtime_error(
            "piper-plus: output: missing (the model declares no output named \"output\"; "
            "its outputs: " +
            (declared.empty() ? std::string("none") : declared) + ")");
    }
}

// The durations output, when it is float32, flattened; std::nullopt when it
// is not a tensor or has another dtype. Durations are optional
// ([runtime_feed].durations_dtype_policy = "warn-and-ignore"): a non-float32
// durations output does not fail the synthesis, it is treated as absent (no
// phoneme timing, no duration-based trim) with one warning per synthesis.
static std::function<void(const std::string&)> g_durationsWarningHandler;

void setDurationsWarningHandler(std::function<void(const std::string& warning)> handler) {
    g_durationsWarningHandler = std::move(handler);
}

static std::optional<std::vector<float>> float32Durations(const Ort::Value& tensor) {
    if (!tensor.IsTensor()) {
        return std::nullopt;
    }
    const auto info = tensor.GetTensorTypeAndShapeInfo();
    const auto type = info.GetElementType();
    if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const std::string warning =
            std::string("piper-plus: durations: wrong-dtype (durations is ") +
            onnxElementTypeName(type) +
            ", expected float32; treated as absent: no phoneme timing, no duration-based trim)";
        if (g_durationsWarningHandler) {
            g_durationsWarningHandler(warning);
        } else {
            spdlog::warn("{}", warning);
        }
        return std::nullopt;
    }
    const float* data = tensor.GetTensorData<float>();
    return std::vector<float>(data, data + info.GetElementCount());
}

// The caller's speaker embedding must have the width resolved at load
// (ModelSession::speakerEmbeddingDim); docs/spec/inference-input-contract.toml
// [speaker_embedding.error_codes] wrong-dim. A wrong length is an error rather
// than a silent zero fallback (mask 0) or an ORT shape error; the CLI fits its
// --speaker-embedding file with fitSpeakerEmbeddingForModel() (main.cpp)
// before it gets here. A model without the input (width 0) ignores it (the
// CLI warns). std::invalid_argument: a caller error, which the C API reports
// as PIPER_PLUS_ERR_INVALID_ARG and the CLI as one line.
void checkSpeakerEmbeddingWidth(const std::vector<float>& embedding, const ModelSession& session) {
    if (embedding.empty() || session.speakerEmbeddingDim <= 0) return;
    if (static_cast<int64_t>(embedding.size()) != session.speakerEmbeddingDim) {
        throw std::invalid_argument("piper-plus: speaker_embedding: wrong-dim (got " +
                                    std::to_string(embedding.size()) +
                                    " values, the speaker_embedding input is " +
                                    std::to_string(session.speakerEmbeddingDim) + " wide)");
    }
}

void checkSpeakerId(int64_t speakerId, const ModelConfig& modelConfig) {
    if (speakerId < 0) {
        throw std::invalid_argument("piper-plus: speaker_id: out-of-range (got " +
                                    std::to_string(speakerId) + "; a speaker id is >= 0)");
    }
    if (modelConfig.numSpeakers > 1 && speakerId >= modelConfig.numSpeakers) {
        throw std::invalid_argument("piper-plus: speaker_id: out-of-range (got " +
                                    std::to_string(speakerId) + "; expected [0, " +
                                    std::to_string(modelConfig.numSpeakers) + "))");
    }
}

namespace {
// The voices already told that they synthesize without a speaker embedding
// (inference-input-contract.toml [speaker_embedding.no_embedding_warning]: at
// most once per loaded voice, through spdlog so --quiet silences it; it used
// to go to std::cerr for every synthesis). Keyed by the session's address
// rather than a new ModelSession field, so the struct's layout stays as it is.
std::mutex g_noEmbeddingWarnedMutex;
std::set<const ModelSession*> g_noEmbeddingWarned;

void warnNoEmbeddingOnce(const ModelSession& session) {
    {
        std::lock_guard<std::mutex> lock(g_noEmbeddingWarnedMutex);
        if (!g_noEmbeddingWarned.insert(&session).second) return;
    }
    spdlog::warn("Model expects 'speaker_embedding' but none provided; using zero vector");
}
}  // namespace

// Buffers (phonemeIdsBuf, etc.) are written by this function and MUST remain
// alive until after session.onnx.Run() returns, because Ort::Value::CreateTensor
// holds a raw pointer into them.
//
// Returns: { vector<Ort::Value>, vector<const char*> inputNames }
static std::pair<std::vector<Ort::Value>, std::vector<const char *>>
buildInputTensors(
    const InferenceInputs &inputs,
    const ModelSession &session,
    Ort::MemoryInfo &memoryInfo,
    // Caller-owned buffers — kept alive until Run() completes
    std::vector<int64_t> &phonemeIdsBuf,
    std::vector<int64_t> &phonemeIdLengthsBuf,
    std::vector<float>   &scalesBuf,
    std::vector<int64_t> &sidBuf,
    std::vector<int64_t> &lidBuf,
    std::vector<int64_t> &prosodyBuf,
    std::vector<float>   &speakerEmbeddingBuf,
    std::vector<int64_t> &speakerEmbeddingMaskBuf,
    std::vector<float>   &speakerEmbBuf) {
    checkSpeakerEmbeddingWidth(inputs.speakerEmbedding, session);

    // ---- phoneme ids ----
    phonemeIdsBuf = inputs.phonemeIds;  // copy
    const int64_t numPhonemes = static_cast<int64_t>(phonemeIdsBuf.size());

    phonemeIdLengthsBuf = {numPhonemes};
    scalesBuf = {inputs.noiseScale, inputs.lengthScale, inputs.noiseW};

    std::vector<Ort::Value> tensors;
    std::vector<const char*> names;

    // input (phoneme ids)
    std::vector<int64_t> phonemeIdsShape{1, numPhonemes};
    names.push_back("input");
    tensors.push_back(
        Ort::Value::CreateTensor<int64_t>(memoryInfo, phonemeIdsBuf.data(), phonemeIdsBuf.size(),
                                          phonemeIdsShape.data(), phonemeIdsShape.size()));

    // input_lengths
    std::vector<int64_t> phonemeIdLengthsShape{static_cast<int64_t>(phonemeIdLengthsBuf.size())};
    names.push_back("input_lengths");
    tensors.push_back(Ort::Value::CreateTensor<int64_t>(
        memoryInfo, phonemeIdLengthsBuf.data(), phonemeIdLengthsBuf.size(),
        phonemeIdLengthsShape.data(), phonemeIdLengthsShape.size()));

    // scales
    std::vector<int64_t> scalesShape{static_cast<int64_t>(scalesBuf.size())};
    names.push_back("scales");
    tensors.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, scalesBuf.data(), scalesBuf.size(), scalesShape.data(), scalesShape.size()));

    // sid (speaker id)
    if (session.hasMultiSpeaker) {
        sidBuf = {inputs.speakerId.value_or(0)};
        std::vector<int64_t> sidShape{static_cast<int64_t>(sidBuf.size())};
        names.push_back("sid");
        tensors.push_back(Ort::Value::CreateTensor<int64_t>(
            memoryInfo, sidBuf.data(), sidBuf.size(), sidShape.data(), sidShape.size()));
    }

  // lid (language id)
  if (session.hasLidInput) {
    lidBuf = {inputs.languageId.value_or(0)};
    std::vector<int64_t> lidShape{static_cast<int64_t>(lidBuf.size())};
    names.push_back("lid");
    tensors.push_back(Ort::Value::CreateTensor<int64_t>(
        memoryInfo, lidBuf.data(), lidBuf.size(),
        lidShape.data(), lidShape.size()));
  }

  // speaker_embedding (zero-shot TTS, CSM path: hasSpeakerEmbedding).
  // Distinct from the VITS Issue #426 path below (hasSpeakerEmbeddingInput).
  // Both feed vectors of session.speakerEmbeddingDim, resolved at load.
  if (session.hasSpeakerEmbedding) {
      if (inputs.speakerEmbedding.empty()) {
          warnNoEmbeddingOnce(session);
          speakerEmbBuf.assign(static_cast<size_t>(session.speakerEmbeddingDim), 0.0f);
      } else {
          speakerEmbBuf = inputs.speakerEmbedding;  // copy
      }
    std::vector<int64_t> speakerEmbShape{1, static_cast<int64_t>(speakerEmbBuf.size())};
    names.push_back("speaker_embedding");
    tensors.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, speakerEmbBuf.data(), speakerEmbBuf.size(),
        speakerEmbShape.data(), speakerEmbShape.size()));
  }

  // prosody_features
  if (session.hasProsodyInput) {
    std::vector<int64_t> prosodyShape{1, numPhonemes, 3};
    const auto expectedSize = static_cast<size_t>(numPhonemes) * 3;
    if (!inputs.prosodyFeatures.empty() &&
        inputs.prosodyFeatures.size() == expectedSize) {
      prosodyBuf = inputs.prosodyFeatures;  // copy
    } else {
      prosodyBuf.assign(expectedSize, 0);
    }
    names.push_back("prosody_features");
    tensors.push_back(Ort::Value::CreateTensor<int64_t>(
        memoryInfo, prosodyBuf.data(), prosodyBuf.size(),
        prosodyShape.data(), prosodyShape.size()));
  }

  // speaker_embedding + speaker_embedding_mask (Issue #426).
  // MB-iSTFT-VITS2 + Voice Cloning exports declare these unconditionally.
  // When `inputs.speakerEmbedding` is non-empty (its width was checked above),
  // it is fed with mask=1 → voice cloning path active.
  // Otherwise feed zero embedding + mask=0 → model falls back to emb_g(sid).
  // The mask is fed whenever the graph declares it, also without a
  // speaker_embedding input (hasSpeakerEmbeddingMask), as the Rust, Go, C# and
  // npm runtimes do: 1 when the caller gives an embedding, else 0.
  const bool haveProvidedEmb = !inputs.speakerEmbedding.empty();
  if (session.hasSpeakerEmbeddingInput) {
      const int64_t embDim = session.speakerEmbeddingDim;
      if (haveProvidedEmb) {
          speakerEmbeddingBuf = inputs.speakerEmbedding;  // copy
      } else {
          speakerEmbeddingBuf.assign(static_cast<size_t>(embDim), 0.0f);
      }
    std::vector<int64_t> embShape{1, embDim};
    names.push_back("speaker_embedding");
    tensors.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, speakerEmbeddingBuf.data(), speakerEmbeddingBuf.size(),
        embShape.data(), embShape.size()));
  }
  if (session.hasSpeakerEmbeddingInput || session.hasSpeakerEmbeddingMask) {
      speakerEmbeddingMaskBuf = {haveProvidedEmb ? int64_t{1} : int64_t{0}};
      std::vector<int64_t> maskShape{1, 1};
      names.push_back("speaker_embedding_mask");
      tensors.push_back(Ort::Value::CreateTensor<int64_t>(
          memoryInfo, speakerEmbeddingMaskBuf.data(), speakerEmbeddingMaskBuf.size(),
          maskShape.data(), maskShape.size()));
  }

  return {std::move(tensors), std::move(names)};
}

namespace {
// ORT Run() calls made by synthesize() / synthesizeFloat() (issue #1089).
// Warmup runs are counted apart, by g_warmupRunCount.
std::atomic<std::uint64_t> g_synthesisRunCount{0};
// Test hook (issue #1422), see setSynthesisRunObserver.
std::function<void(const SynthesisRunInputs&)> g_synthesisRunObserver;

void notifySynthesisRun(const std::vector<PhonemeId>& phonemeIds, int64_t languageId,
                        const std::vector<int64_t>* prosodyFeatures) {
    if (g_synthesisRunObserver) {
        g_synthesisRunObserver(SynthesisRunInputs{
            std::vector<int64_t>(phonemeIds.begin(), phonemeIds.end()), languageId,
            prosodyFeatures ? *prosodyFeatures : std::vector<int64_t>{}});
    }
}
}  // namespace

std::uint64_t synthesisRunCount() { return g_synthesisRunCount.load(); }

namespace {
// Test hook and --debug log of the conditioning inputs handed to Run(), see
// setConditioningFeedObserver.
std::function<void(const std::string&, const ConditioningFeed&)> g_conditioningFeedObserver;

ConditioningFeed readConditioningFeed(const std::vector<const char*>& names,
                                      const std::vector<Ort::Value>& tensors) {
    ConditioningFeed feed;
    for (std::size_t i = 0; i < names.size() && i < tensors.size(); ++i) {
        const std::string name(names[i]);
        if (name != "sid" && name != "lid" && name != "speaker_embedding" &&
            name != "speaker_embedding_mask") {
            continue;
        }
        const auto info = tensors[i].GetTensorTypeAndShapeInfo();
        FedTensor fed;
        fed.shape = info.GetShape();
        const std::size_t count = info.GetElementCount();
        if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            fed.dtype = "int64";
            const auto* data = tensors[i].GetTensorData<int64_t>();
            fed.ints.assign(data, data + count);
        } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            fed.dtype = "float32";
            const auto* data = tensors[i].GetTensorData<float>();
            fed.floats.assign(data, data + count);
        } else {
            fed.dtype = onnxElementTypeName(info.GetElementType());
        }
        feed.emplace(name, std::move(fed));
    }
    return feed;
}

void notifyConditioningFeed(const char* stage, const std::vector<const char*>& names,
                            const std::vector<Ort::Value>& tensors) {
    const bool logIt = spdlog::should_log(spdlog::level::debug);
    if (!g_conditioningFeedObserver && !logIt) {
        return;
    }
    const auto feed = readConditioningFeed(names, tensors);
    if (logIt) {
        spdlog::debug("ORT feed ({}): {}", stage, conditioningFeedJson(feed));
    }
    if (g_conditioningFeedObserver) {
        g_conditioningFeedObserver(stage, feed);
    }
}
}  // namespace

void setConditioningFeedObserver(
    std::function<void(const std::string& stage, const ConditioningFeed& feed)> observer) {
    g_conditioningFeedObserver = std::move(observer);
}

ConditioningFeed conditioningFeedOf(const InferenceInputs& inputs, const ModelSession& session) {
    auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator,
                                                 OrtMemType::OrtMemTypeDefault);
    std::vector<int64_t> phonemeIdsBuf, phonemeIdLengthsBuf, sidBuf, lidBuf, prosodyBuf,
        speakerEmbeddingMaskBuf;
    std::vector<float> scalesBuf, speakerEmbeddingBuf, speakerEmbBuf;
    auto [tensors, names] = buildInputTensors(
        inputs, session, memoryInfo, phonemeIdsBuf, phonemeIdLengthsBuf, scalesBuf, sidBuf, lidBuf,
        prosodyBuf, speakerEmbeddingBuf, speakerEmbeddingMaskBuf, speakerEmbBuf);
    return readConditioningFeed(names, tensors);
}

std::string conditioningFeedJson(const ConditioningFeed& feed) {
    json out = json::object();
    for (const auto& [name, fed] : feed) {
        json t;
        t["dtype"] = fed.dtype;
        t["shape"] = fed.shape;
        if (fed.dtype == "int64") {
            t["values"] = fed.ints;
        } else {
            t["values"] = fed.floats;
        }
        out[name] = std::move(t);
    }
    return out.dump();
}

void setSynthesisRunObserver(std::function<void(const SynthesisRunInputs&)> observer) {
    g_synthesisRunObserver = std::move(observer);
}

// Phoneme ids to WAV audio
void synthesize(std::vector<PhonemeId> &phonemeIds,
                SynthesisConfig &synthesisConfig, ModelSession &session,
                std::vector<int16_t> &audioBuffer, SynthesisResult &result,
                Voice *voice = nullptr,
                std::vector<int64_t> *prosodyFeatures = nullptr) {
  spdlog::debug("Synthesizing audio for {} phoneme id(s)", phonemeIds.size());

  auto memoryInfo = Ort::MemoryInfo::CreateCpu(
      OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);

  // lid: the caller's language id, else 0 (docs/spec/onnx-io-signature.toml
  // [runtime_feed].lid). Not bounded by the config's num_languages, which may
  // be missing or smaller than the graph's language table: the graph decides.
  // Only a negative id, which no graph has, is replaced by 0.
  auto lid = synthesisConfig.languageId.value_or(0);
  if (lid < 0) {
      spdlog::warn("Language ID {} is negative, using 0", lid);
      lid = 0;
  }

  // --- Strategy A+B: Short-text mitigation ---
  const auto originalLen = static_cast<int>(phonemeIds.size());
  // The pre-padding ids, for notifySynthesisRun. The timing walk uses the
  // PADDED ids: the durations output is for what the model was fed (#689).
  const std::vector<PhonemeId> originalPhonemeIds(phonemeIds);
  int frontPad = 0;
  int backPad = 0;
  bool wasPadded = padPhonemeIds(phonemeIds, SHORT_TEXT_PAD_ID, &frontPad, &backPad);

  // Strategy B: Dynamic Scales Adjustment (trim_helpers.hpp)
  float effectiveNoiseScale = synthesisConfig.noiseScale;
  float effectiveNoiseW = synthesisConfig.noiseW;
  const float ratio = applyShortTextScales(originalLen, effectiveNoiseScale, effectiveNoiseW);
  if (ratio >= 0.0f) {
      spdlog::debug(
          "Short-text dynamic scales: ratio={:.3f}, "
          "noiseScale={:.4f}, noiseW={:.4f}",
          ratio, effectiveNoiseScale, effectiveNoiseW);
  }

  // Populate InferenceInputs from the existing parameters
  InferenceInputs inputs;
  inputs.phonemeIds.assign(phonemeIds.begin(), phonemeIds.end());
  inputs.noiseScale       = effectiveNoiseScale;
  inputs.lengthScale      = synthesisConfig.lengthScale;
  inputs.noiseW           = effectiveNoiseW;
  inputs.speakerId        = static_cast<int64_t>(synthesisConfig.speakerId.value_or(0));
  inputs.languageId       = static_cast<int64_t>(lid);
  // Voice cloning / zero-shot TTS: forward provided speaker embedding (if any).
  // Unwrap optional to plain vector; empty vector signals "use mask=0 fallback".
  if (synthesisConfig.speakerEmbedding.has_value()) {
    inputs.speakerEmbedding = *synthesisConfig.speakerEmbedding;
  }
  if (prosodyFeatures) {
    inputs.prosodyFeatures = *prosodyFeatures;
    // Zero rows for the Strategy A pad ids, or the length no longer matches
    // and buildInputTensors drops the prosody (Issue #1086).
    if (wasPadded) {
        padProsodyFlat(inputs.prosodyFeatures, static_cast<std::size_t>(originalLen), frontPad,
                       backPad);
    }
  }

  // Buffers must outlive the Run() call
  std::vector<int64_t> phonemeIdsBuf, phonemeIdLengthsBuf, sidBuf, lidBuf, prosodyBuf;
  std::vector<float> scalesBuf, speakerEmbeddingBuf, speakerEmbBuf;
  std::vector<int64_t> speakerEmbeddingMaskBuf;

  auto [inputTensors, inputNamesVec] = buildInputTensors(
      inputs, session, memoryInfo,
      phonemeIdsBuf, phonemeIdLengthsBuf, scalesBuf,
      sidBuf, lidBuf, prosodyBuf,
      speakerEmbeddingBuf, speakerEmbeddingMaskBuf, speakerEmbBuf);

  // Output names
  std::vector<const char *> outputNamesVec;
  outputNamesVec.push_back("output");
  if (session.hasDurationOutput) {
    outputNamesVec.push_back("durations");
  }

  // hop_size for the durations-based Strategy A trim.
  const int hopSize = resolveHopSize(voice);

  notifyConditioningFeed("synthesis", inputNamesVec, inputTensors);
  requireAudioOutput(session);

  // Infer
  auto startTime = std::chrono::steady_clock::now();
  auto outputTensors = session.onnx.Run(
      Ort::RunOptions{nullptr}, inputNamesVec.data(), inputTensors.data(),
      inputTensors.size(), outputNamesVec.data(), outputNamesVec.size());
  ++g_synthesisRunCount;
  notifySynthesisRun(originalPhonemeIds, inputs.languageId.value_or(0), prosodyFeatures);
  auto endTime = std::chrono::steady_clock::now();

  if (outputTensors.empty() || (!outputTensors.front().IsTensor())) {
    throw std::runtime_error("Invalid output tensors");
  }
  auto inferDuration = std::chrono::duration<double>(endTime - startTime);
  result.inferSeconds = inferDuration.count();

  const float* audio = float32AudioData(outputTensors.front());
  auto audioShape =
      outputTensors.front().GetTensorTypeAndShapeInfo().GetShape();
  int64_t audioCount = audioShape[audioShape.size() - 1];

  result.audioSeconds = (double)audioCount / (double)synthesisConfig.sampleRate;
  result.realTimeFactor = 0.0;
  if (result.audioSeconds > 0) {
    result.realTimeFactor = result.inferSeconds / result.audioSeconds;
  }
  spdlog::debug("Synthesized {} second(s) of audio in {} second(s)",
                result.audioSeconds, result.inferSeconds);

  // Extract durations BEFORE post-trim so the precise trimmer can use them.
  // outputTensors[1] is "durations": the outputs are requested by name.
  std::vector<float> paddedDurations;
  bool haveDurations = false;
  if (session.hasDurationOutput && outputTensors.size() >= 2) {
      if (auto durations = float32Durations(outputTensors[1])) {
          paddedDurations = std::move(*durations);
          haveDurations = true;
      }
  }

  // Peak-normalise the WHOLE model output to int16 (Issue #1084: the float32
  // rule every runtime shares, see audio_int16.hpp), then post-trim it:
  // Strategy A (durations-based, or RMS without durations, issue #356) for
  // padded input, the EOS-region drop of Issue #499 otherwise. Nothing is
  // re-normalised after the cut (trim_helpers.hpp appendUnitAsInt16). This is
  // an APPENDING api -- callers accumulate several units into one buffer --
  // so remember where this call's samples start (issue #652); the trim is
  // scoped to them.
  const std::size_t audioBase = audioBuffer.size();
  const std::size_t frontTrimSamples = appendUnitAsInt16(
      audio, static_cast<std::size_t>(audioCount), haveDurations ? &paddedDurations : nullptr,
      wasPadded, frontPad, backPad, hopSize, audioBuffer);

  if (wasPadded || haveDurations) {
      // Measure what THIS call left behind, not the whole accumulated buffer:
      // callers add these values up per phrase (issue #654).
      result.audioSeconds = static_cast<double>(audioBuffer.size() - audioBase) /
                            static_cast<double>(synthesisConfig.sampleRate);
      if (result.audioSeconds > 0) {
          result.realTimeFactor = result.inferSeconds / result.audioSeconds;
      }
  }

  // Extract phoneme timing information.
  //
  // The ids MUST be the padded sequence, not `originalPhonemeIds`: the walk
  // pairs durations[i] with phonemeIds[i], and `paddedDurations` came back
  // from a model that was fed the PADDED ids. The padded layout is
  // [BOS, pad x frontPad, ...body..., pad x backPad, EOS], so pairing it with
  // the pre-padding sequence shifts the body by `frontPad` and every real
  // phoneme is handed a pad's duration (issue #689). The old comment claimed
  // pre-padding ids let "callers see indices aligned with their input", but
  // an index that points at the wrong duration is not alignment.
  //
  // The walk counts positions in the MODEL's audio, but the caller receives
  // that audio after the post-trim above, which cut `frontTrimSamples` from
  // its start (BOS + front pads of Strategy A). The walk starts that far
  // before 0 so the entries point into the delivered audio; without it a
  // padded short sentence read 19-85 ms late (issue #1447,
  // docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset]).
  if (haveDurations && voice != nullptr) {
      // The names skip the phoneme_id_aliases keys (withoutAliasKeys).
      result.phonemeTimings =
          extractTimingsFromDurations(paddedDurations, phonemeIds,
                                      withoutAliasKeys(voice->phonemizeConfig.phonemeIdMap,
                                                       voice->phonemizeConfig.phonemeIdAliases),
                                      hopSize, voice->synthesisConfig.sampleRate,
                                      voice->phonemizeConfig.phonemeType, frontTrimSamples);
      result.hasTimingInfo = true;
      spdlog::debug("Extracted timing for {} phonemes", result.phonemeTimings.size());
  }

  // Clean up
  for (std::size_t i = 0; i < outputTensors.size(); i++) {
    Ort::detail::OrtRelease(outputTensors[i].release());
  }

  for (std::size_t i = 0; i < inputTensors.size(); i++) {
    Ort::detail::OrtRelease(inputTensors[i].release());
  }
}

// Float32 variant of synthesize — outputs normalized [-1.0, 1.0] samples
// instead of converting to int16.
void synthesizeFloat(std::vector<PhonemeId> &phonemeIds,
                     SynthesisConfig &synthesisConfig, ModelSession &session,
                     std::vector<float> &audioBuffer, SynthesisResult &result,
                     Voice *voice = nullptr,
                     std::vector<int64_t> *prosodyFeatures = nullptr) {
  spdlog::debug("Synthesizing audio (float32) for {} phoneme id(s)", phonemeIds.size());

  auto memoryInfo = Ort::MemoryInfo::CreateCpu(
      OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);

  // lid: the caller's language id, else 0 (docs/spec/onnx-io-signature.toml
  // [runtime_feed].lid). Not bounded by the config's num_languages, which may
  // be missing or smaller than the graph's language table: the graph decides.
  // Only a negative id, which no graph has, is replaced by 0.
  auto lid = synthesisConfig.languageId.value_or(0);
  if (lid < 0) {
      spdlog::warn("Language ID {} is negative, using 0", lid);
      lid = 0;
  }

  // --- Strategy A+B: Short-text mitigation ---
  const auto originalLen = static_cast<int>(phonemeIds.size());
  // The pre-padding ids, for notifySynthesisRun. The timing walk uses the
  // PADDED ids: the durations output is for what the model was fed (#689).
  const std::vector<PhonemeId> originalPhonemeIds(phonemeIds);
  int frontPad = 0;
  int backPad = 0;
  bool wasPadded = padPhonemeIds(phonemeIds, SHORT_TEXT_PAD_ID, &frontPad, &backPad);

  // Strategy B: Dynamic Scales Adjustment (trim_helpers.hpp)
  float effectiveNoiseScale = synthesisConfig.noiseScale;
  float effectiveNoiseW = synthesisConfig.noiseW;
  const float ratio = applyShortTextScales(originalLen, effectiveNoiseScale, effectiveNoiseW);
  if (ratio >= 0.0f) {
      spdlog::debug(
          "Short-text dynamic scales (float): ratio={:.3f}, "
          "noiseScale={:.4f}, noiseW={:.4f}",
          ratio, effectiveNoiseScale, effectiveNoiseW);
  }

  // hop_size for the durations-based Strategy A trim.
  const int hopSize = resolveHopSize(voice);

  // Populate InferenceInputs from the existing parameters
  InferenceInputs inputs;
  inputs.phonemeIds.assign(phonemeIds.begin(), phonemeIds.end());
  inputs.noiseScale       = effectiveNoiseScale;
  inputs.lengthScale      = synthesisConfig.lengthScale;
  inputs.noiseW           = effectiveNoiseW;
  inputs.speakerId        = static_cast<int64_t>(synthesisConfig.speakerId.value_or(0));
  inputs.languageId       = static_cast<int64_t>(lid);
  // Voice cloning / zero-shot TTS: forward provided speaker embedding (if any).
  // Unwrap optional to plain vector; empty vector signals "use mask=0 fallback".
  if (synthesisConfig.speakerEmbedding.has_value()) {
    inputs.speakerEmbedding = *synthesisConfig.speakerEmbedding;
  }
  if (prosodyFeatures) {
    inputs.prosodyFeatures = *prosodyFeatures;
    // Zero rows for the Strategy A pad ids, or the length no longer matches
    // and buildInputTensors drops the prosody (Issue #1086).
    if (wasPadded) {
        padProsodyFlat(inputs.prosodyFeatures, static_cast<std::size_t>(originalLen), frontPad,
                       backPad);
    }
  }

  // Buffers must outlive the Run() call
  std::vector<int64_t> phonemeIdsBuf, phonemeIdLengthsBuf, sidBuf, lidBuf, prosodyBuf;
  std::vector<float> scalesBuf, speakerEmbeddingBuf, speakerEmbBuf;
  std::vector<int64_t> speakerEmbeddingMaskBuf;

  auto [inputTensors, inputNamesVec] = buildInputTensors(
      inputs, session, memoryInfo,
      phonemeIdsBuf, phonemeIdLengthsBuf, scalesBuf,
      sidBuf, lidBuf, prosodyBuf,
      speakerEmbeddingBuf, speakerEmbeddingMaskBuf, speakerEmbBuf);

  // Output names
  std::vector<const char *> outputNamesVec;
  outputNamesVec.push_back("output");
  if (session.hasDurationOutput) {
    outputNamesVec.push_back("durations");
  }

  notifyConditioningFeed("synthesis", inputNamesVec, inputTensors);
  requireAudioOutput(session);

  // Infer
  auto startTime = std::chrono::steady_clock::now();
  auto outputTensors = session.onnx.Run(
      Ort::RunOptions{nullptr}, inputNamesVec.data(), inputTensors.data(),
      inputTensors.size(), outputNamesVec.data(), outputNamesVec.size());
  ++g_synthesisRunCount;
  notifySynthesisRun(originalPhonemeIds, inputs.languageId.value_or(0), prosodyFeatures);
  auto endTime = std::chrono::steady_clock::now();

  if (outputTensors.empty() || (!outputTensors.front().IsTensor())) {
    throw std::runtime_error("Invalid output tensors");
  }
  auto inferDuration = std::chrono::duration<double>(endTime - startTime);
  result.inferSeconds = inferDuration.count();

  const float* audio = float32AudioData(outputTensors.front());
  auto audioShape =
      outputTensors.front().GetTensorTypeAndShapeInfo().GetShape();
  int64_t audioCount = audioShape[audioShape.size() - 1];

  result.audioSeconds = (double)audioCount / (double)synthesisConfig.sampleRate;
  result.realTimeFactor = 0.0;
  if (result.audioSeconds > 0) {
    result.realTimeFactor = result.inferSeconds / result.audioSeconds;
  }
  spdlog::debug("Synthesized {} second(s) of audio in {} second(s)",
                result.audioSeconds, result.inferSeconds);

  // Extract durations BEFORE post-trim so the precise trimmer can use them.
  // outputTensors[1] is "durations": the outputs are requested by name.
  std::vector<float> paddedDurations;
  bool haveDurations = false;
  if (session.hasDurationOutput && outputTensors.size() >= 2) {
      if (auto durations = float32Durations(outputTensors[1])) {
          paddedDurations = std::move(*durations);
          haveDurations = true;
      }
  }

  // Normalise the WHOLE model output to [-1.0, 1.0] by its peak, then
  // post-trim it at the same samples as the int16 path (the RMS decision is
  // made on the int16 synthesize() would write). The floats go to the caller
  // as they are (trim_helpers.hpp appendUnitAsNormalisedFloat). This is an
  // APPENDING api, so record where this call's samples start: the post-trim
  // and the audioSeconds report below must both be scoped to
  // [audioBase, size) (issues #654 / #655).
  const std::size_t audioBase = audioBuffer.size();
  const std::size_t frontTrimSamples = appendUnitAsNormalisedFloat(
      audio, static_cast<std::size_t>(audioCount), haveDurations ? &paddedDurations : nullptr,
      wasPadded, frontPad, backPad, hopSize, audioBuffer);

  if (wasPadded || haveDurations) {
      result.audioSeconds = static_cast<double>(audioBuffer.size() - audioBase) /
                            static_cast<double>(synthesisConfig.sampleRate);
      if (result.audioSeconds > 0) {
          result.realTimeFactor = result.inferSeconds / result.audioSeconds;
      }
  }

  // Extract phoneme timing information from the durations read above
  // (absent when the durations output is not float32).
  if (haveDurations && voice != nullptr) {
      // Reuses the function-scope hopSize resolved above; re-declaring it
      // here would shadow it (CodeQL cpp/declaration-hides-variable) and
      // recompute the identical value.
      // Padded ids and the front cut, for the same reasons as the int16
      // path above (#689, #1447).
      // The names skip the phoneme_id_aliases keys (withoutAliasKeys).
      result.phonemeTimings =
          extractTimingsFromDurations(paddedDurations, phonemeIds,
                                      withoutAliasKeys(voice->phonemizeConfig.phonemeIdMap,
                                                       voice->phonemizeConfig.phonemeIdAliases),
                                      hopSize, voice->synthesisConfig.sampleRate,
                                      voice->phonemizeConfig.phonemeType, frontTrimSamples);
      result.hasTimingInfo = true;

      spdlog::debug("Extracted timing for {} phonemes", result.phonemeTimings.size());
  }

  // Clean up
  for (std::size_t i = 0; i < outputTensors.size(); i++) {
    Ort::detail::OrtRelease(outputTensors[i].release());
  }

  for (std::size_t i = 0; i < inputTensors.size(); i++) {
    Ort::detail::OrtRelease(inputTensors[i].release());
  }
}

// ----------------------------------------------------------------------------

// Phonemize text and synthesize audio
// The EOS of sentence `sentenceIdx` of a phonemizeText() result.
static Phoneme sentenceEosAt(const PhonemizeResult& phonResult, std::size_t sentenceIdx) {
    return sentenceIdx < phonResult.eos.size() ? phonResult.eos[sentenceIdx] : U'$';
}

// Index of the last phrase with phonemes: the one the sentence's EOS ends.
static std::size_t lastNonEmptyPhrase(
    const std::vector<std::shared_ptr<std::vector<Phoneme>>>& phrases) {
    for (std::size_t i = phrases.size(); i > 0; --i) {
        if (!phrases[i - 1]->empty()) {
            return i - 1;
        }
    }
    return 0;
}

// Flat [a1, a2, a3] per phoneme ID. Each ID gets the prosody of the phoneme
// it came from (`idSource` from phonemes_to_ids, offset by the phrase's
// first phoneme in the sentence); BOS, PAD and EOS get zeros, as
// _post_process_ids pairs them (Issue #1067). Used for every phoneme type:
// openjtalk writes its BOS, EOS and marks as phonemes with zero rows, so
// its IDs take the rows by position, as piper_train.preprocess pairs them,
// and a phrase after the first takes the rows of its own phonemes.
std::vector<int64_t> prosodyForIds(const std::vector<std::ptrdiff_t>& idSource,
                                   const std::vector<ProsodyFeature>& prosody,
                                   std::size_t phraseStart) {
    std::vector<int64_t> flat(idSource.size() * 3, 0);
    for (std::size_t i = 0; i < idSource.size(); ++i) {
        if (idSource[i] < 0) {
            continue;
        }
        const std::size_t p = phraseStart + static_cast<std::size_t>(idSource[i]);
        if (p >= prosody.size()) {
            continue;
        }
        flat[i * 3 + 0] = prosody[p].a1;
        flat[i * 3 + 1] = prosody[p].a2;
        flat[i * 3 + 2] = prosody[p].a3;
    }
    return flat;
}

void textToAudio(PiperConfig &config, Voice &voice, std::string text,
                 std::vector<int16_t> &audioBuffer, SynthesisResult &result,
                 const std::function<void()> &audioCallback,
                 const std::vector<ProsodyFeature> *externalProsody) {

  // Entry reset of the timing fields only (issue #652). main.cpp reuses one
  // SynthesisResult for every stdin line and rewrites the timing file per
  // line, so appending without this would emit line1+line2+... on the last
  // line. audioSeconds / inferSeconds are deliberately NOT reset: their
  // cross-call accumulation is the existing per-line RTF semantics.
  result.phonemeTimings.clear();
  result.hasTimingInfo = false;

  const std::size_t sentenceSilenceSamples =
      plainSentenceSilenceSamples(voice.synthesisConfig.sentenceSilenceSeconds,
                                  voice.synthesisConfig.sampleRate, voice.synthesisConfig.channels);

  // Phonemize text (pure -- does not modify voice).
  PhonemizeResult phonResult;
  phonemizeText(voice, text, phonResult, externalProsody);
  auto &phonemes = phonResult.phonemes;
  auto &allProsodyFeatures = phonResult.prosody;
  bool useProsody = !allProsodyFeatures.empty();

  // Apply auto-detected language only if the caller did not explicitly set one.
  if (!voice.synthesisConfig.languageId.has_value() &&
      phonResult.detectedLanguageId.has_value()) {
    voice.synthesisConfig.languageId = phonResult.detectedLanguageId;
  }

  // Interleaved PCM samples already emitted into the caller's buffer (unit
  // audio + inter-phrase silence + inter-sentence silence). Declared at
  // function scope so it survives the per-sentence audioBuffer.clear() that
  // runs when an audioCallback is installed.
  std::size_t emittedSamples = 0;
  const int hopSize = resolveHopSize(&voice);

  // Synthesize each sentence independently.
  std::vector<PhonemeId> phonemeIds;
  std::map<Phoneme, std::size_t> missingPhonemes;
  size_t sentenceIdx = 0;
  for (auto phonemesIter = phonemes.begin(); phonemesIter != phonemes.end();
       ++phonemesIter, ++sentenceIdx) {
    std::vector<Phoneme> &sentencePhonemes = *phonemesIter;

    if (spdlog::should_log(spdlog::level::debug)) {
      // DEBUG log for phonemes in readable format
      std::string phonemesStr;
      for (auto phoneme : sentencePhonemes) {
        phonemesStr += phonemeToString(phoneme);
        phonemesStr += " ";
      }
      // Remove trailing space
      if (!phonemesStr.empty()) {
        phonemesStr.pop_back();
      }

      spdlog::debug("Converting {} phoneme(s) to ids: {}",
                    sentencePhonemes.size(), phonemesStr);
    }

    std::vector<std::shared_ptr<std::vector<Phoneme>>> phrasePhonemes;
    std::vector<SynthesisResult> phraseResults;
    std::vector<size_t> phraseSilenceSamples;

    // BOS/EOS and PAD as the model was trained (phonemeIdConfigFor, Issue
    // #1067). The sentence's EOS ends its last phrase.
    const Phoneme sentenceEos = sentenceEosAt(phonResult, sentenceIdx);

    if (voice.synthesisConfig.phonemeSilenceSeconds) {
      // Split into phrases
      std::map<Phoneme, float> &phonemeSilenceSeconds =
          *voice.synthesisConfig.phonemeSilenceSeconds;

      auto currentPhrasePhonemes = std::make_shared<std::vector<Phoneme>>();
      phrasePhonemes.push_back(currentPhrasePhonemes);

      for (auto sentencePhonemesIter = sentencePhonemes.begin();
           sentencePhonemesIter != sentencePhonemes.end();
           sentencePhonemesIter++) {
        Phoneme &currentPhoneme = *sentencePhonemesIter;
        currentPhrasePhonemes->push_back(currentPhoneme);

        if (phonemeSilenceSeconds.count(currentPhoneme) > 0) {
          // Split at phrase boundary
          phraseSilenceSamples.push_back(
              (std::size_t)(phonemeSilenceSeconds[currentPhoneme] *
                            voice.synthesisConfig.sampleRate *
                            voice.synthesisConfig.channels));

          currentPhrasePhonemes = std::make_shared<std::vector<Phoneme>>();
          phrasePhonemes.push_back(currentPhrasePhonemes);
        }
      }
    } else {
      // Use all phonemes
      phrasePhonemes.push_back(
          std::make_shared<std::vector<Phoneme>>(sentencePhonemes));
    }

    // Ensure results/samples are the same size
    while (phraseResults.size() < phrasePhonemes.size()) {
      phraseResults.emplace_back();
    }

    while (phraseSilenceSamples.size() < phrasePhonemes.size()) {
      phraseSilenceSamples.push_back(0);
    }

    // phonemes -> ids -> audio
    const std::size_t lastPhraseIdx = lastNonEmptyPhrase(phrasePhonemes);
    std::size_t nextPhraseStart = 0;
    for (size_t phraseIdx = 0; phraseIdx < phrasePhonemes.size(); phraseIdx++) {
        // An empty phrase is skipped, except when the whole sentence is empty: a
        // [[ ]] utterance with no phoneme of the model is the frame alone
        // (BOS, PAD, EOS), as PiperVoice synthesizes it (Issue #1015).
        if (phrasePhonemes[phraseIdx]->empty() && !sentencePhonemes.empty()) {
            continue;
        }
      // Index of this phrase's first phoneme in the sentence (for prosody).
      const std::size_t phraseStart = nextPhraseStart;
      nextPhraseStart += phrasePhonemes[phraseIdx]->size();
      PhonemeIdConfig idConfig = phonemeIdConfigFor(
          voice.phonemizeConfig, phraseIdx == lastPhraseIdx ? sentenceEos : U'$');
      std::vector<std::ptrdiff_t> idSource;

      // phonemes -> ids
      phonemes_to_ids(*(phrasePhonemes[phraseIdx]), idConfig, phonemeIds, missingPhonemes,
                      &idSource);
      if (spdlog::should_log(spdlog::level::debug)) {
        // DEBUG log for phoneme ids
        std::stringstream phonemeIdsStr;
        for (auto phonemeId : phonemeIds) {
          phonemeIdsStr << phonemeId << ", ";
        }

        spdlog::debug("Converted {} phoneme(s) to {} phoneme id(s): {}",
                      phrasePhonemes[phraseIdx]->size(), phonemeIds.size(),
                      phonemeIdsStr.str());
      }

      // ids -> audio
      std::vector<int64_t> *prosodyPtr = nullptr;
      std::vector<int64_t> prosodyFlat;

      if (useProsody && sentenceIdx < allProsodyFeatures.size()) {
        // Convert prosody features to flat array matching phonemeIds length
        // Format: [a1, a2, a3, a1, a2, a3, ...] for each phoneme ID
        const auto &sentenceProsody = allProsodyFeatures[sentenceIdx];

        // Prosody features are per original phoneme (before padding).

        size_t numPhonemeIds = phonemeIds.size();

        spdlog::debug("Prosody mapping: {} phonemeIds, {} prosody features, interspersePad={}",
                      phonemeIds.size(), sentenceProsody.size(),
                      voice.phonemizeConfig.interspersePad);

        // Each ID gets the prosody of the phoneme it came from, at the
        // phrase's offset in the sentence; BOS, PAD and EOS added by
        // phonemes_to_ids get zeros (as _post_process_ids pairs them).
        // OpenJTalk writes BOS/EOS/marks itself, with {0,0,0} rows, so its
        // IDs are the phrase's phonemes in order.
        prosodyFlat = prosodyForIds(idSource, sentenceProsody, phraseStart);

        prosodyPtr = &prosodyFlat;
        spdlog::debug("Using prosody features: {} phoneme IDs, {} original prosody values",
                      numPhonemeIds, sentenceProsody.size());
      }

      // Measure this unit as output-buffer growth. This relies on the
      // synthesizer APPENDING to audioBuffer (audio_int16.hpp appends).
      const std::size_t beforeSamples = audioBuffer.size();

      synthesize(phonemeIds, voice.synthesisConfig, voice.session, audioBuffer,
                 phraseResults[phraseIdx], &voice, prosodyPtr);

      const std::size_t grownSamples = audioBuffer.size() > beforeSamples
                                           ? audioBuffer.size() - beforeSamples
                                           : 0;

      // Add end of phrase silence
      for (std::size_t i = 0; i < phraseSilenceSamples[phraseIdx]; i++) {
        audioBuffer.push_back(0);
      }

      result.audioSeconds += phraseResults[phraseIdx].audioSeconds;
      result.inferSeconds += phraseResults[phraseIdx].inferSeconds;

      // Concatenate this unit's timings at the position it occupies in the
      // stream the caller receives (issue #652).
      appendUnitTimings(result, phraseResults[phraseIdx],
                        {emittedSamples, voice.synthesisConfig.sampleRate,
                         voice.synthesisConfig.channels, hopSize});
      emittedSamples += grownSamples + phraseSilenceSamples[phraseIdx];

      phonemeIds.clear();
    }

    // Add end of sentence silence
    if (sentenceSilenceSamples > 0) {
      for (std::size_t i = 0; i < sentenceSilenceSamples; i++) {
        audioBuffer.push_back(0);
      }

      emittedSamples += sentenceSilenceSamples;
    }

    if (audioCallback) {
      // Call back must copy audio since it is cleared afterwards.
      audioCallback();
      audioBuffer.clear();
    }

    phonemeIds.clear();
  }

  if (missingPhonemes.size() > 0) {
    spdlog::warn("Missing {} phoneme(s) from phoneme/id map!",
                 missingPhonemes.size());

    for (auto phonemeCount : missingPhonemes) {
      std::string phonemeStr;
      utf8::append(phonemeCount.first, std::back_inserter(phonemeStr));
      spdlog::warn("Missing \"{}\" (\\u{:04X}): {} time(s)", phonemeStr,
                   (uint32_t)phonemeCount.first, phonemeCount.second);
    }
  }

  if (result.audioSeconds > 0) {
    result.realTimeFactor = result.inferSeconds / result.audioSeconds;
  }

} /* textToAudio */

// Float32 output variant — avoids int16 intermediate conversion.
// Audio samples are normalized to [-1.0, 1.0].
void textToAudioFloat(PiperConfig &config, Voice &voice, std::string text,
                      std::vector<float> &audioBuffer, SynthesisResult &result,
                      const std::function<void()> &audioCallback,
                      const std::vector<ProsodyFeature> *externalProsody) {

  // Entry reset of the timing fields only (issue #652). main.cpp reuses one
  // SynthesisResult for every stdin line and rewrites the timing file per
  // line, so appending without this would emit line1+line2+... on the last
  // line. audioSeconds / inferSeconds are deliberately NOT reset: their
  // cross-call accumulation is the existing per-line RTF semantics.
  result.phonemeTimings.clear();
  result.hasTimingInfo = false;

  const std::size_t sentenceSilenceSamples =
      plainSentenceSilenceSamples(voice.synthesisConfig.sentenceSilenceSeconds,
                                  voice.synthesisConfig.sampleRate, voice.synthesisConfig.channels);

  // Phonemize text (pure -- does not modify voice).
  PhonemizeResult phonResult;
  phonemizeText(voice, text, phonResult, externalProsody);
  auto &phonemes = phonResult.phonemes;
  auto &allProsodyFeatures = phonResult.prosody;
  bool useProsody = !allProsodyFeatures.empty();

  // Apply auto-detected language only if the caller did not explicitly set one.
  if (!voice.synthesisConfig.languageId.has_value() &&
      phonResult.detectedLanguageId.has_value()) {
    voice.synthesisConfig.languageId = phonResult.detectedLanguageId;
  }

  // Interleaved PCM samples already emitted into the caller's buffer (unit
  // audio + inter-phrase silence + inter-sentence silence). Declared at
  // function scope so it survives the per-sentence audioBuffer.clear() that
  // runs when an audioCallback is installed.
  std::size_t emittedSamples = 0;
  const int hopSize = resolveHopSize(&voice);

  // Synthesize each sentence independently.
  std::vector<PhonemeId> phonemeIds;
  std::map<Phoneme, std::size_t> missingPhonemes;
  size_t sentenceIdx = 0;
  for (auto phonemesIter = phonemes.begin(); phonemesIter != phonemes.end();
       ++phonemesIter, ++sentenceIdx) {
    std::vector<Phoneme> &sentencePhonemes = *phonemesIter;

    if (spdlog::should_log(spdlog::level::debug)) {
      std::string phonemesStr;
      for (auto phoneme : sentencePhonemes) {
        phonemesStr += phonemeToString(phoneme);
        phonemesStr += " ";
      }
      if (!phonemesStr.empty()) {
        phonemesStr.pop_back();
      }

      spdlog::debug("Converting {} phoneme(s) to ids: {}",
                    sentencePhonemes.size(), phonemesStr);
    }

    std::vector<std::shared_ptr<std::vector<Phoneme>>> phrasePhonemes;
    std::vector<SynthesisResult> phraseResults;
    std::vector<size_t> phraseSilenceSamples;

    // BOS/EOS and PAD as the model was trained (phonemeIdConfigFor, Issue
    // #1067). The sentence's EOS ends its last phrase.
    const Phoneme sentenceEos = sentenceEosAt(phonResult, sentenceIdx);

    if (voice.synthesisConfig.phonemeSilenceSeconds) {
      std::map<Phoneme, float> &phonemeSilenceSeconds =
          *voice.synthesisConfig.phonemeSilenceSeconds;

      auto currentPhrasePhonemes = std::make_shared<std::vector<Phoneme>>();
      phrasePhonemes.push_back(currentPhrasePhonemes);

      for (auto sentencePhonemesIter = sentencePhonemes.begin();
           sentencePhonemesIter != sentencePhonemes.end();
           sentencePhonemesIter++) {
        Phoneme &currentPhoneme = *sentencePhonemesIter;
        currentPhrasePhonemes->push_back(currentPhoneme);

        if (phonemeSilenceSeconds.count(currentPhoneme) > 0) {
          phraseSilenceSamples.push_back(
              (std::size_t)(phonemeSilenceSeconds[currentPhoneme] *
                            voice.synthesisConfig.sampleRate *
                            voice.synthesisConfig.channels));

          currentPhrasePhonemes = std::make_shared<std::vector<Phoneme>>();
          phrasePhonemes.push_back(currentPhrasePhonemes);
        }
      }
    } else {
      phrasePhonemes.push_back(
          std::make_shared<std::vector<Phoneme>>(sentencePhonemes));
    }

    while (phraseResults.size() < phrasePhonemes.size()) {
      phraseResults.emplace_back();
    }

    while (phraseSilenceSamples.size() < phrasePhonemes.size()) {
      phraseSilenceSamples.push_back(0);
    }

    // phonemes -> ids -> audio
    const std::size_t lastPhraseIdx = lastNonEmptyPhrase(phrasePhonemes);
    std::size_t nextPhraseStart = 0;
    for (size_t phraseIdx = 0; phraseIdx < phrasePhonemes.size(); phraseIdx++) {
        // An empty phrase is skipped, except when the whole sentence is empty: a
        // [[ ]] utterance with no phoneme of the model is the frame alone
        // (BOS, PAD, EOS), as PiperVoice synthesizes it (Issue #1015).
        if (phrasePhonemes[phraseIdx]->empty() && !sentencePhonemes.empty()) {
            continue;
        }
      // Index of this phrase's first phoneme in the sentence (for prosody).
      const std::size_t phraseStart = nextPhraseStart;
      nextPhraseStart += phrasePhonemes[phraseIdx]->size();
      PhonemeIdConfig idConfig = phonemeIdConfigFor(
          voice.phonemizeConfig, phraseIdx == lastPhraseIdx ? sentenceEos : U'$');
      std::vector<std::ptrdiff_t> idSource;

      phonemes_to_ids(*(phrasePhonemes[phraseIdx]), idConfig, phonemeIds, missingPhonemes,
                      &idSource);
      if (spdlog::should_log(spdlog::level::debug)) {
        std::stringstream phonemeIdsStr;
        for (auto phonemeId : phonemeIds) {
          phonemeIdsStr << phonemeId << ", ";
        }

        spdlog::debug("Converted {} phoneme(s) to {} phoneme id(s): {}",
                      phrasePhonemes[phraseIdx]->size(), phonemeIds.size(),
                      phonemeIdsStr.str());
      }

      // ids -> audio (float32)
      std::vector<int64_t> *prosodyPtr = nullptr;
      std::vector<int64_t> prosodyFlat;

      if (useProsody && sentenceIdx < allProsodyFeatures.size()) {
        const auto &sentenceProsody = allProsodyFeatures[sentenceIdx];

        size_t numPhonemeIds = phonemeIds.size();

        spdlog::debug("Prosody mapping: {} phonemeIds, {} prosody features, interspersePad={}",
                      phonemeIds.size(), sentenceProsody.size(),
                      voice.phonemizeConfig.interspersePad);

        // As in textToAudio: the phrase's offset in the sentence, for every
        // phoneme type.
        prosodyFlat = prosodyForIds(idSource, sentenceProsody, phraseStart);

        prosodyPtr = &prosodyFlat;
        spdlog::debug("Using prosody features: {} phoneme IDs, {} original prosody values",
                      numPhonemeIds, sentenceProsody.size());
      }

      // Measure this unit as output-buffer growth. This relies on the
      // synthesizer APPENDING to audioBuffer (audio_int16.hpp appends).
      const std::size_t beforeSamples = audioBuffer.size();

      synthesizeFloat(phonemeIds, voice.synthesisConfig, voice.session, audioBuffer,
                      phraseResults[phraseIdx], &voice, prosodyPtr);

      const std::size_t grownSamples = audioBuffer.size() > beforeSamples
                                           ? audioBuffer.size() - beforeSamples
                                           : 0;

      // Add end of phrase silence (float 0.0)
      for (std::size_t i = 0; i < phraseSilenceSamples[phraseIdx]; i++) {
        audioBuffer.push_back(0.0f);
      }

      result.audioSeconds += phraseResults[phraseIdx].audioSeconds;
      result.inferSeconds += phraseResults[phraseIdx].inferSeconds;

      // Concatenate this unit's timings at the position it occupies in the
      // stream the caller receives (issue #652).
      appendUnitTimings(result, phraseResults[phraseIdx],
                        {emittedSamples, voice.synthesisConfig.sampleRate,
                         voice.synthesisConfig.channels, hopSize});
      emittedSamples += grownSamples + phraseSilenceSamples[phraseIdx];

      phonemeIds.clear();
    }

    // Add end of sentence silence (float 0.0)
    if (sentenceSilenceSamples > 0) {
      for (std::size_t i = 0; i < sentenceSilenceSamples; i++) {
        audioBuffer.push_back(0.0f);
      }

      emittedSamples += sentenceSilenceSamples;
    }

    if (audioCallback) {
      audioCallback();
      audioBuffer.clear();
    }

    phonemeIds.clear();
  }

  if (missingPhonemes.size() > 0) {
    spdlog::warn("Missing {} phoneme(s) from phoneme/id map!",
                 missingPhonemes.size());

    for (auto phonemeCount : missingPhonemes) {
      std::string phonemeStr;
      utf8::append(phonemeCount.first, std::back_inserter(phonemeStr));
      spdlog::warn("Missing \"{}\" (\\u{:04X}): {} time(s)", phonemeStr,
                   (uint32_t)phonemeCount.first, phonemeCount.second);
    }
  }

  if (result.audioSeconds > 0) {
    result.realTimeFactor = result.inferSeconds / result.audioSeconds;
  }

} /* textToAudioFloat */

// Phonemize text and synthesize audio to WAV file
void textToWavFile(PiperConfig &config, Voice &voice, std::string text,
                   std::ostream &audioFile, SynthesisResult &result,
                   const std::vector<ProsodyFeature> *externalProsody) {

  std::vector<int16_t> audioBuffer;
  textToAudio(config, voice, text, audioBuffer, result, NULL, externalProsody);

  // Write WAV
  auto synthesisConfig = voice.synthesisConfig;
  writeWavHeader(synthesisConfig.sampleRate, synthesisConfig.sampleWidth,
                 synthesisConfig.channels, (int32_t)audioBuffer.size(),
                 audioFile);

  audioFile.write((const char *)audioBuffer.data(),
                  sizeof(int16_t) * audioBuffer.size());

} /* textToWavFile */

// Synthesize audio directly from phoneme IDs to a WAV file. Mirrors the
// textToWavFile shape so callers can swap text→WAV for ids→WAV without
// touching the WAV header / write logic. The cross-runtime parity gate
// (docs/spec/audio-parity-contract.toml) relies on this entry point to
// match Rust / Go / C# / Python which all already accept phoneme_ids
// JSONL stdin directly.
void phonemeIdsToAudio(PiperConfig &config, Voice &voice,
                       std::vector<PhonemeId> &phonemeIds,
                       std::vector<int16_t> &audioBuffer,
                       SynthesisResult &result) {
  synthesize(phonemeIds, voice.synthesisConfig, voice.session, audioBuffer,
             result, &voice);
}

void phonemeIdsToAudio(PiperConfig& config, Voice& voice, std::vector<PhonemeId>& phonemeIds,
                       std::vector<int16_t>& audioBuffer, SynthesisResult& result,
                       const std::vector<ProsodyFeature>* prosody) {
    if (prosody == nullptr || prosody->empty()) {
        phonemeIdsToAudio(config, voice, phonemeIds, audioBuffer, result);
        return;
    }
    if (prosody->size() != phonemeIds.size()) {
        // The JSONL reader checks this when it parses the line; a library caller
        // gets the same contract code.
        throw std::invalid_argument("piper-plus: prosody_features: wrong-shape-time-dim (" +
                                    std::to_string(prosody->size()) + " rows for " +
                                    std::to_string(phonemeIds.size()) + " phoneme_ids)");
    }
    std::vector<int64_t> prosodyFlat;
    prosodyFlat.reserve(prosody->size() * 3);
    for (const auto& row : *prosody) {
        prosodyFlat.push_back(row.a1);
        prosodyFlat.push_back(row.a2);
        prosodyFlat.push_back(row.a3);
    }
    synthesize(phonemeIds, voice.synthesisConfig, voice.session, audioBuffer, result, &voice,
               &prosodyFlat);
}

void phonemeIdsToWavFile(PiperConfig &config, Voice &voice,
                         std::vector<PhonemeId> &phonemeIds,
                         std::ostream &audioFile,
                         SynthesisResult &result) {
  std::vector<int16_t> audioBuffer;
  synthesize(phonemeIds, voice.synthesisConfig, voice.session, audioBuffer,
             result, &voice);

  auto synthesisConfig = voice.synthesisConfig;
  writeWavHeader(synthesisConfig.sampleRate, synthesisConfig.sampleWidth,
                 synthesisConfig.channels, (int32_t)audioBuffer.size(),
                 audioFile);

  audioFile.write((const char *)audioBuffer.data(),
                  sizeof(int16_t) * audioBuffer.size());
} /* phonemeIdsToWavFile */

// Synthesize audio directly from phonemes
void phonemesToAudio(PiperConfig &config, Voice &voice,
                     const std::vector<Phoneme> &phonemes,
                     std::vector<int16_t> &audioBuffer,
                     SynthesisResult &result,
                     const std::function<void()> &audioCallback) {

  // Convert phonemes to IDs
  std::vector<PhonemeId> phonemeIds;
  std::map<Phoneme, std::size_t> missingPhonemes;

  // BOS/EOS and PAD as the model was trained (Issue #1067).
  PhonemeIdConfig idConfig = phonemeIdConfigFor(voice.phonemizeConfig);

  // Convert phonemes to IDs
  phonemes_to_ids(phonemes, idConfig, phonemeIds, missingPhonemes);

  // Report missing phonemes
  if (!missingPhonemes.empty()) {
    for (auto& [phoneme, count] : missingPhonemes) {
      spdlog::warn("Missing phoneme: '{}' ({})", phonemeToString(phoneme), count);
    }
  }

  // Synthesize audio
  synthesize(phonemeIds, voice.synthesisConfig, voice.session, audioBuffer, result, &voice);

  // Call the audio callback if provided
  if (audioCallback) {
    audioCallback();
  }

} /* phonemesToAudio */

// Float32 variant — accepts pre-phonemized sentence + optional prosody.
// Mirrors per-sentence body of textToAudioFloat (phoneme-silence phrase
// split, prosody flat conversion, synthesizeFloat) without phonemize step.
// Used by Phase 1 of issue #383 so synth_start can parallelize phonemize.
//
// Output layout matches textToAudioFloat's per-sentence iteration: phrase
// audio + per-phrase silence + trailing sentenceSilenceSamples. Keeping the
// trailing silence here lets synth_next emit byte-for-byte parity with
// piper_plus_synthesize (one-shot) for the same input.
void phonemesToAudioFloat(PiperConfig& config, Voice& voice,
                          const std::vector<Phoneme>& sentencePhonemes,
                          const std::vector<ProsodyFeature>* sentenceProsody,
                          std::vector<float>& audioBuffer, SynthesisResult& result,
                          const std::function<void()>& audioCallback, Phoneme sentenceEos) {
    // Entry reset of the timing fields only (issue #652), above the empty
    // guard so a reused result never carries a previous sentence's entries.
    // audioSeconds / inferSeconds are deliberately NOT reset: their cross-call
    // accumulation is the existing RTF semantics.
    result.phonemeTimings.clear();
    result.hasTimingInfo = false;

    if (sentencePhonemes.empty()) {
        return;
    }

    bool useProsody = (sentenceProsody != nullptr) && !sentenceProsody->empty() &&
                      voice.session.hasProsodyInput &&
                      usesOpenJTalk(voice.phonemizeConfig.phonemeType);

    std::vector<std::shared_ptr<std::vector<Phoneme>>> phrasePhonemes;
    std::vector<SynthesisResult> phraseResults;
    std::vector<size_t> phraseSilenceSamples;

    if (voice.synthesisConfig.phonemeSilenceSeconds) {
        std::map<Phoneme, float>& phonemeSilenceSeconds =
            *voice.synthesisConfig.phonemeSilenceSeconds;

        auto currentPhrasePhonemes = std::make_shared<std::vector<Phoneme>>();
        phrasePhonemes.push_back(currentPhrasePhonemes);

        for (auto it = sentencePhonemes.begin(); it != sentencePhonemes.end(); ++it) {
            Phoneme currentPhoneme = *it;
            currentPhrasePhonemes->push_back(currentPhoneme);

            if (phonemeSilenceSeconds.count(currentPhoneme) > 0) {
                phraseSilenceSamples.push_back((std::size_t)(phonemeSilenceSeconds[currentPhoneme] *
                                                             voice.synthesisConfig.sampleRate *
                                                             voice.synthesisConfig.channels));

                currentPhrasePhonemes = std::make_shared<std::vector<Phoneme>>();
                phrasePhonemes.push_back(currentPhrasePhonemes);
            }
        }
    } else {
        phrasePhonemes.push_back(std::make_shared<std::vector<Phoneme>>(sentencePhonemes));
    }

    while (phraseResults.size() < phrasePhonemes.size()) {
        phraseResults.emplace_back();
    }

    while (phraseSilenceSamples.size() < phrasePhonemes.size()) {
        phraseSilenceSamples.push_back(0);
    }

    std::vector<PhonemeId> phonemeIds;
    std::map<Phoneme, std::size_t> missingPhonemes;

    // Interleaved PCM samples already emitted into the caller's buffer
    // (phrase audio + inter-phrase silence). The trailing sentence silence is
    // appended after this loop and therefore enters no offset.
    std::size_t emittedSamples = 0;
    const int hopSize = resolveHopSize(&voice);

    // BOS/EOS and PAD as the model was trained (phonemeIdConfigFor, Issue
    // #1067). The sentence's EOS ends its last phrase.
    const std::size_t lastPhraseIdx = lastNonEmptyPhrase(phrasePhonemes);
    std::size_t nextPhraseStart = 0;
    for (size_t phraseIdx = 0; phraseIdx < phrasePhonemes.size(); phraseIdx++) {
        // An empty phrase is skipped, except when the whole sentence is
        // empty: the frame alone, as in textToAudio (Issue #1015).
        if (phrasePhonemes[phraseIdx]->empty() && !sentencePhonemes.empty()) {
            continue;
        }
        // Index of this phrase's first phoneme in the sentence (for prosody).
        const std::size_t phraseStart = nextPhraseStart;
        nextPhraseStart += phrasePhonemes[phraseIdx]->size();

        PhonemeIdConfig idConfig = phonemeIdConfigFor(
            voice.phonemizeConfig, phraseIdx == lastPhraseIdx ? sentenceEos : U'$');
        std::vector<std::ptrdiff_t> idSource;
        phonemes_to_ids(*(phrasePhonemes[phraseIdx]), idConfig, phonemeIds, missingPhonemes,
                        &idSource);
        if (spdlog::should_log(spdlog::level::debug)) {
            std::stringstream phonemeIdsStr;
            for (auto phonemeId : phonemeIds) {
                phonemeIdsStr << phonemeId << ", ";
            }
            spdlog::debug("Converted {} phoneme(s) to {} phoneme id(s): {}",
                          phrasePhonemes[phraseIdx]->size(), phonemeIds.size(),
                          phonemeIdsStr.str());
        }

        std::vector<int64_t>* prosodyPtr = nullptr;
        std::vector<int64_t> prosodyFlat;

        if (useProsody) {
            // As in textToAudio: the phrase's offset in the sentence, for
            // every phoneme type.
            prosodyFlat = prosodyForIds(idSource, *sentenceProsody, phraseStart);
            prosodyPtr = &prosodyFlat;
        }

        // Measure this unit as output-buffer growth. This relies on the
        // synthesizer APPENDING to audioBuffer (audio_int16.hpp appends).
        const std::size_t beforeSamples = audioBuffer.size();

        synthesizeFloat(phonemeIds, voice.synthesisConfig, voice.session, audioBuffer,
                        phraseResults[phraseIdx], &voice, prosodyPtr);

        const std::size_t grownSamples =
            audioBuffer.size() > beforeSamples ? audioBuffer.size() - beforeSamples : 0;

        for (std::size_t i = 0; i < phraseSilenceSamples[phraseIdx]; i++) {
            audioBuffer.push_back(0.0f);
        }

        result.audioSeconds += phraseResults[phraseIdx].audioSeconds;
        result.inferSeconds += phraseResults[phraseIdx].inferSeconds;

        // Concatenate every phrase's timings at the position it occupies in the
        // stream the caller receives. Forwarding only phrase 0 silently dropped
        // phrases 1..N whenever phonemeSilenceSeconds split the sentence
        // (issue #652).
        appendUnitTimings(result, phraseResults[phraseIdx],
                          {emittedSamples, voice.synthesisConfig.sampleRate,
                           voice.synthesisConfig.channels, hopSize});
        emittedSamples += grownSamples + phraseSilenceSamples[phraseIdx];

        phonemeIds.clear();
    }

    // Trailing sentence-silence — mirrors textToAudioFloat's per-sentence
    // append so Iterator (synth_next) and one-shot (piper_plus_synthesize)
    // produce byte-for-byte equal sample counts. Without this, every
    // sentence in the Iterator path was 0.2 s (default) shorter than the
    // one-shot path, breaking the IteratorVsOneShot* parity tests.
    {
        const std::size_t sentenceSilenceSamples = plainSentenceSilenceSamples(
            voice.synthesisConfig.sentenceSilenceSeconds, voice.synthesisConfig.sampleRate,
            voice.synthesisConfig.channels);
        for (std::size_t i = 0; i < sentenceSilenceSamples; ++i) {
            audioBuffer.push_back(0.0f);
        }
    }

    if (!missingPhonemes.empty()) {
        for (auto& phonemeCount : missingPhonemes) {
            std::string phonemeStr;
            utf8::append(phonemeCount.first, std::back_inserter(phonemeStr));
            spdlog::warn("Missing \"{}\" (\\u{:04X}): {} time(s)", phonemeStr,
                         (uint32_t)phonemeCount.first, phonemeCount.second);
        }
    }

    if (result.audioSeconds > 0) {
        result.realTimeFactor = result.inferSeconds / result.audioSeconds;
    }

    if (audioCallback) {
        audioCallback();
    }
}

// Synthesize audio directly from phonemes to WAV file
void phonemesToWavFile(PiperConfig &config, Voice &voice,
                       const std::vector<Phoneme> &phonemes,
                       std::ostream &audioFile, SynthesisResult &result) {

  std::vector<int16_t> audioBuffer;
  phonemesToAudio(config, voice, phonemes, audioBuffer, result, nullptr);

  // Write WAV
  auto synthesisConfig = voice.synthesisConfig;
  writeWavHeader(synthesisConfig.sampleRate, synthesisConfig.sampleWidth,
                 synthesisConfig.channels, (int32_t)audioBuffer.size(),
                 audioFile);

  audioFile.write((const char *)audioBuffer.data(),
                  sizeof(int16_t) * audioBuffer.size());

} /* phonemesToWavFile */

// Split text into sentences (public API). The algorithm lives in
// sentence_split.hpp so the tests can reach it; see that header for why it
// was extracted. The rules are the same for every model (Issue #1079,
// docs/spec/text-splitter-contract.toml), so `phonemeType` no longer picks a
// punctuation set, and a sentence is never cut for its length, so
// `maxChunkSize` is not used. Both stay in the signature so callers keep
// compiling.
std::vector<std::string> splitTextToSentences(const std::string& text, PhonemeType /*phonemeType*/,
                                              size_t /*maxChunkSize*/) {
    return splitTextToSentencesIn(text, []() {
        spdlog::warn("splitTextToSentences: invalid UTF-8 input, returning as single chunk");
    });
}

// Phonemize text into per-sentence phoneme sequences (public API).
// Pure: does not modify voice.  Auto-detected language is returned
// in result.detectedLanguageId.
MultilingualLanguages multilingualLanguages(const PhonemizeConfig& phonemizeConfig,
                                            const ModelConfig& modelConfig,
                                            const SynthesisConfig& synthesisConfig) {
    MultilingualLanguages result;
    auto& languages = result.languages;
    if (modelConfig.languageIdMap) {
        for (const auto& [code, id] : *modelConfig.languageIdMap) {
            languages.push_back(code);
        }
    } else if (phonemizeConfig.bilingual) {
        languages = {"ja", "en"};
    } else {
        languages = {"ja", "en", "zh", "es", "fr", "pt"};
        if (synthesisConfig.languageCode == "sv") {
            languages.push_back("sv");
        }
    }

    // The language that reads Latin-script text: the given language when it
    // is a Latin-script one the voice reads (with a map, reverse-looked-up
    // from the id; without one, the code: es, fr, pt, sv, en), else the first
    // of the priority list the voice has. "bilingual" has no Latin language
    // but en, so its Latin text stays English whatever the code.
    static const std::set<std::string> latinLangs = {"en", "es", "fr", "pt", "sv"};
    const auto has = [&](const std::string& lang) {
        return std::find(languages.begin(), languages.end(), lang) != languages.end();
    };
    if (synthesisConfig.languageId && modelConfig.languageIdMap) {
        for (const auto& [code, id] : *modelConfig.languageIdMap) {
            if (id == *synthesisConfig.languageId && latinLangs.count(code)) {
                result.latin = code;
                return result;
            }
        }
    }
    if (!modelConfig.languageIdMap && latinLangs.count(synthesisConfig.languageCode) &&
        has(synthesisConfig.languageCode)) {
        result.latin = synthesisConfig.languageCode;
        return result;
    }
    for (const auto* lang : {"en", "es", "fr", "pt", "sv"}) {
        if (has(lang)) {
            result.latin = lang;
            break;
        }
    }
    return result;
}

void phonemizeText(const Voice& voice, const std::string& rawText, PhonemizeResult& result,
                   const std::vector<ProsodyFeature>* externalProsody) {
    // Before the [[ ]] notation, the language split and every phonemizer.
    const std::string text = stripControlChars(rawText);  // docs/spec/input-sanitize-contract.toml

    result.phonemes.clear();
    result.prosody.clear();
    result.eos.clear();
    result.detectedLanguageId = std::nullopt;

    // Parse text for [[ phonemes ]] notation
    auto textSegments = parsePhonemeNotation(text);

    // Phonemes for each sentence
    spdlog::debug("Phonemizing text: {}", text);

    // Prosody features for each sentence (only used for OpenJTalk with prosody-enabled models)
    bool useProsody =
        voice.session.hasProsodyInput && usesOpenJTalk(voice.phonemizeConfig.phonemeType);

    // Multilingual: the languages the text is segmented into and the language
    // that reads Latin-script text.
    std::vector<std::string> multiLangs;
    std::string defaultLatin = "en";
    if (voice.phonemizeConfig.phonemeType == MultilingualPhonemes) {
        auto languages =
            multilingualLanguages(voice.phonemizeConfig, voice.modelConfig, voice.synthesisConfig);
        multiLangs = std::move(languages.languages);
        defaultLatin = std::move(languages.latin);
    }

    // One run of plain text: its sentences, their prosody (useProsody) and the
    // EOS of the multilingual sentence (openjtalk keeps its own in the
    // phonemes).
    auto phonemizePlain = [&](const std::string& segmentText,
                              std::vector<std::vector<Phoneme>>& segmentPhonemes,
                              std::vector<std::vector<ProsodyFeature>>& segmentProsody,
                              Phoneme& segmentEos) {
        segmentPhonemes.clear();
        segmentProsody.clear();
        segmentEos = U'$';

        if (voice.phonemizeConfig.phonemeType == OpenJTalkPhonemes) {
            // Japanese OpenJTalk phonemizer
            if (useProsody) {
                phonemize_openjtalk_with_prosody(segmentText, segmentPhonemes, segmentProsody);
            } else {
                phonemize_openjtalk(segmentText, segmentPhonemes);
            }

            // If OpenJTalk failed, report error (eSpeak is no longer available)
            if (segmentPhonemes.empty() && !segmentText.empty()) {
                spdlog::error("OpenJTalk failed to process text; skipping segment");
            }
        } else if (voice.phonemizeConfig.phonemeType == MultilingualPhonemes) {
            // Multilingual: segment text by language, phonemize each segment
            // with the appropriate engine, strip BOS/EOS from JA segments.
            // phonemes_to_ids adds one BOS and one EOS for the whole
            // sentence (phonemeIdConfigFor, Issue #1067).
            UnicodeLanguageDetector detector(multiLangs, defaultLatin);
            auto langSegments = detector.segmentText(segmentText);

            // BOS/EOS codepoints to strip from JA segments
            std::set<Phoneme> bosEosTokens = {
                0x5E,    // ^ (BOS)
                0x24,    // $ (EOS)
                0x3F,    // ? (question EOS)
                0xE016,  // ?! (emphatic question)
                0xE017,  // ?. (neutral question)
                0xE018   // ?~ (tag question)
            };

            // The last Japanese sentence end. A question ending in `?`
            // ends its IDs with `?` instead of `$`, as in
            // piper_train.preprocess (Issue #1067).
            Phoneme lastEos = 0x24;  // Default: $

            std::vector<Phoneme> allPhonemes;
            std::vector<ProsodyFeature> allProsody;

            // Pre-compute whether any zh segment exists, used for ZH-EN dispatch
            // (Issue #384, TICKET-05 P3). The actual prev/next adjacency check
            // is done per-iteration with the segIdx counter.
            bool hasZhSegment = false;
            for (const auto& s : langSegments) {
                if (s.lang == "zh") {
                    hasZhSegment = true;
                    break;
                }
            }

            for (size_t segIdx = 0; segIdx < langSegments.size(); ++segIdx) {
                const auto& langSeg = langSegments[segIdx];
                // CJK punctuation in a Latin-script segment is rewritten as ASCII
                // before the Latin G2P (or the ZH-EN loanword path) sees it, which
                // would otherwise drop it and join the words around it
                // (Issue #823, docs/spec/cjk-punctuation-contract.toml).
                const std::string segText = isLatinSegmentLanguage(langSeg.lang)
                                                ? normalizeCjkPunctuationForLatin(langSeg.text)
                                                : langSeg.text;
                std::vector<std::vector<Phoneme>> langPhonemes;
                std::vector<std::vector<ProsodyFeature>> langProsody;
                // Where a non-JA phonemizer writes its prosody (only for
                // a model with a prosody_features input).
                std::vector<std::vector<ProsodyFeature>>* prosodyOut =
                    voice.session.hasProsodyInput ? &langProsody : nullptr;

                if (langSeg.lang == "ja") {
                    // Japanese: use OpenJTalk
                    if (voice.session.hasProsodyInput) {
                        phonemize_openjtalk_with_prosody(langSeg.text, langPhonemes, langProsody);
                    } else {
                        phonemize_openjtalk(langSeg.text, langPhonemes);
                    }

                    // Strip BOS/EOS from JA phonemes
                    for (size_t s = 0; s < langPhonemes.size(); s++) {
                        for (auto ph : langPhonemes[s]) {
                            if (bosEosTokens.count(ph)) {
                                if (ph != 0x5E) {  // Not BOS
                                    lastEos = ph;  // Track EOS
                                }
                                continue;  // Skip BOS/EOS
                            }
                            allPhonemes.push_back(ph);
                        }
                        // Add prosody for JA phonemes (after stripping)
                        if (voice.session.hasProsodyInput && s < langProsody.size()) {
                            // We need to rebuild prosody without BOS/EOS entries
                            for (size_t pi = 0; pi < langPhonemes[s].size(); pi++) {
                                if (!bosEosTokens.count(langPhonemes[s][pi])) {
                                    if (pi < langProsody[s].size()) {
                                        allProsody.push_back(langProsody[s][pi]);
                                    } else {
                                        allProsody.push_back({0, 0, 0});
                                    }
                                }
                            }
                        }
                    }
                } else if (langSeg.lang == "es") {
                    // Spanish: native rule-based phonemizer
                    phonemize_spanish(segText, langPhonemes, prosodyOut);
                } else if (langSeg.lang == "fr") {
                    // French: native rule-based phonemizer
                    phonemize_french(segText, langPhonemes, prosodyOut);
                } else if (langSeg.lang == "pt") {
                    // Portuguese: native rule-based phonemizer, Brazilian
                    // unless the language code was pt-PT / pt-pt (Issue #1399).
                    if (voice.synthesisConfig.europeanPortuguese) {
                        phonemize_european_portuguese(segText, langPhonemes, prosodyOut);
                    } else {
                        phonemize_portuguese(segText, langPhonemes, prosodyOut);
                    }
                } else if (langSeg.lang == "en") {
                    // ZH-EN code-switching dispatch (Issue #384, TICKET-05 P3).
                    // When the en segment is adjacent to zh, route through the
                    // loanword path instead of CMU; embedded_flat is wrapped into
                    // langPhonemes to keep the existing vector<vector<Phoneme>> ABI.
                    bool prevIsZh = segIdx > 0 && langSegments[segIdx - 1].lang == "zh";
                    bool nextIsZh =
                        segIdx + 1 < langSegments.size() && langSegments[segIdx + 1].lang == "zh";
                    bool zhEnDispatched = false;
                    if (voice.enableZhEnDispatch && hasZhSegment && (prevIsZh || nextIsZh)) {
                        auto loanwordData = piper::getDefaultLoanwordData();
                        if (loanwordData) {
                            std::vector<Phoneme> embedded_flat;
                            std::vector<ProsodyFeature> embeddedProsody;
                            piper::phonemizeEmbeddedEnglish(segText, embedded_flat, *loanwordData,
                                                            &embeddedProsody);
                            if (!embedded_flat.empty()) {
                                langPhonemes.emplace_back(std::move(embedded_flat));
                                langProsody.emplace_back(std::move(embeddedProsody));
                            }
                            zhEnDispatched = true;
                        } else {
                            // Match Python: when ZH-EN dispatch fires but loanword data
                            // is unavailable, emit nothing for this en segment instead
                            // of falling back to CMU. Falling back would silently change
                            // the phoneme stream and break cross-runtime fixture parity
                            // (review note Cpp-H1).
                            static bool warnedNoLoanword = false;
                            if (!warnedNoLoanword) {
                                spdlog::warn(
                                    "ZH-EN dispatch fired but loanword data is unavailable: "
                                    "{}; "
                                    "skipping embedded-en segment(s)",
                                    piper::getDefaultLoanwordError());
                                warnedNoLoanword = true;
                            }
                            zhEnDispatched = true;
                        }
                    }
                    if (zhEnDispatched) {
                        // Skip the standard English path; loanword tokens (or nothing,
                        // on data-unavailable) already in langPhonemes.
                    } else {
                        // English: CMU dictionary-based G2P
                        static bool warnedNoCmuDict = false;
                        if (voice.cmuDict.empty() && !warnedNoCmuDict) {
                            spdlog::warn(
                                "English CMU dictionary not loaded; English text may not be "
                                "phonemized correctly");
                            warnedNoCmuDict = true;
                        }
                        phonemize_english(segText, langPhonemes, voice.cmuDict, prosodyOut);
                        // Check if CMU dict produced any phonemes
                        bool hasAnyPhonemes = false;
                        for (const auto& s : langPhonemes) {
                            if (!s.empty()) {
                                hasAnyPhonemes = true;
                                break;
                            }
                        }
                        if (!hasAnyPhonemes) {
                            spdlog::debug("English segment '{}' has no CMU dict matches; skipping",
                                          segText);
                        }
                    }  // end ZH-EN dispatch else branch
                } else if (langSeg.lang == "zh") {
                    // Chinese: pypinyin-based G2P
                    static bool warnedNoPinyinDict = false;
                    if (voice.pinyinSingleDict.empty() && !warnedNoPinyinDict) {
                        spdlog::warn(
                            "Chinese pinyin dictionary not loaded; Chinese text may not be "
                            "phonemized correctly");
                        warnedNoPinyinDict = true;
                    }
                    phonemize_chinese(langSeg.text, langPhonemes, voice.pinyinSingleDict,
                                      voice.pinyinPhraseDict, prosodyOut);
                } else if (langSeg.lang == "ko") {
                    // Korean: Hangul decomposition (no external data needed)
                    phonemize_korean(langSeg.text, langPhonemes, prosodyOut);
                } else if (langSeg.lang == "sv") {
                    // Swedish: native rule-based phonemizer
                    phonemize_swedish(segText, langPhonemes, prosodyOut);
                } else {
                    spdlog::warn("No native phonemizer for language '{}'; skipping segment",
                                 langSeg.lang);
                }

                // Add phonemes from non-JA segment with the prosody its
                // phonemizer wrote (the training side's
                // phonemize_with_prosody of the language).
                if (langSeg.lang != "ja") {
                    for (size_t s = 0; s < langPhonemes.size(); ++s) {
                        const auto& sentence = langPhonemes[s];
                        if (voice.session.hasProsodyInput) {
                            for (size_t pi = 0; pi < sentence.size(); pi++) {
                                allPhonemes.push_back(sentence[pi]);
                                if (s < langProsody.size() && pi < langProsody[s].size()) {
                                    allProsody.push_back(langProsody[s][pi]);
                                } else {
                                    allProsody.push_back({0, 0, 0});
                                }
                            }
                        } else {
                            for (auto ph : sentence) {
                                allPhonemes.push_back(ph);
                            }
                        }
                    }
                }
            }

            // preprocess looks up the raw marker: `?!`, `?.` and `?~` are
            // not keys of the id map there, so only `?` replaces `$`.
            segmentEos = lastEos == U'?' ? U'?' : U'$';

            // Add as a single sentence
            if (!allPhonemes.empty()) {
                segmentPhonemes.push_back(std::move(allPhonemes));
                if (voice.session.hasProsodyInput) {
                    segmentProsody.push_back(std::move(allProsody));
                }
            }
        }
    };

    // Plain text: each sentence of the G2P is a sentence of the result.
    auto addPlainText = [&](const std::string& segmentText) {
        std::vector<std::vector<Phoneme>> segmentPhonemes;
        std::vector<std::vector<ProsodyFeature>> segmentProsody;
        Phoneme segmentEos = U'$';
        phonemizePlain(segmentText, segmentPhonemes, segmentProsody, segmentEos);

        // openjtalk: a sentence OpenJTalk reads no phoneme of (Hangul, for
        // one) is still a sentence, framed `^ EOS` as phonemize_japanese
        // frames it, so it gets its inference and its sentence silence like
        // in PiperVoice.synthesize (Issue #1503). Only for a whole sentence:
        // the text around a [[ ]] block goes through phonemizePlain alone.
        if (segmentPhonemes.empty() && voice.phonemizeConfig.phonemeType == OpenJTalkPhonemes &&
            openjtalk_is_available()) {
            const std::string eos = getQuestionType(segmentText);
            const auto pua = phonemeToPua.find(eos);
            const Phoneme eosPhoneme =
                pua != phonemeToPua.end() ? pua->second : static_cast<Phoneme>(eos.at(0));
            segmentPhonemes.push_back({U'^', eosPhoneme});
            segmentProsody.push_back({{0, 0, 0}, {0, 0, 0}});
        }

        // Add all sentences from this segment
        for (size_t i = 0; i < segmentPhonemes.size(); i++) {
            result.phonemes.push_back(std::move(segmentPhonemes[i]));
            result.eos.push_back(segmentEos);

            if (useProsody) {
                if (i < segmentProsody.size()) {
                    result.prosody.push_back(std::move(segmentProsody[i]));
                } else {
                    // Fallback: create zero prosody features
                    std::vector<ProsodyFeature> zeroProsody(result.phonemes.back().size(),
                                                            {0, 0, 0});
                    result.prosody.push_back(std::move(zeroProsody));
                }
            }
        }
    };

    const auto hasBlock = [](const std::vector<TextOrPhonemes>& segments) {
        return std::any_of(segments.begin(), segments.end(),
                           [](const TextOrPhonemes& s) { return s.isPhonemes; });
    };

    const bool multilingual = voice.phonemizeConfig.phonemeType == MultilingualPhonemes;
    {
        // Split at sentence ends as the Python runtime does
        // (PiperVoice.phonemize -> piper_plus.text_splitter; a [[ ]] block is
        // never cut, Issue #1016), for every phoneme_type: each sentence is
        // one utterance, with the sentence silence after it. Multilingual
        // text used to be one utterance however many sentences it had, and
        // openjtalk text still was until #1503: the OpenJTalk wrapper drops
        // every `sil`, so a whole text came back as one sentence. A sentence
        // with a [[ phonemes ]] block (Issue #1015) is joined into one
        // utterance framed once in the model's layout
        // (inline_phoneme_assembly.hpp).
        const auto& idMap = voice.phonemizeConfig.phonemeIdMap;
        const auto phonemeType = static_cast<PhonemeTypeInt>(voice.phonemizeConfig.phonemeType);
        const auto sentences = splitTextToSentencesIn(text);
        for (const auto& sentence : sentences) {
            const auto segments = parsePhonemeNotation(sentence);
            if (!hasBlock(segments)) {
                addPlainText(sentence);
                continue;
            }
            spdlog::debug("Processing inline phoneme input: {}", sentence);
            auto utterance = assembleInlineUtterance<ProsodyFeature>(
                segments, phonemeType, idMap.empty() ? nullptr : &idMap,
                [&](const std::string& segmentText) {
                    std::vector<std::vector<Phoneme>> segmentPhonemes;
                    std::vector<std::vector<ProsodyFeature>> segmentProsody;
                    Phoneme segmentEos = U'$';
                    phonemizePlain(segmentText, segmentPhonemes, segmentProsody, segmentEos);
                    std::vector<G2PSentence<ProsodyFeature>> g2p(segmentPhonemes.size());
                    for (std::size_t i = 0; i < segmentPhonemes.size(); ++i) {
                        g2p[i].phonemes = std::move(segmentPhonemes[i]);
                        if (useProsody && i < segmentProsody.size()) {
                            g2p[i].rows = std::move(segmentProsody[i]);
                            g2p[i].hasRows = true;
                        }
                        g2p[i].eos = segmentEos;
                    }
                    return g2p;
                });
            if (useProsody && !utterance.hasRows) {
                utterance.rows.assign(utterance.phonemes.size(), {0, 0, 0});
            }
            result.phonemes.push_back(std::move(utterance.phonemes));
            result.eos.push_back(utterance.eos);
            if (useProsody) {
                result.prosody.push_back(std::move(utterance.rows));
            }
        }
    }

    // Multilingual: the dominant language of the whole text's plain text (no
    // side effect on voice); textToAudio uses it when no language was given.
    if (multilingual) {
        std::string plainText;
        for (const auto& segment : textSegments) {
            if (!segment.isPhonemes) {
                plainText += segment.text;
            }
        }
        UnicodeLanguageDetector detector(multiLangs, defaultLatin);
        if (!detector.segmentText(plainText).empty()) {
            const auto dominantLang = detectDominantLanguage(plainText, detector);
            if (voice.modelConfig.languageIdMap &&
                voice.modelConfig.languageIdMap->count(dominantLang) > 0) {
                result.detectedLanguageId = voice.modelConfig.languageIdMap->at(dominantLang);
                spdlog::debug("Multilingual: auto-detected dominant language '{}' (lid={})",
                              dominantLang, result.detectedLanguageId.value());
            }
        }
    }

    // Override prosody features with external data if provided
    if (externalProsody && !externalProsody->empty() && useProsody) {
        result.prosody.clear();
        result.prosody.push_back(*externalProsody);
        spdlog::debug("Using {} external prosody features", externalProsody->size());
    }

} /* phonemizeText */

// Streaming text-to-audio synthesis with reduced latency.
// Splits text into sentences via splitTextToSentences(), synthesizes each
// sentence through textToAudio(), and delivers per-sentence audio via
// chunkCallback.  This eliminates the duplicated phonemization logic that
// previously existed here (including the dead MultilingualPhonemes branch).
void textToAudioStreaming(PiperConfig &config, Voice &voice, std::string text,
                          std::vector<int16_t> &audioBuffer, SynthesisResult &result,
                          const std::function<void(const std::vector<int16_t>&)> &chunkCallback,
                          size_t chunkSize) {
  spdlog::debug("textToAudioStreaming: text='{}', chunkSize={}", text, chunkSize);

  // Clear result
  result.inferSeconds = 0;
  result.audioSeconds = 0;
  result.realTimeFactor = 0;
  // Timing entries must be reset too (issue #652): once a unit forwards
  // timings, a reused caller result would otherwise leak another synthesis's
  // entries with hasTimingInfo still true.
  result.phonemeTimings.clear();
  result.hasTimingInfo = false;

  // Clear output buffer
  audioBuffer.clear();

  text = stripControlChars(
      text);  // before sentence splitting // docs/spec/input-sanitize-contract.toml
  if (text.empty()) {
    return;
  }

  // Split text into sentences using the shared helper (M2-1 / M5-2). An SSML
  // envelope stays one unit and is synthesized as SSML below; it is never cut
  // at a sentence end inside the document (docs/spec/ssml-contract.toml
  // [ssml_envelope], #1080). chunkSize is not passed on: a sentence is never
  // cut for its length (Issue #1079, streaming-api-contract.toml
  // long_sentence_split = false).
  auto sentences = ssml::splitKeepingSsml(text, [&](const std::string& t) {
      return splitTextToSentences(t, voice.phonemizeConfig.phonemeType);
  });
  const bool ssmlUnit = sentences.size() == 1 && ssml::isSsmlEnvelope(sentences.front());

  spdlog::debug("Split text into {} sentence(s)", sentences.size());

  // Hop size for converting the sample cursor into decoder frames.
  const int hopSize = resolveHopSize(&voice);

  // The language the caller set, or none. textToAudio stores the language it
  // detects on the voice when none is set; each sentence starts again from the
  // caller's value so it is detected from that sentence alone, not taken from
  // the first one (issue #1422), and the voice is left as the caller set it.
  struct LanguageIdRestore {
      SynthesisConfig& config;
      const std::optional<LanguageId> saved;
      ~LanguageIdRestore() { config.languageId = saved; }
  } languageIdRestore{voice.synthesisConfig, voice.synthesisConfig.languageId};

  // Synthesize each sentence through the unified textToAudio() path.
  // textToAudio handles all phoneme types (OpenJTalk, MultilingualPhonemes)
  // correctly, including prosody, language detection, and phoneme silence.
  for (size_t i = 0; i < sentences.size(); ++i) {
    const auto &sentence = sentences[i];
    spdlog::debug("Streaming sentence {}/{}: '{}'", i + 1, sentences.size(), sentence);
    voice.synthesisConfig.languageId = languageIdRestore.saved;

    std::vector<int16_t> sentenceAudio;
    SynthesisResult sentenceResult;

    // Synthesize via textToAudio with no audioCallback so that the full
    // sentence audio (including sentence silence) is accumulated in
    // sentenceAudio.
    if (ssmlUnit) {
        // The whole SSML document (per segment rate / <break>) as one chunk.
        synthesizeSsmlToBuffer(sentence, config, voice, sentenceResult, sentenceAudio);
    } else {
        textToAudio(config, voice, sentence, sentenceAudio, sentenceResult,
                    nullptr /* audioCallback */);
    }

    // Offset base for this sentence's phoneme timings. audioBuffer is
    // cleared at entry and thereafter grows only by insert, so its absolute
    // size is the correct cursor (and is immune to the audioSeconds
    // re-assignment of issue #654). No sentence silence is added here: the
    // textToAudio call above ran with a null audioCallback and has already
    // folded its own trailing silence into sentenceAudio.
    const std::size_t base = audioBuffer.size();

    // Accumulate into the full output buffer
    audioBuffer.insert(audioBuffer.end(),
                       sentenceAudio.begin(), sentenceAudio.end());

    appendUnitTimings(result, sentenceResult,
                      {base, voice.synthesisConfig.sampleRate,
                       voice.synthesisConfig.channels, hopSize});

    // Update cumulative timing
    result.inferSeconds += sentenceResult.inferSeconds;
    result.audioSeconds += sentenceResult.audioSeconds;

    // Deliver sentence audio via callback
    if (chunkCallback && !sentenceAudio.empty()) {
      chunkCallback(sentenceAudio);
    }
  }

  // Calculate final real-time factor
  if (result.audioSeconds > 0) {
    result.realTimeFactor = result.inferSeconds / result.audioSeconds;
  }

  spdlog::debug("Streaming synthesis complete: {} sentence(s), {:.2f}s audio, RTF={:.2f}",
                sentences.size(), result.audioSeconds, result.realTimeFactor);

} /* textToAudioStreaming */

// Streaming phonemes-to-audio synthesis with reduced latency
void phonemesToAudioStreaming(PiperConfig &config, Voice &voice,
                              const std::vector<Phoneme> &phonemes,
                              std::vector<int16_t> &audioBuffer,
                              SynthesisResult &result,
                              const std::function<void(const std::vector<int16_t>&)> &chunkCallback,
                              size_t phonemesPerChunk) {
  spdlog::debug("phonemesToAudioStreaming: {} phonemes, chunk size={}",
                phonemes.size(), phonemesPerChunk);

  // Clear result
  result.inferSeconds = 0;
  result.audioSeconds = 0;
  result.realTimeFactor = 0;
  // Timing entries must be reset too (issue #652): once a unit forwards
  // timings, a reused caller result would otherwise leak another synthesis's
  // entries with hasTimingInfo still true.
  result.phonemeTimings.clear();
  result.hasTimingInfo = false;

  // Clear output buffer
  audioBuffer.clear();

  if (phonemes.empty()) {
    return;
  }

  // Setup phoneme ID configuration (BOS/EOS and PAD as the model was
  // trained, Issue #1067). Where the phonemizer does not write BOS/EOS
  // (multilingual), BOS starts the first chunk and EOS ends the last one.
  PhonemeIdConfig idConfig = phonemeIdConfigFor(voice.phonemizeConfig);
  const bool idsCarryBosEos = !phonemizerWritesBosEos(voice.phonemizeConfig.phonemeType);
  idConfig.addEos = false;  // set per chunk below

  std::vector<PhonemeId> phonemeIds;
  std::map<Phoneme, std::size_t> missingPhonemes;
  std::vector<int16_t> chunkAudioBuffer;

  // Hop size for converting the sample cursor into decoder frames.
  const int hopSize = resolveHopSize(&voice);

  // Process phonemes in chunks
  size_t processedPhonemes = 0;
  while (processedPhonemes < phonemes.size()) {
    // Determine chunk boundaries
    size_t chunkStart = processedPhonemes;
    size_t chunkEnd = std::min(processedPhonemes + phonemesPerChunk, phonemes.size());
    bool isLastChunk = (chunkEnd == phonemes.size());

    // Extract chunk phonemes
    std::vector<Phoneme> chunkPhonemes(phonemes.begin() + chunkStart,
                                        phonemes.begin() + chunkEnd);

    // Add EOS only to the last chunk
    idConfig.addEos = idsCarryBosEos && isLastChunk;

    // Convert chunk phonemes to IDs
    phonemeIds.clear();
    phonemes_to_ids(chunkPhonemes, idConfig, phonemeIds, missingPhonemes);

    // Log phoneme IDs for debugging
    if (spdlog::should_log(spdlog::level::debug)) {
      std::stringstream phonemeIdsStr;
      for (auto phonemeId : phonemeIds) {
        phonemeIdsStr << phonemeId << ", ";
      }
      spdlog::debug("Chunk {}: {} phonemes -> {} IDs: {}",
                    (processedPhonemes / phonemesPerChunk) + 1,
                    chunkPhonemes.size(), phonemeIds.size(), phonemeIdsStr.str());
    }

    // Synthesize chunk
    chunkAudioBuffer.clear();
    SynthesisResult chunkResult;
    synthesize(phonemeIds, voice.synthesisConfig, voice.session,
               chunkAudioBuffer, chunkResult, &voice);

    // Accumulate results
    result.audioSeconds += chunkResult.audioSeconds;
    result.inferSeconds += chunkResult.inferSeconds;

    // Offset base for this chunk's phoneme timings. audioBuffer is cleared
    // at entry and thereafter grows only by insert, and no silence is
    // inserted between chunks, so its absolute size is the correct cursor.
    const std::size_t base = audioBuffer.size();

    // Append to main buffer
    audioBuffer.insert(audioBuffer.end(),
                       chunkAudioBuffer.begin(),
                       chunkAudioBuffer.end());

    appendUnitTimings(result, chunkResult,
                      {base, voice.synthesisConfig.sampleRate,
                       voice.synthesisConfig.channels, hopSize});

    // Call chunk callback
    if (chunkCallback && !chunkAudioBuffer.empty()) {
      chunkCallback(chunkAudioBuffer);
    }

    // Move to next chunk
    processedPhonemes = chunkEnd;

    // For subsequent chunks, don't add BOS
    idConfig.addBos = false;
  }

  // Report missing phonemes
  if (!missingPhonemes.empty()) {
    spdlog::warn("Missing {} phoneme(s) from phoneme/id map!", missingPhonemes.size());
    for (auto& [phoneme, count] : missingPhonemes) {
      std::string phonemeStr;
      utf8::append(phoneme, std::back_inserter(phonemeStr));
      spdlog::warn("Missing \"{}\" (\\u{:04X}): {} time(s)", phonemeStr,
                   (uint32_t)phoneme, count);
    }
  }

  // Calculate final real-time factor
  if (result.audioSeconds > 0) {
    result.realTimeFactor = result.inferSeconds / result.audioSeconds;
  }

  spdlog::debug("Streaming phoneme synthesis complete: {} chunks, {:.2f}s audio, RTF={:.2f}",
                (phonemes.size() + phonemesPerChunk - 1) / phonemesPerChunk,
                result.audioSeconds, result.realTimeFactor);

} /* phonemesToAudioStreaming */

// Output phoneme timing information as JSON.
//
// Spec (docs/spec/phoneme-timing-contract.toml) defines the canonical
// snake_case schema with millisecond fields:
//   { phonemes: [{phoneme, start_ms, end_ms, duration_ms}],
//     total_duration_ms, sample_rate }
//
// For backward compatibility we additionally emit the legacy fields
// (`start`, `end`, `start_frame`, `end_frame`, `total_duration`) so existing
// consumers keep working. New consumers should use the *_ms fields.
namespace {

// Shared body. `totalDurationMs < 0` means "derive it from the entries", which
// is what the legacy 5-argument overload must keep doing.
void writeTimingsAsJSON(const std::vector<PhonemeInfo> &timings,
                        std::ostream &output,
                        const std::string &text,
                        int sampleRate,
                        int hopSize,
                        double totalDurationMs) {
    // Spec [calculation]: frame_time_ms = (hop_length / sample_rate) * 1000
    const double frameShiftMs =
        sampleRate > 0
            ? (static_cast<double>(hopSize) / static_cast<double>(sampleRate)) *
                  1000.0
            : 0.0;

    json result;
    json phonemesArray = json::array();

    double maxEndMs = 0.0;
    for (const auto &info : timings) {
        const double startMs = static_cast<double>(info.start_time) * 1000.0;
        const double endMs = static_cast<double>(info.end_time) * 1000.0;
        const double durationMs = endMs - startMs;
        if (endMs > maxEndMs) {
            maxEndMs = endMs;
        }

        json phonemeObj;
        phonemeObj["phoneme"] = info.phoneme;
        // Spec-canonical millisecond fields
        phonemeObj["start_ms"] = startMs;
        phonemeObj["end_ms"] = endMs;
        phonemeObj["duration_ms"] = durationMs;
        // Legacy fields (kept for backward compatibility)
        phonemeObj["start"] = info.start_time;
        phonemeObj["end"] = info.end_time;
        phonemeObj["start_frame"] = info.start_frame;
        phonemeObj["end_frame"] = info.end_frame;
        phonemesArray.push_back(phonemeObj);
    }

    result["phonemes"] = phonemesArray;
    if (!text.empty()) {
        result["text"] = text;
    }
    // Spec-canonical fields. `[concatenation].aggregate_total_duration_ms` is
    // the emitted stream length; maxEndMs is only the fallback for callers of
    // the legacy overload, which cannot know it.
    result["total_duration_ms"] =
        totalDurationMs >= 0.0 ? totalDurationMs
                               : (timings.empty() ? 0.0 : maxEndMs);
    result["sample_rate"] = sampleRate;
    result["frame_shift_ms"] = frameShiftMs;
    // Legacy field (kept for backward compatibility)
    result["total_duration"] = timings.empty() ? 0.0 : timings.back().end_time;

    output << result.dump(2) << std::endl;
}

} // namespace

void outputTimingsAsJSON(const std::vector<PhonemeInfo> &timings,
                         std::ostream &output,
                         const std::string &text,
                         int sampleRate,
                         int hopSize) {
    writeTimingsAsJSON(timings, output, text, sampleRate, hopSize,
                       /*totalDurationMs=*/-1.0);
}

void outputTimingsAsJSON(const std::vector<PhonemeInfo> &timings,
                         std::ostream &output,
                         const std::string &text,
                         int sampleRate,
                         int hopSize,
                         std::size_t emittedSamples,
                         int channels) {
    const int frameRate = sampleRate * std::max(1, channels);
    const double totalDurationMs =
        frameRate > 0 ? (static_cast<double>(emittedSamples) /
                         static_cast<double>(frameRate)) * 1000.0
                      : 0.0;
    writeTimingsAsJSON(timings, output, text, sampleRate, hopSize,
                       totalDurationMs);
}

namespace {

// PhonemeInfo stores seconds as float; the formatters take milliseconds so the
// parity test can drive them straight from the fixture (see timing_format.hpp).
std::vector<timing_format::FormatRow> toFormatRows(
    const std::vector<PhonemeInfo> &timings) {
    std::vector<timing_format::FormatRow> rows;
    rows.reserve(timings.size());
    for (const auto &info : timings) {
        const double startMs = static_cast<double>(info.start_time) * 1000.0;
        const double endMs = static_cast<double>(info.end_time) * 1000.0;
        rows.push_back({info.phoneme, startMs, endMs, endMs - startMs});
    }
    return rows;
}

} // namespace

// Output phoneme timing information as TSV, per
// docs/spec/phoneme-timing-contract.toml [output_formats.tsv]:
//   start_ms\tend_ms\tduration_ms\tphoneme
//
// This emitted eight columns led by `phoneme`, with `start` / `end` in seconds
// and `start_frame` / `end_frame`, until issue #716. The extra columns are gone
// rather than moved: the contract pins `header` byte-for-byte, and every value
// in them is derivable from the four that remain.
void outputTimingsAsTSV(const std::vector<PhonemeInfo> &timings,
                        std::ostream &output) {
    timing_format::writeTsv(output, toFormatRows(timings));
}

// Output phoneme timing information as SubRip subtitle (SRT) format, per
// [output_formats.srt]. sampleRate / hopSize are accepted for signature
// compatibility; the cue text is derived entirely from the timing entries.
void outputTimingsAsSRT(const std::vector<PhonemeInfo> &timings,
                        std::ostream &output,
                        double /*sampleRate*/,
                        int /*hopSize*/) {
    timing_format::writeSrt(output, toFormatRows(timings));
}

namespace {
std::atomic<std::uint64_t> g_warmupRunCount{0};
}  // namespace

std::uint64_t warmupRunCount() { return g_warmupRunCount.load(); }

int warmupModel(ModelSession& session, int runs) {
    if (runs <= 0) {
        return 0;
    }
    // docs/spec/ort-session-contract.toml [env_vars].disable_warmup. Checked
    // here, as in Python (ort_utils.py) and C# (SessionFactory.Warmup), so the
    // CLI and the C API honour it without each reading it.
    if (isWarmupDisabledByEnv()) {
        spdlog::debug("Warmup skipped via {}", DISABLE_WARMUP_ENV);
        return 0;
    }
    int completed = 0;

    try {
        auto startTime = std::chrono::steady_clock::now();
        auto memoryInfo = Ort::MemoryInfo::CreateCpu(
            OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);

        // Dummy input per [warmup]: BOS + dummy x (length - 2) + EOS.
        InferenceInputs dummy;
        dummy.phonemeIds = makeWarmupPhonemeIds();
        dummy.noiseScale = WARMUP_NOISE_SCALE;
        dummy.lengthScale = WARMUP_LENGTH_SCALE;
        dummy.noiseW = WARMUP_NOISE_W;
        if (session.hasMultiSpeaker) dummy.speakerId = WARMUP_SID_VALUE;
        if (session.hasLidInput) dummy.languageId = WARMUP_LID_VALUE;
        if (session.hasProsodyInput) {
            dummy.prosodyFeatures.assign(static_cast<size_t>(WARMUP_PHONEME_LENGTH) * 3,
                                         WARMUP_PROSODY_FILL);
        }
        // Zero-shot models (speaker_embedding without a mask) have no emb_g
        // fallback; feed the same zero vector of the graph width that
        // buildInputTensors would, but explicitly, so warmup does not print
        // the "none provided" warning meant for a caller that forgot the
        // embedding.
        if (session.hasSpeakerEmbedding) {
            dummy.speakerEmbedding.assign(static_cast<size_t>(session.speakerEmbeddingDim), 0.0f);
        }

        // Buffers kept alive across all warmup runs
        std::vector<int64_t> phonemeIdsBuf, phonemeIdLengthsBuf, sidBuf, lidBuf, prosodyBuf;
        std::vector<float> scalesBuf, speakerEmbeddingBuf, speakerEmbBuf;
        std::vector<int64_t> speakerEmbeddingMaskBuf;

        auto [inputTensors, inputNames] = buildInputTensors(
            dummy, session, memoryInfo,
            phonemeIdsBuf, phonemeIdLengthsBuf, scalesBuf,
            sidBuf, lidBuf, prosodyBuf,
            speakerEmbeddingBuf, speakerEmbeddingMaskBuf, speakerEmbBuf);

        // Every output the graph declares, by name. The warmup does not read
        // them, so a graph without "output" (or with a non-float32 one) still
        // warms up; that error is logged here and raised by the first
        // synthesis (docs/spec/onnx-io-signature.toml [runtime_feed]).
        if (!session.hasAudioOutput) {
            try {
                requireAudioOutput(session);
            } catch (const std::exception& e) {
                spdlog::warn("{}", e.what());
            }
        }
        std::vector<const char*> outputNames;
        for (const auto& name : session.outputNames) {
            outputNames.push_back(name.c_str());
        }

        // Run warmup
        for (int i = 0; i < runs; i++) {
            notifyConditioningFeed("warmup", inputNames, inputTensors);
            auto runStart = std::chrono::steady_clock::now();
            session.onnx.Run(Ort::RunOptions{nullptr},
                             inputNames.data(), inputTensors.data(), inputTensors.size(),
                             outputNames.data(), outputNames.size());
            ++completed;
            ++g_warmupRunCount;
            auto runEnd = std::chrono::steady_clock::now();
            spdlog::debug("Warmup run {}/{} completed in {}ms", i + 1, runs,
                          std::chrono::duration<double, std::milli>(runEnd - runStart).count());
        }

        auto endTime = std::chrono::steady_clock::now();
        auto elapsedMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();
        spdlog::info("Warmup completed ({} runs in {:.0f}ms)", runs, elapsedMs);
    } catch (const std::exception &e) {
        spdlog::warn("Warmup failed (non-fatal): {}", e.what());
    } catch (...) {
        spdlog::warn("Warmup failed (non-fatal): unknown error");
    }
    return completed;
}

} // namespace piper
