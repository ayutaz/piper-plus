#ifndef PIPER_H_
#define PIPER_H_

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// Self-contained phoneme types.
// Provides: Phoneme (char32_t), PhonemeId (int64_t), PhonemeIdMap, PhonemeIdConfig
#include "phoneme_ids.hpp"
// PhonemeType, parsePhonemeString() (the [[ ]] notation and raw phoneme input)
#include "json.hpp"
#include "phoneme_parser.hpp"
// DEFAULT_WARMUP_RUNS and the other docs/spec/ort-session-contract.toml values
#include "ort_session_constants.hpp"
// DEFAULT_NOISE_SCALE etc. and the config.json resolvers (#1071 / #1082)
#include "config_interpretation.hpp"

// kDefaultHopSize, the default `hopSize` of the timing writers below
#include "hop_size.hpp"

namespace piper {

typedef int64_t SpeakerId;
typedef int64_t LanguageId;

struct PiperConfig {
  // No external dependencies needed for MultilingualPhonemes
};

// PhonemeType (OpenJTalkPhonemes, MultilingualPhonemes) is defined in
// phoneme_parser.hpp, so the [[ ]] notation and the raw phoneme input read the
// same values as the voice config (Issue #1011).

// Helper: true for phoneme types that use OpenJTalk-based phonemization
// (the Japanese G2P and its prosody). It says nothing about BOS/EOS: use
// phonemizerWritesBosEos() for that.
inline bool usesOpenJTalk(PhonemeType type) {
  return type == OpenJTalkPhonemes || type == MultilingualPhonemes;
}

// True when the phonemizer itself writes BOS/EOS into the phonemes, so
// phonemes_to_ids must not add them: openjtalk (`^ ... $`). The multilingual
// phonemizer leaves them out and phonemes_to_ids adds them (Issue #1067).
inline bool phonemizerWritesBosEos(PhonemeType type) { return type == OpenJTalkPhonemes; }

// ProsodyFeature (A1/A2/A3 per phoneme) is defined in phoneme_parser.hpp.

struct PhonemizeConfig {
  PhonemeType phonemeType = MultilingualPhonemes;
  // phoneme_type "bilingual" (phonemized as multilingual): without a
  // language_id_map its text is segmented into ja and en only
  // (multilingualLanguages, #1442).
  bool bilingual = false;
  std::optional<std::map<Phoneme, std::vector<Phoneme>>> phonemeMap;
  std::map<Phoneme, std::vector<PhonemeId>> phonemeIdMap;
  // config.json phoneme_id_aliases (docs/spec/phoneme-alias-contract.toml),
  // checked by checkConfigDtypes(). Empty for every published model.
  PhonemeIdAliases phonemeIdAliases;

  PhonemeId idPad = 0; // padding (optionally interspersed)
  PhonemeId idBos = 1; // beginning of sentence
  PhonemeId idEos = 2; // end of sentence
  bool interspersePad = true;
};

// The PhonemeIdConfig for one unit of phonemes of a voice (Issue #1067):
//
//   * multilingual / bilingual: BOS, PAD, (id, PAD)..., EOS, the layout of
//     _post_process_ids (prepare_multilingual_dataset.py). `eos` is the
//     sentence's EOS (PhonemizeResult::eos: `?` for a Japanese question);
//     an `eos` the map lacks falls back to `$`, as in piper_train.preprocess.
//   * openjtalk: the phonemes as they are (the phonemizer wrote `^ ... $`),
//     with no PAD.
inline PhonemeIdConfig phonemeIdConfigFor(const PhonemizeConfig& phonemizeConfig,
                                          Phoneme eos = U'$') {
    PhonemeIdConfig idConfig;
    idConfig.phonemeIdMap = std::make_shared<PhonemeIdMap>(phonemizeConfig.phonemeIdMap);
    idConfig.interspersePad = phonemizeConfig.interspersePad;
    const bool addBosEos = !phonemizerWritesBosEos(phonemizeConfig.phonemeType);
    idConfig.addBos = addBosEos;
    idConfig.addEos = addBosEos;
    idConfig.eos = phonemizeConfig.phonemeIdMap.count(eos) > 0 ? eos : U'$';
    return idConfig;
}

struct SynthesisConfig {
    // VITS inference settings. loadVoice() sets them from the config's
    // `inference` section (resolveInferenceScales, config_interpretation.hpp).
    float noiseScale = DEFAULT_NOISE_SCALE;
    float lengthScale = DEFAULT_LENGTH_SCALE;
    float noiseW = DEFAULT_NOISE_W;

    // Audio settings
    int sampleRate = 22050;
    int sampleWidth = 2;  // 16-bit
    int channels = 1;     // mono

    // Speaker id from 0 to numSpeakers - 1
    std::optional<SpeakerId> speakerId;

    // Speaker embedding for zero-shot TTS / voice cloning. Its length must be
    // the width resolved at load (ModelSession::speakerEmbeddingDim, else
    // synthesis fails with "piper-plus: speaker_embedding: wrong-dim").
    // Empty / unset = zero fallback (mask 0 when the model has a mask).
    std::optional<std::vector<float>> speakerEmbedding;

    // Language id fed as `lid` when the graph declares it (unset = 0). Not
    // bounded by ModelConfig::numLanguages ([runtime_feed].lid).
    std::optional<LanguageId> languageId;

    // Portuguese segments use the European phonemizer (language code pt-PT /
    // pt-pt) instead of the Brazilian one. The language id stays the one of
    // "pt" (docs/spec/pt-dialect-contract.toml, language_code.hpp).
    bool europeanPortuguese = false;

    // The language code given with the text, as its language_id_map key
    // ("pt" for pt / pt-BR / pt-PT; the dialect is europeanPortuguese), ""
    // when none was. A multilingual model without a language_id_map reads
    // Latin-script text with the rules of this code (es, fr, pt, sv; en), and
    // the code "sv" adds sv to its default languages (multilingualLanguages,
    // #1442).
    std::string languageCode;

    // Extra silence
    float sentenceSilenceSeconds = 0.2f;
    std::optional<std::map<piper::Phoneme, float>> phonemeSilenceSeconds;
};

struct ModelConfig {
  int numSpeakers = 0;
  int numLanguages = 1;

  // speaker name -> id
  std::optional<std::map<std::string, SpeakerId>> speakerIdMap;

  // language code -> id (e.g. "ja" -> 0, "en" -> 1)
  std::optional<std::map<std::string, LanguageId>> languageIdMap;
};

struct ModelSession {
  Ort::Session onnx;
  Ort::AllocatorWithDefaultOptions allocator;
  Ort::SessionOptions options;
  Ort::Env env;
  // Outputs are read by name (docs/spec/onnx-io-signature.toml
  // [runtime_feed]): "output" is the audio, "durations" the optional
  // per-phoneme durations. A graph without "output" still loads; its first
  // synthesis throws "piper-plus: output: missing".
  bool hasAudioOutput = false;     // Whether the graph declares an output named "output"
  bool hasDurationOutput = false;  // Whether the graph declares an output named "durations"
  // Every output name the graph declares, in its order (the warmup runs them
  // all, so it does not depend on which ones exist).
  std::vector<std::string> outputNames;
  bool hasProsodyInput = false;    // Whether model accepts prosody_features input
  bool hasMultiSpeaker = false;    // Whether model has sid (speaker ID) input
  bool hasSpeakerEmbedding = false; // Whether model has speaker_embedding input (zero-shot)
  bool hasLidInput = false;        // Whether model has lid (language ID) input
  // PR #320 / Issue #426: MB-iSTFT-VITS2 + Voice Cloning exports declare
  // speaker_embedding / speaker_embedding_mask unconditionally. Feeding
  // zero embedding + mask=0 routes the model to emb_g(sid)
  // (vits/models.py:1015-1037). Without this the session rejects the
  // call with "Required inputs missing".
  bool hasSpeakerEmbeddingInput = false;
  // Whether the graph declares speaker_embedding_mask, with or without
  // speaker_embedding: the mask is fed whenever it is declared (1 when the
  // caller gives an embedding, else 0), as the training side's
  // ort_utils.fill_declared_inputs does (onnx-io-signature.toml
  // [runtime_feed]).
  bool hasSpeakerEmbeddingMask = false;
  // Second axis of the speaker_embedding input as the graph declares it, read
  // by loadModel(): std::nullopt when the model has no such input, a value
  // <= 0 when the axis is dynamic (symbolic).
  std::optional<int64_t> speakerEmbeddingGraphDim;
  // Width every embedding fed to the model has, for both paths above
  // (zero-shot and mask), resolved by loadVoice() from the graph and
  // config.json's speaker_embedding_dim (resolveSpeakerEmbeddingDim,
  // config_interpretation.hpp; a dynamic axis without the key fails the load
  // with "piper-plus: speaker_embedding: dim-unknown"). 0 = the model has no
  // speaker_embedding input. Used for the zero vector fed when the caller
  // gives none (synthesis and warmup) and for the wrong-dim check.
  int64_t speakerEmbeddingDim = 0;

  ModelSession() : onnx(nullptr){};
};

// Collects all inputs needed to build ONNX tensors for VITS inference.
// Used by synthesize(), synthesizeFloat(), and warmupModel() to avoid
// duplicating tensor-construction logic.
struct InferenceInputs {
  std::vector<int64_t> phonemeIds;
  float noiseScale = DEFAULT_NOISE_SCALE;
  float lengthScale = DEFAULT_LENGTH_SCALE;
  float noiseW = DEFAULT_NOISE_W;
  std::optional<int64_t> speakerId;
  std::optional<int64_t> languageId;
  // Flat [a1,a2,a3, a1,a2,a3, ...] per phoneme. Empty = no prosody.
  std::vector<int64_t> prosodyFeatures;
  // Voice cloning / zero-shot TTS: when non-empty, fed as `speaker_embedding`
  // input with mask=1 (overriding the default zero/mask=0 fallback). Size must
  // match ModelSession::speakerEmbeddingDim, else buildInputTensors throws
  // "piper-plus: speaker_embedding: wrong-dim". Empty = zero
  // fallback (emb_g(speaker_id) for a model with a mask).
  // Canonical post-v2 rebase: plain vector (not optional). Consumers should
  // check `.empty()` instead of `.has_value()`.
  std::vector<float> speakerEmbedding;
};

struct PhonemeInfo {
  std::string phoneme;     // Phoneme string
  float start_time;        // Start time in seconds
  float end_time;          // End time in seconds
  int start_frame;         // Start frame index
  int end_frame;           // End frame index
};

struct SynthesisResult {
  double inferSeconds = 0.0;
  double audioSeconds = 0.0;
  double realTimeFactor = 0.0;
  std::vector<PhonemeInfo> phonemeTimings;  // Phoneme timing information
  bool hasTimingInfo = false;                // Whether timing info is available
};

struct Voice {
  nlohmann::json configRoot;
  PhonemizeConfig phonemizeConfig;
  SynthesisConfig synthesisConfig;
  ModelConfig modelConfig;
  ModelSession session;

  // Multilingual dictionary data (loaded on demand)
  std::unordered_map<std::string, std::string> cmuDict;
  std::unordered_map<int, std::string> pinyinSingleDict;
  std::unordered_map<std::string, std::string> pinyinPhraseDict;

  // ZH-EN code-switching dispatch (Issue #384). When `true` (default), an
  // English segment adjacent to a Chinese segment is routed through the
  // loanword path so e.g. "GPS" sounds Mandarin-style. Set to `false` to
  // restore the v1.11 CMU-only behavior. Mirrors `enable_zh_en_dispatch`
  // in Rust / Go / C# / WASM (review note Cpp-H2).
  bool enableZhEnDispatch = true;
};

// True if the string is a single UTF-8 codepoint
bool isSingleCodepoint(std::string s);

// Get the first UTF-8 codepoint of a string
Phoneme getCodepoint(std::string s);

// Get version of Piper
std::string getVersion();

// Must be called before using textTo* functions
void initialize(PiperConfig &config);

// Clean up
void terminate(PiperConfig &config);

// Load Onnx model and JSON config file
void loadVoice(PiperConfig &config, std::string modelPath,
               std::string modelConfigPath, Voice &voice,
               std::optional<SpeakerId> &speakerId,
               const std::string &provider = "cpu",
               int gpuDeviceId = 0, int numThreads = 0);

/// Warm up the ONNX session with dummy inference runs
/// (docs/spec/ort-session-contract.toml [warmup]). Called after loading a
/// model by the CLI (unless --no-warmup) and by piper_plus_create().
/// Does nothing when PIPER_PLUS_DISABLE_WARMUP is "1", "true" or "yes".
/// Any exception is caught and logged as a warning (non-fatal).
/// Returns the number of runs that completed.
int warmupModel(ModelSession& session, int runs = DEFAULT_WARMUP_RUNS);

/// Throws std::invalid_argument "piper-plus: speaker_embedding: wrong-dim
/// (...)" when `embedding` is not empty and its length is not the width
/// resolved at load (ModelSession::speakerEmbeddingDim); a model without the
/// speaker_embedding input (width 0) accepts any.
/// Every synthesis checks this before ORT runs; the C API and the CLI call it
/// up front (docs/spec/onnx-io-signature.toml [runtime_feed]).
void checkSpeakerEmbeddingWidth(const std::vector<float>& embedding, const ModelSession& session);

/// Throws std::invalid_argument "piper-plus: speaker_id: out-of-range (...)"
/// when `speakerId` is negative, or when config.json gives num_speakers > 1
/// and `speakerId` is not below it, whether or not the graph declares `sid`
/// (docs/spec/inference-input-contract.toml [speaker_id]). A config with
/// num_speakers 1 or none sets no upper bound (case
/// sid-single-speaker-config). The CLI checks --speaker and a JSONL
/// speaker_id, the C API opts.speaker_id, before any ORT run.
void checkSpeakerId(int64_t speakerId, const ModelConfig& modelConfig);

/// Receives the "piper-plus: durations: wrong-dtype (...)" warning a
/// synthesis gives when the durations output is not float32
/// ([runtime_feed].durations_dtype_warning). By default it is logged with
/// spdlog::warn; the CLI installs a handler so the warning is one plain
/// stderr line, joined with the --output-timing outcome. An empty function
/// restores the default. Set it while nothing synthesizes.
void setDurationsWarningHandler(std::function<void(const std::string& warning)> handler);

/// Number of warmup ORT Run() calls completed in this process (issue #1073).
std::uint64_t warmupRunCount();

/// Number of synthesis ORT Run() calls (one per sentence or phrase, not
/// counting warmup) completed in this process. Lets the streaming tests check
/// that each sentence is inferred once, when it is reached (issue #1089).
std::uint64_t synthesisRunCount();

// The float as the decimal it was written as (its shortest round-trip form):
// 0.03f is 0.0299999993..., and this returns the double 0.03. Locale
// independent. Used for the sentence silence, which the other runtimes hold
// as a binary64 (docs/spec/ssml-contract.toml [synthesis], #1080).
double floatAsShortestDecimal(float f);

// Samples of silence after each plain-text sentence:
// trunc(seconds * sampleRate) frames, the product in binary64 with `seconds`
// read by floatAsShortestDecimal, times `channels`. 0 when seconds <= 0
// (contract [synthesis] plain_sentence_silence_samples, #1080).
std::size_t plainSentenceSilenceSamples(float seconds, int sampleRate, int channels);

/// What one synthesis ORT Run() was given: the phoneme ids before the
/// short-text padding, the language id fed to the model, and the caller's
/// prosody rows (flat [a1, a2, a3] per id of `phonemeIds`, before the
/// short-text padding; empty when the run got none).
struct SynthesisRunInputs {
    std::vector<int64_t> phonemeIds;
    int64_t languageId = 0;
    std::vector<int64_t> prosodyFeatures;
};

/// Calls `observer` after each synthesis ORT Run() (not warmup); an empty
/// function stops it. Lets the streaming tests check the language id each
/// sentence is inferred with (issue #1422), and the phrase tests the prosody
/// each phrase gets. Set it while nothing synthesizes.
void setSynthesisRunObserver(std::function<void(const SynthesisRunInputs&)> observer);

/// One conditioning tensor handed to ORT Run(): its dtype ("int64" /
/// "float32"), shape and values (`ints` for int64, `floats` for float32).
struct FedTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<int64_t> ints;
    std::vector<float> floats;
};

/// The conditioning inputs of one ORT Run() (sid, lid, speaker_embedding,
/// speaker_embedding_mask), read back from the tensors handed to Run(), by
/// input name. Inputs the run did not feed are absent.
using ConditioningFeed = std::map<std::string, FedTensor>;

/// Calls `observer(stage, feed)` just before each ORT Run(), stage "warmup"
/// or "synthesis"; an empty function stops it. Lets the tests check the
/// values fed to each kind of graph against tests/fixtures/onnx_io_kinds
/// (docs/spec/onnx-io-signature.toml [runtime_feed]). With --debug the CLI
/// logs the same feed as one "ORT feed (<stage>): <json>" line. Set it while
/// nothing synthesizes.
void setConditioningFeedObserver(
    std::function<void(const std::string& stage, const ConditioningFeed& feed)> observer);

/// The conditioning inputs buildInputTensors would hand to Run() for
/// `inputs` on a session with these input flags (hasMultiSpeaker,
/// hasLidInput, hasSpeakerEmbedding*, speakerEmbeddingDim), without running
/// the session, which may be empty. Lets the tests check the feed of graph
/// kinds that no fixture model has.
ConditioningFeed conditioningFeedOf(const InferenceInputs& inputs, const ModelSession& session);

/// The ConditioningFeed as compact JSON: {"name": {"dtype", "shape",
/// "values"}}, the form the --debug "ORT feed" line carries.
std::string conditioningFeedJson(const ConditioningFeed& feed);

// Phonemize text and synthesize audio
void textToAudio(PiperConfig &config, Voice &voice, std::string text,
                 std::vector<int16_t> &audioBuffer, SynthesisResult &result,
                 const std::function<void()> &audioCallback,
                 const std::vector<ProsodyFeature> *externalProsody = nullptr);

// Float32 output variant — avoids int16 intermediate conversion.
// Audio samples are normalized to [-1.0, 1.0].
void textToAudioFloat(PiperConfig &config, Voice &voice, std::string text,
                      std::vector<float> &audioBuffer, SynthesisResult &result,
                      const std::function<void()> &audioCallback = nullptr,
                      const std::vector<ProsodyFeature> *externalProsody = nullptr);

// Phonemize text and synthesize audio to WAV file
void textToWavFile(PiperConfig &config, Voice &voice, std::string text,
                   std::ostream &audioFile, SynthesisResult &result,
                   const std::vector<ProsodyFeature> *externalProsody = nullptr);

// Synthesize audio directly from phonemes
void phonemesToAudio(PiperConfig &config, Voice &voice,
                     const std::vector<Phoneme> &phonemes,
                     std::vector<int16_t> &audioBuffer,
                     SynthesisResult &result,
                     const std::function<void()> &audioCallback = nullptr);

// Float32 variant of phonemesToAudio — accepts a pre-phonemized sentence
// (with optional prosody features) and appends synthesized samples to
// audioBuffer. Mirrors the per-sentence body of textToAudioFloat() but
// skips the phonemizeText() step. Issue #383 uses this so synth_start can
// pre-phonemize all sentences in parallel.
//
// Output layout per call: phrase audio + per-phrase silence + trailing
// sentenceSilenceSamples (from synthesisConfig.sentenceSilenceSeconds).
// The trailing silence is intentionally part of this function so synth_next
// emits byte-for-byte parity with piper_plus_synthesize (one-shot path) —
// see the regression test
// `test_c_api_concurrent_ja.cpp:test_iterator_oneshot_parity_ja`. Callers
// must NOT re-add sentence-silence on top of this output.
// `sentenceEos` is the sentence's EOS (PhonemizeResult::eos) for a
// multilingual voice; see phonemeIdConfigFor().
void phonemesToAudioFloat(PiperConfig& config, Voice& voice, const std::vector<Phoneme>& phonemes,
                          const std::vector<ProsodyFeature>* prosodyFeatures,
                          std::vector<float>& audioBuffer, SynthesisResult& result,
                          const std::function<void()>& audioCallback = nullptr,
                          Phoneme sentenceEos = U'$');

// Synthesize audio directly from phonemes to WAV file
void phonemesToWavFile(PiperConfig &config, Voice &voice,
                       const std::vector<Phoneme> &phonemes,
                       std::ostream &audioFile, SynthesisResult &result);

// Synthesize audio directly from phoneme IDs to WAV file.
// Bypasses phonemization entirely (used by the JSONL --json-input
// `phoneme_ids` cross-runtime parity contract — see
// docs/spec/audio-parity-contract.toml). IDs must already include any
// BOS / EOS / padding the model expects (callers are responsible for
// matching the model's `phoneme_id_map`).
// Synthesize audio from phoneme IDs into a caller-owned buffer. Mirrors the
// body of phonemeIdsToWavFile minus the WAV write, so the CLI can learn the
// emitted sample count (needed for the timing aggregate total, issue #662)
// instead of handing the stream straight to an ostream.
void phonemeIdsToAudio(PiperConfig &config, Voice &voice,
                       std::vector<PhonemeId> &phonemeIds,
                       std::vector<int16_t> &audioBuffer,
                       SynthesisResult &result);

// Same, with one prosody row per id (the JSONL `prosody_features`, Issue
// #1086). nullptr or an empty vector feeds zeros, as the overload above does.
// The rows are fed only when the model declares the prosody_features input;
// short-text padding adds zero rows next to the pad ids. A separate overload
// rather than a defaulted parameter keeps the existing symbol.
void phonemeIdsToAudio(PiperConfig& config, Voice& voice, std::vector<PhonemeId>& phonemeIds,
                       std::vector<int16_t>& audioBuffer, SynthesisResult& result,
                       const std::vector<ProsodyFeature>* prosody);

void phonemeIdsToWavFile(PiperConfig &config, Voice &voice,
                         std::vector<PhonemeId> &phonemeIds,
                         std::ostream &audioFile, SynthesisResult &result);

// Streaming text-to-audio synthesis with reduced latency: one chunk per
// sentence of splitTextToSentences. `chunkSize` is not used (Issue #1079: a
// sentence is never cut for its length); it stays so callers keep compiling.
void textToAudioStreaming(PiperConfig &config, Voice &voice, std::string text,
                          std::vector<int16_t> &audioBuffer, SynthesisResult &result,
                          const std::function<void(const std::vector<int16_t>&)> &chunkCallback,
                          size_t chunkSize = 4096);

// Streaming phonemes-to-audio synthesis with reduced latency
void phonemesToAudioStreaming(PiperConfig &config, Voice &voice,
                              const std::vector<Phoneme> &phonemes,
                              std::vector<int16_t> &audioBuffer,
                              SynthesisResult &result,
                              const std::function<void(const std::vector<int16_t>&)> &chunkCallback,
                              size_t phonemesPerChunk = 10);

// Output phoneme timing information as JSON.
//
// Emits the spec-canonical fields (`start_ms`, `end_ms`, `duration_ms`,
// `total_duration_ms`, `sample_rate`, `frame_shift_ms`) alongside the legacy
// fields (`start`, `end`, `start_frame`, `end_frame`, `total_duration`) for
// backward compatibility.  `hopSize` defaults to kDefaultHopSize
// (hop_size.hpp, the VITS default) and is used for the `frame_shift_ms`
// calculation; callers with a voice pass configHopSize(voice.configRoot).
void outputTimingsAsJSON(const std::vector<PhonemeInfo>& timings, std::ostream& output,
                         const std::string& text = "", int sampleRate = 22050,
                         int hopSize = kDefaultHopSize);

// Overload that is told the emitted stream length, in samples, so
// `total_duration_ms` can follow the contract's
// `[concatenation].aggregate_total_duration_ms`: the offset after the last
// unit, inter-unit silence included -- explicitly NOT the sum of the per-unit
// cursor walks. The 5-argument form above cannot compute that (it only sees the
// entries) and derives the field from max(end_ms), which omits the trailing
// pad/eos frames and the trailing silence, and understates the rest by the
// pre-ceil gap of issue #653.
//
// Added as an overload rather than a parameter on the existing function because
// `piper::outputTimingsAsJSON` is exported from libpiper_plus: changing its
// signature would alter the mangled name and break the ABI. The old symbol
// stays, with its max(end_ms) fallback, for existing callers.
//
// `emittedSamples` is INTERLEAVED samples, i.e. frames * channels -- the same
// convention as `piper_plus::timing::ConcatCursor`, which the offsets in
// `phonemeTimings` are already anchored to. Note that `writeWavHeader`
// (src/cpp/wavfile.hpp) uses the OPPOSITE convention for its own `numSamples`
// argument: it multiplies by channels, i.e. treats the value as frames. Both
// are fed `audioBuffer.size()` by the CLI, so exactly one of them is wrong for
// channels > 1. Nothing sets `channels` away from its default of 1 today (the
// config parser does not read it), so the disagreement is latent; it is called
// out here rather than silently inherited.
void outputTimingsAsJSON(const std::vector<PhonemeInfo> &timings,
                         std::ostream &output,
                         const std::string &text,
                         int sampleRate,
                         int hopSize,
                         std::size_t emittedSamples,
                         int channels = 1);

// Output phoneme timing information as TSV with both spec-canonical
// millisecond columns and legacy seconds/frame columns.
//   phoneme\tstart_ms\tend_ms\tduration_ms\tstart\tend\tstart_frame\tend_frame
void outputTimingsAsTSV(const std::vector<PhonemeInfo> &timings,
                        std::ostream &output);

// Output phoneme timing information as SubRip (SRT) subtitles.
// Format: HH:MM:SS,mmm timestamps, 1-based index, UTF-8 (no BOM).
void outputTimingsAsSRT(const std::vector<PhonemeInfo>& timings, std::ostream& output,
                        double sampleRate = 22050.0, int hopSize = kDefaultHopSize);

// Phonemize result (extracted from textToAudio)
struct PhonemizeResult {
    std::vector<std::vector<Phoneme>> phonemes;        // Phonemes per sentence
    std::vector<std::vector<ProsodyFeature>> prosody;   // Prosody per sentence (optional)
    std::optional<int64_t> detectedLanguageId;          // Auto-detected dominant language ID
    // EOS per sentence, parallel to `phonemes`. Multilingual: `?` for a
    // sentence whose Japanese part ends in a question `?`, else `$`
    // (piper_train.preprocess); phonemeIdConfigFor() takes it. openjtalk
    // sentences carry their EOS in `phonemes` and have `$` here.
    std::vector<Phoneme> eos;
};

/// Flat [a1, a2, a3] per phoneme ID, as the text path feeds prosody_features
/// to a model with interspersed PAD. `idSource` is the phonemes_to_ids
/// source index of each ID (-1 for BOS, PAD and EOS, which get zeros) and
/// `phraseStart` the index in `prosody` of the phrase's first phoneme.
std::vector<int64_t> prosodyForIds(const std::vector<std::ptrdiff_t>& idSource,
                                   const std::vector<ProsodyFeature>& prosody,
                                   std::size_t phraseStart = 0);

/// The languages a multilingual voice segments text into and the language
/// that reads Latin-script text (#1442), as the Python runtime's
/// PiperVoice._multilingual_languages / _latin_language:
///   * with a language_id_map: the map's codes; Latin text is read by the
///     Latin-script language of synthesisConfig.languageId, else the first of
///     en, es, fr, pt, sv the map has.
///   * without one, "bilingual": ja and en, Latin text read as en whatever
///     the code.
///   * without one, "multilingual" (phoneme_type absent included): ja, en,
///     zh, es, fr, pt, and sv when the code "sv" was given
///     (SynthesisConfig::languageCode). Without the code sv is not added:
///     the per-word Swedish detection would re-read words such as "och" on
///     the 6-language models. Latin text is read by the code's language when
///     it is one of en, es, fr, pt, sv (pt-PT: pt with
///     SynthesisConfig::europeanPortuguese), else en. The config's `language`
///     block (language.code) is not read.
/// Case fixture: tests/fixtures/config/config_interpretation_cases.json
/// ("default_languages"). `languages` keeps the map's order (sorted codes).
struct MultilingualLanguages {
    std::vector<std::string> languages;
    std::string latin = "en";
};
MultilingualLanguages multilingualLanguages(const PhonemizeConfig& phonemizeConfig,
                                            const ModelConfig& modelConfig,
                                            const SynthesisConfig& synthesisConfig);

/// Phonemize text into per-sentence phoneme sequences.
/// Pure: does not modify voice.  Auto-detected language is returned
/// in result.detectedLanguageId.
void phonemizeText(const Voice &voice, const std::string &text,
                   PhonemizeResult &result,
                   const std::vector<ProsodyFeature> *externalProsody = nullptr);

/// Split text into sentences (docs/spec/text-splitter-contract.toml). The
/// rules are the same for every model and a sentence is never cut for its
/// length (Issue #1079).
/// @param phonemeType  Not used; kept so callers keep compiling. Until #1079
///                     it picked a punctuation set (OpenJTalk models did not
///                     split on ASCII . ! ?).
/// @param maxChunkSize Not used; kept so callers keep compiling. Until #1079
///                     a sentence longer than a size derived from it was cut
///                     at a comma or an ellipsis.
std::vector<std::string> splitTextToSentences(
    const std::string &text,
    PhonemeType phonemeType,
    size_t maxChunkSize = 0);

} // namespace piper

#endif // PIPER_H_
