#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _MSC_VER
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <shellapi.h>  // CommandLineToArgvW
#else
#include <csignal>
#endif

#include <onnxruntime_cxx_api.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "cli_output_file.hpp"
#include "cli_streaming.hpp"
#include "custom_dictionary.hpp"
#include "hop_size.hpp"
#include "json.hpp"
#include "jsonl_prosody.hpp"
#include "language_code.hpp"
#include "model_manager.hpp"
#include "phoneme_parser.hpp"
#include "phoneme_silence.hpp"
#include "piper.hpp"
#include "safe_path.hpp"
#include "scale_range.hpp"
#include "speaker_embedding_io.hpp"
#include "ssml.hpp"
#include "ssml_synth.hpp"
#include "text_sanitize.hpp"
#include "utf8.h"

using namespace std;
using json = nlohmann::json;

enum OutputType { OUTPUT_FILE, OUTPUT_DIRECTORY, OUTPUT_STDOUT, OUTPUT_RAW };

struct RunConfig {
  // Path to .onnx voice file
  filesystem::path modelPath;

  // Path to JSON voice config file
  filesystem::path modelConfigPath;

  // Test mode - skip ONNX runtime for CI testing
  bool testMode = false;

  // Skip model warmup (faster startup, slower first inference)
  bool noWarmup = false;

  // Type of output to produce.
  // Default is to write a WAV file in the current directory.
  OutputType outputType = OUTPUT_DIRECTORY;

  // Path for output
  optional<filesystem::path> outputPath = filesystem::path(".");

  // -f / --output_dir as the user wrote it: the path that is opened and the
  // one an error line names (docs/spec/output-file-contract.toml).
  string outputGiven = ".";

  // Numerical id of the default speaker (multi-speaker voices)
  optional<piper::SpeakerId> speakerId;

  // (speakerEmbeddingPath moved to the Voice cloning block below, where it
  // shares a thorough docstring with referenceAudioPath / speakerEncoderModelPath.)

  // Language code or numerical id (multi-language voices)
  optional<string> language;

  // Amount of noise to add during audio generation
  optional<float> noiseScale;

  // Speed of speaking (1 = normal, < 1 is faster, > 1 is slower)
  optional<float> lengthScale;

  // Variation in phoneme lengths
  optional<float> noiseW;

  // Seconds of silence to add after each sentence
  optional<float> sentenceSilenceSeconds;

  // stdin input is lines of JSON instead of text with format:
  // {
  //   "text": str,               (required)
  //   "speaker_id": int,         (optional)
  //   "speaker": str,            (optional)
  //   "output_file": str,        (optional)
  //   "phoneme_ids": [int, ...], (optional, bypasses G2P; text optional then)
  //   "prosody_features": [...], (optional, phoneme_ids lines only: one
  //                               {"a1","a2","a3"} object, [a1,a2,a3] array
  //                               or null per id -- Issue #1086)
  // }
  bool jsonInput = false;

  // Seconds of extra silence to insert after a single phoneme
  optional<std::map<piper::Phoneme, float>> phonemeSilenceSeconds;

  // true to use CUDA execution provider
  bool useCuda = false;

  // GPU device ID for CUDA execution provider (default: 0)
  int gpuDeviceId = 0;

  // true to interpret input as raw phonemes instead of text
  bool rawPhonemes = false;

  // true to interpret input as SSML markup (parsed into segments with
  // per-segment rate / silence, then synthesized in order).
  // Auto-detected when input starts with `<speak`; --ssml forces SSML mode
  // even for inputs that fail the auto-detection regex (e.g. lone snippets
  // that begin with leading commentary). See docs/spec/ssml-contract.toml.
  bool ssmlMode = false;

  // true to synthesize sentence by sentence and write raw PCM to stdout
  // (selects OUTPUT_RAW by itself, see cli_streaming.hpp)
  bool streamingMode = false;

  // Path for outputting phoneme timing information
  optional<filesystem::path> outputTimingPath;
  // --output-timing as the user wrote it
  string outputTimingGiven;

  // Format for timing output (json or tsv)
  string timingFormat = "json";

  // Format constants
  static const string FORMAT_JSON;
  static const string FORMAT_TSV;
  static const string FORMAT_SRT;

  // Paths to custom dictionary files
  vector<filesystem::path> customDictPaths;

  // Direct text input (no stdin required)
  optional<string> textInput;

  // Model management
  bool listModels = false;
  optional<string> listModelsLanguage;
  optional<string> downloadModelName;
  optional<filesystem::path> modelDir;

  // Voice cloning (mirrors Python/Rust/Go/C#/WASM CLI surface).
  // Reference audio WAV path; requires --speaker-encoder-model.
  // NOTE: Speaker Encoder inference is not implemented in the C++ runtime
  //       yet (the C API stub returns "not yet implemented"). Specifying
  //       --reference-audio currently exits with a clear error directing
  //       users to pre-compute the embedding via the Python/Rust runtime
  //       and pass it through --speaker-embedding.
  optional<filesystem::path> referenceAudioPath;
  // Pre-computed speaker embedding (raw float32 little-endian or .npy,
  // matches the Rust CLI on-disk format produced by other runtimes). Its
  // width is checked against, or for a zero-shot model fitted to, the width
  // resolved when the model is loaded (ModelSession::speakerEmbeddingDim).
  optional<filesystem::path> speakerEmbeddingPath;
  // Speaker encoder ONNX model path (ECAPA-TDNN). Required by
  // --reference-audio. Accepted on the CLI for forward compatibility but
  // currently unused (see note on referenceAudioPath above).
  optional<filesystem::path> speakerEncoderModelPath;
};

// Define static constants
const string RunConfig::FORMAT_JSON = "json";
const string RunConfig::FORMAT_TSV = "tsv";
const string RunConfig::FORMAT_SRT = "srt";

void parseArgs(int argc, char *argv[], RunConfig &runConfig);
void rawOutputProc(vector<int16_t>& sharedAudioBuffer, mutex& mutAudio, condition_variable& cvAudio,
                   bool& audioReady, bool& audioFinished, std::atomic<bool>& stdoutClosed);
void processLine(string line, RunConfig& runConfig, piper::PiperConfig& piperConfig,
                 piper::Voice& voice, piper::SynthesisResult& result, bool jsonInput,
                 std::unique_ptr<piper::CustomDictionary>& customDict, std::size_t jsonlLine = 0);

// The CLI rule for a speaker embedding given by --speaker-embedding
// (docs/spec/onnx-io-signature.toml [runtime_feed]): a model with
// speaker_embedding_mask needs exactly its width, a zero-shot model (no mask)
// gets the values padded or truncated to its width, as the Rust and C# CLIs
// do. The width is the one loadVoice() resolved (ModelSession::
// speakerEmbeddingDim: the graph's fixed axis, else config.json's
// speaker_embedding_dim; never an assumed 192). A wrong
// width for a mask model throws std::invalid_argument
// "piper-plus: speaker_embedding: wrong-dim (...)"
// (piper::checkSpeakerEmbeddingWidth). Returns false when the model has no
// speaker_embedding input.
static bool fitSpeakerEmbeddingForModel(std::vector<float>& emb,
                                        const piper::ModelSession& session) {
    if (session.hasSpeakerEmbeddingInput) {
        piper::checkSpeakerEmbeddingWidth(emb, session);
        return true;
    }
    if (session.hasSpeakerEmbedding) {
        piper::fitSpeakerEmbeddingDimIn(
            emb, session.speakerEmbeddingDim, [](std::size_t actual, std::int64_t expected) {
                spdlog::warn("Speaker embedding has {} values, expected {}; padding/truncating",
                             actual, expected);
            });
        return true;
    }
    return false;
}

// A JSONL line's "speaker_id" / "language_id"
// (docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_ids]): a JSON integer
// >= 0. null or a missing key is "not given" (std::nullopt). A string ("1"),
// a float, a boolean or another type throws "piper-plus: <key>: wrong-dtype";
// a negative integer throws "piper-plus: <key>: out-of-range".
static std::optional<std::int64_t> jsonlNonNegativeId(const json& lineRoot, const char* key) {
    if (!lineRoot.contains(key) || lineRoot[key].is_null()) {
        return std::nullopt;
    }
    const json& value = lineRoot[key];
    if (value.is_number_unsigned()) {
        const auto id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            throw std::invalid_argument(std::string("piper-plus: ") + key + ": out-of-range (" +
                                        value.dump() + ")");
        }
        return static_cast<std::int64_t>(id);
    }
    if (value.is_number_integer()) {
        const auto id = value.get<std::int64_t>();
        if (id < 0) {
            throw std::invalid_argument(std::string("piper-plus: ") + key + ": out-of-range (" +
                                        value.dump() + " is negative)");
        }
        return id;
    }
    throw std::invalid_argument(std::string("piper-plus: ") + key + ": wrong-dtype (" +
                                value.dump() + " is " + value.type_name() +
                                ", expected an integer >= 0)");
}

// A JSONL line's "speaker_embedding" (docs/spec/onnx-io-signature.toml
// [runtime_feed.jsonl_speaker_embedding]): a flat array of finite JSON
// numbers (not booleans) that fit float32. Anything else -- a value that is
// not an array ("abc", 123, {}), an element that is not a number ("0.5",
// true, null, a nested array), a number float32 cannot hold -- throws
// "piper-plus: speaker_embedding: wrong-dtype", on every model. On a model
// whose graph declares speaker_embedding the length must be the width
// resolved at load (ModelSession::speakerEmbeddingDim), not fitted to it: an
// empty [] is wrong-dim like any other wrong length (it used to mean "no
// embedding" and dropped the --speaker-embedding of the flag). null or a
// missing key is "not given".
static std::optional<std::vector<float>> jsonlSpeakerEmbedding(const json& lineRoot,
                                                               const piper::ModelSession& session) {
    if (!lineRoot.contains("speaker_embedding") || lineRoot["speaker_embedding"].is_null()) {
        return std::nullopt;
    }
    const json& value = lineRoot["speaker_embedding"];
    if (!value.is_array()) {
        throw std::invalid_argument("piper-plus: speaker_embedding: wrong-dtype (" +
                                    std::string(value.type_name()) +
                                    ", expected an array of numbers)");
    }
    std::vector<float> emb;
    emb.reserve(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) {
        const json& element = value[i];
        if (!element.is_number()) {
            throw std::invalid_argument("piper-plus: speaker_embedding: wrong-dtype (element " +
                                        std::to_string(i) + " is " + element.type_name() +
                                        ", expected a number)");
        }
        const double v = element.get<double>();
        if (!std::isfinite(v) ||
            std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) {
            throw std::invalid_argument("piper-plus: speaker_embedding: wrong-dtype (element " +
                                        std::to_string(i) + " " + element.dump() +
                                        " is not a finite float32)");
        }
        emb.push_back(static_cast<float>(v));
    }
    if (session.hasSpeakerEmbeddingInput || session.hasSpeakerEmbedding) {
        if (emb.empty()) {
            throw std::invalid_argument(
                "piper-plus: speaker_embedding: wrong-dim (got 0 values, the speaker_embedding "
                "input is " +
                std::to_string(session.speakerEmbeddingDim) + " wide)");
        }
        piper::checkSpeakerEmbeddingWidth(emb, session);
    }
    return emb;
}

// The bound of a phoneme id (docs/spec/inference-input-contract.toml
// [phoneme_ids.jsonl] upper_bound, first that applies): config.json
// num_symbols when it is a JSON integer > 0, else the largest id in
// phoneme_id_map + 1, else none.
static std::optional<std::int64_t> phonemeIdUpperBound(const json& configRoot) {
    if (configRoot.contains("num_symbols")) {
        const json& n = configRoot["num_symbols"];
        if (n.is_number_unsigned() || n.is_number_integer()) {
            const auto v =
                n.is_number_unsigned()
                    ? static_cast<std::int64_t>(std::min<std::uint64_t>(
                          n.get<std::uint64_t>(),
                          static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())))
                    : n.get<std::int64_t>();
            if (v > 0) return v;
        }
    }
    std::optional<std::int64_t> largest;
    if (configRoot.contains("phoneme_id_map") && configRoot["phoneme_id_map"].is_object()) {
        for (const auto& item : configRoot["phoneme_id_map"].items()) {
            const json& ids = item.value();
            if (!ids.is_array()) continue;
            for (const auto& id : ids) {
                if (!id.is_number_integer()) continue;
                const auto v = id.get<std::int64_t>();
                if (!largest || v > *largest) largest = v;
            }
        }
    }
    if (largest) return *largest + 1;
    return std::nullopt;
}

// A JSONL line's "phoneme_ids" (docs/spec/inference-input-contract.toml
// [phoneme_ids.jsonl]): an array of JSON integers, each in [0, upperBound).
// A value that is not an array and an element that is not a JSON integer
// ("a", 4.5, true, null) throw "piper-plus: phoneme_ids: wrong-dtype"; []
// throws "...: empty"; an element outside int64, negative, or not below the
// bound throws "...: out-of-range". nlohmann holds an integer >= 2^64 or below
// -2^63 as a float, so such an element is wrong-dtype here (the contract's
// known difference integer-beyond-2p64-as-float). The caller has checked
// that the key is there and not null.
static std::vector<piper::PhonemeId> jsonlPhonemeIds(const json& value,
                                                     std::optional<std::int64_t> upperBound) {
    if (!value.is_array()) {
        throw std::invalid_argument("piper-plus: phoneme_ids: wrong-dtype (" +
                                    std::string(value.type_name()) +
                                    ", expected an array of integers)");
    }
    if (value.empty()) {
        throw std::invalid_argument("piper-plus: phoneme_ids: empty (the array has no ids)");
    }
    std::vector<piper::PhonemeId> ids;
    ids.reserve(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) {
        const json& element = value[i];
        const std::string where = "element " + std::to_string(i) + " ";
        std::int64_t id = 0;
        if (element.is_number_unsigned()) {
            const auto u = element.get<std::uint64_t>();
            if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                throw std::invalid_argument("piper-plus: phoneme_ids: out-of-range (" + where +
                                            element.dump() + " is outside int64)");
            }
            id = static_cast<std::int64_t>(u);
        } else if (element.is_number_integer()) {
            id = element.get<std::int64_t>();
        } else {
            throw std::invalid_argument("piper-plus: phoneme_ids: wrong-dtype (" + where +
                                        element.dump() + " is " + element.type_name() +
                                        ", expected an integer)");
        }
        if (id < 0) {
            throw std::invalid_argument("piper-plus: phoneme_ids: out-of-range (" + where +
                                        std::to_string(id) + " is negative)");
        }
        if (upperBound && id >= *upperBound) {
            throw std::invalid_argument("piper-plus: phoneme_ids: out-of-range (" + where +
                                        std::to_string(id) + " is not below the symbol count " +
                                        std::to_string(*upperBound) + ")");
        }
        ids.push_back(id);
    }
    return ids;
}

// A JSONL line's string field (text, output_file, speaker): std::nullopt when
// absent or null; another type throws "piper-plus: <key>: wrong-dtype".
static std::optional<std::string> jsonlString(const json& lineRoot, const char* key) {
    if (!lineRoot.contains(key) || lineRoot[key].is_null()) {
        return std::nullopt;
    }
    const json& value = lineRoot[key];
    if (!value.is_string()) {
        throw std::invalid_argument(std::string("piper-plus: ") + key + ": wrong-dtype (" +
                                    value.type_name() + ", expected a string)");
    }
    return value.get<std::string>();
}

// One JSONL line as a JSON object (docs/spec/inference-input-contract.toml
// [jsonl]). Bytes that are not UTF-8 throw "piper-plus: jsonl: invalid-utf8",
// text that is not JSON "piper-plus: jsonl: invalid-json", and a line whose
// top level is not an object "piper-plus: jsonl: wrong-dtype" (main() adds
// " [JSONL line N]"). nlohmann refuses a number that overflows float64 (1e400)
// while parsing (out_of_range 406); the training-side Python reads it as an
// infinity and refuses it as an error of its field, so the line is refused
// the same way here: the field that held the number gets its own code.
namespace {
class JsonlLineSax {
   public:
    explicit JsonlLineSax(json& root) : dom_(root, /*allow_exceptions=*/false) {}

    bool null() { return dom_.null(); }
    bool boolean(bool v) { return dom_.boolean(v); }
    bool number_integer(json::number_integer_t v) { return dom_.number_integer(v); }
    bool number_unsigned(json::number_unsigned_t v) { return dom_.number_unsigned(v); }
    bool number_float(json::number_float_t v, const json::string_t& s) {
        return dom_.number_float(v, s);
    }
    bool string(json::string_t& v) { return dom_.string(v); }
    bool binary(json::binary_t& v) { return dom_.binary(v); }
    bool start_object(std::size_t n) {
        ++depth_;
        return dom_.start_object(n);
    }
    bool key(json::string_t& k) {
        if (depth_ == 1) topKey_ = k;
        return dom_.key(k);
    }
    bool end_object() {
        --depth_;
        return dom_.end_object();
    }
    bool start_array(std::size_t n) {
        ++depth_;
        return dom_.start_array(n);
    }
    bool end_array() {
        --depth_;
        return dom_.end_array();
    }
    bool parse_error(std::size_t /*position*/, const std::string& /*token*/,
                     const nlohmann::detail::exception& ex) {
        errorId = ex.id;
        errorText = ex.what();
        // "[json.exception.parse_error.101] parse error at ..." -> "parse error at ..."
        const auto close = errorText.find("] ");
        if (errorText.rfind("[json.exception.", 0) == 0 && close != std::string::npos) {
            errorText = errorText.substr(close + 2);
        }
        errorKey = depth_ >= 1 ? topKey_ : std::string{};
        return false;
    }

    int errorId = 0;
    std::string errorText;
    std::string errorKey;

   private:
    nlohmann::detail::json_sax_dom_parser<json> dom_;
    int depth_ = 0;
    std::string topKey_;
};
}  // namespace

static json parseJsonlLine(const std::string& line) {
    const auto invalid = utf8::find_invalid(line.begin(), line.end());
    if (invalid != line.end()) {
        std::ostringstream reason;
        reason << "byte 0x" << std::hex << std::setw(2) << std::setfill('0')
               << static_cast<unsigned>(static_cast<unsigned char>(*invalid)) << std::dec
               << " at offset " << (invalid - line.begin()) << " is not UTF-8";
        throw std::invalid_argument("piper-plus: jsonl: invalid-utf8 (" + reason.str() + ")");
    }
    json root;
    JsonlLineSax sax(root);
    if (!json::sax_parse(line, &sax)) {
        // out_of_range.406: a number beyond float64, refused as its field's error.
        static const std::map<std::string, std::string> fieldError = {
            {"speaker_embedding", "piper-plus: speaker_embedding: wrong-dtype"},
            {"phoneme_ids", "piper-plus: phoneme_ids: wrong-dtype"},
            {"speaker_id", "piper-plus: speaker_id: wrong-dtype"},
            {"language_id", "piper-plus: language_id: wrong-dtype"},
            {"prosody_features", "piper-plus: prosody_features: invalid-element"},
        };
        const auto field = fieldError.find(sax.errorKey);
        if (sax.errorId == 406 && field != fieldError.end()) {
            throw std::invalid_argument(field->second + " (" + sax.errorText + ")");
        }
        throw std::invalid_argument("piper-plus: jsonl: invalid-json (" + sax.errorText + ")");
    }
    if (!root.is_object()) {
        throw std::invalid_argument(std::string("piper-plus: jsonl: wrong-dtype (the line is ") +
                                    root.type_name() + ", expected an object)");
    }
    return root;
}

// The durations warning of the line being synthesized
// ([runtime_feed].durations_dtype_warning), handed over by the core through
// piper::setDurationsWarningHandler. It is printed once per input line, as one
// plain stderr line that starts with "piper-plus: durations: ", joined with
// the --output-timing outcome so the timing does not get a second warning.
static std::optional<std::string> g_lineDurationsWarning;

// Whether the run already printed the "no language_id_map" warning (from
// --language or a JSONL line): one per run ([language_resolution] no_map).
static bool g_warnedNoLanguageMap = false;

// One warning line on stderr, unless --quiet turned logging off.
static void printWarningLine(const std::string& line) {
    if (spdlog::should_log(spdlog::level::warn)) {
        cerr << line << endl;
    }
}

// The one "piper-plus: durations: <code> (...); no timing written to <path>"
// line of an --output-timing file that was not written
// ([runtime_feed].durations_dtype_warning). Printed under --quiet too: it is
// the only notice that the requested output was not made.
static void printTimingNotWrittenLine(const std::string& line) { cerr << line << endl; }

// Reads a --speaker-embedding file. A file that cannot be used throws one
// "piper-plus: speaker_embedding: <code> (...)" message ([runtime_feed.cli],
// one line, exit 1): "file-not-found (<path>)" when the path does not exist,
// "unreadable (<path>: <reason>)" when it is not a regular file or cannot be
// read as an embedding (cannot be opened, a raw size that is not a multiple
// of 4, an .npy file of another dtype, truncated, ... : the readers' messages
// in speaker_embedding_io.hpp), or holds no values (0 bytes of raw, an .npy
// of shape (0,)) -- never padded to a vector of zeros.
static std::vector<float> readSpeakerEmbeddingFileForCli(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        throw std::runtime_error("piper-plus: speaker_embedding: file-not-found (" + path.string() +
                                 ")");
    }
    const auto unreadable = [&path](const std::string& reason) {
        return std::runtime_error("piper-plus: speaker_embedding: unreadable (" + path.string() +
                                  ": " + reason + ")");
    };
    if (!std::filesystem::is_regular_file(path, ec)) {
        throw unreadable("not a regular file");
    }
    std::vector<float> values;
    try {
        values = piper::readSpeakerEmbeddingFileIn(path);
    } catch (const std::exception& e) {
        throw unreadable(e.what());
    }
    if (values.empty()) {
        throw unreadable("the file holds no values");
    }
    return values;
}

// Print the usage notice of the first candidate that names a model with one
// (docs/reference/model-resolution.md §9). Goes to stderr directly — not
// spdlog — so --quiet does not hide it, and stdout stays untouched. Printed at
// most once per process; PIPER_PLUS_DISABLE_MODEL_NOTICE=1 turns it off.
static void printModelNoticeOnce(const vector<string>& candidates) {
    static bool printed = false;
    if (printed || piper::modelNoticeDisabled()) {
        return;
    }
    for (const auto& candidate : candidates) {
        auto notice = piper::getModelNotice(candidate);
        if (notice.empty()) {
            continue;
        }
        for (const auto& line : notice) {
            cerr << line << '\n';
        }
        cerr << piper::kModelNoticeFooter << endl;
        printed = true;
        return;
    }
}

// ----------------------------------------------------------------------------

int main(int argc, char *argv[]) {

#ifdef _WIN32
  // On Windows, argv is in the system ANSI code page (e.g. CP932 for Japanese).
  // Re-read arguments as UTF-16 via GetCommandLineW() and convert to UTF-8
  // so that --text "日本語" works correctly.
  std::vector<std::string> utf8Args;
  std::vector<char*> utf8Argv;
  {
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv) {
      utf8Args.reserve(wargc);
      for (int i = 0; i < wargc; i++) {
        int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s(len - 1, '\0');
        WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], len, nullptr, nullptr);
        utf8Args.push_back(std::move(s));
      }
      LocalFree(wargv);
      utf8Argv.reserve(wargc + 1);
      for (auto& s : utf8Args) {
        utf8Argv.push_back(&s[0]);
      }
      utf8Argv.push_back(nullptr);
      argc = wargc;
      argv = utf8Argv.data();
    }
  }
#endif

  spdlog::set_default_logger(spdlog::stderr_color_st("piper"));
  // Keep the first durations warning of each input line (see processLine).
  piper::setDurationsWarningHandler([](const std::string& warning) {
      if (!g_lineDurationsWarning) {
          g_lineDurationsWarning = warning;
      }
  });

  // Set locale for proper UTF-8 handling
  try {
    std::locale utf8_locale("en_US.UTF-8");
    std::locale::global(utf8_locale);
    std::cin.imbue(utf8_locale);
    std::cout.imbue(utf8_locale);
  } catch (const std::runtime_error& e) {
    spdlog::warn("Unable to set UTF-8 locale: {}", e.what());
    // Fallback to default locale
    std::locale::global(std::locale());
    std::cin.imbue(std::locale());
    std::cout.imbue(std::locale());
  }

#ifdef _WIN32
  // Initialize Windows subsystems early
  SetConsoleCP(CP_UTF8);       // Set input console to UTF-8
  SetConsoleOutputCP(CP_UTF8);

  // Enhanced DLL loading for Windows
  wchar_t exePathW[MAX_PATH];
  GetModuleFileNameW(nullptr, exePathW, MAX_PATH);
  std::filesystem::path exeDir = std::filesystem::path(exePathW).parent_path();

  // Try multiple DLL search paths
  std::vector<std::filesystem::path> dllPaths = {
    exeDir,                          // Same directory as exe
    exeDir / "lib",                  // lib subdirectory
    exeDir.parent_path() / "lib",    // ../lib relative to exe
    exeDir / "bin"                   // bin subdirectory (for CI/CD)
  };

  // Use AddDllDirectory for Windows 7+ if available
  typedef DLL_DIRECTORY_COOKIE (WINAPI *AddDllDirectoryFunc)(PCWSTR);
  typedef BOOL (WINAPI *SetDefaultDllDirectoriesFunc)(DWORD);

  HMODULE kernel32 = GetModuleHandleW(L"kernel32.dll");
  auto pAddDllDirectory = (AddDllDirectoryFunc)GetProcAddress(kernel32, "AddDllDirectory");
  auto pSetDefaultDllDirectories = (SetDefaultDllDirectoriesFunc)GetProcAddress(kernel32, "SetDefaultDllDirectories");

  if (pAddDllDirectory && pSetDefaultDllDirectories) {
    // Windows 7+ approach: Use AddDllDirectory for multiple paths
    pSetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);

    for (const auto& path : dllPaths) {
      if (std::filesystem::exists(path)) {
        pAddDllDirectory(path.c_str());
        spdlog::debug("Added DLL directory: {}", path.string());
      }
    }
  } else {
    // Windows XP/Vista fallback: Use SetDllDirectory
    for (const auto& path : dllPaths) {
      if (std::filesystem::exists(path)) {
        SetDllDirectoryW(path.c_str());
        spdlog::debug("Set DLL directory: {}", path.string());
        break;  // SetDllDirectory only supports one path
      }
    }
  }

  // Pre-load critical DLLs to ensure proper loading order
  std::vector<std::wstring> criticalDlls = {
    L"onnxruntime.dll",
    L"onnxruntime_providers_shared.dll"
  };

  for (const auto& dllName : criticalDlls) {
    HMODULE hDll = LoadLibraryW(dllName.c_str());
    if (hDll) {
      spdlog::debug("Pre-loaded DLL: {}", std::string(dllName.begin(), dllName.end()));
    } else {
      DWORD error = GetLastError();
      spdlog::warn("Failed to pre-load DLL: {} (error: {})",
                   std::string(dllName.begin(), dllName.end()), error);
    }
  }
#endif

#ifndef _WIN32
  // A reader of stdout / stderr that went away makes write() return EPIPE
  // instead of killing the process, so the CLI can stop and exit 0 without a
  // word ([std_device].broken_pipe of docs/spec/output-file-contract.toml).
  std::signal(SIGPIPE, SIG_IGN);
#endif

  RunConfig runConfig;
  // The C++ CLI parses its arguments by hand: an argument it cannot use is
  // one "piper-plus: ..." line and exit 1, never an abort on an uncaught
  // exception (docs/spec/onnx-io-signature.toml [runtime_feed.cli]
  // argument_syntax_errors).
  try {
      parseArgs(argc, argv, runConfig);
  } catch (const std::exception& e) {
      const std::string message = e.what();
      cerr << (message.rfind("piper-plus: ", 0) == 0 ? message
                                                     : "piper-plus: arguments: " + message)
           << endl;
      return EXIT_FAILURE;
  }

  // Audio or timing written to the process's own stderr: nothing else goes to
  // that stream, so the log is off ([std_device].nothing_else_on_that_stream).
  {
      const bool audioToStderr =
          (runConfig.outputType == OUTPUT_FILE || runConfig.outputType == OUTPUT_STDOUT) &&
          piper_plus::classifyStdDevice(runConfig.outputGiven) == piper_plus::StdStream::Err;
      const bool timingToStderr =
          runConfig.outputTimingPath &&
          piper_plus::classifyStdDevice(runConfig.outputTimingGiven) == piper_plus::StdStream::Err;
      if (audioToStderr || timingToStderr) {
          spdlog::set_level(spdlog::level::off);
      }
  }

  // Handle --list-models (early exit, no model loading needed)
  if (runConfig.listModels) {
    piper::listModels(runConfig.listModelsLanguage.value_or(""));
    return EXIT_SUCCESS;
  }

  // Handle --download-model (early exit, no model loading needed)
  if (runConfig.downloadModelName) {
    auto modelDir = runConfig.modelDir.value_or(piper::getDefaultModelDir());
    bool success = piper::downloadModel(runConfig.downloadModelName.value(), modelDir);
    if (success) {
        printModelNoticeOnce({runConfig.downloadModelName.value()});
    }
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
  }

  piper::PiperConfig piperConfig;
  piper::Voice voice;

  spdlog::debug("Model path: {}", runConfig.modelPath.string());
  spdlog::debug("Model config path: {}", runConfig.modelConfigPath.string());
  spdlog::debug("Loading voice from {} (config={})",
                runConfig.modelPath.string(),
                runConfig.modelConfigPath.string());

  auto startTime = chrono::steady_clock::now();
  std::string provider = runConfig.useCuda ? "cuda" : "cpu";
  // A bad model or config throws from here. Uncaught, it ends in
  // std::terminate, which a Windows Debug build turns into an abort dialog
  // that never returns (test_default_model_env timed out on it).
  try {
      loadVoice(piperConfig, runConfig.modelPath.string(), runConfig.modelConfigPath.string(),
                voice, runConfig.speakerId, provider, runConfig.gpuDeviceId);
  } catch (const std::exception& e) {
      // A contract error of the load (e.g. "piper-plus: speaker_embedding:
      // dim-unknown (...)" from resolveSpeakerEmbeddingDim) is one plain
      // stderr line, also under --quiet; anything else is logged as before.
      const std::string message = e.what();
      if (message.rfind("piper-plus: ", 0) == 0) {
          cerr << message << endl;
      } else {
          spdlog::error("Failed to load voice: {}", message);
      }
      return EXIT_FAILURE;
  }
  auto endTime = chrono::steady_clock::now();
  spdlog::info("Loaded voice in {} second(s)",
               chrono::duration<double>(endTime - startTime).count());

  // --speaker: below config num_speakers when that is > 1, and never
  // negative, checked before any ORT run ("piper-plus: speaker_id:
  // out-of-range", inference-input-contract.toml [speaker_id]). A JSONL
  // line's speaker_id is checked per line (processLine).
  if (runConfig.speakerId) {
      try {
          piper::checkSpeakerId(*runConfig.speakerId, voice.modelConfig);
      } catch (const std::invalid_argument& e) {
          cerr << e.what() << endl;
          return EXIT_FAILURE;
      }
  }

  // Text input needs phoneme_id_map ([config_file.missing_field]); JSONL
  // phoneme ids do not. A null phoneme_id_map is the absent key
  // ([config_file.wrong_dtype] null, case config-pid-map-null-text).
  if (!runConfig.jsonInput && !runConfig.testMode &&
      (!voice.configRoot.contains("phoneme_id_map") ||
       voice.configRoot["phoneme_id_map"].is_null())) {
      cerr << "piper-plus: config: missing-field (" << runConfig.modelConfigPath.string()
           << ": phoneme_id_map, needed for text input)" << endl;
      return EXIT_FAILURE;
  }

  // ORT warmup (docs/spec/ort-session-contract.toml [warmup]). The flag is
  // checked here; PIPER_PLUS_DISABLE_WARMUP inside warmupModel(). This call
  // was lost in #579, leaving --no-warmup with nothing to switch off (#1073).
  if (!runConfig.noWarmup && !runConfig.testMode) {
      piper::warmupModel(voice.session);
  }

  // Resolve --language (a numeric id or a code; pt-PT / pt-pt also pick the
  // European Portuguese phonemizer). A code the model's language_id_map
  // lacks or an out-of-range id ends the run; a model without a map warns
  // and goes on (Issue #1019 / #1399, language_code.hpp), except for text
  // input with a code no phonemizer reads ("xx"), which ends the run before
  // inference (cli-flag-contract.toml [language_resolution]
  // no_map_unknown_text_code). With --json-input the code is checked again
  // for each text line that has no language of its own (processLine);
  // --raw-phonemes reads no text.
  if (runConfig.language) {
      try {
          const bool textInput = !runConfig.jsonInput && !runConfig.rawPhonemes;
          const auto selection = piper::resolveLanguageOption(runConfig.language.value(),
                                                              voice.modelConfig, textInput);
          if (!selection.warning.empty()) {
              spdlog::warn("{}", selection.warning);
              g_warnedNoLanguageMap = true;
          }
          piper::applyLanguageSelection(voice.synthesisConfig, selection);
          if (selection.languageId) {
              spdlog::info("Resolved language '{}' to ID {}", runConfig.language.value(),
                           selection.languageId.value());
          }
      } catch (const piper::LanguageCodeError& e) {
          // "piper-plus: language_id: unknown-language-code / out-of-range (...)"
          cerr << e.what() << endl;
          return EXIT_FAILURE;
      }
  }

  // Warn if languageId is set but model has no lid input
  if (voice.synthesisConfig.languageId.has_value() &&
      voice.synthesisConfig.languageId.value() != 0 &&
      !voice.session.hasLidInput) {
    spdlog::warn("Model does not support language selection (no lid input), "
                 "language_id={} will be ignored",
                 voice.synthesisConfig.languageId.value());
  }

  try {
    piper::initialize(piperConfig);
  } catch (const std::exception& e) {
    spdlog::error("Failed to initialize piper: {}", e.what());
    return EXIT_FAILURE;
  }

  // Scales (#1071): a flag given wins, even with the fallback value; a flag
  // left out takes the config's `inference` section, then 0.4 / 1.0 / 0.5.
  {
      piper::ScaleOverrides given;
      given.noiseScale = runConfig.noiseScale;
      given.lengthScale = runConfig.lengthScale;
      given.noiseW = runConfig.noiseW;
      const auto scales = piper::resolveInferenceScales(voice.configRoot, given);
      voice.synthesisConfig.noiseScale = scales.noiseScale;
      voice.synthesisConfig.lengthScale = scales.lengthScale;
      voice.synthesisConfig.noiseW = scales.noiseW;
      spdlog::debug("Scales: noise_scale={}, length_scale={}, noise_w={}", scales.noiseScale,
                    scales.lengthScale, scales.noiseW);
  }

  if (runConfig.sentenceSilenceSeconds) {
    voice.synthesisConfig.sentenceSilenceSeconds =
        runConfig.sentenceSilenceSeconds.value();
  }

  if (runConfig.phonemeSilenceSeconds) {
      // A key the config lists in phoneme_id_aliases stops the run before
      // synthesis (docs/spec/phoneme-alias-contract.toml [phoneme_silence]).
      try {
          piper::checkPhonemeSilenceAliases(*runConfig.phonemeSilenceSeconds,
                                            voice.phonemizeConfig.phonemeIdAliases);
      } catch (const std::invalid_argument& e) {
          cerr << e.what() << endl;
          return EXIT_FAILURE;
      }
    if (!voice.synthesisConfig.phonemeSilenceSeconds) {
      // Overwrite
      voice.synthesisConfig.phonemeSilenceSeconds =
          runConfig.phonemeSilenceSeconds;
    } else {
      // Merge
      for (const auto &[phoneme, silenceSeconds] :
           *runConfig.phonemeSilenceSeconds) {
        voice.synthesisConfig.phonemeSilenceSeconds->try_emplace(
            phoneme, silenceSeconds);
      }
    }

  } // if phonemeSilenceSeconds

  // Voice cloning: resolve speaker embedding.
  // --speaker-embedding: load from raw float32 LE binary (cross-runtime
  //                      format) or .npy. A zero-shot model gets it padded or
  //                      truncated to its speaker_embedding width, resolved at
  //                      load (#1082); a model with a mask needs that width.
  // --reference-audio:   currently unsupported in the C++ runtime; emit a
  //                      clear error rather than silently ignore the user's
  //                      intent. Use the Python/Rust runtime to pre-compute
  //                      the embedding and pass it via --speaker-embedding.
  if (runConfig.referenceAudioPath) {
      // One plain line, also under --quiet ([runtime_feed.cli]).
      cerr << "piper-plus: reference-audio: not-implemented (the C++ runtime has no "
              "speaker encoder; pre-compute the embedding with the Python or Rust "
              "runtime, save it as raw float32 little-endian or .npy, and pass it via "
              "--speaker-embedding <path>)"
           << endl;
      return EXIT_FAILURE;
  }
  if (runConfig.speakerEmbeddingPath) {
      // Read once, as .npy or raw float32 told apart by the file's magic, like
      // the Rust, Go and C# CLIs (speaker_embedding_io.hpp). It used to be read
      // twice, the second time always as raw, so a .npy file reached the model
      // with its header bytes as values (issue #1422).
      try {
          auto emb = readSpeakerEmbeddingFileForCli(*runConfig.speakerEmbeddingPath);
          // Voice cloning with a mask: the model's own dimension, exactly.
          // Zero-shot: the model's declared width, padded or truncated.
          if (!fitSpeakerEmbeddingForModel(emb, voice.session)) {
              // Only a model with no speaker_embedding input ignores it.
              spdlog::warn(
                  "Model has no speaker_embedding input; --speaker-embedding "
                  "will be ignored.");
          }
          spdlog::info("Loaded speaker embedding: {} values from {}", emb.size(),
                       runConfig.speakerEmbeddingPath->string());
          voice.synthesisConfig.speakerEmbedding = std::move(emb);
      } catch (const std::exception& e) {
          // Every message here starts with "piper-plus: speaker_embedding: "
          // (file-not-found / unreadable / wrong-dim).
          cerr << e.what() << endl;
          return EXIT_FAILURE;
      }
  }

  // カスタム辞書の初期化
  std::unique_ptr<piper::CustomDictionary> customDict;
  if (!runConfig.customDictPaths.empty()) {
    customDict = std::make_unique<piper::CustomDictionary>();
    for (const auto& dictPath : runConfig.customDictPaths) {
      try {
        customDict->loadDictionary(dictPath.string());
        spdlog::info("Loaded custom dictionary: {}", dictPath.string());
      } catch (const std::exception& e) {
        spdlog::error("Failed to load custom dictionary {}: {}",
                      dictPath.string(), e.what());
      }
    }
  }

  if (runConfig.outputType == OUTPUT_DIRECTORY) {
      // Created with its parents when missing; a path that is not a directory
      // is one "piper-plus: output-dir: not-a-directory (...)" line, exit 1
      // (docs/spec/output-file-contract.toml [output_dir]).
      try {
          runConfig.outputPath =
              filesystem::absolute(piper_plus::ensureOutputDir(runConfig.outputGiven));
      } catch (const piper_plus::OutputFileError& e) {
          cerr << e.what() << endl;
          piper::terminate(piperConfig);
          return EXIT_FAILURE;
      }
    spdlog::info("Output directory: {}", runConfig.outputPath.value().string());
  }

  string line;
  piper::SynthesisResult result;

  // A synthesis error (e.g. "piper-plus: output: wrong-dtype" for a model
  // whose audio output is not float32) is printed as is, and the CLI exits
  // with an error, instead of aborting on an uncaught exception.
  //
  // An SSML document longer than the contract's size limit
  // (docs/spec/ssml-contract.toml [size_limit], #1080) makes the parser throw
  // std::length_error. With --text the run fails; on stdin the line is
  // skipped, the remaining lines are still synthesized, and the exit status
  // is EXIT_FAILURE.
  bool inputRejected = false;
  try {
      if (runConfig.textInput) {
          // Single-shot mode: process text from --text and exit
          line = runConfig.textInput.value();
          try {
              processLine(line, runConfig, piperConfig, voice, result, false, customDict);
          } catch (const std::length_error& e) {
              spdlog::error("{}", e.what());
              inputRejected = true;
          }
      } else {
          // Interactive mode: read lines from stdin. In JSON input mode a blank
          // line is no utterance, and N of "[JSONL line N]" counts every
          // physical line, blank ones included ([jsonl] line_number).
          std::size_t physicalLine = 0;
          while (getline(cin, line)) {
              ++physicalLine;
              if (runConfig.jsonInput &&
                  line.find_first_not_of(" \t\r\n\f\v") == std::string::npos) {
                  continue;
              }
              try {
                  processLine(line, runConfig, piperConfig, voice, result, runConfig.jsonInput,
                              customDict, physicalLine);
              } catch (const std::length_error& e) {
                  spdlog::error("Input line skipped: {}", e.what());
                  inputRejected = true;
              }
          }
      }
  } catch (const piper_plus::BrokenPipe&) {
      // The reader of stdout / stderr went away: stop, say nothing, exit 0
      // ([std_device].broken_pipe).
      return EXIT_SUCCESS;
  } catch (const Ort::Exception& e) {
      // ONNX Runtime's run failed: one "piper-plus: inference: run-failed
      // (<reason>)" line ([error_line]). Its own log line is off
      // (ORT_LOGGING_LEVEL_FATAL, [ort_log]).
      cerr << piper_plus::inferenceRunFailedLine(e.what()) << endl;
      piper::terminate(piperConfig);
      return EXIT_FAILURE;
  } catch (const std::exception& e) {
      cerr << e.what() << endl;
      piper::terminate(piperConfig);
      return EXIT_FAILURE;
  }

  piper::terminate(piperConfig);

  return inputRejected ? EXIT_FAILURE : EXIT_SUCCESS;
}

// ----------------------------------------------------------------------------

void rawOutputProc(vector<int16_t>& sharedAudioBuffer, mutex& mutAudio, condition_variable& cvAudio,
                   bool& audioReady, bool& audioFinished, std::atomic<bool>& stdoutClosed) {
    vector<int16_t> internalAudioBuffer;
    while (true) {
        {
            unique_lock lockAudio{mutAudio};
            cvAudio.wait(lockAudio, [&audioReady] { return audioReady; });

            if (sharedAudioBuffer.empty() && audioFinished) {
                break;
            }

            copy(sharedAudioBuffer.begin(), sharedAudioBuffer.end(),
                 back_inserter(internalAudioBuffer));

            sharedAudioBuffer.clear();

            if (!audioFinished) {
                audioReady = false;
            }
        }

        // Straight to fd 1, as a WAV on stdout is written. A reader that went
        // away (EPIPE) stops the writing; processLine then ends the run with exit
        // 0 and no message ([std_device].broken_pipe).
        if (!stdoutClosed && !internalAudioBuffer.empty()) {
            try {
                piper_plus::writeStdStream(
                    piper_plus::StdStream::Out, "output-raw", "-",
                    std::string(reinterpret_cast<const char*>(internalAudioBuffer.data()),
                                sizeof(int16_t) * internalAudioBuffer.size()));
            } catch (const piper_plus::BrokenPipe&) {
                stdoutClosed = true;
            } catch (const std::exception& e) {
                // Any other write error stops the writing too; it used to be
                // dropped silently by the stream's badbit.
                spdlog::error("{}", e.what());
                stdoutClosed = true;
            }
        }
        internalAudioBuffer.clear();
    }

}  // rawOutputProc

// ----------------------------------------------------------------------------

// Synthesize an SSML document into a contiguous int16 audio buffer.
//
// Iterates over segments produced by piper::ssml::parse(), synthesizes each
// non-empty text segment with per-segment length_scale, and inserts silence
// for `<break>` segments. The original length_scale is restored before
// returning. Used by `--ssml` mode for the standard WAV output paths.
// Write a minimal RIFF/WAVE header followed by 16-bit mono PCM samples.
// We re-implement this locally rather than #include "wavfile.hpp" because
// that header defines `writeWavHeader` with external linkage at namespace
// scope, and piper_common.a already exports it — including it in main.cpp
// causes a duplicate-symbol linker error.
// `audioBuffer` holds INTERLEAVED samples, matching writeWavHeader and
// piper_plus::timing::ConcatCursor (issue #693). `channels` was hardcoded to
// 1 here and `voice.synthesisConfig.channels` was never read, so a
// multi-channel config would have produced a mono header over interleaved
// data.
static void writeWavFromBuffer(const vector<int16_t> &audioBuffer,
                               int sampleRate, int channels,
                               std::ostream &out) {
  const uint32_t numSamples = static_cast<uint32_t>(audioBuffer.size());
  const uint16_t numChannels = static_cast<uint16_t>(std::max(1, channels));
  const uint16_t bitsPerSample = 16;
  const uint16_t blockAlign = numChannels * (bitsPerSample / 8);
  const uint32_t byteRate = static_cast<uint32_t>(sampleRate) * blockAlign;
  // numSamples is interleaved, so the byte count is samples x sample width,
  // NOT samples x blockAlign (which would multiply by channels a second
  // time).
  const uint32_t dataSize = numSamples * (bitsPerSample / 8);
  const uint32_t chunkSize = dataSize + 36;

  auto wU32 = [&](uint32_t v) {
    char b[4] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF),
                 static_cast<char>((v >> 16) & 0xFF),
                 static_cast<char>((v >> 24) & 0xFF)};
    out.write(b, 4);
  };
  auto wU16 = [&](uint16_t v) {
    char b[2] = {static_cast<char>(v & 0xFF),
                 static_cast<char>((v >> 8) & 0xFF)};
    out.write(b, 2);
  };

  out.write("RIFF", 4);
  wU32(chunkSize);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  wU32(16);              // fmt chunk size
  wU16(1);               // PCM format
  wU16(numChannels);
  wU32(static_cast<uint32_t>(sampleRate));
  wU32(byteRate);
  wU16(blockAlign);
  wU16(bitsPerSample);
  out.write("data", 4);
  wU32(dataSize);
  out.write(reinterpret_cast<const char *>(audioBuffer.data()),
            sizeof(int16_t) * audioBuffer.size());
}

void processLine(string line, RunConfig& runConfig, piper::PiperConfig& piperConfig,
                 piper::Voice& voice, piper::SynthesisResult& result, bool jsonInput,
                 std::unique_ptr<piper::CustomDictionary>& customDict, std::size_t jsonlLine) {
    auto outputType = runConfig.outputType;
    auto speakerId = voice.synthesisConfig.speakerId;
    auto languageId = voice.synthesisConfig.languageId;
    auto europeanPortuguese = voice.synthesisConfig.europeanPortuguese;
    auto languageCode = voice.synthesisConfig.languageCode;
    auto speakerEmbedding = voice.synthesisConfig.speakerEmbedding;
    std::optional<filesystem::path> maybeOutputPath = runConfig.outputPath;
    // The output path as the user wrote it (-f, or the JSONL line's
    // output_file): opened as is and named by an error line.
    std::string outputGiven = runConfig.outputGiven;

    // One SynthesisResult is shared by every stdin line, and the timing file is
    // rewritten per line, so the timing fields must start empty for each line.
    // The library entry points reset them too, but the SSML branch below
    // synthesizes into per-segment results and never touches `result`, which
    // would otherwise publish the PREVIOUS line's phonemes as this line's
    // timing (issue #652). audioSeconds / inferSeconds are deliberately left
    // alone: their cross-line accumulation is the existing RTF semantics.
    result.phonemeTimings.clear();
    result.hasTimingInfo = false;
    g_lineDurationsWarning.reset();

    // Samples this line handed to the output sink. The timing aggregate total is
    // the emitted stream length per `[concatenation].aggregate_total_duration_ms`
    // (issue #662), and nothing in SynthesisResult carries it: `audioSeconds`
    // sums the per-unit decoder output and excludes the inter-unit silence, and
    // adding a field would change the struct's layout, which the ABI gate
    // (`ABI diff (libpiper_plus.so head vs base)`) treats as a break. Every
    // output mode therefore records it here.
    std::size_t emittedSamples = 0;

    // External prosody features (from JSON input)
    std::vector<piper::ProsodyFeature> externalProsody;
    const std::vector<piper::ProsodyFeature>* externalProsodyPtr = nullptr;

    // External phoneme IDs (from JSON input). When non-empty, bypasses G2P
    // entirely and feeds the IDs straight into piper::synthesize. Mirrors
    // the Rust / Go / C# / Python `phoneme_ids` JSONL contract.
    std::vector<piper::PhonemeId> externalPhonemeIds;

    if (jsonInput) {
        // Every error of the line's input is one "piper-plus: <field>: <code>
        // (...)" line that ends with " [JSONL line N]" (N: the physical stdin line,
        // blank lines counted; docs/spec/inference-input-contract.toml [jsonl]),
        // thrown before anything is synthesized; main() prints it and exits 1.
        try {
            const json lineRoot = parseJsonlLine(line);

            // phoneme_ids (G2P bypass) when given; else the line's text. A line
            // with neither (or "phoneme_ids": null and no text) is
            // "phoneme_ids: missing" ([phoneme_ids.jsonl]).
            const auto text = jsonlString(lineRoot, "text");
            if (lineRoot.contains("phoneme_ids") && !lineRoot["phoneme_ids"].is_null()) {
                externalPhonemeIds =
                    jsonlPhonemeIds(lineRoot["phoneme_ids"], phonemeIdUpperBound(voice.configRoot));
                // text becomes optional when phoneme_ids is present
                line = text.value_or(std::string{});
            } else if (text) {
                line = *text;
            } else {
                throw std::invalid_argument(
                    "piper-plus: phoneme_ids: missing (the line has neither phoneme_ids nor text)");
            }

            if (lineRoot.contains("output_file") && runConfig.streamingMode) {
                // --streaming writes every line to stdout (issue #1089); say so rather
                // than drop the field without a word.
                spdlog::warn(
                    "--streaming writes raw PCM to stdout; the line's "
                    "\"output_file\" ({}) is not written",
                    lineRoot["output_file"].dump());
            } else if (auto outputFile = jsonlString(lineRoot, "output_file")) {
                // Override output WAV file path
                outputType = OUTPUT_FILE;
                outputGiven = *outputFile;
                maybeOutputPath = filesystem::path(outputGiven);
            }

            // speaker_id: a JSON integer >= 0 ([runtime_feed.jsonl_ids]) below
            // config num_speakers when that is > 1 ([speaker_id]); it wins over
            // --speaker (cli-flag-contract.toml [speaker_resolution]).
            if (auto sid = jsonlNonNegativeId(lineRoot, "speaker_id")) {
                piper::checkSpeakerId(*sid, voice.modelConfig);
                voice.synthesisConfig.speakerId = static_cast<piper::SpeakerId>(*sid);
            } else if (auto speakerName = jsonlString(lineRoot, "speaker")) {
                // Resolve to id using speaker id map
                if ((voice.modelConfig.speakerIdMap) &&
                    (voice.modelConfig.speakerIdMap->count(*speakerName) > 0)) {
                    voice.synthesisConfig.speakerId =
                        (*voice.modelConfig.speakerIdMap)[*speakerName];
                } else {
                    spdlog::warn("No speaker named: {}", *speakerName);
                }
            }

            // The line's language_id / language follow the --language rules: an
            // unknown code ("language_id: unknown-language-code") or an
            // out-of-range id ("language_id: out-of-range": not one of the
            // language_id_map's values, or without a map outside
            // [0, num_languages) when num_languages >= 2) ends the run, a model
            // without a language_id_map and with num_languages <= 1 warns once
            // ("language_id" wins over "language"; Issue #1019 /
            // #1399, language_code.hpp). Before that, language_id must be a JSON
            // integer >= 0 (else one wrong-dtype / out-of-range line,
            // [runtime_feed.jsonl_ids]) and language a string; null is "not given",
            // as is "language": "". The id resolved here is fed as is: the engine
            // does not narrow it ([runtime_feed].lid).
            const auto jsonLid = jsonlNonNegativeId(lineRoot, "language_id");
            std::optional<std::string> lineLanguage;
            if (lineRoot.contains("language") && !lineRoot["language"].is_null()) {
                if (!lineRoot["language"].is_string()) {
                    throw std::invalid_argument(
                        std::string("piper-plus: language_id: wrong-dtype (language is ") +
                        lineRoot["language"].type_name() + ", expected a language code)");
                }
                if (!lineRoot["language"].get<std::string>().empty()) {
                    lineLanguage = lineRoot["language"].get<std::string>();
                }
            }
            // A text line reads its code through a phonemizer: without a map, a
            // code none reads ("xx") is an error, from the line or from
            // --language (no_map_unknown_text_code). A phoneme_ids line needs
            // no phonemizer and only warns (jsonl_language_code).
            const bool textLine = externalPhonemeIds.empty();
            if (textLine && !jsonLid && !lineLanguage && runConfig.language) {
                piper::resolveLanguageOption(*runConfig.language, voice.modelConfig, true);
            }
            if (jsonLid || lineLanguage) {
                const auto selection =
                    jsonLid    ? piper::resolveLanguageId(*jsonLid, voice.modelConfig)
                    : textLine ? piper::resolveTextLanguageCode(*lineLanguage, voice.modelConfig)
                               : piper::resolveLanguageCode(*lineLanguage, voice.modelConfig);
                if (!selection.warning.empty() && !g_warnedNoLanguageMap) {
                    spdlog::warn("{}", selection.warning);
                    g_warnedNoLanguageMap = true;
                }
                piper::applyLanguageSelection(voice.synthesisConfig, selection);
            }

            // Override speaker embedding from a JSON array of floats
            // (jsonlSpeakerEmbedding). Unlike --speaker-embedding it is not fitted
            // to the model, and it wins over the flag: only null / no key keeps the
            // flag's embedding, [] is wrong-dim ([runtime_feed.jsonl_speaker_embedding]).
            if (auto emb = jsonlSpeakerEmbedding(lineRoot, voice.session)) {
                if (voice.session.hasSpeakerEmbeddingInput || voice.session.hasSpeakerEmbedding) {
                    voice.synthesisConfig.speakerEmbedding = std::move(*emb);
                } else {
                    spdlog::warn(
                        "Model has no speaker_embedding input; the JSONL "
                        "speaker_embedding is ignored.");
                }
            }

            // prosody_features: object / [a1,a2,a3] / null per phoneme id, validated
            // here (before short-text padding, with or without the model input) per
            // docs/spec/inference-input-contract.toml [prosody_features.jsonl]. Lines
            // that carry `text` instead of `phoneme_ids` ignore the field: their
            // prosody comes from G2P (Issue #1086).
            if (!externalPhonemeIds.empty()) {
                if (auto rows = piper::parseJsonlProsody(lineRoot, externalPhonemeIds.size())) {
                    for (const auto& row : *rows) {
                        externalProsody.push_back(piper::ProsodyFeature{row[0], row[1], row[2]});
                    }
                    externalProsodyPtr = &externalProsody;
                }
            }
        } catch (const std::exception& e) {
            const std::string message = e.what();
            if (message.rfind("piper-plus: ", 0) == 0 && jsonlLine > 0) {
                throw std::runtime_error(message + " [JSONL line " + std::to_string(jsonlLine) +
                                         "]");
            }
            throw;
        }
    }

    // Before the custom dictionary and SSML detection
    // (docs/spec/input-sanitize-contract.toml).
    line = piper::stripControlChars(line);

    // A blank --raw-phonemes line is no utterance (rules.raw of
    // tests/fixtures/phoneme_input/inline_cases.json): no audio and no file, as
    // the C# and Python CLIs skip a blank input line. --output_file joins all of
    // stdin first and is checked below, after the join.
    if (runConfig.rawPhonemes && !jsonInput && outputType != OUTPUT_FILE &&
        piper::isBlankRawPhonemeLine(line)) {
        return;
    }

    // Apply custom dictionary
    if (customDict && !line.empty()) {
        line = customDict->applyToText(line);
    }

    // Timestamp is used for path to output WAV file
    const auto now = chrono::system_clock::now();
    const auto timestamp =
        chrono::duration_cast<chrono::nanoseconds>(now.time_since_epoch()).count();

    // SSML mode is enabled either explicitly (--ssml) or by auto-detection.
    // Disabled for json_input and raw-phonemes modes (mutually exclusive
    // input formats). When enabled, the input is parsed into segments which
    // are synthesized in order with per-segment length_scale + silence; the
    // resulting buffer is then written as a single WAV.
    const bool ssmlActive =
        !runConfig.rawPhonemes && !jsonInput && (runConfig.ssmlMode || piper::ssml::isSsml(line));

    // The output path is echoed on stdout after a WAV written to a regular
    // path (upstream compatibility), but not when the audio or the timing goes
    // to a std device: nothing else is written to that stream
    // (docs/spec/output-file-contract.toml [std_device]).
    const bool timingToStdDevice =
        runConfig.outputTimingPath &&
        piper_plus::classifyStdDevice(runConfig.outputTimingGiven) != piper_plus::StdStream::None;
    // The complete WAV of audioBuffer, written only once synthesis is done.
    auto wavBytes = [&voice](const vector<int16_t>& audioBuffer) {
        std::ostringstream wav(std::ios::binary);
        writeWavFromBuffer(audioBuffer, voice.synthesisConfig.sampleRate,
                           voice.synthesisConfig.channels, wav);
        return wav.str();
    };

    if (outputType == OUTPUT_DIRECTORY) {
        // In --text mode, use "output.wav" instead of timestamp
        stringstream outputName;
        // Pin the classic locale. main() installs a global "en_US.UTF-8" locale,
        // and every stream constructed after that inherits its numpunct, which
        // groups thousands -- the nanosecond timestamp came out as
        // "1,790,576,108,571,824,000.wav" (measured). Commas in a filename are
        // legal but break shell globbing and any consumer that parses the name,
        // and the grouping only appears where that locale exists, since main()
        // falls back to the classic locale when the runtime lacks it. Same defect
        // class as the TSV/SRT writers, which pin the locale for the same reason.
        outputName.imbue(std::locale::classic());
        if (runConfig.textInput) {
            outputName << "output.wav";
        } else {
            // Timestamp plus a monotonic counter. The timestamp alone is not
            // unique: two utterances can land in the same clock tick, and the
            // second file then overwrites the first with exit code 0 and a
            // "Wrote ..." line for both (issue #696, measured on the Python CLI
            // where the clock is coarser). chrono::system_clock has a finer
            // resolution than Python's monotonic on Windows, so a collision here
            // is far less likely -- but "less likely" is not a guarantee, and the
            // failure mode is silent data loss.
            //
            // Zero-padded so names keep sorting in creation order; an unpadded
            // suffix would sort 10 before 2.
            static std::atomic<unsigned long long> autoNameCounter{0};
            outputName << timestamp << "_" << std::setfill('0') << std::setw(4)
                       << autoNameCounter.fetch_add(1) << ".wav";
        }
        filesystem::path outputPath = runConfig.outputPath.value();
        outputPath.append(outputName.str());

        // Reject an oversized SSML document before the WAV file is created, so
        // the error does not leave an empty file behind (#1080).
        if (ssmlActive) {
            piper::ssml::checkInputSize(line);
        }

        // Output audio to automatically-named WAV file in a directory. The file
        // is opened only after the synthesis succeeded, so a failure leaves no
        // file behind ([runtime_feed.cli].leave_output_on_failure).
        {
            vector<int16_t> audioBuffer;
            if (!externalPhonemeIds.empty()) {
                // Direct phoneme_ids path (JSONL --json-input bypass G2P)
                piper::phonemeIdsToAudio(piperConfig, voice, externalPhonemeIds, audioBuffer,
                                         result, externalProsodyPtr);
            } else if (runConfig.rawPhonemes) {
                auto phonemeType =
                    static_cast<piper::PhonemeTypeInt>(voice.phonemizeConfig.phonemeType);
                auto phonemes = piper::parseRawPhonemeLine(line, phonemeType,
                                                           &voice.phonemizeConfig.phonemeIdMap);
                piper::phonemesToAudio(piperConfig, voice, phonemes, audioBuffer, result);
            } else if (ssmlActive) {
                piper::synthesizeSsmlToBuffer(line, piperConfig, voice, result, audioBuffer);
            } else {
                piper::textToAudio(piperConfig, voice, line, audioBuffer, result, nullptr,
                                   externalProsodyPtr);
            }
            emittedSamples = audioBuffer.size();
            // <dir as given>/<name>: the same file as outputPath (the working
            // directory does not change), named in an error line as the user wrote
            // the directory.
            std::string fileGiven = runConfig.outputGiven;
            if (!fileGiven.empty() && fileGiven.back() != '/' && fileGiven.back() != '\\') {
                fileGiven += '/';
            }
            fileGiven += outputName.str();
            piper_plus::writeOutput("output-dir", fileGiven, wavBytes(audioBuffer));
        }
        if (!timingToStdDevice) {
            cout << outputPath.string() << endl;
        }
    } else if (outputType == OUTPUT_FILE) {
        if (!maybeOutputPath || maybeOutputPath->empty()) {
            throw runtime_error("No output path provided");
        }

        filesystem::path outputPath = maybeOutputPath.value();

        if (!jsonInput && !runConfig.textInput) {
            // Read all of standard input before synthesizing.
            // Otherwise, we would overwrite the output file for each line.
            stringstream text;
            text << line;
            while (getline(cin, line)) {
                text << " " << piper::stripControlChars(line);
            }

            line = text.str();
        }

        if (runConfig.rawPhonemes && !jsonInput && piper::isBlankRawPhonemeLine(line)) {
            spdlog::warn("No phonemes on stdin; nothing written to {}", outputPath.string());
            return;
        }

        // Reject an oversized SSML document before the WAV file is created
        // (#1080). `line` now holds all of stdin, which is what is parsed.
        if (ssmlActive) {
            piper::ssml::checkInputSize(line);
        }

        // Output audio to WAV file, opened (and an existing one truncated) only
        // after the synthesis succeeded ([runtime_feed.cli].leave_output_on_failure).
        {
            vector<int16_t> audioBuffer;
            if (!externalPhonemeIds.empty()) {
                // Direct phoneme_ids path (JSONL --json-input bypass G2P)
                piper::phonemeIdsToAudio(piperConfig, voice, externalPhonemeIds, audioBuffer,
                                         result, externalProsodyPtr);
            } else if (runConfig.rawPhonemes) {
                auto phonemeType =
                    static_cast<piper::PhonemeTypeInt>(voice.phonemizeConfig.phonemeType);
                auto phonemes = piper::parseRawPhonemeLine(line, phonemeType,
                                                           &voice.phonemizeConfig.phonemeIdMap);
                piper::phonemesToAudio(piperConfig, voice, phonemes, audioBuffer, result);
            } else if (ssmlActive) {
                piper::synthesizeSsmlToBuffer(line, piperConfig, voice, result, audioBuffer);
            } else {
                piper::textToAudio(piperConfig, voice, line, audioBuffer, result, nullptr,
                                   externalProsodyPtr);
            }
            emittedSamples = audioBuffer.size();
            // Opened (an existing file truncated) only now, as given: a symlink is
            // followed, mode and hard links are kept, a missing parent is an error,
            // and a std device name goes to its fd
            // (docs/spec/output-file-contract.toml).
            piper_plus::writeOutput("output-file", outputGiven, wavBytes(audioBuffer));
        }
        if (piper_plus::classifyStdDevice(outputGiven) == piper_plus::StdStream::None &&
            !timingToStdDevice) {
            cout << outputPath.string() << endl;
        }
    } else if (outputType == OUTPUT_STDOUT) {
        // Output WAV to stdout
        {
            vector<int16_t> audioBuffer;
            if (!externalPhonemeIds.empty()) {
                // Direct phoneme_ids path (JSONL --json-input bypass G2P)
                piper::phonemeIdsToAudio(piperConfig, voice, externalPhonemeIds, audioBuffer,
                                         result, externalProsodyPtr);
            } else if (runConfig.rawPhonemes) {
                auto phonemeType =
                    static_cast<piper::PhonemeTypeInt>(voice.phonemizeConfig.phonemeType);
                auto phonemes = piper::parseRawPhonemeLine(line, phonemeType,
                                                           &voice.phonemizeConfig.phonemeIdMap);
                piper::phonemesToAudio(piperConfig, voice, phonemes, audioBuffer, result);
            } else if (ssmlActive) {
                piper::synthesizeSsmlToBuffer(line, piperConfig, voice, result, audioBuffer);
            } else {
                piper::textToAudio(piperConfig, voice, line, audioBuffer, result, nullptr,
                                   externalProsodyPtr);
            }
            emittedSamples = audioBuffer.size();
            // Straight to fd 1, in order, with no seek ([std_device]).
            piper_plus::writeOutput("output-file", "-", wavBytes(audioBuffer));
        }
    } else if (outputType == OUTPUT_RAW) {
        // Raw output to stdout
        mutex mutAudio;
        condition_variable cvAudio;
        bool audioReady = false;
        bool audioFinished = false;
        vector<int16_t> audioBuffer;
        vector<int16_t> sharedAudioBuffer;
        std::atomic<bool> stdoutClosed{false};

#ifdef _WIN32
    // Needed on Windows to avoid terminal conversions
    setmode(fileno(stdout), O_BINARY);
    setmode(fileno(stdin), O_BINARY);
#endif

    // Reject an oversized SSML document before the output thread starts: an
    // exception after this point would destroy a joinable std::thread
    // (std::terminate) instead of reaching main()'s error report (#1080).
    if (ssmlActive) {
        piper::ssml::checkInputSize(line);
    }

    thread rawOutputThread(rawOutputProc, ref(sharedAudioBuffer), ref(mutAudio), ref(cvAudio),
                           ref(audioReady), ref(audioFinished), ref(stdoutClosed));
    // Signals the end of the audio and joins the output thread on every way
    // out of this block. The synthesis below may throw (e.g. "piper-plus:
    // output: wrong-dtype"); a joinable std::thread destroyed by the
    // unwinding calls std::terminate, so main() never printed the error.
    auto finishRawOutput = [&]() {
        if (!rawOutputThread.joinable()) {
            return;
        }
        {
            unique_lock lockAudio(mutAudio);
            audioReady = true;
            audioFinished = true;
            cvAudio.notify_one();
        }
        rawOutputThread.join();
    };
    struct RawOutputGuard {
        std::function<void()> finish;
        ~RawOutputGuard() { finish(); }
    } rawOutputGuard{finishRawOutput};
    if (runConfig.streamingMode) {
      // Streaming mode - use chunk callback
      spdlog::info("Using streaming mode for synthesis");
      auto chunkCallback = [&sharedAudioBuffer, &mutAudio, &cvAudio, &audioReady, &emittedSamples,
                            &stdoutClosed](const std::vector<int16_t>& chunk) {
          // The reader of stdout went away: synthesize no more sentences.
          if (stdoutClosed) {
              throw piper_plus::BrokenPipe();
          }
          emittedSamples += chunk.size();
          // Signal thread that audio chunk is ready
          {
              unique_lock lockAudio(mutAudio);
              copy(chunk.begin(), chunk.end(), back_inserter(sharedAudioBuffer));
              audioReady = true;
              cvAudio.notify_one();
          }
      };

      // Every chunk ends with the sentence silence (issue #1089).
      // textToAudio() folds it into each sentence of the text path and each
      // SSML segment; the one-chunk paths below get it appended here.
      auto appendSilence = [&voice](std::vector<int16_t>& chunk) {
          piper_plus::appendSentenceSilence(chunk, voice.synthesisConfig.sentenceSilenceSeconds,
                                            voice.synthesisConfig.sampleRate,
                                            voice.synthesisConfig.channels);
      };

      if (!externalPhonemeIds.empty()) {
          // JSONL `phoneme_ids` (G2P bypass), as the other output modes read
          // them: one utterance, handed over as one chunk. This branch used to
          // be missing, so --output-raw phonemized the line's `text` instead.
          piper::phonemeIdsToAudio(piperConfig, voice, externalPhonemeIds, audioBuffer, result,
                                   externalProsodyPtr);
          appendSilence(audioBuffer);
          chunkCallback(audioBuffer);
      } else if (runConfig.rawPhonemes) {
          // A --raw-phonemes line is one utterance, so one chunk and one
          // inference. It used to be cut into chunks of ten phonemes
          // (phonemesToAudioStreaming), each inferred on its own.
          auto phonemeType = static_cast<piper::PhonemeTypeInt>(voice.phonemizeConfig.phonemeType);
          auto phonemes =
              piper::parseRawPhonemeLine(line, phonemeType, &voice.phonemizeConfig.phonemeIdMap);
          piper::phonemesToAudio(piperConfig, voice, phonemes, audioBuffer, result);
          appendSilence(audioBuffer);
          chunkCallback(audioBuffer);
      } else if (ssmlActive) {
          // SSML is one unit, synthesized by the SSML path of the other
          // output modes (docs/spec/streaming-api-contract.toml
          // [buffering].ssml_emit_unit). The text path used to split the
          // markup into sentences as plain text.
          piper::synthesizeSsmlToBuffer(line, piperConfig, voice, result, audioBuffer);
          if (!audioBuffer.empty()) {
              chunkCallback(audioBuffer);
          }
      } else {
          // Use streaming synthesis for text
          piper::textToAudioStreaming(piperConfig, voice, line, audioBuffer, result, chunkCallback);
      }
    } else {
      // Regular mode - buffer all audio before output
      auto audioCallback = [&audioBuffer, &sharedAudioBuffer, &mutAudio,
                            &cvAudio, &audioReady, &emittedSamples]() {
        // Count here, not after the synthesis call: textToAudio clears
        // audioBuffer immediately after invoking this callback (the callback
        // contract is "you have copied the samples out"), so reading
        // audioBuffer.size() afterwards yields 0 and total_duration_ms would
        // silently fall back to max(end_ms) (issue #662).
        emittedSamples += audioBuffer.size();
        // Signal thread that audio is ready
        {
          unique_lock lockAudio(mutAudio);
          copy(audioBuffer.begin(), audioBuffer.end(),
               back_inserter(sharedAudioBuffer));
          audioReady = true;
          cvAudio.notify_one();
        }
      };

      if (!externalPhonemeIds.empty()) {
          // JSONL `phoneme_ids` (G2P bypass), as the other output modes read
          // them (this branch used to be missing).
          piper::phonemeIdsToAudio(piperConfig, voice, externalPhonemeIds, audioBuffer, result,
                                   externalProsodyPtr);
          audioCallback();
      } else if (runConfig.rawPhonemes) {
          // Parse raw phonemes from input
          auto phonemeType = static_cast<piper::PhonemeTypeInt>(voice.phonemizeConfig.phonemeType);
          auto phonemes =
              piper::parseRawPhonemeLine(line, phonemeType, &voice.phonemizeConfig.phonemeIdMap);
          piper::phonemesToAudio(piperConfig, voice, phonemes, audioBuffer, result, audioCallback);
      } else if (ssmlActive) {
          // The SSML path of the other output modes (this branch used to be
          // missing, so --output-raw read the markup as plain text).
          piper::synthesizeSsmlToBuffer(line, piperConfig, voice, result, audioBuffer);
          audioCallback();
      } else {
          piper::textToAudio(piperConfig, voice, line, audioBuffer, result, audioCallback,
                             externalProsodyPtr);
      }
    }

    // Signal thread that there is no more audio and wait for it to finish
    spdlog::info("Waiting for audio to finish playing...");
    finishRawOutput();
    if (stdoutClosed) {
        throw piper_plus::BrokenPipe();
    }
    }

  spdlog::info("Real-time factor: {} (infer={} sec, audio={} sec)",
               result.realTimeFactor, result.inferSeconds,
               result.audioSeconds);

  // Output phoneme timing information if requested
  if (runConfig.outputTimingPath && result.hasTimingInfo) {
      // The bytes are written in binary mode (writeRegularFile opens with
      // _O_BINARY): MSVC's text mode would translate every '\n' into "\r\n",
      // while the contract pins '\n'
      // (docs/spec/phoneme-timing-contract.toml [output_formats]).
      // Written after the WAV, which is complete by now: a WAV that could not
      // be written threw before this point, so no timing file is created and an
      // existing one is left as it was. Rendered in memory, then written by the
      // same rules as the WAV (docs/spec/output-file-contract.toml [timing]).
      {
          std::ostringstream timingFile(std::ios::binary);
          if (runConfig.timingFormat == RunConfig::FORMAT_JSON) {
              // Pass the emitted sample count so total_duration_ms is the stream
              // length the caller received, not max(end_ms) over the entries
              // (issue #662). Falls back to the legacy overload only if no output
              // mode recorded a count, which would make the derived value wrong in
              // the other direction.
              if (emittedSamples > 0) {
                  piper::outputTimingsAsJSON(result.phonemeTimings, timingFile, line,
                                             voice.synthesisConfig.sampleRate,
                                             // frame_shift_ms is hop / sample_rate:
                                             // the config's audio.hop_size, not the
                                             // constant 256 (issue #1084 item 2).
                                             piper::configHopSize(voice.configRoot), emittedSamples,
                                             voice.synthesisConfig.channels);
              } else {
                  piper::outputTimingsAsJSON(result.phonemeTimings, timingFile, line,
                                             voice.synthesisConfig.sampleRate,
                                             piper::configHopSize(voice.configRoot));
              }
          } else if (runConfig.timingFormat == RunConfig::FORMAT_TSV) {
              piper::outputTimingsAsTSV(result.phonemeTimings, timingFile);
          } else if (runConfig.timingFormat == RunConfig::FORMAT_SRT) {
              piper::outputTimingsAsSRT(result.phonemeTimings, timingFile,
                                        static_cast<double>(voice.synthesisConfig.sampleRate));
          }
          piper_plus::writeOutput("output-timing", runConfig.outputTimingGiven, timingFile.str());
          spdlog::info("Wrote phoneme timing to {}", runConfig.outputTimingGiven);
      }
  } else if (runConfig.outputTimingPath) {
      // Say so instead of exiting 0 with nothing written. A silent skip here is
      // byte-for-byte the observable behaviour of issue #652 (no file, no
      // message, exit 0), so a user could not tell a broken build from a model
      // that simply has no `durations` output. Not an error: a model without
      // duration support is a legitimate input, and failing the run would break
      // callers that pass --output-timing unconditionally. It is one
      // "piper-plus: durations: <code> (...)" line ending with where the
      // timing was not written ([runtime_feed].durations_dtype_warning), also
      // under --quiet:
      //   wrong-dtype  the durations output is not float32
      //   missing      the graph has no durations output
      //   unavailable  float32 durations, but none aligned with this input
      //                (e.g. an SSML document of <break> only, no phonemes)
      const std::string notWritten =
          "; no timing written to " + runConfig.outputTimingPath.value().string();
      if (g_lineDurationsWarning) {
          printTimingNotWrittenLine(*g_lineDurationsWarning + notWritten);
          g_lineDurationsWarning.reset();
      } else if (!voice.session.hasDurationOutput) {
          printTimingNotWrittenLine(
              "piper-plus: durations: missing (the model has no durations output)" + notWritten);
      } else {
          printTimingNotWrittenLine(
              "piper-plus: durations: unavailable (no phoneme durations aligned with this "
              "input)" +
              notWritten);
      }
  }
  if (g_lineDurationsWarning) {
      printWarningLine(*g_lineDurationsWarning);
      g_lineDurationsWarning.reset();
  }

  // Restore config (--json-input)
  voice.synthesisConfig.speakerId = speakerId;
  voice.synthesisConfig.languageId = languageId;
  voice.synthesisConfig.europeanPortuguese = europeanPortuguese;
  voice.synthesisConfig.languageCode = languageCode;
  voice.synthesisConfig.speakerEmbedding = speakerEmbedding;

}  // processLine

// ----------------------------------------------------------------------------

void printUsage(char *argv[]) {
  cerr << endl;
  cerr << "usage: " << argv[0] << " [options]" << endl;
  cerr << endl;
  cerr << "options:" << endl;
  cerr << "   -h        --help              show this message and exit" << endl;
  cerr << "   -m  FILE  --model       FILE  path to onnx model file" << endl;
  cerr << "   -c  FILE  --config      FILE  path to model config file "
          "(default: model path + .json, fallback: config.json in model dir)"
       << endl;
  cerr << "   -t  TEXT  --text        TEXT  text to synthesize (no stdin required)" << endl;
  cerr << "   -f  FILE  --output_file FILE  path to output WAV file ('-' for "
          "stdout)"
       << endl;
  cerr << "   -d  DIR   --output_dir  DIR   path to output directory (default: "
          "cwd)"
       << endl;
  cerr << "   --output_raw                  output raw audio to stdout as it "
          "becomes available"
       << endl;
  cerr << "   -s  NUM   --speaker     NUM   id of speaker (default: 0)" << endl;
  cerr << "   --speaker-embedding     FILE  path to speaker embedding file "
          "(float32 values, raw binary or .npy). A zero-shot model takes them "
          "at its speaker_embedding width (fewer are padded with zeros, more "
          "truncated); a model with speaker_embedding_mask takes exactly its "
          "width"
       << endl;
  cerr << "   -l  CODE  --language    CODE  language code or id (default: auto)" << endl;
  cerr << "   --noise_scale           NUM   generator noise (default: config "
          "inference.noise_scale, else 0.4)"
       << endl;
  cerr << "   --length_scale          NUM   phoneme length (default: config "
          "inference.length_scale, else 1.0)"
       << endl;
  cerr << "   --noise_w               NUM   phoneme width noise (default: config "
          "inference.noise_w, else 0.5)"
       << endl;
  cerr << "   --sentence_silence      NUM   seconds of silence after each "
          "sentence (default: 0.2)"
       << endl;
  cerr << "   --phoneme-silence PHONEME:SECONDS  Set silence for a specific "
          "phoneme (alias: --phoneme_silence; legacy: PHONEME SECONDS)"
       << endl;
  cerr << "   --custom-dict       FILE       path to custom dictionary file(s), "
          "comma-separated"
       << endl;
  cerr << endl;
  cerr << "   Voice cloning:" << endl;
  cerr << "   --reference-audio          FILE  reference WAV for voice cloning "
          "(requires --speaker-encoder-model; not yet implemented in C++ runtime)"
       << endl;
  cerr << "   --speaker-embedding        FILE  pre-computed speaker embedding "
          "(raw float32 little-endian; mutually exclusive with --reference-audio)"
       << endl;
  cerr << "   --speaker-encoder-model    FILE  ECAPA-TDNN speaker encoder ONNX "
          "(required when using --reference-audio)"
       << endl;
  cerr << endl;
  cerr << "   Phoneme input: Use [[ phonemes ]] notation to specify exact pronunciation" << endl;
  cerr << "                  Example: echo \"Hello [[ h ə l o ʊ ]] world\" | piper-plus ..."
       << endl;
  cerr << endl;
  cerr << "   --json-input                  stdin input is lines of JSON "
          "instead of plain text"
       << endl;
  cerr << "   --use-cuda                    use CUDA execution provider"
       << endl;
  cerr << "   --gpu-device-id         NUM   GPU device ID for CUDA (default: 0)"
       << endl;
  cerr << "   --raw-phonemes                interpret input as raw phonemes (space-separated)"
       << endl;
  cerr << "   --ssml                        interpret input as SSML markup "
          "(<speak> / <break> / <prosody rate>)"
       << endl;
  cerr << "   --streaming                   synthesize sentence by sentence and write "
          "raw PCM int16 to stdout as each is ready (not with -f, -d, --output-timing "
          "or --test-mode)"
       << endl;
  cerr << "   --output-timing         FILE  output phoneme timing to FILE"
       << endl;
  cerr << "   --timing-format         FMT   timing output format: json|tsv|srt (default: json)"
       << endl;
  cerr << "   --list-models      [LANG]     list available voice models" << endl;
  cerr << "   --download-model   NAME       download a voice model" << endl;
  cerr << "   --model-dir        DIR        directory for downloaded models" << endl;
  cerr << endl;
  cerr << "   --no-warmup                   skip model warmup (faster startup, slower "
          "first inference)"
       << endl;
  cerr << "   --debug                       print DEBUG messages to the console"
       << endl;
  cerr << "   -q       --quiet              disable logging" << endl;
  cerr << endl;
  cerr << "environment variables:" << endl;
  cerr << "   PIPER_PLUS_DEFAULT_MODEL      default model path (if --model not specified)" << endl;
  cerr << "   PIPER_PLUS_DEFAULT_CONFIG     default config file path" << endl;
  cerr << "   PIPER_PLUS_MODEL_DIR          default model directory (if --model-dir not specified)" << endl;
  cerr << "   PIPER_PLUS_GPU_DEVICE_ID      GPU device ID for CUDA" << endl;
  cerr << endl;
}

// A flag given as the last argument, without its value: one line, exit 1
// ([runtime_feed.cli] argument_syntax_errors), not the whole usage text.
void ensureArg(int argc, char *argv[], int argi) {
  if ((argi + 1) >= argc) {
      throw std::invalid_argument(std::string("piper-plus: arguments: missing-value (") +
                                  argv[argi] + " needs a value; see --help)");
  }
}

// The flag's name in an error line: "--noise-scale" -> "noise-scale".
static std::string flagField(const std::string& flag) {
    std::string name = flag;
    while (!name.empty() && name.front() == '-') name.erase(name.begin());
    std::replace(name.begin(), name.end(), '_', '-');
    return name;
}

// A float flag's value, all of it (std::stof read "1.5x" as 1.5 and aborted
// the CLI on "abc"). A value that is not a number is "piper-plus: <flag>:
// wrong-dtype"; one beyond float is kept as an infinity, which the scale
// range check then refuses.
static float parseFloatArg(const std::string& flag, const char* value) {
    errno = 0;
    char* end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0') {
        throw std::invalid_argument("piper-plus: " + flagField(flag) + ": wrong-dtype ('" + value +
                                    "' is not a number)");
    }
    return parsed;
}

// An integer flag's value, all of it, as int64. Not an integer:
// "piper-plus: <field>: wrong-dtype"; beyond int64: "...: out-of-range".
static std::int64_t parseInt64Arg(const std::string& field, const char* value) {
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (end == value || *end != '\0') {
        throw std::invalid_argument("piper-plus: " + field + ": wrong-dtype ('" + value +
                                    "' is not an integer)");
    }
    if (errno == ERANGE) {
        throw std::invalid_argument("piper-plus: " + field + ": out-of-range ('" + value +
                                    "' is outside int64)");
    }
    return static_cast<std::int64_t>(parsed);
}

static int parseIntArg(const std::string& flag, const char* value) {
    const auto parsed = parseInt64Arg(flagField(flag), value);
    if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("piper-plus: " + flagField(flag) + ": out-of-range ('" + value +
                                    "' is outside int)");
    }
    return static_cast<int>(parsed);
}

// Parse command-line arguments
void parseArgs(int argc, char *argv[], RunConfig &runConfig) {
  optional<filesystem::path> modelConfigPath;
  // Output options written on the command line, which --streaming refuses
  // (cli_streaming.hpp). Defaults such as the output directory do not count.
  piper_plus::StreamingExplicitFlags streamingConflicts;

  // Check for GPU device ID environment variable
  const char* gpuDeviceEnv = std::getenv("PIPER_PLUS_GPU_DEVICE_ID");
  if (gpuDeviceEnv != nullptr) {
    try {
      runConfig.gpuDeviceId = std::stoi(gpuDeviceEnv);
      spdlog::debug("GPU device ID set from environment: {}", runConfig.gpuDeviceId);
    } catch (const std::exception& e) {
      spdlog::warn("Invalid PIPER_PLUS_GPU_DEVICE_ID environment variable: {}", gpuDeviceEnv);
    }
  }

  // Check for default model path environment variable
  const char* defaultModelEnv = std::getenv("PIPER_PLUS_DEFAULT_MODEL");
  if (defaultModelEnv != nullptr) {
    runConfig.modelPath = filesystem::path(defaultModelEnv);
    spdlog::debug("Default model path set from environment: {}", runConfig.modelPath.string());
  }

  // Check for default config path environment variable
  const char* defaultConfigEnv = std::getenv("PIPER_PLUS_DEFAULT_CONFIG");
  if (defaultConfigEnv != nullptr) {
    modelConfigPath = filesystem::path(defaultConfigEnv);
    spdlog::debug("Default config path set from environment: {}", modelConfigPath.value().string());
  }

  // Check for model directory environment variable
  const char* modelDirEnv = std::getenv("PIPER_PLUS_MODEL_DIR");
  if (modelDirEnv != nullptr) {
    runConfig.modelDir = filesystem::path(modelDirEnv);
    spdlog::debug("Model directory set from environment: {}", runConfig.modelDir.value().string());
  }

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];

    if (arg == "-m" || arg == "--model") {
      ensureArg(argc, argv, i);
      runConfig.modelPath = filesystem::path(argv[++i]);
    } else if (arg == "-c" || arg == "--config") {
      ensureArg(argc, argv, i);
      modelConfigPath = filesystem::path(argv[++i]);
    } else if (arg == "-f" || arg == "--output_file" ||
               arg == "--output-file") {
      ensureArg(argc, argv, i);
      streamingConflicts.outputFile = true;
      std::string filePath = argv[++i];
      runConfig.outputGiven = filePath;
      if (filePath == "-") {
        runConfig.outputType = OUTPUT_STDOUT;
        runConfig.outputPath = nullopt;
      } else {
        runConfig.outputType = OUTPUT_FILE;
        runConfig.outputPath = filesystem::path(filePath);
      }
    } else if (arg == "-d" || arg == "--output_dir" || arg == "--output-dir") {
      ensureArg(argc, argv, i);
      streamingConflicts.outputDir = true;
      runConfig.outputType = OUTPUT_DIRECTORY;
      runConfig.outputGiven = argv[++i];
      runConfig.outputPath = filesystem::path(runConfig.outputGiven);
    } else if (arg == "--output_raw" || arg == "--output-raw") {
      runConfig.outputType = OUTPUT_RAW;
    } else if (arg == "-s" || arg == "--speaker") {
      ensureArg(argc, argv, i);
      // Checked against config num_speakers once the voice is loaded (main).
      runConfig.speakerId = static_cast<piper::SpeakerId>(parseInt64Arg("speaker_id", argv[++i]));
    } else if (arg == "--speaker-embedding" || arg == "--speaker_embedding") {
      ensureArg(argc, argv, i);
      runConfig.speakerEmbeddingPath = filesystem::path(argv[++i]);
    } else if (arg == "-l" || arg == "--language") {
      ensureArg(argc, argv, i);
      // --language "" is no language (auto-detection), as when it is absent.
      std::string value = argv[++i];
      if (value.empty()) {
          runConfig.language.reset();
      } else {
          runConfig.language = std::move(value);
      }
    } else if (arg == "--noise_scale" || arg == "--noise-scale") {
      ensureArg(argc, argv, i);
      runConfig.noiseScale = parseFloatArg(arg, argv[++i]);
    } else if (arg == "--length_scale" || arg == "--length-scale") {
      ensureArg(argc, argv, i);
      runConfig.lengthScale = parseFloatArg(arg, argv[++i]);
    } else if (arg == "--noise_w" || arg == "--noise-w") {
      ensureArg(argc, argv, i);
      runConfig.noiseW = parseFloatArg(arg, argv[++i]);
    } else if (arg == "--sentence_silence" || arg == "--sentence-silence") {
      ensureArg(argc, argv, i);
      runConfig.sentenceSilenceSeconds = parseFloatArg(arg, argv[++i]);
    } else if (arg == "--phoneme_silence" || arg == "--phoneme-silence") {
      ensureArg(argc, argv, i);
      const auto first = std::string(argv[++i]);
      std::optional<std::string> legacySeconds;
      const auto nextArg = (i + 1 < argc) ? std::optional<std::string>(argv[i + 1]) : std::nullopt;
      const auto* next = nextArg ? &nextArg.value() : nullptr;
      if (!piper::phonemeSilenceUsesCanonicalValue(first, next)) {
          ensureArg(argc, argv, i);
          legacySeconds = std::string(argv[++i]);
      }

      // std::stof inside: "abc" seconds used to abort the CLI with "stof".
      piper::PhonemeSilenceValue value{};
      try {
          value = piper::parsePhonemeSilenceValue(first,
                                                  legacySeconds ? &legacySeconds.value() : nullptr);
      } catch (const std::exception& e) {
          throw std::invalid_argument("piper-plus: phoneme-silence: wrong-dtype ('" + first +
                                      (legacySeconds ? " " + *legacySeconds : std::string{}) +
                                      "': " + e.what() + "; expected PHONEME:SECONDS)");
      }
      const auto& phonemeStr = value.phoneme;
      if (!piper::isSingleCodepoint(phonemeStr)) {
          throw std::invalid_argument("piper-plus: phoneme-silence: invalid ('" + phonemeStr +
                                      "' is not a single codepoint)");
      }

      if (!runConfig.phonemeSilenceSeconds) {
        runConfig.phonemeSilenceSeconds.emplace();
      }

      auto phoneme = piper::getCodepoint(phonemeStr);
      (*runConfig.phonemeSilenceSeconds)[phoneme] = value.seconds;
    } else if (arg == "--reference-audio" || arg == "--reference_audio") {
      ensureArg(argc, argv, i);
      runConfig.referenceAudioPath = filesystem::path(argv[++i]);
    } else if (arg == "--speaker-encoder-model" || arg == "--speaker_encoder_model") {
      ensureArg(argc, argv, i);
      runConfig.speakerEncoderModelPath = filesystem::path(argv[++i]);
    } else if (arg == "--json_input" || arg == "--json-input") {
      runConfig.jsonInput = true;
    } else if (arg == "--use_cuda" || arg == "--use-cuda") {
      runConfig.useCuda = true;
    } else if (arg == "--gpu-device-id" || arg == "--gpu_device_id") {
      ensureArg(argc, argv, i);
      runConfig.gpuDeviceId = parseIntArg(arg, argv[++i]);
    } else if (arg == "--raw-phonemes" || arg == "--raw_phonemes") {
      runConfig.rawPhonemes = true;
    } else if (arg == "--ssml") {
      runConfig.ssmlMode = true;
    } else if (arg == "--streaming") {
      runConfig.streamingMode = true;
    } else if (arg == "--output-timing" || arg == "--output_timing") {
      ensureArg(argc, argv, i);
      streamingConflicts.outputTiming = true;
      runConfig.outputTimingGiven = argv[++i];
      runConfig.outputTimingPath = filesystem::path(runConfig.outputTimingGiven);
    } else if (arg == "--timing-format" || arg == "--timing_format") {
      ensureArg(argc, argv, i);
      runConfig.timingFormat = argv[++i];
      if (runConfig.timingFormat != RunConfig::FORMAT_JSON &&
          runConfig.timingFormat != RunConfig::FORMAT_TSV &&
          runConfig.timingFormat != RunConfig::FORMAT_SRT) {
          throw std::invalid_argument("piper-plus: timing-format: invalid ('" +
                                      runConfig.timingFormat + "'; must be json, tsv or srt)");
      }
    } else if (arg == "--custom-dict" || arg == "--custom_dict") {
      ensureArg(argc, argv, i);
      string dictPaths = argv[++i];
      // カンマ区切りで複数の辞書パスを分割
      stringstream ss(dictPaths);
      string path;
      while (getline(ss, path, ',')) {
        runConfig.customDictPaths.push_back(filesystem::path(path));
      }
    } else if (arg == "-t" || arg == "--text") {
      ensureArg(argc, argv, i);
      runConfig.textInput = argv[++i];
    } else if (arg == "--list-models") {
      runConfig.listModels = true;
      // Optional language filter (next arg if not starting with --)
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        runConfig.listModelsLanguage = argv[++i];
      }
    } else if (arg == "--download-model") {
      ensureArg(argc, argv, i);
      runConfig.downloadModelName = argv[++i];
    } else if (arg == "--model-dir" || arg == "--model_dir") {
      ensureArg(argc, argv, i);
      runConfig.modelDir = filesystem::path(argv[++i]);
    } else if (arg == "--version") {
      std::cout << piper::getVersion() << std::endl;
      exit(0);
    } else if (arg == "--test-mode") {
      runConfig.testMode = true;
      streamingConflicts.testMode = true;
      spdlog::info("Test mode enabled - ONNX runtime will be skipped");
    } else if (arg == "--no-warmup" || arg == "--no_warmup") {
      runConfig.noWarmup = true;
    } else if (arg == "--debug") {
      // Set DEBUG logging
      spdlog::set_level(spdlog::level::debug);
    } else if (arg == "-q" || arg == "--quiet") {
      // disable logging
      spdlog::set_level(spdlog::level::off);
    } else if (arg == "-h" || arg == "--help") {
      printUsage(argv);
      exit(0);
    } else if (arg.rfind("--", 0) == 0) {
      // Unknown flag starting with "--": suggest closest match
      static const vector<string> knownFlags = {
        "--model", "--config", "--output_file", "--output-file",
        "--output_dir", "--output-dir", "--output_raw", "--output-raw",
        "--speaker", "--language", "--noise-scale", "--noise_scale",
        "--length-scale", "--length_scale", "--noise-w", "--noise_w",
        "--sentence-silence", "--sentence_silence",
        "--phoneme-silence", "--phoneme_silence",
        "--json-input", "--json_input", "--use-cuda", "--use_cuda",
        "--gpu-device-id", "--gpu_device_id",
        "--raw-phonemes", "--raw_phonemes", "--ssml", "--streaming",
        "--output-timing", "--output_timing",
        "--timing-format", "--timing_format",
        "--custom-dict", "--custom_dict", "--text",
        "--speaker-embedding", "--speaker_embedding",
        "--list-models", "--download-model", "--model-dir", "--model_dir",
        "--version", "--test-mode", "--debug", "--quiet", "--help",
        "--no-stochastic", "--no-warmup", "--no_warmup",
        "--reference-audio", "--reference_audio",
        "--speaker-embedding", "--speaker_embedding",
        "--speaker-encoder-model", "--speaker_encoder_model",
      };
      // Find best match by edit distance (simple Levenshtein)
      string bestMatch;
      size_t bestDist = string::npos;
      for (const auto& flag : knownFlags) {
        // Simple distance: count differing chars after common prefix
        size_t maxLen = max(arg.size(), flag.size());
        size_t minLen = min(arg.size(), flag.size());
        size_t dist = maxLen - minLen;
        for (size_t j = 0; j < minLen; ++j) {
          if (arg[j] != flag[j]) ++dist;
        }
        if (dist < bestDist) {
          bestDist = dist;
          bestMatch = flag;
        }
      }
      std::string details = arg;
      if (bestDist <= 3 && !bestMatch.empty()) {
          details += "; did you mean " + bestMatch + "?";
      }
      throw std::invalid_argument("piper-plus: arguments: unknown-option (" + details +
                                  "; see --help)");
    }
  }

  // Scale range (docs/spec/inference-input-contract.toml [scales]): stop
  // before the model loads. Unlike the C API, the CLI has no zero-init rule,
  // so --length-scale 0 is rejected too.
  const std::pair<const piper::ScaleRange&, const optional<float>&> scaleArgs[] = {
      {piper::NOISE_SCALE_RANGE, runConfig.noiseScale},
      {piper::LENGTH_SCALE_RANGE, runConfig.lengthScale},
      {piper::NOISE_W_RANGE, runConfig.noiseW},
  };
  for (const auto& [range, value] : scaleArgs) {
      if (!value) continue;
      if (auto err = piper::checkScale(range, *value)) {
          throw std::invalid_argument(*err);
      }
  }

  // --streaming selects raw PCM on stdout, synthesized sentence by sentence
  // (--output-raw is allowed with it), and refuses -f/--output-file,
  // -d/--output-dir, --output-timing and --test-mode here, before the model
  // loads (issue #1089).
  try {
      if (piper_plus::cliStreamingSelectsRawStdout(runConfig.streamingMode, streamingConflicts)) {
          runConfig.outputType = OUTPUT_RAW;
      }
  } catch (const std::invalid_argument& e) {
      cerr << e.what() << endl;
      exit(1);
  }

  // Validate --text and --json-input are mutually exclusive
  if (runConfig.textInput && runConfig.jsonInput) {
      throw runtime_error(
          "piper-plus: arguments: conflict (--text and --json-input are mutually exclusive)");
  }

  // Voice cloning argument validation (parity with Python/Rust/Go/C#/WASM).
  // - --reference-audio and --speaker-embedding are mutually exclusive
  // - --reference-audio requires --speaker-encoder-model
  if (runConfig.referenceAudioPath && runConfig.speakerEmbeddingPath) {
      throw runtime_error(
          "piper-plus: arguments: conflict (--reference-audio and --speaker-embedding are "
          "mutually exclusive)");
  }
  if (runConfig.referenceAudioPath && !runConfig.speakerEncoderModelPath) {
      throw runtime_error(
          "piper-plus: arguments: missing-value (--speaker-encoder-model is required with "
          "--reference-audio)");
  }

  // --list-models and --download-model don't require a model file
  if (runConfig.listModels || runConfig.downloadModelName) {
    return;
  }

  // Verify model file exists; if not, try resolving as a model name/alias.
  // sanitizeCliPath enforces a `..` denylist so its result is the only path
  // that ever flows into ifstream (no fallback) — that hard-reject is the
  // CodeQL sanitizer barrier for cpp/path-injection.
  auto safeModelPath = piper_plus::sanitizeCliPath(runConfig.modelPath);
  if (!safeModelPath) {
      throw std::invalid_argument("piper-plus: model: unsafe-path (" +
                                  runConfig.modelPath.string() +
                                  ": a path must not contain '..' traversal sequences)");
  }
  // The name/path as given, before alias resolution, for the usage notice.
  const string requestedModel = runConfig.modelPath.string();
  ifstream modelFile(*safeModelPath, ios::binary);
  if (!modelFile.good()) {
    auto modelDir = runConfig.modelDir.value_or(piper::getDefaultModelDir());
    auto resolved = piper::resolveModelPath(runConfig.modelPath.string(), modelDir);
    if (resolved) {
      spdlog::info("Resolved model name '{}' to {}", runConfig.modelPath.string(), resolved->string());
      runConfig.modelPath = resolved.value();
      auto safeResolvedPath = piper_plus::sanitizeCliPath(runConfig.modelPath);
      if (safeResolvedPath) {
        modelFile.open(*safeResolvedPath, ios::binary);
      }
    }
    if (!modelFile.good()) {
      // Check if it looks like a model name (no path separators or extension)
      auto pathStr = runConfig.modelPath.string();
      bool looksLikeName = pathStr.find('/') == string::npos &&
                           pathStr.find('\\') == string::npos &&
                           pathStr.find('.') == string::npos;
      // Catalog names count too, including repo IDs ("owner/repo") with '/'.
      looksLikeName = looksLikeName || piper::findVoice(pathStr).has_value();
      // One line each ([model_file] missing).
      if (looksLikeName) {
        auto voice = piper::findVoice(pathStr);
        if (voice) {
            throw std::invalid_argument("piper-plus: model: missing ('" + pathStr +
                                        "' is in the catalog but not downloaded yet; run "
                                        "--download-model " +
                                        pathStr + ")");
        }
        throw std::invalid_argument("piper-plus: model: missing ('" + pathStr +
                                    "' is not a model file or a catalog name; see --list-models, "
                                    "or give a path with --model /path/to/model.onnx)");
      }
      throw std::invalid_argument("piper-plus: model: missing (" + pathStr + ")");
    }
  }

  // Model resolved: show its usage notice, matching either the name as given
  // (key / alias / repo ID / URL) or the resolved file name.
  printModelNoticeOnce({requestedModel, runConfig.modelPath.string()});

  if (!modelConfigPath) {
    runConfig.modelConfigPath =
        filesystem::path(runConfig.modelPath.string() + ".json");
    if (!filesystem::exists(runConfig.modelConfigPath)) {
      auto fallback = runConfig.modelPath.parent_path() / "config.json";
      if (filesystem::exists(fallback)) {
        runConfig.modelConfigPath = fallback;
      }
    }
  } else {
    runConfig.modelConfigPath = modelConfigPath.value();
  }

  // Verify model config exists. Same hard-reject pattern as the model path
  // above — fallback would re-introduce the taint flow.
  // A path with no file is "config: missing", one that is there but cannot be
  // read (a directory, no permission) "config: unreadable"
  // (inference-input-contract.toml [config_file]); both used to abort the CLI
  // (exit 134) or reach nlohmann's parser.
  auto safeModelConfigPath = piper_plus::sanitizeCliPath(runConfig.modelConfigPath);
  if (!safeModelConfigPath) {
      throw std::invalid_argument("piper-plus: config: unsafe-path (" +
                                  runConfig.modelConfigPath.string() +
                                  ": a path must not contain '..' traversal sequences)");
  }
  {
      std::error_code ec;
      const auto status = filesystem::status(*safeModelConfigPath, ec);
      if (!filesystem::exists(status)) {
          throw std::invalid_argument("piper-plus: config: missing (" +
                                      runConfig.modelConfigPath.string() + ")");
      }
      if (!filesystem::is_regular_file(status)) {
          throw std::invalid_argument("piper-plus: config: unreadable (" +
                                      runConfig.modelConfigPath.string() + ": not a regular file)");
      }
  }
  errno = 0;
  ifstream modelConfigFile(*safeModelConfigPath);
  if (!modelConfigFile.good()) {
      const std::string reason =
          errno != 0 ? piper_plus::detail::errnoText(errno) : "cannot be opened";
      throw std::invalid_argument("piper-plus: config: unreadable (" +
                                  runConfig.modelConfigPath.string() + ": " + reason + ")");
  }
}
