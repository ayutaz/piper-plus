#ifndef PIPER_PLUS_H_
#define PIPER_PLUS_H_

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===== ABI Policy =====
 * - All input structs (Config, SynthOptions) have _reserved fields for future
 *   expansion without breaking ABI. Output structs (AudioChunk, PhonemeInfo,
 *   TimingResult) are read-only and versioned via PIPER_PLUS_API_VERSION.
 * - Callers MUST zero-initialize input structs with memset() or = {0} before
 *   populating fields. This ensures that _reserved fields and any fields added
 *   in future versions default to zero.
 * - _reserved fields MUST be zero. Non-zero values in _reserved are reserved
 *   for future use and may cause errors in later versions.
 * - Query functions (piper_plus_sample_rate, num_speakers, num_languages,
 *   language_id, dict_entry_count) return a sentinel value on error (see each
 *   function's documentation) rather than a Status code, for ergonomic use in
 *   expressions. Use piper_plus_get_last_error() if you need the error message.
 */

/* ===== Export macro ===== */
#if defined(_WIN32) || defined(_WIN64)
  #ifdef PIPER_PLUS_BUILDING_DLL
    #define PIPER_PLUS_API __declspec(dllexport)
  #else
    #define PIPER_PLUS_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) && __GNUC__ >= 4
  #define PIPER_PLUS_API __attribute__((visibility("default")))
#else
  #define PIPER_PLUS_API
#endif

/* ===== Version ===== */
#define PIPER_PLUS_API_VERSION 1

/** Returns version string. The returned pointer is static storage; do not free. */
PIPER_PLUS_API const char *piper_plus_version(void);
PIPER_PLUS_API int32_t     piper_plus_api_version(void);

/* ===== Status codes ===== */

typedef enum PiperPlusStatus {
    PIPER_PLUS_OK          =  0,
    PIPER_PLUS_DONE        =  1,
    PIPER_PLUS_ERR         = -1,
    PIPER_PLUS_ERR_MODEL   = -2,
    PIPER_PLUS_ERR_CONFIG  = -3,
    PIPER_PLUS_ERR_TEXT    = -4,
    PIPER_PLUS_ERR_BUSY    = -5,
    PIPER_PLUS_ERR_ORT     = -6
} PiperPlusStatus;

/* ===== Error ===== */

/** Returns the error message for the CALLING thread (thread-local storage).
 *  @return NUL-terminated error string, or NULL if no error has occurred.
 *  @note The returned pointer is valid until the next piper_plus_* call on
 *        the same thread. Caller should copy the string if persistence is
 *        needed beyond that point.
 *  @threading Safe to call from any thread. Each thread has independent
 *             error state. */
PIPER_PLUS_API const char *piper_plus_get_last_error(void);

/* ===== Opaque engine handle ===== */

/**
 * Opaque engine handle.
 *
 * @note PiperPlusEngine is NOT thread-safe. Do not call any function on
 *       the same engine from multiple threads concurrently.
 *       Use one engine per thread, or protect with an external mutex.
 */
typedef struct PiperPlusEngine PiperPlusEngine;

/* ===== Config structs (POD, memset-safe) ===== */

typedef struct PiperPlusConfig {
    const char *model_path;       /* Required: .onnx model file path (UTF-8) */
    const char *config_path;      /* Optional: .json config path (NULL = model_path + ".json") */
    const char *provider;         /* Optional: "cpu","cuda","coreml","directml" (NULL = "cpu") */
    int32_t     num_threads;      /* ONNX intra-op threads (0 = auto) */
    int32_t     gpu_device_id;    /* GPU device index (ignored for cpu) */
    const char *dict_dir;         /* Optional: OpenJTalk dict dir (NULL = auto-detect) */
    int32_t     _reserved[7];     /* Must be zero */
} PiperPlusConfig;

/** Value of noise_scale / length_scale / noise_w that leaves the scale to the
 *  voice: the config's `inference` section (noise_w, else the legacy
 *  noise_scale_w), else 0.4 / 1.0 / 0.5. piper_plus_default_options() returns
 *  it for all three. Only this exact value means "from the config"; any other
 *  negative value, NaN or +/-Inf is out of range and rejected (see the scale
 *  range note on PiperPlusSynthOptions).
 *
 *  Behaviour change since #1071: piper_plus_default_options() used to return
 *  0.4 / 1.0 / 0.5, which reached the model as explicit values, so the
 *  config's `inference` section was ignored. It now returns this value, so a
 *  caller that passes the defaults unchanged (or NULL options) synthesizes
 *  with the config's `inference` section, e.g. 0.667 / 1.0 / 0.8 for zs-v1.
 *  To keep the old output, set the three fields to 0.4 / 1.0 / 0.5 yourself.
 *  The struct layout (ABI) is unchanged. */
#define PIPER_PLUS_SCALE_FROM_CONFIG (-1.0f)

/** 合成のオプション。piper_plus_default_options() で既定値を得るか、
 *  memset で 0 にしてから必要な欄を設定します。
 *
 *  @note A scale the caller sets wins over the config, even when it equals
 *        0.4 / 1.0 / 0.5. Zero-init safe: length_scale = 0.0 is "not set"
 *        (taken from the config, else 1.0); noise_scale = 0 and noise_w = 0
 *        are set values (deterministic inference).
 *  @note Scale の範囲 (docs/spec/inference-input-contract.toml [scales]):
 *        noise_scale と noise_w は [0, 5]、length_scale は (0, 5]。NaN と ±Inf は範囲外です。
 *        - noise_scale = 0 と noise_w = 0 は有効で、決定的な推論になります。
 *        - zero-init の決まり: length_scale が 0.0 のときは設定なしとして扱い、config の
 *          値 (無ければ 1.0) に置き換えます (0 で初期化した構造体でも合成できるようにするため)。
 *          PIPER_PLUS_SCALE_FROM_CONFIG も同じく config の値に置き換えます。置き換えた後に
 *          範囲を検査するので、length_scale = 0 と PIPER_PLUS_SCALE_FROM_CONFIG はエラーに
 *          なりません。
 *        - それ以外の範囲外 (負の値、5 を超える値、NaN、±Inf) は推論の前に拒否し、
 *          piper_plus_synthesize / piper_plus_synth_start /
 *          piper_plus_synthesize_streaming / piper_plus_synthesize_streaming_ex は
 *          PIPER_PLUS_ERR_TEXT を返します。piper_plus_get_last_error() の文は
 *          "piper-plus: scales: <code> (<name>=<value>, expected <range>)" で、
 *          code は noise-scale-out-of-range / length-scale-out-of-range /
 *          noise-w-out-of-range です。範囲外が複数あるときは noise_scale、length_scale、
 *          noise_w の順で最初のものを返します。
 *  @note speaker_embedding_dim must be the voice's speaker_embedding width
 *        (the model's input, checked against config.json's
 *        speaker_embedding_dim when the voice is loaded); another width makes
 *        synthesis fail with "piper-plus: speaker_embedding: wrong-dim". */
typedef struct PiperPlusSynthOptions {
    /* Speaker index (default: 0). -1 means "not given": the default
     * speaker 0. -2 and below, and an index >= num_speakers when the config
     * gives num_speakers > 1, make synthesis return PIPER_PLUS_ERR_TEXT
     * before it runs the model, with piper_plus_get_last_error() starting
     * "piper-plus: speaker_id: out-of-range". A config with num_speakers 1
     * or none sets no upper bound. */
    int32_t speaker_id;
    int32_t language_id;                /* Language index (-1 = the language of
                                           piper_plus_set_language, else auto-detect;
                                           default: -1) */
    float noise_scale;  /* VITS noise_scale (default: PIPER_PLUS_SCALE_FROM_CONFIG) */
    float length_scale; /* VITS length_scale (default: PIPER_PLUS_SCALE_FROM_CONFIG) */
    float noise_w;      /* VITS noise_w (default: PIPER_PLUS_SCALE_FROM_CONFIG) */
    float   sentence_silence_sec;       /* Silence between sentences in sec (default: 0.2) */
    const float *speaker_embedding;     /* Voice cloning: float32 embedding (NULL = use speaker_id) */
    /* speaker_embedding_dim must equal the model's speaker_embedding width
     * (e.g. 192, or 256 for a v1.12 voice-cloning model), resolved by
     * piper_plus_create from the graph, or from config.json's
     * speaker_embedding_dim when the graph leaves it symbolic (without it
     * piper_plus_create fails with PIPER_PLUS_ERR_CONFIG and
     * "piper-plus: speaker_embedding: dim-unknown"). Another width makes
     * synthesis return PIPER_PLUS_ERR before it runs the model, with
     * piper_plus_get_last_error() starting
     * "piper-plus: speaker_embedding: wrong-dim". */
    /* 0 with a non-NULL speaker_embedding is "no embedding" too (the ABI's
     * mark; the other runtimes refuse an empty embedding with wrong-dim). */
    int32_t      speaker_embedding_dim; /* Number of elements in speaker_embedding (0 = disabled) */
    int32_t _reserved[5];               /* Must be zero */
} PiperPlusSynthOptions;

/* ===== Lifecycle ===== */

/* piper_plus_create loads the model and then runs the ORT warmup (two dummy
 * inferences, docs/spec/ort-session-contract.toml [warmup]) so the first
 * synthesis is not the slow one. Set the environment variable
 * PIPER_PLUS_DISABLE_WARMUP to "1", "true" or "yes" to skip it. A failed
 * warmup is logged and does not make piper_plus_create fail.
 *
 * A config.json the runtime cannot honour fails with PIPER_PLUS_ERR_CONFIG
 * and a message carrying the contract's code: a phoneme_type other than
 * "openjtalk" / "bilingual" / "multilingual" ("piper-plus: config:
 * unsupported-phoneme-type"), or a speaker_embedding_dim that disagrees with
 * the model's input or is needed and missing ("piper-plus: speaker_embedding:
 * config-dim-mismatch" / "invalid-config-dim" / "dim-unknown"). */
PIPER_PLUS_API PiperPlusStatus  piper_plus_create(const PiperPlusConfig *config,
                                                  PiperPlusEngine      **out_engine);
PIPER_PLUS_API void             piper_plus_free(PiperPlusEngine *engine);

/* ===== Default options ===== */

/* speaker_id 0, language_id -1 (auto), sentence_silence_sec 0.2 and
 * PIPER_PLUS_SCALE_FROM_CONFIG for noise_scale / length_scale / noise_w, so
 * the voice's config.json `inference` section applies unless a field is set.
 *
 * Changed in #1071: before, the three scales were 0.4 / 1.0 / 0.5 and were
 * passed as explicit values, so options taken from here (or NULL options)
 * ignored the config's `inference` section. Now those callers get the
 * config's values (then 0.4 / 1.0 / 0.5 when the config has none), which can
 * change the audio of a voice whose config sets them (zs-v1: 0.667 / 1.0 /
 * 0.8). Set the fields to 0.4 / 1.0 / 0.5 to keep the old output. The
 * PiperPlusSynthOptions layout (ABI) is unchanged. */
PIPER_PLUS_API PiperPlusSynthOptions piper_plus_default_options(void);

/* ===== One-shot synthesis ===== */

PIPER_PLUS_API PiperPlusStatus piper_plus_synthesize(
    PiperPlusEngine              *engine,
    const char                   *text,
    const PiperPlusSynthOptions  *opts,       /* NULL = defaults */
    float                       **out_samples,
    int32_t                      *out_num_samples,
    int32_t                      *out_sample_rate);

PIPER_PLUS_API void piper_plus_free_audio(float *samples);

/* ===== Query =====
 * These functions return scalar values directly for ergonomic use.
 * On error (NULL engine, invalid argument), they return a sentinel value
 * (0 or -1 as documented below) and set the thread-local error string. */

/** Returns sample rate in Hz, or 0 on error (NULL engine). */
PIPER_PLUS_API int32_t piper_plus_sample_rate(const PiperPlusEngine *engine);

/** Returns number of speakers in the model, or 0 on error (NULL engine). */
PIPER_PLUS_API int32_t piper_plus_num_speakers(const PiperPlusEngine *engine);

/** Returns number of languages in the model, or 0 on error (NULL engine). */
PIPER_PLUS_API int32_t piper_plus_num_languages(const PiperPlusEngine *engine);

/** Returns language index for the given name, or -1 if not found or on error.
 *  @param language_name  Language code string (e.g. "ja", "en"). pt-BR, pt-br,
 *                        pt-PT and pt-pt give the index of "pt"
 *                        (docs/spec/pt-dialect-contract.toml). The index
 *                        does not carry the dialect: to read European
 *                        Portuguese, use piper_plus_set_language. */
PIPER_PLUS_API int32_t piper_plus_language_id(
    const PiperPlusEngine *engine,
    const char            *language_name);

/** Sets the language of later synthesis on this engine (piper_plus_synthesize,
 *  piper_plus_synth_start, piper_plus_synthesize_streaming[_ex]) and of
 *  piper_plus_phonemize called with no language. Stays until the next call.
 *
 *  @param language  Language code. pt / pt-BR / pt-br read Brazilian and
 *                   pt-PT / pt-pt European Portuguese, all with the language
 *                   index of "pt" (docs/spec/pt-dialect-contract.toml). NULL
 *                   or "" clears it (back to auto-detection).
 *
 *  With PiperPlusSynthOptions.language_id:
 *    - -1 (the default): the index and the dialect set here.
 *    - >= 0: that index. The dialect set here is kept only when that index is
 *      the one of the language set here (pt-PT with the index of "pt" reads
 *      European Portuguese; any other index reads as if nothing were set).
 *
 *  @return PIPER_PLUS_OK; PIPER_PLUS_ERR_TEXT when the model's
 *          language_id_map lacks the code (piper_plus_get_last_error is
 *          "piper-plus: language_id: unknown-language-code (...)", naming
 *          the code and the codes the model has) and the language is left as
 *          it was; PIPER_PLUS_ERR on a NULL engine. A model without a
 *          language_id_map (or with an empty one) logs a warning, once per
 *          engine, and returns PIPER_PLUS_OK: no index is passed, only the
 *          dialect is kept. Without a map, a code that no phonemizer of the
 *          runtime reads (e.g. "xx") is PIPER_PLUS_ERR_TEXT with
 *          "piper-plus: language_id: unknown-language-code (...)".
 *  @threading Same contract as the other engine calls (one thread per
 *             engine). */
PIPER_PLUS_API PiperPlusStatus piper_plus_set_language(PiperPlusEngine* engine,
                                                       const char* language);

/* ===== ZH-EN code-switching dispatch (Issue #384) ===== */

/** Toggle the ZH-EN code-switching dispatch path.
 *
 *  When enabled (default = 1), an English text segment that is adjacent to
 *  a Chinese segment is routed through the loanword path so e.g. "GPS" sounds
 *  Mandarin-style. Set to 0 to restore the v1.11 CMU-only behavior.
 *
 *  @threading Inherits ``PiperPlusEngine``'s "one engine per thread" contract.
 *    This function MUST NOT be called concurrently with synthesis or any
 *    other engine call on the same handle. The toggle is a plain (non-atomic)
 *    write because the engine is already single-threaded; if you need to
 *    flip the flag from another thread, serialize the call yourself or use a
 *    dedicated control engine.
 *
 *  @param engine   Engine handle.
 *  @param enabled  0 = disable, non-zero = enable.
 *  @return         PIPER_PLUS_OK on success, error code on NULL engine. */
PIPER_PLUS_API PiperPlusStatus piper_plus_set_zh_en_dispatch(
    PiperPlusEngine *engine,
    int32_t          enabled);

/** Returns 1 if the ZH-EN code-switching dispatch is currently enabled, 0 if
 *  disabled, or -1 on error (NULL engine).
 *
 *  @warning Callers MUST check the -1 sentinel before any boolean coercion.
 *    A naive ``if (piper_plus_is_zh_en_dispatch_enabled(eng))`` will treat
 *    -1 (error) as enabled. The signed-int pattern is shared with
 *    ``piper_plus_language_id``. */
PIPER_PLUS_API int32_t piper_plus_is_zh_en_dispatch_enabled(
    const PiperPlusEngine *engine);

/* ===== Audio chunk (for iterator/streaming) ===== */

/**
 * Audio data returned by iterator/streaming synthesis.
 *
 * @lifetime The samples pointer is BORROWED from the engine's internal buffer.
 *   - For synth_next(): valid until the next synth_next(), synth_start() or
 *     synth_cancel() call on the same engine.
 *   - For streaming callback (PiperPlusAudioCallback / PiperPlusAudioCallbackEx):
 *     valid only during the callback invocation.
 *   - Caller MUST copy the data if retention is needed beyond these boundaries.
 */
typedef struct PiperPlusAudioChunk {
    const float *samples;         /**< BORROWED: see struct-level @lifetime doc */
    int32_t      num_samples;     /**< Number of float samples */
    int32_t      sample_rate;     /**< Sample rate in Hz */
    int32_t      is_last;         /**< 1 if this is the last chunk, 0 otherwise */
} PiperPlusAudioChunk;

/* ===== Iterator pattern (sentence-by-sentence synthesis) ===== */

/**
 * Start iterative synthesis.
 * Splits text into sentences and prepares internal queue.
 * Call piper_plus_synth_next() repeatedly to get audio chunks.
 *
 * @note One engine = one synthesis at a time (NOT thread-safe).
 * @note out_chunk->samples points to internal buffer;
 *       valid until next synth_next(), synth_start() or synth_cancel() call.
 * @note A caller that stops before the last chunk calls
 *       piper_plus_synth_cancel(); otherwise the engine stays busy.
 */
PIPER_PLUS_API PiperPlusStatus piper_plus_synth_start(
    PiperPlusEngine              *engine,
    const char                   *text,
    const PiperPlusSynthOptions  *opts);

/**
 * Get the next audio chunk of the text given to piper_plus_synth_start().
 *
 * Returns PIPER_PLUS_OK for a chunk with more to come and PIPER_PLUS_DONE
 * for the last one (is_last = 1), which may carry samples or be empty. A
 * text with no sentence -- empty, only whitespace or control characters, or
 * emptied by the custom dictionary -- is not an error: synth_start() returns
 * PIPER_PLUS_OK and the first synth_next() returns PIPER_PLUS_DONE with an
 * empty last chunk (num_samples = 0), as
 * piper_plus_synthesize() returns no audio for it. Only a NULL text is
 * PIPER_PLUS_ERR_TEXT. After PIPER_PLUS_DONE the iterator is finished and
 * another synth_next() returns PIPER_PLUS_ERR.
 */
PIPER_PLUS_API PiperPlusStatus piper_plus_synth_next(
    PiperPlusEngine      *engine,
    PiperPlusAudioChunk  *out_chunk);

/**
 * Stop the iterator of piper_plus_synth_start() before its last chunk.
 *
 * The engine stays busy from synth_start() until the synth_next() that
 * returns PIPER_PLUS_DONE (or an error). A caller that stops earlier -- a
 * cancelled coroutine, a loop that breaks -- calls this to free it: the
 * remaining sentences are dropped without being synthesized, the options
 * given to synth_start() are undone, and the engine is ready for the next
 * synth_start() / piper_plus_synthesize(). No final chunk is produced; a
 * later synth_next() returns PIPER_PLUS_ERR. The samples of the last chunk
 * become invalid.
 *
 * With no iterator running (never started, already finished, or cancelled
 * before) it does nothing and returns PIPER_PLUS_OK, so it is safe to call
 * on every exit path. It does not touch a piper_plus_synthesize() in
 * progress.
 *
 * @note Same threading rule as synth_next(): do not call it concurrently
 *       with another call on the same engine.
 * @return PIPER_PLUS_OK, or PIPER_PLUS_ERR for a NULL engine.
 */
PIPER_PLUS_API PiperPlusStatus piper_plus_synth_cancel(PiperPlusEngine* engine);

/* ===== Streaming callback synthesis ===== */

/** Audio callback for streaming synthesis.
 *  @param samples      BORROWED: valid only during this callback invocation.
 *                      Caller MUST copy if retention is needed.
 *  @param num_samples  Number of float samples in the buffer.
 *  @param sample_rate  Sample rate in Hz.
 *  @param user_data    Opaque pointer passed to synthesize_streaming(). */
typedef void (*PiperPlusAudioCallback)(
    const float *samples,
    int32_t      num_samples,
    int32_t      sample_rate,
    void        *user_data);

/**
 * Synthesize text with streaming callback.
 * Internally drives synth_start/synth_next and delivers chunks via callback.
 *
 * @note Callback is invoked on caller's thread (synchronous).
 * @note samples pointer in callback is valid only during invocation.
 * @note A text with no sentence (see piper_plus_synth_next()) returns
 *       PIPER_PLUS_OK without calling the callback; so does
 *       piper_plus_synthesize_streaming_ex().
 */
PIPER_PLUS_API PiperPlusStatus piper_plus_synthesize_streaming(
    PiperPlusEngine              *engine,
    const char                   *text,
    const PiperPlusSynthOptions  *opts,
    PiperPlusAudioCallback        callback,
    void                         *user_data);

/* ===== Cancellable streaming callback (M5-7) ===== */

/** Cancellable audio callback. Return 0 to continue, non-zero to abort.
 *  @param samples      BORROWED: valid only during this callback invocation.
 *                      Caller MUST copy if retention is needed.
 *  @param num_samples  Number of float samples in the buffer.
 *  @param sample_rate  Sample rate in Hz.
 *  @param user_data    Opaque pointer passed to synthesize_streaming_ex().
 *  @return 0 to continue synthesis, non-zero to abort (not treated as error). */
typedef int (*PiperPlusAudioCallbackEx)(
    const float *samples,
    int32_t      num_samples,
    int32_t      sample_rate,
    void        *user_data);

/** Synthesize with cancellable streaming.
 *  If callback returns non-zero, synthesis stops and function returns
 *  PIPER_PLUS_OK (not an error -- caller requested abort). */
PIPER_PLUS_API PiperPlusStatus piper_plus_synthesize_streaming_ex(
    PiperPlusEngine              *engine,
    const char                   *text,
    const PiperPlusSynthOptions  *opts,
    PiperPlusAudioCallbackEx      callback,
    void                         *user_data);

/* ===== Custom dictionary (M4-1) ===== */

PIPER_PLUS_API PiperPlusStatus piper_plus_load_custom_dict(
    PiperPlusEngine *engine,
    const char      *dict_path);

PIPER_PLUS_API PiperPlusStatus piper_plus_clear_custom_dict(PiperPlusEngine *engine);

PIPER_PLUS_API PiperPlusStatus piper_plus_add_dict_word(
    PiperPlusEngine *engine,
    const char      *word,
    const char      *pronunciation,
    int32_t          priority);

/** Returns number of entries in the custom dictionary, or 0 on error
 *  (NULL engine or no dictionary loaded). */
PIPER_PLUS_API int32_t piper_plus_dict_entry_count(const PiperPlusEngine *engine);

/* ===== Phoneme timing (M4-2) ===== */

/**
 * Phoneme timing entry from the last synthesis.
 *
 * @lifetime All BORROWED pointers (phoneme string, entries array) are valid
 *   until the next synthesis call (synthesize, synth_start, synth_next, or
 *   synthesize_streaming*) on the same engine. Caller MUST copy the data if
 *   retention is needed beyond that point.
 */
typedef struct PiperPlusPhonemeInfo {
    const char *phoneme;       /**< BORROWED: phoneme string (UTF-8, NUL-terminated) */
    float       start_time;    /**< Start time in seconds */
    float       end_time;      /**< End time in seconds */
} PiperPlusPhonemeInfo;

typedef struct PiperPlusTimingResult {
    const PiperPlusPhonemeInfo *entries;  /**< BORROWED: array of timing entries */
    int32_t                     count;    /**< Number of entries */
} PiperPlusTimingResult;

/** Get phoneme timing from the last synthesis.
 *  @lifetime Result is BORROWED; valid until next synthesis call on this engine.
 *  Caller MUST copy entries if persistence is needed. */
PIPER_PLUS_API PiperPlusStatus piper_plus_get_phoneme_timing(
    PiperPlusEngine         *engine,
    PiperPlusTimingResult   *out_timing);

/* ===== G2P / Phonemization (M4-3) ===== */

/**
 * Result of piper_plus_phonemize().
 *
 * @lifetime BORROWED pointers (phonemes, language) are valid until the next
 *   piper_plus_phonemize() or synthesis call on the same engine. Caller MUST
 *   copy strings if persistence is needed.
 */
typedef struct PiperPlusPhonemeResult {
    const char *phonemes;      /**< BORROWED: space-separated IPA phoneme string */
    const char *language;      /**< BORROWED: detected/resolved language code */
    int32_t     num_phonemes;  /**< Number of phoneme tokens */
    int32_t     _reserved[4];  /**< Must be zero -- reserved for future fields */
} PiperPlusPhonemeResult;

/** Phonemize text without synthesis. language=NULL or "" reads the language
 *  of piper_plus_set_language, else auto-detects.
 *  pt / pt-BR / pt-br read Brazilian and pt-PT / pt-pt European Portuguese,
 *  all with the language "pt". A code that the model's language_id_map
 *  lacks returns PIPER_PLUS_ERR_TEXT (the message names the available
 *  codes); a model without a language_id_map logs a warning (once per
 *  engine) and goes on, except for a code no phonemizer reads (e.g. "xx"),
 *  which is PIPER_PLUS_ERR_TEXT. */
PIPER_PLUS_API PiperPlusStatus piper_plus_phonemize(
    PiperPlusEngine         *engine,
    const char              *text,
    const char              *language,
    PiperPlusPhonemeResult  *out_result);

/** Get available language codes as a comma-separated string (e.g. "en,fr,ja").
 *  @return BORROWED pointer; valid until next call to this function on the
 *          same engine. Returns "" (empty string) on error (NULL engine or
 *          no language map). Caller MUST copy if persistence is needed. */
PIPER_PLUS_API const char *piper_plus_available_languages(PiperPlusEngine *engine);

/* ===== ZH-EN code-switching loanword (Issue #384, TICKET-05 P4) =====
 *
 * Standalone API to phonemize English tokens embedded in Chinese context as
 * Mandarin pinyin. Independent of the synthesis engine — useful for callers
 * (Dart FFI / Godot / Unity) that want to compute the loanword IPA tokens
 * separately from the audio pipeline.
 *
 * Output format: space-separated IPA phoneme string with PUA-mapped tone
 * markers (U+E020..E04A). Caller copies the string if persistence is needed.
 *
 * Lifecycle:
 *   PiperPlusLoanwordHandle *h = piper_plus_loanword_load_default();
 *   if (h) {
 *       PiperPlusPhonemeResult result;
 *       piper_plus_phonemize_embedded_english(h, "GPS", &result);
 *       // result.phonemes valid until the next call on h
 *       piper_plus_loanword_free(h);
 *   }
 */
typedef struct PiperPlusLoanwordHandle PiperPlusLoanwordHandle;

/** Load the bundled default ZH-EN loanword data.
 *  @return Handle on success, NULL on failure (call piper_plus_get_last_error()).
 *  @threading Safe to call concurrently; the underlying default-data init is
 *             single-flight. The returned handles are independent and may be
 *             freed in any order. */
PIPER_PLUS_API PiperPlusLoanwordHandle *piper_plus_loanword_load_default(void);

/** Load loanword data from a custom JSON file path.
 *  @param path  UTF-8 path to a zh_en_loanword.json-shaped file.
 *  @return Handle on success, NULL on failure (call piper_plus_get_last_error()). */
PIPER_PLUS_API PiperPlusLoanwordHandle *piper_plus_loanword_load_from_path(
    const char *path);

/** Free a loanword handle. Safe to pass NULL. */
PIPER_PLUS_API void piper_plus_loanword_free(PiperPlusLoanwordHandle *handle);

/** Phonemize embedded English text using the given loanword data.
 *
 *  Output is written into `out_result` (BORROWED pointers, valid until the
 *  next call on the same handle).
 *
 *  @param handle      Loanword handle from piper_plus_loanword_load_default()
 *                     or piper_plus_loanword_load_from_path().
 *  @param text        UTF-8 input text. Empty / whitespace-only / punctuation
 *                     yields zero phonemes (PIPER_PLUS_OK with num_phonemes=0).
 *  @param out_result  Receives a borrowed pointer to a space-separated IPA
 *                     phoneme string + token count.
 *  @return PIPER_PLUS_OK on success, PIPER_PLUS_ERR on invalid arguments. */
PIPER_PLUS_API PiperPlusStatus piper_plus_phonemize_embedded_english(
    PiperPlusLoanwordHandle *handle,
    const char              *text,
    PiperPlusPhonemeResult  *out_result);

/* ===== Engine-less G2P (Issue #388, Kotlin AAR / Dart FFI / Godot etc.) =====
 *
 * Phonemization without an ONNX model.
 *
 * Use case: callers (e.g. the Kotlin Android G2P AAR) want piper-plus's
 * 8-language G2P (text -> phoneme string) without bundling a synthesis model.
 * This handle uses a built-in language ID map (ja=0, en=1, zh=2, es=3, fr=4,
 * pt=5, ko=6, sv=7) and reuses the same MultilingualPhonemizer pipeline as
 * `piper_plus_phonemize()`, so output is byte-for-byte identical for the
 * shared 8 languages.
 *
 * Lifecycle:
 *   PiperPlusG2pHandle *h = piper_plus_g2p_create(dict_dir_or_null);
 *   if (!h) { fprintf(stderr, "%s", piper_plus_get_last_error()); return 1; }
 *   PiperPlusPhonemeResult result;
 *   piper_plus_g2p_phonemize(h, "Hello world", "en", &result);
 *   // result.phonemes / result.language are BORROWED, valid until the next
 *   // piper_plus_g2p_phonemize() call on the same handle.
 *   piper_plus_g2p_free(h);
 *
 * Threading: per-handle single-threaded. Multiple handles are independent.
 * Note: the underlying OpenJTalk dictionary is selected via global state, so
 * passing different `dict_dir` values to concurrent `_create()` calls is not
 * supported.
 */
typedef struct PiperPlusG2pHandle PiperPlusG2pHandle;

/** Create a G2P handle without an ONNX model.
 *
 *  Uses a built-in language ID map for: en, fr, ja, ko, es, pt, sv, zh.
 *  Korean/Spanish/French/Portuguese/Swedish work without any external
 *  dictionary (rules and embedded data are statically linked). English and
 *  Chinese need the CMU / pinyin dictionaries described below.
 *  Japanese requires an OpenJTalk dictionary; pass its directory in `dict_dir`
 *  or set the `OPENJTALK_DICTIONARY_PATH` environment variable (the same
 *  variable the C#, Go and Rust runtimes read); otherwise the usual
 *  auto-detect (executable-relative and system paths, then the auto-download)
 *  applies.
 *
 *  CMU / pinyin auxiliary dictionaries (cmudict_data.json, pinyin_single.json,
 *  pinyin_phrases.json) are searched in `dict_dir` first (if non-NULL), then
 *  the `PIPER_PLUS_DICTIONARIES_PATH` environment variable. The exe-relative
 *  `<exe>/../share/piper-plus/dicts/` branch used by the CLI is intentionally NOT
 *  consulted by the engine-less G2P path because callers (Android AAR, JNI
 *  consumers) have no installed exe to anchor on. When they are not found,
 *  only the embedded loanword dataset remains: most English words and Chinese
 *  characters then produce no phonemes (e.g. "hello" and "你好" give an empty
 *  result). The Android AAR bundles these files and exports their directory
 *  through `PIPER_PLUS_DICTIONARIES_PATH`.
 *
 *  @param dict_dir  Optional directory containing OpenJTalk and/or CMU/pinyin
 *                   dictionaries. NULL = auto-detect only.
 *  @return Handle on success, NULL on failure (call piper_plus_get_last_error()).
 *  @threading Per-handle single-threaded; multiple handles are independent. */
PIPER_PLUS_API PiperPlusG2pHandle *piper_plus_g2p_create(const char *dict_dir);

/** Free a G2P handle. Safe to pass NULL. */
PIPER_PLUS_API void piper_plus_g2p_free(PiperPlusG2pHandle *handle);

/** Phonemize text without synthesis.
 *
 *  @param handle      Handle from piper_plus_g2p_create().
 *  @param text        UTF-8 input text. NULL or empty yields zero phonemes
 *                     with PIPER_PLUS_OK.
 *  @param language    Language code (e.g. "en", "ja"). NULL or empty enables
 *                     auto-detection via Unicode script analysis. pt /
 *                     pt-BR / pt-br read Brazilian and pt-PT / pt-pt
 *                     European Portuguese (result language "pt"). Another
 *                     code returns PIPER_PLUS_ERR_TEXT.
 *  @param out_result  Receives BORROWED pointers to a space-separated IPA
 *                     phoneme string and the resolved language code. Valid
 *                     until the next piper_plus_g2p_phonemize() call on the
 *                     same handle.
 *  @return PIPER_PLUS_OK on success, error code otherwise. */
PIPER_PLUS_API PiperPlusStatus piper_plus_g2p_phonemize(
    PiperPlusG2pHandle      *handle,
    const char              *text,
    const char              *language,
    PiperPlusPhonemeResult  *out_result);

/** Available language codes as a comma-separated string (e.g.
 *  "en,es,fr,ja,ko,pt,sv,zh"). The returned pointer is BORROWED and valid
 *  until the next call to this function on the same handle. Returns "" on
 *  error (NULL handle). */
PIPER_PLUS_API const char *piper_plus_g2p_available_languages(
    PiperPlusG2pHandle *handle);

/** Load a custom dictionary (JSON v1.0 / v2.0 schema). Replaces any previously
 *  loaded custom dictionary on this handle.
 *
 *  @param handle     Handle from piper_plus_g2p_create().
 *  @param dict_path  UTF-8 path to a custom dictionary JSON file.
 *  @return PIPER_PLUS_OK on success, PIPER_PLUS_ERR on parse/IO failure. */
PIPER_PLUS_API PiperPlusStatus piper_plus_g2p_load_custom_dict(
    PiperPlusG2pHandle *handle,
    const char         *dict_path);

/** Toggle the ZH-EN code-switching dispatch path on this G2P handle.
 *  See piper_plus_set_zh_en_dispatch() for semantics. Default = enabled (1). */
PIPER_PLUS_API PiperPlusStatus piper_plus_g2p_set_zh_en_dispatch(
    PiperPlusG2pHandle *handle,
    int32_t             enabled);

/** Returns 1 if ZH-EN dispatch is enabled, 0 if disabled, -1 on error. */
PIPER_PLUS_API int32_t piper_plus_g2p_is_zh_en_dispatch_enabled(
    const PiperPlusG2pHandle *handle);

/* ===== Speaker Encoder (EXPERIMENTAL -- not yet implemented) ========= */

/**
 * Opaque speaker encoder handle.
 * Wraps an ECAPA-TDNN ONNX model for extracting speaker embeddings.
 *
 * @note EXPERIMENTAL: The speaker encoder API surface is defined for forward
 *       compatibility but the implementation is not yet connected to a backend.
 *       All functions currently return an error or NULL.
 */
typedef struct PiperPlusSpeakerEncoder PiperPlusSpeakerEncoder;

/** Create a speaker encoder from an ONNX model file.
 *  @param model_path  Path to the speaker encoder .onnx file.
 *  @return Handle on success, or NULL on error (see piper_plus_get_last_error()). */
PIPER_PLUS_API PiperPlusSpeakerEncoder* piper_plus_speaker_encoder_create(
    const char *model_path);

/** Encode audio samples into a speaker embedding.
 *  @param encoder        Speaker encoder handle (must not be NULL).
 *  @param audio_samples  Mono float32 PCM audio samples.
 *  @param num_samples    Number of float samples in audio_samples.
 *  @param sample_rate    Sample rate of the input audio (e.g. 16000, 22050, 44100).
 *  @param embedding_out  Output buffer to receive the embedding (caller-allocated).
 *  @param embedding_dim  Size of embedding_out buffer (e.g. 256).
 *  @return Number of embedding dimensions written on success, or -1 on error. */
PIPER_PLUS_API int32_t piper_plus_speaker_encoder_encode(
    PiperPlusSpeakerEncoder *encoder,
    const float *audio_samples,
    int32_t      num_samples,
    int32_t      sample_rate,
    float       *embedding_out,
    int32_t      embedding_dim);

/** Destroy a speaker encoder and release its resources. */
PIPER_PLUS_API void piper_plus_speaker_encoder_destroy(
    PiperPlusSpeakerEncoder *encoder);

#ifdef __cplusplus
}
#endif

#endif /* PIPER_PLUS_H_ */
