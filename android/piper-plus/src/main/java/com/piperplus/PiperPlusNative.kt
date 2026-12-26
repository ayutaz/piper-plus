package com.piperplus

/**
 * The engine calls [PiperPlus] makes through JNI.
 *
 * [PiperPlusNative] is the real one; unit tests give [PiperPlus] a fake so
 * the streaming flow can run on the JVM without the native library.
 */
internal interface PiperPlusBridge {
    fun nativeSynthesize(handle: Long, text: String, speakerId: Int): ShortArray
    fun nativeSynthStart(handle: Long, text: String, speakerId: Int): Int
    fun nativeSynthNext(handle: Long, isLast: BooleanArray): ShortArray
    fun nativeSynthCancel(handle: Long)
    fun nativeFree(handle: Long)
    fun nativeSampleRate(handle: Long): Int
    fun nativeNumSpeakers(handle: Long): Int
    fun nativeNumLanguages(handle: Long): Int
}

/**
 * Low-level JNI bridge to the piper-plus C API.
 *
 * All methods throw [PiperPlusException] on native errors.
 * This class is internal -- use [PiperPlus] for the public API.
 */
internal object PiperPlusNative : PiperPlusBridge {
    init {
        System.loadLibrary("piper_plus_jni")
    }

    /**
     * Create a native PiperPlusEngine.
     *
     * @param modelPath  Absolute path to the .onnx model file.
     * @param configPath Absolute path to the .json config, or null for auto-detect.
     * @param dictDir    Absolute path to the OpenJTalk dictionary directory, or null.
     * @return Native handle (pointer as Long). Never 0 on success.
     * @throws PiperPlusException on creation failure.
     */
    external fun nativeCreate(modelPath: String, configPath: String?, dictDir: String?): Long

    /**
     * One-shot synthesis.
     *
     * @param handle    Native engine handle from [nativeCreate].
     * @param text      Text to synthesize (UTF-8).
     * @param speakerId Speaker index (0-based).
     * @return PCM 16-bit audio samples.
     * @throws PiperPlusException on synthesis failure.
     */
    override external fun nativeSynthesize(handle: Long, text: String, speakerId: Int): ShortArray

    /**
     * Set the language of later synthesis (`piper_plus_set_language`).
     *
     * @param handle   Native engine handle.
     * @param language Language code ("ja", "pt-PT", ...), or null / "" to clear it.
     * @throws PiperPlusException when the model's language_id_map lacks the code.
     */
    external fun nativeSetLanguage(handle: Long, language: String?)

    /**
     * Start iterator-based streaming synthesis.
     *
     * @param handle    Native engine handle.
     * @param text      Text to synthesize.
     * @param speakerId Speaker index.
     * @return Sample rate in Hz.
     * @throws PiperPlusException on failure.
     */
    override external fun nativeSynthStart(handle: Long, text: String, speakerId: Int): Int

    /**
     * Get the next audio chunk from the streaming iterator.
     *
     * The chunk may be empty without being the last one (a sentence that
     * phonemizes to nothing), so the end is [isLast], never an empty chunk.
     * Do not call again after [isLast] is set: the iterator is finished.
     *
     * @param handle Native engine handle.
     * @param isLast One-element array; element 0 is set to true on the last chunk.
     * @return PCM 16-bit chunk (possibly empty).
     * @throws PiperPlusException on failure.
     */
    override external fun nativeSynthNext(handle: Long, isLast: BooleanArray): ShortArray

    /**
     * Stop the streaming iterator before its last chunk and free the engine
     * (`piper_plus_synth_cancel`). With no iterator running it does nothing,
     * so it is safe on every exit path. Never throws.
     *
     * @param handle Native engine handle (0 is a no-op).
     */
    override external fun nativeSynthCancel(handle: Long)

    /**
     * Free the native engine. Safe to call multiple times (idempotent after first call).
     *
     * @param handle Native engine handle (0 is a no-op).
     */
    override external fun nativeFree(handle: Long)

    /**
     * Query the sample rate of the loaded model.
     *
     * @param handle Native engine handle.
     * @return Sample rate in Hz (typically 22050).
     */
    override external fun nativeSampleRate(handle: Long): Int

    /**
     * Query the number of speakers in the loaded model.
     *
     * @param handle Native engine handle.
     * @return Number of speakers.
     */
    override external fun nativeNumSpeakers(handle: Long): Int

    /**
     * Query the number of languages in the loaded model.
     *
     * @param handle Native engine handle.
     * @return Number of languages.
     */
    override external fun nativeNumLanguages(handle: Long): Int
}
