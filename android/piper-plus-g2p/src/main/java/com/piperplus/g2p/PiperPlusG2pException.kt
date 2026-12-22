package com.piperplus.g2p

/**
 * Thrown when the underlying piper-plus G2P C API returns an error.
 *
 * The `message` carries the error string returned by
 * `piper_plus_get_last_error()` at the time the exception was thrown.
 * The optional `cause` lets callers chain a triggering exception
 * (e.g. an IOException from DictionaryDownloader) so stack traces
 * preserve the original failure.
 *
 * `@JvmOverloads` emits the `(String)` constructor that the JNI layer
 * (`piper_plus_g2p_jni.cpp`) needs: `JNIEnv::ThrowNew` looks up
 * `<init>(Ljava/lang/String;)V`, and a default argument alone does not
 * create it (API 24 then raised NoSuchMethodError).
 */
class PiperPlusG2pException @JvmOverloads constructor(
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)
