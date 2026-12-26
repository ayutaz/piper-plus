/**
 * AbortSignal helpers for the streaming API (Issue #1416).
 *
 * `PiperPlus.synthesizeStreaming(text, { signal })` and
 * `StreamingTTSPipeline.synthesizeAndPlay(text, lang, { signal })` check the
 * signal at sentence boundaries only (docs/spec/streaming-api-contract.toml
 * `[error_handling.cancellation]`, mid_sentence_abort = false) and reject
 * with `signal.reason`, as fetch() does.
 */

/**
 * Check that `signal` is absent or an AbortSignal.
 * @param {*} signal
 * @param {string} name - The option name used in the error message.
 * @returns {AbortSignal|null}
 */
export function validateAbortSignal(signal, name) {
  if (signal === undefined || signal === null) {
    return null;
  }
  const { AbortSignal } = globalThis;
  const isSignal =
    (typeof AbortSignal === "function" && signal instanceof AbortSignal) ||
    // A signal of another realm (an iframe, a polyfill) is not an instance
    // of this realm's AbortSignal; accept anything shaped like one.
    (typeof signal === "object" &&
      typeof signal.aborted === "boolean" &&
      typeof signal.addEventListener === "function");
  if (!isSignal) {
    throw new TypeError(`${name} must be an AbortSignal`);
  }
  return signal;
}

/**
 * Throw `signal.reason` when the signal has been aborted. A signal without a
 * reason (an old runtime or a polyfill) throws an "AbortError".
 * @param {AbortSignal|null|undefined} signal
 */
export function throwIfAborted(signal) {
  if (!signal || !signal.aborted) {
    return;
  }
  if (signal.reason !== undefined) {
    throw signal.reason;
  }
  const { DOMException } = globalThis;
  if (typeof DOMException === "function") {
    throw new DOMException("This operation was aborted", "AbortError");
  }
  const error = new Error("This operation was aborted");
  error.name = "AbortError";
  throw error;
}
