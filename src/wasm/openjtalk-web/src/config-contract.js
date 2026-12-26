/**
 * How config.json is read (docs/spec/inference-input-contract.toml, Issue
 * #1082). Every runtime follows the same rule:
 *
 * - speaker_embedding width: the graph's static width, checked against the
 *   optional top-level `speaker_embedding_dim`; a dynamic width takes the
 *   config value, and with neither the load fails.
 *
 * @module piper-plus/config-contract
 */

const SPEAKER_EMBEDDING_ERROR_PREFIX = "piper-plus: speaker_embedding: ";

/**
 * An Error whose message is `piper-plus: speaker_embedding: <code> (<detail>)`.
 * @param {string} code
 * @param {string} detail
 * @returns {Error}
 */
export function speakerEmbeddingError(code, detail) {
  const error = new Error(`${SPEAKER_EMBEDDING_ERROR_PREFIX}${code} (${detail})`);
  error.code = code;
  return error;
}

/**
 * Whether a declared axis length is a usable static width. Symbolic axes
 * (strings), -1, 0 and missing values are dynamic.
 * @param {unknown} dim
 * @returns {boolean}
 */
function isStaticDim(dim) {
  return Number.isSafeInteger(dim) && dim > 0;
}

/**
 * The width of the speaker_embedding input, resolved when the voice is loaded.
 *
 * @param {number|string|null|undefined} graphDim - Second axis of the model's
 *   speaker_embedding input; `null` when the model has no such input.
 *   Strings (symbolic axes), -1 and 0 are dynamic.
 * @param {object|null|undefined} config - config.json contents; its optional
 *   top-level `speaker_embedding_dim` is checked against the graph.
 * @param {{hasInput?: boolean}} [options] - `hasInput: false` (or a null
 *   graphDim with hasInput unset) means the model has no speaker_embedding
 *   input, so no width is needed.
 * @returns {number|null} The width, or null when the model has no input.
 * @throws {Error} `piper-plus: speaker_embedding: <code> (...)` with code
 *   `invalid-config-dim`, `config-dim-mismatch` or `dim-unknown`.
 */
export function resolveSpeakerEmbeddingDim(graphDim, config, options = {}) {
  const hasInput = options.hasInput ?? graphDim !== null;
  if (!hasInput) {
    return null;
  }
  const hasConfigDim =
    config !== null &&
    config !== undefined &&
    Object.prototype.hasOwnProperty.call(config, "speaker_embedding_dim") &&
    config.speaker_embedding_dim !== null;
  const configDim = hasConfigDim ? config.speaker_embedding_dim : null;
  if (hasConfigDim && !isStaticDim(configDim)) {
    throw speakerEmbeddingError(
      "invalid-config-dim",
      `config speaker_embedding_dim ${JSON.stringify(configDim)} must be a positive integer`
    );
  }
  if (isStaticDim(graphDim)) {
    if (hasConfigDim && configDim !== graphDim) {
      throw speakerEmbeddingError(
        "config-dim-mismatch",
        `model declares ${graphDim}, config speaker_embedding_dim is ${configDim}`
      );
    }
    return graphDim;
  }
  if (hasConfigDim) {
    return configDim;
  }
  throw speakerEmbeddingError(
    "dim-unknown",
    `model declares a dynamic width ${JSON.stringify(graphDim ?? null)} and config.json ` +
      "has no speaker_embedding_dim"
  );
}
