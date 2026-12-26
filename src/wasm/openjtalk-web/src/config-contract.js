/**
 * How config.json is read (docs/spec/inference-input-contract.toml, Issue
 * #1082). Every runtime follows the same rule:
 *
 * - speaker_embedding width: the graph's static width, checked against the
 *   optional top-level `speaker_embedding_dim`; a dynamic width takes the
 *   config value, and with neither the load fails. The value must be a JSON
 *   integer: `192.0` is refused although JSON.parse gives it as 192.
 *
 * @module piper-plus/config-contract
 */

const SPEAKER_EMBEDDING_ERROR_PREFIX = "piper-plus: speaker_embedding: ";

/**
 * The top-level speaker_embedding_dim of the configs read by
 * parseConfigJson(), with its source text. A config object built in code has
 * no entry; a value changed after parsing no longer matches its entry.
 * @type {WeakMap<object, {value: unknown, source: string}>}
 */
const configDimSources = new WeakMap();

/** A JSON integer literal (no fraction, no exponent). */
const JSON_INTEGER = /^-?(?:0|[1-9]\d*)$/;

/**
 * Parse config.json text, keeping the source text of the top-level
 * `speaker_embedding_dim` so that resolveSpeakerEmbeddingDim() can refuse a
 * non-integer literal such as `192.0`. Where JSON.parse does not hand the
 * reviver its source text (engines without JSON.parse source text access),
 * the value is checked as a number only.
 * @param {string} text
 * @returns {any} The parsed config.
 * @throws {SyntaxError} When the text is not JSON.
 */
export function parseConfigJson(text) {
  const sources = new Map();
  const config = JSON.parse(text, function reviver(key, value, context) {
    if (key === "speaker_embedding_dim" && typeof context?.source === "string") {
      sources.set(this, { value, source: context.source });
    }
    return value;
  });
  const entry = config !== null && typeof config === "object" ? sources.get(config) : undefined;
  if (entry !== undefined) {
    configDimSources.set(config, entry);
  }
  return config;
}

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
  const parsed = hasConfigDim ? configDimSources.get(config) : undefined;
  const configSource = parsed !== undefined && parsed.value === configDim ? parsed.source : null;
  const nonIntegerLiteral =
    configSource !== null && typeof configDim === "number" && !JSON_INTEGER.test(configSource);
  if (hasConfigDim && (nonIntegerLiteral || !isStaticDim(configDim))) {
    throw speakerEmbeddingError(
      "invalid-config-dim",
      `config speaker_embedding_dim ${nonIntegerLiteral ? configSource : JSON.stringify(configDim)} must be a positive integer`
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
