/**
 * How config.json is read (docs/spec/inference-input-contract.toml, Issues
 * #1071 / #1082). Every runtime follows the same rules, pinned by
 * tests/fixtures/config/config_interpretation_cases.json:
 *
 * - scales: the value the caller gave > config.json `inference` > the
 *   fallback 0.4 / 1.0 / 0.5. `noise_w` falls back to the legacy key
 *   `noise_scale_w`.
 * - phoneme_type: absent = "multilingual"; only the exact lowercase
 *   "openjtalk" / "bilingual" / "multilingual" are accepted, and anything
 *   else fails when the voice is loaded.
 * - speaker_embedding width: the graph's static width, checked against the
 *   optional top-level `speaker_embedding_dim`; a dynamic width takes the
 *   config value, and with neither the load fails.
 *
 * @module piper-plus/config-contract
 */

export const DEFAULT_NOISE_SCALE = 0.4;
export const DEFAULT_LENGTH_SCALE = 1.0;
export const DEFAULT_NOISE_W = 0.5;

const CONFIG_ERROR_PREFIX = "piper-plus: config: ";
const SPEAKER_EMBEDDING_ERROR_PREFIX = "piper-plus: speaker_embedding: ";

/** The phonemizer kind of each accepted phoneme_type ("bilingual" is a legacy alias). */
const PHONEME_TYPE_KINDS = Object.freeze({
  openjtalk: "openjtalk",
  bilingual: "multilingual",
  multilingual: "multilingual",
});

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
 * The scales fed to the model: each value the caller gave, else config.json's
 * `inference` section, else the fallback. A value is "given" when it is
 * neither undefined nor null, so a value equal to the fallback still wins
 * over the config.
 *
 * @param {object|null|undefined} config - config.json contents.
 * @param {{noiseScale?: number|null, lengthScale?: number|null, noiseW?: number|null}} [explicit]
 * @returns {{noiseScale: number, lengthScale: number, noiseW: number}}
 */
export function resolveScales(config, explicit = {}) {
  const inference = config?.inference ?? {};
  return {
    noiseScale: explicit.noiseScale ?? inference.noise_scale ?? DEFAULT_NOISE_SCALE,
    lengthScale: explicit.lengthScale ?? inference.length_scale ?? DEFAULT_LENGTH_SCALE,
    noiseW: explicit.noiseW ?? inference.noise_w ?? inference.noise_scale_w ?? DEFAULT_NOISE_W,
  };
}

/**
 * The phonemizer kind of config.json's `phoneme_type`: "multilingual" when the
 * key is absent, "openjtalk" or "multilingual" for the accepted values.
 *
 * @param {object|null|undefined} config
 * @returns {"openjtalk"|"multilingual"}
 * @throws {Error} `piper-plus: config: unsupported-phoneme-type (...)` for any
 *   other value (espeak, text, unknown, empty, other case, non-string).
 */
export function resolvePhonemeType(config) {
  if (
    config === null ||
    config === undefined ||
    !Object.prototype.hasOwnProperty.call(config, "phoneme_type")
  ) {
    return "multilingual";
  }
  const value = config.phoneme_type;
  if (
    typeof value === "string" &&
    Object.prototype.hasOwnProperty.call(PHONEME_TYPE_KINDS, value)
  ) {
    return PHONEME_TYPE_KINDS[value];
  }
  const error = new Error(
    `${CONFIG_ERROR_PREFIX}unsupported-phoneme-type (phoneme_type ${JSON.stringify(value)}; ` +
      `expected one of ${Object.keys(PHONEME_TYPE_KINDS).join(", ")})`
  );
  error.code = "unsupported-phoneme-type";
  throw error;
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
