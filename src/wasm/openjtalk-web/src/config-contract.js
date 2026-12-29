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
 *   config value, and with neither the load fails. The value must be a JSON
 *   integer: `192.0` is refused although JSON.parse gives it as 192 (read
 *   the file with parseConfigJson() to keep its source text).
 * - value types ([config_file.wrong_dtype], B-7): the keys a runtime
 *   synthesizes with are checked right after the parse, before the model
 *   loads (checkConfigDtypes()), and the first wrong one fails the load with
 *   `piper-plus: config: wrong-dtype (<keypath> is <type>, expected <type>)`
 *   or `piper-plus: config: out-of-range (<keypath> is <value>, expected
 *   <range>)`, followed by ` [<config path>]`. The rules are the canonical
 *   piper_train.ort_utils.check_config_dtypes, pinned by the D-B7 cases of
 *   tests/fixtures/onnx_io_kinds/invalid_input_cases.json. The Node CLI,
 *   PiperPlus.initialize() and ModelManager.loadModel() all read config.json
 *   through loadConfigText() / checkConfig() / readConfigResponse().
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
 * The source text of every number in the configs read by parseConfigJson():
 * holder object (the config, a nested object or an array) -> key (an array
 * index as a string) -> {value, source}. A config object built in code has
 * no entry; a value changed after parsing no longer matches its entry.
 * @type {WeakMap<object, Map<string, {value: number, source: string}>>}
 */
const configNumberSources = new WeakMap();

/** A JSON integer literal (no fraction, no exponent). */
const JSON_INTEGER = /^-?(?:0|[1-9]\d*)$/;

/**
 * The largest integer a checked key holds ([config_file.wrong_dtype]
 * integer_max; the C# runtime reads them as Int32).
 */
export const CONFIG_INT_MAX = 2147483647;
const CONFIG_INT_MAX_BIG = BigInt(CONFIG_INT_MAX);

/** The sample rate when config.json has no `audio.sample_rate` (or it is null). */
export const DEFAULT_SAMPLE_RATE = 22050;

const SCALE_KEYS = ["noise_scale", "length_scale", "noise_w", "noise_scale_w"];

/**
 * Parse config.json text, keeping the source text of every number so that
 * checkConfigDtypes() and resolveSpeakerEmbeddingDim() can refuse a
 * non-integer literal such as `2.0` for an integer key. Where JSON.parse
 * does not hand the reviver its source text (engines without JSON.parse
 * source text access), the values are checked as numbers only (known
 * difference npm-fraction-zero).
 * @param {string} text
 * @returns {any} The parsed config.
 * @throws {SyntaxError} When the text is not JSON.
 */
export function parseConfigJson(text) {
  return JSON.parse(text, function reviver(key, value, context) {
    if (typeof value === "number" && typeof context?.source === "string") {
      let keys = configNumberSources.get(this);
      if (keys === undefined) {
        keys = new Map();
        configNumberSources.set(this, keys);
      }
      keys.set(key, { value, source: context.source });
    }
    return value;
  });
}

/**
 * The source text of `holder[key]` as parseConfigJson() read it, or null
 * (an object built in code, a value changed since, no source text).
 * @param {WeakMap<object, Map<string, {value: number, source: string}>>} sources
 * @param {object} holder
 * @param {string|number} key
 * @param {unknown} value - The value now held, which must still be the parsed one.
 * @returns {string|null}
 */
function numberSource(sources, holder, key, value) {
  const entry = sources.get(holder)?.get(String(key));
  return entry !== undefined && Object.is(entry.value, value) ? entry.source : null;
}

/**
 * An Error whose message is `piper-plus: config: <code> (<detail>)`, with
 * `code` set.
 * @param {string} code
 * @param {string} detail
 * @returns {Error}
 */
export function configError(code, detail) {
  const error = new Error(`${CONFIG_ERROR_PREFIX}${code} (${detail})`);
  error.code = code;
  return error;
}

/**
 * The JSON type name of a parsed value, as the wrong-dtype line says it:
 * null / boolean / integer (a number written without a fraction or an
 * exponent) / number / string / array / object. With no source text a whole
 * number is an integer. `undefined` (only in an object built in code) is
 * null.
 * @param {unknown} value
 * @param {string|null} [source] - The number's source text, when known.
 * @returns {string}
 */
export function configJsonType(value, source = null) {
  if (value === null || value === undefined) {
    return "null";
  }
  if (typeof value === "boolean") {
    return "boolean";
  }
  if (typeof value === "number") {
    const integer = source !== null ? JSON_INTEGER.test(source) : Number.isInteger(value);
    return integer ? "integer" : "number";
  }
  if (typeof value === "string") {
    return "string";
  }
  if (Array.isArray(value)) {
    return "array";
  }
  return typeof value === "object" ? "object" : typeof value;
}

/** The type name of config.json's top level, for the invalid-json line. */
function topLevelTypeName(value) {
  if (value === null) {
    return "null";
  }
  if (Array.isArray(value)) {
    return "array";
  }
  return typeof value === "object" ? "object" : typeof value;
}

/**
 * A map key as a JSON string: only `"`, `\` and U+0000..U+001F are escaped
 * (`\"` `\\` `\b` `\f` `\n` `\r` `\t`, else `\u00xx`), everything else is
 * kept as is (as Python's json.dumps(ensure_ascii=False)).
 * @param {string} key
 * @returns {string}
 */
function jsonStringLiteral(key) {
  const named = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
  };
  // eslint-disable-next-line no-control-regex
  const escaped = key.replace(/["\\\u0000-\u001f]/g, (c) =>
    c in named ? named[c] : `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`
  );
  return `"${escaped}"`;
}

/** `parent["key"]`: a map member's keypath. */
function mapKeyPath(parent, key) {
  return `${parent}[${jsonStringLiteral(key)}]`;
}

function wrongDtype(keypath, value, source, expected) {
  const error = configError(
    "wrong-dtype",
    `${keypath} is ${configJsonType(value, source)}, expected ${expected}`
  );
  error.keypath = keypath;
  return error;
}

/**
 * An integer in [minimum, CONFIG_INT_MAX] (no lower bound for null): a
 * boolean or a number with a fraction / exponent is wrong-dtype.
 * @returns {number} The value.
 */
function checkConfigInt(keypath, value, source, minimum) {
  if (configJsonType(value, source) !== "integer") {
    throw wrongDtype(keypath, value, source, "integer");
  }
  // The exact integer: the source text, which keeps digits a Number loses.
  const exact = BigInt(source ?? value);
  if (exact > CONFIG_INT_MAX_BIG || (minimum !== null && exact < BigInt(minimum))) {
    const range =
      minimum === null ? `at most ${CONFIG_INT_MAX}` : `${minimum} to ${CONFIG_INT_MAX}`;
    const error = configError("out-of-range", `${keypath} is ${exact}, expected ${range}`);
    error.keypath = keypath;
    throw error;
  }
  return value;
}

/** True for an object, false for null / absent (the key is absent), wrong-dtype else. */
function checkConfigObject(keypath, value) {
  if (value === null || value === undefined) {
    return false;
  }
  if (typeof value !== "object" || Array.isArray(value)) {
    throw wrongDtype(keypath, value, null, "object");
  }
  return true;
}

/** An own property's value (a key inherited from Object.prototype is absent). */
function own(object, key) {
  return Object.prototype.hasOwnProperty.call(object, key) ? object[key] : undefined;
}

/**
 * Refuse a config.json value of the wrong JSON type (B-7,
 * docs/spec/inference-input-contract.toml [config_file.wrong_dtype]; the
 * canonical is piper_train.ort_utils.check_config_dtypes). In this order,
 * the first wrong value throws:
 *
 * - `audio`: an object; `audio.sample_rate` an integer >= 1,
 *   `audio.hop_size` an integer (0 and below fall back to 256);
 * - `inference`: an object; `noise_scale` / `length_scale` / `noise_w` /
 *   `noise_scale_w` numbers (an integer is a number);
 * - `num_speakers` / `num_languages` / `num_symbols`: integers >= 0;
 * - `speaker_id_map` / `language_id_map`: objects of integers >= 0;
 * - `phoneme_id_map`: an object of arrays of integers >= 0;
 * - `phoneme_map`: an object of arrays of strings;
 * - `phoneme_id_aliases`: checkPhonemeIdAliases() (its own
 *   `piper-plus: config: phoneme_id_aliases:` line).
 *
 * Every integer is at most 2^31 - 1. A boolean is never a number, and a
 * number written with a fraction or an exponent (`2.0`, known from the
 * source text parseConfigJson() kept) is not an integer. A checked key
 * whose value is null is the absent key; a null map value or array element
 * is wrong-dtype. Keys not listed (`dataset`, `espeak`, `language`,
 * `piper_version`, `prosody_*`, `audio.quality`, unknown keys) are not
 * looked at; keys match exactly. `phoneme_type` and `speaker_embedding_dim`
 * keep their own codes (resolvePhonemeType(), resolveSpeakerEmbeddingDim()).
 *
 * @param {object} config - A config.json object (the top level is checked by checkConfig()).
 * @param {WeakMap<object, Map<string, {value: number, source: string}>>} [sources] -
 *   The numbers' source text; parseConfigJson()'s by default.
 * @throws {Error} `piper-plus: config: wrong-dtype (...)` / `out-of-range (...)`
 *   with `code` and `keypath` set (no config path: checkConfig() adds it).
 */
export function checkConfigDtypes(config, sources = configNumberSources) {
  const source = (holder, key, value) => numberSource(sources, holder, key, value);
  const audio = own(config, "audio");
  if (checkConfigObject("audio", audio)) {
    const rate = own(audio, "sample_rate");
    if (rate !== null && rate !== undefined) {
      checkConfigInt("audio.sample_rate", rate, source(audio, "sample_rate", rate), 1);
    }
    const hop = own(audio, "hop_size");
    if (hop !== null && hop !== undefined) {
      checkConfigInt("audio.hop_size", hop, source(audio, "hop_size", hop), null);
    }
  }
  const inference = own(config, "inference");
  if (checkConfigObject("inference", inference)) {
    for (const key of SCALE_KEYS) {
      const value = own(inference, key);
      if (value !== null && value !== undefined && typeof value !== "number") {
        throw wrongDtype(`inference.${key}`, value, null, "number");
      }
    }
  }
  for (const key of ["num_speakers", "num_languages", "num_symbols"]) {
    const value = own(config, key);
    if (value !== null && value !== undefined) {
      checkConfigInt(key, value, source(config, key, value), 0);
    }
  }
  for (const key of ["speaker_id_map", "language_id_map"]) {
    const idMap = own(config, key);
    if (checkConfigObject(key, idMap)) {
      for (const [name, value] of Object.entries(idMap)) {
        checkConfigInt(mapKeyPath(key, name), value, source(idMap, name, value), 0);
      }
    }
  }
  for (const [key, element] of [
    ["phoneme_id_map", "integer"],
    ["phoneme_map", "string"],
  ]) {
    const table = own(config, key);
    if (!checkConfigObject(key, table)) {
      continue;
    }
    for (const [name, values] of Object.entries(table)) {
      const path = mapKeyPath(key, name);
      if (!Array.isArray(values)) {
        throw wrongDtype(path, values, source(table, name, values), "array");
      }
      values.forEach((value, i) => {
        if (element === "integer") {
          checkConfigInt(`${path}[${i}]`, value, source(values, i, value), 0);
        } else if (typeof value !== "string") {
          throw wrongDtype(`${path}[${i}]`, value, source(values, i, value), "string");
        }
      });
    }
  }
  checkPhonemeIdAliases(config);
}

/** The config key of the phoneme aliases (docs/spec/phoneme-alias-contract.toml). */
export const PHONEME_ID_ALIASES_KEY = "phoneme_id_aliases";
const PHONEME_ID_ALIASES_ERROR_PREFIX = `${CONFIG_ERROR_PREFIX}${PHONEME_ID_ALIASES_KEY}: `;

function phonemeIdAliasesError(detail) {
  const error = new Error(`${PHONEME_ID_ALIASES_ERROR_PREFIX}${detail}`);
  error.code = PHONEME_ID_ALIASES_KEY;
  return error;
}

/**
 * config.json's `phoneme_id_aliases` (alias key -> canonical key) of a model
 * trained with phoneme aliases (docs/spec/phoneme-alias-contract.toml
 * [config]): both keys are phoneme_id_map keys as written in the map, with
 * the same id list. An absent or null value is `{}` (every published model).
 * A value that is not an object of string -> string, names a key missing
 * from phoneme_id_map, gives an alias other ids than its canonical key, or
 * names a canonical key that is itself an alias (a chain, or an alias of
 * itself: the reverse map skips alias keys, so the id would lose its name)
 * throws `piper-plus: config: phoneme_id_aliases: <what is wrong>` (the
 * lines of the Python runtime's check_phoneme_id_aliases). checkConfigDtypes()
 * calls it after phoneme_id_map is checked, so every loader refuses it
 * before the model is read.
 * @param {object|null|undefined} config
 * @returns {Record<string, string>} The aliases.
 * @throws {Error} `piper-plus: config: phoneme_id_aliases: ...`.
 */
export function checkPhonemeIdAliases(config) {
  const aliases =
    config === null || config === undefined ? undefined : own(config, PHONEME_ID_ALIASES_KEY);
  if (aliases === null || aliases === undefined) {
    return {};
  }
  if (typeof aliases !== "object" || Array.isArray(aliases)) {
    throw phonemeIdAliasesError(`is ${configJsonType(aliases)}, expected an object of strings`);
  }
  const idMap = own(config, "phoneme_id_map") ?? {};
  for (const [alias, canonical] of Object.entries(aliases)) {
    const name = jsonStringLiteral(alias);
    if (typeof canonical !== "string") {
      throw phonemeIdAliasesError(`${name} is ${configJsonType(canonical)}, expected a string`);
    }
    const target = jsonStringLiteral(canonical);
    if (!Object.hasOwn(idMap, alias)) {
      throw phonemeIdAliasesError(`alias ${name} is not a phoneme_id_map key`);
    }
    if (!Object.hasOwn(idMap, canonical)) {
      throw phonemeIdAliasesError(`canonical key ${target} of ${name} is not a phoneme_id_map key`);
    }
    const ids = idMap[alias];
    const canonicalIds = idMap[canonical];
    if (ids.length !== canonicalIds.length || ids.some((id, i) => id !== canonicalIds[i])) {
      throw phonemeIdAliasesError(
        `${name} has ids [${ids.join(", ")}], its canonical key ${target} has ` +
          `[${canonicalIds.join(", ")}]`
      );
    }
    if (Object.hasOwn(aliases, canonical)) {
      // The reverse map skips alias keys: a canonical key that is an alias
      // (a chain, or an alias of itself) would leave the id without a name.
      throw phonemeIdAliasesError(`canonical key ${target} of ${name} is itself an alias`);
    }
  }
  return { ...aliases };
}

/**
 * A parsed config.json, checked: the top level must be an object
 * (`config: invalid-json`), then checkConfigDtypes(). A wrong value's line
 * gets ` [<path>]`, the config path (or URL) that was read.
 * @param {unknown} config
 * @param {string} path
 * @returns {object} The config.
 * @throws {Error} `piper-plus: config: invalid-json (<path>: ...)`, or
 *   `piper-plus: config: wrong-dtype (...) [<path>]` / `out-of-range (...) [<path>]`.
 */
export function checkConfig(config, path) {
  if (config === null || typeof config !== "object" || Array.isArray(config)) {
    throw configError(
      "invalid-json",
      `${path}: the top level is ${topLevelTypeName(config)}, expected an object`
    );
  }
  try {
    checkConfigDtypes(config);
  } catch (err) {
    if (err?.keypath === undefined) {
      throw err;
    }
    const error = new Error(`${err.message} [${path}]`);
    error.code = err.code;
    error.keypath = err.keypath;
    throw error;
  }
  return config;
}

/**
 * config.json text, parsed with parseConfigJson() and checked with
 * checkConfig(): the one reading of the Node CLI and the library.
 * @param {string} text
 * @param {string} path - The config path or URL, for the error line.
 * @returns {object}
 * @throws {Error} `piper-plus: config: invalid-json (<path>: <reason>)` when
 *   the text is not JSON, and the errors of checkConfig().
 */
export function loadConfigText(text, path) {
  let config;
  try {
    config = parseConfigJson(text);
  } catch (err) {
    throw configError("invalid-json", `${path}: ${err.message}`);
  }
  return checkConfig(config, path);
}

/**
 * A fetched config.json: read as text (so that 2.0 is told apart from 2)
 * when the response has text(), else with json() (known difference
 * npm-fraction-zero), then checked like loadConfigText().
 * @param {{text?: () => Promise<string>, json: () => Promise<unknown>}} response
 * @param {string} url - The URL fetched, for the error line.
 * @returns {Promise<object>}
 */
export async function readConfigResponse(response, url) {
  if (typeof response.text === "function") {
    return loadConfigText(await response.text(), url);
  }
  let config;
  try {
    config = await response.json();
  } catch (err) {
    throw configError("invalid-json", `${url}: ${err.message}`);
  }
  return checkConfig(config, url);
}

/**
 * The sample rate of a config: `audio.sample_rate`, or 22050 when `audio`
 * or the key is absent or null. A value checkConfigDtypes() refuses (a
 * config built in code) throws the same error, so no WAV of 0 or 1 Hz is
 * written.
 * @param {object|null|undefined} config
 * @returns {number}
 */
export function configSampleRate(config) {
  const audio = config?.audio;
  if (audio === null || audio === undefined) {
    return DEFAULT_SAMPLE_RATE;
  }
  checkConfigObject("audio", audio);
  const rate = own(audio, "sample_rate");
  if (rate === null || rate === undefined) {
    return DEFAULT_SAMPLE_RATE;
  }
  return checkConfigInt(
    "audio.sample_rate",
    rate,
    numberSource(configNumberSources, audio, "sample_rate", rate),
    1
  );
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
  const configSource = hasConfigDim
    ? numberSource(configNumberSources, config, "speaker_embedding_dim", configDim)
    : null;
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
