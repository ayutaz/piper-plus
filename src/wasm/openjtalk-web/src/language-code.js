/**
 * Language codes given to PiperPlus (`options.language`).
 *
 * - docs/spec/pt-dialect-contract.toml [language_codes]: `pt` / `pt-BR` /
 *   `pt-br` read Brazilian Portuguese and `pt-PT` / `pt-pt` European
 *   Portuguese. Only these spellings are codes (no other case folding).
 * - All five take the language id of `pt`: language_id_map has no dialect
 *   keys. The dialect only picks the phonemizer.
 * - A code whose id key the model's language_id_map lacks is an error
 *   (docs/spec/inference-input-contract.toml [language_id.error_codes],
 *   Issue #1019); before, the request went on without `lid`.
 *
 * @module piper-plus/language-code
 */

/** Phonemizer code of European Portuguese, as `@piper-plus/g2p` names it. */
export const PT_EU = "pt-PT";

/** Phonemizer code of each Portuguese code of the contract. */
const PT_CODES = {
  pt: "pt",
  "pt-BR": "pt",
  "pt-br": "pt",
  "pt-PT": PT_EU,
  "pt-pt": PT_EU,
};

/**
 * The code the phonemizer is asked for: `pt` or `pt-PT` for a Portuguese code
 * of the contract, any other code as it is.
 *
 * @param {string} code
 * @returns {string}
 */
export function phonemizerLanguage(code) {
  return Object.hasOwn(PT_CODES, code) ? PT_CODES[code] : code;
}

/**
 * The language_id_map key of a code: `pt` for every Portuguese code, any
 * other code as it is.
 *
 * @param {string} code
 * @returns {string}
 */
export function languageIdKey(code) {
  return Object.hasOwn(PT_CODES, code) ? "pt" : code;
}

/**
 * The language id of a code in `languageIdMap`, or undefined when the map
 * does not hold it.
 *
 * @param {string} code
 * @param {Record<string, number>} languageIdMap
 * @returns {number|undefined}
 */
export function languageId(code, languageIdMap) {
  const key = languageIdKey(code);
  return Object.hasOwn(languageIdMap, key) ? languageIdMap[key] : undefined;
}

/**
 * The phonemizer code of a language given for a model with
 * `languageIdMap`. Throws when the map does not hold it; the message names
 * the code and the codes the model takes.
 *
 * @param {string} code
 * @param {Record<string, number>} languageIdMap
 * @returns {string}
 */
export function resolveLanguageCode(code, languageIdMap) {
  if (languageId(code, languageIdMap) === undefined) {
    const available = Object.keys(languageIdMap);
    if (available.includes("pt")) {
      available.push(...Object.keys(PT_CODES).filter((c) => c !== "pt"));
    }
    throw new Error(
      `piper-plus: language_id: unknown-language-code ("${code}" is not in the ` +
        `model's language_id_map; available: ${available.join(", ")})`
    );
  }
  return phonemizerLanguage(code);
}

/**
 * A numeric language id given at an entry (the CLI's JSONL `language_id`),
 * checked against the model's config (docs/spec/cli-flag-contract.toml
 * [language_resolution]); the id must already be an integer >= 0
 * (checkIdValue).
 *
 * - With language_id_map: an id outside [0, N) throws
 *   `piper-plus: language_id: out-of-range`; N is config num_languages,
 *   else the map's size.
 * - Without it and with num_languages > 1: an id outside [0, num_languages)
 *   throws the same error ("a numeric id outside the model's languages is
 *   the same error"); an id inside is kept as given.
 * - Without it and with num_languages <= 1 (or none): the id is dropped
 *   (`languageId` undefined, so a declared lid is fed 0) and `warning` says
 *   so.
 *
 * Only entries check: the feed layer (createIdFeeds) feeds any id it gets.
 *
 * @param {number|null|undefined} id
 * @param {object|null} config
 * @returns {{ languageId: number|undefined, warning: string|null }}
 */
export function resolveEntryLanguageId(id, config) {
  if (id === undefined || id === null) {
    return { languageId: undefined, warning: null };
  }
  const map = config?.language_id_map;
  const declared = config?.num_languages;
  const count = Number.isInteger(declared) && declared >= 1 ? declared : null;
  const checkRange = (n) => {
    if (id >= n) {
      throw new RangeError(
        `piper-plus: language_id: out-of-range (got ${id}; the model has ${n} ` +
          `language${n === 1 ? "" : "s"}${n > 0 ? `, ids 0..${n - 1}` : ""})`
      );
    }
    return { languageId: id, warning: null };
  };
  if (map && typeof map === "object") {
    return checkRange(count ?? Object.keys(map).length);
  }
  if (count !== null && count > 1) {
    return checkRange(count);
  }
  return {
    languageId: undefined,
    warning:
      `piper-plus: warning: language_id ${id} was given, but the model has no ` +
      `language_id_map (a single-language model); no language id is used`,
  };
}
