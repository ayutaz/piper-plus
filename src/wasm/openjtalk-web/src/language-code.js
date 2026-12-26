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
