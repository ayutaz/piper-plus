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
 * The codes some G2P of this package reads: the Rust WASM G2P's ja and zh,
 * the JS G2P's languages, and the Portuguese codes of the contract. A
 * combination such as `ja-en` is none of them: the package's G2P reads one
 * language per request.
 */
const G2P_LANGUAGE_CODES = new Set([
  "ja",
  "en",
  "zh",
  "ko",
  "es",
  "fr",
  "sv",
  ...Object.keys(PT_CODES),
]);

/**
 * Check a code given with text for a model without language_id_map
 * (docs/spec/cli-flag-contract.toml [language_resolution]
 * no_map_unknown_text_code): a code no G2P of this package reads throws
 * `piper-plus: language_id: unknown-language-code`, before the no_map
 * warning and before inference. "Reads" is decided by the code, not by the
 * model's phoneme_type. A phoneme_ids entry needs no G2P and does not call
 * this (resolveEntryLanguageCode).
 *
 * @param {string} code
 * @returns {string} the code
 */
export function checkG2pLanguageCode(code) {
  if (!G2P_LANGUAGE_CODES.has(code)) {
    throw new Error(
      `piper-plus: language_id: unknown-language-code ("${code}" is not a language ` +
        `this package's G2P reads, and the model has no language_id_map to name ` +
        `another; known: ${[...G2P_LANGUAGE_CODES].join(", ")})`
    );
  }
  return code;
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
 * The model's language_id_map, or null when it has none
 * (docs/spec/cli-flag-contract.toml [language_resolution] empty_map): an
 * absent or null map, a value that is not an object, and an empty map `{}`
 * are no map, as in the training-side `config.get("language_id_map") or
 * None`. Before, `{}` was read as a map holding no code.
 *
 * @param {object|null|undefined} config
 * @returns {Record<string, number>|null}
 */
export function configLanguageIdMap(config) {
  const map = config?.language_id_map;
  if (!map || typeof map !== "object" || Array.isArray(map)) {
    return null;
  }
  return Object.keys(map).length > 0 ? map : null;
}

/**
 * The languages the phonemizer of a config without language_id_map (none, or
 * `{}`) reads, as Python's `PiperVoice._multilingual_languages` (#1442):
 *
 * - phoneme_type "bilingual": ja, en (Latin-script text is read in English);
 * - "multilingual" (or no phoneme_type): ja, en, zh, es, fr, pt, plus sv when
 *   `language` is `sv` (only then: with sv among the languages the per-word
 *   Swedish detection would re-read words such as "och" on the 6-language
 *   models), and pt-PT in place of pt when `language` is `pt-PT`.
 *
 * The config's "language" block (language.code) is not read. Null for a
 * config with a map and for "openjtalk".
 *
 * @param {object|null|undefined} config
 * @param {string} [language] the phonemizer code of the request (phonemizerLanguage)
 * @returns {string[]|null}
 */
export function defaultPhonemizerLanguages(config, language) {
  if (configLanguageIdMap(config) || config?.phoneme_type === "openjtalk") {
    return null;
  }
  if (config?.phoneme_type === "bilingual") {
    return ["ja", "en"];
  }
  const languages = ["ja", "en", "zh", "es", "fr", "pt"];
  if (language === "sv") {
    languages.push("sv");
  }
  if (language === PT_EU) {
    languages[languages.indexOf("pt")] = PT_EU;
  }
  return languages;
}

/**
 * The language ids of a model, the same for every entry
 * (docs/spec/cli-flag-contract.toml [language_resolution] language_set):
 *
 * - with language_id_map: the map's values (num_languages is not read: the
 *   producer writes max(id) + 1, so a map may skip ids, and a config may
 *   carry a stale count);
 * - without it: [0, N) when num_languages N > 1;
 * - otherwise null (no languages: no_map).
 *
 * @param {object|null|undefined} config
 * @returns {Set<number>|null}
 */
export function configLanguageSet(config) {
  const map = configLanguageIdMap(config);
  if (map) {
    return new Set(Object.values(map));
  }
  const count = config?.num_languages;
  if (Number.isInteger(count) && count > 1) {
    return new Set(Array.from({ length: count }, (_, i) => i));
  }
  return null;
}

/** The ids of a language set for an error message: `0, 2` or `0..2`. */
function describeIds(ids) {
  const sorted = [...ids].sort((a, b) => a - b);
  const contiguous = sorted.every((id, i) => id === i);
  if (contiguous && sorted.length > 2) {
    return `ids 0..${sorted.length - 1}`;
  }
  return `ids ${sorted.join(", ")}`;
}

/**
 * A numeric language id given at an entry (the CLI's JSONL `language_id`),
 * checked against the model's languages (configLanguageSet,
 * docs/spec/cli-flag-contract.toml [language_resolution.jsonl_language_id]);
 * the id must already be an integer >= 0 (checkIdValue).
 *
 * - With language_id_map: an id that is not one of the map's values throws
 *   `piper-plus: language_id: out-of-range`.
 * - Without it and with num_languages N > 1: an id outside [0, N) throws
 *   the same error ("a numeric id outside the model's languages is the same
 *   error"); an id inside is kept as given.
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
  const languages = configLanguageSet(config);
  if (languages === null) {
    return {
      languageId: undefined,
      warning:
        `piper-plus: warning: language_id ${id} was given, but the model has no ` +
        `language_id_map (a single-language model); no language id is used`,
    };
  }
  if (!languages.has(id)) {
    const where = configLanguageIdMap(config)
      ? `the model's language_id_map has ${describeIds(languages)}`
      : `the model has ${languages.size} languages, ${describeIds(languages)}`;
    throw new RangeError(`piper-plus: language_id: out-of-range (got ${id}; ${where})`);
  }
  return { languageId: id, warning: null };
}

/**
 * A language code given at an entry that reads no text (the CLI's JSONL
 * `"language"` on a phoneme_ids line), read as --language is
 * (docs/spec/cli-flag-contract.toml [language_resolution]
 * jsonl_language_code):
 *
 * - no code (absent, null, "", or another value JSON calls false): no
 *   language id, no warning;
 * - with language_id_map: the code's id (a Portuguese code takes the id of
 *   `pt`); a code the map lacks, a combination such as `ja-en` included,
 *   throws `piper-plus: language_id: unknown-language-code`;
 * - without it: no language id (a declared lid is fed 0) and `warning`
 *   says so (no_map). No G2P reads the code, so a code no G2P knows is no
 *   error here (no_map_unknown_text_code covers text input only).
 *
 * @param {unknown} code
 * @param {object|null} config
 * @returns {{ languageId: number|undefined, warning: string|null }}
 */
export function resolveEntryLanguageCode(code, config) {
  // The training-side `if not language`: absent, null, "", 0, false and an
  // empty array or object name no language.
  if (!code || (typeof code === "object" && Object.keys(code).length === 0)) {
    return { languageId: undefined, warning: null };
  }
  const text = typeof code === "string" ? code : JSON.stringify(code);
  const map = configLanguageIdMap(config);
  if (map === null) {
    return {
      languageId: undefined,
      warning:
        `piper-plus: warning: language ${JSON.stringify(text)} was given, but the ` +
        `model has no language_id_map; no language id is used`,
    };
  }
  resolveLanguageCode(text, map);
  return { languageId: languageId(text, map), warning: null };
}
