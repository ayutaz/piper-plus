/**
 * `prosody_features` in phoneme_ids JSONL input (Issue #1086).
 *
 * Contract: docs/spec/inference-input-contract.toml [prosody_features.jsonl]
 * and [prosody_features.error_codes]. Each element of the field is one of
 *
 *   {"a1": -2, "a2": 1, "a3": 5}   object form, unknown keys are ignored
 *   [-2, 1, 5]                     array form, exactly 3 integers
 *   null                           the same as [0, 0, 0]
 *
 * and the forms may be mixed within one line. A missing field or `null`
 * means "no prosody" (the caller feeds zeros when the model declares the
 * input). The element count must equal the phoneme_ids count; the caller
 * validates before short-text padding, which then inserts zero rows.
 *
 * Used by bin/piper-cli.js. Not part of the package `exports` map.
 */

import { INT64_MAX, INT64_MIN, exactNumber, jsonInteger } from "./jsonl-input.js";

export const PROSODY_ERROR_PREFIX = "piper-plus: prosody_features: ";

const OBJECT_KEYS = ["a1", "a2", "a3"];
const FEATURE_DIM = OBJECT_KEYS.length;

/**
 * Build an Error whose message starts with PROSODY_ERROR_PREFIX and carries
 * the contract error code, also exposed as `err.code`.
 * @param {string} code
 * @param {string} detail
 * @returns {Error & {code: string}}
 */
function prosodyError(code, detail) {
  const err = new Error(`${PROSODY_ERROR_PREFIX}${code} (${detail})`);
  err.code = code;
  return err;
}

/**
 * A value of an element as a number (a BigInt past 2^53): a JSON integer
 * within int64 (the prosody_features tensor is int64). With the source text
 * of the JSONL line (`source`), 3.0 is not an integer and an integer past
 * 2^53 keeps its exact value; without it (a value built in JS) only a safe
 * integer passes, so nothing is silently rounded.
 */
function decodeValue(value, source, index) {
  const big = jsonInteger(value, source);
  if (big === null) {
    throw prosodyError(
      "invalid-element",
      `element ${index} has the non-integer value ${source ?? JSON.stringify(value)}`
    );
  }
  if (big < INT64_MIN || big > INT64_MAX) {
    throw prosodyError(
      "out-of-range",
      `element ${index} has the value ${big}; must be within int64`
    );
  }
  return exactNumber(big);
}

function decodeElement(element, index, sourceOf) {
  if (element === null) {
    return [0, 0, 0];
  }
  let row;
  let keys;
  if (Array.isArray(element)) {
    if (element.length !== FEATURE_DIM) {
      throw prosodyError(
        "wrong-shape-feature-dim",
        `element ${index} has ${element.length} items, expected ${FEATURE_DIM}`
      );
    }
    row = element;
    keys = [0, 1, 2];
  } else if (typeof element === "object") {
    const missing = OBJECT_KEYS.filter((k) => !Object.hasOwn(element, k));
    if (missing.length > 0) {
      throw prosodyError("invalid-element", `element ${index} lacks ${missing.join(", ")}`);
    }
    row = OBJECT_KEYS.map((k) => element[k]);
    keys = OBJECT_KEYS;
  } else {
    throw prosodyError(
      "invalid-element",
      `element ${index} is ${JSON.stringify(element)}, expected an object, [a1, a2, a3] or null`
    );
  }
  return row.map((value, i) => decodeValue(value, sourceOf?.(element, keys[i]), index));
}

/**
 * Decode and validate the `prosody_features` field of one JSONL line.
 *
 * @param {unknown} field - `entry.prosody_features` (undefined when absent)
 * @param {number} numPhonemeIds - `entry.phoneme_ids.length`
 * @param {Function} [sourceOf] - the source text of a number of the line
 *   (parseJsonlLine in jsonl-input.js); without it only safe integers pass
 * @returns {number[][] | null} one [a1, a2, a3] row per phoneme id, or null
 *   when the line carries no prosody
 * @throws {Error & {code: string}} with code not-a-list,
 *   wrong-shape-time-dim, wrong-shape-feature-dim, invalid-element or
 *   out-of-range (a value outside int64)
 */
export function parseJsonlProsodyFeatures(field, numPhonemeIds, sourceOf) {
  if (field === undefined || field === null) {
    return null;
  }
  if (!Array.isArray(field)) {
    throw prosodyError("not-a-list", `expected an array or null, got ${typeof field}`);
  }
  // The count first, as the training-side parse_jsonl_prosody_features.
  if (field.length !== numPhonemeIds) {
    throw prosodyError(
      "wrong-shape-time-dim",
      `${field.length} elements for ${numPhonemeIds} phoneme_ids`
    );
  }
  return field.map((element, index) => decodeElement(element, index, sourceOf));
}

/**
 * Flatten prosody rows into the int64 data of a [1, length, 3] tensor.
 * `null` rows (no prosody) give zeros.
 *
 * @param {number[][] | null} rows
 * @param {number} length - phoneme id count after padding
 * @returns {BigInt64Array}
 */
export function prosodyFeedData(rows, length) {
  const data = new BigInt64Array(length * FEATURE_DIM);
  if (rows === null || rows === undefined) {
    return data;
  }
  if (rows.length !== length) {
    throw prosodyError("wrong-shape-time-dim", `${rows.length} rows for ${length} phoneme_ids`);
  }
  for (let i = 0; i < length; i++) {
    for (let j = 0; j < FEATURE_DIM; j++) {
      data[i * FEATURE_DIM + j] = BigInt(rows[i][j]);
    }
  }
  return data;
}
