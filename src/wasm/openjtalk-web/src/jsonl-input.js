/**
 * One phoneme_ids JSONL line of bin/piper-cli.js, read and checked before
 * anything is fed (B-2: docs/spec/onnx-io-signature.toml
 * [runtime_feed.jsonl_ids], [runtime_feed.jsonl_speaker_embedding];
 * docs/spec/inference-input-contract.toml [jsonl], [phoneme_ids.jsonl]).
 * The training-side canonical is piper_train.infer_onnx
 * (iter_jsonl_lines, parse_jsonl_id, parse_jsonl_phoneme_ids,
 * parse_jsonl_speaker_embedding); the shared cases are
 * tests/fixtures/onnx_io_kinds/invalid_input_cases.json.
 *
 * JSON.parse gives 1.0 and 1 the same number and rounds integers past 2^53,
 * so a number is judged by its source text (the reviver's context.source):
 * a JSON integer is written without a fraction or an exponent, and its
 * exact value is read with BigInt.
 *
 * Every error is an Error whose message is one line
 * `piper-plus: <field>: <code> (<details>)`; the caller adds
 * ` [JSONL line N]`. Not part of the package `exports` map.
 */

export const INT64_MIN = -(2n ** 63n);
export const INT64_MAX = 2n ** 63n - 1n;

const INTEGER_SOURCE = /^-?(?:0|[1-9]\d*)$/;

function inputError(field, code, details) {
  const err = new Error(`piper-plus: ${field}: ${code} (${details})`);
  err.code = code;
  return err;
}

/**
 * The exact value of a JSON integer as a BigInt, or null when `value` is not
 * one (a fraction or an exponent in the source, another type). Without a
 * source (a value built in JS) only a safe integer counts.
 * @param {unknown} value
 * @param {string|undefined} source
 * @returns {bigint|null}
 */
export function jsonInteger(value, source) {
  if (typeof value !== "number") {
    return null;
  }
  if (typeof source === "string") {
    return INTEGER_SOURCE.test(source) ? BigInt(source) : null;
  }
  return Number.isSafeInteger(value) ? BigInt(value) : null;
}

/** A BigInt as a number when that holds it exactly, else the BigInt. */
export function exactNumber(big) {
  return big >= BigInt(Number.MIN_SAFE_INTEGER) && big <= BigInt(Number.MAX_SAFE_INTEGER)
    ? Number(big)
    : big;
}

/** The JSON type of a value, as the error lines name it. */
export function jsonTypeName(value) {
  if (value === null) {
    return "null";
  }
  if (Array.isArray(value)) {
    return "array";
  }
  return typeof value === "object" ? "object" : typeof value;
}

/** `<type> <JSON text>`, cut to 40 characters, for an error line. */
function describe(value, source) {
  let text = typeof source === "string" ? source : JSON.stringify(value);
  if (text === undefined) {
    text = String(value);
  }
  if (text.length > 40) {
    text = `${text.slice(0, 37)}...`;
  }
  return `${jsonTypeName(value)} ${text}`;
}

/**
 * Parse one JSONL line. `sourceOf(holder, key)` gives the source text of a
 * number (or other primitive) of the line: `sourceOf(entry, "speaker_id")`,
 * `sourceOf(entry.phoneme_ids, 2)`.
 * - not JSON: `jsonl: invalid-json (<reason>)`;
 * - JSON but not an object: `jsonl: wrong-dtype (the line is <type>, expected an object)`.
 * @param {string} line
 * @returns {{ entry: object, sourceOf: (holder: object, key: string|number) => string|undefined }}
 */
export function parseJsonlLine(line) {
  const sources = new WeakMap();
  let entry;
  try {
    entry = JSON.parse(line, function reviver(key, value, context) {
      if (typeof context?.source === "string") {
        let bucket = sources.get(this);
        if (bucket === undefined) {
          bucket = new Map();
          sources.set(this, bucket);
        }
        bucket.set(key, context.source);
      }
      return value;
    });
  } catch (err) {
    throw inputError("jsonl", "invalid-json", err.message);
  }
  if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
    throw inputError(
      "jsonl",
      "wrong-dtype",
      `the line is ${jsonTypeName(entry)}, expected an object`
    );
  }
  const sourceOf = (holder, key) =>
    holder !== null && typeof holder === "object"
      ? sources.get(holder)?.get(String(key))
      : undefined;
  return { entry, sourceOf };
}

/**
 * speaker_id / language_id of a line ([runtime_feed.jsonl_ids]): a JSON
 * integer in [0, 2^63 - 1], or undefined when null / absent. A string, a
 * float (1.0 included), a boolean or another type is wrong-dtype; a
 * negative integer or one past int64 is out-of-range.
 * @returns {number|bigint|undefined}
 */
export function readJsonlId(entry, key, sourceOf) {
  const value = entry[key];
  if (value === undefined || value === null) {
    return undefined;
  }
  const source = sourceOf(entry, key);
  const big = jsonInteger(value, source);
  if (big === null) {
    throw inputError(
      key,
      "wrong-dtype",
      `got ${describe(value, source)}; expected a JSON integer >= 0`
    );
  }
  if (big < 0n) {
    throw inputError(key, "out-of-range", `got ${big}; must be >= 0`);
  }
  if (big > INT64_MAX) {
    throw inputError(key, "out-of-range", `got ${big}; must be <= ${INT64_MAX}`);
  }
  return exactNumber(big);
}

/**
 * config.json num_speakers when it is a JSON integer, else null. A config
 * read by loadConfigText() / readConfigResponse() (config-contract.js) has
 * an integer or no value (checkConfigDtypes); the other branch is for an
 * object built elsewhere.
 * @param {object|null} config
 */
export function configNumSpeakers(config) {
  const value = config?.num_speakers;
  return typeof value === "number" && Number.isInteger(value) ? value : null;
}

/**
 * A speaker id against config num_speakers (inference-input-contract.toml
 * [speaker_id]): with num_speakers > 1, an id >= num_speakers is
 * out-of-range, also when the graph declares no sid. num_speakers 1 or
 * absent sets no upper bound.
 * @param {number|bigint} id - already checked by readJsonlId
 * @param {object|null} config
 */
export function checkSpeakerIdRange(id, config) {
  const count = configNumSpeakers(config);
  if (count !== null && count > 1 && id >= count) {
    throw inputError(
      "speaker_id",
      "out-of-range",
      `got ${id}; the model has ${count} speakers, ids 0..${count - 1}`
    );
  }
  return id;
}

/**
 * How many phoneme ids the model has ([phoneme_ids.jsonl] upper_bound):
 * config num_symbols when it is a JSON integer > 0, else the largest id in
 * phoneme_id_map + 1, else null (no upper bound). A config read by
 * loadConfigText() / readConfigResponse() (config-contract.js) has an
 * integer or no num_symbols and integer ids (checkConfigDtypes); the type
 * filters are for an object built elsewhere.
 * @param {object|null} config
 * @returns {number|null}
 */
export function configNumSymbols(config) {
  if (config === null || typeof config !== "object") {
    return null;
  }
  const value = config.num_symbols;
  if (typeof value === "number" && Number.isInteger(value) && value > 0) {
    return value;
  }
  const map = config.phoneme_id_map;
  if (map === null || typeof map !== "object" || Array.isArray(map)) {
    return null;
  }
  let max = null;
  for (const entry of Object.values(map)) {
    for (const id of Array.isArray(entry) ? entry : [entry]) {
      if (typeof id === "number" && Number.isInteger(id) && (max === null || id > max)) {
        max = id;
      }
    }
  }
  return max === null ? null : max + 1;
}

/**
 * phoneme_ids of a line ([phoneme_ids.jsonl]): an array of JSON integers.
 * - no key or null: missing;
 * - not an array, or an element that is not a JSON integer ("a", 4.5, 4.0,
 *   true, null): wrong-dtype;
 * - []: empty;
 * - an element outside int64, a negative id, or one >= `numSymbols`:
 *   out-of-range.
 * @param {object} entry
 * @param {Function} sourceOf
 * @param {number|null} numSymbols - configNumSymbols(config)
 * @returns {Array<number|bigint>}
 */
export function readJsonlPhonemeIds(entry, sourceOf, numSymbols) {
  const value = entry.phoneme_ids;
  if (value === undefined || value === null) {
    throw inputError(
      "phoneme_ids",
      "missing",
      "the line has no phoneme_ids; expected an array of JSON integers"
    );
  }
  if (!Array.isArray(value)) {
    throw inputError(
      "phoneme_ids",
      "wrong-dtype",
      `got ${describe(value, sourceOf(entry, "phoneme_ids"))}; expected an array of JSON integers`
    );
  }
  if (value.length === 0) {
    throw inputError("phoneme_ids", "empty", "the line has no phoneme ids; expected at least one");
  }
  const ids = value.map((element, index) => {
    const source = sourceOf(value, index);
    const big = jsonInteger(element, source);
    if (big === null) {
      throw inputError(
        "phoneme_ids",
        "wrong-dtype",
        `element ${index} is ${describe(element, source)}; expected a JSON integer`
      );
    }
    if (big < INT64_MIN || big > INT64_MAX) {
      throw inputError(
        "phoneme_ids",
        "out-of-range",
        `element ${index} is ${big}; must be within int64`
      );
    }
    return big;
  });
  ids.forEach((big, index) => {
    if (big < 0n) {
      throw inputError("phoneme_ids", "out-of-range", `element ${index} is ${big}; must be >= 0`);
    }
    if (numSymbols !== null && big >= BigInt(numSymbols)) {
      throw inputError(
        "phoneme_ids",
        "out-of-range",
        `element ${index} is ${big}; the model has ${numSymbols} symbols, ids 0..${numSymbols - 1}`
      );
    }
  });
  return ids.map(exactNumber);
}

/**
 * speaker_embedding of a line ([runtime_feed.jsonl_speaker_embedding]):
 * undefined when null / absent, else a flat array of finite JSON numbers
 * (not bool). A value that is not an array, an element that is not a number
 * ("0.5", true, null, a nested array) and a number that is not finite as
 * float32 (1e400) are wrong-dtype. Checked on every model; the width is the
 * caller's (createSpeakerFeeds), so [] passes here and is wrong-dim there.
 * @returns {Float32Array|undefined}
 */
export function readJsonlSpeakerEmbedding(entry, sourceOf) {
  const value = entry.speaker_embedding;
  if (value === undefined || value === null) {
    return undefined;
  }
  if (!Array.isArray(value)) {
    throw inputError(
      "speaker_embedding",
      "wrong-dtype",
      `got ${describe(value, sourceOf(entry, "speaker_embedding"))}; expected a flat array of finite numbers`
    );
  }
  value.forEach((element, index) => {
    const source = sourceOf(value, index);
    if (typeof element !== "number") {
      throw inputError(
        "speaker_embedding",
        "wrong-dtype",
        `element ${index} is ${describe(element, source)}; expected a finite number`
      );
    }
    if (!Number.isFinite(Math.fround(element))) {
      throw inputError(
        "speaker_embedding",
        "wrong-dtype",
        `element ${index} is ${source ?? element}; not finite as float32`
      );
    }
  });
  return Float32Array.from(value);
}

/**
 * The lines of stdin ([jsonl]): `{ lineNo, text }` for each non-blank line,
 * lineNo the physical line counted from 1 with blank lines included. Lines
 * end at "\n" (a trailing "\r" is trimmed with the other white space).
 * Bytes that are not UTF-8 are `jsonl: invalid-utf8 (<reason>)` with the
 * line's number in `err.lineNo`.
 * @param {Uint8Array} bytes
 * @returns {Array<{ lineNo: number, text: string }>}
 */
export function splitJsonlLines(bytes) {
  const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  const lines = [];
  let start = 0;
  let lineNo = 0;
  while (start < bytes.length) {
    let end = bytes.indexOf(0x0a, start);
    if (end === -1) {
      end = bytes.length;
    }
    lineNo += 1;
    let text;
    try {
      text = decoder.decode(bytes.subarray(start, end));
    } catch (err) {
      const error = inputError("jsonl", "invalid-utf8", err.message);
      error.lineNo = lineNo;
      throw error;
    }
    text = text.trim();
    if (text) {
      lines.push({ lineNo, text });
    }
    start = end + 1;
  }
  return lines;
}
