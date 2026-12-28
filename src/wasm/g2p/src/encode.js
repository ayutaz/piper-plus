/**
 * Encoder — converts IPA token sequences into Piper phoneme ID arrays.
 *
 * Handles BOS/EOS/PAD insertion and optional prosody feature alignment.
 * The phoneme_id_map comes from the model's config.json.
 *
 * @module encode
 */

import { PUA_MAP } from "./pua-map.js";

// docs/spec/inference-input-contract.toml [config_file.wrong_dtype]: the
// largest phoneme id (the C# runtime reads ids as Int32).
const PHONEME_ID_MAX = 2147483647;

/**
 * The JSON type name of a value, as the wrong-dtype line says it (a whole
 * number is an integer: the map is already parsed).
 * @param {unknown} value
 * @returns {string}
 */
function jsonTypeName(value) {
  if (value === null || value === undefined) {
    return "null";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? "integer" : "number";
  }
  if (Array.isArray(value)) {
    return "array";
  }
  return typeof value;
}

/**
 * `phoneme_id_map["key"]`: the key as a JSON string, with only `"`, `\` and
 * U+0000..U+001F escaped (the keypath of the piper-plus runtimes).
 * @param {string} key
 * @returns {string}
 */
function mapKeyPath(key) {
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
  return `phoneme_id_map["${escaped}"]`;
}

/**
 * Refuse a phoneme_id_map value that is not an array of integers in
 * [0, 2^31 - 1], with the line every piper-plus runtime gives for that
 * config.json value: `piper-plus: config: wrong-dtype (<keypath> is <type>,
 * expected <type>)` or `piper-plus: config: out-of-range (<keypath> is
 * <value>, expected 0 to 2147483647)`. A string such as "12" would
 * otherwise be read as the ids of its characters, and true as 1.
 * @param {Record<string, unknown>} phonemeIdMap
 */
function checkPhonemeIdMap(phonemeIdMap) {
  for (const [key, ids] of Object.entries(phonemeIdMap)) {
    const path = mapKeyPath(key);
    if (!Array.isArray(ids)) {
      throw configError("wrong-dtype", `${path} is ${jsonTypeName(ids)}, expected array`);
    }
    ids.forEach((id, i) => {
      const type = jsonTypeName(id);
      if (type !== "integer") {
        throw configError("wrong-dtype", `${path}[${i}] is ${type}, expected integer`);
      }
      if (id < 0 || id > PHONEME_ID_MAX) {
        throw configError(
          "out-of-range",
          `${path}[${i}] is ${BigInt(id)}, expected 0 to ${PHONEME_ID_MAX}`
        );
      }
    });
  }
}

/** An Error `piper-plus: config: <code> (<detail>)` with `code` set. */
function configError(code, detail) {
  const error = new Error(`piper-plus: config: ${code} (${detail})`);
  error.code = code;
  return error;
}

/**
 * Encoder for converting phoneme tokens to integer ID sequences
 * compatible with Piper TTS ONNX models.
 */
export class Encoder {
  /**
   * @param {Record<string, number[]>} phonemeIdMap
   * @param {{ strict?: boolean }} [options]
   * @throws {Error} `piper-plus: config: wrong-dtype (...)` /
   *   `out-of-range (...)` for a value that is not an array of ids in
   *   [0, 2^31 - 1].
   */
  constructor(phonemeIdMap, options = {}) {
    if (!phonemeIdMap || typeof phonemeIdMap !== "object" || Array.isArray(phonemeIdMap)) {
      throw new Error("phonemeIdMap is required and must be an object");
    }
    checkPhonemeIdMap(phonemeIdMap);
    this._map = phonemeIdMap;
    this._strict = options.strict === true;

    // Build unified lookup Map: original keys + PUA reverse entries.
    // For each PUA_MAP entry (e.g. "ch" -> "\uE00E"), if the PUA char
    // exists in phonemeIdMap, register the multi-char source token too.
    // This eliminates the per-call mapToken() fallback in _lookupToken().
    this._lookupMap = new Map();
    for (const [key, ids] of Object.entries(phonemeIdMap)) {
      this._lookupMap.set(key, ids);
    }
    for (const [srcToken, puaChar] of Object.entries(PUA_MAP)) {
      if (!this._lookupMap.has(srcToken)) {
        const ids = phonemeIdMap[puaChar];
        if (ids) {
          this._lookupMap.set(srcToken, ids);
        }
      }
    }

    this._bos = this._resolveId("^", "BOS");
    this._eos = this._resolveId("$", "EOS");
    this._pad = this._resolveId("_", "PAD");
  }

  /**
   * Resolve a special token to its first ID value.
   * @private
   */
  _resolveId(token, label) {
    const ids = this._lookupMap.get(token);
    if (!ids || ids.length === 0) {
      throw new Error(`phonemeIdMap is missing required '${token}' (${label}) entry`);
    }
    return ids[0];
  }

  /**
   * Look up a token in the unified lookup map.
   * PUA reverse mappings are pre-indexed at construction time,
   * so no per-call mapToken() overhead.
   * @private
   * @param {string} token
   * @returns {number[]|null} Array of IDs, or null if not found
   */
  _lookupToken(token) {
    return this._lookupMap.get(token) ?? null;
  }

  /**
   * Encode a token sequence into phoneme IDs.
   *
   * The output is the layout the multilingual models were trained on
   * (`_post_process_ids` in
   * `src/python/piper_train/tools/prepare_multilingual_dataset.py`, and
   * `PiperEncoder` in the Python and Rust `piper-plus-g2p`):
   *   BOS + PAD + id0 + PAD + id1 + PAD + ... + idN + PAD + EOS
   *
   * A PAD follows every phoneme ID except an ID that is itself PAD (the pause
   * `_`), so a pause is one PAD, not two. Tokens missing from the map are
   * skipped with no PAD (or throw in strict mode) and listed once each, in
   * first-seen order, in `droppedSymbols`.
   *
   * @param {string[]} tokens - Array of IPA phoneme tokens (no BOS/EOS)
   * @returns {{ phonemeIds: number[], droppedSymbols: string[] }}
   */
  encode(tokens) {
    const { phonemeIds, droppedSymbols } = this._encode(tokens, null);
    return { phonemeIds, droppedSymbols };
  }

  /**
   * Encode a token sequence into phoneme IDs with aligned prosody features.
   *
   * The IDs are those of `encode()`. Each phoneme ID is assigned prosody
   * values [a1, a2, a3]. The returned prosodyFlat is a flat array:
   * [a1,a2,a3, a1,a2,a3, ...] with length = phonemeIds.length * 3.
   *
   * - BOS/EOS/PAD positions get [0, 0, 0].
   * - Each token's IDs all get the same prosody from the corresponding
   *   entry in the prosody array.
   *
   * @param {string[]} tokens - Array of IPA phoneme tokens (no BOS/EOS)
   * @param {Array<{a1: number, a2: number, a3: number}|null>|null} prosody
   *   Per-token prosody info. Must have same length as tokens, or be null.
   *   Null entries or a null array result in [0,0,0] for all positions.
   * @returns {{ phonemeIds: number[], prosodyFlat: number[]|null, droppedSymbols: string[] }}
   */
  encodeWithProsody(tokens, prosody) {
    if (!prosody) {
      const result = this.encode(tokens);
      return { ...result, prosodyFlat: null };
    }

    if (prosody.length !== tokens.length) {
      throw new Error(
        `prosody length (${prosody.length}) must match tokens length (${tokens.length})`
      );
    }

    return this._encode(tokens, prosody);
  }

  /**
   * The training layout: BOS, PAD, (id, PAD)..., EOS, with no PAD after an
   * ID that is itself PAD. `prosodyFlat` is filled only when `prosody` is
   * given.
   * @private
   */
  _encode(tokens, prosody) {
    const ids = [this._bos, this._pad];
    const flat = prosody ? [0, 0, 0, 0, 0, 0] : null;
    const dropped = new Set();

    for (let i = 0; i < tokens.length; i++) {
      const tokenIds = this._lookupToken(tokens[i]);
      if (!tokenIds) {
        if (this._strict) {
          throw new Error(`Unknown phoneme symbol "${tokens[i]}" not in phonemeIdMap`);
        }
        dropped.add(tokens[i]);
        continue;
      }
      const p = prosody ? prosody[i] : null;
      for (const id of tokenIds) {
        ids.push(id);
        flat?.push(p ? p.a1 : 0, p ? p.a2 : 0, p ? p.a3 : 0);
        if (id !== this._pad) {
          ids.push(this._pad);
          flat?.push(0, 0, 0);
        }
      }
    }

    ids.push(this._eos);
    flat?.push(0, 0, 0);

    return { phonemeIds: ids, prosodyFlat: flat, droppedSymbols: [...dropped] };
  }
}
