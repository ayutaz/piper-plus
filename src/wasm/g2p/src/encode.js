/**
 * Encoder — converts IPA token sequences into Piper phoneme ID arrays.
 *
 * Handles BOS/EOS/PAD insertion and optional prosody feature alignment.
 * The phoneme_id_map comes from the model's config.json.
 *
 * @module encode
 */

import { PUA_MAP } from "./pua-map.js";

/**
 * Encoder for converting phoneme tokens to integer ID sequences
 * compatible with Piper TTS ONNX models.
 */
export class Encoder {
  /**
   * @param {Record<string, number[]>} phonemeIdMap
   * @param {{ strict?: boolean }} [options]
   */
  constructor(phonemeIdMap, options = {}) {
    if (!phonemeIdMap || typeof phonemeIdMap !== "object") {
      throw new Error("phonemeIdMap is required and must be an object");
    }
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
