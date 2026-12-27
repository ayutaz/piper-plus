/**
 * Feeds follow the loaded ONNX graph (docs/spec/onnx-io-signature.toml
 * [runtime_feed]): an input is fed if and only if the graph declares it,
 * with the declared dtype and width, and outputs are read by name.
 */
import { resolveSpeakerEmbeddingDim, speakerEmbeddingError } from "./config-contract.js";

/** The largest id an int64 sid / lid tensor holds. */
const INT64_MAX = 2n ** 63n - 1n;

/** Message prefix when the audio output is not float32 ([runtime_feed] audio_dtype_error). */
export const OUTPUT_DTYPE_ERROR = "piper-plus: output: wrong-dtype";

/** Message prefix when the graph has no output named "output" ([runtime_feed] audio_missing_error). */
export const OUTPUT_MISSING_ERROR = "piper-plus: output: missing";

/**
 * Warning prefix when the durations output is not float32: the durations are
 * treated as absent ([runtime_feed] durations_dtype_warning).
 */
export const DURATIONS_DTYPE_WARNING = "piper-plus: durations: wrong-dtype";

/**
 * Speaker feeds follow the loaded ONNX graph, including legacy exports.
 *
 * The width of `speaker_embedding` is resolved here, when the voice is
 * loaded (docs/spec/inference-input-contract.toml, Issue #1082): the graph's
 * static width, checked against config.json's optional
 * `speaker_embedding_dim`; a dynamic width takes the config value, and with
 * neither the load fails with `piper-plus: speaker_embedding: dim-unknown`.
 *
 * @param {object} session - ORT session (inputNames / inputMetadata).
 * @param {object|null} [config] - config.json contents.
 * @returns {{embedding: {shape: Array, dim: number}|null, mask: {shape: Array}|null}}
 */
export function readSpeakerInputContract(session, config = null) {
  const names = new Set(session.inputNames || []);
  const read = (name, type, ranks) => {
    if (!names.has(name)) {
      return null;
    }
    if (!Array.isArray(session.inputMetadata)) {
      throw new Error(
        "ONNX inputMetadata is required for speaker inputs; use onnxruntime-web / onnxruntime-node >=1.22.0."
      );
    }
    const meta = session.inputMetadata.find((m) => m.name === name);
    if (!meta) {
      throw new Error(`${name}: missing ONNX input metadata.`);
    }
    if (
      meta.isTensor === false ||
      meta.type !== type ||
      !Array.isArray(meta.shape) ||
      !ranks.includes(meta.shape.length)
    ) {
      throw new Error(`${name}: expected ${type} tensor of rank ${ranks.join(" or ")}.`);
    }
    const batch = meta.shape[0];
    if (batch !== 1 && typeof batch !== "string") {
      throw new Error(`${name}: only batch size 1 is supported; declared ${batch}.`);
    }
    return { shape: [...meta.shape] };
  };
  const embedding = read("speaker_embedding", "float32", [2]);
  if (embedding) {
    embedding.dim = resolveSpeakerEmbeddingDim(embedding.shape[1], config, { hasInput: true });
  }
  const mask = read("speaker_embedding_mask", "int64", [1, 2]);
  if (mask && mask.shape.length === 2 && mask.shape[1] !== 1) {
    throw new Error("speaker_embedding_mask: expected shape [batch, 1].");
  }
  return { embedding, mask };
}

/**
 * Refuse a caller embedding that is not a Float32Array, or that holds a
 * value that is not finite (NaN, an infinity), with
 * `piper-plus: speaker_embedding: wrong-dtype` (a TypeError;
 * docs/spec/inference-input-contract.toml [speaker_embedding.api]).
 * undefined / null pass unless `required` is set.
 */
export function checkSpeakerEmbeddingType(speakerEmbedding, required = false) {
  if (!required && (speakerEmbedding === undefined || speakerEmbedding === null)) {
    return;
  }
  if (!(speakerEmbedding instanceof Float32Array)) {
    throw speakerEmbeddingTypeError("speaker_embedding must be a Float32Array");
  }
  const index = speakerEmbedding.findIndex((v) => !Number.isFinite(v));
  if (index !== -1) {
    throw speakerEmbeddingTypeError(
      `element ${index} is ${speakerEmbedding[index]}; expected finite numbers`
    );
  }
}

function speakerEmbeddingTypeError(detail) {
  const error = new TypeError(`piper-plus: speaker_embedding: wrong-dtype (${detail})`);
  error.code = "wrong-dtype";
  return error;
}

/**
 * The speaker_embedding / speaker_embedding_mask feeds the graph declares.
 * A caller embedding is checked for type first (checkSpeakerEmbeddingType,
 * whether or not the graph takes one), then against the width resolved at
 * load (`wrong-dim`). A graph without speaker_embedding gets no embedding
 * and that is not an error ([speaker_embedding.api] undeclared_input; the
 * caller may warn).
 */
export function createSpeakerFeeds(ort, contract, speakerEmbedding) {
  const { embedding, mask } = contract;
  checkSpeakerEmbeddingType(speakerEmbedding);
  const provided =
    Boolean(embedding) && speakerEmbedding !== undefined && speakerEmbedding !== null;
  const feeds = {};
  if (embedding) {
    // Resolved by readSpeakerInputContract when the voice was loaded. Checked
    // here, before the session runs, so a wrong width is never left to
    // onnxruntime's own error.
    const dim = embedding.dim;
    if (provided && speakerEmbedding.length !== dim) {
      throw speakerEmbeddingError(
        "wrong-dim",
        `expected ${dim} values, got ${speakerEmbedding.length}`
      );
    }
    feeds.speaker_embedding = new ort.Tensor(
      "float32",
      provided ? speakerEmbedding : new Float32Array(dim),
      [1, dim]
    );
  }
  if (mask) {
    feeds.speaker_embedding_mask = new ort.Tensor(
      "int64",
      new BigInt64Array([provided ? 1n : 0n]),
      mask.shape.length === 1 ? [1] : [1, 1]
    );
  }
  return feeds;
}

/**
 * The id inputs (`sid`, `lid`) the graph declares, with their declared rank.
 * Legacy upstream exports declare `sid` as [1]; piper-plus exports as
 * [batch]. Both are fed one value, in a tensor of the declared rank.
 * Without input metadata (older ORT builds, test doubles) the rank is 1.
 */
function readIdInput(session, name) {
  if (!(session.inputNames || []).includes(name)) {
    return null;
  }
  const meta = Array.isArray(session.inputMetadata)
    ? session.inputMetadata.find((m) => m.name === name)
    : undefined;
  if (meta && meta.isTensor !== false && meta.type !== undefined && meta.type !== "int64") {
    throw new Error(`${name}: expected int64 tensor, the model declares ${meta.type}.`);
  }
  const rank = meta && Array.isArray(meta.shape) && meta.shape.length > 0 ? meta.shape.length : 1;
  return { shape: new Array(rank).fill(1) };
}

/**
 * Every graph-dependent feed of a session: speaker_embedding /
 * speaker_embedding_mask (see readSpeakerInputContract; `config` gives the
 * width of a dynamic axis), sid, lid and prosody_features.
 */
export function readInputContract(session, config = null) {
  const { embedding, mask } = readSpeakerInputContract(session, config);
  return {
    embedding,
    mask,
    sid: readIdInput(session, "sid"),
    lid: readIdInput(session, "lid"),
    prosody: (session.inputNames || []).includes("prosody_features"),
  };
}

/**
 * The `sid` / `lid` feeds: fed whenever the graph declares them, never gated
 * on config num_speakers / language_id_map or on a language being passed.
 * A missing or unknown id is 0.
 */
export function createIdFeeds(ort, contract, { speakerId, languageId } = {}) {
  const feeds = {};
  if (contract.sid) {
    feeds.sid = new ort.Tensor(
      "int64",
      new BigInt64Array([toIdValue(speakerId, "speaker_id")]),
      contract.sid.shape
    );
  }
  if (contract.lid) {
    feeds.lid = new ort.Tensor(
      "int64",
      new BigInt64Array([toIdValue(languageId, "language_id")]),
      contract.lid.shape
    );
  }
  return feeds;
}

/**
 * Check one speaker / language id (docs/spec/onnx-io-signature.toml
 * [runtime_feed.jsonl_ids], inference-input-contract.toml [speaker_id] /
 * [language_id]): undefined / null is "not given" (null is returned); an
 * integer >= 0 is the id; a negative integer, or one the int64 tensor cannot
 * hold, is `out-of-range`; anything else (a string such as "1", a
 * non-integer number, a boolean) is `wrong-dtype`. A BigInt in
 * [0, 2^63 - 1] is an id too (bin/piper-cli.js reads JSONL ids exactly).
 * @param {unknown} value
 * @param {"speaker_id"|"language_id"} name
 * @returns {number|bigint|null}
 */
export function checkIdValue(value, name) {
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value === "bigint") {
    if (value < 0n || value > INT64_MAX) {
      throw new RangeError(
        `piper-plus: ${name}: out-of-range (got ${value}; expected an integer in [0, ${INT64_MAX}])`
      );
    }
    return value;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(
      `piper-plus: ${name}: wrong-dtype (got ${describeValue(value)}; expected an integer >= 0)`
    );
  }
  if (value < 0) {
    throw new RangeError(`piper-plus: ${name}: out-of-range (got ${value}; must be >= 0)`);
  }
  if (!Number.isSafeInteger(value)) {
    // A number past 2^53 is no longer the id the caller wrote; a BigInt is.
    throw new RangeError(
      `piper-plus: ${name}: out-of-range (got ${value}; a number cannot hold an id past ` +
        `${Number.MAX_SAFE_INTEGER} exactly, pass a BigInt)`
    );
  }
  return value;
}

function describeValue(value) {
  if (typeof value === "string") {
    return JSON.stringify(value);
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return Array.isArray(value) ? "an array" : `a ${typeof value}`;
}

/** The int64 value fed for an id: the checked id, or 0 when not given. */
function toIdValue(value, name) {
  const id = checkIdValue(value, name);
  return id === null ? 0n : BigInt(id);
}

function tensorDtype(tensor) {
  if (typeof tensor.type === "string") {
    return tensor.type;
  }
  // Test doubles may hand back a bare { data }; ORT tensors always carry type.
  return tensor.data instanceof Float32Array ? "float32" : typeof tensor.data;
}

/**
 * Read the run results by name ([runtime_feed] read_outputs_by_name):
 * `output` is the audio and must be float32 (`piper-plus: output: missing` /
 * `piper-plus: output: wrong-dtype` otherwise; no other output is read as
 * the audio). `durations` is optional: when it is not float32 it is treated
 * as absent and `durationsWarning` carries the
 * `piper-plus: durations: wrong-dtype` message for the caller to log.
 * @returns {{ audio: Float32Array, durations: Float32Array|null, durationsWarning: string|null }}
 */
export function readSynthesisOutputs(results) {
  const output = results.output;
  if (!output) {
    throw new Error(
      `${OUTPUT_MISSING_ERROR} (the model returned ${Object.keys(results).join(", ") || "nothing"}; expected "output")`
    );
  }
  const audioDtype = tensorDtype(output);
  if (audioDtype !== "float32") {
    // Reinterpreting float16 bits (Uint16Array / Float16Array) as float32
    // would give noise instead of an error.
    throw new Error(`${OUTPUT_DTYPE_ERROR} (output is ${audioDtype}; expected float32)`);
  }
  // A copy, as before: the caller trims and keeps the samples.
  const audio = new Float32Array(output.data);
  const raw = results.durations;
  if (!raw) {
    return { audio, durations: null, durationsWarning: null };
  }
  const durationsDtype = tensorDtype(raw);
  if (durationsDtype !== "float32") {
    return {
      audio,
      durations: null,
      durationsWarning: `${DURATIONS_DTYPE_WARNING} (durations is ${durationsDtype}; expected float32; no phoneme timing)`,
    };
  }
  return { audio, durations: new Float32Array(raw.data), durationsWarning: null };
}
