/**
 * Feeds follow the loaded ONNX graph (docs/spec/onnx-io-signature.toml
 * [runtime_feed]): an input is fed if and only if the graph declares it,
 * with the declared dtype and width, and outputs are read by name.
 */

/** speaker_embedding width when the graph leaves the axis symbolic. */
export const DEFAULT_SPEAKER_EMBEDDING_DIM = 192;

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
 * Message prefix when a caller embedding is not as wide as the graph input
 * (192 when the axis is symbolic): docs/spec/onnx-io-signature.toml
 * [runtime_feed] speaker_embedding_width_error.
 */
export const SPEAKER_EMBEDDING_WRONG_DIM = "piper-plus: speaker_embedding: wrong-dim";

/** Speaker feeds follow the loaded ONNX graph, including legacy exports. */
export function readSpeakerInputContract(session) {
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
    const dim = embedding.shape[1];
    if (typeof dim !== "string" && (!Number.isSafeInteger(dim) || dim <= 0)) {
      throw new Error(`speaker_embedding: invalid declared dimension ${dim}.`);
    }
  }
  const mask = read("speaker_embedding_mask", "int64", [1, 2]);
  if (mask && mask.shape.length === 2 && mask.shape[1] !== 1) {
    throw new Error("speaker_embedding_mask: expected shape [batch, 1].");
  }
  return { embedding, mask };
}

/**
 * The width a speaker_embedding feed must have: the graph's declared width,
 * or DEFAULT_SPEAKER_EMBEDDING_DIM when the axis is symbolic. null when the
 * graph does not declare speaker_embedding.
 */
export function speakerEmbeddingWidth(contract) {
  if (!contract?.embedding) {
    return null;
  }
  const declared = contract.embedding.shape[1];
  return typeof declared === "string" ? DEFAULT_SPEAKER_EMBEDDING_DIM : declared;
}

export function createSpeakerFeeds(ort, contract, speakerEmbedding) {
  const provided = speakerEmbedding !== undefined && speakerEmbedding !== null;
  const { embedding, mask } = contract;
  if (provided && !(speakerEmbedding instanceof Float32Array)) {
    throw new TypeError(
      "piper-plus: speaker_embedding: wrong-dtype (speaker_embedding must be a Float32Array)"
    );
  }
  if (provided && !embedding) {
    throw new Error("speaker_embedding is not an input of the loaded model.");
  }
  const feeds = {};
  if (embedding) {
    const dim = speakerEmbeddingWidth(contract);
    // Checked here, before the session runs, so a wrong width is never left
    // to onnxruntime's own error. A symbolic axis takes 192 values, as the
    // zero fallback does.
    if (provided && speakerEmbedding.length !== dim) {
      throw new RangeError(
        `${SPEAKER_EMBEDDING_WRONG_DIM} (expected ${dim} values, got ${speakerEmbedding.length})`
      );
    }
    if (provided && !speakerEmbedding.every(Number.isFinite)) {
      throw new Error("speaker_embedding must contain only finite values.");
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
 * speaker_embedding_mask (see readSpeakerInputContract), sid, lid and
 * prosody_features.
 */
export function readInputContract(session) {
  const { embedding, mask } = readSpeakerInputContract(session);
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
 * integer >= 0 is the id; a negative integer is `out-of-range`; anything
 * else (a string such as "1", a non-integer number, a boolean) is
 * `wrong-dtype`.
 * @param {unknown} value
 * @param {"speaker_id"|"language_id"} name
 * @returns {number|null}
 */
export function checkIdValue(value, name) {
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(
      `piper-plus: ${name}: wrong-dtype (got ${describeValue(value)}; expected an integer >= 0)`
    );
  }
  if (value < 0 || !Number.isSafeInteger(value)) {
    throw new RangeError(
      `piper-plus: ${name}: out-of-range (got ${value}; expected an integer >= 0)`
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
