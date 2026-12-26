/**
 * Feeds follow the loaded ONNX graph (docs/spec/onnx-io-signature.toml
 * [runtime_feed]): an input is fed if and only if the graph declares it,
 * with the declared dtype and width, and outputs are read by name.
 */

/** speaker_embedding width when the graph leaves the axis symbolic. */
export const DEFAULT_SPEAKER_EMBEDDING_DIM = 192;

/** Message prefix when an output is not float32 ([runtime_feed] audio_dtype_error). */
export const OUTPUT_DTYPE_ERROR = "piper-plus: output: wrong-dtype";

/** Speaker feeds follow the loaded ONNX graph, including legacy exports. */
export function readSpeakerInputContract(session) {
  const names = new Set(session.inputNames || []);
  const read = (name, type, ranks) => {
    if (!names.has(name)) {
      return null;
    }
    if (!Array.isArray(session.inputMetadata)) {
      throw new Error(
        "ONNX inputMetadata is required for speaker inputs; use onnxruntime-web >=1.22.0."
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

export function createSpeakerFeeds(ort, contract, speakerEmbedding) {
  const provided = speakerEmbedding !== undefined && speakerEmbedding !== null;
  const { embedding, mask } = contract;
  if (provided && !(speakerEmbedding instanceof Float32Array)) {
    throw new TypeError("speaker_embedding must be a Float32Array.");
  }
  if (provided && !embedding) {
    throw new Error("speaker_embedding is not an input of the loaded model.");
  }
  const feeds = {};
  if (embedding) {
    const declared = embedding.shape[1];
    const dynamic = typeof declared === "string";
    // A symbolic width takes the caller's embedding as is, and the zero
    // fallback is DEFAULT_SPEAKER_EMBEDDING_DIM wide.
    const dim = dynamic
      ? provided
        ? speakerEmbedding.length
        : DEFAULT_SPEAKER_EMBEDDING_DIM
      : declared;
    if (provided && (speakerEmbedding.length === 0 || speakerEmbedding.length !== dim)) {
      throw new Error(`speaker_embedding: expected ${dim} values, got ${speakerEmbedding.length}.`);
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
  const toId = (value, name) => {
    if (value === undefined || value === null) {
      return 0n;
    }
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new RangeError(`${name}: expected a non-negative integer, got ${value}.`);
    }
    return BigInt(value);
  };
  if (contract.sid) {
    feeds.sid = new ort.Tensor(
      "int64",
      new BigInt64Array([toId(speakerId, "sid")]),
      contract.sid.shape
    );
  }
  if (contract.lid) {
    feeds.lid = new ort.Tensor(
      "int64",
      new BigInt64Array([toId(languageId, "lid")]),
      contract.lid.shape
    );
  }
  return feeds;
}

function tensorDtype(tensor) {
  if (typeof tensor.type === "string") {
    return tensor.type;
  }
  // Test doubles may hand back a bare { data }; ORT tensors always carry type.
  return tensor.data instanceof Float32Array ? "float32" : typeof tensor.data;
}

function readFloat32Output(results, name) {
  const tensor = results[name];
  if (!tensor) {
    return null;
  }
  const dtype = tensorDtype(tensor);
  if (dtype !== "float32") {
    // Reinterpreting float16 bits (Uint16Array / Float16Array) as float32
    // would give noise instead of an error.
    throw new Error(`${OUTPUT_DTYPE_ERROR} (${name} is ${dtype}; expected float32)`);
  }
  // A copy, as before: the caller trims and keeps the samples.
  return new Float32Array(tensor.data);
}

/**
 * Read the run results by name: `output` (required) and `durations`
 * (optional). Both must be float32.
 * @returns {{ audio: Float32Array, durations: Float32Array|null }}
 */
export function readSynthesisOutputs(results) {
  const audio = readFloat32Output(results, "output");
  if (!audio) {
    throw new Error(
      `piper-plus: output: missing (the model returned ${Object.keys(results).join(", ") || "nothing"}; expected "output")`
    );
  }
  return { audio, durations: readFloat32Output(results, "durations") };
}
