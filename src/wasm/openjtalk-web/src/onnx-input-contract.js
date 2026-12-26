import { resolveSpeakerEmbeddingDim, speakerEmbeddingError } from "./config-contract.js";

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
    embedding.dim = resolveSpeakerEmbeddingDim(embedding.shape[1], config, { hasInput: true });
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
    // Resolved by readSpeakerInputContract when the voice was loaded.
    const dim = embedding.dim;
    if (provided && speakerEmbedding.length !== dim) {
      throw speakerEmbeddingError(
        "wrong-dim",
        `expected ${dim} values, got ${speakerEmbedding.length}`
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
