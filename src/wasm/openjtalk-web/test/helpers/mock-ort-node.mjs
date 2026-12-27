/**
 * A stand-in for onnxruntime-node, loaded by mock-ort-node-hooks.mjs.
 *
 * - PIPER_PLUS_TEST_ORT_INPUTS: JSON array of input metadata
 *   ({name, type, shape}); the default is input / input_lengths / scales.
 * - PIPER_PLUS_TEST_ORT_FEEDS: file each run() appends one JSON line to,
 *   with the scales and the speaker feeds it was given.
 */
import { appendFileSync } from "node:fs";

export class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const DEFAULT_INPUTS = [
  { name: "input", type: "int64", shape: ["batch", "phonemes"] },
  { name: "input_lengths", type: "int64", shape: ["batch"] },
  { name: "scales", type: "float32", shape: [3] },
];

// onnxruntime-node exports onnxruntime-common's env; the CLI sets
// env.logLevel before its first session.
export const env = { logLevel: "warning" };

export const InferenceSession = {
  async create() {
    const inputs = process.env.PIPER_PLUS_TEST_ORT_INPUTS
      ? JSON.parse(process.env.PIPER_PLUS_TEST_ORT_INPUTS)
      : DEFAULT_INPUTS;
    const inputMetadata = inputs.map((m) => ({ isTensor: true, ...m }));
    return {
      inputNames: inputMetadata.map((m) => m.name),
      inputMetadata,
      outputNames: ["output"],
      async run(feeds) {
        const record = {
          input: Array.from(feeds.input.data, Number),
          scales: Array.from(feeds.scales.data),
          speakerEmbeddingDims: feeds.speaker_embedding?.dims ?? null,
          speakerEmbeddingMask: feeds.speaker_embedding_mask
            ? Array.from(feeds.speaker_embedding_mask.data, Number)
            : null,
        };
        if (process.env.PIPER_PLUS_TEST_ORT_FEEDS) {
          appendFileSync(process.env.PIPER_PLUS_TEST_ORT_FEEDS, `${JSON.stringify(record)}\n`);
        }
        return { output: new Tensor("float32", new Float32Array(64).fill(0.1), [1, 1, 64]) };
      },
      async release() {},
    };
  },
};
