// Stand-in for onnxruntime-node (see register.mjs). The session returns the
// float32 samples in PIPER_PLUS_STUB_AUDIO (a JSON array) as its `output`
// tensor and has no `durations` output, so the CLI converts them unchanged.
export class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

export const InferenceSession = {
  async create() {
    const samples = Float32Array.from(JSON.parse(process.env.PIPER_PLUS_STUB_AUDIO ?? "[]"));
    return {
      inputNames: ["input", "input_lengths", "scales"],
      outputNames: ["output"],
      async run() {
        return { output: new Tensor("float32", samples, [1, 1, samples.length]) };
      },
    };
  },
};
