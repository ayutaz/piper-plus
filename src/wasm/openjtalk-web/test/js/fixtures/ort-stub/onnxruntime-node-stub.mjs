// Stand-in for onnxruntime-node (see register.mjs). The session returns the
// float32 samples in PIPER_PLUS_STUB_AUDIO (a JSON array) as its `output`
// tensor. It has a `durations` output only when PIPER_PLUS_STUB_DURATIONS (a
// JSON array of frame counts) is set; without it the CLI does not trim an
// unpadded input and converts the samples unchanged.
export class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

// onnxruntime-node exports onnxruntime-common's env; the CLI sets
// env.logLevel before its first session.
export const env = { logLevel: "warning" };

export const InferenceSession = {
  async create() {
    const samples = Float32Array.from(JSON.parse(process.env.PIPER_PLUS_STUB_AUDIO ?? "[]"));
    const durationsJson = process.env.PIPER_PLUS_STUB_DURATIONS;
    const durations = durationsJson ? Float32Array.from(JSON.parse(durationsJson)) : null;
    return {
      inputNames: ["input", "input_lengths", "scales"],
      outputNames: durations ? ["output", "durations"] : ["output"],
      async run() {
        const outputs = { output: new Tensor("float32", samples, [1, 1, samples.length]) };
        if (durations) {
          outputs.durations = new Tensor("float32", durations, [1, durations.length]);
        }
        return outputs;
      },
    };
  },
};
