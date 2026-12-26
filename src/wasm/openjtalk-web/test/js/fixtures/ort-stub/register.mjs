// Loaded with `node --import` by test-int16-conversion-contract.js: resolves
// `onnxruntime-node` to ./onnxruntime-node-stub.mjs so bin/piper-cli.js runs
// its real JSONL -> WAV path without a model. module.registerHooks needs
// Node >= 22.15 (CI runs 24.x / 26.x).
import { registerHooks } from "node:module";

const STUB_URL = new URL("./onnxruntime-node-stub.mjs", import.meta.url).href;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "onnxruntime-node") {
      return { url: STUB_URL, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});
