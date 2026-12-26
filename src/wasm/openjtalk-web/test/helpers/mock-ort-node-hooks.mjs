/**
 * `node --import ./test/helpers/mock-ort-node-hooks.mjs bin/piper-cli.js ...`
 * replaces onnxruntime-node with mock-ort-node.mjs, so a test can run the
 * real CLI and read back the feeds it built (test-config-interpretation.js).
 */
import { registerHooks } from "node:module";

const MOCK_URL = new URL("./mock-ort-node.mjs", import.meta.url).href;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "onnxruntime-node") {
      return { url: MOCK_URL, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});
