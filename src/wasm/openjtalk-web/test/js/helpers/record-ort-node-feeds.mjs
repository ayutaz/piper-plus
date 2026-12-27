/**
 * Preload for bin/piper-cli.js tests (`node --import <this file> bin/piper-cli.js ...`):
 * wraps onnxruntime-node's InferenceSession.prototype.run so that every feed
 * the CLI passes is appended, as one JSON line per run, to the file named by
 * PIPER_PLUS_FEED_LOG. The CLI itself runs unchanged (real session, real run).
 *
 * int64 values are written as decimal strings; float values as numbers
 * (float32 widened to double, so they compare exactly with Math.fround()).
 */
import { appendFileSync } from "node:fs";
import * as ortNode from "onnxruntime-node";

const logPath = process.env.PIPER_PLUS_FEED_LOG;
if (!logPath) {
  throw new Error("record-ort-node-feeds.mjs: PIPER_PLUS_FEED_LOG is not set");
}

const proto = ortNode.InferenceSession.prototype;
const originalRun = proto.run;
proto.run = async function recordedRun(feeds, ...rest) {
  const record = {};
  for (const [name, tensor] of Object.entries(feeds)) {
    record[name] = {
      type: tensor.type,
      dims: Array.from(tensor.dims),
      data: Array.from(tensor.data, (v) => (typeof v === "bigint" ? v.toString() : v)),
    };
  }
  appendFileSync(logPath, `${JSON.stringify(record)}\n`);
  return originalRun.call(this, feeds, ...rest);
};
