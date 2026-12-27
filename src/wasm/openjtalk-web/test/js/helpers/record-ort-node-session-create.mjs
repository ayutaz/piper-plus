/**
 * Preload for bin/piper-cli.js tests (`node --import <this file> bin/piper-cli.js ...`):
 * wraps onnxruntime-node's InferenceSession.create so that each call appends
 * one JSON line to the file named by PIPER_PLUS_SESSION_LOG, holding
 * `env.logLevel` at the time of the call and the session options passed
 * (`{"kind": "create", ...}`), and InferenceSession.prototype.run so that
 * each run appends the run options passed (`{"kind": "run", "options": ...}`;
 * a failed run logs through the run options' level).
 *
 * onnxruntime-node creates its ORT environment (and its logger) in the first
 * create(), from env.logLevel; the environment logs its own warnings (the
 * device discovery of some cloud VMs) before any session exists, so the CLI
 * must have set the level by then. The CLI itself runs unchanged.
 */
import { appendFileSync } from "node:fs";
import * as ortNode from "onnxruntime-node";

const logPath = process.env.PIPER_PLUS_SESSION_LOG;
if (!logPath) {
  throw new Error("record-ort-node-session-create.mjs: PIPER_PLUS_SESSION_LOG is not set");
}

const { InferenceSession } = ortNode;
const originalCreate = InferenceSession.create;
InferenceSession.create = async function recordedCreate(...args) {
  const options = args.find(
    (a, i) => i > 0 && a !== null && typeof a === "object" && !ArrayBuffer.isView(a)
  );
  appendFileSync(
    logPath,
    `${JSON.stringify({ kind: "create", envLogLevel: ortNode.env.logLevel ?? null, options: options ?? null })}\n`
  );
  return originalCreate.apply(this, args);
};

const proto = InferenceSession.prototype;
const originalRun = proto.run;
proto.run = async function recordedRun(feeds, ...rest) {
  // run(feeds, options) or run(feeds, fetches, options): the options are the
  // last plain object that is not a fetch list.
  const options = rest.filter((a) => a !== null && typeof a === "object" && !Array.isArray(a)).at(-1);
  appendFileSync(logPath, `${JSON.stringify({ kind: "run", options: options ?? null })}\n`);
  return originalRun.call(this, feeds, ...rest);
};
