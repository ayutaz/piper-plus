/**
 * Preload for bin/piper-cli.js tests (`node --import <this file> bin/piper-cli.js ...`):
 * wraps onnxruntime-node's InferenceSession.create so that each call appends
 * one JSON line to the file named by PIPER_PLUS_SESSION_LOG, holding
 * `env.logLevel` at the time of the call and the session options passed.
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
    `${JSON.stringify({ envLogLevel: ortNode.env.logLevel ?? null, options: options ?? null })}\n`
  );
  return originalCreate.apply(this, args);
};
