/**
 * Preload for bin/piper-cli.js tests (`node --import <this file> bin/piper-cli.js ...`):
 * opening /dev/stdout, /dev/fd/1, /proc/self/fd/1 (and the fd 2 paths) fails
 * with ENXIO, as it does on Linux when the stream is a Unix socket (Node's
 * spawn stdio 'pipe'). macOS opens them by duplicating the descriptor, so
 * the Linux failure cannot be reproduced there without this.
 *
 * fs.openSync / fs.writeFileSync / fs.createWriteStream / fs.promises.open
 * are replaced, and syncBuiltinESMExports() makes `import { ... } from
 * "node:fs"` in the CLI see the replacements.
 */
import fs from "node:fs";
import { syncBuiltinESMExports } from "node:module";

const DEVICE_PATHS = new Set([
  "/dev/stdout",
  "/dev/fd/1",
  "/proc/self/fd/1",
  "/dev/stderr",
  "/dev/fd/2",
  "/proc/self/fd/2",
]);

function refuse(target, syscall) {
  if (typeof target === "string" && DEVICE_PATHS.has(target)) {
    const err = new Error(`ENXIO: no such device or address, ${syscall} '${target}'`);
    err.code = "ENXIO";
    err.errno = -6;
    err.syscall = syscall;
    err.path = target;
    throw err;
  }
}

const { openSync, writeFileSync, createWriteStream } = fs;
const promisesOpen = fs.promises.open;
fs.openSync = function enxioOpenSync(target, ...rest) {
  refuse(target, "open");
  return openSync.call(this, target, ...rest);
};
fs.writeFileSync = function enxioWriteFileSync(target, ...rest) {
  refuse(target, "open");
  return writeFileSync.call(this, target, ...rest);
};
fs.createWriteStream = function enxioCreateWriteStream(target, ...rest) {
  refuse(target, "open");
  return createWriteStream.call(this, target, ...rest);
};
fs.promises.open = async function enxioOpen(target, ...rest) {
  refuse(target, "open");
  return promisesOpen.call(this, target, ...rest);
};
syncBuiltinESMExports();
