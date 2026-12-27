/**
 * piper-plus Node CLI bin: how --output-file is written
 * (docs/spec/output-file-contract.toml).
 *
 * Runs every case of tests/fixtures/output_file/output_file_cases.json that
 * this CLI can run (its flags are output-file and json-input, contract
 * [cli.runtimes.npm]) through the real entry point: `node bin/piper-cli.js`
 * with the fixture's JSONL line on stdin and --json-input. The expected
 * results are read from the fixture, never from the CLI.
 *
 * fd 1 of the child is set up as the case says (schema.stdout):
 * - pipe: a real pipe. On POSIX Node's spawn stdio 'pipe' is a Unix socket
 *   pair (libuv), so a named pipe is opened at both ends instead and its
 *   write end handed to the child. On Windows stdio 'pipe' is a named pipe.
 * - socket: Node's spawn stdio 'pipe' (a socketpair on POSIX).
 * - file / append: a regular file already holding the prefix, opened
 *   write-only at its end / with O_APPEND.
 * - closed: a pipe whose read end is closed before the child starts.
 */

import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve } from "node:path";
import {
  chmodSync,
  closeSync,
  constants as fsConstants,
  copyFileSync,
  createReadStream,
  linkSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readFileSync,
  readSync,
  readlinkSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";

const __dirname = dirname(fileURLToPath(import.meta.url));
const BIN = resolve(__dirname, "../../bin/piper-cli.js");
const REPO_ROOT = resolve(__dirname, "../../../../..");
const FIXTURE = JSON.parse(
  readFileSync(join(REPO_ROOT, "tests/fixtures/output_file/output_file_cases.json"), "utf8"),
);

/** contract [cli.runtimes.npm] flags. */
const NPM_FLAGS = new Set(["output-file", "json-input"]);
const PLATFORM = process.platform === "win32" ? "windows" : "posix";
const IS_ROOT = typeof process.getuid === "function" && process.getuid() === 0;
const ERROR_RE = new RegExp(FIXTURE.error_line.regex);
const ANSI_RE = new RegExp(FIXTURE.ansi_escape_regex, "g");
const FORBIDDEN = FIXTURE.forbidden_stderr.map((p) => new RegExp(p));
const CASE_TIMEOUT_MS = 60_000;

/** The models, copied out of the repo (ORT may write a cache next to them). */
const MODEL_DIR = mkdtempSync(join(tmpdir(), "piper-cli-output-file-models-"));
process.on("exit", () => rmSync(MODEL_DIR, { recursive: true, force: true }));
const MODELS = {};
for (const [name, { model, config }] of Object.entries(FIXTURE.models)) {
  const dst = join(MODEL_DIR, name);
  mkdirSync(dst);
  copyFileSync(join(REPO_ROOT, model), join(dst, "model.onnx"));
  copyFileSync(join(REPO_ROOT, config), join(dst, "model.onnx.json"));
  MODELS[name] = {
    model: join(dst, "model.onnx"),
    config: join(dst, "model.onnx.json"),
    sampleRate: JSON.parse(readFileSync(join(REPO_ROOT, config), "utf8")).audio.sample_rate,
  };
}

function skipReason(c) {
  if (!c.platforms.includes(PLATFORM)) {return `not on ${PLATFORM}`;}
  if (c.requires.some((flag) => !NPM_FLAGS.has(flag))) {return "the npm CLI lacks a flag";}
  if (c.skip_as_root && IS_ROOT) {return "running as root";}
  return false;
}

/**
 * A case path: relative to the case root (the CLI's working directory), an
 * absolute one as written; on Windows a path starting with / is on the drive
 * of the case root, as the CLI resolves it.
 */
function casePath(root, p) {
  return resolve(root, p);
}

function mkfifo(path) {
  execFileSync("mkfifo", [path]);
}

function applySetup(root, setup) {
  for (const op of setup) {
    const path = join(root, op.path);
    switch (op.op) {
      case "file":
        writeFileSync(path, Buffer.concat([
          Buffer.from(op.content, "utf8"),
          Buffer.alloc(op.size ?? 0, "x"),
        ]));
        if (op.mode) {chmodSync(path, parseInt(op.mode, 8));}
        break;
      case "dir":
        mkdirSync(path, { recursive: true });
        if (op.mode) {chmodSync(path, parseInt(op.mode, 8));}
        break;
      case "symlink":
        symlinkSync(op.target, path);
        break;
      case "hardlink":
        linkSync(join(root, op.target), path);
        break;
      case "fifo":
        mkfifo(path);
        break;
      default:
        throw new Error(`unknown setup op ${op.op}`);
    }
  }
}

/** Read a stream to its end. */
function collect(stream) {
  return new Promise((done, fail) => {
    const chunks = [];
    stream.on("data", (d) => chunks.push(d));
    stream.on("end", () => done(Buffer.concat(chunks)));
    stream.on("error", fail);
  });
}

/**
 * Read a non-blocking pipe fd until EOF (every write end closed). A
 * net.Socket on a FIFO fd does not see the EOF on macOS, so it is polled.
 */
function drainFd(fd) {
  return new Promise((done, fail) => {
    const chunks = [];
    const buf = Buffer.alloc(65536);
    const timer = setInterval(() => {
      try {
        for (;;) {
          const n = readSync(fd, buf, 0, buf.length, null);
          if (n === 0) {
            clearInterval(timer);
            closeSync(fd);
            done(Buffer.concat(chunks));
            return;
          }
          chunks.push(Buffer.from(buf.subarray(0, n)));
        }
      } catch (err) {
        if (err.code !== "EAGAIN") {
          clearInterval(timer);
          closeSync(fd);
          fail(err);
        }
      }
    }, 5);
  });
}

/**
 * A pipe made of a named pipe: returns the write end (an fd for the child)
 * and the read end (a non-blocking fd), or null on Windows.
 */
function namedPipe(dir) {
  const fifo = join(dir, "stdout.fifo");
  mkfifo(fifo);
  const readFd = openSync(fifo, fsConstants.O_RDONLY | fsConstants.O_NONBLOCK);
  const writeFd = openSync(fifo, fsConstants.O_WRONLY);
  rmSync(fifo);
  return { readFd, writeFd };
}

/**
 * fd 1 of the child per schema.stdout. Returns the stdio entry, what to do
 * after the spawn, and a promise of what was read from it (null for
 * file / append, which are read back from the file after the exit).
 */
function stdoutFor(kind, prefix, dir) {
  const stdoutFile = join(dir, "stdout.bin");
  switch (kind) {
    case "pipe": {
      if (PLATFORM === "windows") {
        return { stdio: "pipe", fromChild: true };
      }
      const { readFd, writeFd } = namedPipe(dir);
      return { stdio: writeFd, afterSpawn: () => closeSync(writeFd), read: drainFd(readFd) };
    }
    case "socket":
      return { stdio: "pipe", fromChild: true };
    case "file": {
      const fd = openSync(stdoutFile, "w");
      writeSync(fd, Buffer.from(prefix, "utf8"));
      return { stdio: fd, afterSpawn: () => closeSync(fd), file: stdoutFile };
    }
    case "append": {
      writeFileSync(stdoutFile, prefix);
      const fd = openSync(stdoutFile, "a");
      return { stdio: fd, afterSpawn: () => closeSync(fd), file: stdoutFile };
    }
    case "closed": {
      if (PLATFORM === "windows") {
        return { stdio: "pipe", closeChildStdout: true };
      }
      const { readFd, writeFd } = namedPipe(dir);
      closeSync(readFd);
      return { stdio: writeFd, afterSpawn: () => closeSync(writeFd) };
    }
    default:
      throw new Error(`unknown stdout kind ${kind}`);
  }
}

/** Run the CLI for a case; resolves with { status, signal, stdout, stderr, fifo }. */
async function runCase(c, root, scratch) {
  const model = MODELS[c.model];
  const args = [BIN, "--model", model.model, "--config", model.config, "--json-input"];
  for (const [flag, value] of Object.entries(c.args)) {
    args.push(`--${flag}`, value);
  }
  // A FIFO is read from before the CLI starts until EOF.
  const fifoReads = [];
  for (const op of c.setup) {
    if (op.op === "fifo") {
      fifoReads.push({ path: join(root, op.path), read: collect(createReadStream(join(root, op.path))) });
    }
  }
  const out = stdoutFor(c.stdout.kind, c.stdout.prefix ?? "", scratch);
  const previousUmask = c.umask !== null ? process.umask(parseInt(c.umask, 8)) : null;
  let child;
  try {
    child = spawn(process.execPath, args, {
      cwd: root,
      env: { ...process.env, ...FIXTURE.env },
      stdio: ["pipe", out.stdio, "pipe"],
    });
  } finally {
    if (previousUmask !== null) {process.umask(previousUmask);}
  }
  out.afterSpawn?.();
  if (out.closeChildStdout) {child.stdout.destroy();}
  const stdoutRead = out.fromChild ? collect(child.stdout) : out.read ?? Promise.resolve(null);
  const stderrRead = collect(child.stderr);
  child.stdin.on("error", () => {});
  child.stdin.end(`${FIXTURE.input.jsonl}\n`);
  const timer = setTimeout(() => child.kill("SIGKILL"), CASE_TIMEOUT_MS);
  const [status, signal] = await new Promise((done) => child.on("close", (code, sig) => done([code, sig])));
  clearTimeout(timer);
  // A FIFO the CLI never opened: open its write end so that the reader ends.
  for (const f of fifoReads) {
    try {
      closeSync(openSync(f.path, fsConstants.O_WRONLY | fsConstants.O_NONBLOCK));
    } catch {
      // the reader already finished
    }
  }
  const fifo = {};
  for (const f of fifoReads) {
    fifo[f.path] = await f.read;
  }
  let stdout = await stdoutRead;
  if (out.file) {stdout = readFileSync(out.file);}
  return { status, signal, stdout, stderr: await stderrRead, fifo };
}

/** The length of a complete WAV that starts at `offset`, or throws. */
function wavLengthAt(bytes, offset, sampleRate) {
  assert.ok(bytes.length - offset >= 44, `WAV too short: ${bytes.length - offset} bytes`);
  assert.equal(bytes.toString("latin1", offset, offset + 4), "RIFF", "RIFF");
  assert.equal(bytes.toString("latin1", offset + 8, offset + 12), "WAVE", "WAVE");
  const total = bytes.readUInt32LE(offset + 4) + 8;
  assert.ok(offset + total <= bytes.length, `RIFF size ${total} beyond the ${bytes.length - offset} bytes`);
  let p = offset + 12;
  let fmt = null;
  let dataSize = null;
  while (p + 8 <= offset + total) {
    const id = bytes.toString("latin1", p, p + 4);
    const size = bytes.readUInt32LE(p + 4);
    if (id === "fmt ") {
      fmt = {
        format: bytes.readUInt16LE(p + 8),
        channels: bytes.readUInt16LE(p + 10),
        sampleRate: bytes.readUInt32LE(p + 12),
        bits: bytes.readUInt16LE(p + 22),
      };
    } else if (id === "data") {
      dataSize = size;
    }
    p += 8 + size + (size % 2);
  }
  assert.deepEqual(fmt, { format: 1, channels: 1, sampleRate, bits: 16 }, "PCM 16-bit mono");
  assert.ok(dataSize > 0, "data chunk not empty");
  return total;
}

/** Exactly one complete WAV and nothing else. */
function assertWholeWav(bytes, sampleRate, what) {
  assert.ok(bytes, `${what}: nothing read`);
  const len = wavLengthAt(bytes, 0, sampleRate);
  assert.equal(len, bytes.length, `${what}: RIFF size + 8 = ${len}, got ${bytes.length} bytes`);
}

function assertStdout(expect, stdout, prefix, sampleRate) {
  switch (expect) {
    case "any":
      return;
    case "empty":
      assert.equal(stdout?.length ?? 0, 0, "stdout is empty");
      return;
    case "wav":
      assertWholeWav(stdout, sampleRate, "stdout");
      return;
    case "prefix-then-wav": {
      const head = Buffer.from(prefix, "utf8");
      assert.ok(stdout.subarray(0, head.length).equals(head), "the prefix stays first");
      assertWholeWav(stdout.subarray(head.length), sampleRate, "stdout after the prefix");
      return;
    }
    default:
      throw new Error(`unknown stdout expectation ${expect}`);
  }
}

function stderrLines(stderr) {
  return stderr.toString("latin1").split(/\r?\n/).map((l) => l.replace(ANSI_RE, ""));
}

function assertStderr(c, stderr) {
  const lines = stderrLines(stderr);
  for (const line of lines) {
    for (const re of FORBIDDEN) {
      assert.doesNotMatch(line, re, `forbidden stderr line:\n${stderr}`);
    }
  }
  const matches = lines.map((l) => ERROR_RE.exec(l)).filter(Boolean);
  const { error } = c.expect;
  if (error === null) {
    assert.equal(matches.length, 0, `no error line, got:\n${stderr}`);
    return;
  }
  assert.equal(matches.length, 1, `exactly one error line, stderr:\n${stderr}`);
  const [, subsystem, code, inside] = matches[0];
  assert.equal(subsystem, error.subsystem, matches[0][0]);
  assert.equal(code, error.code, matches[0][0]);
  if (subsystem !== "inference") {
    const given = c.args[subsystem];
    assert.ok(
      inside === given || inside.startsWith(`${given}: `),
      `the path as given (${given}) in: ${matches[0][0]}`,
    );
  }
}

function assertStderrWav(stderr, sampleRate) {
  const at = stderr.indexOf("RIFF");
  assert.ok(at >= 0, "stderr holds a WAV");
  wavLengthAt(stderr, at, sampleRate);
}

function setupBytes(c, path) {
  const op = c.setup.find((o) => o.op === "file" && o.path === path);
  assert.ok(op, `setup of ${path}`);
  return Buffer.concat([Buffer.from(op.content, "utf8"), Buffer.alloc(op.size ?? 0, "x")]);
}

function assertFile(c, root, f, run, sampleRate) {
  const path = casePath(root, f.path);
  switch (f.expect) {
    case "wav":
      assert.ok(statSync(path).isFile(), `${f.path} is a regular file`);
      assertWholeWav(readFileSync(path), sampleRate, f.path);
      break;
    case "unchanged":
      assert.ok(readFileSync(path).equals(setupBytes(c, f.path)), `${f.path} unchanged`);
      break;
    case "absent":
      assert.throws(() => lstatSync(path), { code: "ENOENT" }, `${f.path} is absent`);
      break;
    case "directory":
      assert.ok(lstatSync(path).isDirectory(), `${f.path} is still a directory`);
      break;
    case "fifo-wav":
      assert.ok(lstatSync(path).isFIFO(), `${f.path} is still a FIFO`);
      assertWholeWav(run.fifo[path], sampleRate, `read from the FIFO ${f.path}`);
      break;
    default:
      throw new Error(`unknown file expectation ${f.expect}`);
  }
  if (f.mode && PLATFORM === "posix") {
    const mode = (statSync(path).mode & 0o777).toString(8).padStart(4, "0");
    assert.equal(mode, f.mode, `${f.path} mode`);
  }
  if (f.symlink_to) {
    assert.ok(lstatSync(path).isSymbolicLink(), `${f.path} is still a symlink`);
    assert.equal(readlinkSync(path), f.symlink_to, `${f.path} link target`);
  }
  if (f.same_file_as) {
    const a = statSync(path);
    const b = statSync(casePath(root, f.same_file_as));
    assert.equal(a.dev, b.dev, "same device");
    assert.equal(a.ino, b.ino, `${f.path} and ${f.same_file_as} are one file`);
  }
}

describe("piper-plus bin: output-file contract cases", () => {
  for (const c of FIXTURE.cases) {
    it(`${c.id} (${c.rule})`, { skip: skipReason(c), timeout: CASE_TIMEOUT_MS * 2 }, async () => {
      const root = mkdtempSync(join(tmpdir(), `piper-cli-of-${c.id}-`));
      const scratch = mkdtempSync(join(tmpdir(), `piper-cli-of-io-${c.id}-`));
      try {
        applySetup(root, c.setup);
        const run = await runCase(c, root, scratch);
        const sampleRate = MODELS[c.model].sampleRate;
        const detail = `exit ${run.status} (signal ${run.signal}), stderr:\n${run.stderr.toString("latin1")}`;
        assert.equal(run.signal, null, `killed by a signal: ${detail}`);
        assert.equal(run.status, c.expect.exit_code, detail);
        assertStderr(c, run.stderr);
        assertStdout(c.expect.stdout, run.stdout, c.stdout.prefix ?? "", sampleRate);
        if (c.expect.stderr_contains_wav) {assertStderrWav(run.stderr, sampleRate);}
        for (const f of c.expect.files) {
          assertFile(c, root, f, run, sampleRate);
        }
      } finally {
        // Make read-only directories removable.
        for (const op of c.setup) {
          if (op.op === "dir" && op.mode) {chmodSync(join(root, op.path), 0o755);}
        }
        rmSync(root, { recursive: true, force: true });
        rmSync(scratch, { recursive: true, force: true });
      }
    });
  }
});
