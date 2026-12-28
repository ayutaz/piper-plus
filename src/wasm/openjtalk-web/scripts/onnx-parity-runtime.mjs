#!/usr/bin/env node
/**
 * Synthesize the ONNX compatibility cases with the npm package (#1442).
 *
 * The WASM runtime's counterpart of `scripts/onnx_parity_driver.py run`: it
 * reads `tests/fixtures/audio-corpus/parity/onnx_compat_cases.json` and
 * writes the same dump (`<out>/<case>/audio.wav`, `timing.json` for the
 * end-to-end cases, and `<out>/report.json` with schema
 * `onnx-compat-dump/1`, runtime "wasm"). `onnx_parity_driver.py
 * validate-dump` checks it and `scripts/onnx_compat_report.py` judges it.
 *
 *   node src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs \
 *     --cases tests/fixtures/audio-corpus/parity/onnx_compat_cases.json \
 *     --out /tmp/parity/wasm --commit "$GITHUB_SHA"
 *
 * Every case goes through the package's public API on ORT Web (the WASM
 * execution provider, one thread, in Node): `PiperPlus.initialize()` loads
 * the model and its config (served from the checkout by a fetch of a
 * placeholder https origin), then
 *
 *   - text (E2E): `synthesize(text, { language })`, which goes one
 *     sentence at a time as the native CLIs do (#1503), the WAV of
 *     `AudioResult.toWav()` and the JSON of `timingToJson(result.timing)`;
 *   - fixed phoneme IDs: `synthesize()` with the case's ids, prosody rows
 *     and language handed over where the G2P would return them (the
 *     instance's `_textToPhonemeIds`), so the short-text handling, the
 *     post-trim and the int16 conversion are the package's own;
 *   - streaming: `synthesizeStreaming()` the same way (one sentence, as the
 *     native `--streaming` JSONL line is one chunk), its float chunks
 *     converted to int16 one by one, as a consumer of `onChunk` does.
 *
 * with the conditions of the other runtimes' dumps (onnx_parity_driver.py
 * run_case): each case's `scales` (noise_scale = noise_w = 0, its own
 * length_scale), the fixture's sentence silence (`sentenceSilence` of
 * `synthesize()` and `synthesizeStreaming()`: trunc(seconds * sample_rate)
 * zeros after every sentence, as the native CLIs' --sentence-silence; both
 * default to 0.2 s, so it is always passed), and the fixture's PIPER_PLUS_* env
 * for each case. A case the API cannot run is `skipped` with the reason (a
 * speaker id other than 0: the synthesis API has no speaker id, see
 * docs/spec/feature-matrix.toml speaker_select; Japanese or Chinese text
 * without the Rust WASM G2P in `--wasm-g2p`); a case that throws is
 * `failed`. Either is recorded, the remaining cases still run, report.json
 * is written, and the run exits 1 (as the driver does: neither is a pass).
 *
 * Options:
 *   --cases <file>     the fixture (default: the one above)
 *   --out <dir>        the dump directory; must be empty or absent (required)
 *   --commit <sha>     recorded in report.json (default: $GITHUB_SHA, then git)
 *   --groups <a,b>     only the cases of these groups
 *   --keys <a,b>       only these case keys
 *   --wasm-g2p <dir>   the Rust WASM G2P build (piper_plus_wasm.js and
 *                      piper_plus_wasm_bg.wasm; default dist/rust-wasm of
 *                      the package, made by `npm run build:wasm:multilingual`)
 *   --timeout <sec>    per case (default 180)
 *   --help
 */

import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as ort from "onnxruntime-web";
import { PiperPlus } from "../src/index.js";
import { floatToPcm16 } from "../src/audio-result.js";
import { timingToJson } from "../src/timing.js";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const PACKAGE_DIR = resolve(SCRIPT_DIR, "..");
const REPO_ROOT = resolve(PACKAGE_DIR, "..", "..", "..");
const DEFAULT_CASES = join(REPO_ROOT, "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json");
const DUMP_SCHEMA = "onnx-compat-dump/1";
const SEED_NOTE = "noise_scale = noise_w = 0: no random draw";
const PROVIDER = "ORT Web WASM (Node host, one thread)";
const STDERR_TAIL = 2000;
// The model and config URLs PiperPlus.initialize() fetches: the path after
// the origin is the fixture's repository-relative path.
const MODEL_ORIGIN = "https://onnx-parity.invalid/";
// The text handed to synthesize() for a fixed-ID case. It is one sentence,
// no SSML, and never phonemized: the case's ids replace the G2P output.
const PLACEHOLDER_TEXT = "a";
const SPEAKER_SELECT_GAP =
  "the WASM synthesis API cannot select a speaker_id (docs/spec/feature-matrix.toml speaker_select)";

class UsageError extends Error {}

/** Skips a case: recorded as `skipped` with `reason`, never as a pass. */
class Unsupported extends Error {}

const HELP = readFileSync(fileURLToPath(import.meta.url), "utf8")
  .split("\n")
  .slice(2)
  .filter((line, i, lines) => i < lines.indexOf(" */"))
  .map((line) => line.replace(/^ \*( |$)/, ""))
  .join("\n");

export function parseArgs(argv) {
  const opts = {
    cases: DEFAULT_CASES,
    out: null,
    commit: null,
    groups: null,
    keys: null,
    wasmG2p: join(PACKAGE_DIR, "dist", "rust-wasm"),
    timeout: 180,
    help: false,
  };
  const value = (i, flag) => {
    if (i + 1 >= argv.length) {
      throw new UsageError(`${flag} needs a value`);
    }
    return argv[i + 1];
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    switch (flag) {
      case "--help":
      case "-h":
        opts.help = true;
        break;
      case "--cases":
        opts.cases = resolve(value(i, flag));
        i++;
        break;
      case "--out":
        opts.out = resolve(value(i, flag));
        i++;
        break;
      case "--commit":
        opts.commit = value(i, flag);
        i++;
        break;
      case "--groups":
        opts.groups = value(i, flag).split(",").filter(Boolean);
        i++;
        break;
      case "--keys":
        opts.keys = value(i, flag).split(",").filter(Boolean);
        i++;
        break;
      case "--wasm-g2p":
        opts.wasmG2p = resolve(value(i, flag));
        i++;
        break;
      case "--timeout": {
        const seconds = Number(value(i, flag));
        if (!(seconds > 0)) {
          throw new UsageError("--timeout must be a positive number of seconds");
        }
        opts.timeout = seconds;
        i++;
        break;
      }
      default:
        throw new UsageError(`unknown argument ${flag}`);
    }
  }
  if (!opts.help && !opts.out) {
    throw new UsageError("--out is required");
  }
  return opts;
}

/** The cases of the run: `groups` first, then `keys` (driver select_cases). */
export function selectCases(fixture, groups, keys) {
  let cases = fixture.cases;
  const known = new Set(cases.map((c) => c.key));
  for (const key of keys ?? []) {
    if (!known.has(key)) {
      throw new UsageError(`unknown case key ${JSON.stringify(key)}`);
    }
  }
  if (groups?.length) {
    cases = cases.filter((c) => groups.includes(c.group));
  }
  if (keys?.length) {
    cases = cases.filter((c) => keys.includes(c.key));
  }
  return cases;
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function repoPath(path) {
  return isAbsolute(path) ? path : join(REPO_ROOT, path);
}

function display(path) {
  const rel = relative(REPO_ROOT, path);
  return rel.startsWith("..") || isAbsolute(rel) ? path : rel.split("\\").join("/");
}

/** The case's environment: defaults + case overrides, null removes (driver case_env). */
export function caseEnv(base, defaults, overrides) {
  const env = { ...base };
  for (const [key, val] of Object.entries({ ...defaults, ...overrides })) {
    if (val === null || val === undefined) {
      delete env[key];
    } else {
      env[key] = String(val);
    }
  }
  return env;
}

function piperEnv(env) {
  return Object.fromEntries(
    Object.keys(env)
      .filter((key) => key.startsWith("PIPER_PLUS_"))
      .sort()
      .map((key) => [key, env[key]])
  );
}

/** Replace process.env by `env` for the duration of `fn` (the package reads it). */
async function withEnv(env, fn) {
  const saved = { ...process.env };
  for (const key of Object.keys(process.env)) {
    if (!(key in env)) {
      delete process.env[key];
    }
  }
  Object.assign(process.env, env);
  try {
    return await fn();
  } finally {
    for (const key of Object.keys(process.env)) {
      if (!(key in saved)) {
        delete process.env[key];
      }
    }
    Object.assign(process.env, saved);
  }
}

function languageIdMap(config) {
  const map = config.language_id_map;
  return map && typeof map === "object" && Object.keys(map).length ? map : null;
}

/**
 * The language code that makes PiperPlus feed the case's `language_id` as
 * `lid` (it derives lid from a code of language_id_map). The case's own
 * language when the map gives it that id, else the first code that has it;
 * no `language_id` feeds lid 0 as the native JSONL inputs do. Without the
 * map PiperPlus feeds lid 0 and no code: an id other than 0 cannot be fed.
 */
export function languageForIds(input, caseLanguage, config) {
  const map = languageIdMap(config);
  const id = input.language_id ?? null;
  if (!map) {
    if (id !== null && id !== 0) {
      throw new Unsupported(
        `language_id ${id} on a model without language_id_map: the WASM synthesis API feeds lid 0 without a map`
      );
    }
    return undefined;
  }
  const want = id ?? 0;
  if (caseLanguage && map[caseLanguage] === want) {
    return caseLanguage;
  }
  const code = Object.keys(map).find((key) => map[key] === want);
  if (code === undefined) {
    if (id === null) {
      return undefined;
    }
    throw new Unsupported(`no code of language_id_map has the id ${id}`);
  }
  return code;
}

function wavFromPcm(pcm, sampleRate) {
  const wav = Buffer.alloc(44 + pcm.length * 2);
  wav.write("RIFF", 0);
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24);
  wav.writeUInt32LE(sampleRate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(pcm.length * 2, 40);
  for (let i = 0; i < pcm.length; i++) {
    wav.writeInt16LE(pcm[i], 44 + i * 2);
  }
  return wav;
}

/** Frames and sample rate of a mono 16-bit WAV with a 44-byte header. */
function wavInfo(bytes) {
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error("not a RIFF/WAVE file");
  }
  let offset = 12;
  let rate = null;
  let blockAlign = null;
  while (offset + 8 <= buf.length) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    if (id === "fmt ") {
      rate = buf.readUInt32LE(offset + 12);
      blockAlign = buf.readUInt16LE(offset + 20);
    } else if (id === "data") {
      return { frames: Math.floor(size / blockAlign), sampleRate: rate };
    }
    offset += 8 + size + (size % 2);
  }
  throw new Error("no data chunk");
}

// --------------------------------------------------------------------------
// Hosting the checkout for PiperPlus.initialize()
// --------------------------------------------------------------------------

/**
 * fetch() for PiperPlus: the placeholder origin maps to the checkout (model
 * and config of the fixture), file: URLs (the Rust WASM G2P and its pinyin
 * dictionaries) to the file system. Anything else is refused: the run
 * downloads nothing.
 */
function makeFetch(configFor) {
  const respond = async (path, type) => {
    try {
      const bytes = await readFile(path);
      return new globalThis.Response(bytes, { headers: { "content-type": type } });
    } catch {
      return new globalThis.Response(null, { status: 404, statusText: "Not Found" });
    }
  };
  return async (input) => {
    const href = typeof input === "object" && input?.url ? input.url : String(input);
    if (href.startsWith(MODEL_ORIGIN)) {
      const rel = decodeURIComponent(href.slice(MODEL_ORIGIN.length));
      // The config of the model: the fixture's `config`, not `<model>.json`.
      const config = configFor.get(rel);
      if (config) {
        return respond(repoPath(config), "application/json");
      }
      return respond(repoPath(rel), "application/octet-stream");
    }
    const url = new URL(href);
    if (url.protocol === "file:") {
      const path = fileURLToPath(url);
      return respond(
        path,
        path.endsWith(".wasm") ? "application/wasm" : "application/octet-stream"
      );
    }
    throw new Error(`onnx-parity-runtime: refusing to fetch ${href}`);
  };
}

/**
 * ORT Web with sessions created from the checkout: PiperPlus hands
 * `InferenceSession.create` the model URL, read here from the file it maps to.
 */
function makeOrt() {
  ort.env.wasm.numThreads = 1;
  const create = async (source, options) => {
    if (typeof source === "string" && source.startsWith(MODEL_ORIGIN)) {
      const rel = decodeURIComponent(source.slice(MODEL_ORIGIN.length));
      source = new Uint8Array(await readFile(repoPath(rel)));
    }
    return ort.InferenceSession.create(source, options);
  };
  return { ...ort, InferenceSession: { ...ort.InferenceSession, create } };
}

/** The Rust WASM G2P of `dir`, or null when it is not built there. */
function makeWasmLoader(dir) {
  const js = join(dir, "piper_plus_wasm.js");
  const wasm = join(dir, "piper_plus_wasm_bg.wasm");
  if (!existsSync(js) || !existsSync(wasm)) {
    return null;
  }
  return async () => {
    const module = await import(pathToFileURL(js).href);
    await module.default({ module_or_path: readFileSync(wasm) });
    return module;
  };
}

// --------------------------------------------------------------------------
// One case
// --------------------------------------------------------------------------

function withTimeout(promise, seconds) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`timed out after ${seconds} s`)), seconds * 1000);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

/** Console output of the package during a case (its stderr). */
function captureConsole() {
  const lines = [];
  const saved = {
    warn: console.warn,
    error: console.error,
    log: console.log,
    info: console.info,
    debug: console.debug,
  };
  for (const name of Object.keys(saved)) {
    console[name] = (...args) => lines.push(args.map(String).join(" "));
  }
  return {
    lines,
    restore() {
      Object.assign(console, saved);
    },
  };
}

/** The API call of a case, as report.json `command` (a list of strings). */
export function describeCall(c, model, { language }, sentenceSilence = 0) {
  const e2e = c.layer === "e2e";
  const api = c.mode === "streaming" ? "PiperPlus.synthesizeStreaming" : "PiperPlus.synthesize";
  const call = [
    "node",
    "src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs",
    `initialize=${MODEL_ORIGIN}${model.model}`,
    `config=${model.config}`,
    `api=${api}`,
    e2e ? `text=${c.input.text}` : "input=fixture phoneme_ids (in place of the G2P output)",
  ];
  if (language !== undefined) {
    call.push(`language=${language}`);
  }
  if (!e2e && c.input.speaker_embedding) {
    call.push(`speakerEmbedding=Float32Array(${c.input.speaker_embedding.length})`);
  }
  if (!e2e && c.input.prosody_features) {
    call.push("prosody_features=fixture rows");
  }
  const s = c.scales;
  call.push(`noiseScale=${s.noise_scale}`, `noiseW=${s.noise_w}`, `lengthScale=${s.length_scale}`);
  call.push(`sentenceSilence=${sentenceSilence}`);
  return call;
}

/** Synthesize case `c` once with a fresh PiperPlus; the WAV bytes and timing. */
async function synthesizeOnce(c, model, ctx, plan) {
  const piper = await PiperPlus.initialize({
    model: `${MODEL_ORIGIN}${model.model}`,
    ort: ctx.ort,
    showModelNotice: false,
    ...(ctx.wasmLoader ? { wasmLoader: ctx.wasmLoader } : {}),
  });
  try {
    const sampleRate = piper.config.audio?.sample_rate ?? model.sample_rate;
    const scales = {
      noiseScale: c.scales.noise_scale,
      noiseW: c.scales.noise_w,
      lengthScale: c.scales.length_scale,
    };
    const e2e = c.layer === "e2e";
    const language = plan.language;
    let text = c.input?.text;
    // The fixture's sentence silence: synthesize() puts it after every
    // sentence (default 0.2 s, #1503) and synthesizeStreaming() after every
    // chunk, as the native CLIs' --sentence-silence.
    const options = { ...scales, sentenceSilence: ctx.sentenceSilence };
    if (!e2e) {
      text = PLACEHOLDER_TEXT;
      const ids = c.input.phoneme_ids;
      const rows = c.input.prosody_features ?? null;
      // The G2P output of the placeholder sentence is the case's ids.
      piper._textToPhonemeIds = async () => ({ phonemeIds: ids.slice(), prosodyFeatures: rows });
      if (c.input.speaker_embedding) {
        options.speakerEmbedding = Float32Array.from(c.input.speaker_embedding);
      }
    } else {
      const reason = piper._unavailableLanguages?.get(language);
      if (reason !== undefined) {
        throw new Unsupported(`${language} text: ${reason}`);
      }
    }
    if (language !== undefined) {
      options.language = language;
    }
    if (c.mode === "streaming") {
      const chunks = [];
      await piper.synthesizeStreaming(text, {
        ...options,
        onChunk: (chunk) => chunks.push(floatToPcm16(chunk)),
      });
      if (!chunks.length) {
        throw new Error("synthesizeStreaming produced no chunk");
      }
      const total = chunks.reduce((n, chunk) => n + chunk.length, 0);
      const pcm = new Int16Array(total);
      let at = 0;
      for (const chunk of chunks) {
        pcm.set(chunk, at);
        at += chunk.length;
      }
      return { wav: wavFromPcm(pcm, sampleRate), timing: null };
    }
    const result = await piper.synthesize(text, options);
    return { wav: Buffer.from(result.toWav()), timing: result.timing };
  } finally {
    piper.dispose();
  }
}

async function runCase(c, fixture, out, ctx) {
  const model = fixture.models[c.model];
  const caseDir = join(out, c.key);
  mkdirSync(caseDir, { recursive: true });
  const env = caseEnv(process.env, fixture.defaults?.env ?? {}, c.env ?? {});
  const entry = {
    key: c.key,
    status: "failed",
    reason: null,
    wav: null,
    timing: null,
    sha256: null,
    frames: null,
    sample_rate: null,
    command: [],
    env: piperEnv(env),
    returncode: null,
    seconds: null,
    stderr_tail: "",
  };
  const capture = captureConsole();
  const started = performance.now();
  try {
    const plan = { language: undefined };
    if (c.layer === "e2e") {
      plan.language = c.input.language ?? undefined;
    } else {
      const config = JSON.parse(readFileSync(repoPath(model.config), "utf8"));
      plan.language = languageForIds(c.input, c.language, config);
    }
    entry.command = describeCall(c, model, plan, ctx.sentenceSilence);
    if (
      c.layer !== "e2e" &&
      c.input.speaker_id !== null &&
      c.input.speaker_id !== undefined &&
      c.input.speaker_id !== 0
    ) {
      throw new Unsupported(`speaker_id ${c.input.speaker_id}: ${SPEAKER_SELECT_GAP}`);
    }
    const produced = await withEnv(env, async () => {
      let last;
      for (let run = 0; run <= Number(c.warm_cache_runs ?? 0); run++) {
        last = await withTimeout(synthesizeOnce(c, model, ctx, plan), ctx.timeout);
      }
      return last;
    });
    const wavPath = join(caseDir, "audio.wav");
    writeFileSync(wavPath, produced.wav);
    if (c.timing) {
      if (!produced.timing) {
        throw new Error("no timing: AudioResult.timing is null (the model returned no durations)");
      }
      writeFileSync(join(caseDir, "timing.json"), `${timingToJson(produced.timing)}\n`);
      entry.timing = `${c.key}/timing.json`;
    }
    const { frames, sampleRate } = wavInfo(produced.wav);
    Object.assign(entry, {
      status: "ok",
      wav: `${c.key}/audio.wav`,
      sha256: sha256(produced.wav),
      frames,
      sample_rate: sampleRate,
    });
  } catch (error) {
    entry.status = error instanceof Unsupported ? "skipped" : "failed";
    entry.reason = String(error?.message ?? error).slice(-STDERR_TAIL);
    entry.timing = null;
    if (entry.status === "failed" && error?.stack) {
      capture.lines.push(error.stack);
    }
  } finally {
    capture.restore();
  }
  entry.seconds = Math.round(performance.now() - started) / 1000;
  const stderr = capture.lines.join("\n");
  entry.stderr_tail = stderr.slice(-STDERR_TAIL);
  writeFileSync(join(caseDir, "stderr.log"), stderr ? `${stderr}\n` : "");
  return entry;
}

// --------------------------------------------------------------------------
// The run
// --------------------------------------------------------------------------

function commitOf(explicit) {
  if (explicit) {
    return explicit;
  }
  if (process.env.GITHUB_SHA) {
    return process.env.GITHUB_SHA;
  }
  try {
    return (
      execFileSync("git", ["-C", REPO_ROOT, "rev-parse", "HEAD"], { encoding: "utf8" }).trim() ||
      null
    );
  } catch {
    return null;
  }
}

function runtimeVersion() {
  const pkg = JSON.parse(readFileSync(join(PACKAGE_DIR, "package.json"), "utf8"));
  return `${pkg.name} ${pkg.version}`;
}

/**
 * Run the selected cases and write the dump; the exit code (0, or 1 when a
 * case is not ok). `hooks` is for the tests: `wrapOrt(ort)` replaces the
 * ORT handed to PiperPlus (to watch the feeds), `beforeCase(c)` is called
 * before each case, `quiet` drops the per-case lines on stdout.
 */
export async function run(opts, hooks = {}) {
  const fixtureBytes = readFileSync(opts.cases);
  const fixture = JSON.parse(fixtureBytes.toString("utf8"));
  const cases = selectCases(fixture, opts.groups, opts.keys);
  if (existsSync(opts.out) && readdirSync(opts.out).length) {
    throw new UsageError(`${opts.out} is not empty`);
  }
  const sentenceSilence = Number(fixture.defaults?.sentence_silence ?? 0);
  if (!Number.isFinite(sentenceSilence) || sentenceSilence < 0) {
    throw new UsageError(`sentence_silence ${fixture.defaults?.sentence_silence}: not a number of seconds >= 0`);
  }
  mkdirSync(opts.out, { recursive: true });

  const configFor = new Map(Object.values(fixture.models).map((m) => [m.model, m.config]));
  const realFetch = globalThis.fetch;
  globalThis.fetch = makeFetch(configFor);
  const ctx = {
    ort: hooks.wrapOrt ? hooks.wrapOrt(makeOrt()) : makeOrt(),
    sentenceSilence,
    wasmLoader: makeWasmLoader(opts.wasmG2p),
    timeout: opts.timeout,
  };
  const entries = [];
  try {
    for (const c of cases) {
      hooks.beforeCase?.(c);
      const entry = await runCase(c, fixture, opts.out, ctx);
      if (!hooks.quiet) {
        process.stdout.write(
          `wasm ${c.key}: ${entry.status}${entry.reason ? ` (${entry.reason})` : ""}\n`
        );
      }
      entries.push(entry);
    }
  } finally {
    globalThis.fetch = realFetch;
  }
  const used = [...new Set(cases.map((c) => c.model))].sort();
  const report = {
    schema: DUMP_SCHEMA,
    runtime: "wasm",
    runtime_version: runtimeVersion(),
    ort_version: ort.env.versions?.web ?? null,
    provider:
      PROVIDER +
      (ctx.wasmLoader
        ? "; Rust WASM G2P from " + display(opts.wasmG2p)
        : "; no Rust WASM G2P (ja / zh text skipped)"),
    commit: commitOf(opts.commit),
    fixture: display(opts.cases),
    fixture_sha256: sha256(fixtureBytes),
    seed: null,
    seed_note: SEED_NOTE,
    models: Object.fromEntries(
      used.map((key) => {
        const path = fixture.models[key].model;
        return [key, { path, sha256: sha256(readFileSync(repoPath(path))) }];
      })
    ),
    cases: entries,
  };
  writeFileSync(join(opts.out, "report.json"), `${JSON.stringify(report, null, 2)}\n`);
  const bad = entries.filter((e) => e.status !== "ok").map((e) => e.key);
  if (bad.length) {
    process.stderr.write(`wasm: ${bad.length} case(s) not ok: ${bad.join(", ")}\n`);
    return 1;
  }
  return 0;
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (error) {
    process.stderr.write(`onnx-parity-runtime: ${error.message}\n`);
    return 2;
  }
  if (opts.help) {
    process.stdout.write(`${HELP}\n`);
    return 0;
  }
  try {
    return await run(opts);
  } catch (error) {
    if (error instanceof UsageError) {
      process.stderr.write(`onnx-parity-runtime: ${error.message}\n`);
      return 2;
    }
    throw error;
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then(
    (code) => process.exit(code),
    (error) => {
      process.stderr.write(`onnx-parity-runtime: ${error?.stack ?? error}\n`);
      process.exit(1);
    }
  );
}
