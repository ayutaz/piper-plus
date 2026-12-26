#!/usr/bin/env node
/* eslint-env node */
/**
 * piper-plus Node CLI bin
 * =======================
 * Cross-runtime audio byte parity gate (M2.2 / PR #511) で 6 runtime の
 * 一員として「WASM (npm package) ランタイムの Node 推論パス」 を提供する
 * 最小 CLI。 onnxruntime-node を直接使い、 phoneme_ids JSONL 入力経路で
 * 動作する。 G2P は経由しないため Rust / Go / C# / C++ / Python の
 * `--json-input` 経路と入力契約が一致する。
 *
 * Browser 側の `src/index.js` は fetch / IndexedDB / globalThis.ort を
 * 前提とする設計のため Node 直接実行が難しい。 将来 src/index.js が
 * Node 対応した時点で本 bin の中身を差し替えれば API 変更なしで移行可能。
 *
 * CLI 仕様:
 *   piper-plus --model <onnx> --config <json> --json-input \
 *              --output-file <wav> < phoneme_ids.jsonl
 *
 * Flags:
 *   --model <path>         ONNX model file (required)
 *   --config <path>        config.json (required for sample_rate / hop_size)
 *   --json-input           Treat stdin as JSONL with phoneme_ids (required)
 *   --output-file <path>   Output WAV path (or "-" for stdout)
 *   --noise-scale <float>  Default: config inference.noise_scale, else 0.4; in [0, 5]
 *   --length-scale <float> Default: config inference.length_scale, else 1.0; in (0, 5]
 *   --noise-w <float>      Default: config inference.noise_w, else 0.5; in [0, 5]
 *   --help                 Print this help
 *
 * A flag that is given always wins, even when it equals the fallback; the
 * order is resolved by src/config-contract.js (Issue #1071). config.json's
 * phoneme_type and speaker_embedding width are checked when the model is
 * loaded, as PiperPlus.initialize() checks them (Issue #1082); either error
 * is one `piper-plus: ...` line and exit 1.
 *
 * A scale outside its range (NaN and infinities included) exits 2 with
 * `piper-plus: scales: <code> (...)`: a flag before the model is read, a
 * value taken from config.json once it is read
 * (docs/spec/inference-input-contract.toml [scales]).
 *
 * JSONL fields (per line):
 *   phoneme_ids: int[]   required
 *   speaker_id: int?     optional, fed as sid when the graph declares it (else 0)
 *   language_id: int?    optional, fed as lid when the graph declares it (else 0)
 *   output_file: str?    optional (overrides --output-file per line)
 *   prosody_features: optional, one element per phoneme id; each element is
 *     {"a1":..,"a2":..,"a3":..}, [a1, a2, a3] or null (= [0, 0, 0]), and the
 *     forms may be mixed. Absent / null feeds zeros. See
 *     docs/spec/inference-input-contract.toml [prosody_features.jsonl].
 *
 *   speaker_id / language_id must be JSON integers >= 0: a string ("1"), a
 *   float (1.0 included), a boolean or another type exits 2 with
 *   `piper-plus: speaker_id: wrong-dtype` (language_id alike), a negative
 *   integer with `...: out-of-range`; null or no key means "not given"
 *   (docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_ids]).
 *   language_id is then checked against config.json as the other CLIs check
 *   --language (docs/spec/cli-flag-contract.toml [language_resolution]): with
 *   language_id_map, an id outside [0, num_languages) (the map's size when
 *   num_languages is absent) exits 2 with `piper-plus: language_id:
 *   out-of-range` before anything runs, and so does an id outside
 *   [0, num_languages) without the map when num_languages > 1; without the
 *   map and with at most one language, one `piper-plus: warning:
 *   language_id ...` line per run and no id (a declared lid is 0).
 *
 * Feeds follow the graph, not config.json (docs/spec/onnx-io-signature.toml
 * [runtime_feed]): sid / lid whenever declared, speaker_embedding as zeros
 * of the width resolved when the model is loaded (the graph's, or config.json
 * speaker_embedding_dim when the axis is dynamic; with neither the load exits
 * 1 with `piper-plus: speaker_embedding: dim-unknown`, Issue #1082),
 * speaker_embedding_mask = 0 only when declared. The audio is read from the "output" tensor and must be
 * float32 (`piper-plus: output: missing` / `piper-plus: output: wrong-dtype`,
 * exit 1). A "durations" output that is not float32 is ignored with a
 * `piper-plus: durations: wrong-dtype` warning (no duration-based trim).
 *
 * Errors ([runtime_feed.cli]): one line on stderr that starts with
 * `piper-plus: `, no stack trace, non-zero exit. onnxruntime-node logs at
 * the error level (env.logLevel = "error" before the first session, and
 * logSeverityLevel 3 for the session), so its warnings, such as the device
 * discovery warning of some cloud VMs, do not add lines to stderr. A WAV file
 * is written only after its line synthesized (through a temporary file
 * renamed into place; a device or a pipe such as a FIFO is written
 * directly), so a failing line leaves no file behind and does not truncate
 * an existing one; the files of the lines before it stay. `-`,
 * /dev/stdout, /dev/fd/1 and /proc/self/fd/1 write to the process's stdout
 * (fd 1), and /dev/stderr, /dev/fd/2 and /proc/self/fd/2 to its stderr (fd 2),
 * without opening the path: on Linux, opening them fails with ENXIO when the
 * stream is a socket (Node's spawn stdio 'pipe'). The CLI exits only after
 * such a write has been handed to the stream.
 */

import process, { argv, exit, stdin, stdout, stderr } from 'node:process';
import { readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { createInterface } from 'node:readline';
import {
  adjustScalesForShortInput,
  applyPostTrim,
  padPhonemeIds,
  resolveHopSize,
} from '../src/short-text.js';
import { floatToPcm16 } from '../src/audio-result.js';
import { parseJsonlProsodyFeatures, prosodyFeedData } from '../src/jsonl-prosody.js';
import { validateScales } from '../src/scales.js';
import {
  checkIdValue,
  createIdFeeds,
  createSpeakerFeeds,
  readInputContract,
  readSynthesisOutputs,
} from '../src/onnx-input-contract.js';
import { resolveEntryLanguageId } from '../src/language-code.js';
import { emitModelNotice, getModelNotice } from '../src/model-manager.js';
import { parseConfigJson, resolvePhonemeType, resolveScales } from '../src/config-contract.js';

const HELP = `Usage: piper-plus --model <onnx> --config <json> --json-input [--output-file <wav>]

Cross-runtime parity bin for piper-plus (Node, onnxruntime-node).
See docs/spec/audio-parity-contract.toml for the JSONL contract.

Flags:
  --model <path>          ONNX model file (required)
  --config <path>         config.json (required)
  --json-input            Treat stdin as JSONL with phoneme_ids (required)
  --output-file <path>    Output WAV path (or "-" for stdout)
  --noise-scale <float>   Default: config inference.noise_scale, else 0.4; in [0, 5]
  --length-scale <float>  Default: config inference.length_scale, else 1.0; in (0, 5]
  --noise-w <float>       Default: config inference.noise_w, else 0.5; in [0, 5]
  --help                  Print this help
`;

function parseArgs(args) {
  const opts = {
    model: null,
    config: null,
    jsonInput: false,
    outputFile: null,
    // undefined = not given: config.json inference, then the fallback.
    noiseScale: undefined,
    lengthScale: undefined,
    noiseW: undefined,
    help: false,
  };
  for (let i = 0; i < args.length; i++) {
    const flag = args[i];
    const next = () => {
      const v = args[++i];
      if (v === undefined) {
        throw new Error(`${flag} requires a value`);
      }
      return v;
    };
    switch (flag) {
      case '--help':
      case '-h':
        opts.help = true;
        break;
      case '--model':
      case '-m':
        opts.model = next();
        break;
      case '--config':
      case '-c':
        opts.config = next();
        break;
      case '--json-input':
        opts.jsonInput = true;
        break;
      case '--output-file':
      case '-f':
        opts.outputFile = next();
        break;
      case '--noise-scale':
        opts.noiseScale = parseFloat(next());
        break;
      case '--length-scale':
        opts.lengthScale = parseFloat(next());
        break;
      case '--noise-w':
        opts.noiseW = parseFloat(next());
        break;
      default:
        throw new Error(`Unknown flag: ${flag}`);
    }
  }
  return opts;
}

const ERROR_PREFIX = 'piper-plus: ';

/** Thrown for an error the CLI reports as one line with its exit code. */
class CliError extends Error {
  constructor(message, exitCode = 1) {
    super(message);
    this.exitCode = exitCode;
  }
}

/**
 * One stderr line that starts with `piper-plus: ` ([runtime_feed.cli]):
 * line breaks in a message (onnxruntime's errors carry some) are folded.
 */
function errorLine(message) {
  const text = String(message ?? 'unknown error').replace(/\s*[\r\n]+\s*/g, ' ').trim();
  return `${text.startsWith(ERROR_PREFIX) ? text : ERROR_PREFIX + text}\n`;
}

/**
 * Parse one JSONL line. Besides the value, returns the source text of the
 * top-level speaker_id / language_id, so that 1.0 (a JSON float that
 * JSON.parse gives as the number 1) is told apart from 1.
 */
function parseJsonlLine(line, lineNo) {
  const sources = new Map();
  let entry;
  try {
    entry = JSON.parse(line, function reviver(key, value, context) {
      if ((key === 'speaker_id' || key === 'language_id') && typeof context?.source === 'string') {
        if (!sources.has(this)) {
          sources.set(this, {});
        }
        sources.get(this)[key] = context.source;
      }
      return value;
    });
  } catch (err) {
    throw new CliError(`jsonl: invalid JSON on line ${lineNo} (${err.message})`, 2);
  }
  if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) {
    throw new CliError(`jsonl: line ${lineNo} is not a JSON object`, 2);
  }
  return { entry, idSources: sources.get(entry) ?? {} };
}

/**
 * speaker_id / language_id of a JSONL line ([runtime_feed.jsonl_ids]):
 * a JSON integer >= 0, or undefined when null / absent.
 */
function readJsonlId(entry, key, source, lineNo) {
  const value = entry[key];
  try {
    if (typeof value === 'number' && typeof source === 'string' && /[.eE]/.test(source)) {
      throw new TypeError(
        `piper-plus: ${key}: wrong-dtype (got ${source}; expected an integer >= 0)`,
      );
    }
    return checkIdValue(value, key) ?? undefined;
  } catch (err) {
    throw new CliError(`${err.message} (line ${lineNo})`, 2);
  }
}

/**
 * The paths of the process's own stdout / stderr. They are written to the
 * stream, not opened: on Linux /dev/stdout is /proc/self/fd/1, and opening
 * that fails with ENXIO when fd 1 is a socket. Windows has none of them.
 */
const STDOUT_PATHS = new Set(['-', '/dev/stdout', '/dev/fd/1', '/proc/self/fd/1']);
const STDERR_PATHS = new Set(['/dev/stderr', '/dev/fd/2', '/proc/self/fd/2']);

/** process.stdout / process.stderr for a sink naming one of them, else null. */
function standardStream(sink) {
  if (STDOUT_PATHS.has(sink) && (sink === '-' || process.platform !== 'win32')) {
    return stdout;
  }
  if (STDERR_PATHS.has(sink) && process.platform !== 'win32') {
    return stderr;
  }
  return null;
}

/**
 * Write `data` to a stream and wait until it is handed over, so that the
 * exit that follows does not cut a large WAV short (a pipe or a socket may
 * be written asynchronously, depending on the platform).
 */
function writeStream(stream, data) {
  return new Promise((resolveWrite, rejectWrite) => {
    const onError = (err) => rejectWrite(err);
    stream.once('error', onError);
    stream.write(data, (err) => {
      stream.off('error', onError);
      if (err) {
        rejectWrite(err);
      } else {
        resolveWrite();
      }
    });
  });
}

/**
 * Write a file whole: a temporary file in the same directory, renamed into
 * place. A device or a pipe (a FIFO) cannot be replaced by a rename, so it
 * is written directly, as the Go and Python CLIs do; the data is already
 * complete, so a failed synthesis still never opens it.
 */
function writeFileAtomic(path, data) {
  const stat = statSync(path, { throwIfNoEntry: false });
  if (stat !== undefined && !stat.isFile()) {
    writeFileSync(path, data);
    return;
  }
  const tmp = join(dirname(path), `.${basename(path)}.${process.pid}.tmp`);
  try {
    writeFileSync(tmp, data);
    renameSync(tmp, path);
  } catch (err) {
    rmSync(tmp, { force: true });
    throw err;
  }
}

/** The bytes of a mono 16-bit PCM WAV. */
function wavBytes(samples, sampleRate) {
  const numChannels = 1;
  const bitsPerSample = 16;
  const blockAlign = numChannels * (bitsPerSample / 8);
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * blockAlign;
  const chunkSize = dataSize + 36;
  const header = Buffer.alloc(44);
  let o = 0;
  header.write('RIFF', o);
  o += 4;
  header.writeUInt32LE(chunkSize, o);
  o += 4;
  header.write('WAVE', o);
  o += 4;
  header.write('fmt ', o);
  o += 4;
  header.writeUInt32LE(16, o);
  o += 4;
  header.writeUInt16LE(1, o);
  o += 2;
  header.writeUInt16LE(numChannels, o);
  o += 2;
  header.writeUInt32LE(sampleRate, o);
  o += 4;
  header.writeUInt32LE(byteRate, o);
  o += 4;
  header.writeUInt16LE(blockAlign, o);
  o += 2;
  header.writeUInt16LE(bitsPerSample, o);
  o += 2;
  header.write('data', o);
  o += 4;
  header.writeUInt32LE(dataSize, o);
  const pcm = Buffer.alloc(dataSize);
  for (let i = 0; i < samples.length; i++) {
    pcm.writeInt16LE(samples[i], i * 2);
  }
  return Buffer.concat([header, pcm]);
}

async function loadOrt() {
  try {
    return await import('onnxruntime-node');
  } catch (err) {
    throw new CliError(
      'onnxruntime-node not installed. Install with `npm i onnxruntime-node` ' +
        `(import failed: ${err.message})`,
    );
  }
}

async function readJsonlLines(input) {
  const lines = [];
  const rl = createInterface({ input, crlfDelay: Infinity });
  for await (const raw of rl) {
    const line = raw.trim();
    if (line) lines.push(line);
  }
  return lines;
}

async function main() {
  let opts;
  try {
    opts = parseArgs(argv.slice(2));
  } catch (err) {
    stderr.write(`${errorLine(err.message)}\n${HELP}`);
    exit(2);
  }
  if (opts.help) {
    stdout.write(HELP);
    return 0;
  }
  if (!opts.model || !opts.config || !opts.jsonInput) {
    stderr.write(errorLine('--model, --config and --json-input are required.'));
    stderr.write(`\n${HELP}`);
    exit(2);
  }
  // The flags as given (a flag left out is checked as its fallback here and
  // as the config.json value below); the short-text Strategy B values
  // derived from them are not checked.
  try {
    validateScales(resolveScales(null, opts));
  } catch (err) {
    throw new CliError(err.message, 2);
  }

  // Usage notice for models with terms, on stderr (stdout may carry the WAV).
  // PIPER_PLUS_DISABLE_MODEL_NOTICE=1 hides it (docs/reference/model-resolution.md §9).
  emitModelNotice(getModelNotice(opts.model), {
    logger: (message) => console.error(message),
  });

  let config;
  try {
    config = parseConfigJson(readFileSync(opts.config, 'utf8'));
  } catch (err) {
    throw new CliError(`config: cannot read ${opts.config} (${err.message})`);
  }
  // An unsupported phoneme_type fails the load (Issue #1082), as a config
  // error (exit 1). This bin reads phoneme ids, so the kind itself is not
  // used.
  try {
    resolvePhonemeType(config);
  } catch (err) {
    throw new CliError(err.message);
  }
  // Flags > config.json inference > 0.4 / 1.0 / 0.5 (Issue #1071), checked
  // against the [scales] ranges once the config.json defaults are filled in.
  let scales;
  try {
    scales = validateScales(resolveScales(config, opts));
  } catch (err) {
    throw new CliError(err.message, 2);
  }
  const sampleRate = config?.audio?.sample_rate ?? 22050;

  const ort = await loadOrt();
  // Before the first session: onnxruntime-node creates its ORT environment
  // in the first InferenceSession.create() at this level, and the
  // environment's own warnings (device discovery on some cloud VMs) come
  // before any session option applies. The session's logger takes
  // logSeverityLevel. Errors still reach the user as one `piper-plus: ` line.
  ort.env.logLevel = 'error';
  let session;
  try {
    session = await ort.InferenceSession.create(opts.model, { logSeverityLevel: 3 });
  } catch (err) {
    throw new CliError(`model: cannot load ${opts.model} (${err.message})`);
  }
  let contract;
  try {
    contract = readInputContract(session, config);
  } catch (err) {
    // The speaker_embedding width (dim-unknown, config-dim-mismatch,
    // invalid-config-dim; Issue #1082) is reported as is: model / config
    // errors exit 1.
    throw new CliError(
      err.message.startsWith(ERROR_PREFIX)
        ? err.message
        : `model: cannot load ${opts.model} (${err.message})`,
    );
  }

  const lines = await readJsonlLines(stdin);
  if (lines.length === 0) {
    throw new CliError('jsonl: no JSONL input received on stdin.', 2);
  }

  let wroteAny = false;
  let warnedLanguageId = false;
  for (const [index, line] of lines.entries()) {
    const lineNo = index + 1;
    const { entry, idSources } = parseJsonlLine(line, lineNo);
    const originalIds = entry.phoneme_ids;
    if (!Array.isArray(originalIds) || originalIds.length === 0) {
      throw new CliError(`phoneme_ids: missing or empty (line ${lineNo})`, 2);
    }
    // Before anything is fed (docs/spec/onnx-io-signature.toml
    // [runtime_feed.jsonl_ids]).
    const speakerId = readJsonlId(entry, 'speaker_id', idSources.speaker_id, lineNo);
    // The id against the config's languages ([language_resolution]): out of
    // [0, N) is an error for a model with language_id_map or with
    // num_languages > 1; a single-language model without the map warns once
    // and feeds no id (lid 0).
    let languageId;
    try {
      const resolved = resolveEntryLanguageId(
        readJsonlId(entry, 'language_id', idSources.language_id, lineNo),
        config,
      );
      languageId = resolved.languageId;
      if (resolved.warning && !warnedLanguageId) {
        warnedLanguageId = true;
        stderr.write(errorLine(resolved.warning));
      }
    } catch (err) {
      throw err instanceof CliError ? err : new CliError(`${err.message} (line ${lineNo})`, 2);
    }
    // Validate before padding and whether or not the model takes the input
    // (docs/spec/inference-input-contract.toml [prosody_features.jsonl]).
    let prosodyRows;
    try {
      prosodyRows = parseJsonlProsodyFeatures(entry.prosody_features, originalIds.length);
    } catch (err) {
      throw new CliError(err.message, 2);
    }
    // Same short-text handling as PiperPlus.synthesize() in src/index.js
    // (Strategy B, then Strategy A), so this bin measures what the npm
    // package actually ships.
    const { noiseScale, noiseW } = adjustScalesForShortInput(
      originalIds.length, scales.noiseScale, scales.noiseW,
    );
    // Padding inserts zero prosody rows alongside the pad ids.
    const padded = padPhonemeIds(originalIds, prosodyRows);
    const { phonemeIds, prosodyFeatures, wasPadded, frontPad, backPad } = padded;
    const ids = BigInt64Array.from(phonemeIds.map((n) => BigInt(n)));
    const feeds = {
      input: new ort.Tensor('int64', ids, [1, phonemeIds.length]),
      input_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(phonemeIds.length)]), [1]),
      scales: new ort.Tensor(
        'float32',
        Float32Array.from([noiseScale, scales.lengthScale, noiseW]),
        [3],
      ),
    };
    Object.assign(feeds, createIdFeeds(ort, contract, { speakerId, languageId }));
    if (contract.prosody) {
      // Zeros when the line carries no prosody.
      feeds.prosody_features = new ort.Tensor('int64',
        prosodyFeedData(prosodyFeatures, phonemeIds.length),
        [1, phonemeIds.length, 3],
      );
    }
    // No embedding on this path: zeros of the resolved width, mask 0 (each
    // only when the graph declares it).
    Object.assign(feeds, createSpeakerFeeds(ort, contract));

    // The outputs by name: "output" (float32) is the audio, a non-float32
    // "durations" is treated as absent.
    const { audio: rawAudio, durations, durationsWarning } = readSynthesisOutputs(
      await session.run(feeds),
    );
    if (durationsWarning) {
      // Once per line (one synthesis); the durations are treated as absent.
      stderr.write(errorLine(durationsWarning));
    }
    // The post-trim of PiperPlus._synthesizeIds(), in the Python order: the
    // int16 scale comes from the whole model output (`peak`), then the trim
    // (#1084). Peak-normalise like every other runtime
    // (docs/spec/audio-parity-contract.toml [int16_conversion]); the CLI used
    // to clamp to [-1, 1] and round instead.
    const trimmed = applyPostTrim(rawAudio, durations, {
      wasPadded, frontPad, backPad, hopSize: resolveHopSize(config),
    });
    const audio = floatToPcm16(trimmed.audio, trimmed.peak);

    const sink = (entry.output_file ?? opts.outputFile) || '-';
    const wav = wavBytes(audio, sampleRate);
    const stream = standardStream(sink);
    try {
      if (stream) {
        await writeStream(stream, wav);
      } else {
        writeFileAtomic(sink, wav);
      }
    } catch (err) {
      throw new CliError(`output: cannot write ${sink} (${err.message})`);
    }
    // Not on a WAV written to stdout or stderr itself.
    if (!stream) {
      stderr.write(`Wrote ${sink}\n`);
    }
    wroteAny = true;
  }
  return wroteAny ? 0 : 1;
}

main().then(
  (rc) => exit(rc ?? 0),
  (err) => {
    // One line, no stack trace ([runtime_feed.cli]).
    stderr.write(errorLine(err?.message ?? err));
    exit(err instanceof CliError ? err.exitCode : 1);
  },
);
