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
 * is one `piper-plus: ...` line and exit 1. A --config path with no file is
 * `piper-plus: config: missing`, one that cannot be read (a directory)
 * `config: unreadable`, a file that is not a JSON object `config:
 * invalid-json`, a value of the wrong JSON type `config: wrong-dtype
 * (<keypath> is <type>, expected <type>) [<path>]` (or `out-of-range`;
 * [config_file.wrong_dtype], src/config-contract.js checkConfigDtypes); a
 * --model path with no file is `piper-plus: model: missing`, a file
 * onnxruntime cannot load `model: invalid-onnx`
 * (docs/spec/inference-input-contract.toml [config_file], [model_file]).
 *
 * A scale outside its range (NaN and infinities included) exits 1 with
 * `piper-plus: scales: <code> (...)`: a flag before the model is read, a
 * value taken from config.json once it is read
 * (docs/spec/inference-input-contract.toml [scales]).
 *
 * JSONL fields (per line):
 *   phoneme_ids: int[]   required
 *   speaker_id: int?     optional, fed as sid when the graph declares it (else 0)
 *   language_id: int?    optional, fed as lid when the graph declares it (else 0)
 *   language: str?       optional language code, used when language_id is not
 *     given (see below)
 *   speaker_embedding: number[]?  optional, fed when the graph declares
 *     speaker_embedding (mask 1); else zeros of the resolved width (mask 0)
 *   output_file: str?    optional (overrides --output-file per line)
 *   prosody_features: optional, one element per phoneme id; each element is
 *     {"a1":..,"a2":..,"a3":..}, [a1, a2, a3] or null (= [0, 0, 0]), and the
 *     forms may be mixed. Absent / null feeds zeros. See
 *     docs/spec/inference-input-contract.toml [prosody_features.jsonl].
 *
 * Every line is checked before it is fed (B-2,
 * docs/spec/onnx-io-signature.toml [runtime_feed.invalid_input]; the shared
 * cases are tests/fixtures/onnx_io_kinds/invalid_input_cases.json). An error
 * is one line `piper-plus: <field>: <code> (...) [JSONL line N]` with exit 1,
 * no session.run and no file for that line; N is the physical stdin line
 * (blank lines counted). Numbers are judged by their JSON source text, so
 * 1.0 is not an integer and an integer past 2^53 keeps its exact value
 * (src/jsonl-input.js):
 *   - the line: stdin that is not UTF-8 is `jsonl: invalid-utf8` (before any
 *     line is synthesized), a line that is not JSON `jsonl: invalid-json`,
 *     one that is not an object `jsonl: wrong-dtype`;
 *   - phoneme_ids: no key or null is `missing`, [] `empty`, a value that is
 *     not an array or an element that is not a JSON integer `wrong-dtype`, an
 *     element outside int64, negative, or >= the model's symbols (config
 *     num_symbols, else the largest phoneme_id_map id + 1) `out-of-range`
 *     (docs/spec/inference-input-contract.toml [phoneme_ids.jsonl]);
 *   - speaker_id / language_id: JSON integers in [0, 2^63 - 1]: a string
 *     ("1"), a float (1.0 included), a boolean or another type is
 *     `wrong-dtype`, a negative integer or one past int64 `out-of-range`;
 *     null or no key means "not given" ([runtime_feed.jsonl_ids]). With
 *     config num_speakers > 1, a speaker_id >= num_speakers is
 *     `speaker_id: out-of-range` too, whether or not the graph declares sid
 *     (inference-input-contract.toml [speaker_id]). language_id is then
 *     checked against the model's languages as the other CLIs check
 *     --language (docs/spec/cli-flag-contract.toml [language_resolution]
 *     language_set): with language_id_map (an empty {} is none), an id that
 *     is not one of the map's values is `language_id: out-of-range`
 *     (num_languages is not read); without the map, an id outside
 *     [0, num_languages) when num_languages > 1 is the same error; without
 *     the map and with at most one language, one `piper-plus: warning:
 *     language_id ...` line per run and no id (a declared lid is 0);
 *   - language: str?   optional, read only when language_id is not given
 *     (language_id wins), as --language (jsonl_language_code): with
 *     language_id_map, the code's id (a Portuguese code takes pt's), and a
 *     code the map lacks (a combination such as "ja-en" included) is
 *     `language_id: unknown-language-code`; without the map, one
 *     `piper-plus: warning: language ...` line per run (shared with the
 *     language_id warning) and no id;
 *   - speaker_embedding: a flat array of finite JSON numbers (not bool),
 *     checked on every model: anything else is `speaker_embedding:
 *     wrong-dtype`, and a length other than the resolved width (an empty []
 *     included) `wrong-dim`. A model without the input does not get it: one
 *     `piper-plus: warning: speaker_embedding ...` line per run
 *     ([runtime_feed.jsonl_speaker_embedding]);
 *   - prosody_features: [prosody_features.jsonl]; a value outside int64 is
 *     `prosody_features: out-of-range`.
 * The lines before a refused line have been synthesized and written; no line
 * after it is.
 *
 * Feeds follow the graph, not config.json (docs/spec/onnx-io-signature.toml
 * [runtime_feed]): sid / lid whenever declared, speaker_embedding as the
 * line's embedding, else zeros of the width resolved when the model is loaded
 * (the graph's, or config.json speaker_embedding_dim when the axis is
 * dynamic; with neither the load exits 1 with `piper-plus: speaker_embedding:
 * dim-unknown`, Issue #1082), speaker_embedding_mask (1 with the line's
 * embedding, else 0) only when declared. The audio is read from the "output" tensor and must be
 * float32 (`piper-plus: output: missing` / `piper-plus: output: wrong-dtype`,
 * exit 1). A "durations" output that is not float32 is ignored with a
 * `piper-plus: durations: wrong-dtype` warning (no duration-based trim).
 *
 * Errors ([runtime_feed.cli]): one line on stderr that starts with
 * `piper-plus: `, no stack trace, exit 1 for every error of the input data,
 * the model or its config; an argument the flag parser refuses (an unknown
 * flag, a missing value, a required flag left out) exits 2 with the help. Every ONNX Runtime session
 * and run uses logSeverityLevel 4 (fatal), and env.logLevel is "fatal"
 * before the first session, so ONNX Runtime prints none of its own lines
 * (its "[E:onnxruntime:...]" error, the device discovery warning of some
 * cloud VMs); a run that fails is `piper-plus: inference: run-failed
 * (<reason>)` with exit 1 (docs/spec/output-file-contract.toml [ort_log],
 * [error_line]).
 *
 * Output files (docs/spec/output-file-contract.toml): --output-file and a
 * line's output_file are opened only after that line synthesized, so a
 * failing line creates no file and leaves an existing one as it was; the
 * files of the lines before it stay. The path itself is opened for writing
 * (created with 0666 & ~umask, or truncated), the bytes written from the
 * start without a seek, then closed: no temporary file and no rename, so a
 * symlink is followed and stays a link, an existing file keeps its mode and
 * hard links, and a FIFO or a device works as a path. A missing parent
 * directory is not created. A path that cannot be written is one line
 * `piper-plus: output-file: <code> (<path>: <detail>)` with exit 1, code one
 * of parent-missing, is-directory, not-a-directory, permission-denied,
 * open-failed, write-failed. `-`, /dev/stdout, /dev/fd/1 and
 * /proc/self/fd/1 write to the process's stdout (fd 1), and /dev/stderr,
 * /dev/fd/2 and /proc/self/fd/2 to its stderr (fd 2), without opening the
 * path (on Linux, opening them fails with ENXIO when the stream is a socket,
 * such as Node's spawn stdio 'pipe'); on Windows only `-` is stdout. The CLI
 * exits only after such a write has been handed to the stream. A reader
 * that went away (EPIPE, `| head -c 10`) stops the CLI with no message and
 * exit 0.
 */

import process, { argv, exit, stdin, stdout, stderr } from 'node:process';
import { closeSync, openSync, readFileSync, statSync, writeSync } from 'node:fs';
import { dirname } from 'node:path';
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
  createIdFeeds,
  createSpeakerFeeds,
  readInputContract,
  readSynthesisOutputs,
} from '../src/onnx-input-contract.js';
import { resolveEntryLanguageCode, resolveEntryLanguageId } from '../src/language-code.js';
import {
  checkSpeakerIdRange,
  configNumSymbols,
  parseJsonlLine,
  readJsonlId,
  readJsonlPhonemeIds,
  readJsonlSpeakerEmbedding,
  splitJsonlLines,
} from '../src/jsonl-input.js';
import { emitModelNotice, getModelNotice } from '../src/model-manager.js';
import {
  configSampleRate,
  loadConfigText,
  resolvePhonemeType,
  resolveScales,
} from '../src/config-contract.js';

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
 * Thrown when the reader of stdout / stderr went away (EPIPE): the CLI stops
 * writing and exits 0 with no message ([std_device] broken_pipe), as a shell
 * tool piped into `head` does.
 */
class BrokenPipe extends Error {}

function isBrokenPipe(err) {
  return err?.code === 'EPIPE' || err?.code === 'ERR_STREAM_DESTROYED';
}

// An EPIPE can also arrive as an 'error' event after the write's callback;
// without a listener it would be an uncaught exception with a stack trace.
for (const stream of [stdout, stderr]) {
  stream.on('error', (err) => {
    if (isBrokenPipe(err)) {
      exit(0);
    }
  });
}

/**
 * The error line's code for a path that could not be opened
 * (docs/spec/output-file-contract.toml [error_line.codes]). ENOENT on
 * Windows also means a parent component that is a file, so the nearest
 * existing ancestor tells parent-missing from not-a-directory.
 */
function openErrorCode(path, err) {
  switch (err?.code) {
    case 'EISDIR':
      return 'is-directory';
    case 'ENOTDIR':
      return 'not-a-directory';
    case 'EACCES':
    case 'EPERM':
      // Windows reports opening a directory for writing as access denied:
      // look at the path only after the open failed, to name the error.
      return isDirectory(path) ? 'is-directory' : 'permission-denied';
    case 'ENOENT': {
      let dir = dirname(path);
      for (;;) {
        let stat;
        try {
          stat = statSync(dir, { throwIfNoEntry: false });
        } catch (statErr) {
          if (statErr?.code === 'ENOTDIR') {
            return 'not-a-directory';
          }
          return 'parent-missing';
        }
        if (stat !== undefined) {
          return stat.isDirectory() ? 'parent-missing' : 'not-a-directory';
        }
        const up = dirname(dir);
        if (up === dir) {
          return 'parent-missing';
        }
        dir = up;
      }
    }
    default:
      return 'open-failed';
  }
}

/** Whether `path` is a directory now (false when it cannot be read). */
function isDirectory(path) {
  try {
    return statSync(path, { throwIfNoEntry: false })?.isDirectory() === true;
  } catch {
    return false;
  }
}

/** One `output-file: <code> (<path>: <detail>)` error (exit 1). */
function outputFileError(code, path, err) {
  const detail = err?.message ? `: ${err.message}` : '';
  return new CliError(`output-file: ${code} (${path}${detail})`);
}

/**
 * Write a file whole, through the path itself ([regular_path]): open it for
 * writing (created with 0666 & ~umask, or truncated), write every byte from
 * the start without a seek, close. No temporary file and no rename, so a
 * symlink is followed and stays a link, an existing file keeps its mode,
 * owner and hard links, and a FIFO or a device is written in order. The
 * parent directory is not created. The caller opens it only after the
 * synthesis finished.
 */
function writeOutputFile(path, data) {
  // Opened first, with no check before it: what the open meets is what is
  // written (no window between a check and the open); a failed open is
  // named by openErrorCode.
  let fd;
  try {
    fd = openSync(path, 'w');
  } catch (err) {
    throw outputFileError(openErrorCode(path, err), path, err);
  }
  try {
    let offset = 0;
    while (offset < data.length) {
      offset += writeSync(fd, data, offset, data.length - offset);
    }
  } catch (err) {
    try {
      closeSync(fd);
    } catch {
      // the write error is the one reported
    }
    throw outputFileError('write-failed', path, err);
  }
  try {
    closeSync(fd);
  } catch (err) {
    throw outputFileError('write-failed', path, err);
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

/** ORT's fatal level: no ONNX Runtime log line reaches stderr ([ort_log]). */
const ORT_LOG_SEVERITY = 4;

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

/** All of stdin as bytes (lines are split and decoded by splitJsonlLines). */
async function readStdinBytes(input) {
  const chunks = [];
  for await (const chunk of input) {
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

/**
 * config.json, or one `piper-plus: config: <code> ...` error: missing (no
 * file), unreadable (a directory, no permission), invalid-json (not JSON,
 * or not an object at the top level), wrong-dtype / out-of-range (a value
 * of the wrong type, `(<keypath> is <type>, expected <type>) [<path>]`;
 * inference-input-contract.toml [config_file.wrong_dtype]). The text is
 * read as is, so `2.0` for an integer key is wrong-dtype.
 */
function readConfigFile(path) {
  let text;
  try {
    text = readFileSync(path, 'utf8');
  } catch (err) {
    const code = err?.code === 'ENOENT' ? 'missing' : 'unreadable';
    throw new CliError(`config: ${code} (${path}: ${err.message})`);
  }
  try {
    return loadConfigText(text, path);
  } catch (err) {
    throw new CliError(err.message);
  }
}

/** A failed InferenceSession.create(): `model: missing` or `model: invalid-onnx`. */
function modelLoadError(path, err) {
  let exists = true;
  try {
    exists = statSync(path, { throwIfNoEntry: false }) !== undefined;
  } catch {
    // A path that cannot be looked at: onnxruntime's reason says why.
  }
  return new CliError(
    exists ? `model: invalid-onnx (${path}: ${err?.message ?? err})` : `model: missing (${path})`,
  );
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
    throw new CliError(err.message);
  }

  // Usage notice for models with terms, on stderr (stdout may carry the WAV).
  // PIPER_PLUS_DISABLE_MODEL_NOTICE=1 hides it (docs/reference/model-resolution.md §9).
  emitModelNotice(getModelNotice(opts.model), {
    logger: (message) => console.error(message),
  });

  const config = readConfigFile(opts.config);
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
    throw new CliError(err.message);
  }
  // Checked when config.json was read: an integer >= 1, else 22050.
  const sampleRate = configSampleRate(config);

  const ort = await loadOrt();
  // Before the first session: onnxruntime-node creates its ORT environment
  // in the first InferenceSession.create() at this level, and the
  // environment's own warnings (device discovery on some cloud VMs) come
  // before any session option applies. The session's logger takes
  // logSeverityLevel, and a run's logger the run options' (env.logLevel
  // alone does not stop the "[E:onnxruntime:...]" line of a failed run).
  // Errors reach the user once, as one `piper-plus: ` line
  // (docs/spec/output-file-contract.toml [ort_log]).
  ort.env.logLevel = 'fatal';
  let session;
  try {
    session = await ort.InferenceSession.create(opts.model, { logSeverityLevel: ORT_LOG_SEVERITY });
  } catch (err) {
    throw modelLoadError(opts.model, err);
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

  // Every line is read before the first is synthesized, so stdin that is
  // not UTF-8 is refused before any output ([jsonl]).
  let lines;
  try {
    lines = splitJsonlLines(await readStdinBytes(stdin));
  } catch (err) {
    throw new CliError(err.lineNo ? `${err.message} [JSONL line ${err.lineNo}]` : err.message);
  }
  // No line (an empty stdin, blank lines only): nothing to synthesize, no
  // file and no error line, exit 0, as the canonical piper_train.infer_onnx.
  if (lines.length === 0) {
    return 0;
  }

  const numSymbols = configNumSymbols(config);
  let warnedLanguage = false;
  let warnedEmbedding = false;
  for (const { lineNo, text } of lines) {
    // Everything the line gives is checked before anything is fed; an error
    // names the stdin line (docs/spec/inference-input-contract.toml [jsonl]
    // line_suffix).
    let entry;
    let originalIds;
    let prosodyRows;
    let speakerId;
    let languageId;
    let speakerFeeds;
    try {
      let sourceOf;
      ({ entry, sourceOf } = parseJsonlLine(text));
      originalIds = readJsonlPhonemeIds(entry, sourceOf, numSymbols);
      // Before padding and whether or not the model takes the input
      // (docs/spec/inference-input-contract.toml [prosody_features.jsonl]).
      prosodyRows = parseJsonlProsodyFeatures(entry.prosody_features, originalIds.length, sourceOf);
      speakerId = readJsonlId(entry, 'speaker_id', sourceOf);
      if (speakerId !== undefined) {
        checkSpeakerIdRange(speakerId, config);
      }
      // The id against the config's languages ([language_resolution]
      // language_set): with language_id_map, an id that is not one of its
      // values is an error; without it, an id outside [0, N) when
      // num_languages N > 1. A model with no languages warns once and feeds no
      // id (lid 0). Without a language_id, the line's "language" code is read
      // as --language (jsonl_language_code): a code the map lacks is
      // unknown-language-code, and a model without the map warns.
      const lineLanguageId = readJsonlId(entry, 'language_id', sourceOf);
      const resolved = lineLanguageId === undefined
        ? resolveEntryLanguageCode(entry.language, config)
        : resolveEntryLanguageId(lineLanguageId, config);
      languageId = resolved.languageId;
      if (resolved.warning && !warnedLanguage) {
        warnedLanguage = true;
        stderr.write(errorLine(resolved.warning));
      }
      // The type on every model, then the width of a model that takes it
      // ([runtime_feed.jsonl_speaker_embedding]).
      let speakerEmbedding = readJsonlSpeakerEmbedding(entry, sourceOf);
      if (speakerEmbedding && !contract.embedding) {
        if (!warnedEmbedding) {
          warnedEmbedding = true;
          stderr.write(
            errorLine(
              'warning: speaker_embedding was given, but the model has no ' +
                'speaker_embedding input; it is not fed',
            ),
          );
        }
        speakerEmbedding = undefined;
      }
      speakerFeeds = createSpeakerFeeds(ort, contract, speakerEmbedding);
    } catch (err) {
      throw new CliError(`${err?.message ?? err} [JSONL line ${lineNo}]`);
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
    // The line's embedding (mask 1), else zeros of the resolved width
    // (mask 0); each only when the graph declares it.
    Object.assign(feeds, speakerFeeds);

    // The outputs by name: "output" (float32) is the audio, a non-float32
    // "durations" is treated as absent.
    let results;
    try {
      results = await session.run(feeds, { logSeverityLevel: ORT_LOG_SEVERITY });
    } catch (err) {
      // [error_line] inference: run-failed, the reason on one line.
      throw new CliError(`inference: run-failed (${err?.message ?? err})`);
    }
    const { audio: rawAudio, durations, durationsWarning } = readSynthesisOutputs(results);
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
    if (stream) {
      try {
        await writeStream(stream, wav);
      } catch (err) {
        if (isBrokenPipe(err)) {
          throw new BrokenPipe();
        }
        throw outputFileError('write-failed', sink, err);
      }
    } else {
      writeOutputFile(sink, wav);
    }
    // Not on a WAV written to stdout or stderr itself.
    if (!stream) {
      stderr.write(`Wrote ${sink}\n`);
    }
  }
  return 0;
}

main().then(
  (rc) => exit(rc ?? 0),
  (err) => {
    // The reader of stdout / stderr went away: no message, exit 0.
    if (err instanceof BrokenPipe) {
      exit(0);
    }
    // One line, no stack trace ([runtime_feed.cli]).
    stderr.write(errorLine(err?.message ?? err));
    exit(err instanceof CliError ? err.exitCode : 1);
  },
);
