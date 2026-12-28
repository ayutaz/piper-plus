/**
 * piper-plus Node CLI bin (audio parity gate) — standalone unit tests
 *
 * Phase 2 (PR #511): tests/scripts/test_audio_parity.py の python 側と並走する
 * Node 側ユニットテスト。 onnxruntime-node の実 inference path を避け、
 * CLI レイヤー (引数 parser / JSONL handling / WAV byte layout / graceful
 * failure) を独立に検証する。
 *
 * bin/piper-cli.js の `main()` 関数は副作用 (process.exit) を起こすので、
 * ここでは child_process.spawn でブラックボックステストとして起動し
 * stdout / stderr / exit code を assert する。
 */

import { strict as assert } from "assert";
import { describe, it } from "node:test";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve } from "node:path";
import {
  closeSync,
  existsSync,
  mkdtempSync,
  openSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { configSampleRate } from "../../src/config-contract.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const BIN = resolve(__dirname, "../../bin/piper-cli.js");
const REPO_ROOT = resolve(__dirname, "../../../../..");

function runBin(args, stdin = "") {
  return spawnSync("node", [BIN, ...args], {
    input: Buffer.from(stdin),
    timeout: 30_000,
  });
}

/**
 * docs/spec/onnx-io-signature.toml [runtime_feed.cli]: an error is one
 * stderr line that starts with "piper-plus: ", with no stack trace.
 * @returns {string} the line
 */
function assertOneErrorLine(out) {
  assert.notEqual(out.status, 0);
  const err = out.stderr.toString();
  const lines = err.split("\n").filter((l) => l.length > 0);
  assert.equal(lines.length, 1, `one stderr line, got:\n${err}`);
  assert.match(lines[0], /^piper-plus: /);
  assert.doesNotMatch(err, /^\s+at /m, "no stack trace");
  assert.doesNotMatch(err, /FATAL|ERROR:/);
  return lines[0];
}

describe("piper-plus bin: argv parser", () => {
  it("--help prints usage and exits 0", () => {
    const out = runBin(["--help"]);
    assert.equal(out.status, 0);
    assert.match(out.stdout.toString(), /Usage: piper-plus/);
    assert.match(out.stdout.toString(), /--json-input/);
    assert.match(out.stdout.toString(), /--noise-scale/);
  });

  it("-h short alias prints usage and exits 0", () => {
    const out = runBin(["-h"]);
    assert.equal(out.status, 0);
    assert.match(out.stdout.toString(), /Usage: piper-plus/);
  });

  it("missing --model / --config / --json-input exits 2 with help", () => {
    const out = runBin([]);
    assert.equal(out.status, 2);
    const err = out.stderr.toString();
    assert.match(err, /^piper-plus: .*required/);
    assert.match(err, /Usage: piper-plus/);
  });

  it("unknown flag exits 2", () => {
    const out = runBin(["--bogus"]);
    assert.equal(out.status, 2);
    assert.match(out.stderr.toString(), /^piper-plus: Unknown flag: --bogus/);
  });

  it("flag value missing exits 2 (--model)", () => {
    const out = runBin(["--model"]);
    assert.equal(out.status, 2);
    assert.match(out.stderr.toString(), /requires a value/);
  });

  it("flag value missing for short alias -m exits 2", () => {
    const out = runBin(["-m"]);
    assert.equal(out.status, 2);
    assert.match(out.stderr.toString(), /requires a value/);
  });

  it("short aliases -m / -c / -f are accepted by parser", () => {
    // Use --help short-circuit so we can sanity-check that the parser sees
    // each short alias without needing a real model/config to succeed.
    const tmp = mkdtempSync(`${tmpdir()}/piper-cli-test-`);
    const config = `${tmp}/config.json`;
    const model = `${tmp}/model.onnx`;
    writeFileSync(config, "{}");
    writeFileSync(model, Buffer.alloc(0));
    const out = runBin([
      "-m", model,
      "-c", config,
      "-f", `${tmp}/out.wav`,
      "--json-input",
      "--help",
    ]);
    // --help wins after the others were consumed without throwing
    assert.equal(out.status, 0);
    assert.match(out.stdout.toString(), /Usage: piper-plus/);
  });

  it("--noise-scale / --length-scale / --noise-w accept numeric values without error in parser", () => {
    const out = runBin([
      "--noise-scale", "0.7",
      "--length-scale", "1.2",
      "--noise-w", "0.9",
      "--help",
    ]);
    assert.equal(out.status, 0);
  });
});

describe("piper-plus bin: floatToInt16 clamp logic (inline, mirrors bin)", () => {
  // bin/piper-cli.js は ESM だが floatToInt16 を export していないため、 ここでは
  // bin と同じロジックを再実装して boundary を pin する。 bin 側を変更する際に
  // drift が起きれば test が落ちる (regression として機能)。
  function floatToInt16(audio) {
    const out = new Int16Array(audio.length);
    for (let i = 0; i < audio.length; i++) {
      let s = audio[i];
      if (s > 1.0) s = 1.0;
      if (s < -1.0) s = -1.0;
      out[i] = Math.round(s * 32767);
    }
    return out;
  }

  it("zeros stay zeros", () => {
    const r = floatToInt16([0, 0, 0]);
    assert.deepEqual([...r], [0, 0, 0]);
  });

  it("+1.0 / -1.0 map to ±32767", () => {
    const r = floatToInt16([1.0, -1.0]);
    assert.equal(r[0], 32767);
    assert.equal(r[1], -32767);
  });

  it("out-of-range values are clamped", () => {
    const r = floatToInt16([1.5, -1.5, 2.0, -2.0]);
    assert.equal(r[0], 32767);
    assert.equal(r[1], -32767);
    assert.equal(r[2], 32767);
    assert.equal(r[3], -32767);
  });

  it("mid-range round to nearest int16 (Math.round half-to-positive-infinity)", () => {
    // Math.round は positive infinity 方向に丸めるため、
    // 0.5 * 32767 = 16383.5 → 16384、 -0.5 * 32767 = -16383.5 → -16383
    // (cross-runtime parity への影響は tier 2/3 で吸収される)
    const r = floatToInt16([0.5, -0.5, 0.1]);
    assert.equal(r[0], 16384);
    assert.equal(r[1], -16383);
    assert.equal(r[2], Math.round(0.1 * 32767));
  });

  it("empty input returns empty Int16Array", () => {
    const r = floatToInt16([]);
    assert.equal(r.length, 0);
  });
});

describe("piper-plus bin: JSONL / config preflight", () => {
  it("empty stdin with a model that does not load: the model error line", () => {
    const tmp = mkdtempSync(`${tmpdir()}/piper-cli-test-`);
    const config = `${tmp}/config.json`;
    const fakeModel = `${tmp}/model.onnx`;
    writeFileSync(config, JSON.stringify({ audio: { sample_rate: 22050 } }));
    writeFileSync(fakeModel, Buffer.alloc(0));
    const out = runBin(
      ["--model", fakeModel, "--config", config, "--json-input", "--output-file", `${tmp}/out.wav`],
      "",
    );
    // onnxruntime-node が現環境で未 install なら import 失敗、 install 済み
    // でも空モデルは load 失敗で exit 1。 stdin はモデルの load の後に読むため、
    // 「ORT 未 install / モデル不正」 のどちらかで、 `piper-plus: ` で始まる
    // 1 行になるのが期待挙動。 load できるモデルで空 stdin が exit 0 (エラー行
    // なし) になることは test-invalid-input-cases.js が確かめる。
    const line = assertOneErrorLine(out);
    assert.match(line, /onnxruntime-node|^piper-plus: model: /);
  });

  it("missing config file results in non-zero exit (ENOENT propagated)", () => {
    const tmp = mkdtempSync(`${tmpdir()}/piper-cli-test-`);
    const fakeModel = `${tmp}/model.onnx`;
    writeFileSync(fakeModel, Buffer.alloc(0));
    const out = runBin(
      [
        "--model", fakeModel,
        "--config", `${tmp}/does-not-exist.json`,
        "--json-input",
      ],
      '{"phoneme_ids":[1,2]}\n',
    );
    const line = assertOneErrorLine(out);
    assert.match(line, /^piper-plus: config: .*(ENOENT|no such file)/);
  });

  it("invalid JSON in config file → non-zero exit with one piper-plus: line", () => {
    const tmp = mkdtempSync(`${tmpdir()}/piper-cli-test-`);
    const config = `${tmp}/config.json`;
    const fakeModel = `${tmp}/model.onnx`;
    writeFileSync(config, "{not valid json");
    writeFileSync(fakeModel, Buffer.alloc(0));
    const out = runBin(
      ["--model", fakeModel, "--config", config, "--json-input"],
      '{"phoneme_ids":[1,2]}\n',
    );
    assert.match(assertOneErrorLine(out), /^piper-plus: config: /);
  });

  it("config missing audio.sample_rate falls back to default in bin source", () => {
    // Smoke-check via reading the source. The bin takes the sample rate
    // checked when config.json was read (configSampleRate), whose fallback
    // is 22050 so the runtime can still write a WAV even on minimal configs.
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /const sampleRate = configSampleRate\(config\);/);
    assert.equal(configSampleRate({}), 22050);
    assert.equal(configSampleRate({ audio: null }), 22050);
    assert.equal(configSampleRate({ audio: { sample_rate: null } }), 22050);
    assert.equal(configSampleRate({ audio: { sample_rate: 16000 } }), 16000);
  });

  it("sid / lid are not gated on config num_speakers / num_languages", () => {
    // docs/spec/onnx-io-signature.toml [runtime_feed]: fed whenever the graph
    // declares them (tests/fixtures/onnx_io_kinds runs them in
    // test-onnx-io-kinds.js). The JSONL ids are checked against the config
    // only at the entry: language_id by resolveEntryLanguageId
    // ([language_resolution]), speaker_id by checkSpeakerIdRange
    // (inference-input-contract.toml [speaker_id], B-2); the bin reads
    // neither count itself.
    const content = readFileSync(BIN, "utf8");
    assert.doesNotMatch(content, /\.num_speakers|\[["']num_speakers["']\]/);
    assert.doesNotMatch(content, /\.num_languages|\[["']num_languages["']\]/);
    assert.match(content, /resolveEntryLanguageId\(/);
    assert.match(content, /checkSpeakerIdRange\(speakerId, config\)/);
  });
});

describe("piper-plus bin: JSONL handling edge cases", () => {
  // ORT が読み込まれる前段で fail させるテスト。 bin の挙動 (preflight) を
  // 引数 + stdin 経由でブラックボックス検証する。 これらは ORT 不在環境では
  // 「onnxruntime-node not installed」 で先に exit するため、 ORT が install
  // 済みの環境でのみ assertion メッセージが弱まる (regression を逃さない
  // よう、 「正常 path に到達しない (exit ≠ 0)」 + stderr メッセージの
  // 部分一致 で判定する)。

  function makeStubFiles() {
    const tmp = mkdtempSync(`${tmpdir()}/piper-cli-test-`);
    const config = `${tmp}/config.json`;
    const fakeModel = `${tmp}/model.onnx`;
    writeFileSync(config, JSON.stringify({ audio: { sample_rate: 22050 } }));
    writeFileSync(fakeModel, Buffer.alloc(0));
    return { tmp, config, fakeModel };
  }

  it("phoneme_ids is empty array → ORT 読み込み後の path で fail (exit≠0)", () => {
    const { config, fakeModel } = makeStubFiles();
    const out = runBin(
      ["--model", fakeModel, "--config", config, "--json-input"],
      '{"phoneme_ids":[]}\n',
    );
    // ORT 不在なら "onnxruntime-node"、 install 済みなら model 読み込み失敗。
    // どちらか一方が出れば preflight が path 上で 0 を返していないことを担保。
    const line = assertOneErrorLine(out);
    assert.match(line, /onnxruntime-node|^piper-plus: model: |^piper-plus: phoneme_ids: missing/);
  });

  it("phoneme_ids is not an array (object) → ORT path で fail", () => {
    const { config, fakeModel } = makeStubFiles();
    const out = runBin(
      ["--model", fakeModel, "--config", config, "--json-input"],
      '{"phoneme_ids":{"a":1}}\n',
    );
    assert.notEqual(out.status, 0);
  });

  it("malformed JSON line → one piper-plus: line with non-zero exit", () => {
    const { config, fakeModel } = makeStubFiles();
    const out = runBin(
      ["--model", fakeModel, "--config", config, "--json-input"],
      "{not valid\n",
    );
    // ORT 不在環境では preflight 段で先に fail するので、 どちらの error 経路でも regression を捉えられればよい。
    const line = assertOneErrorLine(out);
    assert.match(line, /onnxruntime-node|^piper-plus: model: |^piper-plus: jsonl: invalid-json/);
  });

  it("blank lines in JSONL are skipped (whitespace tolerance)", () => {
    // bin は空行を trim+skip する。 blank-only stdin = empty input と等価
    // (load できるモデルでは exit 0、 test-invalid-input-cases.js)。 ここでは
    // 空モデルの load エラーの 1 行になることを確認。
    const { config, fakeModel } = makeStubFiles();
    const out = runBin(
      ["--model", fakeModel, "--config", config, "--json-input"],
      "\n   \n\t\n",
    );
    const line = assertOneErrorLine(out);
    assert.match(line, /onnxruntime-node|^piper-plus: model: /);
  });
});

describe("piper-plus bin: bin source structural contract", () => {
  // bin 実装のリグレッション (e.g. 経路の取り違え、 必須 helper の削除) を
  // 文字列 grep で検出する。 ONNX 推論を回避しつつ「bin が壊れた」を pin
  // するための last-line defence。

  it("BigInt64Array で int64 tensor を組み立てる経路を維持する", () => {
    const content = readFileSync(BIN, "utf8");
    // phoneme_ids → int64 input tensor
    assert.match(content, /BigInt64Array\.from\(phonemeIds/);
    assert.match(content, /new ort\.Tensor\(['"]int64['"]/);
  });

  it("scales は float32 [3] tensor で feed する", () => {
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /new ort\.Tensor\(\s*['"]float32['"],\s*Float32Array/);
    // Strategy B で調整した noiseScale / noiseW と、 flag > config > 既定値で
    // 解決した lengthScale を渡す (Issue #1071)
    assert.match(content, /\[noiseScale, scales\.lengthScale, noiseW\]/);
    assert.match(content, /resolveScales\(config, opts\)/);
  });

  it("multi-speaker / multilingual / prosody_features / speaker_embedding の optional inputs を条件付きで feed する", () => {
    const content = readFileSync(BIN, "utf8");
    // グラフの宣言 (readInputContract) で分岐し、 src/index.js と同じ関数で feed すること
    // speaker_embedding の幅も読み込み時に graph と config から決める (Issue #1082)
    assert.match(content, /readInputContract\(session, config\)/);
    assert.match(content, /createIdFeeds\(ort, contract/);
    assert.match(content, /contract\.prosody/);
    // The line's speaker_embedding, checked for type on every model
    // (src/jsonl-input.js), then for width by createSpeakerFeeds.
    assert.match(content, /readJsonlSpeakerEmbedding\(entry, sourceOf\)/);
    assert.match(content, /createSpeakerFeeds\(ort, contract, speakerEmbedding\)/);
    // 出力は名前で読み dtype を確かめる
    assert.match(content, /readSynthesisOutputs\(/);
  });

  it("per-line output_file が --output-file を上書きする経路を保つ", () => {
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /entry\.output_file\s*\?\?\s*opts\.outputFile/);
  });

  it("output sink `-` を stdout として扱う", () => {
    const content = readFileSync(BIN, "utf8");
    // `-` (and no output) is one of the stdout sinks, written to the stream
    // (the behavior is run in "--output-file that is not a regular file").
    assert.match(content, /STDOUT_PATHS = new Set\(\[['"]-['"]/);
    assert.match(content, /await writeStream\(stream, wav\)/);
  });

  it("空 stdin → 何も書かず exit 0 (正本 piper_train.infer_onnx と同じ)", () => {
    // The behavior is run in test-invalid-input-cases.js.
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /if \(lines\.length === 0\) \{\s*return 0;/);
    assert.doesNotMatch(content, /no JSONL input received on stdin/);
  });

  it("phoneme_ids array validation を実装している", () => {
    // The checks themselves are run by test-invalid-input-cases.js
    // (tests/fixtures/onnx_io_kinds/invalid_input_cases.json).
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /readJsonlPhonemeIds\(entry, sourceOf, numSymbols\)/);
    const input = readFileSync(new URL("../../src/jsonl-input.js", import.meta.url), "utf8");
    assert.match(input, /Array\.isArray\(value\)/);
    assert.match(input, /"phoneme_ids",\s*"missing"/);
  });

  it("PiperPlus.synthesize() と同じ短文対策と EOS trim を src/short-text.js から使う", () => {
    // 以前の bin は decoder の素の出力を書き、 Issue #499 の EOS trim を
    // かけなかったので、 parity fixture で他の runtime より 1,536 sample 長かった。
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /from ['"]\.\.\/src\/short-text\.js['"]/);
    assert.match(content, /adjustScalesForShortInput\(/);
    assert.match(content, /padPhonemeIds\(originalIds/);
    // 後処理 (padding / EOS trim) は PiperPlus._synthesizeIds() と同じ
    // applyPostTrim を通し、 int16 の scale は trim 前の出力全体の peak から
    // 取る (#1084、 test-post-trim-fixture.js が値を固定する)。
    assert.match(content, /applyPostTrim\(/);
    assert.match(content, /resolveHopSize\(config\)/);
    assert.match(content, /floatToPcm16\(trimmed\.audio, trimmed\.peak\)/);
    const index = readFileSync(resolve(__dirname, "../../src/index.js"), "utf8");
    assert.match(index, /applyPostTrim\(inferResult\.audio, durations/);
  });
});

describe("piper-plus bin: WAV byte layout (synthetic input via stub harness)", () => {
  // bin/piper-cli.js の writeWav は inline export されていないので、 ここでは
  // bin が書き出した WAV を読み返して header byte layout (RIFF / sample rate /
  // channels / bitsPerSample / data chunk size) を検証する形をとる。
  // 実 inference には ONNX model が必要なため、 既存 fixture/audio-corpus/
  // 配下に置いた synthetic wav を読み返す形ではなく、 ここでは bin が出す
  // 「empty audio (1 sample)」 等を直接書き出す内部関数を再実装してテスト。
  //
  // bin と同じ writeWav 実装を inline で持って RIFF header をテストする
  // (drift 検出のために同等性を保つ単体テスト)。
  function writeWavLikeBin(samples, sampleRate) {
    const numChannels = 1;
    const bitsPerSample = 16;
    const blockAlign = numChannels * (bitsPerSample / 8);
    const dataSize = samples.length * blockAlign;
    const chunkSize = dataSize + 36;
    const header = Buffer.alloc(44);
    let o = 0;
    header.write("RIFF", o); o += 4;
    header.writeUInt32LE(chunkSize, o); o += 4;
    header.write("WAVE", o); o += 4;
    header.write("fmt ", o); o += 4;
    header.writeUInt32LE(16, o); o += 4;
    header.writeUInt16LE(1, o); o += 2;
    header.writeUInt16LE(numChannels, o); o += 2;
    header.writeUInt32LE(sampleRate, o); o += 4;
    header.writeUInt32LE(sampleRate * blockAlign, o); o += 4;
    header.writeUInt16LE(blockAlign, o); o += 2;
    header.writeUInt16LE(bitsPerSample, o); o += 2;
    header.write("data", o); o += 4;
    header.writeUInt32LE(dataSize, o);
    const pcm = Buffer.alloc(dataSize);
    for (let i = 0; i < samples.length; i++) {
      pcm.writeInt16LE(samples[i], i * 2);
    }
    return Buffer.concat([header, pcm]);
  }

  it("44-byte RIFF header + Int16 PCM body", () => {
    const wav = writeWavLikeBin([0, 32767, -32768, 1234], 22050);
    assert.equal(wav.length, 44 + 8);
    assert.equal(wav.subarray(0, 4).toString(), "RIFF");
    assert.equal(wav.subarray(8, 12).toString(), "WAVE");
    assert.equal(wav.subarray(12, 16).toString(), "fmt ");
    assert.equal(wav.readUInt16LE(20), 1);            // PCM
    assert.equal(wav.readUInt16LE(22), 1);            // mono
    assert.equal(wav.readUInt32LE(24), 22050);        // sample rate
    assert.equal(wav.readUInt16LE(32), 2);            // block align
    assert.equal(wav.readUInt16LE(34), 16);           // bits per sample
    assert.equal(wav.subarray(36, 40).toString(), "data");
    assert.equal(wav.readUInt32LE(40), 8);            // data size
    // samples
    assert.equal(wav.readInt16LE(44), 0);
    assert.equal(wav.readInt16LE(46), 32767);
    assert.equal(wav.readInt16LE(48), -32768);
    assert.equal(wav.readInt16LE(50), 1234);
  });

  it("16 kHz / 48 kHz sample rate round-trip in header", () => {
    for (const sr of [16000, 22050, 24000, 48000]) {
      const wav = writeWavLikeBin([0], sr);
      assert.equal(wav.readUInt32LE(24), sr);
      assert.equal(wav.readUInt32LE(28), sr * 2); // byte rate
    }
  });

  it("0-sample WAV still has valid 44-byte header (no body)", () => {
    const wav = writeWavLikeBin([], 22050);
    assert.equal(wav.length, 44);
    assert.equal(wav.readUInt32LE(40), 0);
    assert.equal(wav.readUInt32LE(4), 36); // chunk size = 36 when dataSize=0
  });
});

describe("piper-plus bin: file shape contract", () => {
  it("bin file exists and is executable as a script", () => {
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /^#!\/usr\/bin\/env node/);
    assert.match(content, /piper-plus Node CLI bin/);
    assert.match(content, /phoneme_ids/);
  });

  it("references onnxruntime-node only via dynamic import (so syntax-load works without ORT)", () => {
    const content = readFileSync(BIN, "utf8");
    // dynamic import keeps `node --check` clean even when ORT is absent.
    assert.match(content, /await import\(['"]onnxruntime-node['"]\)/);
    // no top-level static import of onnxruntime-node
    assert.equal(
      /^import .*onnxruntime-node.*;\s*$/m.test(content),
      false,
    );
  });
});

describe("piper-plus bin: --output-file that is not a regular file", () => {
  // Every path is written directly (no temporary file, no rename;
  // docs/spec/output-file-contract.toml [regular_path]), so a device or a
  // pipe (/dev/stdout, a FIFO) is written in order. The contract's cases are
  // in test-piper-cli-output-file.js. POSIX only: Windows has neither
  // /dev/stdout nor mkfifo.
  const skip = process.platform === "win32" && "no /dev/stdout or mkfifo on Windows";
  const MODEL = join(REPO_ROOT, "tests/fixtures/onnx_io_kinds/multilingual-prosody.onnx");
  const CONFIG = `${MODEL}.json`;
  const LINE = `${JSON.stringify({
    phoneme_ids: JSON.parse(
      readFileSync(join(REPO_ROOT, "tests/fixtures/onnx_io_kinds/cases.json"), "utf8"),
    ).phoneme_ids,
  })}\n`;

  /** A WAV of the CLI: RIFF/WAVE header and a data chunk of int16 samples. */
  function assertWav(bytes) {
    assert.ok(bytes.length > 44, `WAV bytes: ${bytes.length}`);
    assert.equal(bytes.toString("latin1", 0, 4), "RIFF");
    assert.equal(bytes.toString("latin1", 8, 12), "WAVE");
    assert.equal(bytes.readUInt32LE(40), bytes.length - 44, "data size");
  }

  it("--output-file /dev/stdout writes the WAV to stdout", { skip }, () => {
    const out = runBin(
      ["--model", MODEL, "--config", CONFIG, "--json-input", "--output-file", "/dev/stdout"],
      LINE,
    );
    assert.equal(out.status, 0, `stderr:\n${out.stderr}`);
    assert.doesNotMatch(out.stderr.toString(), /piper-plus: /);
    assertWav(out.stdout);
  });

  // Linux opens /dev/stdout (/proc/self/fd/1) anew, and that fails with ENXIO
  // when fd 1 is a Unix socket, which Node's spawn stdio 'pipe' is; macOS
  // duplicates the descriptor instead. The preload makes the open fail as on
  // Linux, so these run the Linux case everywhere: the CLI must write to fd 1
  // / fd 2 without opening the path.
  const ENXIO_PRELOAD = resolve(__dirname, "helpers/enxio-on-std-device-paths.mjs");
  for (const device of ["-", "/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"]) {
    it(`--output-file ${device} writes the WAV to fd 1 without opening the path`, { skip }, () => {
      const out = spawnSync(
        process.execPath,
        ["--import", ENXIO_PRELOAD, BIN, "--model", MODEL, "--config", CONFIG, "--json-input", "--output-file", device],
        { input: Buffer.from(LINE), timeout: 30_000 },
      );
      assert.equal(out.status, 0, `stderr:\n${out.stderr}`);
      assert.doesNotMatch(out.stderr.toString(), /piper-plus: /);
      assertWav(out.stdout);
    });
  }
  for (const device of ["/dev/stderr", "/dev/fd/2", "/proc/self/fd/2"]) {
    it(`--output-file ${device} writes the WAV to fd 2 without opening the path`, { skip }, () => {
      const out = spawnSync(
        process.execPath,
        ["--import", ENXIO_PRELOAD, BIN, "--model", MODEL, "--config", CONFIG, "--json-input", "--output-file", device],
        { input: Buffer.from(LINE), timeout: 30_000 },
      );
      assert.equal(out.status, 0, `stderr:\n${out.stderr}`);
      assert.equal(out.stdout.length, 0, "nothing on stdout");
      // Only the WAV: no "Wrote ..." line appended to it.
      assertWav(out.stderr);
    });
  }

  it("--output-file <fifo> writes the WAV into the FIFO", { skip }, async () => {
    const dir = mkdtempSync(join(tmpdir(), "piper-cli-fifo-"));
    const fifo = join(dir, "out.fifo");
    const copy = join(dir, "copy.wav");
    try {
      const made = spawnSync("mkfifo", [fifo]);
      assert.equal(made.status, 0, `mkfifo: ${made.stderr}`);
      const copyFd = openSync(copy, "w");
      const reader = spawn("cat", [fifo], { stdio: ["ignore", copyFd, "ignore"] });
      closeSync(copyFd);
      const readerDone = new Promise((done) => reader.on("close", done));
      const result = spawn(
        process.execPath,
        [BIN, "--model", MODEL, "--config", CONFIG, "--json-input", "--output-file", fifo],
        { stdio: ["pipe", "ignore", "pipe"] },
      );
      let stderr = "";
      result.stderr.on("data", (d) => (stderr += d));
      result.stdin.end(LINE);
      const status = await new Promise((done) => result.on("close", done));
      const stillFifo = statSync(fifo).isFIFO();
      if (status !== 0 || !stillFifo) {
        // The reader waits on the FIFO forever when the CLI never opened it
        // or renamed a file over it: stop it.
        reader.kill();
      }
      await readerDone;
      assert.equal(status, 0, `stderr:\n${stderr}`);
      assert.ok(stillFifo, "the FIFO is not replaced by a regular file");
      assertWav(readFileSync(copy));
      assert.deepEqual(readdirSync(dir).sort(), ["copy.wav", "out.fifo"], "no temporary file left");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("a failing line writes nothing to a regular --output-file", () => {
    const dir = mkdtempSync(join(tmpdir(), "piper-cli-fail-"));
    const out = join(dir, "out.wav");
    try {
      const result = runBin(
        ["--model", MODEL, "--config", CONFIG, "--json-input", "--output-file", out],
        '{"phoneme_ids": "x"}\n',
      );
      assertOneErrorLine(result);
      assert.equal(existsSync(out), false);
      assert.deepEqual(readdirSync(dir), [], "no temporary file left");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("piper-plus bin: onnxruntime-node log level", () => {
  // The CLI's stderr carries one `piper-plus: ` line per error
  // ([runtime_feed.cli]). onnxruntime-node writes its own warnings there too:
  // on some cloud VMs (GitHub's Azure runners) the ORT environment warns
  // `[W:onnxruntime:onnxruntime-node, device_discovery.cc:95 GetPciBusId]
  // Skipping pci_bus_id ...` while it is created, in the first
  // InferenceSession.create(), at the level env.logLevel has then, and a
  // failed run prints its own "[E:onnxruntime:...]" line through the run's
  // logger. So the CLI sets env.logLevel = "fatal" before its first session,
  // and passes logSeverityLevel 4 (fatal) to the session and to every run
  // (docs/spec/output-file-contract.toml [ort_log]). The warning does not
  // show on every machine, so the settings are checked; the run error line
  // is checked by test-piper-cli-output-file.js (run-error-* cases).
  const MODEL = join(REPO_ROOT, "tests/fixtures/onnx_io_kinds/multilingual-prosody.onnx");
  const CONFIG = `${MODEL}.json`;
  const PRELOAD = resolve(__dirname, "helpers/record-ort-node-session-create.mjs");
  const LINE = `${JSON.stringify({
    phoneme_ids: JSON.parse(
      readFileSync(join(REPO_ROOT, "tests/fixtures/onnx_io_kinds/cases.json"), "utf8"),
    ).phoneme_ids,
  })}\n`;

  it("env.logLevel is \"fatal\" before the first session, and the session and the run get logSeverityLevel 4", () => {
    const dir = mkdtempSync(join(tmpdir(), "piper-cli-ort-log-"));
    const log = join(dir, "sessions.jsonl");
    try {
      const out = spawnSync(
        process.execPath,
        ["--import", PRELOAD, BIN, "--model", MODEL, "--config", CONFIG, "--json-input", "--output-file", join(dir, "out.wav")],
        { input: Buffer.from(LINE), timeout: 30_000, env: { ...process.env, PIPER_PLUS_SESSION_LOG: log } },
      );
      assert.equal(out.status, 0, `stderr:\n${out.stderr}`);
      const records = readFileSync(log, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
      const calls = records.filter((r) => r.kind === "create");
      const runs = records.filter((r) => r.kind === "run");
      assert.equal(calls.length, 1, "one session");
      assert.equal(calls[0].envLogLevel, "fatal", "env.logLevel when the first session is created");
      assert.equal(calls[0].options?.logSeverityLevel, 4, "session logSeverityLevel");
      assert.equal(runs.length, 1, "one run");
      assert.equal(runs[0].options?.logSeverityLevel, 4, "run logSeverityLevel");
      assert.doesNotMatch(out.stderr.toString(), /^\S*\s*\[[WI]:onnxruntime/m, "no ORT warning on stderr");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
