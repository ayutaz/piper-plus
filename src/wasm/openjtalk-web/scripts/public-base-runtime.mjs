/** Real ORT Web WASM + PiperPlus inference; shared IDs deliberately bypass G2P. */
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { resolve, join, dirname } from "node:path";
import { createHash } from "node:crypto";
import * as ort from "onnxruntime-web";
import { PiperPlus } from "../src/index.js";
import { floatToPcm16 } from "../src/audio-result.js";

const workspace = resolve(process.argv[2]);
const config = JSON.parse(readFileSync(join(workspace, "base.onnx.json"), "utf8"));
const record = JSON.parse(readFileSync(join(workspace, "inputs.json"), "utf8"));
const cases = JSON.parse(readFileSync(join(workspace, "cases.json"), "utf8"));
const outputDir = join(workspace, "wasm");
mkdirSync(outputDir);
ort.env.wasm.numThreads = 1;
const piper = new PiperPlus();
piper._ort = ort;

/** Load one model into the PiperPlus instance (the input contract follows the session). */
async function load(modelPath, modelConfig) {
  if (piper._session) {
    await piper._session.release();
    piper._session = null;
  }
  piper._config = modelConfig;
  piper._session = await ort.InferenceSession.create(readFileSync(modelPath), {
    executionProviders: ["wasm"],
  });
}

/** Synthesize one case into `outputDir/<rel>`; returns its report entry. */
async function synthesize(entry, modelConfig, rel) {
  const sampleRate = modelConfig.audio.sample_rate;
  // _synthesizeIds is PiperVoice.synthesize_ids_to_raw: Strategy A / B and
  // the Issue #499 EOS-region trim. _infer alone left that region in, so the
  // WASM WAVs were 512-5632 frames longer than the native ones.
  const { audio, peak: outputPeak } = await piper._synthesizeIds(entry.phoneme_ids, entry.prosody_features, {
    language: entry.language,
    speakerEmbedding: entry.speaker_embedding ? Float32Array.from(entry.speaker_embedding) : undefined,
    noiseScale: 0,
    noiseW: 0,
    lengthScale: 1,
  });
  if (!audio.every(Number.isFinite) || !audio.some((x) => x !== 0) ||
      audio.length < sampleRate / 10) {
    throw new Error(`Invalid WASM audio: ${entry.key}`);
  }
  const wav = Buffer.alloc(44 + audio.length * 2);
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
  wav.writeUInt32LE(audio.length * 2, 40);
  let squareSum = 0;
  let peak = 0;
  // The int16 conversion of AudioResult.toWav(): peak-normalized by the
  // peak of the whole model output (before the trim), as the native
  // runtimes write it (#1084).
  const pcm = floatToPcm16(audio, outputPeak);
  for (let i = 0; i < pcm.length; i++) {
    const sample = pcm[i];
    wav.writeInt16LE(sample, 44 + i * 2);
    squareSum += sample * sample;
    peak = Math.max(peak, Math.abs(sample));
  }
  mkdirSync(dirname(join(outputDir, rel)), { recursive: true });
  writeFileSync(join(outputDir, rel), wav);
  return {
    key: entry.key,
    status: "ok",
    wav: rel,
    sha256: createHash("sha256").update(wav).digest("hex"),
    frames: audio.length,
    sample_rate: sampleRate,
    seconds: audio.length / sampleRate,
    rms: Math.sqrt(squareSum / audio.length) / 32768,
    peak: peak / 32768,
    raw_float_finite: true,
  };
}

const results = [];
const publicModels = {};
const failures = [];
try {
  await load(join(workspace, "base.onnx"), config);
  for (const entry of cases) {
    const result = await synthesize(entry, config, `${entry.key}.wav`);
    results.push({ ...result, wav: `${entry.key}.wav`, language: entry.language });
  }
  if (results[0].sha256 !== results.at(-2).sha256) {
    throw new Error("Zero-noise WASM inference was not repeatable");
  }
  if (results[0].sha256 === results.at(-1).sha256) {
    throw new Error("Changing the speaker embedding had no effect in WASM");
  }
  // The public models (a push to dev and a dispatch, inputs.json
  // public_models): a failed case is recorded and the rest still run, so
  // summarize gives every model its own verdict; the process fails after
  // the report is written.
  for (const [name, info] of Object.entries(record.public_models ?? {})) {
    const folder = join(workspace, "public", name);
    const modelConfig = JSON.parse(readFileSync(join(folder, "model.onnx.json"), "utf8"));
    const modelCases = JSON.parse(readFileSync(join(folder, "cases.json"), "utf8"));
    const entries = [];
    let loaded = true;
    try {
      await load(join(folder, "model.onnx"), modelConfig);
    } catch (error) {
      loaded = false;
      failures.push(`${name}: load: ${error.message}`);
    }
    for (const entry of modelCases) {
      if (!loaded) {
        entries.push({ key: entry.key, status: "failed", reason: "the model did not load" });
        continue;
      }
      if (entry.speaker_id !== undefined && entry.speaker_id !== 0) {
        // PiperPlus has no speaker id in its synthesis API: a declared sid
        // is fed 0 (index.js _buildFeeds). docs/spec/feature-matrix.toml
        // speaker_select records the gap; skipped is not a pass.
        entries.push({
          key: entry.key,
          status: "skipped",
          reason: "WASM synthesis API cannot select speaker_id (feature-matrix speaker_select gap)",
        });
        continue;
      }
      try {
        entries.push(await synthesize(entry, modelConfig, `public/${name}/${entry.key}.wav`));
      } catch (error) {
        entries.push({ key: entry.key, status: "failed", reason: String(error.message).slice(-2000) });
        failures.push(`${name}/${entry.key}: ${error.message}`);
      }
    }
    publicModels[name] = {
      repo: info.repo,
      revision: info.revision,
      model_sha256: info.model_sha256,
      config_sha256: info.config_sha256,
      variant: info.variant,
      cases: entries,
    };
  }
} finally {
  if (piper._session) {
    await piper._session.release();
  }
}
const report = {
  ...record,
  runtime: "wasm",
  provider: "ORT Web WASM (Node host, one thread); browser UI and native G2P not tested",
  ort_version: ort.env.versions.web,
  cases: results,
  conditioning_changes_audio: true,
};
delete report.public_models;
if (Object.keys(publicModels).length) {
  report.public_models = publicModels;
}
writeFileSync(join(outputDir, "report.json"), `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report));
if (failures.length) {
  throw new Error(`wasm: public model cases failed: ${failures.join("; ")}`);
}
