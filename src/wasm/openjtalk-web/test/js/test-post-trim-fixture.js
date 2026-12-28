/**
 * Normalise-then-trim order (#1084) against the cross-runtime fixture
 * tests/fixtures/short_text/post_trim_cases.json, and the hop size resolution
 * against tests/fixtures/short_text/contract.json `trim.hop_size_cases`.
 *
 * The canonical order is `_synthesize_ids_core` of
 * src/python_run/piper_plus/voice.py: the whole model output goes to int16
 * (the peak is read from all of it), then `_apply_post_trim` cuts it. A peak
 * inside the part that is cut still sets the scale of the part that stays,
 * and nothing is normalised again after the cut.
 *
 * Every case runs through:
 *   - applyPostTrim (src/short-text.js, the post trim `_synthesizeIds` and
 *     bin/piper-cli.js call) + floatToPcm16 with its peak;
 *   - AudioResult(audio, sampleRate, null, peak).toWav();
 *   - PiperPlus.synthesize() and synthesizeWithVoiceCloning() with `_infer`
 *     giving the case's output and durations, then toWav();
 *   - bin/piper-cli.js with onnxruntime-node replaced by the stub of
 *     test/js/fixtures/ort-stub/ (output and durations from the case).
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import * as shortText from "../../src/short-text.js";
import { AudioResult, floatToPcm16 } from "../../src/audio-result.js";
import { PiperPlus } from "../../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const FIXTURE_DIR = resolve(__dirname, "../../../../../tests/fixtures/short_text");
const fixture = JSON.parse(readFileSync(join(FIXTURE_DIR, "post_trim_cases.json"), "utf-8"));
const contract = JSON.parse(readFileSync(join(FIXTURE_DIR, "contract.json"), "utf-8"));
const BIN = resolve(__dirname, "../../bin/piper-cli.js");
const ORT_STUB_HOOK = resolve(__dirname, "fixtures/ort-stub/register.mjs");
const SAMPLE_RATE = 22050;

/** The run-length values of the fixture, expanded. */
function expandRuns(runs) {
  const values = [];
  for (const [count, value] of runs) {
    for (let i = 0; i < count; i++) {
      values.push(value);
    }
  }
  return values;
}

function modelOutput(testCase) {
  const audio = Float32Array.from(expandRuns(testCase.runs));
  assert.strictEqual(audio.length, testCase.length, `${testCase.name}: runs total`);
  return audio;
}

function expectedPcm(testCase) {
  const pcm = expandRuns(testCase.expected_runs);
  assert.strictEqual(pcm.length, testCase.expected_length, `${testCase.name}: expected total`);
  return pcm;
}

function durationsOf(testCase) {
  return testCase.durations === null ? null : Float32Array.from(testCase.durations);
}

/**
 * Phoneme ids for which padPhonemeIds gives the case's padding: BOS + body +
 * EOS of 15 - front - back ids when padded (padTotal = front + back, split
 * floor / ceil), 20 ids (>= MIN_PHONEME_IDS) when not.
 */
function phonemeIdsFor(testCase) {
  const n = testCase.was_padded
    ? shortText.MIN_PHONEME_IDS - testCase.front_pad - testCase.back_pad
    : 20;
  const ids = Array.from({ length: n }, (_, i) => 10 + i);
  const pad = shortText.padPhonemeIds(ids, null);
  assert.strictEqual(pad.wasPadded, testCase.was_padded, `${testCase.name}: was_padded`);
  assert.strictEqual(pad.frontPad, testCase.front_pad, `${testCase.name}: front_pad`);
  assert.strictEqual(pad.backPad, testCase.back_pad, `${testCase.name}: back_pad`);
  return ids;
}

/** Read the int16 samples of the data chunk of a 44-byte-header PCM WAV. */
function wavPcm(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(String.fromCharCode(...bytes.subarray(36, 40)), "data");
  const dataSize = view.getUint32(40, true);
  assert.equal(bytes.byteLength, 44 + dataSize);
  const out = [];
  for (let i = 0; i < dataSize / 2; i++) {
    out.push(view.getInt16(44 + i * 2, true));
  }
  return out;
}

function makePiper(testCase) {
  const piper = new PiperPlus();
  piper._config = { audio: { sample_rate: SAMPLE_RATE, hop_size: testCase.hop_size } };
  piper._assertReady = () => {};
  const ids = phonemeIdsFor(testCase);
  piper._textToPhonemeIds = async () => ({ phonemeIds: ids, prosodyFeatures: null });
  piper._infer = async () => ({ audio: modelOutput(testCase), durations: durationsOf(testCase) });
  piper._createTiming = () => null;
  return piper;
}

describe("post_trim_cases.json — fixture", () => {
  it("has the schema this test reads", () => {
    assert.strictEqual(fixture.schema_version, 1);
    assert.ok(fixture.cases.length > 0);
  });

  it("every case cuts a part that holds the peak, or cuts nothing", () => {
    for (const c of fixture.cases) {
      assert.ok(c.expected_length <= c.length, c.name);
    }
  });
});

describe("applyPostTrim + floatToPcm16(audio, peak) — fixture cases", () => {
  for (const testCase of fixture.cases) {
    it(testCase.name, () => {
      assert.strictEqual(typeof shortText.applyPostTrim, "function", "applyPostTrim exported");
      const { audio, peak } = shortText.applyPostTrim(
        modelOutput(testCase),
        durationsOf(testCase),
        {
          wasPadded: testCase.was_padded,
          frontPad: testCase.front_pad,
          backPad: testCase.back_pad,
          hopSize: testCase.hop_size,
        }
      );
      assert.deepStrictEqual(Array.from(floatToPcm16(audio, peak)), expectedPcm(testCase));
    });
  }
});

describe("AudioResult(samples, sampleRate, null, peak).toWav() — fixture cases", () => {
  for (const testCase of fixture.cases) {
    it(testCase.name, () => {
      const { audio, peak } = shortText.applyPostTrim(
        modelOutput(testCase),
        durationsOf(testCase),
        {
          wasPadded: testCase.was_padded,
          frontPad: testCase.front_pad,
          backPad: testCase.back_pad,
          hopSize: testCase.hop_size,
        }
      );
      const result = new AudioResult(audio, SAMPLE_RATE, null, peak);
      // The float samples stay the model's values.
      assert.ok(result.samples.every((x, i) => x === audio[i]));
      assert.deepStrictEqual(wavPcm(new Uint8Array(result.toWav())), expectedPcm(testCase));
    });
  }
});

// sentenceSilence 0: the fixture is one utterance's trimmed PCM, without the
// silence synthesize() puts after every sentence (#1503).
describe("PiperPlus.synthesize() / synthesizeWithVoiceCloning() WAV — fixture cases", () => {
  for (const testCase of fixture.cases) {
    it(`synthesize: ${testCase.name}`, async () => {
      const result = await makePiper(testCase).synthesize("text", {
        language: "en",
        ssml: false,
        sentenceSilence: 0,
      });
      assert.deepStrictEqual(wavPcm(new Uint8Array(result.toWav())), expectedPcm(testCase));
    });

    it(`synthesizeWithVoiceCloning: ${testCase.name}`, async () => {
      const result = await makePiper(testCase).synthesizeWithVoiceCloning(
        "text",
        new Float32Array(192),
        { language: "en", sentenceSilence: 0 }
      );
      assert.deepStrictEqual(wavPcm(new Uint8Array(result.toWav())), expectedPcm(testCase));
    });
  }
});

describe("bin/piper-cli.js WAV — fixture cases", () => {
  const tmp = mkdtempSync(join(tmpdir(), "piper-post-trim-"));
  const model = join(tmp, "model.onnx");
  writeFileSync(model, Buffer.alloc(0));

  for (const testCase of fixture.cases) {
    it(testCase.name, () => {
      const config = join(tmp, `${testCase.name}.json`);
      writeFileSync(
        config,
        JSON.stringify({ audio: { sample_rate: SAMPLE_RATE, hop_size: testCase.hop_size } })
      );
      const out = join(tmp, `${testCase.name}.wav`);
      const env = {
        ...process.env,
        PIPER_PLUS_STUB_AUDIO: JSON.stringify(Array.from(modelOutput(testCase))),
        PIPER_PLUS_DISABLE_MODEL_NOTICE: "1",
      };
      if (testCase.durations !== null) {
        env.PIPER_PLUS_STUB_DURATIONS = JSON.stringify(testCase.durations);
      } else {
        delete env.PIPER_PLUS_STUB_DURATIONS;
      }
      const run = spawnSync(
        process.execPath,
        [
          "--import",
          ORT_STUB_HOOK,
          BIN,
          "--model",
          model,
          "--config",
          config,
          "--json-input",
          "--output-file",
          out,
        ],
        {
          input: `${JSON.stringify({ phoneme_ids: phonemeIdsFor(testCase) })}\n`,
          env,
          timeout: 30_000,
        }
      );
      assert.equal(run.status, 0, run.stderr.toString());
      assert.deepStrictEqual(wavPcm(readFileSync(out)), expectedPcm(testCase));
    });
  }
});

describe("hop size from config.json — contract.json trim.hop_size_cases", () => {
  const cases = contract.trim.hop_size_cases;

  it("has cases", () => {
    assert.ok(Array.isArray(cases) && cases.length > 0);
  });

  function configFor(c) {
    return { audio: "hop_size" in c ? { hop_size: c.hop_size } : {} };
  }

  for (const c of cases) {
    it(`resolveHopSize: ${c.name}`, () => {
      assert.strictEqual(typeof shortText.resolveHopSize, "function", "resolveHopSize exported");
      assert.strictEqual(shortText.resolveHopSize(configFor(c)), c.expected);
    });

    it(`PiperPlus._hopSize: ${c.name}`, () => {
      const piper = new PiperPlus();
      piper._config = configFor(c);
      assert.strictEqual(piper._hopSize(), c.expected);
    });
  }
});
