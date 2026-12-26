/**
 * RMS silence trim (Strategy A fallback when the model gives no durations)
 * against the cross-runtime fixture tests/fixtures/short_text/rms_trim_cases.json
 * (#1084).
 *
 * The canonical trim is `_trim_silence` of src/python_run/piper_plus/voice.py:
 * it reads the peak-normalised int16 audio, uses non-overlapping 256-sample
 * windows from 0 and drops the remainder, and a window is sound when its RMS
 * of `s / 32768.0` is above 0.01.
 *
 * - `rmsTrimRange(pcm16)` must return [expected_start, expected_end) for the
 *   fixture's int16 audio.
 * - `trimSilence(float)` decides on the int16 values that floatToPcm16 would
 *   write and cuts the float audio. The float input is value * 0.01 / 32767,
 *   so its peak is at most 0.01, the scale is 32767 / 0.01, and the int16
 *   values come back as the fixture's values (a one-step difference does not
 *   change any case).
 * - `PiperPlus._synthesizeIds` with `_infer` giving no durations trims a
 *   padded (short) input the same way.
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

import * as shortText from "../../src/short-text.js";
import { PiperPlus } from "../../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const FIXTURE_PATH = resolve(
  __dirname,
  "../../../../../tests/fixtures/short_text/rms_trim_cases.json"
);
const fixture = JSON.parse(readFileSync(FIXTURE_PATH, "utf-8"));

/** The fixture's int16 values, run by run. */
function expandRuns(runs) {
  const values = [];
  for (const [count, value] of runs) {
    for (let i = 0; i < count; i++) {
      values.push(value);
    }
  }
  return values;
}

function int16Audio(testCase) {
  const audio = Int16Array.from(expandRuns(testCase.runs));
  assert.strictEqual(audio.length, testCase.length, `${testCase.name}: runs total`);
  return audio;
}

function floatAudio(testCase) {
  const audio = Float32Array.from(expandRuns(testCase.runs), (v) => (v * 0.01) / 32767);
  assert.strictEqual(audio.length, testCase.length, `${testCase.name}: runs total`);
  return audio;
}

function assertSameSamples(actual, expected, name) {
  assert.strictEqual(actual.length, expected.length, `${name}: length`);
  assert.deepStrictEqual(Array.from(actual), Array.from(expected), `${name}: samples`);
}

describe("rms_trim_cases.json — fixture header matches short-text.js", () => {
  it("threshold, window, min_samples and the int16 divisor", () => {
    assert.strictEqual(fixture.schema_version, 1);
    assert.strictEqual(fixture.threshold_rms, 0.01);
    assert.strictEqual(fixture.window_size, 256);
    assert.strictEqual(fixture.min_samples, 2205);
    assert.strictEqual(fixture.int16_divisor, 32768);
    assert.strictEqual(fixture.rms_window, "non_overlapping_drop_remainder");
    assert.ok(fixture.cases.length > 0);
  });
});

describe("rmsTrimRange(pcm16) — fixture cases", () => {
  for (const testCase of fixture.cases) {
    it(testCase.name, () => {
      assert.strictEqual(typeof shortText.rmsTrimRange, "function", "rmsTrimRange exported");
      const range = shortText.rmsTrimRange(int16Audio(testCase));
      assert.deepStrictEqual(range, [testCase.expected_start, testCase.expected_end]);
    });
  }
});

describe("trimSilence(float) — fixture cases (judged on peak-normalised int16)", () => {
  for (const testCase of fixture.cases) {
    it(testCase.name, () => {
      const audio = floatAudio(testCase);
      const result = shortText.trimSilence(audio);
      assertSameSamples(
        result,
        audio.subarray(testCase.expected_start, testCase.expected_end),
        testCase.name
      );
    });
  }

  it("the decision does not depend on the model's output level", () => {
    // The same shape at two output levels: peak normalisation makes them
    // the same int16 audio, so the kept range is the same.
    const testCase = fixture.cases.find((c) => c.name === "leading_and_trailing_silence");
    const values = expandRuns(testCase.runs);
    const peak = Math.max(...values.map(Math.abs));
    for (const level of [0.02, 0.9]) {
      const audio = Float32Array.from(values, (v) => (v / peak) * level);
      const result = shortText.trimSilence(audio);
      assertSameSamples(
        result,
        audio.subarray(testCase.expected_start, testCase.expected_end),
        `level ${level}`
      );
    }
  });
});

describe("PiperPlus._synthesizeIds — padded input without durations uses the RMS trim", () => {
  function makePiper(audio) {
    const piper = new PiperPlus();
    piper._config = { audio: { sample_rate: 22050, hop_size: 256 } };
    piper._infer = async () => ({ audio, durations: null });
    return piper;
  }

  // BOS + 5 body ids + EOS = 7 ids: shorter than MIN_PHONEME_IDS (15) with a
  // body of at least MIN_BODY_FOR_STRATEGY_A (3), so Strategy A pads it.
  const phonemeIds = [1, 10, 11, 12, 13, 14, 2];
  const options = { noiseScale: 0.667, lengthScale: 1, noiseW: 0.8, language: "ja" };

  it("the padding fires for these ids", () => {
    assert.ok(phonemeIds.length < shortText.MIN_PHONEME_IDS);
    assert.strictEqual(shortText.padPhonemeIds(phonemeIds, null).wasPadded, true);
  });

  for (const testCase of fixture.cases) {
    it(testCase.name, async () => {
      const audio = floatAudio(testCase);
      const { audio: out } = await makePiper(audio)._synthesizeIds(phonemeIds, null, options);
      assertSameSamples(
        out,
        audio.subarray(testCase.expected_start, testCase.expected_end),
        testCase.name
      );
    });
  }
});
