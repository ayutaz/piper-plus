/**
 * One inference's phoneme timing points into the audio the caller receives
 * for it, after the post-trim (Issue #1447,
 * docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset]):
 *
 * - The cursor walk runs over the ids the model was fed (after Strategy A
 *   padding, `[BOS, PAD x front, body, PAD x back, EOS]`) paired one to one
 *   with its durations. PAD / BOS / EOS advance the cursor but give no entry.
 * - Every entry of the inference is shifted by
 *   (unit_offset_samples - front_trim_samples) / sample_rate * 1000 ms, where
 *   front_trim_samples is what the durations-based post-trim cut from the
 *   START of the inference's audio (0 when only the tail is cut).
 *
 * Before the fix, PiperPlus paired the pre-padding ids with the first
 * len(ids) durations (each body phoneme got the duration of the slot `front`
 * places earlier) and walked from the start of the untrimmed model audio.
 *
 * The cases (tests/fixtures/phoneme_timing/post_trim_offset_cases.json) are
 * computed from the contract's formula, independently of any runtime. They
 * are fed through the public entry point `PiperPlus.synthesize()` with a fake
 * ORT session that returns the case's durations and model audio of
 * `expected.model_audio_samples` samples. WASM has no Strategy C, so a case's
 * `unit_offset_samples` (the audio handed over before the inference) is made
 * by a preceding sentence of exactly that many samples that yields no timing
 * entries (all its body ids are PAD) and is not trimmed (EOS duration 0).
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { PiperPlus } from "../../src/index.js";

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "..", "..");
const FIXTURE = JSON.parse(
  readFileSync(
    join(REPO_ROOT, "tests", "fixtures", "phoneme_timing", "post_trim_offset_cases.json"),
    "utf8"
  )
);
const TOLERANCE_MS = FIXTURE.tolerance_ms;

// The preceding sentence: 15 ids (not padded), body all PAD (no entries).
const FILLER_TEXT = "Zz.";
const FILLER_IDS = [1, ...new Array(13).fill(0), 2];
const CASE_TEXT = "Aa.";

/** The model audio of a case: distinct per sample, so the kept slice is visible. */
function modelAudio(n) {
  const audio = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    audio[i] = ((i % 1000) + 1) / 2000;
  }
  return audio;
}

/**
 * A PiperPlus wired as `_init()` wires it. Every non-special id gets the
 * token `p<id>` in phoneme_id_map, so an entry's token gives back its id.
 */
function makePiper(testCase) {
  const { inputs, expected } = testCase;
  const runs = [];
  const phonemeIdMap = { _: [0], "^": [1], $: [2] };
  for (const id of inputs.phoneme_ids) {
    if (id > 2) {
      phonemeIdMap[`p${id}`] = [id];
    }
  }
  const piper = new PiperPlus();
  piper._ort = { Tensor: FakeTensor };
  piper._config = {
    audio: { sample_rate: inputs.sample_rate, hop_size: inputs.hop_length },
    language_id_map: { en: 0 },
    inference: { noise_scale: 0.667, length_scale: 1, noise_w: 0.8 },
    phoneme_id_map: phonemeIdMap,
  };
  piper._session = {
    inputNames: ["input", "input_lengths", "scales"],
    inputMetadata: [],
    run: async (feeds) => {
      const ids = [...feeds.input.data].map(Number);
      runs.push(ids);
      if (ids.length === FILLER_IDS.length && ids.every((id, i) => id === FILLER_IDS[i])) {
        const n = inputs.unit_offset_samples;
        return {
          output: { data: new Float32Array(n), dims: [1, 1, n] },
          durations: { data: new Float32Array(ids.length), dims: [1, ids.length] },
        };
      }
      const audio = modelAudio(expected.model_audio_samples);
      return {
        output: { data: audio, dims: [1, 1, audio.length] },
        durations: {
          data: Float32Array.from(inputs.durations),
          dims: [1, inputs.durations.length],
        },
      };
    },
  };
  piper._phonemizer = {
    detectLanguage: () => "en",
    encode: (text) => ({
      phonemeIds: text === FILLER_TEXT ? FILLER_IDS : inputs.phoneme_ids,
      prosodyFeatures: null,
    }),
    dispose: () => {},
  };
  piper._initialized = true;
  return { piper, runs };
}

describe("synthesize() timing points into the post-trim audio (Issue #1447)", () => {
  it("the fixture has cases", () => {
    assert.ok(FIXTURE.cases.length > 0);
  });

  for (const testCase of FIXTURE.cases) {
    const { inputs, expected } = testCase;
    it(`${testCase.name}: ${testCase.description}`, async () => {
      const { piper, runs } = makePiper(testCase);
      const withFiller = inputs.unit_offset_samples > 0;
      const text = withFiller ? `${FILLER_TEXT} ${CASE_TEXT}` : CASE_TEXT;
      const result = await piper.synthesize(text, { language: "en", sentenceSilence: 0 });

      // The model was fed the padded ids.
      assert.equal(runs.length, withFiller ? 2 : 1, "inferences");
      assert.deepEqual(runs[runs.length - 1], expected.phoneme_ids_fed, "ids fed to the model");

      // The unit's delivered audio: what the post-trim kept of the model audio.
      const unit = result.samples.subarray(inputs.unit_offset_samples);
      assert.equal(unit.length, expected.unit_audio_samples, "delivered unit length");
      const kept = modelAudio(expected.model_audio_samples).subarray(
        expected.front_trim_samples,
        expected.front_trim_samples + expected.unit_audio_samples
      );
      assert.deepEqual(unit, kept, "delivered unit samples");

      // The entries: ids, and times within the tolerance.
      const timing = result.timing;
      assert.ok(timing, "timing");
      const entries = timing.phonemes;
      assert.deepEqual(
        entries.map((e) => Number(e.phoneme.slice(1))),
        expected.entries.map((e) => e.phoneme_id),
        "entry ids"
      );
      expected.entries.forEach((want, i) => {
        const got = entries[i];
        for (const key of ["start_ms", "end_ms", "duration_ms"]) {
          assert.ok(
            Math.abs(got[key] - want[key]) <= TOLERANCE_MS,
            `entry ${i} (${want.phoneme_id}) ${key}: expected ${want[key]}, got ${got[key]}`
          );
        }
      });

      // Every entry lies inside the unit's delivered audio.
      const sr = inputs.sample_rate;
      const unitStartMs = (inputs.unit_offset_samples / sr) * 1000;
      const unitEndMs = ((inputs.unit_offset_samples + expected.unit_audio_samples) / sr) * 1000;
      assert.ok(Math.abs(unitStartMs - expected.unit_start_ms) <= TOLERANCE_MS, "unit start");
      assert.ok(Math.abs(unitEndMs - expected.unit_end_ms) <= TOLERANCE_MS, "unit end");
      for (const e of entries) {
        assert.ok(e.start_ms >= unitStartMs - TOLERANCE_MS, `${e.phoneme} starts in the unit`);
        assert.ok(e.end_ms <= unitEndMs + TOLERANCE_MS, `${e.phoneme} ends in the unit`);
      }
      const last = entries[entries.length - 1];
      assert.ok(Math.abs(last.end_ms - expected.last_end_ms) <= TOLERANCE_MS, "last end");
      // total_duration_ms is the length of the returned audio.
      assert.ok(Math.abs(timing.total_duration_ms - unitEndMs) <= TOLERANCE_MS, "total duration");
    });
  }
});
