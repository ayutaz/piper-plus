/**
 * SSML synthesis integration tests for `piper-plus` (openjtalk-web).
 *
 * Verifies that:
 *   1. The high-level package re-exports `isSsml` / `parseSsml` / `SsmlParser`
 *      so consumers do not need a second package dependency.
 *   2. `synthesize()` auto-detects SSML and dispatches to `synthesizeSsml`.
 *   3. `synthesizeSsml()` iterates segments, calls `_infer` once per text
 *      segment with the segment-local `length_scale`, and concatenates the
 *      resulting audio with `<break>` silence between segments.
 *   4. The cross-runtime fixture (`tests/fixtures/ssml/contract.json`) is
 *      consistent with the constants the runtime relies on (byte-for-byte).
 *   5. The fixture's `envelope_cases`: the sentence splitter (`TextChunker`)
 *      and `synthesizeStreaming` keep an SSML document as one unit exactly
 *      when the input is an SSML envelope (#1080), and the synthesis entry
 *      points refuse an SSML input over the size limit (`size_cases`).
 *
 * Run with: node --test test/js/test-piper-plus-ssml.js
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

// ---------------------------------------------------------------------------
// Minimal ort mock (Tensor constructor only — session is per-test)
// ---------------------------------------------------------------------------

globalThis.ort = {
  Tensor: class {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  },
};

// ---------------------------------------------------------------------------
// Import the package under test.
// ---------------------------------------------------------------------------

let PiperPlus, AudioResult, isSsml, parseSsml, SsmlParser;
let isSsmlEnvelope, TextChunker, stripControlChars;
let importError = null;

try {
  const mod = await import("../../src/index.js");
  PiperPlus = mod.PiperPlus;
  AudioResult = mod.AudioResult;
  isSsml = mod.isSsml;
  parseSsml = mod.parseSsml;
  SsmlParser = mod.SsmlParser;
  isSsmlEnvelope = mod.isSsmlEnvelope;
  TextChunker = mod.TextChunker;
  stripControlChars = mod.stripControlChars;
} catch (e) {
  importError = e;
}

const skip = PiperPlus === null || PiperPlus === undefined;
if (importError) {
  // Surface the import error so test failures are debuggable.
  console.error("SSML test suite import error:", importError);
}

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

/**
 * Build a mock PiperPlus instance whose `_infer` simply records the call
 * arguments and returns a fixed-size silence buffer. This lets us assert
 * which segments were inferred and with which length_scale, without
 * loading an actual ONNX model.
 */
function createMockInstance(overrides = {}) {
  const instance = new PiperPlus();

  const calls = [];
  const samplesPerCall = overrides.samplesPerCall ?? 1000;

  instance._config = overrides.config || {
    audio: { sample_rate: 22050 },
    inference: { noise_scale: 0.4, length_scale: 1.0, noise_w: 0.5 },
  };

  instance._phonemizer = {
    detectLanguage: () => "en",
    encode: () => ({ phonemeIds: [1, 2, 3], prosodyFeatures: null }),
    dispose: () => {},
    supportedLanguages: ["en", "ja"],
  };

  // We bypass the real phonemizer path by stubbing `_textToPhonemeIds`.
  instance._textToPhonemeIds = async (text, _lang) => ({
    phonemeIds: [1, 2, 3, text.length], // include text length so we can tell segments apart
    prosodyFeatures: null,
  });

  instance._detectLanguage = () => "en";

  instance._infer = async (phonemeIds, prosodyFeatures, opts) => {
    calls.push({
      phonemeIds: Array.from(phonemeIds),
      lengthScale: opts.lengthScale,
      noiseScale: opts.noiseScale,
      noiseW: opts.noiseW,
      language: opts.language,
    });
    return { audio: new Float32Array(samplesPerCall), durations: null };
  };

  instance._initialized = true;
  return { instance, calls };
}

// ===========================================================================
// 1. Re-exports
// ===========================================================================

describe("piper-plus: SSML re-exports", { skip }, () => {
  it("re-exports isSsml", () => {
    assert.equal(typeof isSsml, "function");
    assert.equal(isSsml("<speak>hi</speak>"), true);
    assert.equal(isSsml("plain"), false);
  });

  it("re-exports parseSsml", () => {
    assert.equal(typeof parseSsml, "function");
    const segs = parseSsml('<speak>A<break time="500ms"/>B</speak>');
    assert.equal(segs.length, 3);
    assert.equal(segs[0].text, "A");
    assert.equal(segs[1].breakMs, 500);
    assert.equal(segs[2].text, "B");
  });

  it("re-exports SsmlParser class", () => {
    assert.equal(typeof SsmlParser, "function");
    assert.equal(SsmlParser.isSsml("<speak/>"), false); // self-closing root is not detected
    assert.equal(SsmlParser.isSsml("<speak>x</speak>"), true);
  });
});

// ===========================================================================
// 2. synthesize() auto-detects SSML and dispatches
// ===========================================================================

describe("piper-plus.synthesize(): SSML auto-detect", { skip }, () => {
  it("dispatches to synthesizeSsml when input starts with <speak>", async () => {
    const { instance, calls } = createMockInstance();
    const result = await instance.synthesize('<speak>Hello<break time="100ms"/>World</speak>');
    assert.ok(result instanceof AudioResult);
    // Two text segments => two _infer calls.
    assert.equal(calls.length, 2);
  });

  it("plain text bypasses SSML path", async () => {
    const { instance, calls } = createMockInstance();
    const result = await instance.synthesize("Just plain text.");
    assert.ok(result instanceof AudioResult);
    assert.equal(calls.length, 1);
  });

  it("options.ssml=false disables auto-detect (treats input as plain)", async () => {
    const { instance, calls } = createMockInstance();
    // Even though the input *looks* like SSML, ssml:false forces plain-text.
    const result = await instance.synthesize("<speak>x</speak>", { ssml: false });
    assert.ok(result instanceof AudioResult);
    assert.equal(calls.length, 1);
  });
});

// ===========================================================================
// 3. synthesizeSsml() behaviour
// ===========================================================================

describe("piper-plus.synthesizeSsml()", { skip }, () => {
  it("returns an AudioResult", async () => {
    const { instance } = createMockInstance();
    const result = await instance.synthesizeSsml("<speak>Hello</speak>");
    assert.ok(result instanceof AudioResult);
    assert.equal(result.sampleRate, 22050);
  });

  it("calls _infer once per text segment", async () => {
    const { instance, calls } = createMockInstance();
    await instance.synthesizeSsml('<speak>A<break time="200ms"/>B<break time="300ms"/>C</speak>');
    assert.equal(calls.length, 3);
  });

  it("applies <prosody rate> to length_scale", async () => {
    const { instance, calls } = createMockInstance();
    await instance.synthesizeSsml('<speak><prosody rate="slow">slow</prosody> normal</speak>');
    assert.equal(calls.length, 2);
    // slow => 1.25
    assert.equal(calls[0].lengthScale, 1.25);
    // tail at root => 1.0
    assert.equal(calls[1].lengthScale, 1.0);
  });

  it("compounds <prosody rate=%> with the base length_scale", async () => {
    const { instance, calls } = createMockInstance();
    await instance.synthesizeSsml('<speak><prosody rate="50%">double-length</prosody></speak>', {
      lengthScale: 1.2,
    });
    assert.equal(calls.length, 1);
    // base 1.2 * (100/50 = 2.0) = 2.4
    assert.ok(Math.abs(calls[0].lengthScale - 2.4) < 1e-9);
  });

  it("inserts silence between segments based on <break time>", async () => {
    const { instance } = createMockInstance({ samplesPerCall: 1000 });
    // 100ms @ 22050 Hz = 2205 samples between two 1000-sample chunks.
    // sentenceSilence: 0 leaves out the trailing 0.2 s (tested elsewhere).
    const result = await instance.synthesizeSsml('<speak>A<break time="100ms"/>B</speak>', {
      sentenceSilence: 0,
    });
    // 1000 + 2205 + 1000 = 4205 samples
    assert.equal(result.samples.length, 1000 + 2205 + 1000);
    // The silence frames should be all zeros.
    for (let i = 1000; i < 1000 + 2205; i++) {
      assert.equal(result.samples[i], 0);
    }
  });

  it("uses <break strength=medium> = 400ms by default", async () => {
    const { instance } = createMockInstance({ samplesPerCall: 100 });
    const result = await instance.synthesizeSsml(
      "<speak>A<break/>B</speak>", // no attrs => medium => 400ms
      { sentenceSilence: 0 }
    );
    // 400ms @ 22050 Hz = 8820 samples
    assert.equal(result.samples.length, 100 + 8820 + 100);
  });

  it("non-SSML input becomes a single text segment", async () => {
    const { instance, calls } = createMockInstance();
    const result = await instance.synthesizeSsml("plain text");
    assert.ok(result instanceof AudioResult);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].lengthScale, 1.0);
  });

  it("rejects empty string", async () => {
    const { instance } = createMockInstance();
    await assert.rejects(() => instance.synthesizeSsml(""), /required/);
  });

  it("rejects non-string input", async () => {
    const { instance } = createMockInstance();
    await assert.rejects(() => instance.synthesizeSsml(null), /required/);
    await assert.rejects(() => instance.synthesizeSsml(undefined), /required/);
    await assert.rejects(() => instance.synthesizeSsml(42), /required/);
  });

  it("empty <speak></speak> yields a zero-length AudioResult", async () => {
    const { instance, calls } = createMockInstance();
    const result = await instance.synthesizeSsml("<speak></speak>");
    // parseSsml returns a single empty segment; our iterator skips it
    // because text.length === 0 AND breakMs === 0 (filtered by mergeSegments).
    assert.equal(calls.length, 0);
    assert.equal(result.samples.length, 0);
  });
});

// ===========================================================================
// 4. Cross-runtime fixture parity
// ===========================================================================
//
// `tests/fixtures/ssml/contract.json` is the canonical fixture used by
// Rust/Go/C#/(now WASM) implementations to pin their constants against the
// Python source-of-truth. We verify that the same constants are visible to
// the JS runtime via the re-exported parser.

describe("piper-plus: SSML contract fixture parity", { skip }, () => {
  const fixturePath = fileURLToPath(
    new URL("../../../../../tests/fixtures/ssml/contract.json", import.meta.url)
  );
  const fixture = JSON.parse(readFileSync(fixturePath, "utf-8"));

  it("break_strength.map matches parseSsml output", () => {
    for (const [name, expectedMs] of Object.entries(fixture.break_strength.map)) {
      const segs = parseSsml(`<speak><break strength="${name}"/></speak>`);
      // First (and only) segment has the break.
      assert.equal(segs[0].breakMs, expectedMs, `break strength="${name}" => ${expectedMs}ms`);
    }
  });

  it("break_strength default (medium) matches", () => {
    const segs = parseSsml("<speak><break/></speak>");
    assert.equal(segs[0].breakMs, fixture.break_strength.default_ms);
  });

  it("unknown strength falls back to default", () => {
    const segs = parseSsml('<speak><break strength="unrecognised"/></speak>');
    assert.equal(segs[0].breakMs, fixture.break_strength.unknown_strength_fallback_ms);
  });

  it("prosody_rate.named_map matches parseSsml output", () => {
    for (const [name, expectedRate] of Object.entries(fixture.prosody_rate.named_map)) {
      const segs = parseSsml(`<speak><prosody rate="${name}">x</prosody></speak>`);
      assert.equal(segs[0].rate, expectedRate, `prosody rate="${name}" => ${expectedRate}`);
    }
  });

  it("prosody_rate percent formula matches", () => {
    const segs = parseSsml('<speak><prosody rate="150%">x</prosody></speak>');
    // length_scale = 100 / 150
    assert.ok(Math.abs(segs[0].rate - 100.0 / 150.0) < 1e-9);
  });

  it("segment_defaults matches plain-text output", () => {
    const segs = parseSsml("hello"); // plain
    assert.equal(segs[0].breakMs, fixture.segment_defaults.break_ms);
    assert.equal(segs[0].rate, fixture.segment_defaults.rate);
  });

  it("detection regex matches", () => {
    // We don't construct the regex here (it lives in ssml.js); we test that
    // its behaviour matches the fixture's intent.
    assert.equal(isSsml("<speak>x</speak>"), true);
    assert.equal(isSsml("  <speak>x</speak>"), true);
    assert.equal(isSsml("<SPEAK>x</SPEAK>"), false); // case-sensitive
    assert.equal(isSsml("<speakers>x</speakers>"), false);
  });
});

// ===========================================================================
// 5. SSML envelope and size limit through the public API (#1080)
// ===========================================================================
//
// `envelope_cases` of tests/fixtures/ssml/contract.json: every text is a
// complete `<speak>` document whose body has two sentences ("A. B."). With
// whole_unit=true the splitter must hand it on as one unit (equal to the
// text once both are trimmed of Unicode White_Space); with whole_unit=false
// it is plain text and splits into two or more sentences.

describe("piper-plus: SSML envelope (fixture envelope_cases)", { skip }, () => {
  const fixturePath = fileURLToPath(
    new URL("../../../../../tests/fixtures/ssml/contract.json", import.meta.url)
  );
  const fixture = JSON.parse(readFileSync(fixturePath, "utf-8"));
  const envelopeCases = fixture.envelope_cases;
  const whiteSpace = new Set(fixture.whitespace.code_points.map((cp) => String.fromCodePoint(cp)));
  const trimWhiteSpace = (s) => {
    let start = 0;
    let end = s.length;
    while (start < end && whiteSpace.has(s[start])) {
      start++;
    }
    while (end > start && whiteSpace.has(s[end - 1])) {
      end--;
    }
    return s.slice(start, end);
  };

  it("has envelope cases", () => {
    assert.ok(Array.isArray(envelopeCases) && envelopeCases.length > 0);
    assert.equal(fixture.ssml_envelope.prefix, "<speak");
    assert.equal(fixture.ssml_envelope.case_sensitive, true);
  });

  it("isSsmlEnvelope is exported and agrees with every case", () => {
    assert.equal(typeof isSsmlEnvelope, "function");
    const failures = envelopeCases
      .filter((c) => isSsmlEnvelope(c.text) !== c.whole_unit)
      .map((c) => c.id);
    assert.deepEqual(failures, []);
  });

  it("TextChunker.split keeps an SSML envelope as one unit", () => {
    const failures = [];
    for (const c of envelopeCases) {
      const chunks = TextChunker.split(c.text, "en");
      const ok = c.whole_unit
        ? chunks.length === 1 && trimWhiteSpace(chunks[0]) === trimWhiteSpace(c.text)
        : chunks.length >= 2;
      if (!ok) {
        failures.push(`${c.id}: whole_unit=${c.whole_unit}, got ${JSON.stringify(chunks)}`);
      }
    }
    assert.deepEqual(failures, []);
  });

  it("synthesizeStreaming yields one chunk exactly for an SSML envelope", async () => {
    const failures = [];
    for (const c of envelopeCases) {
      // synthesizeStreaming strips control characters first
      // (docs/spec/input-sanitize-contract.toml: U+001C is removed, NEL
      // becomes a space), so a case whose text has one reads as the fixture
      // case with the same text once both are trimmed of White_Space.
      const sanitized = stripControlChars(c.text);
      const reference =
        sanitized === c.text
          ? c
          : envelopeCases.find((e) => trimWhiteSpace(e.text) === trimWhiteSpace(sanitized));
      if (reference === undefined) {
        failures.push(`${c.id}: no envelope case for the sanitized text`);
        continue;
      }
      const { instance } = createMockInstance();
      const chunks = [];
      await instance.synthesizeStreaming(c.text, {
        sentenceSilence: 0,
        onChunk: (audio) => chunks.push(audio),
      });
      const ok = reference.whole_unit ? chunks.length === 1 : chunks.length >= 2;
      if (!ok) {
        failures.push(`${c.id}: whole_unit=${reference.whole_unit}, got ${chunks.length} chunk(s)`);
      }
    }
    assert.deepEqual(failures, []);
  });

  it("synthesizeStreaming keeps an envelope that is not SSML as one plain chunk", async () => {
    // [ssml_envelope] tag_name_boundary_required = true: `<speak` must be
    // followed by White_Space, `>` or `/`. `<speak/>` is an envelope that
    // isSsml (no `/`) reads as plain text, so it is one plain chunk;
    // `<speakers>` and a bare `<speak` are plain text that is split.
    assert.equal(fixture.ssml_envelope.tag_name_boundary_required, true);
    const text = "<speak/>A. B.";
    assert.equal(isSsml(text), false);
    assert.equal(isSsmlEnvelope(text), true);
    assert.deepEqual(TextChunker.split(text, "en"), [text]);
    const { instance, calls } = createMockInstance();
    const chunks = [];
    await instance.synthesizeStreaming(text, {
      sentenceSilence: 0,
      onChunk: (audio) => chunks.push(audio),
    });
    assert.equal(chunks.length, 1, "one chunk");
    // The whole text is read once, as plain text (length is in the ids).
    assert.deepEqual(
      calls.map((call) => call.phonemeIds[3]),
      [text.length],
      "read whole"
    );
    for (const plain of ["<speakers>A. B.</speakers>", "<speak A. B."]) {
      assert.equal(isSsmlEnvelope(plain), plain === "<speak A. B.", plain);
    }
    assert.equal(isSsmlEnvelope("<speak"), false);
    assert.ok(TextChunker.split("<speakers>A. B.</speakers>", "en").length >= 2);
  });

  it("synthesize / synthesizeSsml refuse an SSML input over the size limit", async () => {
    const sizeCases = fixture.size_cases.filter((c) => c.error);
    assert.ok(sizeCases.length > 0, "fixture size_cases with error=true");
    for (const c of sizeCases) {
      const { prefix, repeat, count, suffix } = c.ssml_parts;
      const input = prefix + repeat.repeat(count) + suffix;
      const { instance, calls } = createMockInstance();
      await assert.rejects(() => instance.synthesize(input), RangeError, `${c.id}: synthesize`);
      await assert.rejects(
        () => instance.synthesizeSsml(input),
        RangeError,
        `${c.id}: synthesizeSsml`
      );
      assert.equal(calls.length, 0, `${c.id}: nothing is inferred`);
    }
    // At the limit (counted in code points, not UTF-16 units) is accepted.
    for (const c of fixture.size_cases.filter((e) => !e.error && e.ssml_parts.prefix !== "")) {
      const { prefix, repeat, count, suffix } = c.ssml_parts;
      const { instance, calls } = createMockInstance();
      await instance.synthesizeSsml(prefix + repeat.repeat(count) + suffix, { sentenceSilence: 0 });
      assert.equal(calls.length, 1, `${c.id}: one text segment`);
    }
  });
});

// ===========================================================================
// 6. SSML synthesis steps (fixture synthesis_cases, #1080)
// ===========================================================================
//
// `synthesis_cases` of tests/fixtures/ssml/contract.json pin the synthesis
// path of the Python runtime (`PiperVoice._synthesize_ssml_segments`): one
// model call per text segment at length_scale x the segment's rate, a
// <break> of round_half_even(sample_rate * ms / 1000) zero samples, and
// round_half_even(sentence_silence * sample_rate) zero samples once at the
// end when there is any output. The fake model is the per-segment synthesis
// seam (`_synthesizeIds`): it records the text and length_scale and returns
// a short marker run (a value unique to the call), so the output reads back
// as speech runs and zero runs.

describe("piper-plus.synthesizeSsml(): fixture synthesis_cases", { skip }, () => {
  const fixturePath = fileURLToPath(
    new URL("../../../../../tests/fixtures/ssml/contract.json", import.meta.url)
  );
  const fixture = JSON.parse(readFileSync(fixturePath, "utf-8"));
  const MARKER_SAMPLES = 5;

  /** Merge adjacent silence steps: zero runs cannot be told apart. */
  const mergeSilences = (steps) => {
    const merged = [];
    for (const step of steps) {
      const last = merged[merged.length - 1];
      if (step.silence !== undefined && last && last.silence !== undefined) {
        last.silence += step.silence;
      } else {
        merged.push({ ...step });
      }
    }
    return merged;
  };

  it("has synthesis cases and the [synthesis] rules", () => {
    assert.ok(Array.isArray(fixture.synthesis_cases) && fixture.synthesis_cases.length > 0);
    assert.equal(fixture.synthesis.short_text_padding_per_segment, false);
    assert.equal(fixture.synthesis.sentence_silence_added_by, "library");
  });

  it("every case gives the expected speech and silence steps", async () => {
    const failures = [];
    for (const c of fixture.synthesis_cases) {
      const { instance } = createMockInstance({
        config: {
          audio: { sample_rate: c.sample_rate },
          inference: { noise_scale: 0.667, length_scale: 1.0, noise_w: 0.8 },
        },
      });
      const texts = [];
      const calls = [];
      instance._textToPhonemeIds = async (text) => {
        texts.push(text);
        return { phonemeIds: [1, texts.length - 1, 2], prosodyFeatures: null };
      };
      instance._synthesizeIds = async (phonemeIds, _prosody, opts) => {
        calls.push({ text: texts[phonemeIds[1]], lengthScale: opts.lengthScale });
        return {
          audio: new Float32Array(MARKER_SAMPLES).fill(calls.length),
          durations: null,
        };
      };
      const result = await instance.synthesizeSsml(c.ssml, {
        sentenceSilence: c.sentence_silence,
      });
      assert.equal(result.sampleRate, c.sample_rate, c.id);

      // Read the output back as steps.
      const steps = [];
      const samples = result.samples;
      let i = 0;
      while (i < samples.length) {
        const value = samples[i];
        let j = i;
        while (j < samples.length && samples[j] === value) {
          j++;
        }
        if (value === 0) {
          steps.push({ silence: j - i });
        } else {
          for (let k = i; k < j; k += MARKER_SAMPLES) {
            const call = calls[value - 1];
            steps.push({ speech: call.text, rate: call.lengthScale });
          }
        }
        i = j;
      }
      const expected = mergeSilences(c.expected);
      const same =
        steps.length === expected.length &&
        steps.every((s, n) =>
          expected[n].silence !== undefined
            ? s.silence === expected[n].silence
            : s.speech === expected[n].speech && Math.abs(s.rate - expected[n].rate) <= 1e-9
        ) &&
        calls.length === c.expected.filter((e) => e.speech !== undefined).length;
      if (!same) {
        failures.push(
          `${c.id}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(steps)}`
        );
      }
    }
    assert.deepEqual(failures, [], `SSML synthesis_cases failed:\n${failures.join("\n")}`);
  });
});

// ===========================================================================
// 7. Plain-text sentence silence and the control-character entry (#1080)
// ===========================================================================
//
// `plain_sentence_silence_cases` of tests/fixtures/ssml/contract.json: the
// plain-text path of the Python runtime (`PiperVoice.synthesize_stream_raw`)
// ends every sentence with int(sentence_silence * sample_rate) zero samples,
// the product in binary64 and truncated (not the SSML path's half-even
// round). In this package the plain path that adds it is
// synthesizeStreaming (synthesize() adds no sentence silence to plain text).

describe("piper-plus: plain sentence silence and entry sanitizing", { skip }, () => {
  const fixturePath = fileURLToPath(
    new URL("../../../../../tests/fixtures/ssml/contract.json", import.meta.url)
  );
  const fixture = JSON.parse(readFileSync(fixturePath, "utf-8"));
  const MARKER_SAMPLES = 7;

  it("synthesizeStreaming ends a plain sentence with the fixture's silence samples", async () => {
    const cases = fixture.plain_sentence_silence_cases;
    assert.ok(Array.isArray(cases) && cases.length > 0, "plain_sentence_silence_cases");
    const failures = [];
    for (const c of cases) {
      const { instance } = createMockInstance({
        config: {
          audio: { sample_rate: c.sample_rate },
          inference: { noise_scale: 0.667, length_scale: 1.0, noise_w: 0.8 },
        },
      });
      const texts = [];
      instance._textToPhonemeIds = async (text) => {
        texts.push(text);
        return { phonemeIds: [1, 2, 3], prosodyFeatures: null };
      };
      // The fake model: a marker run of non-zero samples per sentence.
      instance._synthesizeIds = async () => ({
        audio: new Float32Array(MARKER_SAMPLES).fill(1),
        durations: null,
      });
      const chunks = [];
      await instance.synthesizeStreaming(c.text, {
        sentenceSilence: c.sentence_silence,
        onChunk: (audio) => chunks.push(audio),
      });
      const ok =
        texts.length === 1 &&
        texts[0] === c.text &&
        chunks.length === 1 &&
        chunks[0].length === MARKER_SAMPLES + c.silence_samples &&
        chunks[0].subarray(0, MARKER_SAMPLES).every((v) => v === 1) &&
        chunks[0].subarray(MARKER_SAMPLES).every((v) => v === 0);
      if (!ok) {
        const got = chunks.map((chunk) => chunk.length - MARKER_SAMPLES);
        failures.push(
          `${c.id}: expected ${c.silence_samples} silence samples, got ${JSON.stringify(got)}`
        );
      }
    }
    assert.deepEqual(failures, [], `plain_sentence_silence_cases failed:\n${failures.join("\n")}`);
  });

  it("synthesizeStreaming reads leading_info_separator as one SSML unit after sanitizing", async () => {
    // isSsmlEnvelope alone is false for it (U+001C is not White_Space), but
    // the entry strips control characters first
    // (docs/spec/input-sanitize-contract.toml), leaving `<speak>A. B.</speak>`.
    const c = fixture.envelope_cases.find((e) => e.id === "leading_info_separator");
    assert.ok(c, "envelope case leading_info_separator");
    assert.equal(c.whole_unit, false);
    assert.equal(isSsmlEnvelope(c.text), false);
    const { instance } = createMockInstance();
    const texts = [];
    instance._textToPhonemeIds = async (text) => {
      texts.push(text);
      return { phonemeIds: [1, 2, 3], prosodyFeatures: null };
    };
    const chunks = [];
    await instance.synthesizeStreaming(c.text, {
      sentenceSilence: 0,
      onChunk: (audio) => chunks.push(audio),
    });
    assert.equal(chunks.length, 1, "one chunk");
    assert.deepEqual(texts, ["A. B."], "the SSML body is read once");
  });
});
