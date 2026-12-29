/**
 * SpeakerEncoder front-end selection (`frontEnd` option).
 *
 * "mel" (default) keeps the mel front end shared with the Rust/Go/C#
 * runtimes. "kaldi-fbank" reproduces the recipe the public zs-v1 base was
 * verified with: kaiser_best resample -> Kaldi fbank -> mean subtraction ->
 * CAM++ -> L2 normalization. A fake onnxruntime records the encoder input.
 *
 * Run: node --test src/wasm/openjtalk-web/test/js/test-speaker-encoder-front-end.js
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { SpeakerEncoder, computeMelSpectrogram } from "../../src/speaker-encoder.js";
import { kaldiFbank, resampleKaiserBest, KALDI_FBANK_NUM_MEL_BINS } from "../../src/kaldi-fbank.js";

function fakeOrt(output = [3, 4]) {
  const fake = {
    created: [],
    feeds: [],
    Tensor: class {
      constructor(type, data, dims) {
        Object.assign(this, { type, data, dims });
      }
    },
    InferenceSession: {
      create: async (model, options) => {
        fake.created.push({ model, options });
        return {
          inputNames: ["input"],
          run: async (feeds) => {
            fake.feeds.push(feeds);
            return { output: { data: Float32Array.from(output) } };
          },
        };
      },
    },
  };
  return fake;
}

function tone(sampleRate, seconds) {
  const out = new Float32Array(Math.round(sampleRate * seconds));
  for (let i = 0; i < out.length; i++) {
    out[i] = 0.4 * Math.sin((2 * Math.PI * 220 * i) / sampleRate) + 0.1 * Math.sin(i / 3);
  }
  return out;
}

describe("SpeakerEncoder frontEnd: mel (default)", () => {
  it("feeds the runtime mel spectrogram and returns the raw embedding", async () => {
    const ort = fakeOrt();
    const encoder = await SpeakerEncoder.initialize({ modelUrl: "enc.onnx", ort });
    const audio = tone(16000, 0.5);
    const embedding = await encoder.encode(audio, 16000);

    const tensor = ort.feeds[0].input;
    const expected = computeMelSpectrogram(audio);
    assert.deepEqual(tensor.dims, [1, expected.length / 80, 80]);
    assert.deepEqual(tensor.data, expected);
    assert.deepEqual(Array.from(embedding), [3, 4]);
  });
});

describe("SpeakerEncoder frontEnd: kaldi-fbank", () => {
  it("feeds mean-subtracted Kaldi fbank of the kaiser_best-resampled audio", async () => {
    const ort = fakeOrt();
    const encoder = await SpeakerEncoder.initialize({
      modelUrl: "campplus.onnx",
      ort,
      frontEnd: "kaldi-fbank",
    });
    const audio = tone(48000, 0.5);
    await encoder.encode(audio, 48000);

    const feats = kaldiFbank(resampleKaiserBest(audio, 48000, 16000));
    const frames = feats.length / KALDI_FBANK_NUM_MEL_BINS;
    const tensor = ort.feeds[0].input;
    assert.deepEqual(tensor.dims, [1, frames, KALDI_FBANK_NUM_MEL_BINS]);
    for (let m = 0; m < KALDI_FBANK_NUM_MEL_BINS; m++) {
      let mean = 0;
      for (let f = 0; f < frames; f++) {
        mean += feats[f * KALDI_FBANK_NUM_MEL_BINS + m];
      }
      mean /= frames;
      for (let f = 0; f < frames; f++) {
        const i = f * KALDI_FBANK_NUM_MEL_BINS + m;
        assert.ok(Math.abs(tensor.data[i] - (feats[i] - mean)) < 1e-5);
      }
    }
  });

  it("L2-normalizes the embedding", async () => {
    const encoder = await SpeakerEncoder.initialize({
      modelUrl: "campplus.onnx",
      ort: fakeOrt([3, 4]),
      frontEnd: "kaldi-fbank",
    });
    const embedding = await encoder.encode(tone(16000, 0.5), 16000);
    assert.ok(embedding instanceof Float32Array);
    assert.ok(Math.abs(embedding[0] - 0.6) < 1e-7);
    assert.ok(Math.abs(embedding[1] - 0.8) < 1e-7);
  });

  it("rejects a zero or non-finite embedding", async () => {
    for (const output of [
      [0, 0],
      [1, Number.NaN],
    ]) {
      const encoder = await SpeakerEncoder.initialize({
        modelUrl: "campplus.onnx",
        ort: fakeOrt(output),
        frontEnd: "kaldi-fbank",
      });
      await assert.rejects(encoder.encode(tone(16000, 0.5), 16000), /embedding/);
    }
  });

  it("runs the encoder without graph optimizations", async () => {
    // onnxruntime 1.24-1.28 optimizations change CAM++ output (cosine
    // 0.998); the parity test runs onnxruntime-node 1.30 and cannot see it.
    const ort = fakeOrt();
    await SpeakerEncoder.initialize({ modelUrl: "campplus.onnx", ort, frontEnd: "kaldi-fbank" });
    assert.equal(ort.created[0].options.graphOptimizationLevel, "disabled");

    const mel = fakeOrt();
    await SpeakerEncoder.initialize({ modelUrl: "enc.onnx", ort: mel });
    assert.equal(mel.created[0].options.graphOptimizationLevel, "all");
  });

  it("rejects audio shorter than one 25 ms frame", async () => {
    const encoder = await SpeakerEncoder.initialize({
      modelUrl: "campplus.onnx",
      ort: fakeOrt(),
      frontEnd: "kaldi-fbank",
    });
    await assert.rejects(encoder.encode(new Float32Array(399), 16000), /too short/);
  });
});

describe("SpeakerEncoder.initialize options", () => {
  it("rejects an unknown frontEnd", async () => {
    await assert.rejects(
      SpeakerEncoder.initialize({ modelUrl: "enc.onnx", ort: fakeOrt(), frontEnd: "mfcc" }),
      /frontEnd/
    );
  });

  it("accepts model bytes via modelData", async () => {
    const ort = fakeOrt();
    const bytes = new Uint8Array([1, 2, 3]);
    await SpeakerEncoder.initialize({ modelData: bytes, ort });
    assert.equal(ort.created[0].model, bytes);
  });

  it("requires modelUrl or modelData", async () => {
    await assert.rejects(SpeakerEncoder.initialize({ ort: fakeOrt() }), /modelUrl/);
  });
});

// A reference AudioBuffer with several channels is averaged to one channel
// before the front end, as the Rust / Go / C# WAV readers and the Python
// inference do (Issue #1522): sum the channels in order in float32, then
// divide by the channel count. Node has no AudioBuffer, so a minimal one is
// installed on globalThis for these tests.
class FakeAudioBuffer {
  constructor(channels, sampleRate) {
    this._channels = channels;
    this.sampleRate = sampleRate;
    this.numberOfChannels = channels.length;
    this.length = channels[0].length;
  }

  getChannelData(i) {
    return this._channels[i];
  }
}

function withFakeAudioBuffer(fn) {
  return async () => {
    const saved = Object.getOwnPropertyDescriptor(globalThis, "AudioBuffer");
    globalThis.AudioBuffer = FakeAudioBuffer;
    try {
      await fn();
    } finally {
      if (saved) {
        Object.defineProperty(globalThis, "AudioBuffer", saved);
      } else {
        delete globalThis.AudioBuffer;
      }
    }
  };
}

function channelMean(channels) {
  const out = new Float32Array(channels[0].length);
  for (let i = 0; i < out.length; i++) {
    let sum = 0;
    for (const ch of channels) {
      sum = Math.fround(sum + ch[i]);
    }
    out[i] = Math.fround(sum / channels.length);
  }
  return out;
}

function otherTone(sampleRate, seconds) {
  const out = new Float32Array(Math.round(sampleRate * seconds));
  for (let i = 0; i < out.length; i++) {
    out[i] = 0.3 * Math.sin((2 * Math.PI * 523 * i) / sampleRate) - 0.2 * Math.cos(i / 7);
  }
  return out;
}

async function encoderInput(frontEnd, audio, sampleRate) {
  const ort = fakeOrt();
  const encoder = await SpeakerEncoder.initialize({ modelUrl: "enc.onnx", ort, frontEnd });
  await encoder.encode(audio, sampleRate);
  return ort.feeds[0].input;
}

describe("SpeakerEncoder.encode(AudioBuffer) channels", () => {
  for (const [frontEnd, rate] of [
    ["kaldi-fbank", 48000],
    ["mel", 16000],
  ]) {
    it(
      `averages a stereo AudioBuffer to one channel (${frontEnd}, ${rate} Hz)`,
      withFakeAudioBuffer(async () => {
        const channels = [tone(rate, 0.5), otherTone(rate, 0.5)];
        const stereo = await encoderInput(frontEnd, new FakeAudioBuffer(channels, rate));
        const mean = await encoderInput(frontEnd, channelMean(channels), rate);
        assert.deepEqual(stereo.dims, mean.dims);
        assert.deepEqual(stereo.data, mean.data);

        const left = await encoderInput(frontEnd, channels[0], rate);
        assert.notDeepEqual(stereo.data, left.data, "must not use the first channel only");
      })
    );
  }

  it(
    "averages three channels in order",
    withFakeAudioBuffer(async () => {
      const channels = [
        tone(16000, 0.5),
        otherTone(16000, 0.5),
        tone(16000, 0.5).map((v) => -v / 3),
      ];
      const multi = await encoderInput("kaldi-fbank", new FakeAudioBuffer(channels, 16000));
      const mean = await encoderInput("kaldi-fbank", channelMean(channels), 16000);
      assert.deepEqual(multi.data, mean.data);
    })
  );

  it(
    "leaves a mono AudioBuffer unchanged",
    withFakeAudioBuffer(async () => {
      const mono = tone(48000, 0.5);
      const viaBuffer = await encoderInput("kaldi-fbank", new FakeAudioBuffer([mono], 48000));
      const viaArray = await encoderInput("kaldi-fbank", mono, 48000);
      assert.deepEqual(viaBuffer.data, viaArray.data);
    })
  );

  it(
    "averages a stereo reference passed to PiperPlus.synthesizeFromReferenceAudio",
    withFakeAudioBuffer(async () => {
      const { PiperPlus } = await import("../../src/index.js");
      const ort = fakeOrt();
      const encoder = await SpeakerEncoder.initialize({
        modelUrl: "campplus.onnx",
        ort,
        frontEnd: "kaldi-fbank",
      });
      const piper = new PiperPlus();
      const synthesized = [];
      piper.synthesize = async (text, options) => {
        synthesized.push(options.speakerEmbedding);
        return null;
      };
      const channels = [tone(44100, 0.5), otherTone(44100, 0.5)];
      await piper.synthesizeFromReferenceAudio({
        text: "こんにちは",
        referenceWav: new FakeAudioBuffer(channels, 44100),
        encoder,
      });
      assert.equal(synthesized.length, 1);

      const mean = await encoderInput("kaldi-fbank", channelMean(channels), 44100);
      assert.deepEqual(ort.feeds[0].input.data, mean.data);
    })
  );
});
