/**
 * Unit Tests for AudioResult
 * npm パッケージ: TTS 出力オーディオラッパー
 *
 * テスト対象: src/wasm/openjtalk-web/src/audio-result.js
 */

import { strict as assert } from "assert";
import { describe, it } from "node:test";

let AudioResult;
try {
  const mod = await import("../../src/audio-result.js");
  AudioResult = mod.AudioResult || mod.default;
} catch {
  AudioResult = null;
}

const skip = AudioResult === null;

/**
 * DataView から ASCII 文字列を読み取るヘルパー。
 * @param {DataView} view
 * @param {number}   offset
 * @param {number}   length
 * @returns {string}
 */
function readString(view, offset, length) {
  let str = "";
  for (let i = 0; i < length; i++) {
    str += String.fromCharCode(view.getUint8(offset + i));
  }
  return str;
}

describe("AudioResult", { skip }, () => {
  // -------------------------------------------------------
  // 1. 構築テスト
  // -------------------------------------------------------
  describe("構築", () => {
    it("Float32Array と sampleRate から構築できる", () => {
      const samples = new Float32Array([0.1, 0.2, 0.3]);
      const result = new AudioResult(samples, 44100);
      assert.ok(result instanceof AudioResult);
    });

    it("デフォルト sampleRate は 22050", () => {
      const samples = new Float32Array(10);
      const result = new AudioResult(samples);
      assert.equal(result.sampleRate, 22050);
    });

    it("samples プロパティが元の Float32Array を返す", () => {
      const samples = new Float32Array([0.5, -0.5, 0.0]);
      const result = new AudioResult(samples);
      assert.equal(result.samples, samples);
    });

    it("Float32Array 以外を渡すと TypeError", () => {
      assert.throws(() => new AudioResult([1, 2, 3]), TypeError);
    });

    it("sampleRate が正の数でない場合に TypeError", () => {
      const samples = new Float32Array(1);
      assert.throws(() => new AudioResult(samples, 0), TypeError);
      assert.throws(() => new AudioResult(samples, -1), TypeError);
      assert.throws(() => new AudioResult(samples, "abc"), TypeError);
    });
  });

  // -------------------------------------------------------
  // 1b. sampleRate バリデーション個別テスト
  // -------------------------------------------------------
  describe("sampleRate バリデーション (個別)", () => {
    it("sampleRate = 0 で TypeError", () => {
      const samples = new Float32Array(1);
      assert.throws(() => new AudioResult(samples, 0), TypeError);
    });

    it("sampleRate = -1 で TypeError", () => {
      const samples = new Float32Array(1);
      assert.throws(() => new AudioResult(samples, -1), TypeError);
    });

    it('sampleRate = "abc" (文字列) で TypeError', () => {
      const samples = new Float32Array(1);
      assert.throws(() => new AudioResult(samples, "abc"), TypeError);
    });
  });

  // -------------------------------------------------------
  // 1c. sampleRate 境界値テスト
  // -------------------------------------------------------
  describe("sampleRate 境界値", () => {
    it("sampleRate = NaN はバリデーションをすり抜ける (実装バグ)", () => {
      // typeof NaN === 'number' => true
      // NaN <= 0 => false (NaN との比較は常に false)
      // したがって現在の実装ではガード条件を通過してしまう。
      // 本来は TypeError を投げるべきだが、実装が NaN を拒否しないことを文書化する。
      const samples = new Float32Array([0.5]);
      const result = new AudioResult(samples, NaN);
      assert.equal(result.sampleRate, NaN);
      // duration が NaN になることも確認
      assert.ok(Number.isNaN(result.duration));
    });

    it("sampleRate = Infinity は受け入れられる", () => {
      // typeof Infinity === 'number' => true
      // Infinity <= 0 => false
      // 実装上は正の数として扱われるため、構築は成功する。
      const samples = new Float32Array([0.5]);
      const result = new AudioResult(samples, Infinity);
      assert.equal(result.sampleRate, Infinity);
      // duration = 1 / Infinity = 0
      assert.equal(result.duration, 0);
    });

    it("sampleRate = -Infinity で TypeError", () => {
      const samples = new Float32Array(1);
      // -Infinity <= 0 => true なので、ガード条件で弾かれる
      assert.throws(() => new AudioResult(samples, -Infinity), TypeError);
    });
  });

  // -------------------------------------------------------
  // 2. duration 計算
  // -------------------------------------------------------
  describe("duration 計算", () => {
    it("22050 サンプル / 22050Hz = 1.0 秒", () => {
      const result = new AudioResult(new Float32Array(22050), 22050);
      assert.equal(result.duration, 1.0);
    });

    it("44100 サンプル / 22050Hz = 2.0 秒", () => {
      const result = new AudioResult(new Float32Array(44100), 22050);
      assert.equal(result.duration, 2.0);
    });

    it("0 サンプル = 0.0 秒", () => {
      const result = new AudioResult(new Float32Array(0), 22050);
      assert.equal(result.duration, 0.0);
    });
  });

  // -------------------------------------------------------
  // 3. toWav() テスト
  // -------------------------------------------------------
  describe("toWav()", () => {
    it("ArrayBuffer を返す", () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      assert.ok(wav instanceof ArrayBuffer);
    });

    it('WAV ヘッダーの先頭 4 バイトが "RIFF"', () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(readString(view, 0, 4), "RIFF");
    });

    it('offset 8 に "WAVE" がある', () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(readString(view, 8, 4), "WAVE");
    });

    it('fmt チャンク (offset 12) に "fmt " がある', () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(readString(view, 12, 4), "fmt ");
    });

    it("サンプルレートが正しくエンコードされている (offset 24)", () => {
      const sampleRate = 22050;
      const result = new AudioResult(new Float32Array(100), sampleRate);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(24, true), sampleRate);
    });

    it("非デフォルト sampleRate (48000) も正しくエンコードされる", () => {
      const sampleRate = 48000;
      const result = new AudioResult(new Float32Array(100), sampleRate);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(24, true), sampleRate);
    });

    it("チャンネル数が 1 (モノラル) (offset 22)", () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint16(22, true), 1);
    });

    it("ビット深度が 16 (offset 34)", () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint16(34, true), 16);
    });

    it("オーディオフォーマットが PCM (1) (offset 20)", () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint16(20, true), 1);
    });

    it('data チャンク (offset 36) に "data" がある', () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(readString(view, 36, 4), "data");
    });

    it("ファイルサイズが正しい (44 ヘッダー + サンプル数 * 2)", () => {
      const numSamples = 100;
      const result = new AudioResult(new Float32Array(numSamples), 22050);
      const wav = result.toWav();
      assert.equal(wav.byteLength, 44 + numSamples * 2);
    });

    it("RIFF チャンクサイズ (offset 4) が fileSize - 8", () => {
      const numSamples = 100;
      const result = new AudioResult(new Float32Array(numSamples), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(4, true), wav.byteLength - 8);
    });

    it("data チャンクサイズ (offset 40) が サンプル数 * 2", () => {
      const numSamples = 100;
      const result = new AudioResult(new Float32Array(numSamples), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(40, true), numSamples * 2);
    });
  });

  // -------------------------------------------------------
  // 3b. 0サンプル toWav() テスト
  // -------------------------------------------------------
  describe("toWav() 0サンプル境界", () => {
    it("0サンプルで有効な 44 バイト WAV ヘッダーのみ生成される", () => {
      const result = new AudioResult(new Float32Array(0), 22050);
      const wav = result.toWav();
      assert.equal(wav.byteLength, 44);
    });

    it("0サンプル WAV の RIFF ヘッダーが正しい", () => {
      const result = new AudioResult(new Float32Array(0), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(readString(view, 0, 4), "RIFF");
      assert.equal(readString(view, 8, 4), "WAVE");
    });

    it("0サンプル WAV の RIFF チャンクサイズが 36", () => {
      // fileSize(44) - 8 = 36
      const result = new AudioResult(new Float32Array(0), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(4, true), 36);
    });

    it("0サンプル WAV の data チャンクサイズが 0", () => {
      const result = new AudioResult(new Float32Array(0), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(40, true), 0);
    });

    it("0サンプル WAV の fmt チャンクが正しい", () => {
      const result = new AudioResult(new Float32Array(0), 22050);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(readString(view, 12, 4), "fmt ");
      assert.equal(view.getUint16(20, true), 1); // PCM
      assert.equal(view.getUint16(22, true), 1); // mono
      assert.equal(view.getUint32(24, true), 22050); // sampleRate
      assert.equal(view.getUint16(34, true), 16); // bitsPerSample
    });
  });

  // -------------------------------------------------------
  // 3c. 各種 sampleRate での toWav() テスト
  // -------------------------------------------------------
  describe("toWav() 各種 sampleRate", () => {
    it("sampleRate = 8000 が正しくエンコードされる", () => {
      const result = new AudioResult(new Float32Array(10), 8000);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(24, true), 8000);
      // byteRate = sampleRate * numChannels * bytesPerSample = 8000 * 1 * 2
      assert.equal(view.getUint32(28, true), 16000);
    });

    it("sampleRate = 16000 が正しくエンコードされる", () => {
      const result = new AudioResult(new Float32Array(10), 16000);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(24, true), 16000);
      assert.equal(view.getUint32(28, true), 32000);
    });

    it("sampleRate = 44100 が正しくエンコードされる", () => {
      const result = new AudioResult(new Float32Array(10), 44100);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(24, true), 44100);
      assert.equal(view.getUint32(28, true), 88200);
    });

    it("sampleRate = 48000 が正しくエンコードされる", () => {
      const result = new AudioResult(new Float32Array(10), 48000);
      const wav = result.toWav();
      const view = new DataView(wav);
      assert.equal(view.getUint32(24, true), 48000);
      assert.equal(view.getUint32(28, true), 96000);
    });

    it("blockAlign は全 sampleRate で 2 (mono 16-bit)", () => {
      for (const sr of [8000, 16000, 22050, 44100, 48000]) {
        const result = new AudioResult(new Float32Array(10), sr);
        const wav = result.toWav();
        const view = new DataView(wav);
        assert.equal(view.getUint16(32, true), 2, `blockAlign mismatch for sampleRate ${sr}`);
      }
    });
  });

  // -------------------------------------------------------
  // 4. toBlob() テスト
  // -------------------------------------------------------
  describe("toBlob()", () => {
    // Node.js 18+ では globalThis.Blob が利用可能
    const hasBlob = typeof globalThis.Blob !== "undefined";

    it("Blob を返す", { skip: !hasBlob }, () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const blob = result.toBlob();
      assert.ok(blob instanceof Blob);
    });

    it('type が "audio/wav"', { skip: !hasBlob }, () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const blob = result.toBlob();
      assert.equal(blob.type, "audio/wav");
    });

    it("Blob サイズが toWav() の byteLength と一致", { skip: !hasBlob }, () => {
      const result = new AudioResult(new Float32Array(100), 22050);
      const blob = result.toBlob();
      const wav = result.toWav();
      assert.equal(blob.size, wav.byteLength);
    });
  });

  // -------------------------------------------------------
  // 5. サンプル値の変換テスト
  // -------------------------------------------------------
  describe("サンプル値の Float32 -> Int16 変換", () => {
    /**
     * toWav() の PCM データ領域から指定インデックスの Int16 値を読み取る。
     * @param {ArrayBuffer} wav
     * @param {number}      index  サンプルインデックス (0-based)
     * @returns {number}     Int16 値 (-32768 ~ 32767)
     */
    function readSampleInt16(wav, index) {
      const view = new DataView(wav);
      return view.getInt16(44 + index * 2, true);
    }

    it("Float32 0.0 -> Int16 0", () => {
      const result = new AudioResult(new Float32Array([0.0]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 0);
    });

    it("Float32 1.0 -> Int16 32767", () => {
      const result = new AudioResult(new Float32Array([1.0]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 32767);
    });

    it("Float32 -1.0 -> Int16 -32767 (native runtimes clamp to ±32767)", () => {
      const result = new AudioResult(new Float32Array([-1.0]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), -32767);
    });

    it("クリッピング: Float32 1.5 -> Int16 32767", () => {
      const result = new AudioResult(new Float32Array([1.5]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 32767);
    });

    it("Float32 -1.5 -> Int16 -32767 (peak 1.5 maps to full scale)", () => {
      const result = new AudioResult(new Float32Array([-1.5]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), -32767);
    });

    it("1 サンプルの 0.5 は peak として 32767 になる", () => {
      const result = new AudioResult(new Float32Array([0.5]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 32767);
    });

    it("1 サンプルの -0.5 は peak として -32767 になる", () => {
      const result = new AudioResult(new Float32Array([-0.5]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), -32767);
    });

    it("複数サンプルが正しく変換される", () => {
      const input = new Float32Array([0.0, 1.0, -1.0, 0.5]);
      const result = new AudioResult(input, 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 0);
      assert.equal(readSampleInt16(wav, 1), 32767);
      assert.equal(readSampleInt16(wav, 2), -32767);
      // 0.5 * 32767 = 16383.5, truncated toward zero
      assert.equal(readSampleInt16(wav, 3), 16383);
    });
  });

  // -------------------------------------------------------
  // 5a. peak 正規化 (Python / Rust / Go / C# / C++ と同じ int16 変換)
  // -------------------------------------------------------
  describe("Float32 -> Int16 は peak 正規化する", () => {
    function readSampleInt16(wav, index) {
      return new DataView(wav).getInt16(44 + index * 2, true);
    }

    function nativeInt16(samples) {
      // scale = 32767 / max(0.01, peak), clamp to ±32767, truncate toward
      // zero: piper_plus.util.audio_float_to_int16, Rust audio_float_to_int16,
      // Go peakNormalize, C# PiperSession, C++ piper.cpp.
      const peak = Math.max(0.01, ...Array.from(samples, Math.abs));
      const scale = 32767 / peak;
      return Array.from(samples, (s) =>
        Math.trunc(Math.max(-32767, Math.min(32767, s * scale)))
      );
    }

    it("小さなモデル出力でも peak が 32767 になる", () => {
      // public base の zh は WASM だけ peak 0.043 のまま書かれていた
      const input = new Float32Array([0.0, 0.0432, -0.02, 0.01]);
      const wav = new AudioResult(input, 22050).toWav();
      const got = Array.from(input, (_, i) => readSampleInt16(wav, i));
      assert.deepEqual(got, nativeInt16(input));
      assert.equal(Math.max(...got.map(Math.abs)), 32767);
    });

    it("正弦波は native と同じ値になる", () => {
      const input = new Float32Array(200);
      for (let i = 0; i < input.length; i++) {
        input[i] = 0.3 * Math.sin((2 * Math.PI * 440 * i) / 22050);
      }
      const wav = new AudioResult(input, 22050).toWav();
      const got = Array.from(input, (_, i) => readSampleInt16(wav, i));
      assert.deepEqual(got, nativeInt16(input));
    });

    it("peak が 0.01 未満なら 0.01 を peak とみなす (無音を持ち上げすぎない)", () => {
      const input = new Float32Array([0.005, -0.0025]);
      const wav = new AudioResult(input, 22050).toWav();
      assert.equal(readSampleInt16(wav, 0), 16383);
      assert.equal(readSampleInt16(wav, 1), -8191);
    });

    it("samples (Float32) はモデルの出力のまま変えない", () => {
      const input = new Float32Array([0.0432, -0.02]);
      const result = new AudioResult(input, 22050);
      result.toWav();
      assert.deepEqual(Array.from(result.samples), Array.from(new Float32Array([0.0432, -0.02])));
    });
  });

  // -------------------------------------------------------
  // 5b. 特殊な浮動小数点サンプル値の変換テスト
  // -------------------------------------------------------
  describe("特殊浮動小数点サンプル値の変換", () => {
    /**
     * toWav() の PCM データ領域から指定インデックスの Int16 値を読み取る。
     * @param {ArrayBuffer} wav
     * @param {number}      index  サンプルインデックス (0-based)
     * @returns {number}     Int16 値 (-32768 ~ 32767)
     */
    function readSampleInt16(wav, index) {
      const view = new DataView(wav);
      return view.getInt16(44 + index * 2, true);
    }

    it("NaN サンプル値は Int16 の 0 に変換される", () => {
      // Math.max(-1, Math.min(1, NaN)) => NaN
      // NaN < 0 => false なので NaN * 0x7FFF => NaN
      // DataView.setInt16(offset, NaN) は 0 を書き込む
      const result = new AudioResult(new Float32Array([NaN]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 0);
    });

    it("Infinity サンプル値は Int16 最大値 (32767) にクリッピングされる", () => {
      // Infinity is left out of the peak and clamps to 32767.
      const result = new AudioResult(new Float32Array([Infinity]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 32767);
    });

    it("-Infinity サンプル値は -32767 にクリッピングされる", () => {
      // Non-finite samples do not count toward the peak (Go peakNormalize);
      // -Infinity clamps to -32767.
      const result = new AudioResult(new Float32Array([-Infinity]), 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), -32767);
    });

    it("NaN と通常サンプルが混在する場合", () => {
      const input = new Float32Array([0.5, NaN, -0.25]);
      const result = new AudioResult(input, 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 32767); // the finite peak
      assert.equal(readSampleInt16(wav, 1), 0); // NaN -> 0
      assert.equal(readSampleInt16(wav, 2), -16383); // -0.25 * 65534, truncated
    });

    it("Infinity と -Infinity が混在する場合", () => {
      const input = new Float32Array([Infinity, -Infinity, 0.1]);
      const result = new AudioResult(input, 22050);
      const wav = result.toWav();
      assert.equal(readSampleInt16(wav, 0), 32767); // +Inf -> max
      assert.equal(readSampleInt16(wav, 1), -32767); // -Inf -> min
      assert.equal(readSampleInt16(wav, 2), 32767); // Inf is not the peak
    });
  });
});
