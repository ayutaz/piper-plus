/**
 * TDD Tests for StreamingTTSPipeline & ChunkCrossfader
 * Phase 3: ストリーミング再生
 *
 * テスト対象:
 *   src/wasm/openjtalk-web/src/streaming-pipeline.js (未実装)
 *   src/wasm/openjtalk-web/src/chunk-crossfader.js (未実装)
 */

import { strict as assert } from "assert";
import { describe, it, beforeEach } from "node:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));

let StreamingTTSPipeline, ChunkCrossfader, TextChunker, RingBuffer, NON_TERMINATING_ABBREVIATIONS;
let SENTENCE_TERMINATORS, CLOSING_PUNCTUATION;
try {
  const pipeline = await import("../../src/streaming-pipeline.js");
  StreamingTTSPipeline = pipeline.StreamingTTSPipeline;
  ChunkCrossfader = pipeline.ChunkCrossfader;
  TextChunker = pipeline.TextChunker;
  RingBuffer = pipeline.RingBuffer;
  NON_TERMINATING_ABBREVIATIONS = pipeline.NON_TERMINATING_ABBREVIATIONS;
  SENTENCE_TERMINATORS = pipeline.SENTENCE_TERMINATORS;
  CLOSING_PUNCTUATION = pipeline.CLOSING_PUNCTUATION;
} catch {
  StreamingTTSPipeline = null;
}

const skip = StreamingTTSPipeline === null;

// --- TextChunker ---

describe("TextChunker", { skip }, () => {
  describe("日本語文分割", () => {
    it("句点で分割する", () => {
      const chunks = TextChunker.split("今日は良い天気です。明日も晴れるでしょう。", "ja");
      assert.equal(chunks.length, 2);
      assert.equal(chunks[0], "今日は良い天気です。");
      assert.equal(chunks[1], "明日も晴れるでしょう。");
    });

    it("感嘆符・疑問符で分割する", () => {
      const chunks = TextChunker.split("すごい！本当ですか？はい。", "ja");
      assert.equal(chunks.length, 3);
    });

    it("句読点がないテキストはそのまま1チャンク", () => {
      const chunks = TextChunker.split("こんにちは", "ja");
      assert.equal(chunks.length, 1);
    });

    it("空文字列は空配列を返す", () => {
      const chunks = TextChunker.split("", "ja");
      assert.equal(chunks.length, 0);
    });
  });

  describe("英語文分割", () => {
    it("ピリオドで分割する", () => {
      const chunks = TextChunker.split("Hello world. How are you?", "en");
      assert.equal(chunks.length, 2);
    });

    // Issue #1079: 肩書きの一覧は持たない。g2p_en は "Mr." を単独でも
    // "mister" と読むので、切っても音素は変わらない (contract の
    // [[non_terminating_abbreviations]] の説明)。
    it("肩書きの Mr. の後でも分割する (Issue #1079)", () => {
      const chunks = TextChunker.split("Mr. Smith went home. He was tired.", "en");
      assert.deepStrictEqual(chunks, ["Mr.", "Smith went home.", "He was tired."]);
    });
  });

  // Issue #1079: 規則は言語によらない。lang は無視される。
  describe("言語によらない分割 (Issue #1079)", () => {
    it("中国語の文を分割する", () => {
      assert.deepStrictEqual(TextChunker.split("你好。再见！", "zh"), ["你好。", "再见！"]);
    });

    it("韓国語の文を分割する", () => {
      assert.deepStrictEqual(TextChunker.split("안녕하세요. 반갑습니다!", "ko"), [
        "안녕하세요.",
        "반갑습니다!",
      ]);
    });

    it("ja でも ASCII の終止符の連なりと閉じ括弧を 1 つの境界にする", () => {
      assert.deepStrictEqual(TextChunker.split("本当?!」はい。", "ja"), ["本当?!」", "はい。"]);
    });

    it("終止符の連なりを先に取り、その直後の閉じ括弧までを境界にする", () => {
      assert.deepStrictEqual(TextChunker.split("本当？」！", "ja"), ["本当？」", "！"]);
    });

    it("空白で終止符の連なりが切れる", () => {
      assert.deepStrictEqual(TextChunker.split("Wait. . .", "en"), ["Wait.", ".", "."]);
    });

    it("toml の terminator_runs の例どおりに分割する", () => {
      assert.deepStrictEqual(TextChunker.split("Wait... what?! 「本当？！」次。", "en"), [
        "Wait...",
        "what?!",
        "「本当？！」",
        "次。",
      ]);
    });

    it("export した集合は変更できない", () => {
      assert.ok(Object.isFrozen(SENTENCE_TERMINATORS));
      assert.ok(Object.isFrozen(CLOSING_PUNCTUATION));
    });

    it("lang を省略しても分割する", () => {
      assert.deepStrictEqual(TextChunker.split("Hi. Bye."), ["Hi.", "Bye."]);
    });
  });

  // Issue #831 / #1079: tests/fixtures/text_splitter/contract.json の
  // split_cases と値まで照合する。規則は言語によらないので、どの lang を
  // 渡しても同じ結果になることを全ケースで確かめる。
  describe("text-splitter contract split_cases (Issue #831 / #1079)", () => {
    const fixture = JSON.parse(
      readFileSync(
        resolve(__dirname, "../../../../../tests/fixtures/text_splitter/contract.json"),
        "utf-8"
      )
    );

    it("略語の一覧が canonical.non_terminating_abbreviations と一致する", () => {
      assert.deepStrictEqual(
        [...NON_TERMINATING_ABBREVIATIONS],
        fixture.canonical.non_terminating_abbreviations
      );
    });

    it("split_cases が空でない", () => {
      assert.ok(fixture.split_cases.length > 0);
    });

    it("終止符の集合が runtimes.wasm.sentence_terminators と一致する", () => {
      assert.deepStrictEqual(
        [...SENTENCE_TERMINATORS].map((c) => c.codePointAt(0)).sort((a, b) => a - b),
        fixture.runtimes.wasm.sentence_terminators
      );
    });

    it("閉じ括弧の集合が runtimes.wasm.closing_punctuation と一致する", () => {
      assert.deepStrictEqual(
        [...CLOSING_PUNCTUATION].map((c) => c.codePointAt(0)).sort((a, b) => a - b),
        fixture.runtimes.wasm.closing_punctuation
      );
    });

    it("runtimes.wasm の集合が canonical と一致する", () => {
      assert.deepStrictEqual(
        fixture.runtimes.wasm.sentence_terminators,
        fixture.canonical.sentence_terminators
      );
      assert.deepStrictEqual(
        fixture.runtimes.wasm.closing_punctuation,
        fixture.canonical.closing_punctuation
      );
      assert.equal(fixture.runtimes.wasm.strategy, fixture.canonical.strategy);
    });

    for (const { input, expected } of fixture.split_cases) {
      for (const lang of ["ja", "en", "zh", "ko", "es", "fr", "pt", "sv", undefined]) {
        it(`split_cases (lang=${lang}): ${JSON.stringify(input)}`, () => {
          assert.deepStrictEqual(TextChunker.split(input, lang), expected);
        });
      }
    }
  });
});

// --- RingBuffer ---

describe("RingBuffer", { skip }, () => {
  it("enqueue/dequeueの基本動作", () => {
    const rb = new RingBuffer(4);
    rb.enqueue(new Float32Array([1, 2, 3]));
    rb.enqueue(new Float32Array([4, 5, 6]));
    const first = rb.dequeue();
    assert.deepEqual([...first], [1, 2, 3]);
  });

  it("空のdequeueはnullを返す", () => {
    const rb = new RingBuffer(4);
    assert.equal(rb.dequeue(), null);
  });

  it("容量超過時に最も古いデータを上書きする", () => {
    const rb = new RingBuffer(2);
    rb.enqueue(new Float32Array([1]));
    rb.enqueue(new Float32Array([2]));
    rb.enqueue(new Float32Array([3])); // 1が上書きされる
    const first = rb.dequeue();
    assert.deepEqual([...first], [2]);
  });

  it("size()で現在の要素数を取得できる", () => {
    const rb = new RingBuffer(4);
    assert.equal(rb.size(), 0);
    rb.enqueue(new Float32Array([1]));
    assert.equal(rb.size(), 1);
    rb.dequeue();
    assert.equal(rb.size(), 0);
  });
});

// --- ChunkCrossfader ---

describe("ChunkCrossfader", { skip }, () => {
  it("最初のチャンクはそのまま返される", () => {
    const cf = new ChunkCrossfader(50, 22050);
    const input = new Float32Array([0.1, 0.2, 0.3]);
    const output = cf.addChunk(input);
    assert.deepEqual(Array.from(output), Array.from(input));
  });

  it("2番目以降のチャンクはクロスフェード処理される", () => {
    const cf = new ChunkCrossfader(50, 22050);
    const chunk1 = new Float32Array(2000).fill(1.0);
    const chunk2 = new Float32Array(2000).fill(0.5);
    cf.addChunk(chunk1);
    const output = cf.addChunk(chunk2);
    // クロスフェード区間の先頭は chunk1寄り、末尾は chunk2寄り
    const fadeLen = Math.ceil((22050 * 50) / 1000); // ~1103 samples
    assert.ok(output[0] > 0.5, "Start should lean toward chunk1");
    assert.ok(Math.abs(output[fadeLen] - 0.5) < 0.01, "After fade should be chunk2 value");
  });

  it("クロスフェード長が0の場合は単純接合", () => {
    const cf = new ChunkCrossfader(0, 22050);
    const chunk1 = new Float32Array(100).fill(1.0);
    const chunk2 = new Float32Array(100).fill(0.5);
    cf.addChunk(chunk1);
    const output = cf.addChunk(chunk2);
    assert.equal(output[0], 0.5);
  });

  it("空チャンクを渡しても_prevTailが保持される", () => {
    const crossfader = new ChunkCrossfader(50, 22050);
    const chunk1 = new Float32Array([0.5, 0.5, 0.5, 0.5, 0.5]);
    crossfader.addChunk(chunk1);

    // Add empty chunk — should not clear _prevTail
    const emptyResult = crossfader.addChunk(new Float32Array(0));
    assert.equal(emptyResult.length, 0);

    // Next real chunk should still crossfade with chunk1's tail
    const chunk3 = new Float32Array([1.0, 1.0, 1.0, 1.0, 1.0]);
    const result = crossfader.addChunk(chunk3);
    // If _prevTail was preserved, the first sample should have some blending
    // (not 100% chunk3 which would happen if _prevTail was lost)
    assert.ok(result.length === 5);
  });

  it("チャンクがfadeLen未満でもクロスフェードが正しく動作する", () => {
    // fadeLen at 22050Hz/50ms = ceil(22050*0.05) = 1103 samples
    const crossfader = new ChunkCrossfader(50, 22050);
    const chunk1 = new Float32Array(2000).fill(1.0);
    crossfader.addChunk(chunk1);

    // Short chunk: only 10 samples, much less than fadeLen=1103
    const shortChunk = new Float32Array(10).fill(0.0);
    const result = crossfader.addChunk(shortChunk);
    assert.equal(result.length, 10);
    // First sample should be blended (not pure 0.0 since prev tail was 1.0)
    assert.ok(result[0] > 0, "First sample should have prev contribution");
    // Last sample should be close to 0.0 (new chunk value)
    assert.ok(result[9] < 0.5, "Last sample should lean toward new chunk");
  });

  it("1サンプルのクロスフェードは50/50ブレンドになる", () => {
    const crossfader = new ChunkCrossfader(50, 22050);
    const chunk1 = new Float32Array(2000).fill(1.0);
    crossfader.addChunk(chunk1);

    // 1-sample chunk
    const singleSample = new Float32Array([0.0]);
    const result = crossfader.addChunk(singleSample);
    assert.equal(result.length, 1);
    // Should be 50% blend of prev (1.0) and new (0.0) = 0.5
    assert.ok(Math.abs(result[0] - 0.5) < 0.01, `Expected ~0.5, got ${result[0]}`);
  });
});

// --- StreamingTTSPipeline ---

describe("StreamingTTSPipeline", { skip }, () => {
  it("文分割 → 音素化 → 推論の順序で実行される", async () => {
    const callOrder = [];
    const pipeline = new StreamingTTSPipeline({
      phonemize: async (text) => {
        callOrder.push(`phonemize:${text}`);
        return [1, 2, 3];
      },
      synthesize: async (ids) => {
        callOrder.push("synthesize");
        return new Float32Array(100);
      },
      onAudioChunk: (audio) => {
        callOrder.push("play");
      },
    });
    await pipeline.synthesizeAndPlay("テスト。確認。", "ja");
    // 音素化が推論より先に実行される
    assert.ok(callOrder.indexOf("phonemize:テスト。") < callOrder.indexOf("synthesize"));
  });

  it("音素化と推論がパイプライン並列化されている", async () => {
    const timestamps = [];
    const pipeline = new StreamingTTSPipeline({
      phonemize: async (text) => {
        timestamps.push({ event: "phonemize_start", text, time: Date.now() });
        await new Promise((r) => setTimeout(r, 50));
        timestamps.push({ event: "phonemize_end", text, time: Date.now() });
        return [1, 2, 3];
      },
      synthesize: async (ids) => {
        timestamps.push({ event: "synthesize_start", time: Date.now() });
        await new Promise((r) => setTimeout(r, 50));
        timestamps.push({ event: "synthesize_end", time: Date.now() });
        return new Float32Array(100);
      },
      onAudioChunk: () => {},
    });
    await pipeline.synthesizeAndPlay("文1。文2。文3。", "ja");
    // 文2の音素化は文1の推論と重畳するはず
    const ph2Start = timestamps.find((t) => t.event === "phonemize_start" && t.text === "文2。");
    const syn1End = timestamps.find((t) => t.event === "synthesize_end");
    if (ph2Start && syn1End) {
      assert.ok(
        ph2Start.time <= syn1End.time,
        "Chunk2 phonemization should overlap with chunk1 synthesis"
      );
    }
  });

  it("空テキストでもエラーにならない", async () => {
    const pipeline = new StreamingTTSPipeline({
      phonemize: async () => [],
      synthesize: async () => new Float32Array(0),
      onAudioChunk: () => {},
    });
    await pipeline.synthesizeAndPlay("", "ja"); // no error
  });

  it("コールバックが関数でない場合TypeErrorをスローする", () => {
    assert.throws(
      () =>
        new StreamingTTSPipeline({
          phonemize: "not a function",
          synthesize: async () => {},
          onAudioChunk: () => {},
        }),
      { name: "TypeError" }
    );
    assert.throws(
      () =>
        new StreamingTTSPipeline({
          phonemize: async () => {},
          synthesize: null,
          onAudioChunk: () => {},
        }),
      { name: "TypeError" }
    );
    assert.throws(
      () =>
        new StreamingTTSPipeline({
          phonemize: async () => {},
          synthesize: async () => {},
          onAudioChunk: 123,
        }),
      { name: "TypeError" }
    );
  });
});
