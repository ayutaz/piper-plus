import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { resolveSpeakerEmbeddingDim } from "../../src/index.js";
import { parseConfigJson } from "../../src/config-contract.js";
import {
  checkIdValue,
  checkSpeakerEmbeddingType,
  createIdFeeds,
  createSpeakerFeeds,
  readInputContract,
  readSpeakerInputContract,
  readSynthesisOutputs,
} from "../../src/onnx-input-contract.js";

/** The error's message starts with the wrong-dim prefix ([runtime_feed]). */
const WRONG_DIM = (err) =>
  err instanceof Error && err.message.startsWith("piper-plus: speaker_embedding: wrong-dim");

const ort = {
  Tensor: class {
    constructor(type, data, dims) {
      Object.assign(this, { type, data, dims });
    }
  },
};
function session(dim = 256, maskShape = ["batch", 1]) {
  const inputMetadata = [
    { name: "speaker_embedding", isTensor: true, type: "float32", shape: ["batch", dim] },
  ];
  if (maskShape) {
    inputMetadata.push({
      name: "speaker_embedding_mask",
      isTensor: true,
      type: "int64",
      shape: maskShape,
    });
  }
  return { inputNames: inputMetadata.map((m) => m.name), inputMetadata };
}

describe("ONNX speaker input contract", () => {
  for (const dim of [192, 256, 320]) {
    it(`uses the declared ${dim}-dimensional zero embedding and rank-2 mask`, () => {
      const feeds = createSpeakerFeeds(ort, readSpeakerInputContract(session(dim)));
      assert.deepEqual(feeds.speaker_embedding.dims, [1, dim]);
      assert.equal(feeds.speaker_embedding.data.length, dim);
      assert.ok(feeds.speaker_embedding.data.every((x) => x === 0));
      assert.deepEqual(feeds.speaker_embedding_mask.dims, [1, 1]);
      assert.deepEqual(Array.from(feeds.speaker_embedding_mask.data), [0n]);
    });
  }
  it("passes a supplied embedding unchanged with mask=1", () => {
    const emb = new Float32Array(256).fill(0.1);
    const feeds = createSpeakerFeeds(ort, readSpeakerInputContract(session()), emb);
    assert.strictEqual(feeds.speaker_embedding.data, emb);
    assert.deepEqual(Array.from(feeds.speaker_embedding_mask.data), [1n]);
  });
  it("preserves a declared rank-1 mask", () => {
    const feeds = createSpeakerFeeds(ort, readSpeakerInputContract(session(192, ["batch"])));
    assert.deepEqual(feeds.speaker_embedding_mask.dims, [1]);
  });
  it("does not feed an undeclared mask", () => {
    const feeds = createSpeakerFeeds(ort, readSpeakerInputContract(session(192, null)));
    assert.equal(feeds.speaker_embedding_mask, undefined);
  });
  it("does not add speaker feeds to a model without speaker inputs", () => {
    const contract = readSpeakerInputContract({ inputNames: ["input"] });
    assert.deepEqual(createSpeakerFeeds(ort, contract), {});
    // An embedding for a graph without the input is not fed and is not an
    // error (inference-input-contract.toml [speaker_embedding.api]
    // undeclared_input, B-2 D13); its type is still checked.
    assert.deepEqual(createSpeakerFeeds(ort, contract, new Float32Array(192)), {});
    assert.throws(
      () => createSpeakerFeeds(ort, contract, new Float32Array(192).fill(NaN)),
      (err) =>
        err instanceof TypeError && /^piper-plus: speaker_embedding: wrong-dtype/.test(err.message)
    );
  });
  for (const emb of [new Float32Array(192), new Float32Array(0), new Float32Array(257)]) {
    it(`rejects a ${emb.length}-value embedding for a 256-wide input with wrong-dim`, () => {
      assert.throws(
        () => createSpeakerFeeds(ort, readSpeakerInputContract(session()), emb),
        WRONG_DIM
      );
    });
  }
  for (const emb of [
    new Float32Array(256).fill(NaN),
    new Float32Array(256).fill(Infinity),
    new Float32Array(192).fill(-Infinity),
  ]) {
    it(`rejects a non-finite embedding length=${emb.length} first=${emb[0]} with wrong-dtype`, () => {
      // Checked before the width ([speaker_embedding.api] non_finite, B-2 D1).
      assert.throws(
        () => createSpeakerFeeds(ort, readSpeakerInputContract(session()), emb),
        (err) =>
          err instanceof TypeError &&
          /^piper-plus: speaker_embedding: wrong-dtype/.test(err.message)
      );
    });
  }
  it("rejects non-Float32Array input", () => {
    assert.throws(
      () => createSpeakerFeeds(ort, readSpeakerInputContract(session()), [1]),
      (err) =>
        err instanceof TypeError && /^piper-plus: speaker_embedding: wrong-dtype/.test(err.message)
    );
  });
  it("a dynamic dimension takes config.json speaker_embedding_dim for the zeros and the caller embedding", () => {
    // Issue #1082 (docs/spec/inference-input-contract.toml): the width is
    // resolved when the voice is loaded; no width (192, 256) is assumed.
    for (const dim of [192, 256]) {
      const contract = readSpeakerInputContract(session("embedding_dim"), {
        speaker_embedding_dim: dim,
      });
      assert.equal(contract.embedding.dim, dim);
      const fallback = createSpeakerFeeds(ort, contract);
      assert.deepEqual(fallback.speaker_embedding.dims, [1, dim]);
      assert.equal(fallback.speaker_embedding.data.length, dim);
      assert.ok(fallback.speaker_embedding.data.every((x) => x === 0));
      assert.equal(fallback.speaker_embedding_mask.data[0], 0n);
      const emb = new Float32Array(dim).fill(0.1);
      const given = createSpeakerFeeds(ort, contract, emb);
      assert.deepEqual(given.speaker_embedding.dims, [1, dim]);
      assert.strictEqual(given.speaker_embedding.data, emb);
      assert.equal(given.speaker_embedding_mask.data[0], 1n);
      for (const width of [0, dim - 1, dim + 1, dim === 192 ? 256 : 192]) {
        assert.throws(
          () => createSpeakerFeeds(ort, contract, new Float32Array(width)),
          (err) => WRONG_DIM(err) && err.message.includes(`expected ${dim} values, got ${width}`),
          `width ${width}`
        );
      }
    }
  });
  for (const dynamic of ["embedding_dim", -1, 0]) {
    it(`a dynamic dimension ${JSON.stringify(dynamic)} without speaker_embedding_dim fails with dim-unknown`, () => {
      for (const config of [undefined, null, {}, { speaker_embedding_dim: null }]) {
        assert.throws(
          () => readSpeakerInputContract(session(dynamic), config),
          (err) =>
            err.message.startsWith("piper-plus: speaker_embedding: dim-unknown (") &&
            err.code === "dim-unknown",
          JSON.stringify(config)
        );
      }
      assert.throws(() => readInputContract(session(dynamic), {}), {
        message: /^piper-plus: speaker_embedding: dim-unknown/,
      });
    });
  }
  it("a static dimension is checked against speaker_embedding_dim (config-dim-mismatch)", () => {
    assert.equal(
      readSpeakerInputContract(session(192), { speaker_embedding_dim: 192 }).embedding.dim,
      192
    );
    assert.equal(readSpeakerInputContract(session(256), {}).embedding.dim, 256);
    assert.throws(
      () => readSpeakerInputContract(session(192), { speaker_embedding_dim: 256 }),
      (err) =>
        err.message ===
          "piper-plus: speaker_embedding: config-dim-mismatch (model declares 192, config speaker_embedding_dim is 256)" &&
        err.code === "config-dim-mismatch"
    );
  });
  for (const value of [0, -1, 1.5, "192", true, false, [192], { dim: 192 }]) {
    it(`speaker_embedding_dim ${JSON.stringify(value)} is invalid-config-dim`, () => {
      for (const dim of [192, "embedding_dim"]) {
        assert.throws(
          () => readSpeakerInputContract(session(dim), { speaker_embedding_dim: value }),
          (err) =>
            err.message.startsWith("piper-plus: speaker_embedding: invalid-config-dim (") &&
            err.code === "invalid-config-dim" &&
            !(err instanceof TypeError),
          `graph ${dim}`
        );
      }
    });
  }
  describe("config.json text: speaker_embedding_dim must be a JSON integer literal", () => {
    const INVALID = (literal) => (err) =>
      err.code === "invalid-config-dim" &&
      err.message ===
        `piper-plus: speaker_embedding: invalid-config-dim (config speaker_embedding_dim ${literal} must be a positive integer)`;
    for (const literal of ["192.0", "1.92e2", "192E0", "192e+0", "19200e-2"]) {
      it(`${literal} is invalid-config-dim although JSON.parse gives 192`, () => {
        const config = parseConfigJson(`{"speaker_embedding_dim": ${literal}}`);
        assert.equal(config.speaker_embedding_dim, 192);
        for (const dim of [192, "embedding_dim"]) {
          assert.throws(
            () => resolveSpeakerEmbeddingDim(dim, config),
            INVALID(literal),
            `graph ${dim}`
          );
          assert.throws(
            () => readSpeakerInputContract(session(dim), config),
            INVALID(literal),
            `contract, graph ${dim}`
          );
        }
      });
    }
    it("the integer literal 192 is accepted", () => {
      const config = parseConfigJson(
        '{"audio": {"sample_rate": 22050}, "speaker_embedding_dim": 192}'
      );
      assert.equal(resolveSpeakerEmbeddingDim(192, config), 192);
      assert.equal(resolveSpeakerEmbeddingDim("embedding_dim", config), 192);
    });
    it("only the top-level key is read", () => {
      const config = parseConfigJson(
        '{"inference": {"speaker_embedding_dim": 1.0}, "speaker_embedding_dim": 192}'
      );
      assert.equal(resolveSpeakerEmbeddingDim("embedding_dim", config), 192);
    });
    it("a model without speaker_embedding ignores the literal", () => {
      assert.equal(
        resolveSpeakerEmbeddingDim(null, parseConfigJson('{"speaker_embedding_dim": 192.0}')),
        null
      );
    });
    it("a config object built in code has no literal: 192.0 is 192", () => {
      assert.equal(resolveSpeakerEmbeddingDim(192, { speaker_embedding_dim: 192.0 }), 192);
      const copy = { ...parseConfigJson('{"speaker_embedding_dim": 192.0}') };
      assert.equal(resolveSpeakerEmbeddingDim(192, copy), 192);
    });
    it("a value changed after parsing is checked as the new value", () => {
      const config = parseConfigJson('{"speaker_embedding_dim": 192.0}');
      config.speaker_embedding_dim = 256;
      assert.equal(resolveSpeakerEmbeddingDim("embedding_dim", config), 256);
    });
    it("without JSON.parse source text access the value is checked as a number", () => {
      const original = JSON.parse;
      JSON.parse = (text, reviver) =>
        original(
          text,
          reviver &&
            function (key, value) {
              return reviver.call(this, key, value);
            }
        );
      let config;
      try {
        config = parseConfigJson('{"speaker_embedding_dim": 192.0}');
      } finally {
        JSON.parse = original;
      }
      assert.equal(resolveSpeakerEmbeddingDim(192, config), 192);
      assert.throws(() => parseConfigJson("{not json"), SyntaxError);
    });
  });
  it("a model without speaker_embedding ignores speaker_embedding_dim", () => {
    const contract = readSpeakerInputContract(
      { inputNames: ["input"] },
      { speaker_embedding_dim: "x" }
    );
    assert.equal(contract.embedding, null);
    assert.equal(resolveSpeakerEmbeddingDim(null, { speaker_embedding_dim: 0 }), null);
    assert.equal(
      resolveSpeakerEmbeddingDim("d", { speaker_embedding_dim: -1 }, { hasInput: false }),
      null
    );
  });
  it("resolveSpeakerEmbeddingDim is exported from the package entry", () => {
    assert.equal(resolveSpeakerEmbeddingDim(192, null), 192);
    assert.equal(resolveSpeakerEmbeddingDim("embedding_dim", { speaker_embedding_dim: 256 }), 256);
    assert.equal(resolveSpeakerEmbeddingDim(-1, { speaker_embedding_dim: 192 }), 192);
  });
  for (const value of [[1], new Float64Array(256), "abc", 1, {}]) {
    it(`checkSpeakerEmbeddingType refuses ${Object.prototype.toString.call(value)} with wrong-dtype`, () => {
      assert.throws(
        () => checkSpeakerEmbeddingType(value),
        (err) =>
          err instanceof TypeError &&
          err.code === "wrong-dtype" &&
          err.message.startsWith("piper-plus: speaker_embedding: wrong-dtype (")
      );
    });
  }
  it("checkSpeakerEmbeddingType lets undefined / null through unless required", () => {
    checkSpeakerEmbeddingType(undefined);
    checkSpeakerEmbeddingType(null);
    checkSpeakerEmbeddingType(new Float32Array(1));
    for (const value of [undefined, null]) {
      assert.throws(() => checkSpeakerEmbeddingType(value, true), {
        name: "TypeError",
        message: /^piper-plus: speaker_embedding: wrong-dtype /,
      });
    }
  });
  it("takes a symbolic dimension from config.json, and refuses to guess it", () => {
    // Issue #1082: the width is resolved when the voice is loaded, from
    // config.json speaker_embedding_dim; an explicit embedding does not
    // supply it.
    assert.throws(
      () => readSpeakerInputContract(session("embedding_dim")),
      /^Error: piper-plus: speaker_embedding: dim-unknown/
    );
    const contract = readSpeakerInputContract(session("embedding_dim"), {
      speaker_embedding_dim: 320,
    });
    assert.deepEqual(createSpeakerFeeds(ort, contract).speaker_embedding.dims, [1, 320]);
    assert.deepEqual(
      createSpeakerFeeds(ort, contract, new Float32Array(320)).speaker_embedding.dims,
      [1, 320]
    );
    assert.throws(
      () => createSpeakerFeeds(ort, contract, new Float32Array(256)),
      /piper-plus: speaker_embedding: wrong-dim/
    );
  });
  it("checks config.json speaker_embedding_dim against a static dimension", () => {
    assert.equal(
      readSpeakerInputContract(session(192), { speaker_embedding_dim: 192 }).embedding.dim,
      192
    );
    assert.throws(
      () => readSpeakerInputContract(session(192), { speaker_embedding_dim: 256 }),
      /piper-plus: speaker_embedding: config-dim-mismatch/
    );
    assert.throws(
      () => readSpeakerInputContract(session(192), { speaker_embedding_dim: 0 }),
      /piper-plus: speaker_embedding: invalid-config-dim/
    );
  });
  for (const dim of [0, -1]) {
    it(`reads a ${dim} dimension as dynamic (dim-unknown without config.json)`, () => {
      assert.throws(
        () => readSpeakerInputContract(session(dim)),
        /piper-plus: speaker_embedding: dim-unknown/
      );
      const contract = readSpeakerInputContract(session(dim), { speaker_embedding_dim: 192 });
      assert.deepEqual(createSpeakerFeeds(ort, contract).speaker_embedding.dims, [1, 192]);
    });
  }
  it("explains missing metadata on older runtimes", () => {
    assert.throws(
      () => readSpeakerInputContract({ inputNames: ["speaker_embedding"] }),
      /inputMetadata.*onnxruntime-node >=1\.22/
    );
  });
  it("rejects an input name whose metadata is absent", () => {
    const s = session();
    s.inputMetadata.pop();
    assert.throws(() => readSpeakerInputContract(s), /speaker_embedding_mask.*metadata/i);
  });
  for (const [name, change] of [
    [
      "embedding dtype",
      (s) => {
        s.inputMetadata[0].type = "float64";
      },
    ],
    [
      "embedding rank",
      (s) => {
        s.inputMetadata[0].shape = [256];
      },
    ],
    [
      "fixed batch > 1",
      (s) => {
        s.inputMetadata[0].shape = [2, 256];
      },
    ],
    [
      "mask dtype",
      (s) => {
        s.inputMetadata[1].type = "float32";
      },
    ],
    [
      "mask rank",
      (s) => {
        s.inputMetadata[1].shape = [1, 1, 1];
      },
    ],
    [
      "mask width",
      (s) => {
        s.inputMetadata[1].shape = ["batch", 2];
      },
    ],
    [
      "dynamic mask width",
      (s) => {
        s.inputMetadata[1].shape = ["batch", "width"];
      },
    ],
  ]) {
    it(`rejects unsupported ${name}`, () => {
      const s = session();
      change(s);
      assert.throws(() => readSpeakerInputContract(s), /speaker_embedding/);
    });
  }
});

describe("sid / lid feeds and ids ([runtime_feed], [runtime_feed.jsonl_ids])", () => {
  const idSession = (sidShape = ["batch"]) => ({
    inputNames: ["input", "sid", "lid"],
    inputMetadata: [
      { name: "sid", isTensor: true, type: "int64", shape: sidShape },
      { name: "lid", isTensor: true, type: "int64", shape: ["batch"] },
    ],
  });
  it("feeds sid / lid whenever declared: the id, else 0", () => {
    const contract = readInputContract(idSession());
    const none = createIdFeeds(ort, contract);
    assert.deepEqual([none.sid.data[0], none.lid.data[0]], [0n, 0n]);
    const given = createIdFeeds(ort, contract, { speakerId: 3, languageId: 5 });
    assert.deepEqual([given.sid.data[0], given.lid.data[0]], [3n, 5n]);
    assert.deepEqual(given.sid.dims, [1]);
  });
  it("feeds a legacy [1] sid with the declared rank", () => {
    const feeds = createIdFeeds(ort, readInputContract(idSession([1])), { speakerId: 1 });
    assert.deepEqual(feeds.sid.dims, [1]);
    assert.equal(feeds.sid.data[0], 1n);
  });
  for (const [value, code] of [
    ["1", "wrong-dtype"],
    [1.5, "wrong-dtype"],
    [true, "wrong-dtype"],
    [[1], "wrong-dtype"],
    [{}, "wrong-dtype"],
    [Number.NaN, "wrong-dtype"],
    [-1, "out-of-range"],
    [2 ** 53, "out-of-range"],
  ]) {
    it(`refuses ${JSON.stringify(value)} with ${code}`, () => {
      for (const name of ["speaker_id", "language_id"]) {
        assert.throws(
          () => checkIdValue(value, name),
          (err) => err.message.startsWith(`piper-plus: ${name}: ${code}`)
        );
      }
      assert.throws(
        () => createIdFeeds(ort, readInputContract(idSession()), { speakerId: value }),
        (err) => err.message.startsWith(`piper-plus: speaker_id: ${code}`)
      );
    });
  }
  it("null / undefined are not given", () => {
    assert.equal(checkIdValue(null, "speaker_id"), null);
    assert.equal(checkIdValue(undefined, "language_id"), null);
    assert.equal(checkIdValue(0, "speaker_id"), 0);
  });
  it("a BigInt id is read exactly within int64 (bin/piper-cli.js JSONL ids)", () => {
    const max = 2n ** 63n - 1n;
    assert.equal(checkIdValue(max, "speaker_id"), max);
    const feeds = createIdFeeds(ort, readInputContract(idSession()), { speakerId: max });
    assert.equal(feeds.sid.data[0], max);
    for (const value of [-1n, 2n ** 63n]) {
      assert.throws(
        () => checkIdValue(value, "speaker_id"),
        (err) => err.message.startsWith("piper-plus: speaker_id: out-of-range")
      );
    }
  });
});

describe("readSynthesisOutputs ([runtime_feed] read_outputs_by_name)", () => {
  const f32 = (n) => ({ type: "float32", data: new Float32Array(n).fill(0.5) });
  it("reads the audio and durations by name, whatever the order", () => {
    const { audio, durations, durationsWarning } = readSynthesisOutputs({
      durations: f32(3),
      output: f32(8),
    });
    assert.equal(audio.length, 8);
    assert.equal(durations.length, 3);
    assert.equal(durationsWarning, null);
  });
  it("refuses a graph without an output named output", () => {
    assert.throws(
      () => readSynthesisOutputs({ audio: f32(8), durations: f32(3) }),
      /^Error: piper-plus: output: missing|piper-plus: output: missing/
    );
  });
  it("refuses a float16 audio output", () => {
    assert.throws(
      () => readSynthesisOutputs({ output: { type: "float16", data: new Uint16Array(8) } }),
      (err) => err.message.startsWith("piper-plus: output: wrong-dtype")
    );
  });
  it("treats non-float32 durations as absent, with the warning", () => {
    const { audio, durations, durationsWarning } = readSynthesisOutputs({
      output: f32(8),
      durations: { type: "int64", data: new BigInt64Array(3) },
    });
    assert.equal(audio.length, 8);
    assert.equal(durations, null);
    assert.match(durationsWarning, /^piper-plus: durations: wrong-dtype/);
  });
  it("no durations output: null, no warning", () => {
    const result = readSynthesisOutputs({ output: f32(8) });
    assert.equal(result.durations, null);
    assert.equal(result.durationsWarning, null);
  });
});
