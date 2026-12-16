/**
 * DictLoader default-source tests (#1075).
 *
 * The default Japanese dictionary is the pyopenjtalk-plus 0.4.1.post9 sdist,
 * the same pinned archive the C++ and C# runtimes download. These tests stub
 * fetch, Web Crypto and IndexedDB, so they never touch the network.
 *
 * Run: node --test src/wasm/g2p/test/test-dict-loader.js
 */

import { describe, it, beforeEach, afterEach } from "node:test";
import assert from "node:assert/strict";
import { gzipSync } from "node:zlib";

import { DictLoader } from "../src/dict-loader.js";

const POST9_URL =
  "https://files.pythonhosted.org/packages/1a/e7/03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/pyopenjtalk_plus-0.4.1.post9.tar.gz";
const POST9_SHA256 = "cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99";
const POST9_PREFIX = "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/";
const DICT_FILES = [
  "char.bin",
  "matrix.bin",
  "sys.dic",
  "unk.dic",
  "left-id.def",
  "pos-id.def",
  "rewrite.def",
  "right-id.def",
];

// ---- Archive helpers ----------------------------------------------------------

function tarHeader(name, size) {
  const header = new Uint8Array(512);
  const enc = new TextEncoder();
  header.set(enc.encode(name).subarray(0, 100), 0);
  header.set(enc.encode("0000644\0"), 100);
  header.set(enc.encode("0000000\0"), 108);
  header.set(enc.encode("0000000\0"), 116);
  header.set(enc.encode(size.toString(8).padStart(11, "0") + "\0"), 124);
  header.set(enc.encode("00000000000\0"), 136);
  header.fill(0x20, 148, 156);
  header[156] = 0x30;
  header.set(enc.encode("ustar\0" + "00"), 257);
  let sum = 0;
  for (const b of header) {
    sum += b;
  }
  header.set(enc.encode(sum.toString(8).padStart(6, "0") + "\0 "), 148);
  return header;
}

function buildTarGz(entries) {
  const parts = [];
  for (const [name, text] of entries) {
    const data = new TextEncoder().encode(text);
    parts.push(tarHeader(name, data.length));
    const padded = new Uint8Array(Math.ceil(data.length / 512) * 512);
    padded.set(data);
    parts.push(padded);
  }
  parts.push(new Uint8Array(1024));
  return gzipSync(Buffer.concat(parts.map((p) => Buffer.from(p))));
}

function post9LikeArchive({ omit = null } = {}) {
  const entries = [
    ["pyopenjtalk_plus-0.4.1.post9/lib/open_jtalk/src/mecab/src/char.bin", "decoy"],
    ["pyopenjtalk_plus-0.4.1.post9/PKG-INFO", "Name: pyopenjtalk-plus"],
  ];
  for (const file of DICT_FILES) {
    if (file !== omit) {
      entries.push([POST9_PREFIX + file, `post9:${file}`]);
    }
  }
  entries.push([POST9_PREFIX + "COPYING", "license"]);
  return buildTarGz(entries);
}

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out.buffer;
}

// ---- Minimal IndexedDB stub ---------------------------------------------------

function fakeIndexedDB() {
  const rows = new Map();
  const request = (fn) => {
    const req = {};
    globalThis.queueMicrotask(() => {
      req.result = fn();
      req.onsuccess?.();
    });
    return req;
  };
  const store = {
    get: (key) => request(() => rows.get(key)),
    put: (value) => request(() => rows.set(value.key, value)),
    clear: () => request(() => rows.clear()),
  };
  const db = {
    objectStoreNames: { contains: () => true },
    transaction: () => ({ objectStore: () => store }),
  };
  return {
    rows,
    open: () => request(() => db),
  };
}

// ---- Tests --------------------------------------------------------------------

describe("DictLoader default dictionary source", () => {
  let saved;
  let fetched;
  let archive;
  let digestHex;
  let idb;

  beforeEach(() => {
    saved = {
      fetch: globalThis.fetch,
      indexedDB: globalThis.indexedDB,
      digest: globalThis.crypto.subtle.digest,
    };
    fetched = [];
    archive = post9LikeArchive();
    digestHex = POST9_SHA256;
    idb = fakeIndexedDB();
    globalThis.indexedDB = idb;
    globalThis.fetch = async (url) => {
      fetched.push(url);
      return new globalThis.Response(archive);
    };
    globalThis.crypto.subtle.digest = async () => hexToBytes(digestHex);
  });

  afterEach(() => {
    globalThis.fetch = saved.fetch;
    globalThis.indexedDB = saved.indexedDB;
    globalThis.crypto.subtle.digest = saved.digest;
  });

  it("downloads the pinned pyopenjtalk-plus 0.4.1.post9 sdist", async () => {
    await new DictLoader().loadJaDict();
    assert.deepEqual(fetched, [POST9_URL]);
  });

  it("takes the eight MeCab files from pyopenjtalk/dictionary/ only", async () => {
    const { dictFiles } = await new DictLoader().loadJaDict();
    assert.deepEqual(Object.keys(dictFiles).sort(), [...DICT_FILES].sort());
    for (const file of DICT_FILES) {
      assert.equal(new TextDecoder().decode(dictFiles[file]), `post9:${file}`);
    }
    const cached = [...idb.rows.keys()].sort();
    assert.deepEqual(cached, DICT_FILES.map((f) => `dict/${f}`).sort());
  });

  it("rejects an archive whose SHA-256 is not the pinned post9 hash", async () => {
    digestHex = "fe6ba0e43542cef98339abdffd903e062008ea170b04e7e2a35da805902f382a";
    await assert.rejects(new DictLoader().loadJaDict(), /SHA-256 verification failed/);
    assert.equal(idb.rows.size, 0);
  });

  it("fails when a dictionary member is missing instead of caching a partial set", async () => {
    archive = post9LikeArchive({ omit: "sys.dic" });
    await assert.rejects(
      new DictLoader().loadJaDict(),
      /"sys\.dic" not found in archive \(expected "pyopenjtalk_plus-0\.4\.1\.post9\/pyopenjtalk\/dictionary\/sys\.dic"\)/
    );
    assert.equal(idb.rows.size, 0);
  });

  it("auto-detects the root of a custom archive and skips the hash check", async () => {
    archive = buildTarGz(DICT_FILES.map((f) => [`my_dic/${f}`, `custom:${f}`]));
    digestHex = "00".repeat(32);
    const { dictFiles } = await new DictLoader().loadJaDict({
      dictUrl: "https://example.com/custom.tar.gz",
    });
    assert.deepEqual(fetched, ["https://example.com/custom.tar.gz"]);
    assert.equal(new TextDecoder().decode(dictFiles["sys.dic"]), "custom:sys.dic");
  });
});
