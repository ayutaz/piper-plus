// Persistent Mecari (WASM build) analyzer for the piper-plus experiment.
//
// usage: node mecari_server.js --wasm <dir> --models <dir> --model <id>
//
// Loads <models>/<id>.bin.xz once, prints "ready" on stderr, then answers one
// request per line: stdin {"text": str} -> stdout one JSON line
//   {"ok": true, "normalized_text": str, "tokens": [
//     {"surface", "is_semiotic", "parts": [{"pron", "has_accent", "phrase_start", "accent_type"}]}]}
//   {"ok": false, "error": str}
// `accent_type` is the downstep mora position within that pron part (0 = none).
// Exits when stdin closes. Based on mecari-eval/node/mecari_run.js.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) {
    args[argv[i].replace(/^--/, "")] = argv[i + 1];
  }
  for (const k of ["wasm", "models", "model"]) {
    if (!args[k]) throw new Error(`--${k} is required`);
  }
  return args;
}

function check(status, what) {
  if (!status.ok) throw new Error(`${what}: ${status.message}`);
}

function loadModel(m, eng, modelsDir, id) {
  const buf = fs.readFileSync(path.join(modelsDir, `${id}.bin.xz`));
  const dec = new m.StreamingXzDecompressor();
  const CH = 1 << 20;
  const ptr = m.AllocBuffer(CH);
  try {
    for (let off = 0; off < buf.length; off += CH) {
      const chunk = buf.subarray(off, off + CH);
      m.HEAPU8.set(chunk, ptr);
      check(dec.feedChunkPtr(ptr, chunk.length), `decompress ${id}`);
    }
  } finally {
    m.FreeBuffer(ptr);
  }
  check(eng.loadModelFromDecompressor(id, dec), `load ${id}`);
  dec.delete();
}

function extract(res) {
  const out = [];
  const toks = res.tokens;
  for (let i = 0; i < toks.size(); i++) {
    const t = toks.get(i);
    const parts = [];
    const ps = t.pronParts;
    for (let j = 0; j < ps.size(); j++) {
      const p = ps.get(j);
      parts.push({
        pron: p.pronunciation,
        has_accent: p.hasAccent,
        phrase_start: p.phraseStart,
        accent_type: p.accentType,
      });
    }
    ps.delete();
    out.push({ surface: t.surface, is_semiotic: t.isSemiotic, parts });
    t.delete();
  }
  toks.delete();
  return out;
}

function analyze(eng, id, text) {
  const r = eng.analyze(id, text);
  try {
    if (r.ok) {
      const v = r.value;
      const rec = { ok: true, normalized_text: v.normalizedText, tokens: extract(v) };
      if (v.delete) v.delete();
      return rec;
    }
    const st = r.status;
    const rec = { ok: false, error: st.message };
    st.delete();
    return rec;
  } finally {
    r.delete();
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const loadWasm = require(path.resolve(args.wasm, "mecari_wasm_wrapper.js"));
  const m = await loadWasm();
  const eng = new m.MecariWebDemoEngine();
  loadModel(m, eng, args.models, args.model);
  process.stderr.write("ready\n");

  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    let rec;
    try {
      rec = analyze(eng, args.model, JSON.parse(line).text);
    } catch (e) {
      rec = { ok: false, error: String((e && e.message) || e) };
    }
    // One write per response; the pipe is drained before the next request
    // because the client waits for this line.
    process.stdout.write(JSON.stringify(rec) + "\n");
  }
  eng.delete();
}

main().catch((e) => {
  process.stderr.write(`mecari_server: ${(e && e.stack) || e}\n`);
  process.exit(1);
});
