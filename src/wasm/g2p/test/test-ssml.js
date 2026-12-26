/**
 * SSML parser tests for `@piper-plus/g2p`.
 *
 * These mirror the Rust unit tests in
 * src/rust/piper-plus-g2p/src/ssml.rs and the Python tests in
 * src/python/g2p/tests/test_ssml.py — every assertion here corresponds
 * to a behaviour pinned in at least one other runtime.
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import * as ssmlModule from '../src/ssml.js';
import { isSsml, parseSsml, SsmlParser, __internal } from '../src/ssml.js';

const { parseBreakTime, parseRate, BREAK_STRENGTH_MS, RATE_NAMES } = __internal;

// ===========================================================================
// isSsml — detection rules
// ===========================================================================

test('isSsml: <speak> tag is detected', () => {
  assert.equal(isSsml('<speak>Hello</speak>'), true);
});

test('isSsml: leading whitespace is allowed', () => {
  assert.equal(isSsml('  \n <speak>Hello</speak>'), true);
});

test('isSsml: <speak> with attributes is detected', () => {
  assert.equal(
    isSsml('<speak xml:lang="en-US" version="1.0">Hi</speak>'),
    true,
  );
});

test('isSsml: plain text is not SSML', () => {
  assert.equal(isSsml('Hello, world!'), false);
});

test('isSsml: other XML tags are not SSML', () => {
  assert.equal(isSsml('<root>Hello</root>'), false);
});

test('isSsml: empty string is not SSML', () => {
  assert.equal(isSsml(''), false);
});

test('isSsml: non-string input does not throw', () => {
  assert.equal(isSsml(null), false);
  assert.equal(isSsml(undefined), false);
  assert.equal(isSsml(42), false);
});

// ===========================================================================
// parseSsml — plain-text and basic structure
// ===========================================================================

test('parseSsml: plain text returns a single segment', () => {
  const segs = parseSsml('Hello, world!');
  assert.deepEqual(segs, [{ text: 'Hello, world!', breakMs: 0, rate: 1.0 }]);
});

test('parseSsml: <speak>Hello</speak> returns one text segment', () => {
  const segs = parseSsml('<speak>Hello</speak>');
  assert.equal(segs.length, 1);
  assert.equal(segs[0].text, 'Hello');
  assert.equal(segs[0].breakMs, 0);
  assert.equal(segs[0].rate, 1.0);
});

test('parseSsml: SsmlParser.parse is an alias for parseSsml', () => {
  assert.deepEqual(
    SsmlParser.parse('<speak>X</speak>'),
    parseSsml('<speak>X</speak>'),
  );
});

test('parseSsml: SsmlParser.isSsml is an alias for isSsml', () => {
  // Cross-runtime contract: detection requires `<speak` followed by `\s` or
  // `>`, mirroring the Python/Rust regex `^\s*<speak[\s>]`. A self-closing
  // root `<speak/>` is not a valid SSML body and is intentionally rejected.
  assert.equal(SsmlParser.isSsml('<speak>x</speak>'), true);
  assert.equal(SsmlParser.isSsml('plain'), false);
});

// ===========================================================================
// <break> handling
// ===========================================================================

test('parseSsml: <break time="500ms"/> emits 500ms silence segment', () => {
  const segs = parseSsml('<speak>A<break time="500ms"/>B</speak>');
  assert.equal(segs.length, 3);
  assert.equal(segs[0].text, 'A');
  assert.equal(segs[1].text, '');
  assert.equal(segs[1].breakMs, 500);
  assert.equal(segs[2].text, 'B');
});

test('parseSsml: <break time="1s"/> converts seconds → ms', () => {
  const segs = parseSsml('<speak><break time="1s"/></speak>');
  // The <speak> may contribute an empty leading segment that gets pruned;
  // the break must be present with breakMs=1000.
  const breakSeg = segs.find((s) => s.breakMs > 0);
  assert.ok(breakSeg, 'must have a break segment');
  assert.equal(breakSeg.breakMs, 1000);
});

test('parseSsml: <break strength="medium"/> uses 400ms', () => {
  const segs = parseSsml('<speak><break strength="medium"/></speak>');
  const breakSeg = segs.find((s) => s.breakMs > 0);
  assert.ok(breakSeg);
  assert.equal(breakSeg.breakMs, BREAK_STRENGTH_MS.medium);
  assert.equal(breakSeg.breakMs, 400);
});

test('parseSsml: <break/> with no attrs defaults to medium (400ms)', () => {
  const segs = parseSsml('<speak><break/></speak>');
  const breakSeg = segs.find((s) => s.breakMs > 0);
  assert.ok(breakSeg);
  assert.equal(breakSeg.breakMs, 400);
});

test('parseSsml: unknown <break strength> falls back to 400ms', () => {
  const segs = parseSsml('<speak><break strength="yolo"/></speak>');
  const breakSeg = segs.find((s) => s.breakMs > 0);
  assert.ok(breakSeg);
  assert.equal(breakSeg.breakMs, 400);
});

// ===========================================================================
// <prosody> handling
// ===========================================================================

test('parseSsml: <prosody rate="slow"> applies length_scale=1.25', () => {
  const segs = parseSsml('<speak><prosody rate="slow">slow text</prosody></speak>');
  const slow = segs.find((s) => s.text === 'slow text');
  assert.ok(slow, 'must include the text segment');
  assert.equal(slow.rate, RATE_NAMES.slow);
  assert.equal(slow.rate, 1.25);
});

test('parseSsml: <prosody rate="x-fast"> applies length_scale=0.6', () => {
  const segs = parseSsml('<speak><prosody rate="x-fast">go</prosody></speak>');
  const seg = segs.find((s) => s.text === 'go');
  assert.ok(seg);
  assert.equal(seg.rate, 0.6);
});

test('parseSsml: <prosody rate="120%"> = length_scale 100/120', () => {
  const segs = parseSsml('<speak><prosody rate="120%">faster</prosody></speak>');
  const seg = segs.find((s) => s.text === 'faster');
  assert.ok(seg);
  assert.ok(Math.abs(seg.rate - 100 / 120) < 1e-9);
});

test('parseSsml: <prosody rate="0.5"> = bare float length_scale', () => {
  const segs = parseSsml('<speak><prosody rate="0.5">fast</prosody></speak>');
  const seg = segs.find((s) => s.text === 'fast');
  assert.ok(seg);
  assert.equal(seg.rate, 0.5);
});

test('parseSsml: prosody rate is restored after </prosody>', () => {
  const segs = parseSsml(
    '<speak>before<prosody rate="slow">slow</prosody>after</speak>',
  );
  const before = segs.find((s) => s.text === 'before');
  const after = segs.find((s) => s.text === 'after');
  assert.equal(before.rate, 1.0);
  assert.equal(after.rate, 1.0);
});

test('parseSsml: prosody without rate attr leaves rate unchanged', () => {
  const segs = parseSsml('<speak><prosody>x</prosody></speak>');
  const seg = segs.find((s) => s.text === 'x');
  assert.ok(seg);
  assert.equal(seg.rate, 1.0);
});

test('parseSsml: unrecognized rate name → 1.0 (no-op)', () => {
  const segs = parseSsml(
    '<speak><prosody rate="lightspeed">x</prosody></speak>',
  );
  const seg = segs.find((s) => s.text === 'x');
  assert.ok(seg);
  assert.equal(seg.rate, 1.0);
});

// ===========================================================================
// Helpers (parseBreakTime / parseRate) — pin numeric semantics
// ===========================================================================

test('parseBreakTime: ms suffix', () => {
  assert.equal(parseBreakTime('250ms'), 250);
});

test('parseBreakTime: s suffix', () => {
  assert.equal(parseBreakTime('1.5s'), 1500);
});

test('parseBreakTime: bare number = ms', () => {
  assert.equal(parseBreakTime('300'), 300);
});

test('parseBreakTime: invalid input → 0', () => {
  assert.equal(parseBreakTime('invalid'), 0);
});

test('parseRate: percentage', () => {
  assert.ok(Math.abs(parseRate('200%') - 0.5) < 1e-9);
});

test('parseRate: invalid → 1.0', () => {
  assert.equal(parseRate('not a rate'), 1.0);
});

test('parseRate: zero / negative → 1.0', () => {
  assert.equal(parseRate('0'), 1.0);
  assert.equal(parseRate('-1'), 1.0);
  assert.equal(parseRate('0%'), 1.0);
});

// ===========================================================================
// Unknown tags / graceful degradation
// ===========================================================================

test('parseSsml: unknown tag <foo>text</foo> still extracts text', () => {
  const segs = parseSsml('<speak>before<foo>inner</foo>after</speak>');
  // Implementation pins the inner text appears as its own segment.
  const inner = segs.find((s) => s.text === 'inner');
  assert.ok(inner, 'unknown tag content must surface');
});

test('parseSsml: text outside and inside prosody is preserved', () => {
  const segs = parseSsml(
    '<speak>before<prosody rate="slow">middle</prosody>after</speak>',
  );
  const texts = segs.map((s) => s.text);
  assert.deepEqual(texts, ['before', 'middle', 'after']);
});

test('parseSsml: whitespace-only <speak> produces a placeholder segment', () => {
  const segs = parseSsml('<speak>   </speak>');
  assert.equal(segs.length, 1);
  assert.equal(segs[0].text, '');
  assert.equal(segs[0].breakMs, 0);
});

// ===========================================================================
// Malformed XML — must not throw, must not silently produce empty audio
// ===========================================================================

test('parseSsml: unclosed tag falls back to plain-text (tag-stripped)', () => {
  const segs = parseSsml('<speak>hello<unclosed</speak>');
  assert.equal(segs.length, 1);
  // No throw, and we get some text back.
  assert.equal(typeof segs[0].text, 'string');
  // The `<unclosed` portion is not a valid tag — fallback strips tags and
  // returns whatever plain text remains.
  assert.ok(segs[0].text.length > 0, 'fallback must yield non-empty text');
});

test('parseSsml: mismatched end tag falls back gracefully', () => {
  const segs = parseSsml('<speak>hi</wrong>');
  assert.equal(segs.length, 1);
  assert.equal(typeof segs[0].text, 'string');
});

// ===========================================================================
// Attack vectors (mirrors test_ssml_attacks.{rs,py,go,cs})
// ===========================================================================

test('attack: oversized SSML throws RangeError before parsing', () => {
  const big = '<speak>' + 'A'.repeat(200_000) + '</speak>';
  assert.throws(() => parseSsml(big), RangeError);
});

test('attack: deeply nested unknown tags do not blow the stack', () => {
  // 200 nested tags.
  let inner = 'x';
  for (let i = 0; i < 200; i++) {
    inner = `<n${i}>${inner}</n${i}>`;
  }
  const ssml = `<speak>${inner}</speak>`;
  const segs = parseSsml(ssml);
  // Walker accepts it (well-balanced) and the leaf text 'x' surfaces.
  assert.ok(
    segs.some((s) => s.text.includes('x')),
    'leaf text must reach a segment',
  );
});

test('attack: <!DOCTYPE … > is rejected (DTD = entity-expansion attack surface)', () => {
  const ssml =
    '<!DOCTYPE foo [<!ENTITY lol "lol">]>\n' +
    '<speak>&lol;</speak>';
  // is_ssml is false because <speak> is not at the start, so plain-text
  // fallback returns the input as-is. No expansion occurs.
  const segs = parseSsml(ssml);
  assert.equal(segs.length, 1);
  // The literal entity reference is preserved (no expansion).
  assert.ok(segs[0].text.includes('&lol;'));
});

test('attack: unterminated <!--comment is detected and falls back', () => {
  const segs = parseSsml('<speak><!-- never closes</speak>');
  // tokenizer throws → fallback emits stripped text
  assert.equal(segs.length, 1);
  assert.equal(typeof segs[0].text, 'string');
});

test('attack: CDATA content is treated as text (not parsed as XML)', () => {
  const segs = parseSsml('<speak><![CDATA[<break/>]]></speak>');
  // The literal "<break/>" string survives as text — no break segment emitted.
  assert.equal(segs.length, 1);
  assert.equal(segs[0].text, '<break/>');
  assert.equal(segs[0].breakMs, 0);
});

test('attack: XML entities in text are decoded (&amp; → &)', () => {
  const segs = parseSsml('<speak>A &amp; B &lt;1&gt;</speak>');
  assert.equal(segs.length, 1);
  assert.equal(segs[0].text, 'A & B <1>');
});

test('attack: numeric character references are decoded', () => {
  const segs = parseSsml('<speak>&#65;&#x42;</speak>');
  assert.equal(segs.length, 1);
  assert.equal(segs[0].text, 'AB');
});

// ===========================================================================
// Merge semantics — drop empty zero-break segments
// ===========================================================================

test('merge: empty text + zero break is dropped', () => {
  const segs = parseSsml('<speak>only<prosody></prosody>text</speak>');
  // The empty <prosody></prosody> must not contribute a segment.
  assert.deepEqual(
    segs.map((s) => s.text),
    ['only', 'text'],
  );
});

// ===========================================================================
// Cross-runtime fixture: tests/fixtures/ssml/contract.json
// ===========================================================================
//
// The fixture is regenerated from the Python canonical parser
// (scripts/regenerate_ssml_fixture.py). Its constants must match this
// parser, every entry of `cases` must parse to the same segments, every
// entry of `size_cases` must hit (or not hit) the size limit, and
// `isSsmlEnvelope` must agree with `envelope_cases` (#1080). There are no
// exceptions: every runtime agrees on every case.

const SSML_FIXTURE_PATH = fileURLToPath(
  new URL('../../../../tests/fixtures/ssml/contract.json', import.meta.url),
);
const ssmlFixture = JSON.parse(readFileSync(SSML_FIXTURE_PATH, 'utf-8'));
const RATE_TOLERANCE = 1e-5;

test('fixture: break_strength.map matches BREAK_STRENGTH_MS and parsed breaks', () => {
  const map = ssmlFixture.break_strength.map;
  assert.deepEqual(
    Object.keys(BREAK_STRENGTH_MS).sort(),
    Object.keys(map).sort(),
    'break strength names differ from the fixture',
  );
  for (const [name, expectedMs] of Object.entries(map)) {
    assert.equal(BREAK_STRENGTH_MS[name], expectedMs, `BREAK_STRENGTH_MS.${name}`);
    // Parsed result, also with an upper-case name (break_strength.case_insensitive).
    for (const spelled of [name, name.toUpperCase()]) {
      const segs = parseSsml(`<speak>a<break strength="${spelled}"/>b</speak>`);
      const breakMs = segs.reduce((sum, s) => sum + s.breakMs, 0);
      assert.equal(breakMs, expectedMs, `<break strength="${spelled}"/>`);
    }
  }
  assert.equal(ssmlFixture.break_strength.case_insensitive, true);
});

test('fixture: break_strength default_ms / unknown_strength_fallback_ms', () => {
  const { default_ms, unknown_strength_fallback_ms, default_strength } =
    ssmlFixture.break_strength;
  assert.equal(BREAK_STRENGTH_MS[default_strength], default_ms);
  const noAttr = parseSsml('<speak><break/></speak>');
  assert.deepEqual(
    noAttr.map((s) => s.breakMs),
    [default_ms],
    '<break/> without attributes',
  );
  const unknown = parseSsml('<speak><break strength="no-such-strength"/></speak>');
  assert.deepEqual(
    unknown.map((s) => s.breakMs),
    [unknown_strength_fallback_ms],
    'unknown <break strength>',
  );
});

test('fixture: prosody_rate.named_map matches RATE_NAMES and parsed rates', () => {
  const pr = ssmlFixture.prosody_rate;
  assert.deepEqual(
    Object.keys(RATE_NAMES).sort(),
    Object.keys(pr.named_map).sort(),
    'named rates differ from the fixture',
  );
  for (const [name, expectedRate] of Object.entries(pr.named_map)) {
    assert.ok(
      Math.abs(RATE_NAMES[name] - expectedRate) <= RATE_TOLERANCE,
      `RATE_NAMES.${name}: ${RATE_NAMES[name]} vs ${expectedRate}`,
    );
    for (const spelled of [name, name.toUpperCase()]) {
      const segs = parseSsml(`<speak><prosody rate="${spelled}">x</prosody></speak>`);
      assert.equal(segs.length, 1, `<prosody rate="${spelled}">`);
      assert.ok(
        Math.abs(segs[0].rate - expectedRate) <= RATE_TOLERANCE,
        `<prosody rate="${spelled}">: ${segs[0].rate} vs ${expectedRate}`,
      );
    }
  }
  assert.equal(pr.case_insensitive_named, true);
  assert.equal(parseRate('not-a-rate'), pr.parsing.fallback_rate);
  assert.equal(parseRate('0%'), pr.parsing.fallback_rate);
  assert.equal(parseRate('0'), pr.parsing.fallback_rate);
  assert.equal(parseSsml('<speak>x</speak>')[0].rate, pr.default_rate);
});

test('fixture: break_time unit suffixes and unparseable fallback', () => {
  const bt = ssmlFixture.break_time;
  assert.equal(parseBreakTime(`250${bt.ms_suffix}`), 250);
  assert.equal(parseBreakTime(`2${bt.seconds_suffix}`), 2000);
  assert.equal(parseBreakTime(`250${bt.ms_suffix.toUpperCase()}`), 250);
  assert.equal(parseBreakTime(`2${bt.seconds_suffix.toUpperCase()}`), 2000);
  assert.equal(bt.bare_number_assumes, 'ms');
  assert.equal(parseBreakTime('300'), 300);
  assert.equal(parseBreakTime('garbage'), bt.unparseable_fallback_ms);
});

test('fixture: detection follows the fixture regex', () => {
  const det = ssmlFixture.detection;
  const re = new RegExp(det.regex, det.flags === 'DOTALL' ? 's' : '');
  const inputs = [
    '<speak>Hi</speak>',
    '  \n\t<speak>Hi</speak>',
    '<speak version="1.0">Hi</speak>',
    '<speak\n>Hi</speak>',
    '<SPEAK>Hi</SPEAK>',
    '<speakers>Hi</speakers>',
    '<speak/>',
    'x <speak>Hi</speak>',
    'plain text',
    '',
  ];
  for (const input of inputs) {
    assert.equal(isSsml(input), re.test(input), `isSsml(${JSON.stringify(input)})`);
  }
  assert.equal(det.case_sensitive, true);
});

test('fixture: segment_defaults match a plain-text segment', () => {
  const d = ssmlFixture.segment_defaults;
  const [seg] = parseSsml('<speak></speak>');
  assert.deepEqual(seg, { text: d.text, breakMs: d.break_ms, rate: d.rate });
});

test('fixture: every entry of "cases" parses to the expected segments', () => {
  const cases = ssmlFixture.cases;
  assert.ok(Array.isArray(cases), 'fixture "cases" must be an array');
  assert.ok(cases.length >= 20, `fixture "cases" has only ${cases.length} entries (need >= 20)`);
  const failures = [];
  for (const c of cases) {
    const actual = parseSsml(c.ssml).map((s) => ({
      text: s.text,
      break_ms: s.breakMs,
      rate: s.rate,
    }));
    const expected = c.expected;
    const same =
      actual.length === expected.length &&
      actual.every(
        (a, i) =>
          a.text === expected[i].text &&
          a.break_ms === expected[i].break_ms &&
          Math.abs(a.rate - expected[i].rate) <= RATE_TOLERANCE,
      );
    if (!same) {
      failures.push(
        `${c.id}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`,
      );
    }
  }
  assert.deepEqual(failures, [], `SSML fixture cases failed:\n${failures.join('\n')}`);
});

test('fixture: break_time.max_ms / empty_value_ms and number.grammar', () => {
  const bt = ssmlFixture.break_time;
  assert.equal(ssmlModule.MAX_BREAK_MS, bt.max_ms, 'MAX_BREAK_MS');
  assert.equal(parseBreakTime(''), bt.empty_value_ms, 'time=""');
  assert.equal(parseBreakTime(`${bt.max_ms + 1}ms`), bt.max_ms, 'over max_ms is clamped');
  assert.equal(parseBreakTime('1e400ms'), bt.unparseable_fallback_ms, 'exponent is unparseable');
  // The strict grammar of [number] is the same string in JS and Python.
  assert.equal(__internal.RE_NUMBER?.source, ssmlFixture.number.grammar, 'number.grammar');
});

test('fixture: prosody_rate.max_rate is the rate ceiling', () => {
  const pr = ssmlFixture.prosody_rate;
  assert.equal(ssmlModule.MAX_RATE, pr.max_rate, 'MAX_RATE');
  assert.equal(parseRate(String(pr.max_rate * 2)), pr.max_rate, 'over max_rate is clamped');
  assert.equal(parseRate('inf'), pr.default_rate, 'inf is unparseable');
});

test('fixture: size_limit.max_code_points is the SSML size limit', () => {
  assert.equal(__internal.MAX_SSML_SIZE, ssmlFixture.size_limit.max_code_points);
  assert.equal(ssmlFixture.size_limit.unit, 'unicode_code_points');
});

test('fixture: whitespace.code_points is the trimmed / skipped set', () => {
  const codePoints = ssmlFixture.whitespace.code_points;
  assert.equal(codePoints.length, 25);
  assert.deepEqual(
    Array.from(ssmlModule.UNICODE_WHITE_SPACE ?? '', (ch) => ch.codePointAt(0)),
    codePoints,
    'UNICODE_WHITE_SPACE',
  );
  for (const cp of codePoints) {
    const ws = String.fromCodePoint(cp);
    const hex = `U+${cp.toString(16).toUpperCase().padStart(4, '0')}`;
    assert.equal(isSsml(`${ws}<speak>x</speak>`), true, `leading ${hex} before <speak>`);
    assert.equal(parseBreakTime(`${ws}5ms${ws}`), 5, `break time trimmed of ${hex}`);
    assert.equal(parseRate(`${ws}fast${ws}`), RATE_NAMES.fast, `rate trimmed of ${hex}`);
  }
  // U+FEFF and U+001C..U+001F are not White_Space (JS `\s` / Python
  // isspace disagree on them).
  for (const cp of [0xfeff, 0x1c, 0x1d, 0x1e, 0x1f]) {
    const ch = String.fromCodePoint(cp);
    assert.equal(isSsml(`${ch}<speak>x</speak>`), false, `leading U+${cp.toString(16)}`);
    assert.equal(parseBreakTime(`${ch}5ms`), 0, `U+${cp.toString(16)} is not trimmed`);
  }
});

test('fixture: segment_defaults and walk_semantics', () => {
  const d = ssmlFixture.segment_defaults;
  assert.deepEqual(parseSsml('<speak><prosody>   </prosody></speak>'), [
    { text: d.text, breakMs: d.break_ms, rate: d.rate },
  ]);
  const w = ssmlFixture.walk_semantics;
  assert.equal(w.tail_inherits_parent_rate, true);
  assert.equal(w.merge_drops_empty_zero_break, true);
  assert.equal(w.strip_xml_namespace_for_tag_match, true);
  assert.equal(w.empty_result_replacement, 'single empty segment');
  // A prefixed element in a declared namespace is matched by its local name.
  assert.deepEqual(
    parseSsml('<speak xmlns:s="urn:x"><s:break time="5ms"/>A</speak>'),
    [
      { text: '', breakMs: 5, rate: d.rate },
      { text: 'A', breakMs: d.break_ms, rate: d.rate },
    ],
  );
});

test('fixture: every entry of "size_cases" hits the size limit as expected', () => {
  const sizeCases = ssmlFixture.size_cases;
  assert.ok(Array.isArray(sizeCases) && sizeCases.length > 0, 'fixture "size_cases"');
  const d = ssmlFixture.segment_defaults;
  const failures = [];
  for (const c of sizeCases) {
    const { prefix, repeat, count, suffix } = c.ssml_parts;
    const body = repeat.repeat(count);
    const input = prefix + body + suffix;
    let segs;
    let error;
    try {
      segs = parseSsml(input);
    } catch (e) {
      error = e;
    }
    if (c.error) {
      if (!(error instanceof RangeError)) {
        failures.push(`${c.id}: expected RangeError, got ${error ? error.name : 'segments'}`);
      }
    } else if (error) {
      failures.push(`${c.id}: unexpected ${error.name}: ${error.message}`);
    } else if (
      segs.length !== 1 ||
      segs[0].text !== body ||
      segs[0].breakMs !== d.break_ms ||
      segs[0].rate !== d.rate
    ) {
      failures.push(`${c.id}: expected one segment of the body, got ${segs.length} segment(s)`);
    }
  }
  assert.deepEqual(failures, [], `SSML size_cases failed:\n${failures.join('\n')}`);
});

test('fixture: isSsmlEnvelope agrees with "envelope_cases"', () => {
  const envelopeCases = ssmlFixture.envelope_cases;
  assert.ok(Array.isArray(envelopeCases) && envelopeCases.length > 0, 'envelope_cases');
  assert.equal(typeof ssmlModule.isSsmlEnvelope, 'function', 'isSsmlEnvelope is exported');
  const env = ssmlFixture.ssml_envelope;
  assert.equal(env.prefix, '<speak');
  assert.equal(env.case_sensitive, true);
  assert.equal(env.tag_name_boundary_required, true);
  const failures = envelopeCases
    .filter((c) => ssmlModule.isSsmlEnvelope(c.text) !== c.whole_unit)
    .map((c) => c.id);
  assert.deepEqual(failures, [], 'envelope_cases failed');
  // `<speak` must be followed by White_Space, `>` or `/`: a bare `<speak`
  // and `<speakers>` are plain text, `<speak/>` is an envelope (but not SSML).
  assert.equal(ssmlModule.isSsmlEnvelope('<speak'), false);
  assert.equal(ssmlModule.isSsmlEnvelope('<speakers>x</speakers>'), false);
  assert.equal(ssmlModule.isSsmlEnvelope('<speak/>'), true);
  assert.equal(isSsml('<speak/>'), false);
  for (const cp of ssmlFixture.whitespace.code_points) {
    const ws = String.fromCodePoint(cp);
    assert.equal(ssmlModule.isSsmlEnvelope(`<speak${ws}x`), true, `<speak U+${cp.toString(16)}`);
  }
  assert.equal(ssmlModule.isSsmlEnvelope(42), false);
});

// ===========================================================================
// XML well-formedness follows the Python canonical parser (ElementTree)
// ===========================================================================
//
// The scanner is hand-rolled (zero dependencies), so it has to reject what
// ElementTree rejects: a document it reads differently falls back to a
// different text, or keeps markup the other runtimes drop. The fixture's
// "xml_cases" (comments, CDATA, references, namespaces, duplicate
// attributes, PIs, DOCTYPE, ...) carry the output of the Python canonical
// parser (#1080).

test('fixture: every entry of "xml_cases" parses to the expected segments', () => {
  const xmlCases = ssmlFixture.xml_cases;
  assert.ok(Array.isArray(xmlCases) && xmlCases.length > 0, 'fixture "xml_cases"');
  const failures = [];
  for (const c of xmlCases) {
    const actual = parseSsml(c.ssml).map((s) => ({
      text: s.text,
      break_ms: s.breakMs,
      rate: s.rate,
    }));
    const same =
      actual.length === c.expected.length &&
      actual.every(
        (a, i) =>
          a.text === c.expected[i].text &&
          a.break_ms === c.expected[i].break_ms &&
          Math.abs(a.rate - c.expected[i].rate) <= RATE_TOLERANCE,
      );
    if (!same) {
      failures.push(`${c.id}: expected ${JSON.stringify(c.expected)}, got ${JSON.stringify(actual)}`);
    }
  }
  assert.deepEqual(failures, [], `SSML xml_cases failed:\n${failures.join('\n')}`);
});

// <speak> followed by a run of `<` fails XML parsing and takes the [fallback]
// strip. `replace(/<[^>]*>/g, "")` retries at every `<` with no `>` after it,
// which took about 5 s in V8 at the size limit; the strip must stay linear and
// keep the regex's result (the trim aside).
test('fallback strip: a `<` run at the size limit is fast', () => {
  const run = __internal.MAX_SSML_SIZE - '<speak>'.length;
  const started = Date.now();
  const segments = parseSsml('<speak>' + '<'.repeat(run));
  assert.ok(Date.now() - started < 2000, `took ${Date.now() - started} ms`);
  assert.equal(segments.map((s) => s.text).join(''), '<'.repeat(run));
});

test('fallback strip: matches the contract regex', () => {
  const texts = ['<speak>A<<B', '<speak>A<<B>C', '<speak>A<x<y>z>w', '<speak>>A<', '<<<>', '<scr<script>ipt>'];
  for (const text of texts) {
    assert.equal(__internal.stripTags(text), text.replace(/<[^>]*>/g, ''), text);
  }
});
