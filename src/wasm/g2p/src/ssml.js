/**
 * SSML (Speech Synthesis Markup Language) basic tag parser.
 *
 * Mirrors the cross-runtime SSML contract (docs/spec/ssml-contract.toml)
 * implemented in:
 *   - Python: src/python/g2p/piper_plus_g2p/ssml.py (canonical)
 *   - Rust:   src/rust/piper-plus-g2p/src/ssml.rs
 *   - C#:     src/csharp/PiperPlus.Core/Ssml/SsmlParser.cs
 *   - Go:     src/go/piperplus/ssml/parser.go
 *   - C++:    src/cpp/ssml.{hpp,cpp}
 *
 * Supports a subset of the SSML W3C spec:
 *   - `<speak>` root element
 *   - `<break time="500ms"/>` or `<break time="1s"/>` for silence
 *   - `<break strength="medium"/>` for predefined silence durations
 *   - `<prosody rate="slow">text</prosody>` for speech rate control
 *
 * Unknown tags are gracefully degraded by extracting their text content.
 * XML syntax errors cause a fallback to plain-text processing. The XML
 * scanner is hand-rolled (the package has no dependencies) and rejects what
 * the Python canonical parser's ElementTree rejects, so a document falls
 * back in the same cases in every runtime.
 *
 * @module @piper-plus/g2p/ssml
 */

// Limit SSML input size to mitigate XML parsing DoS (e.g. billion laughs).
// Counted in Unicode code points, not UTF-16 units, as in every runtime
// (docs/spec/ssml-contract.toml [size_limit], #1080).
const MAX_SSML_SIZE = 100_000;

/** One `<break>` lasts at most this many milliseconds; longer is clamped. */
export const MAX_BREAK_MS = 60_000;

/**
 * A `<prosody rate>` length_scale above this is clamped; a non-positive or
 * non-finite one becomes the default 1.0.
 */
export const MAX_RATE = 5.0;

/**
 * Unicode White_Space (25 code points). Leading characters of this set are
 * skipped before `<speak` (SSML detection and the SSML envelope check) and
 * attribute values are trimmed of them. JavaScript's `\s` / `trim()` use a
 * different set (they include U+FEFF and leave U+0085), so it is spelled
 * out (docs/spec/ssml-contract.toml [whitespace]).
 */
export const UNICODE_WHITE_SPACE =
  "\t\n\v\f\r \x85\xa0\u1680" +
  "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a" +
  "\u2028\u2029\u202f\u205f\u3000";

const WHITE_SPACE_SET = new Set(UNICODE_WHITE_SPACE);

/** Predefined break-strength durations in milliseconds (W3C SSML spec). */
const BREAK_STRENGTH_MS = Object.freeze({
  none: 0,
  "x-weak": 100,
  weak: 200,
  medium: 400,
  strong: 700,
  "x-strong": 1000,
});

/** Named-rate `length_scale` multipliers (`>1.0` = slower, `<1.0` = faster). */
const RATE_NAMES = Object.freeze({
  "x-slow": 1.5,
  slow: 1.25,
  medium: 1.0,
  fast: 0.8,
  "x-fast": 0.6,
});

/**
 * Strict decimal number (docs/spec/ssml-contract.toml [number]): optional
 * sign, ASCII digits, optional fraction. `parseFloat` alone reads a prefix
 * ("5O0" -> 5) and accepts "1e3" / "Infinity", so the grammar is checked
 * first.
 */
const RE_NUMBER = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$/;

/**
 * One segment produced by SSML parsing.
 *
 * @typedef {Object} SSMLSegment
 * @property {string} text     - text to phonemize (empty means silence-only).
 * @property {number} breakMs  - silence duration (ms) to insert AFTER segment.
 * @property {number} rate     - length_scale multiplier (1.0 = no change).
 */

/**
 * Detect SSML: leading White_Space, then `<speak` followed by a White_Space
 * character or `>` (`<speak/>` is not SSML). The same pattern string as the
 * Python canonical `_RE_SSML`. `<speak\u3000>` is detected but is not
 * well-formed XML, so it falls back to its tag-stripped text.
 */
const RE_SSML =
  /^[\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*<speak[\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000>]/s;

/** Remove the characters of `set` from both ends of `s`. */
function trimChars(s, set) {
  let start = 0;
  let end = s.length;
  while (start < end && set.has(s[start])) {
    start++;
  }
  while (end > start && set.has(s[end - 1])) {
    end--;
  }
  return s.slice(start, end);
}

/** Remove leading Unicode White_Space. */
function trimLeadingWhiteSpace(s) {
  let start = 0;
  while (start < s.length && WHITE_SPACE_SET.has(s[start])) {
    start++;
  }
  return s.slice(start);
}

/** Number of Unicode code points in `s` (a surrogate pair counts once). */
function codePointLength(s) {
  let n = s.length;
  for (let i = 0; i < s.length - 1; i++) {
    const c = s.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) {
      const d = s.charCodeAt(i + 1);
      if (d >= 0xdc00 && d <= 0xdfff) {
        n--;
        i++;
      }
    }
  }
  return n;
}

/**
 * Return `true` if `text` looks like an SSML document.
 *
 * @param {string} text
 * @returns {boolean}
 */
export function isSsml(text) {
  if (typeof text !== "string") {
    return false;
  }
  return RE_SSML.test(text);
}

/**
 * Return `true` if `text` is handed on as one SSML unit.
 *
 * Sentence splitters keep the whole input as one SSML document when, after
 * skipping leading Unicode White_Space, it starts with the lowercase
 * `<speak` followed by Unicode White_Space, `>` or `/`
 * (docs/spec/ssml-contract.toml [ssml_envelope]). `<speaker>` and a bare
 * `<speak` are plain text. This differs from {@link isSsml} only in
 * accepting `/` (`<speak/>`), which the parser does not read as SSML.
 * Mirrors the Python canonical `piper_plus_g2p.ssml.is_ssml_envelope`.
 *
 * @param {string} text
 * @returns {boolean}
 */
export function isSsmlEnvelope(text) {
  if (typeof text !== "string") {
    return false;
  }
  const rest = trimLeadingWhiteSpace(text);
  if (!rest.startsWith("<speak")) {
    return false;
  }
  const after = rest.charAt("<speak".length);
  return after !== "" && (WHITE_SPACE_SET.has(after) || after === ">" || after === "/");
}

/** Parse a strict decimal number, or return `null`. */
function parseNumber(text) {
  if (!RE_NUMBER.test(text)) {
    return null;
  }
  // A grammar-valid string with hundreds of digits is Infinity.
  return Number(text);
}

/**
 * Parse a `<break>` `time` attribute (e.g. `"500ms"`, `"1.5s"`, bare numbers).
 *
 * The value is trimmed of White_Space, the suffix is case-insensitive and
 * the number is a strict decimal. The result is truncated toward zero and
 * clamped to `[0, MAX_BREAK_MS]`. Unparseable values (including `""`) give 0.
 *
 * @param {string} timeStr
 * @returns {number} milliseconds
 */
function parseBreakTime(timeStr) {
  const text = trimChars(timeStr, WHITE_SPACE_SET).toLowerCase();
  let number = text;
  let scale = 1.0;
  if (text.endsWith("ms")) {
    number = text.slice(0, -2);
  } else if (text.endsWith("s")) {
    number = text.slice(0, -1);
    scale = 1000.0;
  }
  const value = parseNumber(number);
  if (value === null) {
    return 0;
  }
  const ms = value * scale;
  if (ms >= MAX_BREAK_MS) {
    return MAX_BREAK_MS;
  }
  if (ms <= 0) {
    return 0;
  }
  return Math.trunc(ms);
}

/**
 * Parse a `<prosody rate>` attribute.
 *
 * Accepted formats:
 *   - Named: `'slow'`, `'fast'`, etc. (case-insensitive)
 *   - Percentage: `'120%'` → length_scale `100/120` (faster speech)
 *   - Bare number: direct length_scale multiplier
 *
 * Numbers are strict decimals. A result above `MAX_RATE` is clamped to it; a
 * non-positive, non-finite or unparseable one gives 1.0.
 *
 * @param {string} rateStr
 * @returns {number} length_scale multiplier (`>1.0` = slower, `<1.0` = faster)
 */
function parseRate(rateStr) {
  const text = trimChars(rateStr, WHITE_SPACE_SET).toLowerCase();
  if (Object.hasOwn(RATE_NAMES, text)) {
    return RATE_NAMES[text];
  }
  let value;
  if (text.endsWith("%")) {
    const pct = parseNumber(text.slice(0, -1));
    if (pct === null || !(pct > 0)) {
      return 1.0;
    }
    value = 100.0 / pct;
  } else {
    value = parseNumber(text);
    if (value === null) {
      return 1.0;
    }
  }
  if (!Number.isFinite(value) || value <= 0) {
    return 1.0;
  }
  return Math.min(value, MAX_RATE);
}

/** Compute break duration (ms) from a `<break>` element's attrs. */
function resolveBreak(attrs) {
  if (attrs.has("time")) {
    return parseBreakTime(attrs.get("time"));
  }
  if (attrs.has("strength")) {
    const s = trimChars(attrs.get("strength"), WHITE_SPACE_SET).toLowerCase();
    return Object.hasOwn(BREAK_STRENGTH_MS, s) ? BREAK_STRENGTH_MS[s] : BREAK_STRENGTH_MS.medium;
  }
  return BREAK_STRENGTH_MS.medium;
}

// ---------------------------------------------------------------------------
// Hand-rolled XML scanner
// ---------------------------------------------------------------------------
//
// Only what SSML needs: elements, attributes, text, character and the five
// predefined entity references, CDATA, comments and processing instructions
// (both ignored, as ElementTree ignores them). Anything that is not
// well-formed XML 1.0 with namespaces (a DTD, an undefined entity, a stray
// `&` or `<`, a mismatched or missing end tag, a second root, text after the
// root, an undeclared namespace prefix, a duplicate attribute, a character
// XML does not allow) throws, and parseSsml falls back to the tag-stripped
// text like the Python canonical parser does on `ET.ParseError`.

const ENTITY_MAP = Object.freeze({
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
});

const XML_SPACE = new Set([" ", "\t", "\n", "\r"]);

// XML 1.0 (5th edition) NameStartChar / NameChar, without ':' (an NCName).
const NAME_START =
  "A-Z_a-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02FF\\u0370-\\u037D" +
  "\\u037F-\\u1FFF\\u200C\\u200D\\u2070-\\u218F\\u2C00-\\u2FEF\\u3001-\\uD7FF" +
  "\\uF900-\\uFDCF\\uFDF0-\\uFFFD\\u{10000}-\\u{EFFFF}";
const NAME_CHAR = `${NAME_START}\\-.0-9\\u00B7\\u0300-\\u036F\\u203F-\\u2040`;
// A name with any colons, read at a position (sticky); split into NCNames.
// The combining marks (U+0300..U+036F) and ZWNJ / ZWJ in the classes are
// name characters of the XML grammar, not joined sequences.
// eslint-disable-next-line no-misleading-character-class
const RE_NAME_AT = new RegExp(`[:${NAME_START}][:${NAME_CHAR}]*`, "uy");
// eslint-disable-next-line no-misleading-character-class
const RE_NCNAME = new RegExp(`^[${NAME_START}][${NAME_CHAR}]*$`, "u");

// Characters XML 1.0 does not allow anywhere in a document (also as a
// character reference): C0 controls other than tab / LF / CR, lone
// surrogates, U+FFFE and U+FFFF.
const RE_INVALID_XML_CHAR = /[^\t\n\r\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/u;

function isXmlCharCode(cp) {
  return (
    cp === 0x9 ||
    cp === 0xa ||
    cp === 0xd ||
    (cp >= 0x20 && cp <= 0xd7ff) ||
    (cp >= 0xe000 && cp <= 0xfffd) ||
    (cp >= 0x10000 && cp <= 0x10ffff)
  );
}

/** Split a qualified name into `[prefix, local]`; throw when malformed. */
function splitQName(name) {
  const parts = name.split(":");
  if (parts.length > 2 || !parts.every((p) => RE_NCNAME.test(p))) {
    throw new SyntaxError(`malformed name: ${name}`);
  }
  return parts.length === 2 ? parts : [null, parts[0]];
}

/** Decode character and predefined entity references. */
function decodeReferences(raw) {
  let out = "";
  let i = 0;
  for (;;) {
    const amp = raw.indexOf("&", i);
    if (amp === -1) {
      return out + raw.slice(i);
    }
    out += raw.slice(i, amp);
    const semi = raw.indexOf(";", amp + 1);
    if (semi === -1) {
      throw new SyntaxError("unterminated reference");
    }
    const ref = raw.slice(amp + 1, semi);
    let cp;
    if (/^#x[0-9a-fA-F]+$/.test(ref)) {
      cp = parseInt(ref.slice(2), 16);
    } else if (/^#[0-9]+$/.test(ref)) {
      cp = parseInt(ref.slice(1), 10);
    } else if (Object.hasOwn(ENTITY_MAP, ref)) {
      out += ENTITY_MAP[ref];
      i = semi + 1;
      continue;
    } else {
      throw new SyntaxError(`undefined entity: &${ref};`);
    }
    if (!isXmlCharCode(cp)) {
      throw new SyntaxError(`reference to an invalid character: &${ref};`);
    }
    out += String.fromCodePoint(cp);
    i = semi + 1;
  }
}

/**
 * Parse a well-formed SSML document (leading White_Space already removed)
 * into raw segments. Throws `SyntaxError` on anything ElementTree rejects.
 *
 * @param {string} doc
 * @returns {Array<SSMLSegment>}
 */
function parseDocument(doc) {
  // XML end-of-line handling: CR LF and a lone CR read as LF.
  const src = doc.replace(/\r\n?/g, "\n");
  if (RE_INVALID_XML_CHAR.test(src)) {
    throw new SyntaxError("character not allowed in XML");
  }

  const segments = [];
  // Open elements: { qname, prevRate, suppressing, ns }.
  const stack = [];
  let currentRate = 1.0;
  // Depth of open <break> elements: their content is not read (as the
  // Python canonical `_walk` returns at a break without visiting it).
  let suppress = 0;
  let rootSeen = false;
  let rootClosed = false;
  // Text since the last start or end tag (comments / PIs do not split it).
  let textBuf = "";

  const flushText = () => {
    if (suppress === 0) {
      const text = trimChars(textBuf, WHITE_SPACE_SET);
      if (text) {
        segments.push({ text, breakMs: 0, rate: currentRate });
      }
    }
    textBuf = "";
  };

  const n = src.length;
  let i = 0;
  const skipSpace = () => {
    const start = i;
    while (i < n && XML_SPACE.has(src[i])) {
      i++;
    }
    return i > start;
  };
  const readName = () => {
    RE_NAME_AT.lastIndex = i;
    const m = RE_NAME_AT.exec(src);
    if (m === null) {
      throw new SyntaxError("expected a name");
    }
    i += m[0].length;
    return m[0];
  };

  while (i < n) {
    if (src[i] !== "<") {
      let j = src.indexOf("<", i);
      if (j === -1) {
        j = n;
      }
      const raw = src.slice(i, j);
      i = j;
      if (stack.length === 0) {
        // Outside the root only XML whitespace may appear.
        for (const ch of raw) {
          if (!XML_SPACE.has(ch)) {
            throw new SyntaxError("text outside the root element");
          }
        }
        continue;
      }
      if (raw.includes("]]>")) {
        throw new SyntaxError("']]>' in text");
      }
      textBuf += decodeReferences(raw);
      continue;
    }

    if (src.startsWith("<!--", i)) {
      const end = src.indexOf("-->", i + 4);
      if (end === -1) {
        throw new SyntaxError("unterminated comment");
      }
      const body = src.slice(i + 4, end);
      if (body.includes("--") || body.endsWith("-")) {
        throw new SyntaxError("'--' in comment");
      }
      i = end + 3;
      continue;
    }
    if (src.startsWith("<![CDATA[", i)) {
      if (stack.length === 0) {
        throw new SyntaxError("CDATA outside the root element");
      }
      const end = src.indexOf("]]>", i + 9);
      if (end === -1) {
        throw new SyntaxError("unterminated CDATA");
      }
      textBuf += src.slice(i + 9, end);
      i = end + 3;
      continue;
    }
    if (src.startsWith("<?", i)) {
      i += 2;
      const target = readName();
      if (target.includes(":") || target.toLowerCase() === "xml") {
        throw new SyntaxError(`processing instruction target not allowed: ${target}`);
      }
      const end = src.indexOf("?>", i);
      if (end === -1) {
        throw new SyntaxError("unterminated processing instruction");
      }
      if (end !== i && !XML_SPACE.has(src[i])) {
        throw new SyntaxError("malformed processing instruction");
      }
      i = end + 2;
      continue;
    }
    if (src.startsWith("<!", i)) {
      // <!DOCTYPE …> / <!ENTITY …> inside the document is not XML.
      throw new SyntaxError("markup declaration not allowed here");
    }

    if (src.startsWith("</", i)) {
      i += 2;
      const qname = readName();
      skipSpace();
      if (src[i] !== ">") {
        throw new SyntaxError(`malformed end tag: ${qname}`);
      }
      i++;
      const top = stack.pop();
      if (top === undefined || top.qname !== qname) {
        throw new SyntaxError(`mismatched end tag: ${qname}`);
      }
      flushText();
      currentRate = top.prevRate;
      if (top.suppressing) {
        suppress--;
      }
      if (stack.length === 0) {
        rootClosed = true;
      }
      continue;
    }

    // Start tag or empty-element tag.
    i += 1;
    if (rootClosed) {
      throw new SyntaxError("junk after the root element");
    }
    const qname = readName();
    const rawAttrs = [];
    let selfClosing = false;
    for (;;) {
      const sawSpace = skipSpace();
      if (src[i] === ">") {
        i++;
        break;
      }
      if (src.startsWith("/>", i)) {
        i += 2;
        selfClosing = true;
        break;
      }
      if (!sawSpace) {
        throw new SyntaxError(`malformed tag: ${qname}`);
      }
      const attrName = readName();
      skipSpace();
      if (src[i] !== "=") {
        throw new SyntaxError(`attribute without value: ${attrName}`);
      }
      i++;
      skipSpace();
      const quote = src[i];
      if (quote !== '"' && quote !== "'") {
        throw new SyntaxError(`unquoted attribute value: ${attrName}`);
      }
      const end = src.indexOf(quote, i + 1);
      if (end === -1) {
        throw new SyntaxError(`unterminated attribute value: ${attrName}`);
      }
      const rawValue = src.slice(i + 1, end);
      i = end + 1;
      if (rawValue.includes("<")) {
        throw new SyntaxError(`'<' in attribute value: ${attrName}`);
      }
      if (rawAttrs.some(([name]) => name === attrName)) {
        throw new SyntaxError(`duplicate attribute: ${attrName}`);
      }
      // Attribute-value normalization: a literal tab / LF reads as a space.
      rawAttrs.push([attrName, decodeReferences(rawValue.replace(/[\t\n]/g, " "))]);
    }

    // Namespaces: declarations of this element, then the prefixes it uses.
    const parentNs = stack.length > 0 ? stack[stack.length - 1].ns : null;
    let ns = parentNs;
    for (const [name, value] of rawAttrs) {
      const [prefix, local] = splitQName(name);
      if (prefix === "xmlns") {
        if (value === "" || local === "xmlns") {
          throw new SyntaxError(`bad namespace declaration: ${name}`);
        }
        ns = new Set(ns ?? []);
        ns.add(local);
      }
    }
    const declared = (prefix) => prefix === "xml" || (ns !== null && ns.has(prefix));
    const [elementPrefix, localName] = splitQName(qname);
    if (elementPrefix !== null && (elementPrefix === "xmlns" || !declared(elementPrefix))) {
      throw new SyntaxError(`unbound prefix: ${qname}`);
    }
    // Only unprefixed attributes are read (a prefixed `p:time` is a
    // different attribute in ElementTree).
    const attrs = new Map();
    for (const [name, value] of rawAttrs) {
      const [prefix] = splitQName(name);
      if (prefix === null) {
        if (name !== "xmlns") {
          attrs.set(name, value);
        }
      } else if (prefix !== "xmlns" && !declared(prefix)) {
        throw new SyntaxError(`unbound prefix: ${name}`);
      }
    }

    flushText();
    rootSeen = true;
    const frame = { qname, prevRate: currentRate, suppressing: false, ns };
    if (suppress === 0 && localName === "break") {
      segments.push({ text: "", breakMs: resolveBreak(attrs), rate: currentRate });
      frame.suppressing = true;
    } else if (suppress === 0 && localName === "prosody" && attrs.has("rate")) {
      currentRate = parseRate(attrs.get("rate"));
    }
    if (selfClosing) {
      currentRate = frame.prevRate;
      if (stack.length === 0) {
        rootClosed = true;
      }
    } else {
      if (frame.suppressing) {
        suppress++;
      }
      stack.push(frame);
    }
  }

  if (stack.length > 0 || !rootSeen) {
    throw new SyntaxError("unclosed element(s)");
  }
  return segments;
}

/** Drop empty-text zero-break segments (no-ops). */
function mergeSegments(segments) {
  return segments.filter((s) => trimChars(s.text, WHITE_SPACE_SET).length > 0 || s.breakMs > 0);
}

/**
 * Strip any tags from a chunk of text, returning only the inner text.
 * Used as a fallback when XML parsing fails; trimmed of Unicode
 * White_Space (U+001C..U+001F stay).
 *
 * The same result as `text.replace(/<[^>]*>/g, "")` (docs/spec/ssml-contract.toml
 * [fallback]) in linear time: the regex retries at every `<` that has no `>`
 * after it, which is quadratic on a run of `<` (100 000 code points took
 * about 5 s in V8). A `<` with no `>` after it is not a match and stays, and
 * so does everything after it. One pass is enough: what is left after a match
 * is unchanged text, and every `<` in it has no `>` after it, so
 * `<scr<script>ipt>` leaves `ipt>` and cannot re-form a tag.
 */
function stripTags(text) {
  let result = "";
  let i = 0;
  for (;;) {
    const lt = text.indexOf("<", i);
    const gt = lt < 0 ? -1 : text.indexOf(">", lt + 1);
    if (gt < 0) {
      result += text.slice(i);
      break;
    }
    result += text.slice(i, lt);
    i = gt + 1;
  }
  return trimChars(result, WHITE_SPACE_SET);
}

/**
 * Parse an SSML string into a list of {@link SSMLSegment}.
 *
 * If `ssmlText` is not SSML, returns `[{text: ssmlText, breakMs:0, rate:1}]`.
 * If parsing fails, falls back to tag-stripped text (so the caller still
 * gets audio, never silence).
 *
 * @param {string} ssmlText
 * @returns {Array<SSMLSegment>}
 * @throws {RangeError} when an SSML input has more than 100000 code points.
 */
export function parseSsml(ssmlText) {
  if (typeof ssmlText !== "string") {
    throw new TypeError("parseSsml: expected a string");
  }
  if (!isSsml(ssmlText)) {
    return [{ text: ssmlText, breakMs: 0, rate: 1.0 }];
  }
  if (ssmlText.length > MAX_SSML_SIZE) {
    const size = codePointLength(ssmlText);
    if (size > MAX_SSML_SIZE) {
      throw new RangeError(`SSML input too large: ${size} code points (max: ${MAX_SSML_SIZE})`);
    }
  }

  let segments;
  try {
    // Leading U+3000 / U+00A0 / U+0085 etc. pass detection but are not XML
    // whitespace, so they are removed before XML parsing.
    segments = parseDocument(trimLeadingWhiteSpace(ssmlText));
  } catch {
    const stripped = stripTags(ssmlText);
    return [{ text: stripped || ssmlText, breakMs: 0, rate: 1.0 }];
  }

  const merged = mergeSegments(segments);
  return merged.length > 0 ? merged : [{ text: "", breakMs: 0, rate: 1.0 }];
}

/**
 * Convenience class wrapper mirroring the Python/Rust API surface.
 * All methods are static (the parser carries no mutable state).
 */
export class SsmlParser {
  static isSsml(text) {
    return isSsml(text);
  }

  static parse(text) {
    return parseSsml(text);
  }
}

export const __internal = {
  parseBreakTime,
  parseRate,
  parseDocument,
  mergeSegments,
  codePointLength,
  BREAK_STRENGTH_MS,
  RATE_NAMES,
  RE_NUMBER,
  MAX_SSML_SIZE,
  stripTags,
};
