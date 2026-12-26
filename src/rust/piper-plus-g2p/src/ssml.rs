//! SSML (Speech Synthesis Markup Language) basic tag parser.
//!
//! Supports a subset of the SSML W3C spec:
//! - `<speak>` root element
//! - `<break time="500ms"/>` or `<break time="1s"/>` for silence
//! - `<break strength="medium"/>` for predefined silence durations
//! - `<prosody rate="slow">text</prosody>` for speech rate control
//!
//! Unknown tags are gracefully degraded by extracting their text content.
//! XML syntax errors cause a fallback to plain-text processing.

use quick_xml::XmlVersion;
use quick_xml::escape::resolve_predefined_entity;
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use regex::Regex;
use std::sync::LazyLock;

/// A segment produced by SSML parsing.
#[derive(Debug, Clone, PartialEq)]
pub struct SsmlSegment {
    /// Text to phonemize. Empty string indicates a silence-only segment.
    pub text: String,
    /// Silence duration in milliseconds to insert after this segment.
    pub break_ms: u32,
    /// Speech rate multiplier. Maps to `length_scale` at synthesis time.
    /// Values > 1.0 mean slower speech; values < 1.0 mean faster speech.
    pub rate: f32,
}

impl Default for SsmlSegment {
    fn default() -> Self {
        Self {
            text: String::new(),
            break_ms: 0,
            rate: 1.0,
        }
    }
}

/// One `<break>` lasts at most this long (ms); a longer one is clamped. The
/// ceiling is per break: there is no limit on the total (#1080).
pub const MAX_BREAK_MS: u32 = 60_000;

/// A `<prosody rate>` length_scale above this is clamped; a non-positive or
/// non-finite one becomes the default 1.0 (#1080).
pub const MAX_RATE: f32 = 5.0;

/// An SSML input (one that [`SsmlParser::is_ssml`] detects) longer than this
/// many Unicode code points is rejected by [`SsmlParser::try_parse`]. Plain
/// text is not checked (#1080).
pub const MAX_SSML_CODE_POINTS: usize = 100_000;

/// The Unicode White_Space property (25 code points), spelled out so that
/// every runtime uses the same set (`docs/spec/ssml-contract.toml`
/// `[whitespace]`). Leading characters of this set are skipped before
/// `<speak`, and attribute values are trimmed of them. U+FEFF and
/// U+001C..U+001F are not in it. `char::is_whitespace` is the same property.
pub const UNICODE_WHITE_SPACE: [char; 25] = [
    '\u{0009}', '\u{000A}', '\u{000B}', '\u{000C}', '\u{000D}', '\u{0020}', '\u{0085}', '\u{00A0}',
    '\u{1680}', '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}',
    '\u{2007}', '\u{2008}', '\u{2009}', '\u{200A}', '\u{2028}', '\u{2029}', '\u{202F}', '\u{205F}',
    '\u{3000}',
];

/// Whether `c` is in [`UNICODE_WHITE_SPACE`].
pub fn is_unicode_white_space(c: char) -> bool {
    UNICODE_WHITE_SPACE.contains(&c)
}

fn trim_white_space(text: &str) -> &str {
    text.trim_matches(is_unicode_white_space)
}

fn trim_start_white_space(text: &str) -> &str {
    text.trim_start_matches(is_unicode_white_space)
}

/// Whether `text` is handed on as one SSML unit by sentence splitters
/// (`docs/spec/ssml-contract.toml` `[ssml_envelope]`, #1080): after
/// skipping leading [`UNICODE_WHITE_SPACE`], it starts with the lowercase
/// `<speak` followed by a [`UNICODE_WHITE_SPACE`] character, `>` or `/`.
/// `<speaker>`, `<SPEAK>` and a bare `<speak` at the end of the text are
/// plain text. Unlike [`SsmlParser::is_ssml`] (which the short-text
/// strategy uses), `/` may follow the tag name.
pub fn is_ssml_envelope(text: &str) -> bool {
    trim_start_white_space(text)
        .strip_prefix("<speak")
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c == '>' || c == '/' || is_unicode_white_space(c))
}

/// Error from [`SsmlParser::try_parse`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SsmlError {
    /// The SSML input has more than [`MAX_SSML_CODE_POINTS`] code points.
    #[error("SSML input too large: {code_points} code points (max: {max})")]
    TooLarge {
        /// Code points in the input.
        code_points: usize,
        /// The limit ([`MAX_SSML_CODE_POINTS`]).
        max: usize,
    },
}

/// Strict decimal number (`docs/spec/ssml-contract.toml` `[number]`):
/// `^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$`. No exponent, `inf` / `nan`,
/// `_`, full-width digits or inner whitespace, all of which
/// `f64::from_str` alone would accept or partly accept. A grammar-valid
/// number too long for binary64 parses as +inf.
fn parse_number(text: &str) -> Option<f64> {
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (int_part, frac_part) = match unsigned.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (unsigned, None),
    };
    let all_digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let valid = all_digits(int_part)
        && frac_part.is_none_or(all_digits)
        && (!int_part.is_empty() || frac_part.is_some_and(|f| !f.is_empty()));
    if !valid {
        return None;
    }
    // The grammar is a subset of what `f64::from_str` accepts; overflow
    // gives inf rather than an error.
    text.parse::<f64>().ok()
}

/// Predefined break strength durations in milliseconds, per W3C SSML spec.
/// The value is trimmed of [`UNICODE_WHITE_SPACE`] and ASCII-lowercased.
fn break_strength_ms(strength: &str) -> u32 {
    match trim_white_space(strength).to_ascii_lowercase().as_str() {
        "none" => 0,
        "x-weak" => 100,
        "weak" => 200,
        "medium" => 400,
        "strong" => 700,
        "x-strong" => 1000,
        _ => 400, // default to medium for unknown strengths
    }
}

/// Named rate values. The returned value is the length_scale multiplier:
/// > 1.0 is slower, < 1.0 is faster.
fn rate_by_name(name: &str) -> Option<f32> {
    match name {
        "x-slow" => Some(1.5),
        "slow" => Some(1.25),
        "medium" => Some(1.0),
        "fast" => Some(0.8),
        "x-fast" => Some(0.6),
        _ => None,
    }
}

/// Regex for detecting SSML (`docs/spec/ssml-contract.toml` `[detection]`):
/// leading Unicode White_Space, then `<speak` followed by a White_Space
/// character or `>` (not `/`). Case sensitive.
static RE_SSML: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?s)^[\t\n\x0B\x0C\r \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}]*",
        r"<speak[\t\n\x0B\x0C\r \x{85}\x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}>]",
    ))
    .expect("valid regex")
});

/// Regex for stripping all XML tags (used in fallback).
static RE_STRIP_TAGS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<[^>]*>").expect("valid regex"));

/// Parser for a basic subset of SSML tags.
///
/// All methods are associated functions (no mutable state).
pub struct SsmlParser;

impl SsmlParser {
    /// Return `true` if `text` looks like an SSML document.
    ///
    /// After any number of leading [`UNICODE_WHITE_SPACE`] characters, the
    /// text must start with `<speak` followed by a [`UNICODE_WHITE_SPACE`]
    /// character or `>` (case sensitive). `<speak/>`, `<speaker>` and a bare
    /// `<speak` are plain text.
    pub fn is_ssml(text: &str) -> bool {
        RE_SSML.is_match(text)
    }

    /// Parse an SSML string into a list of [`SsmlSegment`], rejecting an
    /// SSML input longer than [`MAX_SSML_CODE_POINTS`] code points.
    ///
    /// Synthesis entry points use this form. Plain text (not detected by
    /// [`Self::is_ssml`]) is not size-checked and comes back as one segment.
    ///
    /// # Errors
    ///
    /// [`SsmlError::TooLarge`] when the SSML input is over the limit.
    pub fn try_parse(ssml_text: &str) -> Result<Vec<SsmlSegment>, SsmlError> {
        if Self::is_ssml(ssml_text) {
            let code_points = ssml_text.chars().count();
            if code_points > MAX_SSML_CODE_POINTS {
                return Err(SsmlError::TooLarge {
                    code_points,
                    max: MAX_SSML_CODE_POINTS,
                });
            }
        }
        Ok(Self::parse(ssml_text))
    }

    /// Parse an SSML string into a list of [`SsmlSegment`].
    ///
    /// If `ssml_text` is not valid XML the entire string is returned as
    /// a single plain-text segment (graceful fallback).
    ///
    /// This form does not check the input size; synthesis entry points use
    /// [`Self::try_parse`].
    pub fn parse(ssml_text: &str) -> Vec<SsmlSegment> {
        if !Self::is_ssml(ssml_text) {
            return vec![SsmlSegment {
                text: ssml_text.to_string(),
                ..Default::default()
            }];
        }

        // Leading U+3000 / U+00A0 / U+0085 etc. pass detection but are not
        // XML whitespace, so they are removed before XML parsing.
        match Self::parse_xml(trim_start_white_space(ssml_text)) {
            Ok(segments) => {
                let merged = Self::merge(segments);
                if merged.is_empty() {
                    vec![SsmlSegment {
                        text: String::new(),
                        ..Default::default()
                    }]
                } else {
                    merged
                }
            }
            Err(err) => {
                // XML parse error -- strip tags and return as plain text
                let head: String = ssml_text.chars().take(120).collect();
                tracing::warn!("SSML parse error ({err}); falling back to plain text: {head}");
                let stripped =
                    trim_white_space(&RE_STRIP_TAGS.replace_all(ssml_text, "")).to_string();
                vec![SsmlSegment {
                    text: if stripped.is_empty() {
                        ssml_text.to_string()
                    } else {
                        stripped
                    },
                    ..Default::default()
                }]
            }
        }
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// Parse the XML and walk the tree structure using a stack-based approach.
    ///
    /// This replicates the Python `_walk()` recursive traversal using
    /// `quick-xml`'s streaming reader with a rate-scope stack. Character
    /// data is collected across text, entity / character references, CDATA,
    /// comments and processing instructions (quick-xml reports `&amp;` as its
    /// own event) and emitted as one segment at the next tag, as
    /// ElementTree's `text` / `tail` are. The content of a `<break>` element
    /// is ignored, as `_walk` does.
    ///
    /// quick-xml accepts some documents that are not well formed, so the
    /// checks of expat with namespace processing (what ElementTree uses) are
    /// added here: legal characters, names, attribute syntax, namespace
    /// prefixes and declarations, a single root element with nothing but
    /// whitespace, comments and PIs after it (`xml_cases` in the fixture).
    fn parse_xml(ssml_text: &str) -> Result<Vec<SsmlSegment>, String> {
        if let Some(c) = ssml_text.chars().find(|&c| !is_xml_char(c)) {
            return Err(format!(
                "character U+{:04X} is not allowed in XML",
                c as u32
            ));
        }

        let mut reader = Reader::from_str(ssml_text);
        reader.config_mut().trim_text_start = false;
        reader.config_mut().trim_text_end = false;
        reader.config_mut().check_comments = true;

        let mut segments: Vec<SsmlSegment> = Vec::new();
        // Stack tracks (tag_name, rate) for each open element.
        let mut rate_stack: Vec<(String, f32)> = Vec::new();
        // Namespace prefixes declared by each open element.
        let mut ns_stack: Vec<Vec<(String, String)>> = Vec::new();
        // Character data since the last tag.
        let mut pending = String::new();
        // Depth inside a `<break>` element (its content is ignored).
        let mut skip_depth = 0usize;
        let mut root_done = false;

        fn current_rate(stack: &[(String, f32)]) -> f32 {
            stack.last().map(|(_, r)| *r).unwrap_or(1.0)
        }

        // Emit the collected character data with the rate of the element
        // that holds it (the element's text, or the tail of its last child,
        // which inherits the parent's rate).
        fn flush(pending: &mut String, rate: f32, segments: &mut Vec<SsmlSegment>) {
            let text = trim_white_space(pending);
            if !text.is_empty() {
                segments.push(SsmlSegment {
                    text: text.to_string(),
                    break_ms: 0,
                    rate,
                });
            }
            pending.clear();
        }

        loop {
            let event = reader.read_event().map_err(|e| e.to_string())?;
            let in_root = !rate_stack.is_empty();
            match event {
                Event::Start(ref e) | Event::Empty(ref e) => {
                    if root_done {
                        return Err("junk after document element".into());
                    }
                    let is_empty = matches!(event, Event::Empty(_));
                    let tag = check_start_tag(e, &ns_stack)?;
                    let scope = namespace_declarations(e)?;
                    if skip_depth > 0 {
                        if !is_empty {
                            skip_depth += 1;
                            rate_stack.push((tag, current_rate(&rate_stack)));
                            ns_stack.push(scope);
                        }
                        continue;
                    }
                    flush(&mut pending, current_rate(&rate_stack), &mut segments);
                    let parent_rate = current_rate(&rate_stack);
                    if tag == "break" {
                        segments.push(SsmlSegment {
                            text: String::new(),
                            break_ms: Self::resolve_break_from_event(e)?,
                            rate: parent_rate,
                        });
                        if !is_empty {
                            skip_depth = 1;
                        }
                    }
                    if is_empty {
                        if rate_stack.is_empty() {
                            root_done = true;
                        }
                        continue;
                    }
                    let rate = if tag == "prosody" {
                        match Self::get_attr(e, "rate")? {
                            Some(rate_attr) => Self::parse_rate(&rate_attr),
                            None => parent_rate,
                        }
                    } else {
                        parent_rate
                    };
                    rate_stack.push((tag, rate));
                    ns_stack.push(scope);
                }
                Event::End(_) => {
                    if skip_depth > 0 {
                        skip_depth -= 1;
                    } else {
                        flush(&mut pending, current_rate(&rate_stack), &mut segments);
                    }
                    rate_stack.pop();
                    ns_stack.pop();
                    if rate_stack.is_empty() {
                        root_done = true;
                    }
                }
                Event::Text(ref e) => {
                    let text = e.xml10_content().map_err(|err| err.to_string())?;
                    if !in_root {
                        // Only XML whitespace may stand outside the root.
                        if !text.chars().all(|c| matches!(c, ' ' | '\t' | '\n' | '\r')) {
                            return Err("junk after document element".into());
                        }
                    } else if skip_depth == 0 {
                        pending.push_str(&text);
                    }
                }
                Event::CData(ref e) => {
                    if !in_root {
                        return Err("CDATA outside the document element".into());
                    }
                    let text = e.xml10_content().map_err(|err| err.to_string())?;
                    if skip_depth == 0 {
                        pending.push_str(&text);
                    }
                }
                Event::GeneralRef(ref e) => {
                    if !in_root {
                        return Err("reference outside the document element".into());
                    }
                    let value =
                        if let Some(ch) = e.resolve_char_ref().map_err(|err| err.to_string())? {
                            if !is_xml_char(ch) {
                                return Err(format!(
                                    "reference to invalid character U+{:04X}",
                                    ch as u32
                                ));
                            }
                            ch.to_string()
                        } else {
                            let name = e.decode().map_err(|err| err.to_string())?;
                            match resolve_predefined_entity(&name) {
                                Some(value) => value.to_string(),
                                // ElementTree rejects an undefined entity.
                                None => return Err(format!("undefined entity &{name};")),
                            }
                        };
                    if skip_depth == 0 {
                        pending.push_str(&value);
                    }
                }
                Event::PI(ref e) => {
                    let target = std::str::from_utf8(e.target()).map_err(|err| err.to_string())?;
                    if !is_xml_name(target) || target.eq_ignore_ascii_case("xml") {
                        return Err(format!("invalid processing instruction target {target:?}"));
                    }
                }
                Event::Comment(_) => {}
                Event::Decl(_) => return Err("XML declaration not at the start".into()),
                Event::DocType(_) => return Err("DOCTYPE not allowed here".into()),
                Event::Eof => break,
            }
        }
        if !root_done || !rate_stack.is_empty() {
            return Err("no complete document element".into());
        }
        Ok(segments)
    }

    /// Extract the value of the unprefixed attribute `name` (entities
    /// resolved, XML 1.0 attribute normalization applied). A prefixed
    /// attribute (`p:time`) is in a namespace and does not match, as in
    /// ElementTree.
    fn get_attr(
        event: &quick_xml::events::BytesStart<'_>,
        name: &str,
    ) -> Result<Option<String>, String> {
        let mut found = None;
        for attr in event.attributes() {
            let attr = attr.map_err(|e| e.to_string())?;
            let value = attr
                .normalized_value(XmlVersion::Implicit1_0)
                .map_err(|e| e.to_string())?;
            if let Some(c) = value.chars().find(|&c| !is_xml_char(c)) {
                return Err(format!("reference to invalid character U+{:04X}", c as u32));
            }
            if found.is_none() && attr.key.as_ref() == name.as_bytes() {
                found = Some(value.into_owned());
            }
        }
        Ok(found)
    }

    /// Resolve break duration from a `<break>` element's attributes. A
    /// present `time` attribute wins over `strength`, even when empty.
    fn resolve_break_from_event(event: &quick_xml::events::BytesStart<'_>) -> Result<u32, String> {
        if let Some(time_val) = Self::get_attr(event, "time")? {
            return Ok(Self::parse_break_time(&time_val));
        }
        if let Some(strength_val) = Self::get_attr(event, "strength")? {
            return Ok(break_strength_ms(&strength_val));
        }
        // Default break with no attributes -> medium
        Ok(break_strength_ms("medium"))
    }

    /// Convert `"500ms"` or `"1s"` to milliseconds
    /// (`docs/spec/ssml-contract.toml` `[break_time]`).
    ///
    /// The value is trimmed of [`UNICODE_WHITE_SPACE`] and ASCII-lowercased;
    /// `ms` multiplies by 1, `s` by 1000, no suffix means ms. The number
    /// must be a strict decimal (`[number]`); otherwise the result is 0 (as
    /// for `time=""`). The ms value is computed in binary64, then
    /// `>= MAX_BREAK_MS` (also +inf) gives `MAX_BREAK_MS`, `<= 0` gives 0,
    /// and anything else is truncated toward zero.
    fn parse_break_time(time_str: &str) -> u32 {
        let text = trim_white_space(time_str).to_ascii_lowercase();
        let (number, scale) = if let Some(n) = text.strip_suffix("ms") {
            (n, 1.0)
        } else if let Some(n) = text.strip_suffix('s') {
            (n, 1000.0)
        } else {
            (text.as_str(), 1.0)
        };
        let Some(value) = parse_number(number) else {
            if !text.is_empty() {
                tracing::warn!("Invalid break time: {}", time_str);
            }
            return 0;
        };
        let ms = value * scale;
        if ms >= f64::from(MAX_BREAK_MS) {
            return MAX_BREAK_MS;
        }
        if ms <= 0.0 {
            return 0;
        }
        // 0 < ms < MAX_BREAK_MS: the cast truncates toward zero.
        ms as u32
    }

    /// Parse a rate specification into a length_scale multiplier
    /// (`docs/spec/ssml-contract.toml` `[prosody_rate]`).
    ///
    /// Accepted formats (after trimming [`UNICODE_WHITE_SPACE`] and
    /// ASCII-lowercasing):
    /// - Named: `"slow"`, `"fast"`, etc.
    /// - Percentage: `"120%"` (120% speaking rate -> length_scale = 100/120)
    /// - Bare number: used as the length_scale directly.
    ///
    /// Numbers are strict decimals. A non-finite or non-positive result, or
    /// an unparseable value, gives 1.0; a result above [`MAX_RATE`] is
    /// clamped to it.
    fn parse_rate(rate_str: &str) -> f32 {
        let text = trim_white_space(rate_str).to_ascii_lowercase();

        if let Some(rate) = rate_by_name(&text) {
            return rate;
        }

        let value = if let Some(pct_part) = text.strip_suffix('%') {
            match parse_number(pct_part) {
                Some(pct) if pct > 0.0 => 100.0 / pct,
                _ => {
                    tracing::warn!("Invalid rate percentage: {}", rate_str);
                    return 1.0;
                }
            }
        } else {
            match parse_number(&text) {
                Some(v) => v,
                None => {
                    tracing::warn!("Unrecognized rate: {}", rate_str);
                    return 1.0;
                }
            }
        };

        if !value.is_finite() || value <= 0.0 {
            tracing::warn!("Invalid rate value: {}", rate_str);
            return 1.0;
        }
        // Clamp in binary64, then narrow. A positive value too small for
        // f32 keeps the smallest positive normal f32 so that the rate stays
        // positive.
        (value.min(f64::from(MAX_RATE)) as f32).max(f32::MIN_POSITIVE)
    }

    /// Remove empty-text segments with zero break (no-ops).
    fn merge(segments: Vec<SsmlSegment>) -> Vec<SsmlSegment> {
        segments
            .into_iter()
            .filter(|s| !trim_white_space(&s.text).is_empty() || s.break_ms > 0)
            .collect()
    }
}

/// `Char` of XML 1.0: the characters a document may contain.
fn is_xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}')
}

/// `NameStartChar` of XML 1.0 (fifth edition), without `:`.
fn is_name_start_char(c: char) -> bool {
    matches!(c,
        'A'..='Z' | '_' | 'a'..='z' | '\u{C0}'..='\u{D6}' | '\u{D8}'..='\u{F6}'
        | '\u{F8}'..='\u{2FF}' | '\u{370}'..='\u{37D}' | '\u{37F}'..='\u{1FFF}'
        | '\u{200C}'..='\u{200D}' | '\u{2070}'..='\u{218F}' | '\u{2C00}'..='\u{2FEF}'
        | '\u{3001}'..='\u{D7FF}' | '\u{F900}'..='\u{FDCF}' | '\u{FDF0}'..='\u{FFFD}'
        | '\u{10000}'..='\u{EFFFF}')
}

/// `NameChar` of XML 1.0 (fifth edition), without `:`.
fn is_name_char(c: char) -> bool {
    is_name_start_char(c)
        || matches!(c, '-' | '.' | '0'..='9' | '\u{B7}' | '\u{300}'..='\u{36F}' | '\u{203F}'..='\u{2040}')
}

/// A name without colons (`NCName` of Namespaces in XML).
fn is_ncname(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(is_name_start_char) && chars.all(is_name_char)
}

/// An XML `Name` (colons allowed), e.g. a processing instruction target.
fn is_xml_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .split(':')
            .all(|part| part.is_empty() || is_ncname(part))
        && name
            .chars()
            .next()
            .is_some_and(|c| c == ':' || is_name_start_char(c))
}

/// Split a qualified name into (prefix, local part); `None` when it is not a
/// `QName` (two colons, an empty part, a bad character).
fn split_qname(name: &str) -> Option<(Option<&str>, &str)> {
    match name.split_once(':') {
        None => is_ncname(name).then_some((None, name)),
        Some((prefix, local)) => {
            (is_ncname(prefix) && is_ncname(local)).then_some((Some(prefix), local))
        }
    }
}

const XML_NAMESPACE: &str = "http://www.w3.org/XML/1998/namespace";
const XMLNS_NAMESPACE: &str = "http://www.w3.org/2000/xmlns/";

/// The namespace URI bound to `prefix` in the open scopes (innermost first),
/// with `xml` always bound.
fn lookup_prefix<'a>(
    prefix: &str,
    local: &'a [(String, String)],
    stack: &'a [Vec<(String, String)>],
) -> Option<&'a str> {
    if prefix == "xml" {
        return Some(XML_NAMESPACE);
    }
    std::iter::once(local)
        .chain(stack.iter().rev().map(Vec::as_slice))
        .flat_map(|scope| scope.iter().rev())
        .find(|(p, _)| p == prefix)
        .map(|(_, uri)| uri.as_str())
}

/// Prefixes declared on this element (`xmlns:p="uri"`); `xmlns="..."` is
/// the default namespace and binds no prefix. Rejects the declarations
/// Namespaces in XML forbids.
fn namespace_declarations(
    event: &quick_xml::events::BytesStart<'_>,
) -> Result<Vec<(String, String)>, String> {
    let mut scope = Vec::new();
    for attr in event.attributes() {
        let attr = attr.map_err(|e| e.to_string())?;
        let key = std::str::from_utf8(attr.key.as_ref()).map_err(|e| e.to_string())?;
        let value = attr
            .normalized_value(XmlVersion::Implicit1_0)
            .map_err(|e| e.to_string())?;
        if key == "xmlns" {
            if value == XML_NAMESPACE || value == XMLNS_NAMESPACE {
                return Err("reserved namespace bound as default".into());
            }
        } else if let Some(prefix) = key.strip_prefix("xmlns:") {
            let reserved = (prefix == "xml") != (value == XML_NAMESPACE);
            if value.is_empty() || prefix == "xmlns" || reserved || value == XMLNS_NAMESPACE {
                return Err(format!("invalid namespace declaration {key}={value:?}"));
            }
            scope.push((prefix.to_string(), value.into_owned()));
        }
    }
    Ok(scope)
}

/// Check what expat (namespace processing on) checks in a start tag that
/// quick-xml does not: the element and attribute names are `QName`s,
/// attributes are separated by whitespace, values hold no `<`, prefixes
/// are declared, and no two attributes share an expanded name. Returns the
/// local name of the element (namespace stripped, as `_local_tag` does).
fn check_start_tag(
    event: &quick_xml::events::BytesStart<'_>,
    ns_stack: &[Vec<(String, String)>],
) -> Result<String, String> {
    let name = std::str::from_utf8(event.name().as_ref())
        .map_err(|e| e.to_string())?
        .to_string();
    let raw = std::str::from_utf8(event.attributes_raw()).map_err(|e| e.to_string())?;
    let local_scope = namespace_declarations(event)?;

    let (prefix, local) =
        split_qname(&name).ok_or_else(|| format!("invalid element name {name:?}"))?;
    if let Some(prefix) = prefix
        && (prefix == "xmlns" || lookup_prefix(prefix, &local_scope, ns_stack).is_none())
    {
        return Err(format!("unbound prefix in element {name:?}"));
    }

    // Attribute syntax: (S Name S? '=' S? quoted-value)* S?
    let is_s = |c: char| matches!(c, ' ' | '\t' | '\n' | '\r');
    let mut rest = raw;
    let mut expanded: Vec<(Option<String>, String)> = Vec::new();
    loop {
        let trimmed = rest.trim_start_matches(is_s);
        if trimmed.is_empty() {
            break;
        }
        if trimmed.len() == rest.len() {
            return Err(format!("missing whitespace before attribute in {name:?}"));
        }
        let name_end = trimmed
            .find(|c: char| c == '=' || is_s(c))
            .ok_or_else(|| format!("attribute without value in {name:?}"))?;
        let attr_name = &trimmed[..name_end];
        let after_name = trimmed[name_end..].trim_start_matches(is_s);
        let after_eq = after_name
            .strip_prefix('=')
            .ok_or_else(|| format!("attribute without value in {name:?}"))?
            .trim_start_matches(is_s);
        let quote = after_eq
            .chars()
            .next()
            .filter(|&c| c == '"' || c == '\'')
            .ok_or_else(|| format!("unquoted attribute value in {name:?}"))?;
        let value_end = after_eq[1..]
            .find(quote)
            .ok_or_else(|| format!("unterminated attribute value in {name:?}"))?;
        if after_eq[1..1 + value_end].contains('<') {
            return Err(format!("'<' in attribute value in {name:?}"));
        }
        rest = &after_eq[1 + value_end + 1..];

        let (attr_prefix, attr_local) = split_qname(attr_name)
            .ok_or_else(|| format!("invalid attribute name {attr_name:?}"))?;
        let key = match attr_prefix {
            Some("xmlns") => (Some(XMLNS_NAMESPACE.to_string()), attr_local.to_string()),
            Some(p) => {
                let uri = lookup_prefix(p, &local_scope, ns_stack)
                    .ok_or_else(|| format!("unbound prefix in attribute {attr_name:?}"))?;
                (Some(uri.to_string()), attr_local.to_string())
            }
            None => (None, attr_local.to_string()),
        };
        if expanded.contains(&key) {
            return Err(format!("duplicate attribute {attr_name:?}"));
        }
        expanded.push(key);
    }
    Ok(local.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- is_ssml detection ----

    #[test]
    fn test_is_ssml_with_speak_tag() {
        assert!(SsmlParser::is_ssml("<speak>Hello</speak>"));
    }

    #[test]
    fn test_is_ssml_with_leading_whitespace() {
        assert!(SsmlParser::is_ssml("  \n <speak>Hello</speak>"));
    }

    #[test]
    fn test_is_ssml_with_attributes() {
        assert!(SsmlParser::is_ssml(
            r#"<speak version="1.0" xml:lang="ja-JP">Hello</speak>"#
        ));
    }

    #[test]
    fn test_is_ssml_plain_text() {
        assert!(!SsmlParser::is_ssml("Hello, world!"));
    }

    #[test]
    fn test_is_ssml_xml_but_not_speak() {
        assert!(!SsmlParser::is_ssml("<root>Hello</root>"));
    }

    #[test]
    fn test_is_ssml_empty() {
        assert!(!SsmlParser::is_ssml(""));
    }

    // ---- Plain text fallback ----

    #[test]
    fn test_parse_plain_text() {
        let segments = SsmlParser::parse("Hello, world!");
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "Hello, world!");
        assert_eq!(segments[0].break_ms, 0);
        assert!((segments[0].rate - 1.0).abs() < f32::EPSILON);
    }

    // ---- Break with time attribute ----

    #[test]
    fn test_break_time_ms() {
        let ssml = r#"<speak>Hello<break time="500ms"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].text, "Hello");
        assert_eq!(segments[1].text, "");
        assert_eq!(segments[1].break_ms, 500);
        assert_eq!(segments[2].text, "world");
    }

    #[test]
    fn test_break_time_seconds() {
        let ssml = r#"<speak>Hello<break time="1.5s"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        let brk = segments.iter().find(|s| s.break_ms > 0).unwrap();
        assert_eq!(brk.break_ms, 1500);
    }

    #[test]
    fn test_break_time_bare_number() {
        let ssml = r#"<speak>Hello<break time="750"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        let brk = segments.iter().find(|s| s.break_ms > 0).unwrap();
        assert_eq!(brk.break_ms, 750);
    }

    #[test]
    fn test_break_time_invalid() {
        let ssml = r#"<speak>Hello<break time="abc"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        // Invalid time parses to 0ms, which is filtered out by merge.
        // Only text segments remain.
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Hello");
        assert_eq!(segments[1].text, "world");
    }

    // ---- Break with strength attribute ----

    #[test]
    fn test_break_strength_none() {
        let ssml = r#"<speak>Hello<break strength="none"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        // "none" = 0ms, so the break segment is filtered out by merge
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Hello");
        assert_eq!(segments[1].text, "world");
    }

    #[test]
    fn test_break_strength_medium() {
        let ssml = r#"<speak>Hello<break strength="medium"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        let brk = segments.iter().find(|s| s.break_ms > 0).unwrap();
        assert_eq!(brk.break_ms, 400);
    }

    #[test]
    fn test_break_strength_x_strong() {
        let ssml = r#"<speak>Hello<break strength="x-strong"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        let brk = segments.iter().find(|s| s.break_ms > 0).unwrap();
        assert_eq!(brk.break_ms, 1000);
    }

    #[test]
    fn test_break_no_attributes_defaults_to_medium() {
        let ssml = r#"<speak>Hello<break/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        let brk = segments.iter().find(|s| s.break_ms > 0).unwrap();
        assert_eq!(brk.break_ms, 400);
    }

    // ---- Prosody rate (named) ----

    #[test]
    fn test_prosody_rate_slow() {
        let ssml = r#"<speak><prosody rate="slow">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 1);
        assert!((segments[0].rate - 1.25).abs() < 0.01);
    }

    #[test]
    fn test_prosody_rate_fast() {
        let ssml = r#"<speak><prosody rate="fast">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 1);
        assert!((segments[0].rate - 0.8).abs() < 0.01);
    }

    #[test]
    fn test_prosody_rate_x_slow() {
        let ssml = r#"<speak><prosody rate="x-slow">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert!((segments[0].rate - 1.5).abs() < 0.01);
    }

    #[test]
    fn test_prosody_rate_x_fast() {
        let ssml = r#"<speak><prosody rate="x-fast">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert!((segments[0].rate - 0.6).abs() < 0.01);
    }

    #[test]
    fn test_prosody_rate_rejects_non_finite_and_nonpositive() {
        // Regression (fuzz_ssml invariant 3): parse_rate must never emit a
        // NaN / Inf / zero / negative rate. NaN/Inf/f32-overflow inputs
        // previously slipped past the `<= 0.0` guard. All must fall back to 1.0.
        for bad in ["nan", "inf", "infinity", "1e40", "0", "-5", "0%", "-50%"] {
            let ssml = format!(r#"<speak><prosody rate="{}">Hello</prosody></speak>"#, bad);
            for seg in &SsmlParser::parse(&ssml) {
                assert!(
                    seg.rate.is_finite() && seg.rate > 0.0,
                    "rate={} from rate=\"{}\" violates finite && > 0",
                    seg.rate,
                    bad
                );
            }
        }
    }

    // ---- Prosody rate (percentage) ----

    #[test]
    fn test_prosody_rate_percentage_120() {
        let ssml = r#"<speak><prosody rate="120%">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        // 100/120 = 0.8333...
        assert!((segments[0].rate - (100.0_f32 / 120.0)).abs() < 0.01);
    }

    #[test]
    fn test_prosody_rate_percentage_50() {
        let ssml = r#"<speak><prosody rate="50%">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        // 100/50 = 2.0
        assert!((segments[0].rate - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_prosody_rate_percentage_zero_fallback() {
        let ssml = r#"<speak><prosody rate="0%">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert!((segments[0].rate - 1.0).abs() < f32::EPSILON);
    }

    // ---- Prosody rate (bare float) ----

    #[test]
    fn test_prosody_rate_bare_float() {
        let ssml = r#"<speak><prosody rate="1.3">Hello</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert!((segments[0].rate - 1.3).abs() < 0.01);
    }

    // ---- Nested elements ----

    #[test]
    fn test_nested_prosody_and_break() {
        let ssml =
            r#"<speak><prosody rate="slow">Hello<break time="300ms"/>world</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].text, "Hello");
        assert!((segments[0].rate - 1.25).abs() < 0.01);
        assert_eq!(segments[1].break_ms, 300);
        assert_eq!(segments[2].text, "world");
        assert!((segments[2].rate - 1.25).abs() < 0.01);
    }

    #[test]
    fn test_multiple_segments_mixed() {
        let ssml = r#"<speak>Start<break time="200ms"/><prosody rate="fast">fast text</prosody> end</speak>"#;
        let segments = SsmlParser::parse(ssml);
        // "Start", break(200), "fast text" (rate=0.8), "end"
        assert!(segments.len() >= 3);
        let start = &segments[0];
        assert_eq!(start.text, "Start");
        assert!((start.rate - 1.0).abs() < f32::EPSILON);

        let brk = segments.iter().find(|s| s.break_ms == 200).unwrap();
        assert_eq!(brk.break_ms, 200);

        let fast = segments.iter().find(|s| s.text == "fast text").unwrap();
        assert!((fast.rate - 0.8).abs() < 0.01);
    }

    // ---- Unknown tags ----

    #[test]
    fn test_unknown_tag_extracts_text() {
        let ssml = r#"<speak><emphasis>important</emphasis></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "important");
    }

    // ---- XML error fallback ----

    #[test]
    fn test_xml_error_fallback_mismatched_tags() {
        // Mismatched closing tag triggers a parse error
        let bad_ssml = r#"<speak>Hello</wrong>"#;
        let segments = SsmlParser::parse(bad_ssml);
        // Should fallback to stripped plain text
        assert_eq!(segments.len(), 1);
        assert!(!segments[0].text.is_empty());
        // Tags should be stripped
        assert!(!segments[0].text.contains('<'));
    }

    #[test]
    fn test_xml_error_fallback_unclosed() {
        // Unclosed <break> (not self-closing) may still parse in quick-xml,
        // so test with something that produces a plain-text fallback.
        let bad_ssml = r#"<speak>Hello <break time="500ms"> world"#;
        let segments = SsmlParser::parse(bad_ssml);
        // Either parsed leniently or fell back -- text should be present
        assert!(!segments.is_empty());
        let has_text = segments
            .iter()
            .any(|s| s.text.contains("Hello") || s.text.contains("world"));
        assert!(has_text);
    }

    // ---- Japanese text ----

    #[test]
    fn test_japanese_text() {
        let ssml = r#"<speak>こんにちは<break time="500ms"/>世界</speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].text, "こんにちは");
        assert_eq!(segments[1].break_ms, 500);
        assert_eq!(segments[2].text, "世界");
    }

    #[test]
    fn test_japanese_with_prosody() {
        let ssml = r#"<speak><prosody rate="slow">ゆっくり話します</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "ゆっくり話します");
        assert!((segments[0].rate - 1.25).abs() < 0.01);
    }

    // ---- Edge cases ----

    #[test]
    fn test_empty_speak() {
        let ssml = "<speak></speak>";
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 1);
        assert!(segments[0].text.is_empty());
    }

    #[test]
    fn test_speak_only_whitespace() {
        let ssml = "<speak>   \n  </speak>";
        let segments = SsmlParser::parse(ssml);
        // Whitespace-only text is trimmed, producing empty segment
        assert_eq!(segments.len(), 1);
        assert!(segments[0].text.is_empty());
    }

    #[test]
    fn test_all_break_strengths() {
        let strengths = [
            ("none", 0),
            ("x-weak", 100),
            ("weak", 200),
            ("medium", 400),
            ("strong", 700),
            ("x-strong", 1000),
        ];
        for (name, expected_ms) in &strengths {
            let ssml = format!(r#"<speak>a<break strength="{}"/>b</speak>"#, name);
            let segments = SsmlParser::parse(&ssml);
            if *expected_ms == 0 {
                // "none" break is filtered out by merge
                assert_eq!(segments.len(), 2, "strength={}", name);
            } else {
                let brk = segments
                    .iter()
                    .find(|s| s.break_ms > 0)
                    .unwrap_or_else(|| panic!("no break for strength={}", name));
                assert_eq!(brk.break_ms, *expected_ms, "strength={}", name);
            }
        }
    }

    #[test]
    fn test_all_named_rates() {
        let rates = [
            ("x-slow", 1.5_f32),
            ("slow", 1.25),
            ("medium", 1.0),
            ("fast", 0.8),
            ("x-fast", 0.6),
        ];
        for (name, expected) in &rates {
            let ssml = format!(r#"<speak><prosody rate="{}">text</prosody></speak>"#, name);
            let segments = SsmlParser::parse(&ssml);
            assert!(
                (segments[0].rate - expected).abs() < 0.01,
                "rate={}: expected={}, got={}",
                name,
                expected,
                segments[0].rate,
            );
        }
    }

    #[test]
    fn test_multiple_breaks_in_sequence() {
        let ssml = r#"<speak>Hello<break time="200ms"/><break time="300ms"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        let breaks: Vec<_> = segments.iter().filter(|s| s.break_ms > 0).collect();
        assert_eq!(breaks.len(), 2);
        assert_eq!(breaks[0].break_ms, 200);
        assert_eq!(breaks[1].break_ms, 300);
    }

    #[test]
    fn test_prosody_rate_unrecognized_name() {
        let ssml = r#"<speak><prosody rate="unknown_name">text</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        // unrecognized name is not a float nor percentage -> falls back to 1.0
        assert!((segments[0].rate - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_prosody_without_rate_attribute() {
        let ssml = r#"<speak><prosody volume="loud">text</prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 1);
        assert!((segments[0].rate - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_nested_prosody_rate_override() {
        let ssml =
            r#"<speak><prosody rate="slow"><prosody rate="fast">inner</prosody></prosody></speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 1);
        // Inner prosody overrides outer
        assert!((segments[0].rate - 0.8).abs() < 0.01);
    }

    #[test]
    fn test_text_outside_and_inside_prosody() {
        let ssml = r#"<speak>before <prosody rate="fast">inside</prosody> after</speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert!(segments.len() >= 3);
        let before = segments.iter().find(|s| s.text == "before").unwrap();
        assert!((before.rate - 1.0).abs() < f32::EPSILON);
        let inside = segments.iter().find(|s| s.text == "inside").unwrap();
        assert!((inside.rate - 0.8).abs() < 0.01);
        let after = segments.iter().find(|s| s.text == "after").unwrap();
        assert!((after.rate - 1.0).abs() < f32::EPSILON);
    }

    // ---- Break time sanitization (negative / overflow / non-finite) ----

    /// Negative ms / s values must clamp to 0 — they would otherwise wrap to
    /// near-`u32::MAX` via `as u32` cast (e.g. -500ms -> 4_294_966_796).
    #[test]
    fn test_break_negative_time_clamped_to_zero() {
        // Direct API: negative ms
        assert_eq!(SsmlParser::parse_break_time("-500ms"), 0);
        // Negative seconds
        assert_eq!(SsmlParser::parse_break_time("-1s"), 0);
        // Negative bare number
        assert_eq!(SsmlParser::parse_break_time("-1000"), 0);

        // End-to-end: a negative break is filtered out by merge (break_ms == 0).
        let ssml = r#"<speak>Hello<break time="-500ms"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert!(
            !segments.iter().any(|s| s.break_ms != 0),
            "negative break must not produce a non-zero break segment"
        );
        // No accidental wrap to ~u32::MAX
        for seg in &segments {
            assert!(
                seg.break_ms < 4_000_000_000,
                "wrapped-cast detected: break_ms={}",
                seg.break_ms
            );
        }
    }

    /// Values larger than `MAX_BREAK_MS` (60_000) saturate at the max — including
    /// values that exceed `u32::MAX` when expressed in ms (e.g. `999999s` = 9.99e8 ms).
    #[test]
    fn test_break_overflow_clamped_to_max() {
        const MAX: u32 = 60_000;

        // 999_999 s -> 9.99e8 ms, well above u32::MAX-as-ms? No, but above MAX cap.
        assert_eq!(SsmlParser::parse_break_time("999999s"), MAX);
        // Massive ms value > u32::MAX (4_294_967_295) — must NOT panic / wrap.
        assert_eq!(SsmlParser::parse_break_time("99999999999ms"), MAX);
        // Bare number above MAX
        assert_eq!(SsmlParser::parse_break_time("60001"), MAX);
        // Exactly at MAX clamps to MAX (>= MAX_BREAK_MS branch)
        assert_eq!(SsmlParser::parse_break_time("60000ms"), MAX);
        // Just below MAX is preserved
        assert_eq!(SsmlParser::parse_break_time("59999ms"), 59_999);
    }

    /// Scientific notation is not a strict decimal (`[number]` in
    /// `docs/spec/ssml-contract.toml`, #1080): every exponent form is
    /// unparseable and gives 0, whatever its magnitude. Before #1080
    /// `f64::from_str` accepted it ("1e10ms" -> 60000, "1e2ms" -> 100).
    #[test]
    fn test_break_scientific_notation_rejected() {
        assert_eq!(SsmlParser::parse_break_time("1e10ms"), 0);
        assert_eq!(SsmlParser::parse_break_time("1e30ms"), 0);
        assert_eq!(SsmlParser::parse_break_time("-1e5ms"), 0);
        assert_eq!(SsmlParser::parse_break_time("1e2ms"), 0);
        assert_eq!(SsmlParser::parse_break_time("1E2s"), 0);
        assert_eq!(SsmlParser::parse_break_time("1e10x"), 0);
        // A long plain decimal still clamps (it overflows to +inf).
        assert_eq!(
            SsmlParser::parse_break_time(&format!("{}ms", "9".repeat(400))),
            MAX_BREAK_MS
        );
    }

    /// `f64::from_str` accepts `inf`, `-inf`, `nan` (case-insensitive). These
    /// must be rejected explicitly so they cannot wrap via `as u32` cast.
    #[test]
    fn test_break_inf_nan_rejected() {
        assert_eq!(SsmlParser::parse_break_time("inf"), 0);
        assert_eq!(SsmlParser::parse_break_time("infms"), 0);
        assert_eq!(SsmlParser::parse_break_time("-infms"), 0);
        assert_eq!(SsmlParser::parse_break_time("infs"), 0);
        assert_eq!(SsmlParser::parse_break_time("nan"), 0);
        assert_eq!(SsmlParser::parse_break_time("NaNms"), 0);
        // Case-insensitive
        assert_eq!(SsmlParser::parse_break_time("INF"), 0);
    }

    /// Zero values (`0ms`, `0s`, `0`) flow through cleanly as 0 — they are
    /// then dropped by `merge` (consistent with `strength="none"`).
    #[test]
    fn test_break_zero_passthrough() {
        assert_eq!(SsmlParser::parse_break_time("0ms"), 0);
        assert_eq!(SsmlParser::parse_break_time("0s"), 0);
        assert_eq!(SsmlParser::parse_break_time("0"), 0);
        assert_eq!(SsmlParser::parse_break_time("0.0ms"), 0);

        // Existing "0 fallback" for unparseable / unknown suffixes is preserved.
        assert_eq!(SsmlParser::parse_break_time("500x"), 0);
        assert_eq!(SsmlParser::parse_break_time(""), 0);
        assert_eq!(SsmlParser::parse_break_time("abc"), 0);

        // End-to-end: zero break is filtered out.
        let ssml = r#"<speak>Hello<break time="0ms"/>world</speak>"#;
        let segments = SsmlParser::parse(ssml);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Hello");
        assert_eq!(segments[1].text, "world");
    }
}
