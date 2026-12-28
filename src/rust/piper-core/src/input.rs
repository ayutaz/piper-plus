//! JSONL 入力パーサー (Python infer_onnx.py 互換)
//!
//! `prosody_features` の要素は 3 つの形式を受け付け、1 行の中で混在してよい
//! (Issue #1086、`docs/spec/inference-input-contract.toml`
//! `[prosody_features.jsonl]`):
//!
//! - オブジェクト形式 `{"a1": -2, "a2": 1, "a3": 5}` (未知のキーは無視)
//! - 配列形式 `[-2, 1, 5]` (ちょうど 3 個の整数、A1/A2/A3 の順)
//! - `null` (`[0, 0, 0]` と同じ)
//!
//! フィールドが無い、または `null` なら「韻律なし」。要素数は `phoneme_ids`
//! と同じでなければならず、[`JsonlUtterance::parse`] が行を読んだ時点で検証する。

use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::engine::SynthesisRequest;
use crate::error::PiperError;

/// Prefix of every JSONL `prosody_features` validation message
/// (`docs/spec/inference-input-contract.toml` `[prosody_features.error_codes]`).
pub const PROSODY_ERROR_PREFIX: &str = "piper-plus: prosody_features: ";

/// A JSONL `speaker_id` / `language_id` value
/// (`docs/spec/onnx-io-signature.toml` `[runtime_feed.jsonl_ids]`).
///
/// Only a JSON integer `>= 0` is accepted. `null` (or a missing key, which
/// the caller passes as `None`) means "not given". A string (`"1"`), a float
/// (`1.0`), a boolean or another type is refused with
/// `piper-plus: <field>: wrong-dtype`, a negative integer (or one beyond
/// int64) with `piper-plus: <field>: out-of-range`
/// (`docs/spec/inference-input-contract.toml` `[speaker_id.error_codes]` /
/// `[language_id.error_codes]`).
pub fn jsonl_id(field: &str, value: Option<&Value>) -> Result<Option<i64>, PiperError> {
    let invalid = |code: &str, value: &Value| PiperError::InvalidArgument {
        reason: format!("piper-plus: {field}: {code} (expected a JSON integer >= 0, got {value})"),
    };
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v @ Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                if i < 0 {
                    Err(invalid("out-of-range", v))
                } else {
                    Ok(Some(i))
                }
            } else if n.is_u64() {
                // An integer above i64::MAX: the ONNX input is int64.
                Err(invalid("out-of-range", v))
            } else {
                Err(invalid("wrong-dtype", v))
            }
        }
        Some(v) => Err(invalid("wrong-dtype", v)),
    }
}

/// The JSON type of `value`, as the error lines name it.
pub fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// `value` as JSON, cut to 40 characters (an error line stays short).
fn short_json(value: &Value) -> String {
    let text = value.to_string();
    if text.chars().count() <= 40 {
        text
    } else {
        format!("{}...", text.chars().take(37).collect::<String>())
    }
}

fn invalid(reason: String) -> PiperError {
    PiperError::InvalidArgument { reason }
}

/// The top-level key of a JSON object line whose value holds byte `offset`
/// (an offset inside the line). Used to name the field of a number that
/// serde_json refuses (beyond float64, such as `1e400`).
fn key_at(line: &str, offset: usize) -> Option<String> {
    let bytes = line.as_bytes();
    let mut depth = 0_i32;
    let mut key: Option<String> = None;
    let mut last_string: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < bytes.len().min(offset) {
        match bytes[i] {
            b'"' => {
                let start = i + 1;
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                last_string = Some((start, i.min(bytes.len())));
            }
            b':' if depth == 1 => {
                key = last_string.and_then(|(a, b)| {
                    serde_json::from_str::<String>(&format!("\"{}\"", &line[a..b])).ok()
                });
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    key
}

/// One JSONL line as a JSON object (`docs/spec/inference-input-contract.toml`
/// `[jsonl]`): a line that is not JSON is `piper-plus: jsonl: invalid-json`,
/// one whose top level is not an object `piper-plus: jsonl: wrong-dtype`.
///
/// serde_json refuses a number beyond float64 (`1e400`) as a syntax error;
/// the training side reads it as infinity, which is a wrong type for every
/// field. Such a number under `phoneme_ids` / `speaker_id` / `language_id` /
/// `speaker_embedding` is that field's `wrong-dtype`, under
/// `prosody_features` its `invalid-element`.
pub fn parse_jsonl_object(line: &str) -> Result<serde_json::Map<String, Value>, PiperError> {
    let value: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(e) => {
            let reason = e.to_string();
            if reason.starts_with("number out of range") {
                let offset = line
                    .lines()
                    .take(e.line().saturating_sub(1))
                    .map(|l| l.len() + 1)
                    .sum::<usize>()
                    + e.column();
                let detail = "a number beyond float64 (not finite)";
                match key_at(line, offset).as_deref() {
                    Some(
                        field
                        @ ("phoneme_ids" | "speaker_id" | "language_id" | "speaker_embedding"),
                    ) => {
                        return Err(invalid(format!(
                            "piper-plus: {field}: wrong-dtype ({detail})"
                        )));
                    }
                    Some("prosody_features") => {
                        return Err(invalid(prosody_error("invalid-element", detail.into())));
                    }
                    _ => {}
                }
            }
            return Err(invalid(format!(
                "piper-plus: jsonl: invalid-json ({reason})"
            )));
        }
    };
    match value {
        Value::Object(object) => Ok(object),
        other => Err(invalid(format!(
            "piper-plus: jsonl: wrong-dtype (the line is {}, expected an object)",
            json_type_name(&other)
        ))),
    }
}

/// A JSONL `phoneme_ids` value (`docs/spec/inference-input-contract.toml`
/// `[phoneme_ids.jsonl]`): an array of JSON integers within int64.
///
/// A missing key or `null` is `piper-plus: phoneme_ids: missing`, a value
/// that is not an array or an element that is not a JSON integer (`"a"`,
/// `4.5`, `4.0`, `true`, `null`) `wrong-dtype`, `[]` `empty`, an integer
/// beyond int64 `out-of-range`. serde_json holds an integer >= 2^64 (or
/// below -2^63) as a float, so such an element is `wrong-dtype` here
/// (`[runtime_feed.jsonl_ids]` known difference
/// `integer-beyond-2p64-as-float`). Negative ids and ids past the model's
/// symbols are the model's check
/// ([`crate::config::VoiceConfig::check_phoneme_ids`]).
pub fn jsonl_phoneme_ids(value: Option<&Value>) -> Result<Vec<i64>, PiperError> {
    let items = match value {
        None | Some(Value::Null) => {
            return Err(invalid(
                "piper-plus: phoneme_ids: missing (the line has no phoneme_ids; expected an \
                 array of JSON integers)"
                    .to_string(),
            ));
        }
        Some(Value::Array(items)) => items,
        Some(other) => {
            return Err(invalid(format!(
                "piper-plus: phoneme_ids: wrong-dtype (got {} {}; expected an array of JSON \
                 integers)",
                json_type_name(other),
                short_json(other)
            )));
        }
    };
    if items.is_empty() {
        return Err(invalid(
            "piper-plus: phoneme_ids: empty (the line has no phoneme ids; expected at least one)"
                .to_string(),
        ));
    }
    items
        .iter()
        .enumerate()
        .map(|(index, element)| match element {
            Value::Number(n) if n.is_i64() => Ok(n.as_i64().unwrap_or_default()),
            Value::Number(n) if n.is_u64() => Err(invalid(format!(
                "piper-plus: phoneme_ids: out-of-range (element {index} is {n}; must be within \
                 int64)"
            ))),
            other => Err(invalid(format!(
                "piper-plus: phoneme_ids: wrong-dtype (element {index} is {} {}; expected a JSON \
                 integer)",
                json_type_name(other),
                short_json(other)
            ))),
        })
        .collect()
}

/// A JSONL `speaker_embedding` value
/// (`docs/spec/onnx-io-signature.toml` `[runtime_feed.jsonl_speaker_embedding]`).
///
/// `null` or a missing key is "not given" (`None`). Anything else must be a
/// flat array of JSON numbers (not booleans) that are finite as float32,
/// else `piper-plus: speaker_embedding: wrong-dtype`: a value that is not an
/// array (`"abc"`, `123`, `{}`), an element that is not a number (`"0.5"`,
/// `true`, `null`, a nested array) and a number beyond float32. The type is
/// checked when the line is read, whatever the model; `[]` has the right
/// type and is the engine's `wrong-dim`.
pub fn jsonl_speaker_embedding(value: Option<&Value>) -> Result<Option<Vec<f32>>, PiperError> {
    let wrong = |what: String| {
        invalid(format!(
            "piper-plus: speaker_embedding: wrong-dtype ({what}; expected an array of finite \
             numbers)"
        ))
    };
    let items = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(items)) => items,
        Some(other) => {
            return Err(wrong(format!(
                "got {} {}",
                json_type_name(other),
                short_json(other)
            )));
        }
    };
    items
        .iter()
        .enumerate()
        .map(|(index, element)| {
            let as_f32 = element.as_f64().map(|v| v as f32);
            match (element, as_f32) {
                (Value::Number(_), Some(v)) if v.is_finite() => Ok(v),
                (Value::Number(n), _) => {
                    Err(wrong(format!("element {index} is {n}, beyond float32")))
                }
                (other, _) => Err(wrong(format!(
                    "element {index} is {} {}",
                    json_type_name(other),
                    short_json(other)
                ))),
            }
        })
        .collect::<Result<Vec<f32>, PiperError>>()
        .map(Some)
}

/// A JSONL line's `"language"` as a code: `None` for a value the training
/// side reads as "no language" (`if not language`: `null`, `""`, `false`,
/// `0`, `[]`, `{}`), the string itself for a string, and the JSON text of
/// any other value (the training side's `str(language)`; a map has no such
/// code, so it is unknown-language-code there).
pub fn jsonl_language_code(value: &Value) -> Option<String> {
    match value {
        Value::Null | Value::Bool(false) => None,
        Value::String(code) if code.is_empty() => None,
        Value::String(code) => Some(code.clone()),
        Value::Number(n) if n.as_f64() == Some(0.0) => None,
        Value::Array(items) if items.is_empty() => None,
        Value::Object(map) if map.is_empty() => None,
        other => Some(other.to_string()),
    }
}

/// JSONL の1行を表す構造体
#[derive(Debug, Deserialize)]
pub struct JsonlUtterance {
    pub phoneme_ids: Vec<i64>,

    #[serde(default)]
    pub speaker_id: Option<i64>,

    #[serde(default)]
    pub speaker_embedding: Option<Vec<f32>>,

    #[serde(default)]
    pub language_id: Option<i64>,

    /// 行の言語コード (`"language"`)。`--language` と同じ規則でモデルに照らす
    /// ([`crate::config::VoiceConfig::check_language_code`]、
    /// `docs/spec/cli-flag-contract.toml` `[language_resolution]`
    /// jsonl_language_code)。`language_id` があれば `language_id` が勝つ。
    /// [`JsonlUtterance::parse`] は、正本 (`resolve_jsonl_language_ids` の
    /// `if not language`) と同じく `null` / `""` / `false` / `0` / 空の配列・
    /// オブジェクトを指定なし (`None`) として読み、文字列でない値は JSON の
    /// 文字列表現をコードとして読む (map のあるモデルでは unknown-language-code)。
    #[serde(default)]
    pub language: Option<String>,

    /// 1 音素 ID につき 1 要素。`None` 要素は `[0, 0, 0]` として扱う。
    ///
    /// 要素の形式 (オブジェクト / 配列 / null) は問わない。`serde_json` で
    /// 直接 deserialize した場合は要素数 (`phoneme_ids` との一致) を検証
    /// しないので、行の読み込みには [`JsonlUtterance::parse`] を使う。
    #[serde(default, deserialize_with = "deserialize_prosody_field")]
    pub prosody_features: Option<Vec<Option<ProsodyFeatureJson>>>,

    /// 出力ファイル名のヒント
    #[serde(default)]
    pub output_file: Option<String>,
}

/// 1 音素分の韻律特徴 (A1/A2/A3)。JSON ではオブジェクト
/// `{"a1":..,"a2":..,"a3":..}` と配列 `[a1, a2, a3]` のどちらも受け付ける。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProsodyFeatureJson {
    pub a1: i32,
    pub a2: i32,
    pub a3: i32,
}

impl<'de> Deserialize<'de> for ProsodyFeatureJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        match prosody_element_from_value("element", &value).map_err(serde::de::Error::custom)? {
            Some(pf) => Ok(pf),
            None => Err(serde::de::Error::custom(format!(
                "{PROSODY_ERROR_PREFIX}invalid-element (null is not a prosody feature here)"
            ))),
        }
    }
}

fn prosody_error(code: &str, details: String) -> String {
    format!("{PROSODY_ERROR_PREFIX}{code} ({details})")
}

/// 1 要素を検証する。`null` は `Ok(None)`。
fn prosody_element_from_value(
    label: &str,
    value: &Value,
) -> Result<Option<ProsodyFeatureJson>, String> {
    let int_at = |v: &Value, what: &str| -> Result<i32, String> {
        if v.is_u64() && !v.is_i64() {
            return Err(prosody_error(
                "out-of-range",
                format!("{label}: {what} is {v}, beyond int64"),
            ));
        }
        v.as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| {
                prosody_error(
                    "invalid-element",
                    format!("{label}: {what} must be a 32-bit integer, got {v}"),
                )
            })
    };
    match value {
        Value::Null => Ok(None),
        Value::Array(items) => {
            if items.len() != 3 {
                return Err(prosody_error(
                    "wrong-shape-feature-dim",
                    format!(
                        "{label}: expected [a1, a2, a3] with 3 items, got {}",
                        items.len()
                    ),
                ));
            }
            Ok(Some(ProsodyFeatureJson {
                a1: int_at(&items[0], "a1")?,
                a2: int_at(&items[1], "a2")?,
                a3: int_at(&items[2], "a3")?,
            }))
        }
        Value::Object(map) => {
            let key = |k: &str| -> Result<i32, String> {
                match map.get(k) {
                    Some(v) => int_at(v, k),
                    None => Err(prosody_error(
                        "invalid-element",
                        format!("{label}: object lacks key {k:?}"),
                    )),
                }
            };
            Ok(Some(ProsodyFeatureJson {
                a1: key("a1")?,
                a2: key("a2")?,
                a3: key("a3")?,
            }))
        }
        other => Err(prosody_error(
            "invalid-element",
            format!("{label}: expected an object, [a1, a2, a3] or null, got {other}"),
        )),
    }
}

/// `prosody_features` フィールド全体を検証する。`null` は `Ok(None)` (韻律なし)。
fn prosody_field_from_value(
    value: &Value,
) -> Result<Option<Vec<Option<ProsodyFeatureJson>>>, String> {
    match value {
        Value::Null => Ok(None),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .map(|(i, v)| prosody_element_from_value(&format!("element {i}"), v))
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        other => Err(prosody_error(
            "not-a-list",
            format!("expected an array or null, got {other}"),
        )),
    }
}

fn deserialize_prosody_field<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<Option<ProsodyFeatureJson>>>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    prosody_field_from_value(&value).map_err(serde::de::Error::custom)
}

impl JsonlUtterance {
    /// JSONL 行をパースし、各フィールドを検証する
    /// (`docs/spec/inference-input-contract.toml` `[jsonl]` /
    /// `[phoneme_ids.jsonl]`、`docs/spec/onnx-io-signature.toml`
    /// `[runtime_feed.jsonl_ids]` / `[runtime_feed.jsonl_speaker_embedding]`)。
    ///
    /// 誤りはすべて `PiperError::InvalidArgument` で、理由は 1 行の
    /// `piper-plus: <field>: <code> (...)`:
    ///
    /// - 行が JSON でない: `jsonl: invalid-json`、オブジェクトでない:
    ///   `jsonl: wrong-dtype` ([`parse_jsonl_object`])
    /// - `phoneme_ids` ([`jsonl_phoneme_ids`]): キーが無い / `null` は
    ///   `missing`、配列でない・整数でない要素は `wrong-dtype`、`[]` は
    ///   `empty`、int64 を超える要素は `out-of-range`。負の ID とモデルの
    ///   記号数以上の ID はモデルに照らす側
    ///   ([`crate::config::VoiceConfig::check_phoneme_ids`]) が見る。
    /// - `speaker_id` / `language_id` は JSON の整数 >= 0 だけ ([`jsonl_id`])
    /// - `speaker_embedding` は有限の数の平らな配列だけ
    ///   ([`jsonl_speaker_embedding`]、幅はエンジンが見る)
    /// - `prosody_features` の code は `not-a-list` / `wrong-shape-time-dim` /
    ///   `wrong-shape-feature-dim` / `invalid-element` / `out-of-range`
    pub fn parse(line: &str) -> Result<Self, PiperError> {
        let mut object = parse_jsonl_object(line)?;
        // 型の誤りに code を載せるため、検証するキーは serde に渡す前に
        // 取り出して自前で読む (serde の i64 / Vec<f32> は負の数を通し、
        // 型の誤りを code の無い parse error にする)。
        let raw_phoneme_ids = object.remove("phoneme_ids");
        let raw_prosody = object.remove("prosody_features");
        let raw_speaker_id = object.remove("speaker_id");
        let raw_language_id = object.remove("language_id");
        let raw_embedding = object.remove("speaker_embedding");
        let raw_language = object.remove("language");
        let phoneme_ids = jsonl_phoneme_ids(raw_phoneme_ids.as_ref())?;
        let speaker_id = jsonl_id("speaker_id", raw_speaker_id.as_ref())?;
        let language_id = jsonl_id("language_id", raw_language_id.as_ref())?;
        let speaker_embedding = jsonl_speaker_embedding(raw_embedding.as_ref())?;
        object.insert("phoneme_ids".to_string(), Value::Array(Vec::new()));
        let mut utt: JsonlUtterance = serde_json::from_value(Value::Object(object))?;
        utt.phoneme_ids = phoneme_ids;
        utt.speaker_id = speaker_id;
        utt.language_id = language_id;
        utt.speaker_embedding = speaker_embedding;
        utt.language = raw_language.as_ref().and_then(jsonl_language_code);
        if let Some(raw) = raw_prosody {
            utt.prosody_features = prosody_field_from_value(&raw)
                .map_err(|reason| PiperError::InvalidArgument { reason })?;
        }
        if let Some(pf) = &utt.prosody_features
            && pf.len() != utt.phoneme_ids.len()
        {
            return Err(PiperError::InvalidArgument {
                reason: prosody_error(
                    "wrong-shape-time-dim",
                    format!(
                        "{} elements for {} phoneme_ids",
                        pf.len(),
                        utt.phoneme_ids.len()
                    ),
                ),
            });
        }
        Ok(utt)
    }

    /// SynthesisRequest に変換 (move semantics — self を消費して clone を回避)
    ///
    /// scales は呼び出し側が明示した値としてそのまま使う。指定の無い scale を
    /// config.json の `inference` 節から取るには、
    /// [`crate::engine::OnnxEngine::resolve_scales`] で決めた値を渡す
    /// (Issue #1071)。
    pub fn to_request(self, noise_scale: f32, length_scale: f32, noise_w: f32) -> SynthesisRequest {
        let prosody_features = self.prosody_features.map(|features| {
            features
                .iter()
                .map(|f| match f {
                    Some(pf) => [pf.a1, pf.a2, pf.a3],
                    None => [0, 0, 0],
                })
                .collect()
        });

        SynthesisRequest {
            phoneme_ids: self.phoneme_ids,
            prosody_features,
            speaker_id: self.speaker_id,
            speaker_embedding: self.speaker_embedding,
            language_id: self.language_id,
            noise_scale,
            length_scale,
            noise_w,
        }
    }
}

/// The physical lines of a JSONL stream, numbered from 1 with blank lines
/// counted (`docs/spec/inference-input-contract.toml` `[jsonl]`
/// `line_number`). Each item is `(line number, line)`; the line has no line
/// ending. A line that is not UTF-8 is `piper-plus: jsonl: invalid-utf8`.
pub struct JsonlLines<R: std::io::BufRead> {
    reader: R,
    line_number: usize,
    buf: Vec<u8>,
}

impl<R: std::io::BufRead> JsonlLines<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            line_number: 0,
            buf: Vec::new(),
        }
    }
}

impl<R: std::io::BufRead> Iterator for JsonlLines<R> {
    type Item = (usize, Result<String, PiperError>);

    fn next(&mut self) -> Option<Self::Item> {
        self.buf.clear();
        match self.reader.read_until(b'\n', &mut self.buf) {
            Ok(0) => None,
            Ok(_) => {
                self.line_number += 1;
                if self.buf.last() == Some(&b'\n') {
                    self.buf.pop();
                    if self.buf.last() == Some(&b'\r') {
                        self.buf.pop();
                    }
                }
                let line = String::from_utf8(std::mem::take(&mut self.buf)).map_err(|e| {
                    invalid(format!(
                        "piper-plus: jsonl: invalid-utf8 ({})",
                        e.utf8_error()
                    ))
                });
                Some((self.line_number, line))
            }
            Err(e) => {
                self.line_number += 1;
                Some((self.line_number, Err(PiperError::AudioOutput(e))))
            }
        }
    }
}

/// stdin から JSONL 行を読み込むイテレータ。空の行は飛ばす。
///
/// [`JsonlReader::line_number`] は最後に読んだ行の物理行番号 (空の行も
/// 数える、1 から)。
pub struct JsonlReader<R: std::io::BufRead> {
    lines: JsonlLines<R>,
    line_number: usize,
}

impl<R: std::io::BufRead> JsonlReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            lines: JsonlLines::new(reader),
            line_number: 0,
        }
    }

    /// The physical line number (from 1, blank lines counted) of the line
    /// the last item came from; 0 before the first item.
    pub fn line_number(&self) -> usize {
        self.line_number
    }
}

impl<R: std::io::BufRead> Iterator for JsonlReader<R> {
    type Item = Result<JsonlUtterance, PiperError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (number, line) = self.lines.next()?;
            self.line_number = number;
            match line {
                Ok(line) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue; // skip empty lines without recursion
                    }
                    return Some(JsonlUtterance::parse(trimmed));
                }
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[runtime_feed.jsonl_ids]`: a JSON integer >= 0 only; null / no key
    /// is "not given"; any other type is wrong-dtype, a negative integer
    /// out-of-range. One message per line, starting with the code.
    #[test]
    fn jsonl_ids_accept_only_non_negative_integers() {
        for field in ["speaker_id", "language_id"] {
            let ok = |raw: &str| {
                let utt = JsonlUtterance::parse(&format!(r#"{{"phoneme_ids": [1, 2], {raw}}}"#))
                    .unwrap_or_else(|e| panic!("{raw}: {e}"));
                if field == "speaker_id" {
                    utt.speaker_id
                } else {
                    utt.language_id
                }
            };
            assert_eq!(ok(&format!(r#""{field}": 0"#)), Some(0));
            assert_eq!(ok(&format!(r#""{field}": 3"#)), Some(3));
            assert_eq!(ok(&format!(r#""{field}": null"#)), None);
            assert_eq!(ok(r#""output_file": "x.wav""#), None);

            for (raw, code) in [
                (r#""1""#, "wrong-dtype"),
                ("1.0", "wrong-dtype"),
                ("1.5", "wrong-dtype"),
                ("true", "wrong-dtype"),
                ("[1]", "wrong-dtype"),
                (r#"{"id": 1}"#, "wrong-dtype"),
                ("-1", "out-of-range"),
                ("18446744073709551615", "out-of-range"),
            ] {
                let line = format!(r#"{{"phoneme_ids": [1, 2], "{field}": {raw}}}"#);
                match JsonlUtterance::parse(&line) {
                    Err(PiperError::InvalidArgument { reason }) => {
                        let prefix = format!("piper-plus: {field}: {code}");
                        assert!(
                            reason.starts_with(&prefix) && !reason.contains('\n'),
                            "{line}: expected one line starting with {prefix:?}, got {reason:?}"
                        );
                    }
                    other => panic!("{line}: expected InvalidArgument, got {other:?}"),
                }
            }
        }
    }

    #[test]
    fn test_parse_minimal_jsonl() {
        let line = r#"{"phoneme_ids": [1, 2, 3]}"#;
        let utt = JsonlUtterance::parse(line).unwrap();
        assert_eq!(utt.phoneme_ids, vec![1, 2, 3]);
        assert!(utt.speaker_id.is_none());
        assert!(utt.prosody_features.is_none());
        assert!(utt.language.is_none());
    }

    /// `"language"` read as the training side reads it (`if not language`
    /// is no language; another value is its text).
    #[test]
    fn test_parse_language_code() {
        for (value, want) in [
            (r#""en""#, Some("en")),
            (r#""pt-PT""#, Some("pt-PT")),
            (r#""""#, None),
            ("null", None),
            ("false", None),
            ("0", None),
            ("[]", None),
            ("{}", None),
            ("5", Some("5")),
            ("true", Some("true")),
        ] {
            let line = format!(r#"{{"phoneme_ids": [1, 2], "language": {value}}}"#);
            let utt = JsonlUtterance::parse(&line).unwrap();
            assert_eq!(utt.language.as_deref(), want, "{value}");
        }
    }

    #[test]
    fn test_parse_full_jsonl() {
        let line = r#"{"phoneme_ids": [1, 2], "speaker_id": 5, "prosody_features": [{"a1": -2, "a2": 1, "a3": 5}, null]}"#;
        let utt = JsonlUtterance::parse(line).unwrap();
        assert_eq!(utt.speaker_id, Some(5));
        let pf = utt.prosody_features.as_ref().unwrap();
        assert_eq!(pf.len(), 2);
        assert_eq!(pf[0].as_ref().unwrap().a1, -2);
        assert!(pf[1].is_none());
    }

    #[test]
    fn test_to_request_defaults() {
        let line = r#"{"phoneme_ids": [1, 2, 3]}"#;
        let utt = JsonlUtterance::parse(line).unwrap();
        let req = utt.to_request(0.4, 1.0, 0.5);
        assert_eq!(req.noise_scale, 0.4);
        assert_eq!(req.length_scale, 1.0);
        assert!(req.speaker_id.is_none());
    }

    #[test]
    fn test_speaker_embedding_preserved_in_to_request() {
        let line = r#"{"phoneme_ids": [1, 2, 3], "speaker_embedding": [0.1, 0.2, 0.3]}"#;
        let utt = JsonlUtterance::parse(line).unwrap();
        let req = utt.to_request(0.4, 1.0, 0.5);
        let emb = req
            .speaker_embedding
            .expect("speaker_embedding must not be None");
        assert_eq!(emb.len(), 3);
        assert!((emb[0] - 0.1_f32).abs() < 1e-6);
        assert!((emb[1] - 0.2_f32).abs() < 1e-6);
        assert!((emb[2] - 0.3_f32).abs() < 1e-6);
    }

    #[test]
    fn test_jsonl_reader() {
        let input = "{ \"phoneme_ids\": [1] }\n{ \"phoneme_ids\": [2, 3] }\n";
        let reader = JsonlReader::new(input.as_bytes());
        let results: Vec<_> = reader.collect();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].as_ref().unwrap().phoneme_ids, vec![1]);
        assert_eq!(results[1].as_ref().unwrap().phoneme_ids, vec![2, 3]);
    }

    #[test]
    fn test_jsonl_speaker_embedding_deserialization() {
        let line =
            r#"{"text": "hello", "phoneme_ids": [1, 2, 3], "speaker_embedding": [0.1, 0.2, 0.3]}"#;
        let utt = JsonlUtterance::parse(line).unwrap();
        let emb = utt
            .speaker_embedding
            .expect("speaker_embedding must not be None");
        assert_eq!(emb.len(), 3);
        assert!((emb[0] - 0.1_f32).abs() < 1e-6);
        assert!((emb[1] - 0.2_f32).abs() < 1e-6);
        assert!((emb[2] - 0.3_f32).abs() < 1e-6);
    }

    #[test]
    fn test_jsonl_no_speaker_embedding_defaults_to_none() {
        let line = r#"{"phoneme_ids": [1, 2, 3]}"#;
        let utt = JsonlUtterance::parse(line).unwrap();
        assert!(utt.speaker_embedding.is_none());
    }

    // ------------------------------------------------------------------
    // Shared JSONL prosody_features contract (Issue #1086).
    // Spec: docs/spec/inference-input-contract.toml [prosody_features.jsonl]
    // ------------------------------------------------------------------

    const CASES_FIXTURE: &str = "tests/fixtures/phoneme_input/jsonl_prosody_cases.json";
    const CLI_FIXTURE: &str = "tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl";

    fn repo_root() -> std::path::PathBuf {
        // CARGO_MANIFEST_DIR points at src/rust/piper-core; ../../.. is repo root.
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
    }

    fn load_cases() -> serde_json::Value {
        let path = repo_root().join(CASES_FIXTURE);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        serde_json::from_str(&text).expect("fixture must be valid JSON")
    }

    fn decode(line: &str) -> Result<Option<Vec<[i32; 3]>>, String> {
        JsonlUtterance::parse(line)
            .map(|utt| utt.to_request(0.0, 1.0, 0.0).prosody_features)
            .map_err(|e| e.to_string())
    }

    fn expected_rows(expected: &serde_json::Value) -> Option<Vec<[i32; 3]>> {
        if expected.is_null() {
            return None;
        }
        let rows = expected
            .as_array()
            .expect("expected must be an array or null");
        Some(
            rows.iter()
                .map(|row| {
                    let r = row.as_array().expect("row must be an array");
                    assert_eq!(r.len(), 3, "fixture rows have 3 items");
                    let v = |i: usize| r[i].as_i64().unwrap() as i32;
                    [v(0), v(1), v(2)]
                })
                .collect(),
        )
    }

    #[test]
    fn test_prosody_contract_valid_cases() {
        let cases = load_cases();
        let valid = cases["valid"].as_array().expect("valid[]");
        assert!(!valid.is_empty());
        let mut failures = Vec::new();
        for case in valid {
            let name = case["name"].as_str().unwrap();
            let line = case["line"].as_str().unwrap();
            let want = expected_rows(&case["expected"]);
            match decode(line) {
                Ok(got) if got == want => {}
                Ok(got) => failures.push(format!("{name}: got {got:?}, want {want:?}")),
                Err(e) => failures.push(format!("{name}: unexpected error: {e}")),
            }
        }
        assert!(
            failures.is_empty(),
            "valid case failures:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn test_prosody_contract_invalid_cases() {
        let cases = load_cases();
        let invalid = cases["invalid"].as_array().expect("invalid[]");
        assert!(!invalid.is_empty());
        let mut failures = Vec::new();
        for case in invalid {
            let name = case["name"].as_str().unwrap();
            let line = case["line"].as_str().unwrap();
            let code = case["error_code"].as_str().unwrap();
            match decode(line) {
                Ok(got) => failures.push(format!("{name}: accepted, decoded to {got:?}")),
                Err(msg) if !msg.contains(&format!("{PROSODY_ERROR_PREFIX}{code}")) => {
                    failures.push(format!(
                        "{name}: error lacks {PROSODY_ERROR_PREFIX:?}{code:?}: {msg}"
                    ));
                }
                Err(_) => {}
            }
        }
        assert!(
            failures.is_empty(),
            "invalid case failures:\n{}",
            failures.join("\n")
        );
    }

    /// The CLI fixture's three lines (object / array / mixed with null)
    /// must all decode to the same rows.
    #[test]
    fn test_prosody_cli_fixture_lines_decode_to_same_rows() {
        let path = repo_root().join(CLI_FIXTURE);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let rows: Vec<Option<Vec<[i32; 3]>>> = JsonlReader::new(text.as_bytes())
            .map(|r| {
                r.expect("every fixture line must parse")
                    .to_request(0.0, 1.0, 0.0)
                    .prosody_features
            })
            .collect();
        assert_eq!(rows.len(), 3);
        assert!(rows[0].is_some());
        assert_eq!(rows[0], rows[1], "object form vs array form");
        assert_eq!(rows[0], rows[2], "object form vs mixed form");
    }

    /// Direct `serde_json::from_str::<JsonlUtterance>` (bypassing `parse`)
    /// must accept the same element forms.
    #[test]
    fn test_prosody_direct_deserialize_accepts_array_form() {
        let utt: JsonlUtterance = serde_json::from_str(
            r#"{"phoneme_ids": [1, 2, 3], "prosody_features": [[1, 2, 3], {"a1": 4, "a2": 5, "a3": 6}, null]}"#,
        )
        .unwrap();
        let req = utt.to_request(0.0, 1.0, 0.0);
        assert_eq!(
            req.prosody_features,
            Some(vec![[1, 2, 3], [4, 5, 6], [0, 0, 0]])
        );
    }
}
