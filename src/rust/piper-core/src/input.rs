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
    /// JSONL 行をパースし、`prosody_features` と `speaker_id` /
    /// `language_id` を検証する。
    ///
    /// `speaker_id` / `language_id` は JSON の整数 >= 0 だけ ([`jsonl_id`])。
    /// 誤りは `PiperError::InvalidArgument` (`piper-plus: speaker_id:
    /// wrong-dtype (...)` / `out-of-range`、language_id も同様)。
    ///
    /// `prosody_features` の誤りは `PiperError::InvalidArgument` で返し、
    /// その理由は `piper-plus: prosody_features: <code> (...)` の形になる
    /// (code は `not-a-list` / `wrong-shape-time-dim` /
    /// `wrong-shape-feature-dim` / `invalid-element`)。
    pub fn parse(line: &str) -> Result<Self, PiperError> {
        let mut value: Value = serde_json::from_str(line)?;
        // prosody_features は serde のエラーに code を載せられないので、
        // 先に取り出して自前で検証する。
        let raw_prosody = value
            .as_object_mut()
            .and_then(|m| m.remove("prosody_features"));
        // speaker_id / language_id も同じ: JSON の整数 >= 0 だけを受け付け、
        // 文字列・小数・負の数は code 付きのエラーにする (serde の i64 は
        // 負の数を通し、型の誤りに code を載せられない)。
        let raw_speaker_id = value.as_object_mut().and_then(|m| m.remove("speaker_id"));
        let raw_language_id = value.as_object_mut().and_then(|m| m.remove("language_id"));
        let speaker_id = jsonl_id("speaker_id", raw_speaker_id.as_ref())?;
        let language_id = jsonl_id("language_id", raw_language_id.as_ref())?;
        let mut utt: JsonlUtterance = serde_json::from_value(value)?;
        utt.speaker_id = speaker_id;
        utt.language_id = language_id;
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

/// stdin から JSONL 行を読み込むイテレータ
pub struct JsonlReader<R: std::io::BufRead> {
    reader: R,
    line_buf: String,
}

impl<R: std::io::BufRead> JsonlReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            line_buf: String::new(),
        }
    }
}

impl<R: std::io::BufRead> Iterator for JsonlReader<R> {
    type Item = Result<JsonlUtterance, PiperError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            self.line_buf.clear();
            match self.reader.read_line(&mut self.line_buf) {
                Ok(0) => return None, // EOF
                Ok(_) => {
                    let trimmed = self.line_buf.trim();
                    if trimmed.is_empty() {
                        continue; // skip empty lines without recursion
                    }
                    return Some(JsonlUtterance::parse(trimmed));
                }
                Err(e) => return Some(Err(PiperError::AudioOutput(e))),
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
