use serde::{Deserialize, Deserializer};
use std::collections::HashMap;
use std::path::Path;

use crate::error::PiperError;

pub type PhonemeIdMap = HashMap<String, Vec<i64>>;

/// Prefix of the `speaker_embedding` width errors.
pub const SPEAKER_EMBEDDING_ERROR_PREFIX: &str = "piper-plus: speaker_embedding: ";

#[derive(Debug, Clone, Deserialize)]
pub struct VoiceConfig {
    #[serde(default)]
    pub audio: AudioConfig,

    #[serde(default = "default_num_speakers")]
    pub num_speakers: usize,

    #[serde(default)]
    pub num_symbols: usize,

    #[serde(default)]
    pub phoneme_type: PhonemeType,

    #[serde(default)]
    pub phoneme_id_map: PhonemeIdMap,

    #[serde(default = "default_num_languages")]
    pub num_languages: usize,

    #[serde(default)]
    pub language_id_map: HashMap<String, i64>,

    #[serde(default)]
    pub speaker_id_map: HashMap<String, i64>,

    /// config.json の任意キー `speaker_embedding_dim` (top-level、無いか
    /// `null` なら `None`)。JSON の整数でない値 (小数・文字列・真偽値など) も
    /// ここでは読み込みを止めずに [`ConfigDim::NotInteger`] として持ち、モデルの
    /// 読み込み時に [`resolve_speaker_embedding_dim`] が `invalid-config-dim`
    /// にする (モデルに `speaker_embedding` 入力が無ければ幅は使わないため)。
    #[serde(default, deserialize_with = "deserialize_config_dim")]
    pub speaker_embedding_dim: Option<ConfigDim>,
}

/// config.json の `speaker_embedding_dim` の値 (読んだまま)。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigDim {
    /// JSON の整数 (0 以下も含む。検査は [`resolve_speaker_embedding_dim`])。
    Integer(i64),
    /// JSON の整数でない値 (`192.5` / `"192"` / `true` など)。JSON の表記を持つ。
    NotInteger(String),
}

impl From<i64> for ConfigDim {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl std::fmt::Display for ConfigDim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Integer(value) => write!(f, "{value}"),
            Self::NotInteger(json) => f.write_str(json),
        }
    }
}

/// `speaker_embedding_dim` は型を問わず受け取る (`null` = キーが無いのと同じ)。
/// 型の検査を serde の型エラーにせず、契約のコード `invalid-config-dim` で
/// 止めるため。
fn deserialize_config_dim<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ConfigDim>, D::Error> {
    Ok(match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::Null => None,
        serde_json::Value::Number(n) => Some(
            n.as_i64()
                .map_or_else(|| ConfigDim::NotInteger(n.to_string()), ConfigDim::Integer),
        ),
        other => Some(ConfigDim::NotInteger(other.to_string())),
    })
}

impl Default for VoiceConfig {
    /// serde の既定値と同じ (`num_speakers` / `num_languages` = 1)。
    fn default() -> Self {
        Self {
            audio: AudioConfig::default(),
            num_speakers: default_num_speakers(),
            num_symbols: 0,
            phoneme_type: PhonemeType::default(),
            phoneme_id_map: PhonemeIdMap::new(),
            num_languages: default_num_languages(),
            language_id_map: HashMap::new(),
            speaker_id_map: HashMap::new(),
            speaker_embedding_dim: None,
        }
    }
}

/// モデルの `speaker_embedding` 入力の 2 番目の軸。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerEmbeddingAxis {
    /// モデルに `speaker_embedding` 入力が無い。
    Absent,
    /// 静的な幅。
    Static(usize),
    /// 動的 (symbolic / -1 / 0 / 不明)。
    Dynamic,
}

impl SpeakerEmbeddingAxis {
    /// ONNX の入力形状の 2 番目の値 (`None` = 軸が無い) から作る。
    /// 正の値だけを静的な幅とみなし、-1 / 0 / 欠落は動的とする。
    pub fn from_declared_dim(dim: Option<i64>) -> Self {
        match dim {
            Some(d) if d > 0 => Self::Static(d as usize),
            _ => Self::Dynamic,
        }
    }
}

fn speaker_embedding_error(code: &str, detail: String) -> PiperError {
    PiperError::ModelLoad(format!("{SPEAKER_EMBEDDING_ERROR_PREFIX}{code} ({detail})"))
}

/// `speaker_embedding` 入力の幅をモデルの読み込み時に決める。
///
/// - 入力が無い (`Absent`): 幅は不要 → `Ok(None)` (config の値は見ない)。
/// - config の `speaker_embedding_dim` が JSON の整数でない、または 0 以下
///   → `invalid-config-dim`。
/// - 静的な軸: その値。config があって違えば `config-dim-mismatch`。
/// - 動的な軸: config の値。config も無ければ `dim-unknown`
///   (192 / 256 を黙って使わない)。
pub fn resolve_speaker_embedding_dim(
    axis: SpeakerEmbeddingAxis,
    config_dim: Option<&ConfigDim>,
) -> Result<Option<usize>, PiperError> {
    if axis == SpeakerEmbeddingAxis::Absent {
        return Ok(None);
    }
    let config_dim = match config_dim {
        Some(ConfigDim::Integer(d)) if *d > 0 => Some(*d as usize),
        Some(invalid) => {
            return Err(speaker_embedding_error(
                "invalid-config-dim",
                format!(
                    "config.json speaker_embedding_dim is {invalid}, must be a positive integer"
                ),
            ));
        }
        None => None,
    };
    match (axis, config_dim) {
        (SpeakerEmbeddingAxis::Static(graph), Some(config)) if graph != config => {
            Err(speaker_embedding_error(
                "config-dim-mismatch",
                format!(
                    "the model's speaker_embedding input is {graph} wide but config.json \
                     speaker_embedding_dim is {config}"
                ),
            ))
        }
        (SpeakerEmbeddingAxis::Static(graph), _) => Ok(Some(graph)),
        (SpeakerEmbeddingAxis::Dynamic, Some(config)) => Ok(Some(config)),
        (SpeakerEmbeddingAxis::Dynamic, None) => Err(speaker_embedding_error(
            "dim-unknown",
            "the model's speaker_embedding input has a dynamic width; set \
             speaker_embedding_dim in config.json"
                .to_string(),
        )),
        (SpeakerEmbeddingAxis::Absent, _) => Ok(None),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AudioConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,

    /// VITS hop length (samples per acoustic frame).
    ///
    /// Required for converting frame-level ``durations`` (model output) into
    /// audio-sample positions during Strategy A post-trim. Defaults to 256
    /// to keep older config.json files (no `audio.hop_size` field) working.
    #[serde(default = "default_hop_size")]
    pub hop_size: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 22050,
            hop_size: 256,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum PhonemeType {
    #[default]
    #[serde(alias = "espeak")]
    Espeak,
    #[serde(alias = "openjtalk")]
    OpenJTalk,
    Bilingual,
    Multilingual,
    Text,
}

fn default_num_speakers() -> usize {
    1
}
fn default_num_languages() -> usize {
    1
}
fn default_sample_rate() -> u32 {
    22050
}
fn default_hop_size() -> u32 {
    256
}

impl VoiceConfig {
    /// config.json を読み込む
    pub fn load(path: &Path) -> Result<Self, PiperError> {
        let content = std::fs::read_to_string(path).map_err(|_| PiperError::ConfigNotFound {
            path: path.display().to_string(),
        })?;
        let config: VoiceConfig = serde_json::from_str(&content)?;
        Ok(config)
    }

    /// モデルがマルチスピーカーか
    pub fn is_multi_speaker(&self) -> bool {
        self.num_speakers > 1
    }

    /// モデルが多言語か
    pub fn is_multilingual(&self) -> bool {
        self.num_languages > 1
    }

    /// The languages a multilingual / bilingual phonemizer segments text
    /// into, sorted: the keys of `language_id_map`, or, when the config has
    /// none, the languages the Python runtime uses for such a config
    /// (`PiperVoice._multilingual_languages`): `["en", "ja"]` for bilingual,
    /// the six trained languages otherwise. A config without
    /// language_id_map still loads (`docs/spec/onnx-io-signature.toml`
    /// [runtime_feed] config_gates_load = false); the graph's lid gets 0.
    pub fn phonemizer_languages(&self) -> Vec<String> {
        let mut languages: Vec<String> = if self.language_id_map.is_empty() {
            let fallback: &[&str] = if self.phoneme_type == PhonemeType::Bilingual {
                &["ja", "en"]
            } else {
                &["ja", "en", "zh", "es", "fr", "pt"]
            };
            fallback.iter().map(|l| (*l).to_string()).collect()
        } else {
            self.language_id_map.keys().cloned().collect()
        };
        languages.sort();
        languages
    }

    /// sid テンソルが必要か
    pub fn needs_sid(&self) -> bool {
        self.is_multi_speaker() || self.is_multilingual()
    }

    /// config が多言語モデルを名乗っているか (`num_languages > 1`)。
    ///
    /// lid を渡すか・その値はこれで決めない: lid はグラフが宣言していれば
    /// 渡し、値は呼び出し側の言語を `language_id_map` から引く
    /// (`docs/spec/onnx-io-signature.toml` [runtime_feed] lid /
    /// `config_gates_load = false`、`PiperVoice` のテキスト経路)。
    pub fn needs_lid(&self) -> bool {
        self.is_multilingual()
    }

    /// prosody_features テンソルが必要か (phoneme_id_map に prosody 関連キーがあるか)
    pub fn needs_prosody(&self) -> bool {
        // prosody_features の有無はONNXモデルの入力ノードで判定するのが正確
        // ここではconfig情報からのヒューリスティック
        self.phoneme_type == PhonemeType::OpenJTalk
            || self.phoneme_type == PhonemeType::Bilingual
            || self.phoneme_type == PhonemeType::Multilingual
    }

    /// config.json のフォールバック検索
    /// 1. --config で明示指定
    /// 2. {model}.onnx.json
    /// 3. {model_dir}/config.json
    pub fn resolve_config_path(
        model_path: &Path,
        explicit_config: Option<&Path>,
    ) -> Result<std::path::PathBuf, PiperError> {
        if let Some(p) = explicit_config {
            if p.exists() {
                return Ok(p.to_path_buf());
            }
            return Err(PiperError::ConfigNotFound {
                path: p.display().to_string(),
            });
        }

        // {model}.onnx.json
        let onnx_json = model_path.with_extension("onnx.json");
        if onnx_json.exists() {
            return Ok(onnx_json);
        }

        // {model_dir}/config.json
        if let Some(dir) = model_path.parent() {
            let dir_config = dir.join("config.json");
            if dir_config.exists() {
                return Ok(dir_config);
            }
        }

        Err(PiperError::ConfigNotFound {
            path: format!("no config found for {}", model_path.display()),
        })
    }

    /// Validate the config for correctness.
    /// Returns Ok(()) if valid, or Err with a description of the first problem found.
    pub fn validate(&self) -> Result<(), String> {
        // 1. phoneme_id_map must not be empty
        if self.phoneme_id_map.is_empty() {
            return Err("phoneme_id_map is empty".to_string());
        }

        // 2-4. Required markers
        if !self.phoneme_id_map.contains_key("^") {
            return Err("phoneme_id_map missing required BOS marker '^'".to_string());
        }
        if !self.phoneme_id_map.contains_key("_") {
            return Err("phoneme_id_map missing required PAD marker '_'".to_string());
        }
        if !self.phoneme_id_map.contains_key("$") {
            return Err("phoneme_id_map missing required EOS marker '$'".to_string());
        }

        // 5. Each ID list must be non-empty
        for (key, ids) in &self.phoneme_id_map {
            if ids.is_empty() {
                return Err(format!("phoneme_id_map[\"{key}\"] has empty ID list"));
            }
        }

        // 6. sample_rate range check
        if self.audio.sample_rate < 8000 || self.audio.sample_rate > 48000 {
            return Err(format!(
                "audio.sample_rate={} out of range [8000, 48000]",
                self.audio.sample_rate
            ));
        }

        // 7-8. Multilingual/Bilingual: a language_id_map that is there must
        // match num_languages. An empty one is valid: the phonemizer falls
        // back to `phonemizer_languages()` and the graph's lid gets 0
        // (onnx-io-signature.toml [runtime_feed] config_gates_load = false).
        if matches!(
            self.phoneme_type,
            PhonemeType::Multilingual | PhonemeType::Bilingual
        ) && !self.language_id_map.is_empty()
            && self.num_languages > 1
            && self.language_id_map.len() != self.num_languages
        {
            return Err(format!(
                "num_languages={} but language_id_map has {} entries",
                self.num_languages,
                self.language_id_map.len()
            ));
        }

        // 9. speaker_id_map warning (non-blocking)
        if self.num_speakers > 1 && self.speaker_id_map.is_empty() {
            eprintln!(
                "warning: num_speakers={} but speaker_id_map is empty",
                self.num_speakers
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deserialize_minimal_config() {
        let json = r#"{"phoneme_id_map": {"a": [1]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.audio.sample_rate, 22050);
        // hop_size defaults to 256 when missing — keeps older configs working.
        assert_eq!(config.audio.hop_size, 256);
        assert_eq!(config.num_speakers, 1);
        assert_eq!(config.num_languages, 1);
        assert!(!config.is_multilingual());
        assert!(!config.needs_lid());
    }

    #[test]
    fn test_deserialize_audio_hop_size() {
        // Explicit hop_size is honoured.
        let json =
            r#"{"phoneme_id_map": {"a": [1]}, "audio": {"sample_rate": 22050, "hop_size": 512}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.audio.hop_size, 512);
    }

    #[test]
    fn test_deserialize_audio_default_hop_size_when_audio_missing() {
        // No audio section at all → both defaults apply.
        let json = r#"{"phoneme_id_map": {"a": [1]}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.audio.sample_rate, 22050);
        assert_eq!(config.audio.hop_size, 256);
    }

    #[test]
    fn test_audio_config_default() {
        // Ensure Default impl matches serde defaults.
        let audio = AudioConfig::default();
        assert_eq!(audio.sample_rate, 22050);
        assert_eq!(audio.hop_size, 256);
    }

    #[test]
    fn test_deserialize_multilingual_config() {
        let json = r#"{
            "num_speakers": 571,
            "num_languages": 6,
            "phoneme_type": "multilingual",
            "phoneme_id_map": {"^": [1], "_": [0]},
            "language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.is_multilingual());
        assert!(config.needs_sid());
        assert!(config.needs_lid());
        assert_eq!(config.language_id_map.len(), 6);
    }

    #[test]
    fn test_phoneme_type_deserialization() {
        let json = r#"{"phoneme_type": "openjtalk"}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.phoneme_type, PhonemeType::OpenJTalk);
    }

    #[test]
    fn test_validate_minimal_valid() {
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2], "a": [15]},
            "audio": {"sample_rate": 22050}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_validate_empty_phoneme_id_map() {
        let json = r#"{"phoneme_id_map": {}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("empty"), "Error: {err}");
    }

    #[test]
    fn test_validate_missing_bos() {
        let json = r#"{"phoneme_id_map": {"_": [0], "$": [2]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("BOS"), "Error: {err}");
    }

    #[test]
    fn test_validate_missing_pad() {
        let json = r#"{"phoneme_id_map": {"^": [1], "$": [2]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("PAD"), "Error: {err}");
    }

    #[test]
    fn test_validate_missing_eos() {
        let json = r#"{"phoneme_id_map": {"^": [1], "_": [0]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("EOS"), "Error: {err}");
    }

    #[test]
    fn test_validate_empty_id_list() {
        let json = r#"{"phoneme_id_map": {"^": [1], "_": [0], "$": [2], "a": []}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("empty ID list"), "Error: {err}");
    }

    #[test]
    fn test_validate_sample_rate_zero() {
        let json =
            r#"{"phoneme_id_map": {"^": [1], "_": [0], "$": [2]}, "audio": {"sample_rate": 0}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("out of range"), "Error: {err}");
    }

    #[test]
    fn test_validate_sample_rate_too_high() {
        let json = r#"{"phoneme_id_map": {"^": [1], "_": [0], "$": [2]}, "audio": {"sample_rate": 100000}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("out of range"), "Error: {err}");
    }

    /// A multilingual / bilingual config without language_id_map is valid
    /// (`docs/spec/onnx-io-signature.toml` [runtime_feed]
    /// config_gates_load = false, case lid-without-language-map): the
    /// phonemizer falls back to the Python runtime's languages and the
    /// graph's lid gets 0. A map that is there must still match
    /// num_languages.
    #[test]
    fn test_validate_multilingual_empty_lang_map() {
        for (phoneme_type, expected) in [
            ("multilingual", vec!["en", "es", "fr", "ja", "pt", "zh"]),
            ("bilingual", vec!["en", "ja"]),
        ] {
            let json = format!(
                r#"{{
                "phoneme_id_map": {{"^": [1], "_": [0], "$": [2]}},
                "audio": {{"sample_rate": 22050}},
                "phoneme_type": "{phoneme_type}",
                "num_languages": 6,
                "language_id_map": {{}}
            }}"#
            );
            let config: VoiceConfig = serde_json::from_str(&json).unwrap();
            assert!(
                config.validate().is_ok(),
                "{phoneme_type}: {:?}",
                config.validate()
            );
            assert_eq!(config.phonemizer_languages(), expected, "{phoneme_type}");
        }
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2]},
            "audio": {"sample_rate": 22050},
            "phoneme_type": "multilingual",
            "num_languages": 6,
            "language_id_map": {"ja": 0, "en": 1}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("num_languages=6"), "Error: {err}");
        assert_eq!(config.phonemizer_languages(), ["en", "ja"]);
    }

    #[test]
    fn test_validate_multilingual_valid() {
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2], "a": [15]},
            "audio": {"sample_rate": 22050},
            "phoneme_type": "multilingual",
            "num_languages": 6,
            "language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_validate_single_lang_empty_lang_map_ok() {
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2]},
            "audio": {"sample_rate": 22050},
            "num_languages": 1,
            "language_id_map": {}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.validate().is_ok());
    }
}
