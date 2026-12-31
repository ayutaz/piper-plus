//! ONNX 推論エンジン
//!
//! VITS モデルの ONNX Runtime 推論を行う。
//! 入力テンソルの構築・条件付きテンソル追加・出力変換を担当。
//!
//! ## 短テキスト緩和策 (Strategy A + B)
//!
//! VITS は短い phoneme 列 (< 40 tokens) で Duration Predictor が
//! 不安定になり、音声が崩壊・0秒になる問題がある。
//! `synthesize()` 内で自動的に以下の緩和策を適用する:
//!
//! - **Strategy A (Silence Padding + Post-trim)**: pause トークン (ID=0) を
//!   BOS 直後と EOS 直前に均等挿入して MIN_PHONEME_IDS まで延長し、
//!   推論後に先頭・末尾の無音をトリムする。
//! - **Strategy B (Dynamic Scales Adjustment)**: noise_scale と noise_w を
//!   phoneme 長に比例して低減し、短い入力での雑音を抑制する。

use std::borrow::Cow;
use std::path::Path;
use std::time::Instant;

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::audio::audio_float_to_int16;
use crate::config::{
    DEFAULT_LENGTH_SCALE, DEFAULT_NOISE_SCALE, DEFAULT_NOISE_W, InferenceConfig, Scales,
    SpeakerEmbeddingAxis, VoiceConfig,
};
use crate::error::PiperError;

/// VITS 小モデルの intra-op スレッド上限。
/// 4 以上では待機コストが推論時間を上回る。
/// docs/spec/ort-session-contract.toml の session.max_intra_threads と同期。
pub const MAX_INTRA_THREADS: usize = 4;

/// デフォルトの warmup 実行回数。
/// ORT JIT キャッシュは 1-2 回で安定するが、安全マージンとして 2 回。
pub const DEFAULT_WARMUP_RUNS: usize = 2;

/// warmup 用のダミー phoneme 入力長。
/// 本番入力 (50-200) と同程度の形状で ORT メモリアロケーションを温める。
/// docs/spec/ort-session-contract.toml の warmup.phoneme_length と同期。
pub const WARMUP_PHONEME_LENGTH: usize = 100;

// ---------------------------------------------------------------------------
// ORT セッション契約の値。docs/spec/ort-session-contract.toml と同期させること。
// tests/test_ort_session_contract.rs が fixture
// (tests/fixtures/ort_session/contract.json) とこれらの定数を比べる。
// 本番コードはリテラルではなくこれらの定数を使う。
// ---------------------------------------------------------------------------

/// inter-op スレッド数 (session.inter_op_threads)。
pub const INTER_OP_THREADS: usize = 1;

/// 並列実行モードを使うか。`false` = SEQUENTIAL (session.execution_mode)。
/// VITS は分岐が少なく並列化のメリットが薄い。
pub const PARALLEL_EXECUTION: bool = false;

/// メモリパターン最適化 (session.enable_memory_pattern)。
pub const ENABLE_MEMORY_PATTERN: bool = true;

/// `session.dynamic_block_base` (session.dynamic_block_base)。
pub const DYNAMIC_BLOCK_BASE: u32 = 4;

/// warmup のダミー入力の先頭 ID (warmup.bos_token)。
pub const WARMUP_BOS_TOKEN: i64 = 1;

/// warmup のダミー入力の末尾 ID (warmup.eos_token)。
pub const WARMUP_EOS_TOKEN: i64 = 2;

/// warmup のダミー音素 ID (warmup.dummy_phoneme)。
pub const WARMUP_DUMMY_PHONEME: i64 = 8;

/// warmup の noise_scale (warmup.noise_scale)。
pub const WARMUP_NOISE_SCALE: f32 = 0.4;

/// warmup の length_scale (warmup.length_scale)。
pub const WARMUP_LENGTH_SCALE: f32 = 1.0;

/// warmup の noise_w (warmup.noise_w)。
pub const WARMUP_NOISE_W: f32 = 0.5;

/// 最適化済みモデルキャッシュの拡張子 (cache.optimized_extension)。
/// 実際のパスは `<model>.<device_label>.<OPTIMIZED_CACHE_EXTENSION>`。
pub const OPTIMIZED_CACHE_EXTENSION: &str = "opt.onnx";

/// キャッシュ完了を示すセンチネルの拡張子 (cache.sentinel_extension)。
pub const CACHE_SENTINEL_EXTENSION: &str = "opt.onnx.ok";

/// センチネルファイルの中身 (cache.sentinel_content)。
pub const CACHE_SENTINEL_CONTENT: &str = "ok";

/// Prefix of the error raised when the audio output is not float32
/// (`docs/spec/onnx-io-signature.toml` `[runtime_feed]` `audio_dtype_error`).
/// The bytes are never reinterpreted as float32.
pub const OUTPUT_DTYPE_ERROR_PREFIX: &str = "piper-plus: output: wrong-dtype";

/// Prefix of the error raised when the graph has no output named `output`
/// (`[runtime_feed]` `audio_missing_error`). No other output is read as the
/// audio.
pub const OUTPUT_MISSING_ERROR_PREFIX: &str = "piper-plus: output: missing";

/// Prefix of the load error for a `--model` file onnxruntime cannot load as
/// an ONNX model (`docs/spec/inference-input-contract.toml` `[model_file]`).
pub const MODEL_INVALID_ONNX_PREFIX: &str = "piper-plus: model: invalid-onnx ";

/// Prefix of the warning logged when the `durations` output is not float32
/// (`[runtime_feed]` `durations_dtype_warning`). The audio is returned and
/// the durations are treated as absent.
pub const DURATIONS_DTYPE_WARNING_PREFIX: &str = "piper-plus: durations: wrong-dtype";

/// `tracing` target of the durations warning. A caller that reports the
/// warning itself (the CLI's `--output-timing`, which says in the same line
/// that no timing was written) turns this target off, so the warning is one
/// line; it reads the message with [`OnnxEngine::last_durations_warning`].
pub const DURATIONS_WARNING_TARGET: &str = "piper_plus::durations";

/// Start of the error when ONNX Runtime's run of the voice model fails
/// (`docs/spec/output-file-contract.toml` `[error_line]`:
/// `piper-plus: inference: run-failed (<reason>)`, the reason on one line).
/// The CLI prints it as its one error line, with no context after it.
pub const RUN_FAILED_ERROR_PREFIX: &str = "piper-plus: inference: run-failed";

/// Prefix of the error raised before the session runs when the caller's
/// speaker embedding is not as wide as the width resolved at load
/// ([`crate::config::resolve_speaker_embedding_dim`]): `[runtime_feed]`
/// `speaker_embedding_width_error` /
/// `docs/spec/inference-input-contract.toml` `[speaker_embedding.error_codes]`.
pub const SPEAKER_EMBEDDING_WRONG_DIM_PREFIX: &str = "piper-plus: speaker_embedding: wrong-dim";

/// The conditioning inputs a graph declares (`sid`, `lid`,
/// `speaker_embedding`, `speaker_embedding_mask`) and the embedding width.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConditioningInputs {
    pub has_sid: bool,
    pub has_lid: bool,
    pub has_speaker_embedding: bool,
    pub has_speaker_embedding_mask: bool,
    /// The width resolved at load (`ModelCapabilities::speaker_embedding_dim`):
    /// the graph's static width, else config.json `speaker_embedding_dim`.
    pub speaker_embedding_width: usize,
}

/// One conditioning tensor as it is fed to the session.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct FeedTensor<T> {
    pub shape: Vec<usize>,
    pub values: Vec<T>,
}

/// The `sid` / `lid` / `speaker_embedding` / `speaker_embedding_mask` values
/// fed to the session by the last synthesis (`None` = not fed).
///
/// The tensors given to ONNX Runtime are made from this value, so tests can
/// check what was fed against `tests/fixtures/onnx_io_kinds/cases.json`
/// `expected_feed`. It is also logged at debug level as
/// `onnx feed: <json>`.
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct ConditioningFeed {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sid: Option<FeedTensor<i64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lid: Option<FeedTensor<i64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_embedding: Option<FeedTensor<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_embedding_mask: Option<FeedTensor<i64>>,
}

impl ConditioningFeed {
    /// Build the conditioning feed by the rule of
    /// `docs/spec/onnx-io-signature.toml` `[runtime_feed]`:
    ///
    /// - `sid` whenever declared (also with an embedding): `speaker_id`, else 0
    /// - `lid` whenever declared: `language_id`, else 0
    /// - `speaker_embedding` when declared: `embedding`, else zeros of the
    ///   width resolved at load ([`speaker_embedding_values`]: the graph's
    ///   static width, else config.json `speaker_embedding_dim`; no 192 is
    ///   assumed for a symbolic axis). An embedding of another size is a
    ///   `PiperError::InvalidArgument` starting with
    ///   [`SPEAKER_EMBEDDING_WRONG_DIM_PREFIX`], before the session runs.
    /// - `speaker_embedding_mask` only when declared: 1 with an embedding,
    ///   0 for the zero fallback
    ///
    /// An embedding for a graph without `speaker_embedding` is not fed (the
    /// graph would reject an undeclared input); a warning is logged.
    pub(crate) fn build(
        inputs: &ConditioningInputs,
        speaker_id: Option<i64>,
        language_id: Option<i64>,
        embedding: Option<&[f32]>,
    ) -> Result<Self, PiperError> {
        let scalar = |v: i64| FeedTensor {
            shape: vec![1],
            values: vec![v],
        };
        let sid = inputs.has_sid.then(|| scalar(speaker_id.unwrap_or(0)));
        let lid = inputs.has_lid.then(|| scalar(language_id.unwrap_or(0)));
        let speaker_embedding = if inputs.has_speaker_embedding {
            let values = speaker_embedding_values(embedding, inputs.speaker_embedding_width)?;
            Some(FeedTensor {
                shape: vec![1, values.len()],
                values,
            })
        } else {
            if embedding.is_some() {
                tracing::warn!(
                    "speaker_embedding given but the model declares no speaker_embedding input; not fed"
                );
            }
            None
        };
        let speaker_embedding_mask = inputs.has_speaker_embedding_mask.then(|| FeedTensor {
            // shape (1, 1): export_onnx.py and the Python runtime; rank 1 is
            // refused by the graph ("Invalid rank").
            shape: vec![1, 1],
            values: vec![i64::from(embedding.is_some())],
        });
        Ok(Self {
            sid,
            lid,
            speaker_embedding,
            speaker_embedding_mask,
        })
    }

    /// Log the feed at debug level (`onnx feed: <json>`).
    pub(crate) fn log(&self) {
        tracing::debug!(
            "onnx feed: {}",
            serde_json::to_string(self).unwrap_or_default()
        );
    }

    /// The ONNX Runtime tensors of this feed, named as the graph's inputs.
    pub(crate) fn tensors(&self) -> Result<Vec<(&'static str, ort::value::DynValue)>, PiperError> {
        fn tensor<T>(
            name: &'static str,
            t: &FeedTensor<T>,
        ) -> Result<(&'static str, ort::value::DynValue), PiperError>
        where
            T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static,
        {
            let value = Tensor::from_array((t.shape.clone(), t.values.clone().into_boxed_slice()))
                .map_err(|e| PiperError::Inference(format!("{name} tensor: {e}")))?;
            Ok((name, value.into_dyn()))
        }
        let mut out = Vec::with_capacity(4);
        if let Some(t) = &self.speaker_embedding {
            out.push(tensor("speaker_embedding", t)?);
        }
        if let Some(t) = &self.speaker_embedding_mask {
            out.push(tensor("speaker_embedding_mask", t)?);
        }
        if let Some(t) = &self.sid {
            out.push(tensor("sid", t)?);
        }
        if let Some(t) = &self.lid {
            out.push(tensor("lid", t)?);
        }
        Ok(out)
    }
}

/// Read the audio output by name (`output`) and check that it is float32.
///
/// A graph without an output named `output` is an `PiperError::Inference`
/// starting with [`OUTPUT_MISSING_ERROR_PREFIX`] (no other output is read
/// as the audio); any dtype other than float32 (an FP16 output, for one)
/// one starting with [`OUTPUT_DTYPE_ERROR_PREFIX`] instead of reading the
/// bytes as float32.
pub(crate) fn extract_audio_output<'a>(
    outputs: &'a ort::session::SessionOutputs<'_>,
) -> Result<&'a [f32], PiperError> {
    let output = outputs.get("output").ok_or_else(|| {
        let names: Vec<&str> = outputs.keys().collect();
        PiperError::Inference(format!(
            "{OUTPUT_MISSING_ERROR_PREFIX} (the model has no output named \"output\"; outputs: {names:?})"
        ))
    })?;
    match output.dtype() {
        ort::value::ValueType::Tensor {
            ty: ort::value::TensorElementType::Float32,
            ..
        } => {}
        ort::value::ValueType::Tensor { ty, .. } => {
            return Err(PiperError::Inference(format!(
                "{OUTPUT_DTYPE_ERROR_PREFIX} (output \"output\" is {ty}, expected f32)"
            )));
        }
        other => {
            return Err(PiperError::Inference(format!(
                "{OUTPUT_DTYPE_ERROR_PREFIX} (output \"output\" is {other:?}, expected an f32 tensor)"
            )));
        }
    }
    let (_shape, audio) = output
        .try_extract_tensor::<f32>()
        .map_err(|e| PiperError::Inference(format!("extract output: {e}")))?;
    Ok(audio)
}

/// Read the `durations` output by name. A durations output that is not
/// float32 does not fail the synthesis: the durations are `None`, as for a
/// graph without durations (no timing, no duration-based trimming), and the
/// second value is the warning, starting with
/// [`DURATIONS_DTYPE_WARNING_PREFIX`] (logged by the caller).
pub(crate) fn extract_durations_output(
    outputs: &ort::session::SessionOutputs<'_>,
) -> (Option<Vec<f32>>, Option<String>) {
    let Some(d) = outputs.get("durations") else {
        tracing::warn!("Model declares 'durations' output but tensor was not found in results");
        return (None, None);
    };
    match d.dtype() {
        ort::value::ValueType::Tensor {
            ty: ort::value::TensorElementType::Float32,
            ..
        } => {}
        other => {
            let ty = match other {
                ort::value::ValueType::Tensor { ty, .. } => ty.to_string(),
                other => format!("{other:?}"),
            };
            return (
                None,
                Some(format!(
                    "{DURATIONS_DTYPE_WARNING_PREFIX} (output \"durations\" is {ty}, expected f32)"
                )),
            );
        }
    }
    match d.try_extract_tensor::<f32>() {
        Ok((_shape, data)) => {
            tracing::debug!("Duration tensor extracted: {} values", data.len());
            (Some(data.to_vec()), None)
        }
        Err(e) => {
            tracing::warn!("Duration tensor extraction failed: {e}");
            (None, None)
        }
    }
}

/// キャッシュパスに入れるデバイス名。コロンを除く: `"cuda:0"` → `"cuda0"`
/// (cache.device_label_cpu / cache.device_label_cuda_format、C#/Python と統一)。
pub fn cache_device_label(device_type: &crate::gpu::DeviceType) -> String {
    device_type.to_string().replace(':', "")
}

// ---------------------------------------------------------------------------
// 短テキスト緩和策の定数 (Strategy A + B)
// docs/spec/short-text-contract.toml と同期させること。
// ---------------------------------------------------------------------------

/// 最小 phoneme ID 数。これ未満の場合 padding を挿入する。
///
/// Issue #356: 当初 40 と仕様で固定していたが、実機計測 (tsukuyomi 6lang) で
/// 8 phoneme 以上で安定合成可能と判明。40 では Strategy A が安定入力にも
/// 発動して padding アーティファクトを残してしまう。15 に下げて
/// 「こんにちは。」級は素通りさせ、極短文だけ Strategy A を発動させる。
pub const MIN_PHONEME_IDS: usize = 15;

/// Strategy A を発動する body 長 (= phoneme_ids から BOS/EOS を除いた数) の
/// 下限。これ未満では padding が body を圧倒し、pad token 由来の音が
/// 支配的になる (例: 「あ。」, body=2)。raw VITS 出力の方が結果として自然。
pub const MIN_BODY_FOR_STRATEGY_A: usize = 3;

/// `trim_padding_by_durations` がデフォルトで残す EOS フレーム数。
/// padding context で VITS が膨張させた EOS が末尾の余分音として聞こえるため
/// (issue #356)、デフォルトでは 0 にして EOS を完全削除する。
pub const TRIM_EOS_MAX_FRAMES: usize = 0;

/// `config.audio.hop_size` が 0 のときに使う既定 hop (サンプル数/フレーム)。
/// `config.rs` の `default_hop_size()`、`timing.rs` の `DEFAULT_HOP_LENGTH`、
/// contract の `trim.default_hop_size` と同じ値に保つ。
pub const DEFAULT_HOP_SIZE: u32 = 256;

/// RMS トリムの閾値。この RMS 以下の窓を無音とみなす。
const TRIM_THRESHOLD_RMS: f32 = 0.01;

/// トリム後に最低限保持するサンプル数 (22050 Hz x 0.1s)。
const TRIM_MIN_SAMPLES: usize = 2205;

/// RMS 計算の窓幅 (サンプル数)。
const TRIM_WINDOW_SIZE: usize = 256;

/// Pause トークン ID (= 0)。BOS/EOS 間に挿入する無音フィラー。
const PAUSE_TOKEN_ID: i64 = 0;

/// 合成パラメータ
///
/// `noise_scale` / `length_scale` / `noise_w` は呼び出し側が明示した値として
/// そのまま推論に渡し、config.json の `inference` 節より優先する。
/// `Default` の値は既定値 0.4 / 1.0 / 0.5
/// ([`crate::config::DEFAULT_NOISE_SCALE`] ほか)。
///
/// 呼び出し側が指定しなかった scale を config の `inference` 節から取るには、
/// [`OnnxEngine::resolve_scales`] で決めた値を [`SynthesisRequest::with_scales`]
/// で入れる (Issue #1071)。
#[derive(Debug, Clone)]
pub struct SynthesisRequest {
    pub phoneme_ids: Vec<i64>,
    pub prosody_features: Option<Vec<[i32; 3]>>,
    pub speaker_id: Option<i64>,
    pub speaker_embedding: Option<Vec<f32>>,
    pub language_id: Option<i64>,
    pub noise_scale: f32,
    pub length_scale: f32,
    pub noise_w: f32,
}

impl Default for SynthesisRequest {
    fn default() -> Self {
        Self {
            phoneme_ids: Vec::new(),
            prosody_features: None,
            speaker_id: None,
            speaker_embedding: None,
            language_id: None,
            noise_scale: DEFAULT_NOISE_SCALE,
            length_scale: DEFAULT_LENGTH_SCALE,
            noise_w: DEFAULT_NOISE_W,
        }
    }
}

impl SynthesisRequest {
    /// `scales` (ふつうは [`OnnxEngine::resolve_scales`] で決めた値) を
    /// `noise_scale` / `length_scale` / `noise_w` に入れる。
    pub fn with_scales(mut self, scales: Scales) -> Self {
        self.noise_scale = scales.noise_scale;
        self.length_scale = scales.length_scale;
        self.noise_w = scales.noise_w;
        self
    }

    /// 入力組み合わせの整合性を検証する。
    ///
    /// `speaker_id` と `speaker_embedding` は両方指定してよい
    /// (`docs/spec/onnx-io-signature.toml` `[runtime_feed]`、学習側の正本
    /// `piper_train.ort_utils.build_conditioning_feed` も両方を受ける):
    /// - `sid` はグラフが宣言していれば常に渡す (埋め込みがあっても)。値は
    ///   `speaker_id`、無ければ 0。宣言していなければ `speaker_id` は使わない。
    /// - `speaker_embedding` は宣言していれば渡す (無ければ零ベクトル)。
    ///   `speaker_embedding_mask` は宣言していれば、埋め込みがあるとき 1。
    ///
    /// Python runtime / C++ / C# も両方を受けて同じ値を渡す。CLI の
    /// `--speaker` と `--speaker-embedding` / `--reference-audio` の同時指定は
    /// フラグの規則として CLI 側で拒む (このメソッドの対象ではない)。
    ///
    /// 今は拒む組み合わせが無く、常に `Ok(())` を返す (公開 API なので残す)。
    pub fn validate(&self) -> Result<(), PiperError> {
        Ok(())
    }
}

/// 合成結果
#[derive(Debug)]
pub struct SynthesisResult {
    pub audio: Vec<i16>,
    pub sample_rate: u32,
    pub infer_seconds: f64,
    pub audio_seconds: f64,
    /// Phoneme durations from the model (if available).
    /// Shape: [phoneme_length], each value = number of frames.
    pub durations: Option<Vec<f32>>,
    /// 実際に推論へ渡した phoneme ID 列 (padding 適用後)。
    ///
    /// `durations` と**同じ長さ・同じ並び**なので、index 対応で音素名を
    /// 引き当てられる (issue #656)。呼び出し元が `phonemize_to_ids(text)` を
    /// 再実行して対応付けるのは誤りである: Strategy A の padding が前方に
    /// pad を挿入して index をずらすため。
    ///
    /// Strategy C も以前は原因の一つだった — 10 文字以下のテキストを SSML で
    /// ラップし、その文字列を phonemizer に渡していたので音素列がテキスト
    /// 由来のものと別物になっていた (実測で +100 ID)。#694 で音声レベルの
    /// パディングに変えたため、この経路での乖離は無くなった。
    pub phoneme_ids: Option<Vec<i64>>,
    /// 音声の先頭に挿入された無音の秒数 (Strategy C)。
    ///
    /// `durations` / `phoneme_ids` は**合成された音声**に対応しており、
    /// この無音は含まない。したがって timing をストリーム位置として使う
    /// 呼び出し元は、各エントリをこの分だけ後ろにずらす必要がある。
    /// ずらさないと短文の timing が 300 ms 早くなる (#694 の音声レベル
    /// パディング導入で生じ、#697 と同じ「timing と実ストリームの対応」
    /// の問題)。
    pub leading_silence_seconds: f64,
    /// post-trim がこの推論の音声の**先頭から**削ったサンプル数。
    ///
    /// `durations` / `phoneme_ids` はモデルの音声 (trim 前) に対応する。
    /// Strategy A の durations による trim が効いたときは BOS と前の pad の
    /// 分 (`int(sum(durations[0..1 + front_pad]) * hop)`) が音声の頭から
    /// 消えるので、durations を先頭から歩いた timing はこの分だけ遅れる。
    /// timing をこの結果の音声の位置として使う呼び出し元は、各エントリを
    /// この分だけ前にずらす (`docs/spec/phoneme-timing-contract.toml`
    /// `[calculation.post_trim_offset]`、Issue #1447)。それ以外の trim
    /// (EOS の区間・後ろの pad) は末尾だけを削るので 0。
    pub front_trim_samples: usize,
}

impl SynthesisResult {
    /// リアルタイムファクタ (推論時間 / 音声時間)。
    /// 1.0 未満ならリアルタイムより高速。
    pub fn real_time_factor(&self) -> f64 {
        if self.audio_seconds > 0.0 {
            self.infer_seconds / self.audio_seconds
        } else {
            0.0
        }
    }
}

/// モデルの ONNX 入出力ノードから検出した能力情報
#[derive(Debug, Clone)]
pub struct ModelCapabilities {
    pub has_sid: bool,
    pub has_spk_emb: bool,
    pub has_lid: bool,
    pub has_prosody: bool,
    pub has_duration_output: bool,
    /// Whether the model accepts `speaker_embedding` (float32) input.
    pub has_speaker_embedding: bool,
    /// Whether the model accepts `speaker_embedding_mask` (int64) input.
    /// PR #222 zero-shot exports may omit the mask (older format) so this
    /// must be checked separately from `has_speaker_embedding`.
    pub has_speaker_embedding_mask: bool,

    /// Width of the `speaker_embedding` input, resolved when the model is
    /// loaded ([`crate::config::resolve_speaker_embedding_dim`], Issue #1082):
    /// the graph's static width (checked against config.json
    /// `speaker_embedding_dim`), or the config value when the axis is
    /// dynamic. A dynamic axis without the config value fails the load
    /// (`dim-unknown`); no 192 / 256 is assumed. `0` when the model has no
    /// `speaker_embedding` input (`has_speaker_embedding` is false).
    /// Used for the Issue #426 zero embedding, the warmup and the length
    /// check of a caller's embedding (`wrong-dim`).
    pub speaker_embedding_dim: usize,
}

impl ModelCapabilities {
    /// A zero-shot graph: it declares `speaker_embedding` but no
    /// `speaker_embedding_mask` (every current zero-shot export). The
    /// v1.12 voice-cloning exports and the Issue #426 fixture declare the
    /// mask and are not zero-shot.
    pub fn is_zero_shot(&self) -> bool {
        self.has_speaker_embedding && !self.has_speaker_embedding_mask
    }

    pub(crate) fn conditioning_inputs(&self) -> ConditioningInputs {
        ConditioningInputs {
            has_sid: self.has_sid,
            has_lid: self.has_lid,
            has_speaker_embedding: self.has_speaker_embedding,
            has_speaker_embedding_mask: self.has_speaker_embedding_mask,
            speaker_embedding_width: self.speaker_embedding_dim,
        }
    }
}

// ---------------------------------------------------------------------------
// 短テキスト緩和策ヘルパー
// ---------------------------------------------------------------------------

/// Strategy A: phoneme_ids を MIN_PHONEME_IDS まで pause トークンで延長する。
///
/// BOS (先頭) と EOS (末尾) を保持したまま、BOS 直後と EOS 直前に
/// pause トークン (ID=0) を均等挿入する。
/// prosody_features も同期して延長する (ゼロ埋め)。
///
/// 既に MIN_PHONEME_IDS 以上の場合は変更なし。
/// body 長 (= phoneme_ids - 2) が MIN_BODY_FOR_STRATEGY_A 未満の場合は
/// padding/body 比が大きくなりすぎるため Strategy A をスキップする
/// (issue #356)。
///
/// 戻り値の 4 番目・5 番目は挿入された front / back pad トークン数。
/// padding が行われなかった場合は両方 0。durations ベース post-trim で
/// pad token のフレーム範囲を正確に切るために必要。
///
/// **Breaking change (#356):** 旧シグネチャは 3 タプルだった。
/// `pad_short_phonemes()` 直接利用者は呼び出しを更新すること。
#[allow(clippy::type_complexity)]
pub fn pad_short_phonemes(
    phoneme_ids: &[i64],
    prosody_features: Option<&Vec<[i32; 3]>>,
) -> (Vec<i64>, Option<Vec<[i32; 3]>>, bool, usize, usize) {
    let body_len = phoneme_ids.len().saturating_sub(2);
    if body_len < MIN_BODY_FOR_STRATEGY_A {
        return (phoneme_ids.to_vec(), prosody_features.cloned(), false, 0, 0);
    }
    if phoneme_ids.len() >= MIN_PHONEME_IDS {
        return (phoneme_ids.to_vec(), prosody_features.cloned(), false, 0, 0);
    }

    let deficit = MIN_PHONEME_IDS - phoneme_ids.len();
    let front_pad = deficit / 2;
    let back_pad = deficit - front_pad;

    // phoneme_ids: [BOS, ...body..., EOS]
    // → [BOS, pad*front, ...body..., pad*back, EOS]
    let mut padded = Vec::with_capacity(MIN_PHONEME_IDS);
    if !phoneme_ids.is_empty() {
        padded.push(phoneme_ids[0]); // BOS
    }
    padded.extend(std::iter::repeat_n(PAUSE_TOKEN_ID, front_pad));
    if phoneme_ids.len() > 2 {
        padded.extend_from_slice(&phoneme_ids[1..phoneme_ids.len() - 1]);
    }
    padded.extend(std::iter::repeat_n(PAUSE_TOKEN_ID, back_pad));
    if phoneme_ids.len() > 1 {
        padded.push(phoneme_ids[phoneme_ids.len() - 1]); // EOS
    }

    // prosody_features を同期延長
    let padded_prosody = prosody_features.map(|pf| {
        let mut padded_pf = Vec::with_capacity(MIN_PHONEME_IDS);
        if !pf.is_empty() {
            padded_pf.push(pf[0]);
        }
        padded_pf.extend(std::iter::repeat_n([0i32, 0, 0], front_pad));
        if pf.len() > 2 {
            padded_pf.extend_from_slice(&pf[1..pf.len() - 1]);
        }
        padded_pf.extend(std::iter::repeat_n([0i32, 0, 0], back_pad));
        if pf.len() > 1 {
            padded_pf.push(pf[pf.len() - 1]);
        }
        padded_pf
    });

    (padded, padded_prosody, true, front_pad, back_pad)
}

/// Strategy A 精密 post-trim: モデルの `durations` 出力から padding に
/// 起因するサンプル数を計算して切り落とす。
///
/// Python (`src/python_run/piper_plus/voice.py::_trim_padding_by_durations`)
/// と同じロジック・truncation で実装し、全ランタイムが同じ入力に対して
/// バイト一致の音声を返せるようにする (issue #356, クロスランタイム契約)。
///
/// 期待する padded layout:
///
/// ```text
/// [BOS, pad×front_pad, ...body..., pad×back_pad, EOS]
/// ```
///
/// `durations[i]` は VITS が phoneme i に割り当てたフレーム数。
/// `hop_size` を掛けてサンプル数に変換し、front 側 (BOS+front_pad) と
/// back 側 (back_pad+EOS over `eos_max_frames`) を削る。
///
/// すべての frame→sample 変換は `as i64` 経由の truncation
/// (Python の `int()` と一致) で行う。`round` を使うとランタイム間で
/// 1 サンプルのズレが生じるため避ける。
///
/// 引数が不整合 (`durations.is_empty()`, `hop_size == 0`,
/// `durations.len() < 1 + front_pad + back_pad + 1` など) のときは入力を
/// そのまま返す。
pub fn trim_padding_by_durations(
    audio: &[i16],
    durations: &[f32],
    front_pad: usize,
    back_pad: usize,
    hop_size: u32,
    eos_max_frames: usize,
) -> Vec<i16> {
    match padding_trim_range(
        audio.len(),
        durations,
        front_pad,
        back_pad,
        hop_size,
        eos_max_frames,
    ) {
        Some((start, end)) => audio[start..end].to_vec(),
        None => audio.to_vec(),
    }
}

/// [`trim_padding_by_durations`] が残す区間 `start..end`。trim しない
/// (入力をそのまま返す) ときは `None`。`start` が音声の先頭から削る
/// サンプル数 ([`SynthesisResult::front_trim_samples`])。
fn padding_trim_range(
    total: usize,
    durations: &[f32],
    front_pad: usize,
    back_pad: usize,
    hop_size: u32,
    eos_max_frames: usize,
) -> Option<(usize, usize)> {
    if front_pad == 0 && back_pad == 0 {
        return None;
    }
    if durations.is_empty() || hop_size == 0 {
        return None;
    }
    let expected_len = 1 + front_pad + back_pad + 1; // BOS + pads + EOS
    if durations.len() < expected_len {
        return None;
    }

    let hop = hop_size as f32;

    // Front: BOS + front padding samples (truncated).
    let front_sum: f32 = durations[0..1 + front_pad].iter().sum();
    let front_samples = (front_sum * hop) as i64;

    // Back: back padding samples + EOS excess (over eos_max_frames).
    let back_pad_sum: f32 = if back_pad > 0 {
        let start = durations.len() - 1 - back_pad;
        durations[start..durations.len() - 1].iter().sum()
    } else {
        0.0
    };
    let back_pad_samples = (back_pad_sum * hop) as i64;

    let eos_frames = durations[durations.len() - 1];
    let eos_excess = (eos_frames - eos_max_frames as f32).max(0.0);
    let back_samples = back_pad_samples + (eos_excess * hop) as i64;

    let total = total as i64;
    let start = front_samples.max(0);
    let mut end = total - back_samples;
    if end < start {
        end = start;
    }
    if start >= total || end <= 0 || start >= end {
        return None;
    }
    Some((start as usize, end as usize))
}

/// Tier 1 workaround for Issue #499: trim the EOS region from the tail for
/// **every** inference path (long-text included).
///
/// `VitsModel.infer()` expands attention with `ceil(w)` but exposes the raw
/// float `w` as the `durations` output. The EOS frame(s) generated under
/// `ceil` carry decoder leakage that sounds like the final syllable was
/// repeated — clearly audible on fine-tuned models such as
/// `piper-plus-tsukuyomi-chan`. `trim_padding_by_durations` already drops
/// the EOS region only when Strategy A short-text padding was applied; this
/// helper applies the same drop to every other inference path so long-text
/// outputs do not retain the audible doubled tail.
///
/// Mirrors `piper_plus.voice._trim_eos_region` so all runtimes produce
/// byte-equal output for the same `(audio, durations[-1], hop_size,
/// eos_max_frames)` tuple. The sample-count conversion uses `as i64`
/// truncation to match Python's `int(...)` semantics — cross-runtime
/// contract (Issue #499).
///
/// 返り値は入力をそのまま返す: `audio.is_empty()`, `durations.is_empty()`,
/// `hop_size == 0`, `ceil(durations[-1]) <= eos_max_frames`, または
/// `trim_samples >= audio.len()` のとき。
pub fn trim_eos_region(
    audio: &[i16],
    durations: &[f32],
    hop_size: u32,
    eos_max_frames: usize,
) -> Vec<i16> {
    if hop_size == 0 || durations.is_empty() {
        return audio.to_vec();
    }
    let eos_frames = durations[durations.len() - 1];
    let eos_ceil = eos_frames.ceil() as i64;
    let eos_excess = (eos_ceil - eos_max_frames as i64).max(0);
    if eos_excess <= 0 {
        return audio.to_vec();
    }
    let trim_samples = eos_excess * hop_size as i64;
    let total = audio.len() as i64;
    if trim_samples >= total {
        return audio.to_vec();
    }
    audio[..(total - trim_samples) as usize].to_vec()
}

/// Strategy A (post-trim): RMS ベースで先頭・末尾の無音をトリムする。
///
/// 正本は Python `_trim_silence` (`src/python_run/piper_plus/voice.py`)。
/// 共通 fixture `tests/fixtures/short_text/rms_trim_cases.json` で照合する。
///
/// - `len <= TRIM_MIN_SAMPLES` なら入力をそのまま返す (sample_rate に依らない)。
/// - 0 から始まる重ならない `TRIM_WINDOW_SIZE` 窓を `len / TRIM_WINDOW_SIZE`
///   個とり、余りのサンプルは判定に使わない。
/// - 窓 RMS (`s / 32768.0` で正規化) が `TRIM_THRESHOLD_RMS` を**超える**窓を
///   有音とし、最初の有音窓の先頭から最後の有音窓の末尾までを残す。
/// - 有音窓が無ければ先頭 `TRIM_MIN_SAMPLES` を返す。
/// - 残す区間が `TRIM_MIN_SAMPLES` 未満なら、その区間の中心から
///   `TRIM_MIN_SAMPLES` に広げ、端に当たったら反対側へずらす。
pub fn trim_silence(audio: &[i16]) -> Vec<i16> {
    let len = audio.len();
    if len <= TRIM_MIN_SAMPLES {
        return audio.to_vec();
    }

    // 余りの部分窓は判定に使わない (Python は `n_windows * window` で切る)。
    let num_windows = len / TRIM_WINDOW_SIZE;
    if num_windows == 0 {
        return audio.to_vec();
    }

    let rms_of_window = |w: usize| -> f32 {
        let start = w * TRIM_WINDOW_SIZE;
        let sum_sq: f64 = audio[start..start + TRIM_WINDOW_SIZE]
            .iter()
            .map(|&s| {
                let f = s as f64 / 32768.0;
                f * f
            })
            .sum();
        (sum_sq / TRIM_WINDOW_SIZE as f64).sqrt() as f32
    };

    let mut first_above: Option<usize> = None;
    let mut last_above: Option<usize> = None;
    for w in 0..num_windows {
        if rms_of_window(w) > TRIM_THRESHOLD_RMS {
            if first_above.is_none() {
                first_above = Some(w);
            }
            last_above = Some(w);
        }
    }

    let (Some(first), Some(last)) = (first_above, last_above) else {
        // 全て無音 -- 先頭の最低サンプル数を保持
        return audio[..TRIM_MIN_SAMPLES].to_vec();
    };

    let mut start = first * TRIM_WINDOW_SIZE;
    let mut end = ((last + 1) * TRIM_WINDOW_SIZE).min(len);

    // 最低サンプル数を保証: 有音区間の中心から広げる (audio 全体の中心ではない)。
    if end - start < TRIM_MIN_SAMPLES {
        let center = (start + end) / 2;
        start = center.saturating_sub(TRIM_MIN_SAMPLES / 2);
        end = (start + TRIM_MIN_SAMPLES).min(len);
        start = end.saturating_sub(TRIM_MIN_SAMPLES);
    }

    audio[start..end].to_vec()
}

/// 推論直後の int16 音声に Strategy A の post-trim と EOS trim をかける。
///
/// - `was_padded` かつ `padded_durations` あり: `trim_padding_by_durations`
///   で padding 区間と EOS を精密に削る。
/// - `was_padded` かつ durations なし: `trim_silence` (RMS フォールバック)。
/// - padding なしで durations あり (Issue #499 Tier 1): 末尾の EOS 区間だけ
///   その場で切り詰める (`trim_eos_region` と同じ結果、コピーなし)。
/// - どちらもなし: そのまま返す。
///
/// `OnnxEngine::synthesize` から呼ぶ本番経路。モデル無しで fixture を
/// 通せるよう切り出してある (`tests/test_rms_trim_fixture.rs`)。
pub fn apply_post_trim(
    audio_i16_raw: Vec<i16>,
    padded_durations: Option<&[f32]>,
    was_padded: bool,
    front_pad: usize,
    back_pad: usize,
    hop_size: u32,
) -> Vec<i16> {
    apply_post_trim_with_front_trim(
        audio_i16_raw,
        padded_durations,
        was_padded,
        front_pad,
        back_pad,
        hop_size,
    )
    .0
}

/// [`apply_post_trim`] と同じ trim をかけ、trim 後の音声と、音声の**先頭から**
/// 削ったサンプル数 ([`SynthesisResult::front_trim_samples`]) を返す。
///
/// 先頭を削るのは Strategy A の durations による trim だけ (BOS + 前の pad)。
/// EOS の区間の trim は末尾だけなので 0。durations が無いときの RMS
/// フォールバックは timing を作らないので 0 とする
/// (`docs/spec/phoneme-timing-contract.toml` `[calculation.post_trim_offset]`)。
pub fn apply_post_trim_with_front_trim(
    audio_i16_raw: Vec<i16>,
    padded_durations: Option<&[f32]>,
    was_padded: bool,
    front_pad: usize,
    back_pad: usize,
    hop_size: u32,
) -> (Vec<i16>, usize) {
    if was_padded {
        if let Some(durs) = padded_durations {
            match padding_trim_range(
                audio_i16_raw.len(),
                durs,
                front_pad,
                back_pad,
                hop_size,
                TRIM_EOS_MAX_FRAMES,
            ) {
                Some((start, end)) => {
                    let mut buf = audio_i16_raw;
                    buf.truncate(end);
                    buf.drain(..start);
                    (buf, start)
                }
                None => (audio_i16_raw, 0),
            }
        } else {
            (trim_silence(&audio_i16_raw), 0)
        }
    } else if let Some(durs) = padded_durations {
        // Tier 1 workaround for Issue #499: even without short-text
        // padding, the EOS region carries decoder leakage that sounds
        // like the final syllable was repeated. Strategy A above
        // already handles this for padded inputs; this branch applies
        // the same EOS-region drop to long-text outputs.
        //
        // Implemented in-place (truncate, no allocation/copy) instead of
        // calling `trim_eos_region` — that helper has to return a fresh
        // `Vec<i16>` to mirror the Python signature for cross-runtime
        // byte-equality, but here we already own the buffer and just
        // want to drop the tail. Keeps the long-text path at O(1)
        // tail-trim rather than O(n) full-buffer copy.
        let mut buf = audio_i16_raw;
        if !durs.is_empty() && hop_size > 0 {
            let eos_ceil = durs[durs.len() - 1].ceil() as i64;
            let eos_excess = (eos_ceil - TRIM_EOS_MAX_FRAMES as i64).max(0);
            let trim = (eos_excess * hop_size as i64) as usize;
            if trim > 0 && trim < buf.len() {
                buf.truncate(buf.len() - trim);
            }
        }
        (buf, 0)
    } else {
        (audio_i16_raw, 0)
    }
}

/// 1 回の推論の出力 (float32 の音声と padding 後の ID 列に対する durations)
/// から [`SynthesisResult`] を作る: int16 へピーク正規化してから
/// [`apply_post_trim`] で Strategy A / EOS の post-trim をかける。
///
/// `OnnxEngine::synthesize` が ONNX session の実行の直後に呼ぶ本番経路。
/// モデル無しで共通 fixture を通せるよう切り出してある
/// (`tests/test_post_trim_timing_offset.rs`)。`phoneme_ids_fed` は実際に
/// 推論へ渡した ID 列 (padding 後) で、`padded_durations` と同じ長さ。
///
/// Public only so that the tests can run it with a fake model output; use
/// [`OnnxEngine::synthesize`].
#[doc(hidden)]
pub fn finish_inference(
    audio: &[f32],
    padded_durations: Option<Vec<f32>>,
    phoneme_ids_fed: Vec<i64>,
    was_padded: bool,
    front_pad: usize,
    back_pad: usize,
    hop_size: u32,
    sample_rate: u32,
    infer_seconds: f64,
) -> SynthesisResult {
    // float32 -> int16 ピーク正規化 (post-trim より前、#1084)
    let audio_i16_raw = audio_float_to_int16(audio);

    // --- Strategy A (post-trim): padding 由来の音声を除去 ---
    // durations が利用可能なら精密 trim、なければ RMS フォールバック。
    let raw_len = audio_i16_raw.len();
    let (audio_i16, front_trim_samples) = apply_post_trim_with_front_trim(
        audio_i16_raw,
        padded_durations.as_deref(),
        was_padded,
        front_pad,
        back_pad,
        hop_size,
    );
    if was_padded {
        tracing::debug!(
            "Short text trim: {} -> {} samples",
            raw_len,
            audio_i16.len()
        );
    }
    let audio_seconds = audio_i16.len() as f64 / f64::from(sample_rate);

    // durations は padding 後の長さのまま返す。以前は original 長へ
    // `truncate` していたが、padded layout は
    // `[BOS, front_pad.., body.., back_pad.., EOS]` なので**先頭から**
    // 切り詰めると body が front_pad 個ずれ、index 対応で音素名を
    // 引き当てると発話音素が pad の duration を受け取る (#656 / #689)。
    // 呼び出し側が index 対応できるよう、実際に推論へ渡した ID 列を
    // `phoneme_ids` として同じ長さで併せて返す。
    SynthesisResult {
        audio: audio_i16,
        sample_rate,
        infer_seconds,
        audio_seconds,
        durations: padded_durations,
        phoneme_ids: Some(phoneme_ids_fed),
        leading_silence_seconds: 0.0,
        front_trim_samples,
    }
}

/// Strategy B: 短テキスト向けの scales 調整値を計算する。
///
/// phoneme 長が MIN_PHONEME_IDS 未満の場合、ratio に基づいて
/// noise_scale と noise_w を低減する。
/// 戻り値: (adjusted_noise_scale, adjusted_noise_w)
pub fn adjust_scales_for_short_text(
    phoneme_len: usize,
    noise_scale: f32,
    noise_w: f32,
) -> (f32, f32) {
    if phoneme_len >= MIN_PHONEME_IDS {
        return (noise_scale, noise_w);
    }
    let ratio = (phoneme_len as f32 / MIN_PHONEME_IDS as f32).clamp(0.0, 1.0);
    let adjusted_noise_scale = noise_scale * ratio.max(0.5);
    let adjusted_noise_w = noise_w * ratio.max(0.4);
    (adjusted_noise_scale, adjusted_noise_w)
}

/// ONNX 推論エンジン
pub struct OnnxEngine {
    session: Session,
    capabilities: ModelCapabilities,
    sample_rate: u32,
    /// VITS hop length (samples per acoustic frame), used by the
    /// durations-based Strategy A post-trim (#356).
    hop_size: u32,
    /// config.json の `inference` 節 ([`OnnxEngine::resolve_scales`] が使う)。
    inference: Option<InferenceConfig>,
    /// config.json の `num_speakers` (呼び出し側の speaker_id の上限、
    /// [`crate::config::check_speaker_id`])。
    num_speakers: usize,
    /// Number of ONNX session runs since load (warmup included). Shared so a
    /// caller can read it while a `SentenceStream` holds `&mut PiperVoice`.
    session_runs: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The conditioning values fed by the last synthesis (tests).
    last_feed: Option<ConditioningFeed>,
    /// Why the last synthesis has no durations although the graph declares
    /// them (`piper-plus: durations: wrong-dtype (...)`), if it has none.
    last_durations_warning: Option<String>,
}

/// The second axis of the session's `speaker_embedding` input.
pub(crate) fn speaker_embedding_axis(session: &Session) -> SpeakerEmbeddingAxis {
    session
        .inputs()
        .iter()
        .find(|i| i.name() == "speaker_embedding")
        .map_or(SpeakerEmbeddingAxis::Absent, |input| {
            SpeakerEmbeddingAxis::from_declared_dim(match input.dtype() {
                ort::value::ValueType::Tensor { shape, .. } => shape.get(1).copied(),
                _ => None,
            })
        })
}

/// Check a caller's `speaker_embedding` against the resolved width, or
/// build the zero embedding (mask = 0) when the caller gave none. `dim` is
/// the width resolved at load (`0` = not resolved).
pub(crate) fn speaker_embedding_values(
    supplied: Option<&[f32]>,
    dim: usize,
) -> Result<Vec<f32>, PiperError> {
    if dim == 0 {
        return Err(PiperError::Inference(format!(
            "{}dim-unknown (the speaker_embedding width was not resolved at load)",
            crate::config::SPEAKER_EMBEDDING_ERROR_PREFIX
        )));
    }
    match supplied {
        Some(emb) if emb.len() != dim => Err(PiperError::InvalidArgument {
            reason: format!(
                "{SPEAKER_EMBEDDING_WRONG_DIM_PREFIX} (got {} values, the model expects {dim})",
                emb.len()
            ),
        }),
        Some(emb) => Ok(emb.to_vec()),
        None => Ok(vec![0.0_f32; dim]),
    }
}

impl OnnxEngine {
    /// ONNX モデルを読み込んでエンジンを初期化する。
    ///
    /// `device` は `"cpu"`, `"auto"`, `"cuda"`, `"cuda:0"`, `"coreml"`, `"directml"`, `"tensorrt"` のいずれか。
    /// `"auto"` 指定時は CUDA を試行し、失敗すれば CPU にフォールバックする。
    pub fn load(model_path: &Path, config: &VoiceConfig, device: &str) -> Result<Self, PiperError> {
        // `docs/spec/inference-input-contract.toml` [model_file]: no file is
        // `piper-plus: model: missing`, a file onnxruntime cannot load
        // `piper-plus: model: invalid-onnx` ([`MODEL_INVALID_ONNX_PREFIX`]).
        if let Err(e) = std::fs::metadata(model_path)
            && e.kind() == std::io::ErrorKind::NotFound
        {
            return Err(PiperError::ModelLoad(format!(
                "piper-plus: model: missing ({}: {e})",
                model_path.display()
            )));
        }
        // デバイス文字列をパースして GPU プロバイダを設定
        // "auto" は parse_device_string 内でフォールバックするが、
        // 明示的なデバイス指定 (e.g. "cuda:0") が不正な場合はエラーを返す。
        let device_type = crate::gpu::parse_device_string(device)
            .map_err(|e| PiperError::ModelLoad(format!("invalid device '{}': {}", device, e)))?;

        // COLD-M1: VITS は小モデルのためスレッド数上限を設ける。
        // 過剰なスレッド生成はオーバーヘッドになる。
        // 論理コア数 / 2 で HT 分を除外し物理コア近似 (Python/C# と同一ロジック)。
        let num_intra_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1))
            .unwrap_or(1)
            .min(MAX_INTRA_THREADS);

        // COLD-M5 + F1/D5: 最適化済みモデルキャッシュ
        // キャッシュパスにデバイス名を含める (D5: CPU/CUDA 混用防止)。
        // センチネルファイル (.ok) で書き込み完了を保証 (F1: 中断耐性)。
        // コロンを除去: "cuda:0" → "cuda0" (C#/Python と統一)
        let device_label = cache_device_label(&device_type);
        let optimized_path =
            model_path.with_extension(format!("{device_label}.{OPTIMIZED_CACHE_EXTENSION}"));
        let sentinel_path =
            model_path.with_extension(format!("{device_label}.{CACHE_SENTINEL_EXTENSION}"));

        // キャッシュ有効: .opt.onnx と .ok の両方が存在する場合のみ
        let cache_hit = optimized_path.exists() && sentinel_path.exists();

        // .ok の無い .opt.onnx は消さない。別の writer が temp を rename した
        // 直後で .ok をまだ書いていないだけの可能性があり、ここで消すと .ok だけ
        // が残る。reader は両方そろったときしか使わず、writer は rename (上書き)
        // で公開するので、残っていても次の公開で置き換わる。
        // 規約: docs/spec/ort-session-contract.toml [cache.concurrency]。

        // キャッシュヒット時のロード試行。失敗しても共有キャッシュは消さない
        // (別の writer が公開したばかりのものかもしれない)。元モデルから作り
        // 直し、公開時に「両方ある」状態でも上書きする。
        let mut replace_published = false;
        if cache_hit {
            tracing::info!("Loading pre-optimized model from {:?}", optimized_path);
            match Self::build_session(&optimized_path, num_intra_threads, &device_type, true, None)
            {
                Ok((session, actual_device, _)) => {
                    tracing::info!("Using device: {}", actual_device);
                    return Self::finish_load(session, config);
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to load cached model {:?}, rebuilding: {}",
                        optimized_path,
                        e
                    );
                    replace_published = true;
                }
            }
        }

        // 通常パス: 元モデルをロードし、最適化結果をキャッシュに保存。
        //
        // ORT には optimized_path ではなく writer 固有の TEMP を渡す。同じ
        // モデルに対して並行に 2 セッションを作ると、両方が同じファイルへの
        // 書き込みを ORT に要求することになり、Windows では 2 つ目の open が
        // 拒否されてコンストラクタが throw する (issue #686)。sentinel は
        // ファイルの「後」に書かれるので、生成中のファイルを守れない。
        // 規約: docs/spec/ort-session-contract.toml [cache.concurrency]。
        let temp_optimized_path = Self::build_temp_cache_path(&optimized_path);
        let (session, actual_device, cache_save_enabled) = Self::build_session(
            model_path,
            num_intra_threads,
            &device_type,
            false,
            Some(&temp_optimized_path),
        )?;

        tracing::info!("Using device: {}", actual_device);

        if cache_save_enabled && temp_optimized_path.exists() {
            Self::publish_cache(
                &temp_optimized_path,
                &optimized_path,
                &sentinel_path,
                replace_published,
            );
        }

        Self::finish_load(session, config)
    }

    /// writer 固有の temp を共有キャッシュとして公開する。公開したら true。
    ///
    /// 「公開済みなので公開しない (temp を捨てる)」と判断するのは
    /// `.opt.onnx` と `.ok` の**両方**があるときだけ。`.ok` だけ・`.opt.onnx`
    /// だけ・どちらも無い状態は rename (上書き) してから `.ok` を書く。`.ok`
    /// だけを見て公開をやめると、`.ok` だけが残った状態から二度と直らない。
    /// `replace_published` が true (公開済みキャッシュの読み込みに失敗した)
    /// なら、両方あっても上書きする。
    ///
    /// 同一ディレクトリ内の rename は POSIX でも Windows でも atomic なので、
    /// 並行する reader は「古い完全なファイル」か「新しい完全なファイル」の
    /// どちらかを見る。途中状態は見えない。
    // `&temp_optimized_path` などの借用は不要だが、
    // scripts/check_ort_cache_concurrency.py が rename と sentinel 書き込みを
    // この字面で探すので残す。
    #[allow(clippy::needless_borrows_for_generic_args)]
    fn publish_cache(
        temp_optimized_path: &Path,
        optimized_path: &Path,
        sentinel_path: &Path,
        replace_published: bool,
    ) -> bool {
        if !replace_published && optimized_path.exists() && sentinel_path.exists() {
            tracing::info!(
                "Optimized model cache {:?} is already published (discarding temp)",
                optimized_path
            );
            let _ = std::fs::remove_file(temp_optimized_path);
            return false;
        }
        match std::fs::rename(&temp_optimized_path, &optimized_path) {
            Ok(()) => {
                // scripts/check_ort_cache_concurrency.py は sentinel の書き込みを
                // この文字列で探すので `b"ok"` のまま書く。値は
                // CACHE_SENTINEL_CONTENT と同じ (契約テストで確かめる)。
                if let Err(e) = std::fs::write(&sentinel_path, b"ok") {
                    tracing::warn!("Failed to write sentinel {:?}: {}", sentinel_path, e);
                } else {
                    tracing::info!("Cache sentinel written: {:?}", sentinel_path);
                }
                true
            }
            Err(e) => {
                // race に負けるのはエラーではない: 別の writer が既に
                // 同等に妥当なキャッシュを作った、あるいは宛先を open
                // しているだけ (Windows は replace を拒否する)。手元の
                // session は元モデルから構築済みでどちらでも正しい。
                tracing::warn!(
                    "Could not publish optimized model cache {:?}: {} (continuing)",
                    optimized_path,
                    e
                );
                let _ = std::fs::remove_file(temp_optimized_path);
                false
            }
        }
    }

    /// writer 固有の temp キャッシュパスを作る。
    ///
    /// 一意性は 2 つの要素で担保する:
    ///   - pid       : プロセス間で重複しない
    ///   - カウンタ  : プロセス内で重複しない
    ///
    /// 時刻だけでは足りない。`SystemTime::now().subsec_nanos()` を使った初版は
    /// 同一プロセス内の連続 2 呼び出しで**同じ値**を返し
    /// (実測: `...58694.1d578d08.tmp` が 2 回)、直そうとしているレースを
    /// プロセス内に移すだけだった。単調カウンタならその窓が存在しない。
    ///
    /// crash で orphan が残り得るが、名前が一意なので誰も読まない。他の writer
    /// の temp を掃除しないのは意図的 — 古く見える .tmp が遅いプロセスの進行中
    /// の書き込みである可能性がある
    /// (規約: [cache.concurrency] orphan_temp_policy)。
    fn build_temp_cache_path(optimized_path: &std::path::Path) -> std::path::PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut s = optimized_path.as_os_str().to_owned();
        s.push(format!(".{}.{:08x}.tmp", std::process::id(), seq));
        std::path::PathBuf::from(s)
    }

    /// SessionBuilder を構築し、モデルファイルからセッションをコミットする。
    ///
    /// `cached` が `true` の場合は最適化をスキップし、`false` の場合は
    /// `cache_save_path` に最適化結果を保存する。
    /// 戻り値の bool は保存が実際に有効になった場合のみ true。
    /// プローブに失敗したパスの既存ファイルをキャッシュとして公開しない。
    fn build_session(
        model_path: &Path,
        num_intra_threads: usize,
        device_type: &crate::gpu::DeviceType,
        cached: bool,
        cache_save_path: Option<&std::path::Path>,
    ) -> Result<(Session, crate::gpu::DeviceType, bool), PiperError> {
        let mut cache_save_enabled = false;
        let mut builder = crate::ort_env::session_builder()?
            .with_intra_threads(num_intra_threads)
            .map_err(|e| PiperError::ModelLoad(format!("intra_threads: {e}")))?
            .with_inter_threads(INTER_OP_THREADS)
            .map_err(|e| PiperError::ModelLoad(format!("inter_threads: {e}")))?
            // Sequential 実行モード: C#/C++/Python と統一。VITS は分岐が少なく並列化のメリットが薄い。
            .with_parallel_execution(PARALLEL_EXECUTION)
            .map_err(|e| PiperError::ModelLoad(format!("execution_mode: {e}")))?
            // メモリパターン有効化: 推論パターンを記憶してアロケーションを最適化
            .with_memory_pattern(ENABLE_MEMORY_PATTERN)
            .map_err(|e| PiperError::ModelLoad(format!("memory_pattern: {e}")))?
            // 動的ブロックサイズ: intra-op スレッドの作業分割を細粒度化しレイテンシ分散を低減
            .with_dynamic_block_base(DYNAMIC_BLOCK_BASE)
            .map_err(|e| PiperError::ModelLoad(format!("dynamic_block_base: {e}")))?;

        if cached {
            // 最適化済みモデルを直接ロード: 再最適化をスキップ
            builder = builder
                .with_optimization_level(GraphOptimizationLevel::Disable)
                .map_err(|e| PiperError::ModelLoad(format!("optimization_level: {e}")))?;
        } else if let Some(save_path) = cache_save_path {
            // 初回: 最適化を実行し、結果を .opt.onnx に保存
            // ORT はパス設定時ではなく commit_from_file 時に保存するため、
            // writer 固有のパスへ実際に書き込めるか先に確認する。
            let writable = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(save_path)
                .and_then(|probe| {
                    drop(probe);
                    std::fs::remove_file(save_path)
                });
            match writable {
                Ok(()) => match builder.with_optimized_model_path(save_path) {
                    Ok(b) => {
                        builder = b;
                        cache_save_enabled = true;
                        tracing::info!("ORT will save optimized model to {:?}", save_path);
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        builder = e.recover();
                        tracing::warn!(
                            "Could not set optimized model path {:?}: {} (continuing without cache)",
                            save_path,
                            msg
                        );
                    }
                },
                Err(e) => {
                    tracing::warn!(
                        "Could not write optimized model path {:?}: {} (continuing without cache)",
                        save_path,
                        e
                    );
                }
            }
        }

        let (mut builder, actual_device) =
            crate::gpu::configure_session_builder(builder, device_type)
                .map_err(|e| PiperError::ModelLoad(format!("device config: {e}")))?;

        // `docs/spec/inference-input-contract.toml` [model_file]: a file
        // onnxruntime cannot load is `piper-plus: model: invalid-onnx`.
        let session = builder.commit_from_file(model_path).map_err(|e| {
            PiperError::ModelLoad(format!(
                "{MODEL_INVALID_ONNX_PREFIX}({}: {e})",
                model_path.display()
            ))
        })?;

        Ok((session, actual_device, cache_save_enabled))
    }

    /// セッションからモデル能力を検出し、`OnnxEngine` を構築する。
    fn finish_load(session: Session, config: &VoiceConfig) -> Result<Self, PiperError> {
        // モデルの入出力ノード名から能力を自動検出
        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();

        let has_input = |name: &str| input_names.iter().any(|n| n == name);
        let has_output = |name: &str| output_names.iter().any(|n| n == name);

        // Resolve the speaker_embedding width now, so a bad config or a
        // dynamic axis without `speaker_embedding_dim` fails the load
        // instead of the first synthesis (Issue #1082; no 192 / 256 guess).
        let speaker_embedding_dim = crate::config::resolve_speaker_embedding_dim(
            speaker_embedding_axis(&session),
            config.speaker_embedding_dim.as_ref(),
        )?
        .unwrap_or(0);

        let capabilities = ModelCapabilities {
            has_sid: has_input("sid"),
            has_spk_emb: has_input("speaker_embedding"),
            has_lid: has_input("lid"),
            has_prosody: has_input("prosody_features"),
            has_duration_output: has_output("durations"),
            has_speaker_embedding: has_input("speaker_embedding"),
            has_speaker_embedding_mask: has_input("speaker_embedding_mask"),
            speaker_embedding_dim,
        };

        tracing::info!(
            "Model loaded: inputs={:?}, outputs={:?}",
            input_names,
            output_names,
        );
        tracing::info!(
            "Capabilities: sid={}, spk_emb={}, lid={}, prosody={}, durations={}",
            capabilities.has_sid,
            capabilities.has_spk_emb,
            capabilities.has_lid,
            capabilities.has_prosody,
            capabilities.has_duration_output,
        );

        // 正でない hop_size は contract 既定の 256 にフォールバック
        // (config.json は deserializer が解決済み、コードで組んだ 0 もここで戻す)。
        let hop_size = config.audio.resolved_hop_size();

        Ok(Self {
            session,
            capabilities,
            sample_rate: config.audio.sample_rate,
            hop_size,
            inference: config.inference.clone(),
            num_speakers: config.num_speakers,
            session_runs: std::sync::Arc::default(),
            last_feed: None,
            last_durations_warning: None,
        })
    }

    /// ONNX セッションを実行した回数を数えるカウンタ (warmup を含む)。
    ///
    /// テスト用 (Issue #1089): ストリーミング合成が 1 文につき 1 回だけ推論し、
    /// 最初のチャンクの時点で 1 回しか推論していないことを確かめるために使う。
    /// `Arc` を返すので、`PiperVoice::synthesize_stream` がボイスを借りている
    /// 間も読める。
    #[doc(hidden)]
    pub fn session_run_counter(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        std::sync::Arc::clone(&self.session_runs)
    }

    /// The `sid` / `lid` / `speaker_embedding` / `speaker_embedding_mask`
    /// values the last synthesis (or warmup run) fed to the session.
    ///
    /// For tests (`docs/spec/onnx-io-signature.toml` `[runtime_feed]`): the
    /// tensors given to ONNX Runtime are made from this value.
    #[doc(hidden)]
    pub fn last_conditioning_feed(&self) -> Option<&ConditioningFeed> {
        self.last_feed.as_ref()
    }

    /// Why the last synthesis returned no durations although the graph
    /// declares a `durations` output: the warning that starts with
    /// [`DURATIONS_DTYPE_WARNING_PREFIX`] (also logged under
    /// [`DURATIONS_WARNING_TARGET`]). `None` when the last synthesis had
    /// float32 durations or the graph has none
    /// (`ModelCapabilities::has_duration_output`).
    pub fn last_durations_warning(&self) -> Option<&str> {
        self.last_durations_warning.as_deref()
    }

    /// モデルの能力情報を返す
    pub fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    /// サンプルレートを返す
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// 推論に渡す scales を決める (Issue #1071)。
    ///
    /// 呼び出し側が明示した値 (`Some`) > 読み込んだ config.json の `inference`
    /// 節 (`noise_w` が無ければ旧キー `noise_scale_w`) > 既定値 0.4 / 1.0 / 0.5
    /// ([`crate::config::resolve_scales`])。結果は
    /// [`SynthesisRequest::with_scales`] でリクエストに入れる。
    pub fn resolve_scales(
        &self,
        noise_scale: Option<f32>,
        length_scale: Option<f32>,
        noise_w: Option<f32>,
    ) -> Scales {
        crate::config::resolve_scales(self.inference.as_ref(), noise_scale, length_scale, noise_w)
    }

    /// ONNX 推論を実行して音声を生成する。
    ///
    /// ONNX 入力テンソル順序:
    /// 1. `input` (phoneme_ids): int64 \[1, phoneme_length\]
    /// 2. `input_lengths`: int64 \[1\]
    /// 3. `scales`: float32 \[3\] = \[noise_scale, length_scale, noise_w\]
    /// 4. `speaker_embedding` (宣言時): float32 \[1, embedding_dim\] -- 呼び出し側の
    ///    埋め込み、無ければ読み込み時に決めた幅の 0 (グラフの静的な幅、
    ///    symbolic なら config.json の `speaker_embedding_dim`)
    /// 5. `speaker_embedding_mask` (宣言時のみ): int64 \[1, 1\] -- 埋め込みありで 1、0 埋めで 0
    /// 6. `sid` (宣言時は常に、埋め込みを渡すときも): int64 \[1\] -- speaker id、無ければ 0
    /// 7. `lid` (宣言時は常に): int64 \[1\] -- language id、無ければ 0
    /// 8. `prosody_features` (宣言時): int64 \[1, phoneme_length, 3\]
    ///
    /// 規則: `docs/spec/onnx-io-signature.toml` `[runtime_feed]`。
    ///
    /// ONNX 出力 (名前で読む):
    /// - `output`: float32 \[1, 1, audio_samples\]。無ければ
    ///   [`OUTPUT_MISSING_ERROR_PREFIX`]、float32 でなければ
    ///   [`OUTPUT_DTYPE_ERROR_PREFIX`] で始まる `PiperError::Inference`
    /// - `durations` (オプション): float32 \[1, phoneme_length\]。float32 で
    ///   なければ [`DURATIONS_DTYPE_WARNING_PREFIX`] の警告を出し、無いもの
    ///   として扱う (timing なし、durations による trim なし)
    ///
    /// 呼び出し側の埋め込みの幅が読み込み時に決めた幅と違えば、
    /// 推論前に [`SPEAKER_EMBEDDING_WRONG_DIM_PREFIX`] で始まる
    /// `PiperError::InvalidArgument` を返す。
    ///
    /// scale が契約の範囲外 (`crate::scales`) なら推論前に
    /// `PiperError::InvalidArgument` (`piper-plus: scales: <code>`) を返す。
    pub fn synthesize(
        &mut self,
        request: &SynthesisRequest,
    ) -> Result<SynthesisResult, PiperError> {
        crate::scales::validate_scales(request.noise_scale, request.length_scale, request.noise_w)?;
        self.synthesize_inner(request)
    }

    /// [`Self::synthesize`] から scale の範囲検査を除いたもの。
    ///
    /// 呼び出し側の値を入り口で検査済みの経路 (`PiperVoice`) が使う。そこでは
    /// SSML `<prosody rate>` を掛けた後の `length_scale` が届くので、範囲の
    /// 外に出ていても拒まない (#1084: 内部で作った値は検査しない)。
    pub(crate) fn synthesize_inner(
        &mut self,
        request: &SynthesisRequest,
    ) -> Result<SynthesisResult, PiperError> {
        self.last_durations_warning = None;
        // 入力組み合わせ検証 (speaker_id と speaker_embedding は両方可)。
        request.validate()?;

        // `docs/spec/inference-input-contract.toml` [speaker_id]: a negative
        // id, or one >= num_speakers when the config has more than one, is
        // refused before the session runs (also on a graph without sid).
        if let Some(id) = request.speaker_id {
            crate::config::check_speaker_id(id, self.num_speakers)?;
        }

        let original_len = request.phoneme_ids.len();
        if original_len == 0 {
            return Err(PiperError::Inference("empty phoneme_ids".to_string()));
        }

        // --- Strategy A: Silence Padding ---
        // 短い phoneme 列を pause トークンで MIN_PHONEME_IDS まで延長する。
        let (phoneme_ids, prosody_features, was_padded, front_pad, back_pad) =
            pad_short_phonemes(&request.phoneme_ids, request.prosody_features.as_ref());
        let phoneme_len = phoneme_ids.len();
        // Keep a copy before the ids are moved into the inference inputs: the
        // caller needs them to line up phoneme names with `durations`
        // index-for-index (#656).
        let ids_used = phoneme_ids.clone();

        if was_padded {
            tracing::debug!(
                "Short text padding: {} -> {} phonemes",
                original_len,
                phoneme_len
            );
        }

        // --- Strategy B: Dynamic Scales Adjustment ---
        // 短い入力に対して noise_scale / noise_w を低減する。
        // original_len を使用して ratio を計算 (padding 前の実際の長さ基準)。
        let (noise_scale, noise_w) =
            adjust_scales_for_short_text(original_len, request.noise_scale, request.noise_w);

        if original_len < MIN_PHONEME_IDS {
            tracing::debug!(
                "Short text scales: noise_scale {:.3} -> {:.3}, noise_w {:.3} -> {:.3}",
                request.noise_scale,
                noise_scale,
                request.noise_w,
                noise_w,
            );
        }

        // --- 入力テンソル構築 ---
        // 条件付き入力があるため動的に ValueMap を構築する。
        // テンソルは run() 完了まで生存する必要があるため、ここで全て確保する。

        // 1. input: int64 [1, phoneme_len]
        let input_tensor =
            Tensor::from_array(([1_usize, phoneme_len], phoneme_ids.into_boxed_slice()))
                .map_err(|e| PiperError::Inference(format!("input tensor: {e}")))?;

        // 2. input_lengths: int64 [1]
        let lengths_tensor =
            Tensor::from_array(([1_usize], vec![phoneme_len as i64].into_boxed_slice()))
                .map_err(|e| PiperError::Inference(format!("input_lengths tensor: {e}")))?;

        // 3. scales: float32 [3]
        let scales_tensor = Tensor::from_array((
            [3_usize],
            vec![noise_scale, request.length_scale, noise_w].into_boxed_slice(),
        ))
        .map_err(|e| PiperError::Inference(format!("scales tensor: {e}")))?;

        // 4-7. sid / lid / speaker_embedding / speaker_embedding_mask
        //      (`docs/spec/onnx-io-signature.toml` [runtime_feed]): each only
        //      when the graph declares it. sid / lid whenever declared (id or
        //      0); the caller's embedding or zeros of the width resolved at
        //      load; the mask 1 with an embedding, 0 for the zero fallback
        //      (`src/python/piper_train/vits/models.py`: mask 0 falls back to
        //      emb_g(sid)). An embedding of another width is refused here,
        //      before the session runs (`piper-plus: speaker_embedding: wrong-dim`).
        let feed = ConditioningFeed::build(
            &self.capabilities.conditioning_inputs(),
            request.speaker_id,
            request.language_id,
            request.speaker_embedding.as_deref(),
        )?;
        let conditioning_tensors = feed.tensors()?;
        feed.log();
        self.last_feed = Some(feed);

        // 7. prosody_features: int64 [1, phoneme_len, 3] (条件付き)
        //    Strategy A で延長済みの prosody_features を使用する。
        let prosody_tensor = if self.capabilities.has_prosody {
            let flat: Vec<i64> = if let Some(ref features) = prosody_features {
                features
                    .iter()
                    .flat_map(|f| [f[0] as i64, f[1] as i64, f[2] as i64])
                    .collect()
            } else {
                // prosody ノードは存在するがリクエストに特徴量がない場合はゼロ埋め
                vec![0i64; phoneme_len * 3]
            };
            let pf_len = flat.len() / 3;
            Some(
                Tensor::from_array(([1_usize, pf_len, 3], flat.into_boxed_slice()))
                    .map_err(|e| PiperError::Inference(format!("prosody tensor: {e}")))?,
            )
        } else {
            None
        };

        // ValueMap を構築
        let mut inputs: Vec<(Cow<str>, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(8);

        inputs.push(("input".into(), (&input_tensor).into()));
        inputs.push(("input_lengths".into(), (&lengths_tensor).into()));
        inputs.push(("scales".into(), (&scales_tensor).into()));

        for (name, t) in &conditioning_tensors {
            inputs.push(((*name).into(), t.into()));
        }
        if let Some(ref t) = prosody_tensor {
            inputs.push(("prosody_features".into(), t.into()));
        }

        // --- 推論実行 ---
        let start = Instant::now();

        self.session_runs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let outputs = self.session.run(inputs).map_err(|e| {
            PiperError::Inference(format!(
                "{RUN_FAILED_ERROR_PREFIX} ({})",
                e.to_string().replace(['\r', '\n'], " ")
            ))
        })?;

        let infer_seconds = start.elapsed().as_secs_f64();

        // --- 出力テンソル処理 ---
        // output: float32 [1, 1, audio_samples] (legacy upstream: [1, 1, 1, T])。
        // 名前で読み、float32 でなければ `piper-plus: output: wrong-dtype`。
        let audio_slice = extract_audio_output(&outputs)?;

        // --- duration テンソル抽出 (post-trim より前) ---
        // padded sequence の durations を保持して `trim_padding_by_durations`
        // から正確に padding 範囲を切り出すために必要。
        // durations は名前で読む。float32 でなければ警告して無いものとして扱う
        // (`piper-plus: durations: wrong-dtype`、timing も durations による trim もしない)。
        let padded_durations: Option<Vec<f32>> = if self.capabilities.has_duration_output {
            let (durations, warning) = extract_durations_output(&outputs);
            if let Some(ref warning) = warning {
                tracing::warn!(
                    target: DURATIONS_WARNING_TARGET,
                    "{warning}; phoneme timing and duration-based trimming are skipped"
                );
            }
            self.last_durations_warning = warning;
            durations
        } else {
            None
        };

        Ok(finish_inference(
            audio_slice,
            padded_durations,
            ids_used,
            was_padded,
            front_pad,
            back_pad,
            self.hop_size,
            self.sample_rate,
            infer_seconds,
        ))
    }

    /// ORT グラフ最適化キャッシュを温める。
    /// 本番入力と同程度の形状でダミー推論を `runs` 回実行する。
    pub fn warmup(&mut self, runs: usize) -> Result<(), PiperError> {
        let mut dummy_ids = vec![WARMUP_DUMMY_PHONEME; WARMUP_PHONEME_LENGTH];
        dummy_ids[0] = WARMUP_BOS_TOKEN;
        dummy_ids[WARMUP_PHONEME_LENGTH - 1] = WARMUP_EOS_TOKEN;
        let dummy_request = SynthesisRequest {
            phoneme_ids: dummy_ids,
            noise_scale: WARMUP_NOISE_SCALE,
            length_scale: WARMUP_LENGTH_SCALE,
            noise_w: WARMUP_NOISE_W,
            ..SynthesisRequest::default()
        };
        for i in 0..runs {
            let start = std::time::Instant::now();
            let _ = self.synthesize(&dummy_request)?;
            tracing::debug!("warmup run {}/{}: {:?}", i + 1, runs, start.elapsed());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    // -----------------------------------------------------------------------
    // speaker_embedding の 0 埋め幅 (onnx-io-signature.toml [runtime_feed])
    // -----------------------------------------------------------------------

    #[test]
    fn speaker_embedding_axis_from_declared_dim() {
        assert_eq!(
            SpeakerEmbeddingAxis::from_declared_dim(Some(192)),
            SpeakerEmbeddingAxis::Static(192)
        );
        assert_eq!(
            SpeakerEmbeddingAxis::from_declared_dim(Some(256)),
            SpeakerEmbeddingAxis::Static(256)
        );
        // ORT reports a symbolic axis as -1; 0 / no axis are dynamic too.
        for dim in [Some(-1), Some(0), None] {
            assert_eq!(
                SpeakerEmbeddingAxis::from_declared_dim(dim),
                SpeakerEmbeddingAxis::Dynamic
            );
        }
    }

    #[test]
    fn speaker_embedding_values_use_the_resolved_width() {
        assert_eq!(speaker_embedding_values(None, 100).unwrap(), vec![0.0; 100]);
        assert_eq!(
            speaker_embedding_values(Some(&[0.5; 100]), 100).unwrap(),
            vec![0.5; 100]
        );
        match speaker_embedding_values(Some(&[0.5; 192]), 100) {
            Err(PiperError::InvalidArgument { reason }) => {
                assert!(
                    reason.starts_with(SPEAKER_EMBEDDING_WRONG_DIM_PREFIX),
                    "{reason}"
                );
                assert!(reason.contains("got 192 values"), "{reason}");
            }
            other => panic!("expected wrong-dim, got {other:?}"),
        }
        // 0 = not resolved: never fall back to 192.
        match speaker_embedding_values(None, 0) {
            Err(PiperError::Inference(message)) => assert!(
                message.starts_with("piper-plus: speaker_embedding: dim-unknown"),
                "{message}"
            ),
            other => panic!("expected dim-unknown, got {other:?}"),
        }
    }

    #[test]
    fn conditioning_feed_uses_the_resolved_width() {
        let inputs = ConditioningInputs {
            has_sid: false,
            has_lid: false,
            has_speaker_embedding: true,
            has_speaker_embedding_mask: false,
            speaker_embedding_width: 100,
        };
        let feed = ConditioningFeed::build(&inputs, None, None, None).unwrap();
        let emb = feed.speaker_embedding.expect("speaker_embedding fed");
        assert_eq!(emb.shape, vec![1, 100]);
        assert_eq!(emb.values, vec![0.0; 100]);
    }

    #[test]
    fn zero_shot_means_embedding_without_mask() {
        let caps = |emb, mask| ModelCapabilities {
            has_sid: false,
            has_spk_emb: emb,
            has_lid: true,
            has_prosody: true,
            has_duration_output: true,
            has_speaker_embedding: emb,
            has_speaker_embedding_mask: mask,
            speaker_embedding_dim: 192,
        };
        assert!(caps(true, false).is_zero_shot());
        assert!(!caps(true, true).is_zero_shot());
        assert!(!caps(false, false).is_zero_shot());
    }

    // -----------------------------------------------------------------------
    // COLD-M1: スレッド設定テスト
    // -----------------------------------------------------------------------

    /// Selects the lower of the two values, mirroring the engine's
    /// `available_parallelism().min(MAX_INTRA_THREADS)` clamp. Kept private
    /// so the boundary tests below exercise the helper rather than
    /// `usize::min` directly.
    ///
    /// 旧 `test_intra_threads_capped_at_max` は
    /// `assert!(num_intra_threads >= 1) && <= MAX_INTRA_THREADS)` を
    /// 試していたが、`available.min(MAX_INTRA_THREADS)` が型システム上常に
    /// この範囲に収まるためタウトロジーだった (3 兄弟テスト
    /// `test_thread_count_low_cpu` / `_high_cpu` / `_at_boundary` が
    /// 同じ実装を網羅的に exercise しているので削除)。
    fn select_intra_threads(host_cpus: usize) -> usize {
        host_cpus.min(MAX_INTRA_THREADS)
    }

    #[test]
    fn test_thread_count_low_cpu() {
        // 2-core host: must use both cores (no artificial floor above 1).
        assert_eq!(select_intra_threads(2), 2);
        // 1-core host: must still produce 1 (not 0).
        assert_eq!(select_intra_threads(1), 1);
    }

    #[test]
    fn test_thread_count_high_cpu() {
        // Above MAX, the clamp must kick in for any host CPU count, not just
        // the single 32 we previously checked.
        for cpus in [MAX_INTRA_THREADS + 1, 16, 32, 64, 128] {
            assert_eq!(
                select_intra_threads(cpus),
                MAX_INTRA_THREADS,
                "host_cpus={cpus} must clamp to MAX_INTRA_THREADS={MAX_INTRA_THREADS}"
            );
        }
    }

    #[test]
    fn test_thread_count_at_boundary() {
        // Boundary: host CPUs == MAX_INTRA_THREADS must use exactly MAX
        // (regression guard for off-by-one drift between `<` and `<=`).
        assert_eq!(
            select_intra_threads(MAX_INTRA_THREADS),
            MAX_INTRA_THREADS,
            "boundary: cpus == MAX must yield MAX"
        );
        assert_eq!(
            select_intra_threads(MAX_INTRA_THREADS - 1),
            MAX_INTRA_THREADS - 1,
            "boundary: cpus == MAX-1 must yield MAX-1"
        );
    }

    #[test]
    fn test_synthesis_request_default() {
        let req = SynthesisRequest::default();
        assert!(req.phoneme_ids.is_empty());
        assert!(req.prosody_features.is_none());
        assert!(req.speaker_id.is_none());
        assert!(req.language_id.is_none());
        assert!((req.noise_scale - 0.4).abs() < 1e-6);
        assert!((req.length_scale - 1.0).abs() < 1e-6);
        assert!((req.noise_w - 0.5).abs() < 1e-6);
    }

    // -----------------------------------------------------------------------
    // SynthesisRequest::validate() — speaker_id と speaker_embedding は両方可
    // -----------------------------------------------------------------------

    #[test]
    fn test_validate_speaker_id_only_ok() {
        let req = SynthesisRequest {
            speaker_id: Some(3),
            speaker_embedding: None,
            ..SynthesisRequest::default()
        };
        assert!(req.validate().is_ok());
    }

    #[test]
    fn test_validate_speaker_embedding_only_ok() {
        let req = SynthesisRequest {
            speaker_id: None,
            speaker_embedding: Some(vec![0.1f32; 256]),
            ..SynthesisRequest::default()
        };
        assert!(req.validate().is_ok());
    }

    /// `[runtime_feed]`: a speaker id and an embedding together are not
    /// refused (`sid` is fed whenever declared, also with an embedding).
    /// The values fed are checked in `tests/test_onnx_io_kinds.rs`.
    #[test]
    fn test_validate_both_set_ok() {
        let req = SynthesisRequest {
            speaker_id: Some(1),
            speaker_embedding: Some(vec![0.1f32; 256]),
            ..SynthesisRequest::default()
        };
        assert!(req.validate().is_ok());
    }

    #[test]
    fn test_validate_neither_set_ok() {
        let req = SynthesisRequest {
            speaker_id: None,
            speaker_embedding: None,
            ..SynthesisRequest::default()
        };
        assert!(req.validate().is_ok());
    }

    #[test]
    fn test_synthesis_result_rtf() {
        let result = SynthesisResult {
            audio: vec![0i16; 22050],
            sample_rate: 22050,
            infer_seconds: 0.5,
            audio_seconds: 1.0,
            durations: None,
            phoneme_ids: None,
            leading_silence_seconds: 0.0,
            front_trim_samples: 0,
        };
        assert!((result.real_time_factor() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_result_rtf_zero_audio() {
        let result = SynthesisResult {
            audio: Vec::new(),
            sample_rate: 22050,
            infer_seconds: 0.1,
            audio_seconds: 0.0,
            durations: None,
            phoneme_ids: None,
            leading_silence_seconds: 0.0,
            front_trim_samples: 0,
        };
        assert!((result.real_time_factor()).abs() < 1e-6);
    }

    #[test]
    fn test_model_capabilities_debug() {
        let caps = ModelCapabilities {
            has_sid: true,
            has_spk_emb: false,
            has_lid: false,
            has_prosody: true,
            has_duration_output: false,
            has_speaker_embedding: false,
            has_speaker_embedding_mask: false,
            speaker_embedding_dim: 0,
        };
        let debug = format!("{:?}", caps);
        assert!(debug.contains("has_sid: true"));
        assert!(debug.contains("has_lid: false"));
        assert!(debug.contains("has_prosody: true"));
        assert!(debug.contains("has_duration_output: false"));
    }

    // -----------------------------------------------------------------------
    // Issue #426 — speaker_embedding feed contract
    // -----------------------------------------------------------------------
    //
    // MB-iSTFT-VITS2 + Voice Cloning exports declare speaker_embedding /
    // speaker_embedding_mask unconditionally (PR #320). When a request omits
    // the embedding, the engine must inject a zero vector + mask=0 so the
    // model falls back to emb_g(sid). Asserting the request-level contract
    // here pins the public API surface; the actual tensor feed is covered
    // by integration tests that load a real ONNX session.

    #[test]
    fn test_request_without_embedding_validates_when_capability_present() {
        // Issue #426 / PR #320: a model that declares speaker_embedding
        // must still accept requests with speaker_embedding=None. The
        // engine fills in zero+mask=0 internally — see synthesize() in
        // this file (the const FALLBACK_EMB_DIM block).
        let req = SynthesisRequest {
            speaker_id: Some(0),
            speaker_embedding: None,
            phoneme_ids: vec![1, 2, 3, 4, 5],
            ..SynthesisRequest::default()
        };
        assert!(
            req.validate().is_ok(),
            "Issue #426: speaker_embedding=None must validate so the \
             engine can inject zero+mask=0 for MB-iSTFT exports."
        );
    }

    #[test]
    fn test_capabilities_has_speaker_embedding_true_in_debug() {
        // Pin the Debug projection so log lines remain greppable when
        // diagnosing "Required inputs missing" errors (Issue #426).
        let caps = ModelCapabilities {
            has_sid: true,
            has_spk_emb: true,
            has_lid: true,
            has_prosody: true,
            has_duration_output: false,
            has_speaker_embedding: true,
            has_speaker_embedding_mask: true,
            speaker_embedding_dim: 256,
        };
        let debug = format!("{:?}", caps);
        assert!(debug.contains("has_speaker_embedding: true"));
    }

    // -----------------------------------------------------------------------
    // Additional TDD tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_synthesis_result_with_durations() {
        let result = SynthesisResult {
            audio: vec![0i16; 22050],
            sample_rate: 22050,
            infer_seconds: 0.3,
            audio_seconds: 1.0,
            durations: Some(vec![1.0, 2.0, 3.0]),
            phoneme_ids: Some(vec![1, 8, 2]),
            leading_silence_seconds: 0.0,
            front_trim_samples: 0,
        };
        let durations = result.durations.as_ref().unwrap();
        assert_eq!(durations.len(), 3);
        assert!((durations[0] - 1.0).abs() < 1e-6);
        assert!((durations[1] - 2.0).abs() < 1e-6);
        assert!((durations[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_result_rtf_infinity() {
        // infer_seconds > 0 but audio_seconds = 0 => RTF should be 0.0 (guard)
        let result = SynthesisResult {
            audio: Vec::new(),
            sample_rate: 22050,
            infer_seconds: 1.5,
            audio_seconds: 0.0,
            durations: None,
            phoneme_ids: None,
            leading_silence_seconds: 0.0,
            front_trim_samples: 0,
        };
        assert!((result.real_time_factor() - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_request_custom_values() {
        let req = SynthesisRequest {
            phoneme_ids: vec![1, 2, 3, 4, 5],
            prosody_features: Some(vec![
                [1, 2, 3],
                [4, 5, 6],
                [7, 8, 9],
                [10, 11, 12],
                [13, 14, 15],
            ]),
            speaker_id: Some(42),
            speaker_embedding: None,
            language_id: Some(3),
            noise_scale: 0.333,
            length_scale: 1.5,
            noise_w: 0.5,
        };
        assert_eq!(req.phoneme_ids.len(), 5);
        assert_eq!(req.speaker_id, Some(42));
        assert_eq!(req.language_id, Some(3));
        assert!((req.noise_scale - 0.333).abs() < 1e-6);
        assert!((req.length_scale - 1.5).abs() < 1e-6);
        assert!((req.noise_w - 0.5).abs() < 1e-6);
        let pf = req.prosody_features.as_ref().unwrap();
        assert_eq!(pf.len(), 5);
        assert_eq!(pf[0], [1, 2, 3]);
    }

    #[test]
    fn test_model_capabilities_all_true() {
        let caps = ModelCapabilities {
            has_sid: true,
            has_spk_emb: true,
            has_lid: true,
            has_prosody: true,
            has_duration_output: true,
            has_speaker_embedding: true,
            has_speaker_embedding_mask: true,
            speaker_embedding_dim: 256,
        };
        assert!(caps.has_sid);
        assert!(caps.has_spk_emb);
        assert!(caps.has_lid);
        assert!(caps.has_prosody);
        assert!(caps.has_duration_output);
    }

    #[test]
    fn test_model_capabilities_all_false() {
        let caps = ModelCapabilities {
            has_sid: false,
            has_spk_emb: false,
            has_lid: false,
            has_prosody: false,
            has_duration_output: false,
            has_speaker_embedding: false,
            has_speaker_embedding_mask: false,
            speaker_embedding_dim: 0,
        };
        assert!(!caps.has_sid);
        assert!(!caps.has_spk_emb);
        assert!(!caps.has_lid);
        assert!(!caps.has_prosody);
        assert!(!caps.has_duration_output);
    }

    // -----------------------------------------------------------------------
    // COLD-M2: Warmup テスト
    // -----------------------------------------------------------------------

    #[test]
    fn test_warmup_request_is_valid() {
        let mut dummy_ids = vec![8i64; WARMUP_PHONEME_LENGTH]; // dummy phonemes
        dummy_ids[0] = 1; // BOS
        dummy_ids[WARMUP_PHONEME_LENGTH - 1] = 2; // EOS
        let req = SynthesisRequest {
            phoneme_ids: dummy_ids,
            ..SynthesisRequest::default()
        };
        assert!(!req.phoneme_ids.is_empty());
        assert_eq!(req.phoneme_ids.len(), WARMUP_PHONEME_LENGTH);
        assert_eq!(req.phoneme_ids[0], 1); // BOS
        assert_eq!(req.phoneme_ids[WARMUP_PHONEME_LENGTH - 1], 2); // EOS
        assert_eq!(req.phoneme_ids[1], 8); // dummy phoneme
    }

    // -----------------------------------------------------------------------
    // COLD-M5 + F1/D5: 最適化済みモデルキャッシュ テスト
    // -----------------------------------------------------------------------

    /// Helper: build device-labelled cache path (mirrors engine.rs load logic).
    fn build_cache_path(model_path: &Path, device_label: &str) -> PathBuf {
        let cache_ext = format!("{}.opt.onnx", device_label);
        model_path.with_extension(&cache_ext)
    }

    /// Helper: build sentinel path from cache path.
    fn build_sentinel_path(optimized_path: &Path) -> PathBuf {
        let mut s = optimized_path.as_os_str().to_owned();
        s.push(".ok");
        PathBuf::from(s)
    }

    #[test]
    fn test_optimized_model_path_construction_cpu() {
        let model_path = PathBuf::from("/data/models/test.onnx");
        let opt_path = build_cache_path(&model_path, "cpu");
        assert_eq!(opt_path.to_str().unwrap(), "/data/models/test.cpu.opt.onnx");
    }

    #[test]
    fn test_optimized_model_path_construction_cuda() {
        let model_path = PathBuf::from("/data/models/test.onnx");
        // DeviceType::Cuda { device_id: 0 } displays as "cuda:0", remove ':'
        let device_label = "cuda:0".replace(':', "");
        let opt_path = build_cache_path(&model_path, &device_label);
        assert_eq!(
            opt_path.to_str().unwrap(),
            "/data/models/test.cuda0.opt.onnx"
        );
    }

    #[test]
    fn test_optimized_model_path_from_nested_dir() {
        let model_path = PathBuf::from("/home/user/models/tsukuyomi/model.onnx");
        let opt_path = build_cache_path(&model_path, "cpu");
        assert_eq!(
            opt_path.to_str().unwrap(),
            "/home/user/models/tsukuyomi/model.cpu.opt.onnx"
        );
    }

    #[test]
    fn test_optimized_model_path_preserves_parent() {
        let model_path = PathBuf::from("/data/models/test.onnx");
        let opt_path = build_cache_path(&model_path, "cpu");
        assert_eq!(opt_path.parent(), model_path.parent());
    }

    // -----------------------------------------------------------------------
    // ORT optimized-model cache concurrency (issue #686)
    //
    // Every implementation used to point ORT at the shared `.opt.onnx`, so two
    // sessions created concurrently for the same model asked ORT to write the
    // same file at once. On Windows the second open is denied and the session
    // constructor throws. The sentinel cannot help: it is written AFTER the
    // file, so it cannot protect the file while it is being produced.
    // Contract: docs/spec/ort-session-contract.toml [cache.concurrency].
    // -----------------------------------------------------------------------

    #[test]
    fn temp_cache_path_is_not_the_shared_cache_path() {
        let opt = PathBuf::from("/models/model.cpu.opt.onnx");
        let temp = OnnxEngine::build_temp_cache_path(&opt);

        assert_ne!(
            temp, opt,
            "ORT would be pointed at the shared cache path, so a concurrent \
             writer would collide on it (issue #686)"
        );
        assert!(
            temp.to_string_lossy().starts_with(&*opt.to_string_lossy()),
            "the temp must sit next to the cache so the rename stays within \
             one directory and therefore atomic: {temp:?}"
        );
        assert!(temp.extension().is_some_and(|e| e == "tmp"), "{temp:?}");
    }

    #[test]
    fn temp_cache_paths_differ_between_writers() {
        // Anti-vacuity: a constant temp name would still collide. This
        // caught a real defect in the first version of the helper, which
        // derived the unique part from SystemTime::now().subsec_nanos() and
        // returned the SAME name for two consecutive calls -- moving the race
        // it was meant to fix inside the process instead of removing it.
        let opt = PathBuf::from("/models/model.cpu.opt.onnx");
        let a = OnnxEngine::build_temp_cache_path(&opt);
        let b = OnnxEngine::build_temp_cache_path(&opt);
        assert_ne!(a, b, "both writers were handed the same temp path");
    }

    #[test]
    fn temp_cache_path_carries_the_process_id() {
        // Across processes the nanosecond part can coincide; the pid is what
        // makes the name unique between them.
        let opt = PathBuf::from("/models/model.cpu.opt.onnx");
        let temp = OnnxEngine::build_temp_cache_path(&opt);
        let name = temp.to_string_lossy().to_string();
        assert!(
            name.contains(&format!(".{}.", std::process::id())),
            "temp name has no pid component: {name}"
        );
    }

    #[test]
    fn rename_within_a_directory_publishes_atomically() {
        // The mechanism the fix relies on, exercised directly: a rename in one
        // directory replaces the destination in a single step, so a reader
        // sees either the old complete file or the new complete one.
        let dir = std::env::temp_dir().join(format!("pp-686-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let dest = dir.join("model.cpu.opt.onnx");
        let temp = OnnxEngine::build_temp_cache_path(&dest);

        std::fs::write(&dest, b"old").expect("seed dest");
        std::fs::write(&temp, b"new").expect("seed temp");
        std::fs::rename(&temp, &dest).expect("rename");

        assert_eq!(std::fs::read(&dest).expect("read dest"), b"new");
        assert!(!temp.exists(), "the temp must be consumed by the rename");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Shared cache files are never deleted by a reader or writer
    //
    // A writer that renamed its temp onto `.opt.onnx` but has not written the
    // `.ok` yet looks exactly like an interrupted write. Deleting that file
    // (or a published pair that failed to load) can remove the cache another
    // writer has just published, and leave a lone `.ok` behind. Each test
    // starts from files placed on disk, not from a timing window.
    // -----------------------------------------------------------------------

    fn minimal_config() -> VoiceConfig {
        let json = r#"{"phoneme_id_map": {"a": [1]}, "audio": {"sample_rate": 22050}}"#;
        serde_json::from_str(json).expect("minimal config")
    }

    #[test]
    fn load_does_not_delete_a_cache_without_sentinel() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("model.onnx");
        let opt = build_cache_path(&model, "cpu");
        std::fs::write(&model, b"dummy").expect("seed model");
        std::fs::write(&opt, b"another writer's cache").expect("seed cache");

        let result = OnnxEngine::load(&model, &minimal_config(), "cpu");

        assert!(result.is_err(), "an invalid model must not load");
        assert_eq!(
            std::fs::read(&opt).expect("the cache must still exist"),
            b"another writer's cache"
        );
    }

    #[test]
    fn load_does_not_delete_an_unloadable_published_cache() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("model.onnx");
        let opt = build_cache_path(&model, "cpu");
        let sentinel = build_sentinel_path(&opt);
        std::fs::write(&model, b"dummy").expect("seed model");
        std::fs::write(&opt, b"not an onnx model").expect("seed cache");
        std::fs::write(&sentinel, b"ok").expect("seed sentinel");

        let result = OnnxEngine::load(&model, &minimal_config(), "cpu");

        assert!(result.is_err(), "an invalid model must not load");
        assert_eq!(
            std::fs::read(&opt).expect("the cache must still exist"),
            b"not an onnx model"
        );
        assert!(sentinel.exists(), "the sentinel must still exist");
    }

    /// Places the files for a publish test: the writer's temp always, the
    /// shared cache and the sentinel only when given.
    fn seed_publish(
        dir: &Path,
        cache: Option<&[u8]>,
        sentinel: bool,
    ) -> (PathBuf, PathBuf, PathBuf) {
        let opt = dir.join("model.cpu.opt.onnx");
        let ok = build_sentinel_path(&opt);
        let temp = OnnxEngine::build_temp_cache_path(&opt);
        std::fs::write(&temp, b"new").expect("seed temp");
        if let Some(bytes) = cache {
            std::fs::write(&opt, bytes).expect("seed cache");
        }
        if sentinel {
            std::fs::write(&ok, b"ok").expect("seed sentinel");
        }
        (temp, opt, ok)
    }

    #[test]
    fn publish_after_sentinel_only_writes_cache_and_sentinel() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (temp, opt, ok) = seed_publish(dir.path(), None, true);

        assert!(OnnxEngine::publish_cache(&temp, &opt, &ok, false));

        assert_eq!(std::fs::read(&opt).expect("cache published"), b"new");
        assert!(ok.exists(), "the sentinel must exist");
        assert!(!temp.exists(), "the temp must be consumed");
    }

    #[test]
    fn publish_replaces_a_cache_without_sentinel() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (temp, opt, ok) = seed_publish(dir.path(), Some(b"old"), false);

        assert!(OnnxEngine::publish_cache(&temp, &opt, &ok, false));

        assert_eq!(std::fs::read(&opt).expect("cache replaced"), b"new");
        assert!(ok.exists(), "the sentinel must be written");
        assert!(!temp.exists(), "the temp must be consumed");
    }

    #[test]
    fn publish_skips_when_cache_and_sentinel_exist() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (temp, opt, ok) = seed_publish(dir.path(), Some(b"old"), true);

        assert!(!OnnxEngine::publish_cache(&temp, &opt, &ok, false));

        assert_eq!(std::fs::read(&opt).expect("cache kept"), b"old");
        assert!(ok.exists(), "the sentinel must be kept");
        assert!(!temp.exists(), "the temp must be discarded");
    }

    #[test]
    fn publish_replaces_a_published_cache_after_load_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (temp, opt, ok) = seed_publish(dir.path(), Some(b"old"), true);

        assert!(OnnxEngine::publish_cache(&temp, &opt, &ok, true));

        assert_eq!(std::fs::read(&opt).expect("cache replaced"), b"new");
        assert!(ok.exists(), "the sentinel must exist");
        assert!(!temp.exists(), "the temp must be consumed");
    }

    #[test]
    fn test_sentinel_path_construction() {
        let model_path = PathBuf::from("/data/models/test.onnx");
        let opt_path = build_cache_path(&model_path, "cpu");
        let sentinel = build_sentinel_path(&opt_path);
        assert_eq!(
            sentinel.to_str().unwrap(),
            "/data/models/test.cpu.opt.onnx.ok"
        );
    }

    #[test]
    fn test_use_cached_requires_both_files() {
        // Simulate: cache used only when BOTH opt and sentinel exist
        let opt_exists = true;
        let sentinel_exists = true;
        let use_cached = opt_exists && sentinel_exists;
        assert!(use_cached);
    }

    #[test]
    fn test_no_cache_when_sentinel_missing() {
        // Simulate: opt exists but sentinel missing => incomplete write
        let opt_exists = true;
        let sentinel_exists = false;
        let use_cached = opt_exists && sentinel_exists;
        assert!(!use_cached);
    }

    #[test]
    fn test_no_cache_when_opt_missing() {
        // Simulate: neither file exists => no cache
        let opt_exists = false;
        let sentinel_exists = false;
        let use_cached = opt_exists && sentinel_exists;
        assert!(!use_cached);
    }

    #[test]
    fn test_device_label_colon_removal() {
        // DeviceType display produces "cuda:0", we remove ':' (C#/Python unified)
        let label = "cuda:0".replace(':', "");
        assert_eq!(label, "cuda0");
        assert!(!label.contains(':'));
        assert!(!label.contains('.'));
    }

    // -----------------------------------------------------------------------
    // SessionBuilder 設定テスト (memory_pattern, dynamic_block_base)
    // -----------------------------------------------------------------------

    #[test]
    fn test_session_builder_with_all_options() {
        // SessionBuilder に parallel_execution(false), memory_pattern(true),
        // dynamic_block_base(4) を設定してエラーが発生しないことを検証する。
        let builder = crate::ort_env::session_builder()
            .expect("session builder")
            .with_intra_threads(1)
            .expect("intra_threads")
            .with_inter_threads(1)
            .expect("inter_threads")
            .with_parallel_execution(false)
            .expect("parallel_execution")
            .with_memory_pattern(true)
            .expect("memory_pattern")
            .with_dynamic_block_base(4)
            .expect("dynamic_block_base");
        // builder が正常に構築されることを確認 (型の存在で検証)
        let _ = builder;
    }

    #[test]
    fn test_device_label_cpu_no_colon() {
        let label = "cpu".replace(':', ".");
        assert_eq!(label, "cpu");
    }

    #[test]
    fn test_device_label_directml() {
        let label = "directml:1".replace(':', "");
        assert_eq!(label, "directml1");
        let model_path = PathBuf::from("/data/models/test.onnx");
        let opt_path = build_cache_path(&model_path, &label);
        assert_eq!(
            opt_path.to_str().unwrap(),
            "/data/models/test.directml1.opt.onnx"
        );
    }

    #[test]
    fn test_sentinel_file_io_roundtrip() {
        // Write and read back sentinel content
        let dir = std::env::temp_dir().join("piper_test_sentinel");
        let _ = std::fs::create_dir_all(&dir);
        let sentinel = dir.join("test.cpu.opt.onnx.ok");
        std::fs::write(&sentinel, b"ok").unwrap();
        assert!(sentinel.exists());
        let content = std::fs::read(&sentinel).unwrap();
        assert_eq!(content, b"ok");
        let _ = std::fs::remove_file(&sentinel);
        let _ = std::fs::remove_dir(&dir);
    }

    // -----------------------------------------------------------------------
    // Strategy A: Silence Padding テスト
    // -----------------------------------------------------------------------

    #[test]
    fn test_pad_short_phonemes_below_threshold() {
        // 10 tokens -> should be padded to MIN_PHONEME_IDS
        let ids: Vec<i64> = vec![1, 5, 6, 7, 8, 9, 10, 11, 12, 2]; // BOS=1, EOS=2
        let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(was_padded);
        assert_eq!(padded.len(), MIN_PHONEME_IDS);
        assert_eq!(padded[0], 1); // BOS preserved
        assert_eq!(padded[padded.len() - 1], 2); // EOS preserved
    }

    #[test]
    fn test_pad_short_phonemes_at_threshold() {
        // Exactly MIN_PHONEME_IDS -> no padding
        let ids: Vec<i64> = (0..MIN_PHONEME_IDS as i64).collect();
        let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(!was_padded);
        assert_eq!(padded.len(), MIN_PHONEME_IDS);
        assert_eq!(padded, ids);
    }

    #[test]
    fn test_pad_short_phonemes_above_threshold() {
        // Above MIN_PHONEME_IDS -> no padding
        let ids: Vec<i64> = (0..(MIN_PHONEME_IDS as i64 + 10)).collect();
        let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(!was_padded);
        assert_eq!(padded.len(), MIN_PHONEME_IDS + 10);
    }

    #[test]
    fn test_pad_short_phonemes_pause_tokens() {
        // Verify that inserted tokens are PAUSE_TOKEN_ID (0).
        // body must be >= MIN_BODY_FOR_STRATEGY_A for Strategy A to apply.
        let mut ids: Vec<i64> = vec![1]; // BOS
        ids.extend((0..MIN_BODY_FOR_STRATEGY_A as i64).map(|i| 100 + i));
        ids.push(2); // EOS
        let total = ids.len();
        let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(was_padded);
        // All inserted tokens should be 0
        let inserted: Vec<i64> = padded
            .iter()
            .copied()
            .filter(|&id| id == PAUSE_TOKEN_ID)
            .collect();
        assert_eq!(inserted.len(), MIN_PHONEME_IDS - total);
    }

    #[test]
    fn test_pad_short_phonemes_body_preserved() {
        // Original body tokens should be preserved in order
        let ids: Vec<i64> = vec![1, 10, 20, 30, 2]; // BOS=1, body=[10,20,30], EOS=2
        let (padded, _, _, _, _) = pad_short_phonemes(&ids, None);

        // Extract non-pause, non-BOS, non-EOS tokens
        let body: Vec<i64> = padded
            .iter()
            .copied()
            .filter(|&id| id != PAUSE_TOKEN_ID && id != 1 && id != 2)
            .collect();
        assert_eq!(body, vec![10, 20, 30]);
    }

    #[test]
    fn test_pad_short_phonemes_with_prosody() {
        // body == MIN_BODY_FOR_STRATEGY_A so Strategy A applies.
        let mut ids: Vec<i64> = vec![1];
        ids.extend((0..MIN_BODY_FOR_STRATEGY_A as i64).map(|i| 5 + i));
        ids.push(2);
        let mut prosody = vec![[0, 0, 0]];
        prosody.extend((0..MIN_BODY_FOR_STRATEGY_A as i32).map(|i| [i + 1, i + 2, i + 3]));
        prosody.push([0, 0, 0]);

        let (padded_ids, padded_prosody, was_padded, _, _) =
            pad_short_phonemes(&ids, Some(&prosody));
        assert!(was_padded);
        assert_eq!(padded_ids.len(), MIN_PHONEME_IDS);
        let pp = padded_prosody.unwrap();
        assert_eq!(pp.len(), MIN_PHONEME_IDS);
        // BOS prosody preserved
        assert_eq!(pp[0], [0, 0, 0]);
        // EOS prosody preserved
        assert_eq!(pp[pp.len() - 1], [0, 0, 0]);
    }

    #[test]
    fn test_pad_short_phonemes_prosody_none() {
        // body == MIN_BODY_FOR_STRATEGY_A.
        let mut ids: Vec<i64> = vec![1];
        ids.extend((0..MIN_BODY_FOR_STRATEGY_A as i64).map(|i| 5 + i));
        ids.push(2);
        let (padded, padded_prosody, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(was_padded);
        assert_eq!(padded.len(), MIN_PHONEME_IDS);
        assert!(padded_prosody.is_none());
    }

    #[test]
    fn test_pad_short_phonemes_skips_when_body_too_short() {
        // body=0 (just BOS+EOS): Strategy A skipped (issue #356).
        let ids: Vec<i64> = vec![1, 2];
        let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(!was_padded);
        assert_eq!(padded, ids);

        // body=1 (e.g. just one phoneme between BOS/EOS).
        let ids: Vec<i64> = vec![1, 10, 2];
        let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(!was_padded);
        assert_eq!(padded, ids);

        // body=2 ("あ。" case).
        if MIN_BODY_FOR_STRATEGY_A > 2 {
            let ids: Vec<i64> = vec![1, 10, 11, 2];
            let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
            assert!(!was_padded);
            assert_eq!(padded, ids);
        }
    }

    #[test]
    fn test_pad_short_phonemes_single_element() {
        // Edge case: single element — body would be < 0 (saturating to 0)
        // so Strategy A is skipped.
        let ids: Vec<i64> = vec![1];
        let (padded, _, was_padded, _, _) = pad_short_phonemes(&ids, None);
        assert!(!was_padded);
        assert_eq!(padded, ids);
    }

    // -----------------------------------------------------------------------
    // Strategy A: Trim Silence テスト
    // -----------------------------------------------------------------------

    #[test]
    fn test_trim_silence_removes_leading_silence() {
        // 1000 samples of silence + 5000 samples of signal
        let mut audio = vec![0i16; 1000];
        audio.extend(vec![10000i16; 5000]);
        let trimmed = trim_silence(&audio);
        assert!(trimmed.len() < audio.len());
        // Trimmed result should contain the signal
        assert!(trimmed.contains(&10000));
    }

    #[test]
    fn test_trim_silence_removes_trailing_silence() {
        // 5000 samples of signal + 1000 samples of silence
        let mut audio = vec![10000i16; 5000];
        audio.extend(vec![0i16; 1000]);
        let trimmed = trim_silence(&audio);
        assert!(trimmed.len() < audio.len());
    }

    #[test]
    fn test_trim_silence_preserves_minimum() {
        // Very short audio should be preserved
        let audio = vec![0i16; 100];
        let trimmed = trim_silence(&audio);
        assert_eq!(trimmed.len(), audio.len()); // Below TRIM_MIN_SAMPLES
    }

    #[test]
    fn test_trim_silence_all_silence() {
        // All silence but longer than TRIM_MIN_SAMPLES -> trims to minimum
        let audio = vec![0i16; 10000];
        let trimmed = trim_silence(&audio);
        assert!(trimmed.len() >= TRIM_MIN_SAMPLES);
    }

    #[test]
    fn test_trim_silence_no_silence() {
        // Constant non-zero signal -> should preserve most of it.
        // Window-based detection may round to window boundaries,
        // so allow up to TRIM_WINDOW_SIZE difference.
        let audio: Vec<i16> = (0..5000).map(|i| ((i % 1000) as i16) + 1000).collect();
        let trimmed = trim_silence(&audio);
        assert!(
            trimmed.len() >= audio.len() - TRIM_WINDOW_SIZE,
            "trimmed {} from {} (max allowed loss: {})",
            audio.len() - trimmed.len(),
            audio.len(),
            TRIM_WINDOW_SIZE,
        );
    }

    // -----------------------------------------------------------------------
    // Strategy B: Dynamic Scales Adjustment テスト
    // -----------------------------------------------------------------------

    #[test]
    fn test_adjust_scales_above_threshold() {
        let (ns, nw) = adjust_scales_for_short_text(MIN_PHONEME_IDS, 0.4, 0.5);
        assert!((ns - 0.4).abs() < 1e-6);
        assert!((nw - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_adjust_scales_below_threshold() {
        // 50% of MIN_PHONEME_IDS — exactly at the noise_scale floor (0.5).
        let len = MIN_PHONEME_IDS / 2;
        let (ns, nw) = adjust_scales_for_short_text(len, 0.4, 0.5);
        let ratio = len as f32 / MIN_PHONEME_IDS as f32;
        let ns_ratio = ratio.max(0.5);
        let nw_ratio = ratio.max(0.4);
        assert!((ns - 0.4 * ns_ratio).abs() < 1e-4);
        assert!((nw - 0.5 * nw_ratio).abs() < 1e-4);
    }

    #[test]
    fn test_adjust_scales_very_short() {
        // 1 phoneme — far below both floors so they fully clamp.
        let len = 1;
        let (ns, nw) = adjust_scales_for_short_text(len, 0.4, 0.5);
        // ratio is below both floors (0.5 / 0.4)
        assert!((ns - 0.4 * 0.5).abs() < 1e-4);
        assert!((nw - 0.5 * 0.4).abs() < 1e-4);
    }

    #[test]
    fn test_adjust_scales_zero_length() {
        let (ns, nw) = adjust_scales_for_short_text(0, 0.4, 0.5);
        // ratio = 0.0, clamped at max(0.0, 0.5) = 0.5 for ns
        assert!((ns - 0.4 * 0.5).abs() < 1e-4);
        // ratio = 0.0, clamped at max(0.0, 0.4) = 0.4 for nw
        assert!((nw - 0.5 * 0.4).abs() < 1e-4);
    }

    #[test]
    fn test_adjust_scales_boundary_ratio() {
        // Just below the threshold so neither floor engages.
        let len = MIN_PHONEME_IDS - 1;
        let ratio = len as f32 / MIN_PHONEME_IDS as f32;
        let (ns, nw) = adjust_scales_for_short_text(len, 1.0, 1.0);
        // ratio is above both floors so both expectations equal `ratio`.
        assert!((ns - ratio).abs() < 1e-4);
        assert!((nw - ratio).abs() < 1e-4);
    }

    #[test]
    fn test_min_phoneme_ids_value() {
        assert_eq!(MIN_PHONEME_IDS, 15);
    }

    #[test]
    fn test_min_body_for_strategy_a_value() {
        assert_eq!(MIN_BODY_FOR_STRATEGY_A, 3);
    }

    #[test]
    fn test_trim_eos_max_frames_value() {
        assert_eq!(TRIM_EOS_MAX_FRAMES, 0);
    }

    // -----------------------------------------------------------------------
    // Strategy A: trim_padding_by_durations (precise post-trim, issue #356)
    // -----------------------------------------------------------------------
    // Mirrors src/python_run/tests/test_short_text_mitigation.py and ensures
    // every runtime trims by the same number of samples for the same inputs.

    #[test]
    fn test_trim_padding_by_durations_no_op_when_no_padding() {
        let audio: Vec<i16> = (0..1000).map(|i| i as i16).collect();
        let durations = vec![1.0_f32; 5];
        let result = trim_padding_by_durations(&audio, &durations, 0, 0, 256, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_padding_by_durations_trims_front_padding_only() {
        // Layout: BOS=2, pad×3 (3+3+3), body=4, EOS=1 → 19 frames total.
        let durations: Vec<f32> = vec![2.0, 3.0, 3.0, 3.0, 4.0, 1.0];
        let hop = 100u32;
        let total = 1900usize;
        let audio = vec![0i16; total];
        let result = trim_padding_by_durations(&audio, &durations, 3, 0, hop, 6);
        // BOS + front padding samples = (2+3+3+3) * 100 = 1100
        assert_eq!(result.len(), total - 1100);
    }

    #[test]
    fn test_trim_padding_by_durations_default_strips_eos_completely() {
        let durations: Vec<f32> = vec![2.0, 5.0, 5.0, 4.0, 4.0, 5.0, 5.0, 8.0];
        let hop = 100u32;
        let total = 3800usize;
        let audio = vec![0i16; total];
        let result = trim_padding_by_durations(&audio, &durations, 2, 2, hop, TRIM_EOS_MAX_FRAMES);
        // BOS + front padding = (2+5+5)*100 = 1200
        // back padding + entire EOS = (5+5+8)*100 = 1800
        assert_eq!(result.len(), total - 1200 - 1800);
    }

    #[test]
    fn test_trim_padding_by_durations_clamps_inflated_eos() {
        let durations: Vec<f32> = vec![2.0, 3.0, 3.0, 4.0, 3.0, 3.0, 10.0];
        let hop = 100u32;
        let total = 2800usize;
        let audio = vec![0i16; total];
        let result = trim_padding_by_durations(&audio, &durations, 2, 2, hop, 6);
        // BOS + front padding = (2+3+3) * 100 = 800
        // back padding + EOS excess = (3+3 + (10-6)) * 100 = 1000
        assert_eq!(result.len(), total - 800 - 1000);
    }

    #[test]
    fn test_trim_padding_by_durations_returns_input_when_durations_empty() {
        let audio = vec![0i16; 1000];
        let durations: Vec<f32> = vec![];
        let result = trim_padding_by_durations(&audio, &durations, 3, 3, 256, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_padding_by_durations_returns_input_when_durations_too_short() {
        let audio = vec![0i16; 1000];
        let durations: Vec<f32> = vec![1.0, 1.0, 1.0];
        let result = trim_padding_by_durations(&audio, &durations, 5, 5, 256, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_padding_by_durations_returns_input_when_hop_size_zero() {
        let audio = vec![0i16; 1000];
        let durations: Vec<f32> = vec![1.0; 8];
        let result = trim_padding_by_durations(&audio, &durations, 2, 2, 0, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_padding_by_durations_truncation_matches_int_cast() {
        // Layout (front_pad=1, back_pad=1, body=3):
        //   [BOS=0.701, pad=0.701, body=2, body=2, body=2, pad=0.703, EOS=0.701]
        // Front trim = ((0.701+0.701)*100) as i64 = 140
        // Back trim  = (0.703*100) as i64 + (0.701*100) as i64 = 70 + 70 = 140
        // round() would diverge → cross-runtime drift.
        let durations: Vec<f32> = vec![0.701, 0.701, 2.0, 2.0, 2.0, 0.703, 0.701];
        let hop = 100u32;
        let sum: f32 = durations.iter().sum();
        let total = (sum * hop as f32) as usize;
        let audio = vec![0i16; total];
        let result = trim_padding_by_durations(&audio, &durations, 1, 1, hop, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), total - 140 - 140);
    }

    // ---------------------------------------------------------------
    // Tier 1 (Issue #499): trim_eos_region — drop EOS region for ALL inputs
    // ---------------------------------------------------------------
    // Mirrors src/python_run/tests/test_short_text_mitigation.py::TestTrimEosRegion
    // so every runtime gets identical behavioral coverage
    // (cross-runtime contract — Issue #499).

    #[test]
    fn test_trim_eos_region_default_strips_full_eos_region() {
        // EOS = 2.0 frames → ceil = 2 → 200 samples (hop=100)
        let durations: Vec<f32> = vec![1.0, 2.0, 3.0, 2.0];
        let hop = 100u32;
        let total = 800usize;
        let audio: Vec<i16> = (0..total as i16).collect();
        let result = trim_eos_region(&audio, &durations, hop, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), total - 200);
        assert_eq!(result, audio[..600]);
    }

    #[test]
    fn test_trim_eos_region_applies_ceil_to_fractional_duration() {
        // durations[-1]=1.99 must trim ceil(1.99)=2 frames, not 1.
        let durations: Vec<f32> = vec![1.0, 1.0, 1.0, 1.99];
        let hop = 256u32;
        let audio = vec![0i16; 2048];
        let result = trim_eos_region(&audio, &durations, hop, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), 2048 - 512);
    }

    #[test]
    fn test_trim_eos_region_eos_max_frames_override_keeps_head_of_eos() {
        // EOS=10 raw, eos_max_frames=6 → excess = ceil(10) - 6 = 4 frames
        let durations: Vec<f32> = vec![2.0, 3.0, 3.0, 10.0];
        let hop = 100u32;
        let audio = vec![0i16; 2000];
        let result = trim_eos_region(&audio, &durations, hop, 6);
        assert_eq!(result.len(), 2000 - 400);
    }

    #[test]
    fn test_trim_eos_region_no_op_when_eos_below_max() {
        // ceil(1.99)=2 ≤ eos_max_frames=4 → no trim
        let durations: Vec<f32> = vec![1.0, 1.0, 1.99];
        let hop = 256u32;
        let audio = vec![0i16; 1024];
        let result = trim_eos_region(&audio, &durations, hop, 4);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_eos_region_returns_input_when_durations_empty() {
        let audio = vec![0i16; 1000];
        let durations: Vec<f32> = vec![];
        let result = trim_eos_region(&audio, &durations, 256, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_eos_region_returns_input_when_hop_size_zero() {
        let audio = vec![0i16; 1000];
        let durations: Vec<f32> = vec![1.0, 2.0, 3.0];
        let result = trim_eos_region(&audio, &durations, 0, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_eos_region_returns_input_when_trim_exceeds_audio() {
        // EOS=5 frames * 100 hop = 500 samples, audio has 200 samples
        let durations: Vec<f32> = vec![1.0, 5.0];
        let audio = vec![0i16; 200];
        let result = trim_eos_region(&audio, &durations, 100, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), audio.len());
    }

    #[test]
    fn test_trim_eos_region_integer_duration_unaffected_by_ceil() {
        // ceil(2.0) == 2 — integer-valued durations trim int(d) frames.
        let durations: Vec<f32> = vec![1.0, 1.0, 2.0];
        let hop = 100u32;
        let audio = vec![0i16; 400];
        let result = trim_eos_region(&audio, &durations, hop, TRIM_EOS_MAX_FRAMES);
        assert_eq!(result.len(), 400 - 200);
    }

    // ---------------------------------------------------------------
    // Zero-Shot TTS (8e375a75): SynthesisRequest.speaker_embedding
    // ---------------------------------------------------------------

    #[test]
    fn test_synthesis_request_with_speaker_embedding() {
        let emb: Vec<f32> = vec![0.1; 192];
        let req = SynthesisRequest {
            phoneme_ids: vec![1, 2, 3],
            speaker_embedding: Some(emb.clone()),
            ..SynthesisRequest::default()
        };
        let stored = req
            .speaker_embedding
            .expect("speaker_embedding must be Some");
        assert_eq!(stored.len(), 192);
        assert!((stored[0] - 0.1_f32).abs() < 1e-6);
        assert!((stored[191] - 0.1_f32).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_request_default_has_no_embedding() {
        let req = SynthesisRequest::default();
        assert!(req.speaker_embedding.is_none());
    }
}
