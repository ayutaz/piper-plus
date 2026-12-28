mod output;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;

use piper_plus::phonemize::custom_dict::CustomDictionary;
use piper_plus::{
    ModelCapabilities, OnnxEngine, PiperVoice, SynthesisParams, SynthesisRequest, SynthesisResult,
    VoiceConfig, audio, config,
    input::{JsonlReader, JsonlUtterance},
};

/// サポートされている言語コード
///
/// ポルトガル語は `docs/spec/pt-dialect-contract.toml` `[language_codes]` の
/// 5 つ: `pt` / `pt-BR` / `pt-br` はブラジル、`pt-PT` / `pt-pt` は欧州
/// (Issue #1399)。
/// ([`config::G2P_LANGUAGE_CODES`]: the library's text entry points read the
/// same list.)
const SUPPORTED_LANGUAGES: &[&str] = config::G2P_LANGUAGE_CODES;

/// `--language` をモデルに照らした結果 (Issue #1019 / #1399)。
#[derive(Debug, PartialEq, Eq)]
enum LanguageChoice {
    /// `--language` なし: 自動判定。
    Auto,
    /// `language_id_map` にある (pt の方言コードは `"pt"` の ID)。
    Mapped { code: String, id: i64 },
    /// `language_id_map` の無いモデル: ID は渡さず、phonemizer にだけ効く。
    /// 呼び出し側は [`no_language_map_warning`] を stderr に 1 回出す。
    Unmapped { code: String },
}

/// `--language` を検証し、モデルの `language_id_map` で解決する。
///
/// - [`SUPPORTED_LANGUAGES`] に無いコードはエラー。
/// - map があり、そのコード (pt の方言は `"pt"`) が map に無ければエラー。
///   メッセージに指定されたコードと map のコード一覧を入れる。
/// - どちらのエラーも 1 行の `piper-plus: language_id: unknown-language-code
///   (...)` (`docs/spec/inference-input-contract.toml`
///   `[language_id.error_codes]`、exit 1)。
/// - map が無いモデルでは [`LanguageChoice::Unmapped`]。
/// - `""` は `--language` なしと同じ (自動判定、Issue #1399)。
fn resolve_cli_language(language: Option<&str>, config: &VoiceConfig) -> Result<LanguageChoice> {
    let Some(code) = piper_plus::language_code::specified(language) else {
        return Ok(LanguageChoice::Auto);
    };
    if !SUPPORTED_LANGUAGES.contains(&code) {
        anyhow::bail!(
            "{}('{}' is not a supported language code; supported: {})",
            config::UNKNOWN_LANGUAGE_CODE_PREFIX,
            code,
            SUPPORTED_LANGUAGES.join(", "),
        );
    }
    match config.resolve_language_id(code) {
        Ok(Some(id)) => Ok(LanguageChoice::Mapped {
            code: code.to_string(),
            id,
        }),
        Ok(None) => Ok(LanguageChoice::Unmapped {
            code: code.to_string(),
        }),
        Err(_) => anyhow::bail!(
            "{}('{}' is not in this model's language_id_map; available: {})",
            config::UNKNOWN_LANGUAGE_CODE_PREFIX,
            code,
            config.available_languages().join(", "),
        ),
    }
}

/// `--language` の値。`--language ""` は指定なし (自動判定) として `None`
/// (Issue #1399)。
fn cli_language(cli: &Cli) -> Option<&str> {
    piper_plus::language_code::specified(cli.language.as_deref())
}

/// JSONL の `phoneme_ids` 行の `language_id` / `"language"` をモデルに照らす
/// (`docs/spec/cli-flag-contract.toml` `[language_resolution]`
/// language_set / jsonl_language_code、[`VoiceConfig::check_language_id`] /
/// [`VoiceConfig::check_language_code`])。推論の前に呼ぶ。
///
/// - `language_id` があれば `language_id` が勝つ (`"language"` は見ない)。
///   map があれば map の値の集合、map が無く `num_languages` N > 1 なら
///   `[0, N)` に入る ID はそのまま渡し、外は `piper-plus: language_id:
///   out-of-range` のエラー。map が無く N <= 1 なら ID を外し (グラフが lid
///   を宣言していれば 0)、警告を出す。
/// - `"language"` だけなら `--language` と同じ: map にあるコードはその ID、
///   無いコード (組み合わせを含む) は `piper-plus: language_id:
///   unknown-language-code` のエラー。map が無ければ ID を渡さず警告を出す
///   (phoneme_ids は G2P を通らないので、どの G2P も知らないコードでも止めない)。
/// - 警告は実行ごとに 1 回だけ (`warned`。`--quiet` では出さない)。
fn check_jsonl_language_id(
    request: &mut SynthesisRequest,
    language: Option<&str>,
    config: &VoiceConfig,
    quiet: bool,
    warned: &mut bool,
) -> Result<()> {
    let warning = if let Some(id) = request.language_id {
        match config.check_language_id(id)? {
            piper_plus::CallerLanguageId::Pass(_) => return Ok(()),
            piper_plus::CallerLanguageId::NoMap => {
                request.language_id = None;
                no_language_map_id_warning(id)
            }
        }
    } else if let Some(code) = language {
        match config.check_language_code(code)? {
            piper_plus::CallerLanguageId::Pass(id) => {
                request.language_id = Some(id);
                return Ok(());
            }
            piper_plus::CallerLanguageId::NoMap => no_language_map_code_warning(code),
        }
    } else {
        return Ok(());
    };
    if !quiet && !*warned {
        eprintln!("{warning}");
    }
    *warned = true;
    Ok(())
}

/// The context of an error found on a JSONL line: the error line ends with
/// `[JSONL line N]` (N = the physical stdin line, blank lines counted;
/// `docs/spec/inference-input-contract.toml` `[jsonl]`).
#[derive(Debug, Clone, Copy)]
struct JsonlLine(usize);

impl std::fmt::Display for JsonlLine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JSONL line {}", self.0)
    }
}

fn jsonl_line_context(line_number: usize) -> JsonlLine {
    JsonlLine(line_number)
}

/// The CLI's `--speaker` / `--speaker-embedding` for a JSONL line: the
/// line's value wins, the flag fills only a `null` / missing key
/// (`docs/spec/cli-flag-contract.toml` `[speaker_resolution]`
/// line_over_flag).
fn apply_cli_speaker(
    request: &mut SynthesisRequest,
    speaker: Option<i64>,
    embedding: Option<&Vec<f32>>,
) {
    if request.speaker_id.is_none() {
        request.speaker_id = speaker;
    }
    if request.speaker_embedding.is_none() {
        request.speaker_embedding = embedding.cloned();
    }
}

/// A JSONL `phoneme_ids` line against the model, before inference: the
/// phoneme ids ([`VoiceConfig::check_phoneme_ids`]), the speaker id
/// ([`VoiceConfig::check_speaker_id`]) and the language id or code
/// ([`check_jsonl_language_id`]; `language` is the line's `"language"`).
fn check_jsonl_request(
    request: &mut SynthesisRequest,
    language: Option<&str>,
    config: &VoiceConfig,
    quiet: bool,
    warned: &mut bool,
) -> Result<()> {
    config.check_phoneme_ids(&request.phoneme_ids)?;
    if let Some(sid) = request.speaker_id {
        config.check_speaker_id(sid)?;
    }
    check_jsonl_language_id(request, language, config, quiet, warned)
}

/// map の無いモデルで JSONL の `language_id` が指定されたときの警告
/// (stderr に 1 回)。
fn no_language_map_id_warning(id: i64) -> String {
    format!(
        "warning: language_id {id}: this model has no language_id_map, so no language ID is passed"
    )
}

/// map の無いモデルで JSONL の `phoneme_ids` 行の `"language"` が指定された
/// ときの警告 (stderr に 1 回)。
fn no_language_map_code_warning(code: &str) -> String {
    format!(
        "warning: language {code:?}: this model has no language_id_map, so no language ID is passed"
    )
}

/// map の無いモデルで `--language` が指定されたときの警告 (stderr に 1 回)。
/// `--quiet` では出さない (エラーは `--quiet` でも出る)。末尾は
/// `phoneme_type` で出し分ける: openjtalk モデルはコードによらず日本語で読む
/// (`docs/spec/cli-flag-contract.toml` `[language_resolution]`
/// no_map_openjtalk、[`VoiceConfig::no_language_map_effect`])。
fn no_language_map_warning(code: &str, config: &VoiceConfig) -> String {
    format!(
        "warning: --language {code}: this model has no language_id_map, so no language ID is \
         passed; {}",
        config.no_language_map_effect()
    )
}

/// map の無いモデルで JSONL の `text` 行の `"language"` が指定されたときの
/// 警告 (stderr に 1 回)。末尾は [`no_language_map_warning`] と同じ出し分け。
fn no_language_map_text_warning(code: &str, config: &VoiceConfig) -> String {
    format!(
        "warning: language {code:?}: this model has no language_id_map, so no language ID is \
         passed; {}",
        config.no_language_map_effect()
    )
}

#[derive(Parser, Debug)]
#[command(name = "piper-plus-cli", version, about = "Piper-Plus TTS inference")]
struct Cli {
    /// ONNX モデル (ファイルパス、モデル名、またはエイリアス)
    #[arg(short, long)]
    model: Option<PathBuf>,

    /// config.json パス (省略時は自動検出)
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// WAV 出力ディレクトリ
    #[arg(short = 'd', long)]
    output_dir: Option<PathBuf>,

    /// WAV 出力ファイル (- で stdout)
    #[arg(short = 'f', long)]
    output_file: Option<String>,

    /// 話者 ID (デフォルト: 0)
    #[arg(short, long)]
    speaker: Option<i64>,

    /// 生成ノイズスケール (未指定なら config.json の inference 節、無ければ 0.4)
    #[arg(long)]
    noise_scale: Option<f32>,

    /// 音素長さスケール (未指定なら config.json の inference 節、無ければ 1.0)
    #[arg(long)]
    length_scale: Option<f32>,

    /// 音素幅ノイズ (未指定なら config.json の inference 節の noise_w / noise_scale_w、無ければ 0.5)
    #[arg(long)]
    noise_w: Option<f32>,

    /// 実行デバイス
    #[arg(long, default_value = "auto")]
    device: String,

    /// デバッグログ出力
    #[arg(long)]
    debug: bool,

    /// テキスト直接入力 (JSONL stdin をバイパス)
    #[arg(short, long)]
    text: Option<String>,

    /// 音素化の言語を指定 [ja, en, zh, ko, es, fr, pt, pt-BR, pt-PT, sv] (デフォルト: 自動検出)。pt / pt-BR / pt-br はブラジル、pt-PT / pt-pt は欧州ポルトガル語 (言語 ID はどれも pt)
    #[arg(short, long)]
    language: Option<String>,

    /// カスタム辞書パス (複数指定可)
    #[arg(long = "custom-dict")]
    custom_dicts: Vec<PathBuf>,

    /// 1 文ずつ合成し、raw PCM int16 (LE, mono, WAV ヘッダなし) を次の文の合成前に stdout へ書く。各チャンクの後に --sentence-silence の無音。--text と --batch の行と JSONL の text 行は文ごと、JSONL の phoneme_ids 行は 1 行ずつ、<speak> は 1 チャンク。--output-file / --output-dir / --output-timing / --test-mode とは併用不可
    #[arg(long)]
    streaming: bool,

    /// 非推奨 (互換用): --streaming の旧名。同じ動きで、stderr に警告を出す
    #[arg(long)]
    stream: bool,

    /// 音素タイミングを PATH に書き出す (- で stdout、形式は --timing-format、--text 入力のみ。durations が使えないモデルでは音声だけ書き、警告 1 行で exit 0)
    #[arg(long, value_name = "PATH", conflicts_with = "timing")]
    output_timing: Option<String>,

    /// --output-timing の形式
    #[arg(long, value_name = "FORMAT", default_value = "json", value_parser = ["json", "tsv", "srt"])]
    timing_format: String,

    /// 非推奨 (互換用): --output-timing PATH と --timing-format を使う。音素タイミングを FORMAT (json, tsv, srt) で stderr に出力
    #[arg(long, value_name = "FORMAT")]
    timing: Option<String>,

    /// 互換用 (何もしない): --text も --batch も無いとき stdin は常に JSONL (phoneme_ids) として読む
    #[arg(long)]
    json_input: bool,

    /// 利用可能なデバイスを一覧表示
    #[arg(long)]
    list_devices: bool,

    /// 利用可能なモデルを一覧表示 (言語フィルタ: --list-models ja)
    #[arg(long, value_name = "LANG", num_args = 0..=1, default_missing_value = "")]
    list_models: Option<String>,

    /// モデルをダウンロード (名前指定)
    #[arg(long, value_name = "NAME")]
    download_model: Option<String>,

    /// モデルディレクトリ (ダウンロード先)
    #[arg(long, value_name = "DIR")]
    model_dir: Option<PathBuf>,

    /// バッチ処理: テキストファイルから読み込み (1行1発話)
    #[arg(long, value_name = "FILE")]
    batch: Option<PathBuf>,

    /// 文間の無音時間 (秒、デフォルト: 0.2)
    #[arg(long, default_value_t = 0.2)]
    sentence_silence: f32,

    /// 特定音素の後に追加する無音 (例: "_:0.5", repeatable)
    #[arg(long, value_name = "PHONEME:SECONDS")]
    phoneme_silence: Vec<String>,

    /// ログ出力を無効化
    #[arg(short, long)]
    quiet: bool,

    /// テストモード: ONNX推論をスキップし phoneme IDs のみ出力 (CI用)
    #[arg(long)]
    test_mode: bool,

    /// raw PCM int16 を stdout に出力 (WAVヘッダなし)
    #[arg(long)]
    output_raw: bool,

    /// ORT warmup を無効化 (デフォルト: 起動時にダミー推論2回で JIT キャッシュを温める)
    #[arg(long)]
    no_warmup: bool,

    /// Reference audio file for voice cloning (WAV format)
    #[arg(long, value_name = "PATH")]
    reference_audio: Option<PathBuf>,

    /// Pre-computed speaker embedding file (.npy, or raw float32 little-endian)
    #[arg(long, value_name = "PATH")]
    speaker_embedding: Option<PathBuf>,

    /// Speaker encoder ONNX model path (required for --reference-audio)
    #[arg(long, value_name = "PATH")]
    speaker_encoder_model: Option<PathBuf>,
}

impl Cli {
    /// `--streaming` (または非推奨の `--stream`) が指定されたか。
    fn streaming(&self) -> bool {
        self.streaming || self.stream
    }
}

/// `--streaming` と併用できない、利用者が明示した出力フラグ。最初に見つけた
/// フラグ名を返す (Issue #1089 規則 5)。`--streaming` の出力は stdout の
/// raw PCM だけなので、ファイル・ディレクトリ・タイミング・音素 ID の出力を
/// 黙って無視せず、モデルを読む前に止める。
fn streaming_conflicting_flag(cli: &Cli) -> Option<&'static str> {
    if !cli.streaming() {
        return None;
    }
    [
        ("--output-file", cli.output_file.is_some()),
        ("--output-dir", cli.output_dir.is_some()),
        ("--output-timing", cli.output_timing.is_some()),
        ("--timing", cli.timing.is_some()),
        ("--test-mode", cli.test_mode),
    ]
    .into_iter()
    .find_map(|(flag, given)| given.then_some(flag))
}

/// `--streaming` が書き出す 1 チャンク: ログ用の説明と合成結果。
/// (ログ用の説明, 合成結果, ライブラリが文末無音を付け済みか)。最後は SSML の
/// 単位で真 (`synthesized_ends_with_silence`)。
type StreamItem = Result<(String, SynthesisResult, bool)>;

/// カスタム辞書があれば当てる。
fn apply_custom_dict(dict: Option<&CustomDictionary>, text: String) -> String {
    let Some(dict) = dict else {
        return text;
    };
    let modified = dict.apply_to_text(&text);
    if modified != text {
        tracing::debug!("Custom dict: \"{}\" -> \"{}\"", text, modified);
    }
    modified
}

/// テキスト入力 (`--text`、`--batch` の 1 行、JSONL の `text`) を、1 回の
/// 合成 = 1 チャンクになる文に分ける。空白だけなら 0 文。`<speak>` の
/// envelope は非 streaming と同じく全体を SSML として 1 単位で合成し、
/// それ以外は文に分ける。カスタム辞書は分けた後の文ごとに当てる (置換結果の
/// 句読点で文境界が変わらないように)。
fn stream_sentences(text: &str, dict: Option<&CustomDictionary>) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    // 制御文字を除いてから SSML を判定して分ける (Python の
    // synthesize_stream_raw と同じ順、#1080)。SSML なら入力全体が 1 単位。
    let text = piper_plus::streaming::strip_control_chars(text).to_string();
    let pieces = if piper_plus::ssml::SsmlParser::is_ssml(&text) {
        vec![text]
    } else {
        piper_plus::streaming::split_sentences(&text)
    };
    pieces
        .into_iter()
        .map(|piece| apply_custom_dict(dict, piece))
        .collect()
}

/// `--batch` のファイル内容を、streaming の入力 (1 行 = 1 入力) ごとの文に
/// 分ける。空白だけの行は入力にしない。非 streaming の `--batch` も 1 行ずつ
/// 合成するので、Strategy C の判定も同じく行ごとになる (Issue #1421)。
fn batch_stream_inputs(content: &str, dict: Option<&CustomDictionary>) -> Vec<Vec<String>> {
    content
        .lines()
        .map(|line| stream_sentences(line, dict))
        .filter(|sentences| !sentences.is_empty())
        .collect()
}

/// [`piper_plus::streaming::SentenceStream`] (`PiperVoice::synthesize_sentences`)
/// のチャンクを書き出し用の項目にする。`next()` 1 回で 1 文だけ合成される。
fn sentence_stream_items<I>(chunks: I) -> impl Iterator<Item = StreamItem>
where
    I: Iterator<
        Item = std::result::Result<
            piper_plus::streaming::SentenceChunk<SynthesisResult>,
            piper_plus::error::PiperError,
        >,
    >,
{
    chunks.map(|chunk| {
        let chunk = chunk?;
        let ssml = synthesized_ends_with_silence(&chunk.sentence);
        Ok((format!("{:?}", chunk.sentence), chunk.result, ssml))
    })
}

/// JSONL stdin の 1 行から作る合成単位。
#[derive(Debug)]
enum StreamUnit {
    /// `text` 行の 1 文 (`<speak>` は全体で 1 単位)。カスタム辞書は適用済み。
    Text {
        text: String,
        speaker_id: Option<i64>,
        /// 行の言語コード (検証済み。`language_id` の行は map でその ID を
        /// 持つコード)。`None` なら `--language` を使う。
        language: Option<String>,
        /// 行の `language_id` (検証済み)。lid にこの ID を渡す。
        language_id: Option<i64>,
        /// 行全体の Strategy C 判定。同じ行の全部の文で同じ値 (Issue #1421)。
        input_is_short: bool,
    },
    /// `phoneme_ids` 行 1 行 (CLI の話者指定を反映済み)。
    Phonemes(SynthesisRequest),
}

impl StreamUnit {
    /// ログ用の短い説明。
    fn label(&self) -> String {
        match self {
            StreamUnit::Text { text, .. } => format!("{text:?}"),
            StreamUnit::Phonemes(request) => {
                format!("{} phoneme ids", request.phoneme_ids.len())
            }
        }
    }
}

/// JSONL stdin の 1 行を合成単位にする。`phoneme_ids` の行は非 streaming と
/// 同じ [`JsonlUtterance::parse`] で読み (prosody_features の検証込み)、
/// 同じ [`check_jsonl_request`] でモデルに照らして、1 行 = 1 単位。`text`
/// の行 (`phoneme_ids` を持たず `text` が文字列) は文単位。行の
/// `speaker_id` / `speaker_embedding` が CLI の `--speaker` /
/// `--speaker-embedding` より優先する ([`apply_cli_speaker`])。
fn jsonl_stream_units(
    line: &str,
    params: &SynthesisParams,
    dict: Option<&CustomDictionary>,
    config: &VoiceConfig,
    quiet: bool,
    language_warned: &mut bool,
) -> Result<Vec<StreamUnit>> {
    let line = line.trim();
    if line.is_empty() {
        return Ok(Vec::new());
    }
    let object = piper_plus::input::parse_jsonl_object(line)?;
    let text = match (object.get("phoneme_ids"), object.get("text")) {
        (None, Some(serde_json::Value::String(text))) => Some(text),
        _ => None,
    };
    let Some(text) = text else {
        let mut utterance = JsonlUtterance::parse(line)?;
        let language = utterance.language.take();
        let mut request =
            utterance.to_request(params.noise_scale, params.length_scale, params.noise_w);
        apply_cli_speaker(
            &mut request,
            params.speaker_id,
            params.speaker_embedding.as_ref(),
        );
        check_jsonl_request(
            &mut request,
            language.as_deref(),
            config,
            quiet,
            language_warned,
        )?;
        return Ok(vec![StreamUnit::Phonemes(request)]);
    };
    // `[runtime_feed.jsonl_ids]`: a JSON integer >= 0 or null, as on a
    // `phoneme_ids` line; "1", 1.5 or -1 is an error, not "not given".
    let line_speaker_id = piper_plus::input::jsonl_id("speaker_id", object.get("speaker_id"))?;
    let line_language_id = piper_plus::input::jsonl_id("language_id", object.get("language_id"))?;
    let speaker_id = line_speaker_id.or(params.speaker_id);
    if let Some(sid) = speaker_id {
        config.check_speaker_id(sid)?;
    }
    let (language, language_id) =
        text_line_language(&object, line_language_id, config, quiet, language_warned)?;
    // 1 行 = 1 入力: Strategy C は行全体 (辞書適用後の文をつないだもの) で
    // 1 回だけ判定する。`PiperVoice::synthesize_sentences` と同じ判定。
    let sentences = stream_sentences(text, dict);
    let input_is_short = piper_plus::short_text::is_short_text(&sentences.join(" "));
    Ok(sentences
        .into_iter()
        .map(|text| StreamUnit::Text {
            text,
            speaker_id,
            language: language.clone(),
            language_id,
            input_is_short,
        })
        .collect())
}

/// The language of a `--streaming` JSONL `text` line, read like `--language`
/// (`docs/spec/cli-flag-contract.toml` `[language_resolution]`
/// jsonl_language_code / no_map_unknown_text_code / language_set), before
/// inference: `(code, id)` for the line's synthesis, `(None, None)` to take
/// `--language`.
///
/// - `language_id` wins over `"language"`. It is checked against the model's
///   language set ([`VoiceConfig::check_language_id`]): with a map, an id of
///   the map's values is fed and the text is read in that id's code (as the
///   Python runtime's `line_language`); without a map and with
///   `num_languages` N above 1, an id in `[0, N)` is fed (the phonemizer
///   follows `--language` or detection); outside the set is
///   `piper-plus: language_id: out-of-range`.
///   Without a map and N <= 1 the id is dropped with one warning.
/// - `"language"` is a code ([`resolve_cli_language`]): a code the map lacks,
///   or, without a map, a code no G2P reads, is `piper-plus: language_id:
///   unknown-language-code`; a map-less model warns once and the code only
///   does what [`VoiceConfig::no_language_map_effect`] says.
/// - The warning is printed once per run (`warned`; none with `--quiet`).
fn text_line_language(
    object: &serde_json::Map<String, serde_json::Value>,
    line_language_id: Option<i64>,
    config: &VoiceConfig,
    quiet: bool,
    warned: &mut bool,
) -> Result<(Option<String>, Option<i64>)> {
    let mut warn = |warning: String| {
        if !quiet && !*warned {
            eprintln!("{warning}");
        }
        *warned = true;
    };
    if let Some(id) = line_language_id {
        return Ok(match config.check_language_id(id)? {
            piper_plus::CallerLanguageId::Pass(id) => {
                let code = config
                    .language_id_map
                    .iter()
                    .filter(|&(_, &value)| value == id)
                    .map(|(code, _)| code.clone())
                    .min();
                (code, Some(id))
            }
            piper_plus::CallerLanguageId::NoMap => {
                warn(no_language_map_id_warning(id));
                (None, None)
            }
        });
    }
    let Some(code) = object
        .get("language")
        .and_then(piper_plus::input::jsonl_language_code)
    else {
        return Ok((None, None));
    };
    match resolve_cli_language(Some(&code), config)? {
        LanguageChoice::Mapped { code, id } => Ok((Some(code), Some(id))),
        LanguageChoice::Unmapped { code } => {
            warn(no_language_map_text_warning(&code, config));
            Ok((Some(code), None))
        }
        LanguageChoice::Auto => Ok((None, None)),
    }
}

/// チャンクを 1 つ取り出すたびに、`--sentence-silence` の無音を付けた
/// (SSML の単位にはライブラリが付けているので付けない) raw PCM int16 (LE) を
/// `writer` に書いて flush する。次のチャンクを取り
/// 出す (= 次の単位を合成する) 前に書くので、出力は 1 単位ずつ逐次になる。
/// 書いたチャンク数を返す。
fn write_stream_chunks<I, W>(chunks: I, sentence_silence: f32, writer: &mut W) -> Result<usize>
where
    I: IntoIterator<Item = StreamItem>,
    W: std::io::Write,
{
    let mut written = 0;
    for chunk in chunks {
        let idx = written + 1;
        // An error of a JSONL line ends with its `[JSONL line N]` only.
        let (label, result, has_silence) = chunk.map_err(|e| {
            if e.downcast_ref::<JsonlLine>().is_some() {
                e
            } else {
                e.context(format!("Synthesis failed for chunk {idx}"))
            }
        })?;
        let mut audio_data = result.audio;
        // SSML の単位はライブラリが文末無音を付け済み (#1080)。
        if !has_silence {
            append_silence(&mut audio_data, result.sample_rate, sentence_silence);
        }
        audio::write_raw_pcm(writer, &audio_data).map_err(stdout_write_error)?;
        written = idx;
        tracing::info!(
            "Stream chunk {}: {}, {:.3}s audio",
            idx,
            label,
            result.audio_seconds
        );
    }
    Ok(written)
}

/// [`PiperVoice`] を読み、`--no-warmup` でなければ warmup する。
fn load_voice(cli: &Cli, model_path: &Path, config_arg: Option<&Path>) -> Result<PiperVoice> {
    let mut voice = PiperVoice::load(model_path, config_arg, &cli.device)
        .context("Failed to initialize PiperVoice")?;
    if !cli.no_warmup {
        tracing::info!("Warming up ORT session...");
        if let Err(e) = voice.warmup(piper_plus::DEFAULT_WARMUP_RUNS) {
            tracing::warn!("Warmup failed (non-fatal): {}", e);
        }
    }
    Ok(voice)
}

/// JSONL stdin の `--streaming` 合成器。`phoneme_ids` 行は非 streaming と
/// 同じ [`OnnxEngine`] で合成し、`text` 行が来たときだけ [`PiperVoice`] も
/// 読む。
struct JsonlStreamSynth<'a> {
    cli: &'a Cli,
    model_path: &'a Path,
    config_arg: Option<&'a Path>,
    voice_config: &'a VoiceConfig,
    params: SynthesisParams,
    engine: OnnxEngine,
    voice: Option<PiperVoice>,
}

impl JsonlStreamSynth<'_> {
    fn synthesize(&mut self, unit: StreamUnit) -> Result<SynthesisResult> {
        match unit {
            StreamUnit::Text {
                text,
                speaker_id,
                language,
                language_id,
                input_is_short,
            } => {
                let voice = match self.voice.take() {
                    Some(voice) => voice,
                    None => load_voice(self.cli, self.model_path, self.config_arg)?,
                };
                let mut params = self.params.clone();
                params.speaker_id = speaker_id;
                if language.is_some() {
                    params.language_override = language;
                }
                params.language_id = language_id;
                Ok(self.voice.insert(voice).synthesize_sentence_of_input(
                    &text,
                    &params,
                    input_is_short,
                )?)
            }
            StreamUnit::Phonemes(request) => {
                let engine = &mut self.engine;
                Ok(piper_plus::segments::synthesize_phoneme_silence(
                    &request,
                    &self.params.phoneme_silence,
                    &self.voice_config.phoneme_id_map,
                    self.voice_config.audio.sample_rate,
                    |phrase| engine.synthesize(phrase),
                )?)
            }
        }
    }
}

/// `--streaming`: 入力を 1 単位ずつ合成し、raw PCM を stdout に逐次書く。
/// `--text` と `--batch` の各行は core の文ストリーム
/// (`PiperVoice::synthesize_sentences`) をそのまま流す。1 つの入力
/// (`--text`、`--batch` の 1 行、JSONL の 1 行) ごとに Strategy C を 1 回
/// 判定する (Issue #1421)。
fn run_streaming(
    cli: &Cli,
    model_path: &Path,
    config_arg: Option<&Path>,
    voice_config: &VoiceConfig,
    speaker_emb: Option<Vec<f32>>,
) -> Result<()> {
    let custom_dict = load_custom_dict(&cli.custom_dicts);
    let dict = custom_dict.as_ref();
    let mut params = build_synthesis_params(cli, voice_config, speaker_emb)?;
    let mut stdout = std::io::stdout().lock();
    let silence = cli.sentence_silence;

    let inputs = if let Some(text) = &cli.text {
        Some(vec![stream_sentences(text, dict)])
    } else if let Some(batch_path) = &cli.batch {
        let content = std::fs::read_to_string(batch_path)
            .with_context(|| format!("Failed to read batch file: {}", batch_path.display()))?;
        Some(batch_stream_inputs(&content, dict))
    } else {
        None
    };

    let written = if let Some(inputs) = inputs {
        let mut voice = load_voice(cli, model_path, config_arg)?;
        params.speaker_embedding = cli_speaker_embedding_for_model(
            cli,
            params.speaker_embedding.take(),
            voice.engine().capabilities(),
        );
        let mut written = 0;
        for sentences in inputs {
            let chunks = voice.synthesize_sentences(sentences, &params);
            written += write_stream_chunks(sentence_stream_items(chunks), silence, &mut stdout)?;
        }
        written
    } else {
        let mut engine = OnnxEngine::load(model_path, voice_config, &cli.device)
            .context("Failed to load ONNX model")?;
        // The lazily loaded `PiperVoice` for `text` lines is the same model,
        // so the embedding fitted to this engine fits it too.
        params.speaker_embedding = cli_speaker_embedding_for_model(
            cli,
            params.speaker_embedding.take(),
            engine.capabilities(),
        );
        if !cli.no_warmup {
            tracing::info!("Warming up ORT session...");
            if let Err(e) = engine.warmup(piper_plus::DEFAULT_WARMUP_RUNS) {
                tracing::warn!("Warmup failed (non-fatal): {}", e);
            }
        }
        let mut synth = JsonlStreamSynth {
            cli,
            model_path,
            config_arg,
            voice_config,
            params: params.clone(),
            engine,
            voice: None,
        };
        let mut language_warned = false;
        // [JSONL line N] は stdin の物理行 (空の行も数える)。
        let units = piper_plus::input::JsonlLines::new(std::io::stdin().lock()).flat_map(
            |(number, line)| {
                let units = line
                    .map_err(anyhow::Error::from)
                    .and_then(|line| {
                        jsonl_stream_units(
                            &line,
                            &params,
                            dict,
                            voice_config,
                            cli.quiet,
                            &mut language_warned,
                        )
                    })
                    .with_context(|| jsonl_line_context(number));
                match units {
                    Ok(units) => units.into_iter().map(Ok).collect(),
                    Err(e) => vec![Err(e)],
                }
            },
        );
        let chunks = units.map(|unit: Result<StreamUnit>| {
            let unit = unit?;
            let label = unit.label();
            let has_silence = match &unit {
                StreamUnit::Text { text, .. } => synthesized_ends_with_silence(text),
                StreamUnit::Phonemes(_) => false,
            };
            Ok((label, synth.synthesize(unit)?, has_silence))
        });
        write_stream_chunks(chunks, silence, &mut stdout)?
    };

    tracing::info!("Streaming complete: {} chunks written", written);
    Ok(())
}

/// `--custom-dict` の辞書を読む。読めない辞書はログに出して飛ばす。
fn load_custom_dict(paths: &[PathBuf]) -> Option<CustomDictionary> {
    if paths.is_empty() {
        return None;
    }
    let mut dict = CustomDictionary::new();
    for path in paths {
        match dict.load_dictionary(path) {
            Ok(()) => tracing::info!("Loaded custom dictionary: {}", path.display()),
            Err(e) => tracing::error!("Failed to load custom dictionary {}: {}", path.display(), e),
        }
    }
    Some(dict)
}

/// --phoneme-silence の値をパースして HashMap に変換する。
/// 正規形は "PHONEME:SECONDS"。既存の "PHONEME SECONDS" も互換のため受け付ける。
fn parse_phoneme_silence(values: &[String]) -> Result<HashMap<String, f32>> {
    let mut map = HashMap::new();
    for entry in values {
        let (phoneme, seconds_text) = if !entry.chars().any(char::is_whitespace) {
            entry.split_once(':').ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid --phoneme-silence format: '{}'. Expected 'PHONEME:SECONDS' (or legacy 'PHONEME SECONDS').",
                    entry
                )
            })?
        } else {
            let parts: Vec<&str> = entry.split_whitespace().collect();
            if parts.len() < 2 {
                anyhow::bail!(
                    "Invalid --phoneme-silence format: '{}'. Expected 'PHONEME:SECONDS' (or legacy 'PHONEME SECONDS').",
                    entry
                );
            }
            (parts[0], parts[1])
        };
        if phoneme.is_empty() || seconds_text.is_empty() {
            anyhow::bail!(
                "Invalid --phoneme-silence format: '{}'. Expected 'PHONEME:SECONDS' (or legacy 'PHONEME SECONDS').",
                entry
            );
        }
        let seconds: f32 = seconds_text.parse().with_context(|| {
            format!(
                "Invalid seconds value '{}' in --phoneme-silence '{}'",
                seconds_text, entry
            )
        })?;
        map.insert(phoneme.to_string(), seconds);
    }
    Ok(map)
}

/// 音声データの末尾に無音サンプルを追加する。
/// 無音のサンプル数は Python の平文の経路 (`synthesize_stream_raw` の
/// `int(sentence_silence * sample_rate)`) と同じく、f32 のフラグを最短の
/// 10 進表記の f64 に戻し、binary64 の積を切り捨てる
/// (`docs/spec/ssml-contract.toml` `[synthesis]`
/// `plain_sentence_silence_samples`、#1080)。f32 のまま掛けると
/// 16000 Hz × 0.251 s が 4016 でなく 4015 になる。
fn append_silence(audio: &mut Vec<i16>, sample_rate: u32, silence_seconds: f32) {
    let seconds = f32_as_decimal_f64(silence_seconds);
    if seconds > 0.0 {
        let num_samples = (seconds * f64::from(sample_rate)) as usize;
        audio.extend(std::iter::repeat_n(0i16, num_samples));
    }
}

/// `--sentence-silence` を、合成したテキストの末尾に足す。SSML (パーサの
/// 検出規則) はライブラリの合成経路が文書の最後に 1 回足すので
/// (`SynthesisParams::sentence_silence`、`docs/spec/ssml-contract.toml`
/// `[synthesis]`、#1080)、ここでは足さない (二重にしない)。
fn append_sentence_silence(
    audio: &mut Vec<i16>,
    sample_rate: u32,
    silence_seconds: f32,
    synthesized_text: &str,
) {
    if !synthesized_ends_with_silence(synthesized_text) {
        append_silence(audio, sample_rate, silence_seconds);
    }
}

/// ライブラリがこのテキストの合成結果に文末無音を付け済みか (SSML の文書)。
/// ライブラリは制御文字を除いてから SSML を検出するので、同じ順で見る (#1080)。
fn synthesized_ends_with_silence(synthesized_text: &str) -> bool {
    let text = piper_plus::streaming::strip_control_chars(synthesized_text);
    piper_plus::ssml::SsmlParser::is_ssml(&text)
}

/// f32 の値を、その最短の 10 進表記が表す f64 にする。`f64::from(0.03f32)` は
/// 0.029999999329… になり、SSML の文末無音 round_half_even(0.03 × 22050) が
/// 662 でなく 661 になる (#1080)。`--sentence-silence 0.03` を Python と同じ
/// 0.03 として扱うため、表記を経由する (平文の `append_silence` も同じ)。
fn f32_as_decimal_f64(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// CLI の `--noise-scale` / `--length-scale` / `--noise-w` から推論に渡す
/// scales を決める。省いたフラグは config.json の `inference` 節、無ければ
/// 既定値 0.4 / 1.0 / 0.5 (`piper_plus::config::resolve_scales`、Issue #1071)。
fn resolve_cli_scales(cli: &Cli, config: &VoiceConfig) -> config::Scales {
    config.resolve_scales(cli.noise_scale, cli.length_scale, cli.noise_w)
}

/// CLI引数から SynthesisParams を構築する (scales は [`resolve_cli_scales`])。
fn build_synthesis_params(
    cli: &Cli,
    config: &VoiceConfig,
    speaker_emb: Option<Vec<f32>>,
) -> Result<SynthesisParams> {
    Ok(SynthesisParams {
        phoneme_silence: parse_phoneme_silence(&cli.phoneme_silence)?,
        speaker_id: cli.speaker,
        language_override: cli_language(cli).map(str::to_string),
        speaker_embedding: speaker_emb,
        sentence_silence: f32_as_decimal_f64(cli.sentence_silence),
        ..Default::default()
    }
    .with_scales(resolve_cli_scales(cli, config)))
}

/// `--text` の合成結果から音素タイミングを組み立てる。モデルが durations を
/// 返さないときは `None`。
/// Why a synthesis has no durations (so no phoneme timing): the engine's
/// `piper-plus: durations: wrong-dtype (...)` warning, `missing` for a graph
/// without a durations output, else `unavailable` (an SSML synthesis joins
/// segments and has no aligned durations).
fn durations_unavailable(engine: &OnnxEngine) -> String {
    if let Some(warning) = engine.last_durations_warning() {
        warning.to_string()
    } else if !engine.capabilities().has_duration_output {
        "piper-plus: durations: missing (the model has no durations output)".to_string()
    } else {
        "piper-plus: durations: unavailable (this synthesis has no aligned durations)".to_string()
    }
}

fn text_timing(
    result: &piper_plus::SynthesisResult,
    config: &piper_plus::config::VoiceConfig,
) -> Result<Option<piper_plus::timing::TimingResult>> {
    let phoneme_id_map = &config.phoneme_id_map;
    let Some(ref durations) = result.durations else {
        return Ok(None);
    };
    // 音素名は config の phoneme_id_map から逆引きする (issue #656)。以前は
    // `ph_0`, `ph_1`, ... という連番プレースホルダを出していたため、timing
    // 出力から音素を識別できず lip-sync 等の用途で使えなかった。
    //
    // ID 列は `result.phoneme_ids` (実際に推論へ渡したもの) を使う。
    // `phonemize_to_ids(text)` を再実行して対応付けるのは誤りで、Strategy C が
    // 10 文字以下のテキストを `<break time="300ms"/>` で SSML ラップするため
    // 合成に使う音素列がテキスト由来のものと別物になる (実測: "Sol" で ID 11 個に
    // 対し durations 111 個)。Strategy A の padding も前方に pad を挿入して
    // index をずらす。
    let (tokens, resolved) = piper_plus::timing::resolve_timing_tokens(
        result.phoneme_ids.as_deref(),
        durations.len(),
        phoneme_id_map,
        None,
    );
    if !resolved {
        // 長さが合わないなら対応が取れない。誤った音素名を出すより
        // プレースホルダのほうが害が小さい。
        tracing::warn!(
            "phoneme id count ({:?}) differs from durations ({}); \
             falling back to positional labels because the \
             id-to-duration alignment cannot be trusted",
            result.phoneme_ids.as_deref().map(<[i64]>::len),
            durations.len()
        );
    }
    let mut timing = piper_plus::timing::durations_to_timing(
        durations,
        &tokens,
        result.sample_rate,
        // Frames are audio.hop_size samples long, as in the trims (#1084).
        config.audio.resolved_hop_size() as usize,
    )?;
    // PAD / BOS / EOS の entry を落とす (contract [calculation.special_ids])。
    // walk の後に掛けるので残った entry の位置は動かない。
    if let Some(ids) = result.phoneme_ids.as_deref() {
        piper_plus::timing::drop_special_id_entries(&mut timing, ids);
    }
    // total は「呼び出し元が受け取るストリームの長さ」。cursor の合計ではない —
    // cursor は trim された padding / EOS 区間も数えるため、実 WAV を超過する
    // (実測 105.3%)。C++ は #662 で、Python は #660 で同じ基準に移っている。
    timing.total_duration_ms = result.audio.len() as f64 / f64::from(result.sample_rate) * 1000.0;
    // Strategy C prepends silence to the AUDIO, so every entry sits that much
    // later in the stream the caller receives. durations describe the
    // synthesized speech only, so the shift has to be applied here or
    // short-text timing reads 300 ms early (#694 introduced the padding; this
    // keeps the timestamps pointing at the delivered WAV). total は上で
    // result.audio から取っており、その audio には Strategy C の前後無音が
    // 既に含まれるので、offset は足さない (足すと 300 ms の二重計上になる)。
    let offset_ms = result.leading_silence_seconds * 1000.0;
    if offset_ms > 0.0 {
        for entry in &mut timing.phonemes {
            entry.start_ms += offset_ms;
            entry.end_ms += offset_ms;
        }
    }
    Ok(Some(timing))
}

/// 音素タイミングを `format` (json, tsv, srt) の文字列にする。
fn format_timing(timing: &piper_plus::timing::TimingResult, format: &str) -> Result<String> {
    Ok(match format {
        "json" => timing.to_json()?,
        "tsv" => timing.to_tsv(),
        "srt" => timing.to_srt(),
        _ => anyhow::bail!(
            "Unknown timing format: '{}'. Use json, tsv, or srt.",
            format
        ),
    })
}

/// The `--output-timing` / `--timing` text: the `--timing-format` rendering,
/// JSON with a newline at the end as the Go / C# CLIs write it.
fn timing_text(timing: &piper_plus::timing::TimingResult, format: &str) -> Result<String> {
    let mut data = format_timing(timing, format)?;
    if format == "json" {
        data.push('\n');
    }
    Ok(data)
}

/// `--output-timing PATH` の書き出し (`docs/spec/output-file-contract.toml`
/// `[timing]`)。WAV を書いた後に呼ぶ。std デバイス名 (`-`、`/dev/stdout` など)
/// は開かずにその fd へ、ほかのパスは [`output::write_path`] で書く。
fn write_timing_output(path: &str, text: &str, format: &str) -> Result<()> {
    output::write_output(output::Subsystem::Timing, path, text.as_bytes())?;
    if output::std_stream(path).is_none() {
        tracing::info!("Wrote phoneme timing ({}): {}", format, path);
    }
    Ok(())
}

/// Writes one WAV to `path` (`docs/spec/output-file-contract.toml`): the
/// header with the data length computed first, then the samples, in order
/// with no seek. A std device name goes to that fd; any other path is opened
/// after the synthesis (create, truncate; a symlink followed, the mode and
/// hard links kept) and its parent is not created. Logs `Wrote:` for a
/// regular path only (nothing else goes to a std stream that holds the WAV).
fn write_wav_output(
    subsystem: output::Subsystem,
    path: &str,
    sample_rate: u32,
    audio_data: &[i16],
) -> Result<()> {
    let bytes = audio::wav_bytes(sample_rate, audio_data).map_err(|e| {
        anyhow::Error::new(output::OutputError::new(
            subsystem,
            "write-failed",
            path,
            e.to_string(),
        ))
    })?;
    output::write_output(subsystem, path, &bytes)?;
    if output::std_stream(path).is_none() {
        tracing::info!("Wrote: {}", path);
    }
    Ok(())
}

/// A failed write of the CLI's own stdout (`--streaming`, `--output-raw`):
/// a reader that went away is [`output::StreamClosed`] (exit 0, no
/// message), any other failure an error.
fn stdout_write_error(e: piper_plus::PiperError) -> anyhow::Error {
    match e {
        piper_plus::PiperError::AudioOutput(io) => {
            output::stream_write_error(output::Subsystem::File, "-", io)
        }
        other => anyhow::Error::new(other).context("Failed to write raw PCM to stdout"),
    }
}

/// Where a JSONL line's WAV goes, and the subsystem of its error line: a
/// file in `--output-dir` (the line's `output_file`, else `<index>.wav`),
/// else `--output-file`, else the line's `output_file` as given, else
/// `<index>.wav` in the working directory. A std device name (`-`,
/// `/dev/stdout`, ...) given by `--output-file` or the line is written to
/// that fd by [`write_wav_output`].
fn jsonl_output_path(
    directory: Option<&std::path::Path>,
    file: Option<&str>,
    record: Option<&str>,
    index: u64,
) -> (output::Subsystem, String) {
    if let Some(directory) = directory {
        let name = record
            .map(str::to_string)
            .unwrap_or_else(|| format!("{index}.wav"));
        return (
            output::Subsystem::Dir,
            directory.join(name).display().to_string(),
        );
    }
    if let Some(file) = file {
        return (output::Subsystem::File, file.to_string());
    }
    (
        output::Subsystem::File,
        record
            .map(str::to_string)
            .unwrap_or_else(|| format!("{index}.wav")),
    )
}

/// 利用条件のあるモデルの案内を stderr に 1 プロセス 1 回だけ表示する
/// (docs/reference/model-resolution.md §9)。`--quiet` では消さず、
/// `PIPER_PLUS_DISABLE_MODEL_NOTICE` が `1`/`true`/`yes` のときだけ消す。
/// `inputs` (モデル名・パス・URL) のどれかが案内対象なら表示する。
fn print_model_notice_once(inputs: &[&str]) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static SHOWN: AtomicBool = AtomicBool::new(false);

    let Some(lines) = inputs
        .iter()
        .find_map(|input| piper_plus::model_download::model_notice(input))
    else {
        return;
    };
    if piper_plus::model_download::model_notice_disabled() {
        return;
    }
    // stderr holds the audio or the timing: no notice there.
    if stderr_reserved() {
        return;
    }
    if SHOWN.swap(true, Ordering::SeqCst) {
        return;
    }
    for line in lines {
        eprintln!("{line}");
    }
    eprintln!("{}", piper_plus::model_download::MODEL_NOTICE_FOOTER);
}

/// Whether a RUST_LOG value has a directive for the `ort` target (`ort`,
/// `ort=debug`, `ort::logging=info`), which then keeps ONNX Runtime's log.
fn rust_log_names_ort(rust_log: Option<&str>) -> bool {
    rust_log.is_some_and(|value| {
        value.split(',').any(|directive| {
            let target = directive.trim().split('=').next().unwrap_or("");
            target == "ort" || target.starts_with("ort::")
        })
    })
}

/// Environment variable that overrides the model directory
/// (`cache_directory.env_override` in `test/model_resolution_vectors.json`).
const MODEL_DIR_ENV: &str = "PIPER_PLUS_MODEL_DIR";

/// Model directory from `--model-dir`, else from [`MODEL_DIR_ENV`].
/// `None` falls back to `model_download::default_model_dir`.
fn resolve_model_dir_arg(
    cli_model_dir: Option<PathBuf>,
    env: impl Fn(&str) -> Option<String>,
) -> Option<PathBuf> {
    cli_model_dir.or_else(|| env(MODEL_DIR_ENV).map(PathBuf::from))
}

/// Prefix of every CLI error line (`docs/spec/onnx-io-signature.toml`
/// `[runtime_feed.cli]` `error_line_prefix`).
const ERROR_LINE_PREFIX: &str = "piper-plus: ";

/// Subsystems whose error line is printed as it is, with no outer context
/// (`docs/spec/output-file-contract.toml` `[error_line]`).
const BARE_ERROR_SUBSYSTEMS: &[&str] = &[
    "output-file: ",
    "output-dir: ",
    "output-timing: ",
    "inference: ",
];

/// The one stderr line a failed run ends with (`[runtime_feed.cli]`): it
/// starts with `piper-plus: `, has no newline, and no `Error:` / `Caused by:`
/// chain or backtrace.
///
/// When an error in the chain carries a contract code
/// (`piper-plus: output: wrong-dtype ...`,
/// `piper-plus: speaker_embedding: wrong-dim ...`,
/// `piper-plus: speaker_id: wrong-dtype ...`, ...), the line starts with that
/// message and the outer contexts follow in brackets. Any other error is the
/// chain joined with `: ` after the prefix.
fn error_line(err: &anyhow::Error) -> String {
    let mut messages: Vec<String> = Vec::new();
    for message in err.chain().map(|e| e.to_string()) {
        // A PiperError that wraps another error shows the inner message too.
        if messages.last().is_some_and(|prev| prev.ends_with(&message)) {
            continue;
        }
        messages.push(message);
    }
    let line = match messages.iter().position(|m| m.contains(ERROR_LINE_PREFIX)) {
        Some(idx) => {
            let message = &messages[idx];
            let coded = &message[message.find(ERROR_LINE_PREFIX).unwrap_or(0)..];
            // The output file contract's lines end with their `(...)`
            // (`docs/spec/output-file-contract.toml` `[error_line]` regex):
            // no outer context after them.
            let bare = BARE_ERROR_SUBSYSTEMS
                .iter()
                .any(|subsystem| coded[ERROR_LINE_PREFIX.len()..].starts_with(subsystem));
            if idx == 0 || bare {
                coded.to_string()
            } else {
                format!("{coded} [{}]", messages[..idx].join(": "))
            }
        }
        None => format!("{ERROR_LINE_PREFIX}{}", messages.join(": ")),
    };
    line.replace(['\r', '\n'], " ")
}

/// `--model` given as a path (it has a path separator or ends with `.onnx`)
/// that names no file: `piper-plus: model: missing (<path>: ...)`. A model
/// name or alias is resolved by `resolve_model_path`.
fn check_model_path(model: &Path) -> Result<()> {
    let text = model.to_string_lossy();
    let path_like = text.contains('/')
        || text.contains(std::path::MAIN_SEPARATOR)
        || text.to_ascii_lowercase().ends_with(".onnx");
    if path_like && !text.contains("://") && std::fs::metadata(model).is_err() {
        anyhow::bail!(
            "piper-plus: model: missing ({}: no such file)",
            model.display()
        );
    }
    Ok(())
}

/// A file the CLI reads, checked before it is used:
/// `piper-plus: <field>: missing (<path>: <OS error>)` when there is no file.
fn check_input_file(field: &str, path: &Path) -> Result<()> {
    match std::fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            anyhow::bail!("piper-plus: {field}: missing ({}: {e})", path.display())
        }
        _ => Ok(()),
    }
}

/// Find and read config.json (`docs/spec/inference-input-contract.toml`
/// `[config_file]`): `--config` (or `PIPER_PLUS_DEFAULT_CONFIG`) when given,
/// else `<model>.onnx.json`, else `config.json` beside the model.
///
/// - no file at the given path, or none beside the model:
///   `piper-plus: config: missing (...)`;
/// - a path that exists but cannot be read (a directory, no permission):
///   `piper-plus: config: unreadable (<path>: <OS error>)`.
fn load_cli_config(model_path: &Path, config_arg: Option<&Path>) -> Result<(PathBuf, VoiceConfig)> {
    let config_path = match config_arg {
        Some(path) => path.to_path_buf(),
        None => config::VoiceConfig::resolve_config_path(model_path, None).map_err(|_| {
            anyhow::anyhow!(
                "piper-plus: config: missing (no {} or config.json beside {}; pass --config)",
                model_path.with_extension("onnx.json").display(),
                model_path.display()
            )
        })?,
    };
    let content = std::fs::read_to_string(&config_path).map_err(|e| {
        let code = if e.kind() == std::io::ErrorKind::NotFound {
            "missing"
        } else {
            "unreadable"
        };
        anyhow::anyhow!(
            "piper-plus: config: {code} ({}: {e})",
            config_path.display()
        )
    })?;
    tracing::info!("Config: {}", config_path.display());
    // The contract line as it is (`[config_file]`): invalid-json carries the
    // path inside its `(...)`, wrong-dtype / out-of-range after it.
    let voice_config = VoiceConfig::from_json_str_at(&content, Some(&config_path))?;
    Ok((config_path, voice_config))
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        // The reader of a std stream went away (EPIPE): stop, no message,
        // exit 0 (`docs/spec/output-file-contract.toml` `[std_device]`).
        Err(err) if err.chain().any(|e| e.is::<output::StreamClosed>()) => {
            std::process::ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{}", error_line(&err));
            std::process::ExitCode::FAILURE
        }
    }
}

/// Set when `--output-file` or `--output-timing` names stderr: nothing else
/// is written there (`docs/spec/output-file-contract.toml` `[std_device]`
/// nothing_else_on_that_stream): no log line, no model notice, no warning.
/// The error line a failed run ends with is still printed.
static STDERR_RESERVED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn stderr_reserved() -> bool {
    STDERR_RESERVED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `--output-file` or `--output-timing` names the process's stderr.
/// A JSONL line's `output_file` is not known at start and is not looked at.
fn output_names_stderr(cli: &Cli) -> bool {
    [cli.output_file.as_deref(), cli.output_timing.as_deref()]
        .into_iter()
        .flatten()
        .any(|path| output::std_stream(path) == Some(output::StdStream::Stderr))
}

fn run() -> Result<()> {
    let mut cli = Cli::parse();
    if output_names_stderr(&cli) {
        STDERR_RESERVED.store(true, std::sync::atomic::Ordering::Relaxed);
        // `--quiet` turns the log and the language warnings off.
        cli.quiet = true;
    }
    let cli = cli;

    if cli.stream && !stderr_reserved() {
        eprintln!("warning: --stream is deprecated; use --streaming instead");
    }
    // --streaming の出力は stdout の raw PCM だけ。利用者が明示した出力
    // フラグは黙って無視せず、モデルを読む前に止める (Issue #1089 規則 5)。
    if let Some(flag) = streaming_conflicting_flag(&cli) {
        anyhow::bail!("--streaming cannot be combined with {flag}; it writes raw PCM to stdout");
    }

    if !cli.phoneme_silence.is_empty() && cli.timing.is_some() {
        anyhow::bail!(
            "--phoneme-silence cannot be combined with --timing; segmented synthesis has no aligned timing output"
        );
    }
    if !cli.phoneme_silence.is_empty() && cli.output_timing.is_some() {
        anyhow::bail!(
            "--phoneme-silence cannot be combined with --output-timing; segmented synthesis has no aligned timing output"
        );
    }

    // Apply environment variable defaults
    let model_arg = cli.model.clone().or_else(|| {
        std::env::var("PIPER_PLUS_DEFAULT_MODEL")
            .ok()
            .map(PathBuf::from)
    });

    let config_arg = cli.config.clone().or_else(|| {
        std::env::var("PIPER_PLUS_DEFAULT_CONFIG")
            .ok()
            .map(PathBuf::from)
    });

    let model_dir_arg =
        resolve_model_dir_arg(cli.model_dir.clone(), |name| std::env::var(name).ok());

    // ログ初期化
    let env_filter = if cli.quiet {
        "off"
    } else if cli.debug {
        "debug"
    } else {
        "info"
    };
    let mut filter = if stderr_reserved() {
        // A user's RUST_LOG does not bring the log back onto the audio.
        tracing_subscriber::EnvFilter::new("off")
    } else {
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(env_filter))
    };
    if cli.output_timing.is_some() || cli.timing.is_some() {
        // The timing output reports why there are no durations in its own
        // line ("...; no timing written to PATH"): the engine's durations
        // warning would be a second line for the same thing.
        filter = filter.add_directive(
            format!("{}=off", piper_plus::engine::DURATIONS_WARNING_TARGET)
                .parse()
                .expect("static directive"),
        );
    }
    // `--language` on a model without a language_id_map: the CLI prints its
    // own warning once, before the model loads (every input mode); the
    // library's once-per-voice warning would be a second line for the same
    // thing (`docs/spec/cli-flag-contract.toml` `[language_resolution]`
    // library_no_map_warning).
    filter = filter.add_directive(
        format!("{}=off", piper_plus::voice::NO_LANGUAGE_MAP_WARNING_TARGET)
            .parse()
            .expect("static directive"),
    );
    if !rust_log_names_ort(std::env::var("RUST_LOG").ok().as_deref()) {
        // ONNX Runtime's own log lines (the ort crate's `ort::logging`
        // tracing events: up to 965 INFO lines on a default run) do not reach
        // stderr; an ORT error reaches the user once, as the CLI's line
        // (`docs/spec/output-file-contract.toml` `[ort_log]`). Every session
        // (the model and the speaker encoder) logs through this filter. A
        // RUST_LOG that names the `ort` target keeps them for debugging.
        filter = filter.add_directive("ort=off".parse().expect("static directive"));
    }
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    // --list-devices: デバイス一覧表示 (モデル不要)
    if cli.list_devices {
        let devices = piper_plus::device::enumerate_devices();
        println!("Available devices:");
        for dev in devices {
            println!("  {}", dev);
        }
        return Ok(());
    }

    // --list-models: モデル一覧表示 (モデル不要)
    if let Some(ref lang_filter) = cli.list_models {
        let models = piper_plus::model_download::builtin_registry();
        println!("Available models:");
        for model in models {
            if !lang_filter.is_empty() && !model.language.contains(lang_filter.as_str()) {
                continue;
            }
            println!(
                "  {} ({}) - {}",
                model.name, model.language, model.description
            );
        }
        return Ok(());
    }

    // --download-model: モデルダウンロード (モデル不要)
    if let Some(ref model_name) = cli.download_model {
        let model_info = piper_plus::model_download::find_model(model_name).ok_or_else(|| {
            anyhow::anyhow!(
                "Model '{}' not found. Use --list-models to see available models.",
                model_name
            )
        })?;
        print_model_notice_once(&[model_name.as_str(), model_info.model_url.as_str()]);

        let dest_dir = model_dir_arg
            .clone()
            .unwrap_or_else(piper_plus::model_download::default_model_dir);

        eprintln!(
            "Downloading model: {} to {}",
            model_name,
            dest_dir.display()
        );

        let (model_path, config_path) = piper_plus::model_download::download_model(
            model_info,
            &dest_dir,
            Some(Box::new(|progress| {
                if let Some(pct) = progress.percentage {
                    eprint!("\r  Downloading... {:.1}%", pct);
                } else {
                    eprint!("\r  Downloading... {} KB", progress.bytes_downloaded / 1024);
                }
            })),
        )
        .context("Failed to download model")?;

        eprintln!();
        eprintln!("Model saved to: {}", model_path.display());
        eprintln!("Config saved to: {}", config_path.display());
        return Ok(());
    }

    // --text と --batch の排他チェック
    if cli.text.is_some() && cli.batch.is_some() {
        anyhow::bail!("--text and --batch are mutually exclusive");
    }

    // --output-timing は --text の一括合成でだけ書ける。ほかの入力では
    // 黙って無視せず、モデルを読む前に止める (--streaming は上で拒否済み)。
    if cli.output_timing.is_some() && cli.text.is_none() {
        anyhow::bail!(
            "--output-timing is only supported with --text (not with --streaming, --batch or JSONL stdin)"
        );
    }

    // `--reference-audio` と `--speaker-embedding` はどちらも埋め込みを決める
    // ので排他 (model 読み込みより前に fail-fast)。`--speaker` はどちらとも
    // 併用でき、sid を宣言するグラフには両方を渡す
    // (`docs/spec/cli-flag-contract.toml` `[speaker_resolution]`
    // speaker_with_embedding、`docs/spec/onnx-io-signature.toml` `[runtime_feed]`)。
    if cli.reference_audio.is_some() && cli.speaker_embedding.is_some() {
        anyhow::bail!("--reference-audio and --speaker-embedding are mutually exclusive");
    }

    // --noise-scale / --length-scale / --noise-w の範囲検査 (#1084、
    // `docs/spec/inference-input-contract.toml` [scales])。model 読み込みより
    // 前に止める。JSONL の行は scale を持たないので、ここで全経路を覆う。
    // エラー文は `piper-plus: scales: <code>` で始める (`invalid argument: ` を付けない)。
    // ここで見るのは明示したフラグだけ (省いたものは既定値で埋めて検査する)。
    // 省いたフラグを config.json の inference 節から取った値 (#1071) は、
    // 合成の入口 (`PiperVoice` / `OnnxEngine::synthesize`) が推論前に検査する。
    let explicit =
        piper_plus::config::resolve_scales(None, cli.noise_scale, cli.length_scale, cli.noise_w);
    piper_plus::scales::validate_scales(
        explicit.noise_scale,
        explicit.length_scale,
        explicit.noise_w,
    )
    .map_err(|e| match e {
        piper_plus::PiperError::InvalidArgument { reason } => anyhow::anyhow!(reason),
        other => anyhow::anyhow!(other),
    })?;

    // --model は standalone コマンド以外では必須 (env: PIPER_PLUS_DEFAULT_MODEL)
    // ファイルパス、モデル名、エイリアスのいずれかで指定可能
    let model_path = {
        let model_str = model_arg.as_ref().ok_or_else(|| {
            anyhow::anyhow!("--model is required for synthesis (or set PIPER_PLUS_DEFAULT_MODEL env var). Only --list-devices, --list-models, and --download-model work without it.")
        })?;
        let model_str = model_str.to_string_lossy();
        // パスの形 (区切り文字を含む / .onnx で終わる) でファイルが無ければ、
        // モデル名として探さずに `piper-plus: model: missing` で止める
        // (`docs/spec/inference-input-contract.toml` `[model_file]`)。
        check_model_path(model_arg.as_deref().unwrap_or(Path::new("")))?;
        // 入力 (名前・パス・URL) で判定し、解決後のファイル名でも判定する
        // (部分一致や説明一致で解決したときもファイル名で拾うため)。
        print_model_notice_once(&[&model_str]);
        // No file and no model of that name: `piper-plus: model: missing`.
        let resolved =
            piper_plus::model_download::resolve_model_path(&model_str, model_dir_arg.as_deref())
                .map_err(|e| match e {
                    piper_plus::PiperError::ModelLoad(message) if message.contains("not found") => {
                        anyhow::anyhow!("piper-plus: model: missing ({model_str}: {message})")
                    }
                    other => anyhow::Error::new(other).context("Failed to resolve model"),
                })?;
        print_model_notice_once(&[&resolved.to_string_lossy()]);
        resolved
    };

    // config.json 検出 (env: PIPER_PLUS_DEFAULT_CONFIG) と読み込み。無い・
    // 読めないは `piper-plus: config: missing` / `unreadable` の 1 行
    // (`docs/spec/inference-input-contract.toml` `[config_file]`)。
    let (config_path, voice_config) = load_cli_config(&model_path, config_arg.as_deref())?;

    tracing::info!(
        "Model: speakers={}, languages={}, type={:?}",
        voice_config.num_speakers,
        voice_config.num_languages,
        voice_config.phoneme_type,
    );

    // --speaker の範囲 (`docs/spec/cli-flag-contract.toml` `[speaker_resolution]`):
    // 負の ID と、num_speakers > 1 のときの num_speakers 以上は、モデルを読む前に
    // `piper-plus: speaker_id: out-of-range` で止める (全入力モード)。
    if let Some(sid) = cli.speaker {
        voice_config.check_speaker_id(sid)?;
    }

    // --text / --batch はテキストを phoneme_id_map で ID にする: 無ければ
    // モデルを読む前に `piper-plus: config: missing-field` で止める。
    if (cli.text.is_some() || cli.batch.is_some())
        && !cli.test_mode
        && voice_config.phoneme_id_map.is_empty()
    {
        anyhow::bail!(
            "piper-plus: config: missing-field ({}: phoneme_id_map is missing; --text and --batch \
             need it)",
            config_path.display()
        );
    }

    // 出力ディレクトリ作成
    // (`docs/spec/output-file-contract.toml` `[output_dir]`: 親ごと作る。
    // ファイルがあれば `piper-plus: output-dir: not-a-directory`)
    if let Some(ref dir) = cli.output_dir {
        output::create_output_dir(dir)?;
    }

    // --output-file が std デバイス名 (`-`、POSIX の `/dev/stdout` など) なら
    // 開かずにその fd へ書く (`[std_device]`)。
    let output_to_std = cli
        .output_file
        .as_deref()
        .filter(|path| output::std_stream(path).is_some());

    // --language バリデーション: モデルを読む前に、すべての入力モード
    // (--text / --streaming / --batch / JSONL) で同じ規則を当てる (Issue #1019)。
    match resolve_cli_language(cli_language(&cli), &voice_config)? {
        LanguageChoice::Auto => tracing::info!("Language: auto-detect (from phonemizer)"),
        LanguageChoice::Mapped { code, id } => {
            tracing::info!("Language override: {} (lid={})", code, id)
        }
        LanguageChoice::Unmapped { code } => {
            if !cli.quiet {
                eprintln!("{}", no_language_map_warning(&code, &voice_config));
            }
        }
    }

    // --phoneme-silence パース
    let phoneme_silence_map = parse_phoneme_silence(&cli.phoneme_silence)?;
    if cli.sentence_silence != 0.2 {
        tracing::info!("Sentence silence: {:.3}s", cli.sentence_silence);
    }

    // --- Voice cloning: resolve speaker embedding ---
    // 排他チェックは早期に main() 入口で完了済み (model 読み込み前 fail-fast)。
    // ここではエンコーダーモデル必須チェックのみ。
    if cli.reference_audio.is_some() && cli.speaker_encoder_model.is_none() {
        anyhow::bail!("--speaker-encoder-model is required when using --reference-audio");
    }

    // A `--speaker-embedding` file is read here, before the model, so a
    // missing or unreadable file stops the run with one line
    // (`[speaker_embedding.file]`); its values are fitted to the model's
    // width once it is loaded ([`cli_speaker_embedding_for_model`]).
    let speaker_emb: Option<Vec<f32>> = if let Some(ref emb_path) = cli.speaker_embedding {
        Some(read_speaker_embedding_values(emb_path)?)
    } else if let Some(ref ref_audio) = cli.reference_audio {
        let enc_model = cli.speaker_encoder_model.as_ref().unwrap();
        // 参照音声を先に、次にエンコーダーを見る: 無ければ
        // `piper-plus: speaker_audio: missing` / `speaker_encoder: missing`
        // (`docs/spec/inference-input-contract.toml` `[speaker_audio]`)。
        check_input_file("speaker_audio", ref_audio)?;
        check_input_file("speaker_encoder", enc_model)?;
        tracing::info!("Loading speaker encoder: {}", enc_model.display());
        let mut encoder = piper_plus::speaker_encoder::SpeakerEncoder::new(enc_model)
            .context("Failed to load speaker encoder model")?;
        let emb = encoder
            .encode_file(ref_audio)
            .context("Failed to encode reference audio")?;
        tracing::info!(
            "Extracted speaker embedding: {} dimensions from {}",
            emb.len(),
            ref_audio.display()
        );
        Some(emb)
    } else {
        None
    };

    if cli.streaming() {
        // --streaming: --text / --batch / JSONL stdin を 1 単位ずつ合成して
        // raw PCM を stdout に書く
        return run_streaming(
            &cli,
            &model_path,
            config_arg.as_deref(),
            &voice_config,
            speaker_emb,
        );
    }

    if let Some(ref batch_path) = cli.batch {
        // --batch モード: テキストファイルから1行ずつ読み込み合成
        let mut voice = PiperVoice::load(&model_path, config_arg.as_deref(), &cli.device)
            .context("Failed to initialize PiperVoice")?;

        // ORT warmup: JIT 最適化キャッシュを温める (失敗は非致命的)
        if !cli.no_warmup {
            tracing::info!("Warming up ORT session...");
            if let Err(e) = voice.warmup(piper_plus::DEFAULT_WARMUP_RUNS) {
                tracing::warn!("Warmup failed (non-fatal): {}", e);
            }
        }

        let custom_dict = load_custom_dict(&cli.custom_dicts);

        let content = std::fs::read_to_string(batch_path)
            .with_context(|| format!("Failed to read batch file: {}", batch_path.display()))?;

        let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.is_empty() {
            anyhow::bail!("Batch file is empty: {}", batch_path.display());
        }

        let output_dir = cli
            .output_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--output-dir is required for --batch mode"))?;

        tracing::info!(
            "Batch mode: {} lines from {}",
            lines.len(),
            batch_path.display()
        );

        let speaker_emb =
            cli_speaker_embedding_for_model(&cli, speaker_emb, voice.engine().capabilities());
        let params = build_synthesis_params(&cli, voice.config(), speaker_emb)?;
        for (i, line) in lines.iter().enumerate() {
            let idx = i + 1;
            let text_to_synth = if let Some(ref dict) = custom_dict {
                let modified = dict.apply_to_text(line);
                if modified != *line {
                    tracing::debug!("Custom dict: \"{}\" -> \"{}\"", line, modified);
                }
                modified
            } else {
                line.to_string()
            };
            let result = voice
                .synthesize_with_params(&text_to_synth, &params)
                .with_context(|| format!("Synthesis failed for line {}", idx))?;

            // --sentence-silence: 文末に無音を追加
            let sample_rate = result.sample_rate;
            let audio_seconds = result.audio_seconds;
            let infer_seconds = result.infer_seconds;
            let rtf = result.real_time_factor();
            let mut audio_data = result.audio;
            append_sentence_silence(
                &mut audio_data,
                sample_rate,
                cli.sentence_silence,
                &text_to_synth,
            );

            let filename = format!("{:04}.wav", idx);
            let path = output_dir.join(&filename);
            write_wav_output(
                output::Subsystem::Dir,
                &path.display().to_string(),
                sample_rate,
                &audio_data,
            )?;

            tracing::info!(
                "Batch [{}/{}]: {:.3}s audio, {:.3}s infer, RTF={:.3} -> {}",
                idx,
                lines.len(),
                audio_seconds,
                infer_seconds,
                rtf,
                path.display(),
            );
        }

        tracing::info!("Batch complete: {} files written", lines.len());
    } else if let Some(text) = &cli.text {
        // --text モード: PiperVoice でテキストから直接音声合成
        let mut voice = PiperVoice::load(&model_path, config_arg.as_deref(), &cli.device)
            .context("Failed to initialize PiperVoice")?;

        // ORT warmup: JIT 最適化キャッシュを温める (失敗は非致命的)
        if !cli.no_warmup && !cli.test_mode {
            tracing::info!("Warming up ORT session...");
            if let Err(e) = voice.warmup(piper_plus::DEFAULT_WARMUP_RUNS) {
                tracing::warn!("Warmup failed (non-fatal): {}", e);
            }
        }

        let custom_dict = load_custom_dict(&cli.custom_dicts);

        // 通常の --text モード (一括合成)
        let text_to_synth = if let Some(ref dict) = custom_dict {
            let modified = dict.apply_to_text(text);
            if modified != *text {
                tracing::debug!("Custom dict: \"{}\" -> \"{}\"", text, modified);
            }
            modified
        } else {
            text.to_string()
        };

        // --test-mode: phoneme IDs のみ出力して終了 (ONNX 推論スキップ)
        if cli.test_mode {
            let ids = voice
                .phonemize_to_ids_with_language(&text_to_synth, cli_language(&cli))
                .context("Failed to phonemize text")?;
            let json = serde_json::to_string(&ids).context("Failed to serialize phoneme IDs")?;
            println!("{}", json);
            return Ok(());
        }

        let speaker_emb =
            cli_speaker_embedding_for_model(&cli, speaker_emb, voice.engine().capabilities());
        let params = build_synthesis_params(&cli, voice.config(), speaker_emb)?;
        let result = voice
            .synthesize_with_params(&text_to_synth, &params)
            .context("Failed to synthesize text")?;

        tracing::info!(
            "Synthesized: {:.3}s audio, {:.3}s infer, RTF={:.3}",
            result.audio_seconds,
            result.infer_seconds,
            result.real_time_factor(),
        );

        // Phoneme timing is taken from the synthesis now and written after
        // the WAV (`docs/spec/output-file-contract.toml` `[timing]`): a WAV
        // that cannot be written leaves no timing file, and an existing one
        // as it was.
        // The text is rendered here too, so a format error stops the run
        // before the WAV is written.
        let legacy_timing = match cli.timing {
            Some(ref format) => Some(match text_timing(&result, voice.config()) {
                Ok(Some(timing)) => Ok(Some(format!("{}\n", format_timing(&timing, format)?))),
                Ok(None) => Ok(None),
                Err(e) => Err(e),
            }),
            None => None,
        };
        let output_timing = match cli.output_timing {
            Some(ref path) => {
                let timing =
                    text_timing(&result, voice.config()).context("Timing extraction failed")?;
                let text = match timing {
                    Some(timing) => Some(timing_text(&timing, &cli.timing_format)?),
                    None => None,
                };
                Some((path, text))
            }
            None => None,
        };
        let no_durations = durations_unavailable(voice.engine());

        // --sentence-silence: 文末に無音を追加 (SSML はライブラリが足す)
        let sample_rate = result.sample_rate;
        let mut audio_data = result.audio;
        append_sentence_silence(
            &mut audio_data,
            sample_rate,
            cli.sentence_silence,
            &text_to_synth,
        );

        // 出力
        if cli.output_raw {
            audio::write_raw_to_stdout(&audio_data).map_err(stdout_write_error)?;
        } else if let Some(path) = output_to_std {
            write_wav_output(output::Subsystem::File, path, sample_rate, &audio_data)?;
        } else if let Some(ref dir) = cli.output_dir {
            let path = dir.join("output.wav");
            write_wav_output(
                output::Subsystem::Dir,
                &path.display().to_string(),
                sample_rate,
                &audio_data,
            )?;
        } else {
            // --output-file、無ければ output.wav
            let path = cli.output_file.as_deref().unwrap_or("output.wav");
            write_wav_output(output::Subsystem::File, path, sample_rate, &audio_data)?;
        }

        // --timing (非推奨): 音素タイミングを stderr に出力 (WAV の後)
        if let Some(timing) = legacy_timing {
            match timing {
                Ok(Some(text)) => output::write_std(
                    output::Subsystem::Timing,
                    output::StdStream::Stderr,
                    "/dev/stderr",
                    text.as_bytes(),
                )?,
                Ok(None) if !stderr_reserved() => {
                    eprintln!("{no_durations}; no timing written to stderr")
                }
                Ok(None) => {}
                Err(e) => tracing::warn!("Timing extraction failed: {}", e),
            }
        }

        // --output-timing: 音素タイミングをファイル (std デバイス名はその fd)
        // に書き出す。durations が使えなければ音声は書き、timing は作らず、
        // 警告 1 行で exit 0 (Go / C# / C++ と同じ)。
        if let Some((path, text)) = output_timing {
            match text {
                Some(text) => write_timing_output(path, &text, &cli.timing_format)?,
                // The durations line is not printed on a stderr that holds
                // the audio or the timing ([`stderr_reserved`]; the Go CLI
                // does the same).
                None if !stderr_reserved() => {
                    eprintln!("{no_durations}; no timing written to {path}")
                }
                None => {}
            }
        }
    } else {
        // JSONL stdin パイプライン (既存)
        let mut engine = OnnxEngine::load(&model_path, &voice_config, &cli.device)
            .context("Failed to load ONNX model")?;
        let speaker_emb = cli_speaker_embedding_for_model(&cli, speaker_emb, engine.capabilities());

        // ORT warmup: JIT 最適化キャッシュを温める (失敗は非致命的)
        if !cli.no_warmup {
            tracing::info!("Warming up ORT session...");
            if let Err(e) = engine.warmup(piper_plus::DEFAULT_WARMUP_RUNS) {
                tracing::warn!("Warmup failed (non-fatal): {}", e);
            }
        }

        let stdin = std::io::stdin();
        let mut reader = JsonlReader::new(stdin.lock());
        let mut utt_count = 0u64;
        let mut language_warned = false;

        while let Some(result) = reader.next() {
            // [JSONL line N] は stdin の物理行 (空の行も数える、
            // `docs/spec/inference-input-contract.toml` `[jsonl]`)。
            let line_number = reader.line_number();
            let mut utterance = result.with_context(|| jsonl_line_context(line_number))?;
            utt_count += 1;

            // output_file / language を先に取り出す (to_request が self を消費するため)
            let output_file = utterance.output_file.clone();
            let language = utterance.language.take();

            // SynthesisRequest 構築 (move semantics — clone を回避)。
            // 省いた scale フラグは config の inference 節 → 既定値で決める。
            let scales = resolve_cli_scales(&cli, &voice_config);
            let mut request =
                utterance.to_request(scales.noise_scale, scales.length_scale, scales.noise_w);

            // 行の speaker_id / speaker_embedding が CLI のフラグより優先する。
            // 行の null / キー無しのときだけフラグの値を使う
            // (`docs/spec/cli-flag-contract.toml` `[speaker_resolution]`
            // line_over_flag)。行の `[]` はフラグで打ち消さず wrong-dim。
            apply_cli_speaker(&mut request, cli.speaker, speaker_emb.as_ref());
            // 行をモデルに照らす (範囲外は推論の前にエラー)
            check_jsonl_request(
                &mut request,
                language.as_deref(),
                &voice_config,
                cli.quiet,
                &mut language_warned,
            )
            .with_context(|| jsonl_line_context(line_number))?;

            // 推論実行
            let synthesis = piper_plus::segments::synthesize_phoneme_silence(
                &request,
                &phoneme_silence_map,
                &voice_config.phoneme_id_map,
                voice_config.audio.sample_rate,
                |phrase| engine.synthesize(phrase),
            )
            .with_context(|| format!("Inference failed for utterance {}", utt_count))?;

            tracing::info!(
                "Utterance {}: {:.3}s audio, {:.3}s infer, RTF={:.3}",
                utt_count,
                synthesis.audio_seconds,
                synthesis.infer_seconds,
                synthesis.real_time_factor(),
            );

            // --sentence-silence: 文末に無音を追加
            let sample_rate = synthesis.sample_rate;
            let mut audio_data = synthesis.audio;
            append_silence(&mut audio_data, sample_rate, cli.sentence_silence);

            // 出力
            if let Some(path) = output_to_std {
                write_wav_output(output::Subsystem::File, path, sample_rate, &audio_data)?;
            } else {
                let (subsystem, output_path) = jsonl_output_path(
                    cli.output_dir.as_deref(),
                    cli.output_file.as_deref(),
                    output_file.as_deref(),
                    utt_count,
                );
                write_wav_output(subsystem, &output_path, sample_rate, &audio_data)?;
            }
        }

        if utt_count == 0 {
            tracing::warn!("No input received from stdin. Pipe JSONL data or use --text.");
        } else {
            tracing::info!("Processed {} utterances", utt_count);
        }
    }

    Ok(())
}

/// The CLI's speaker embedding as the loaded model gets it. Only a
/// `--speaker-embedding` file is fitted ([`fit_speaker_embedding_to_model`]);
/// a `--reference-audio` embedding, a JSONL line's `speaker_embedding` and the
/// public APIs keep their length, and the engine fails with
/// `piper-plus: speaker_embedding: wrong-dim` when it differs from the width.
fn cli_speaker_embedding_for_model(
    cli: &Cli,
    embedding: Option<Vec<f32>>,
    capabilities: &ModelCapabilities,
) -> Option<Vec<f32>> {
    match embedding {
        Some(values) if cli.speaker_embedding.is_some() => {
            Some(fit_speaker_embedding_to_model(values, capabilities))
        }
        other => other,
    }
}

/// Fit `--speaker-embedding` file values to a zero-shot model
/// (`docs/spec/inference-input-contract.toml` `[speaker_embedding.file]`):
/// one that declares `speaker_embedding` and no `speaker_embedding_mask`
/// ([`ModelCapabilities::is_zero_shot`]). A short file is padded with zeros
/// and a long one truncated to the width resolved at load
/// (`ModelCapabilities::speaker_embedding_dim`: the graph's static width, else
/// config.json `speaker_embedding_dim`), with a warning, as the Go / C# / C++
/// CLIs do. A model with `speaker_embedding_mask` (the v1.12 voice-cloning
/// exports and the Issue #426 fixture) gets the values unchanged, so a wrong
/// length fails with `wrong-dim` before the session runs.
fn fit_speaker_embedding_to_model(
    mut embedding: Vec<f32>,
    capabilities: &ModelCapabilities,
) -> Vec<f32> {
    let dim = capabilities.speaker_embedding_dim;
    if !capabilities.is_zero_shot() || dim == 0 || embedding.len() == dim {
        return embedding;
    }
    tracing::warn!(
        "Speaker embedding has {} values, expected {}; padding/truncating",
        embedding.len(),
        dim
    );
    embedding.resize(dim, 0.0);
    embedding
}

/// The values in a `--speaker-embedding` file, as read (before
/// [`fit_speaker_embedding_to_model`]).
fn read_speaker_embedding_values(path: &std::path::Path) -> Result<Vec<f32>> {
    // `docs/spec/inference-input-contract.toml` `[speaker_embedding.file]`:
    // a missing file is `file-not-found`; a file that cannot be read or
    // parsed (a directory, a broken `.npy`, raw data that is not a whole
    // number of float32 values, a file with no values) is `unreadable`.
    // One line each.
    let values = read_speaker_embedding_file(path)?;
    if values.is_empty() {
        anyhow::bail!(
            "piper-plus: speaker_embedding: unreadable ({}: the file has no values)",
            path.display()
        );
    }
    Ok(values)
}

/// The float32 values of a raw or `.npy` file, possibly none.
fn read_speaker_embedding_file(path: &std::path::Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| {
        let code = if e.kind() == std::io::ErrorKind::NotFound {
            "file-not-found"
        } else {
            "unreadable"
        };
        anyhow::anyhow!(
            "piper-plus: speaker_embedding: {code} ({}: {e})",
            path.display()
        )
    })?;

    if bytes.starts_with(b"\x93NUMPY") {
        return parse_npy_f32(&bytes).map_err(|e| {
            anyhow::anyhow!(
                "piper-plus: speaker_embedding: unreadable ({}: invalid .npy: {e:#})",
                path.display()
            )
        });
    }

    // Raw float32 little-endian: a whole number of 4-byte values.
    let (values, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        anyhow::bail!(
            "piper-plus: speaker_embedding: unreadable ({}: raw float32 data of {} bytes is not a multiple of 4)",
            path.display(),
            bytes.len()
        );
    }
    Ok(values.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Parse a NumPy `.npy` file into float32 values, as
/// `tests/fixtures/speaker_embedding/cases.json` pins it (Issue #1422):
/// format 1.0 / 2.0 / 3.0, `descr` `<f4` `>f4` `<f8` `>f8` (float64 is cast
/// to float32), values in C order (`fortran_order` only with at most one
/// dimension above 1), data shorter than `shape` is an error and bytes after
/// it are ignored.
fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    let major = *bytes.get(6).context("truncated .npy preamble")?;
    let (len_size, header_len) = match major {
        1 => {
            let b = bytes.get(8..10).context("truncated .npy preamble")?;
            (2, u16::from_le_bytes([b[0], b[1]]) as usize)
        }
        2 | 3 => {
            let b = bytes.get(8..12).context("truncated .npy preamble")?;
            (4, u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        }
        other => anyhow::bail!("unsupported .npy format version {other}"),
    };
    let header_start: usize = 8 + len_size;
    let data_start = header_start
        .checked_add(header_len)
        .context("truncated .npy header")?;
    let header = bytes
        .get(header_start..data_start)
        .context("truncated .npy header")?;
    let header = std::str::from_utf8(header).context(".npy header is not UTF-8")?;

    let descr = npy_header_value(header, "descr").context(".npy header has no descr")?;
    let descr = npy_quoted(descr).context(".npy header descr is not a string")?;
    let fortran_order = match npy_header_value(header, "fortran_order") {
        Some(v) if v.starts_with("True") => true,
        Some(v) if v.starts_with("False") => false,
        _ => anyhow::bail!(".npy header has no readable fortran_order"),
    };
    let shape = npy_header_value(header, "shape")
        .and_then(npy_shape)
        .context(".npy header has no readable shape")?;

    let (item_size, big_endian, is_f64) = match descr {
        "<f4" => (4, false, false),
        ">f4" => (4, true, false),
        "<f8" => (8, false, true),
        ">f8" => (8, true, true),
        other => anyhow::bail!("unsupported .npy dtype {other:?} (expected <f4, >f4, <f8 or >f8)"),
    };
    if fortran_order && shape.iter().filter(|&&d| d > 1).count() > 1 {
        anyhow::bail!(
            ".npy fortran_order True with shape {shape:?} is not supported \
             (at most one dimension above 1)"
        );
    }
    let count = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .context(".npy shape is too large")?;
    let need = count
        .checked_mul(item_size)
        .context(".npy shape is too large")?;
    let data = &bytes[data_start..];
    if data.len() < need {
        anyhow::bail!(
            "truncated .npy data: shape {shape:?} needs {need} bytes, file has {}",
            data.len()
        );
    }

    let values = data[..need]
        .chunks_exact(item_size)
        .map(|c| match (is_f64, big_endian) {
            (false, false) => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            (false, true) => f32::from_be_bytes([c[0], c[1], c[2], c[3]]),
            (true, false) => {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
            }
            (true, true) => {
                f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
            }
        })
        .collect();
    Ok(values)
}

/// The text after `'key':` in a `.npy` header dict, leading spaces trimmed.
fn npy_header_value<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    ['\'', '"'].iter().find_map(|q| {
        let pat = format!("{q}{key}{q}");
        let rest = &header[header.find(&pat)? + pat.len()..];
        Some(rest.trim_start().strip_prefix(':')?.trim_start())
    })
}

/// The leading quoted string of `s` (`'...'` or `"..."`).
fn npy_quoted(s: &str) -> Option<&str> {
    let q = s.chars().next().filter(|c| *c == '\'' || *c == '"')?;
    let rest = &s[1..];
    Some(&rest[..rest.find(q)?])
}

/// The leading `(d0, d1, ...)` tuple of `s`; `()` is a scalar.
fn npy_shape(s: &str) -> Option<Vec<usize>> {
    let inner = s.strip_prefix('(')?;
    let inner = &inner[..inner.find(')')?];
    inner
        .split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(|d| d.trim_end_matches('L').parse().ok())
        .collect()
}

#[cfg(test)]
mod tests {
    /// [`jsonl_stream_units`] against a config that bounds nothing (one
    /// speaker, no symbol count, three languages without a map).
    fn stream_units(line: &str, params: &SynthesisParams) -> Result<Vec<StreamUnit>> {
        let config = VoiceConfig::from_json_str(r#"{"num_languages": 3}"#)?;
        let mut warned = false;
        jsonl_stream_units(line, params, None, &config, true, &mut warned)
    }

    use super::*;
    use std::io::Write;

    /// `[runtime_feed.cli]`: one line, starting with `piper-plus: `; a coded
    /// message from inside the chain comes first, the contexts after it.
    #[test]
    fn error_line_is_one_line_starting_with_the_prefix() {
        let coded = anyhow::Error::new(piper_plus::PiperError::Inference(
            "piper-plus: output: wrong-dtype (output \"output\" is f16, expected f32)".into(),
        ))
        .context("Inference failed for utterance 1");
        assert_eq!(
            error_line(&coded),
            "piper-plus: output: wrong-dtype (output \"output\" is f16, expected f32) \
             [Inference failed for utterance 1]"
        );

        let wrong_dim = anyhow::Error::new(piper_plus::PiperError::InvalidArgument {
            reason:
                "piper-plus: speaker_embedding: wrong-dim (got 193 values, the model expects 192)"
                    .into(),
        });
        assert_eq!(
            error_line(&wrong_dim),
            "piper-plus: speaker_embedding: wrong-dim (got 193 values, the model expects 192)"
        );

        let plain = anyhow::anyhow!("first\nsecond").context("Failed to load ONNX model");
        let line = error_line(&plain);
        assert_eq!(line, "piper-plus: Failed to load ONNX model: first second");

        let json = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
        let line = error_line(&anyhow::Error::new(piper_plus::PiperError::from(json)));
        assert!(line.starts_with("piper-plus: JSON parse error: "), "{line}");
        assert!(!line.contains('\n'), "{line}");
    }

    /// `[runtime_feed.jsonl_ids]` on a `--streaming` JSONL `text` line: the
    /// ids are checked as on a `phoneme_ids` line.
    #[test]
    fn streaming_jsonl_text_line_checks_the_id_types() {
        let params = SynthesisParams::default();
        for (line, prefix) in [
            (
                r#"{"text": "One.", "speaker_id": "1"}"#,
                "piper-plus: speaker_id: wrong-dtype",
            ),
            (
                r#"{"text": "One.", "speaker_id": -1}"#,
                "piper-plus: speaker_id: out-of-range",
            ),
            (
                r#"{"text": "One.", "language_id": 1.5}"#,
                "piper-plus: language_id: wrong-dtype",
            ),
            (
                r#"{"phoneme_ids": [1, 2], "language_id": "1"}"#,
                "piper-plus: language_id: wrong-dtype",
            ),
        ] {
            let err = stream_units(line, &params).expect_err(line);
            let msg = error_line(&err);
            assert!(msg.starts_with(prefix), "{line}: {msg}");
        }
        let units = stream_units(r#"{"text": "One.", "speaker_id": null}"#, &params)
            .expect("null speaker_id");
        assert!(matches!(
            &units[0],
            StreamUnit::Text {
                speaker_id: None,
                ..
            }
        ));
    }

    /// `[language_resolution]` jsonl_language_code /
    /// no_map_unknown_text_code for a `--streaming` JSONL `text` line: the
    /// line's `"language"` is read like `--language` and carried to the
    /// synthesis of its sentences. With a map a code it lacks is
    /// unknown-language-code; without one a code a G2P reads warns once (the
    /// flag is set) and a code none reads (`xx`) is unknown-language-code.
    #[test]
    fn streaming_jsonl_text_line_language_follows_the_language_flag() -> TestResult {
        let params = SynthesisParams::default();
        let language_of = |units: &[StreamUnit]| -> Vec<Option<String>> {
            units
                .iter()
                .map(|unit| match unit {
                    StreamUnit::Text { language, .. } => language.clone(),
                    StreamUnit::Phonemes(_) => None,
                })
                .collect()
        };
        let mapped = VoiceConfig::from_json_str(r#"{"language_id_map": {"ja": 0, "en": 1}}"#)?;
        let map_less = VoiceConfig::from_json_str(r#"{"phoneme_type": "openjtalk"}"#)?;
        let run = |line: &str, config: &VoiceConfig, warned: &mut bool| {
            jsonl_stream_units(line, &params, None, config, true, warned)
        };

        let mut warned = false;
        let units = run(
            r#"{"text": "One. Two.", "language": "en"}"#,
            &mapped,
            &mut warned,
        )?;
        assert_eq!(
            language_of(&units),
            vec![Some("en".into()), Some("en".into())]
        );
        assert!(!warned, "a mapped code does not warn");
        let units = run(r#"{"text": "One.", "language": ""}"#, &mapped, &mut warned)?;
        assert_eq!(language_of(&units), vec![None]);

        let units = run(
            r#"{"text": "One.", "language": "en"}"#,
            &map_less,
            &mut warned,
        )?;
        assert_eq!(language_of(&units), vec![Some("en".into())]);
        assert!(warned, "a map-less code warns");

        for (line, config) in [
            (r#"{"text": "One.", "language": "de"}"#, &mapped),
            (r#"{"text": "One.", "language": "ja-en"}"#, &mapped),
            (r#"{"text": "One.", "language": "xx"}"#, &map_less),
        ] {
            let mut warned = false;
            let err = run(line, config, &mut warned).expect_err(line);
            assert!(
                error_line(&err).starts_with("piper-plus: language_id: unknown-language-code ("),
                "{line}: {err}"
            );
        }
        Ok(())
    }

    /// Two phonemes of 2 and 3 frames; `hop_size` comes from config.json.
    fn timing_with_hop(hop_json: &str) -> piper_plus::timing::TimingResult {
        let config: piper_plus::config::VoiceConfig = serde_json::from_str(&format!(
            r#"{{"phoneme_id_map": {{"a": [10], "b": [11]}},
                "audio": {{"sample_rate": 22050{hop_json}}}}}"#
        ))
        .unwrap();
        let result = piper_plus::SynthesisResult {
            audio: vec![0; 22050],
            sample_rate: 22050,
            infer_seconds: 0.0,
            audio_seconds: 1.0,
            durations: Some(vec![2.0, 3.0]),
            phoneme_ids: Some(vec![10, 11]),
            leading_silence_seconds: 0.0,
        };
        text_timing(&result, &config)
            .unwrap()
            .expect("durations give timing")
    }

    #[test]
    fn text_timing_frames_follow_the_config_hop_size() {
        // #1084: the CLI used the default hop 256 whatever the config said,
        // while the trims used audio.hop_size.
        let timing = timing_with_hop(r#", "hop_size": 512"#);
        let frame_ms = 512.0 / 22050.0 * 1000.0;
        assert!((timing.phonemes[0].end_ms - 2.0 * frame_ms).abs() < 1e-6);
        assert!((timing.phonemes[1].end_ms - 5.0 * frame_ms).abs() < 1e-6);
    }

    #[test]
    fn text_timing_falls_back_to_the_default_hop_size() {
        for hop_json in ["", r#", "hop_size": 0"#, r#", "hop_size": -1"#] {
            let timing = timing_with_hop(hop_json);
            let frame_ms = 256.0 / 22050.0 * 1000.0;
            assert!(
                (timing.phonemes[0].end_ms - 2.0 * frame_ms).abs() < 1e-6,
                "{hop_json}"
            );
        }
    }

    /// `cache_directory.env_override` from `test/model_resolution_vectors.json`.
    fn canonical_model_dir_env() -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../test/model_resolution_vectors.json");
        let text = std::fs::read_to_string(&path).expect("canonical vectors readable");
        let data: serde_json::Value = serde_json::from_str(&text).unwrap();
        data["cache_directory"]["env_override"]
            .as_str()
            .expect("cache_directory.env_override")
            .to_string()
    }

    #[test]
    fn model_dir_env_is_the_canonical_override() {
        // The env name in the vectors is the one the CLI reads; a stale name
        // (PIPER_MODEL_DIR) fails here.
        let env_name = canonical_model_dir_env();
        let lookup = |name: &str| (name == env_name).then(|| "/canonical/models".to_string());
        assert_eq!(
            resolve_model_dir_arg(None, lookup),
            Some(PathBuf::from("/canonical/models"))
        );
    }

    #[test]
    fn model_dir_flag_wins_over_env() {
        let env_name = canonical_model_dir_env();
        let lookup = |name: &str| (name == env_name).then(|| "/from/env".to_string());
        assert_eq!(
            resolve_model_dir_arg(Some(PathBuf::from("/from/flag")), lookup),
            Some(PathBuf::from("/from/flag"))
        );
        assert_eq!(resolve_model_dir_arg(None, |_| None), None);
    }

    #[test]
    fn jsonl_default_writes_numbered_files_and_respects_record_name() {
        use output::Subsystem::{Dir, File};
        // The working directory's file is named as given (a line's
        // `output_file` of `-` or `/dev/stdout` names that fd, not `./-`).
        assert_eq!(
            jsonl_output_path(None, None, None, 1),
            (File, "1.wav".to_string())
        );
        assert_eq!(
            jsonl_output_path(None, None, Some("named.wav"), 2),
            (File, "named.wav".to_string())
        );
        assert_eq!(
            jsonl_output_path(None, Some("explicit.wav"), Some("ignored.wav"), 1),
            (File, "explicit.wav".to_string())
        );
        assert_eq!(
            jsonl_output_path(Some(Path::new("out")), None, Some("named.wav"), 3),
            (
                Dir,
                Path::new("out").join("named.wav").display().to_string()
            )
        );
    }

    #[test]
    fn sentence_silence_is_not_added_twice_for_ssml() -> Result<()> {
        // #1080: the library's SSML path ends the document with the sentence
        // silence (SynthesisParams::sentence_silence); the CLI must not add
        // it again. Plain text still gets it from the CLI.
        let mut plain = vec![1i16; 3];
        append_sentence_silence(&mut plain, 22050, 0.2, "hello");
        assert_eq!(plain.len(), 3 + 4410);
        let mut ssml = vec![1i16; 3];
        append_sentence_silence(&mut ssml, 22050, 0.2, "<speak>hello</speak>");
        assert_eq!(ssml.len(), 3);
        let cli = Cli::try_parse_from(["piper-plus", "--sentence-silence", "0.03"])?;
        let params = build_synthesis_params(&cli, &VoiceConfig::from_json_str("{}")?, None)?;
        assert_eq!(params.sentence_silence, 0.03);
        Ok(())
    }

    #[test]
    fn plain_sentence_silence_cases_match_contract() -> Result<()> {
        // #1080 第 4: the plain path adds trunc(f64(shortest decimal of the
        // f32 flag) * sample_rate) samples, as Python's
        // `synthesize_stream_raw` does with int(sentence_silence * sr). Reads
        // `plain_sentence_silence_cases` from tests/fixtures/ssml/contract.json.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/fixtures/ssml/contract.json");
        let fixture: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        let cases = fixture["plain_sentence_silence_cases"]
            .as_array()
            .context("plain_sentence_silence_cases")?;
        assert!(!cases.is_empty());
        let marker = [7i16, 7, 7];
        for case in cases {
            let id = case["id"].as_str().context("id")?;
            let text = case["text"].as_str().context("text")?;
            let sample_rate = u32::try_from(case["sample_rate"].as_u64().context("sample_rate")?)?;
            let seconds = case["sentence_silence"]
                .as_f64()
                .context("sentence_silence")?;
            let want = usize::try_from(
                case["silence_samples"]
                    .as_u64()
                    .context("silence_samples")?,
            )?;
            // The flag is parsed by clap as f32, as the CLI does.
            let cli = Cli::try_parse_from([
                "piper-plus".to_string(),
                "--sentence-silence".to_string(),
                seconds.to_string(),
            ])?;
            let mut audio = marker.to_vec();
            append_sentence_silence(&mut audio, sample_rate, cli.sentence_silence, text);
            assert_eq!(&audio[..marker.len()], &marker, "{id}");
            assert_eq!(audio.len() - marker.len(), want, "{id}");
            assert!(audio[marker.len()..].iter().all(|s| *s == 0), "{id}");
        }
        Ok(())
    }

    #[test]
    fn sentence_silence_follows_ssml_after_control_chars_are_stripped() {
        // The library strips Cc before SSML detection (input-sanitize
        // contract), so U+001C<speak> is SSML there; the CLI must not add
        // the sentence silence a second time.
        let mut audio = vec![1i16; 3];
        append_sentence_silence(&mut audio, 22050, 0.2, "\u{1c}<speak>hello</speak>");
        assert_eq!(audio.len(), 3);
    }

    #[test]
    fn phoneme_silence_accepts_canonical_and_legacy_forms() {
        let values = vec!["_:0.25".to_string(), "a 0.5".to_string()];
        let map = parse_phoneme_silence(&values).expect("phoneme-silence forms");
        assert_eq!(map.get("_"), Some(&0.25));
        assert_eq!(map.get("a"), Some(&0.5));
    }

    #[test]
    fn phoneme_silence_preserves_colon_in_legacy_phoneme() {
        let map = parse_phoneme_silence(&["a:b 0.5".to_string()]).expect("legacy form");
        assert_eq!(map.get("a:b"), Some(&0.5));
    }

    #[test]
    fn phoneme_silence_shared_fixture_cases() -> Result<(), Box<dyn std::error::Error>> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let fixture_text =
            std::fs::read_to_string(root.join("tests/fixtures/cli/phoneme_silence_args.json"))?;
        let fixture: serde_json::Value = serde_json::from_str(&fixture_text)?;
        let cases = fixture
            .get("cases")
            .and_then(serde_json::Value::as_array)
            .ok_or("fixture cases must be an array")?;
        for case in cases {
            let mut args = vec!["piper-plus-cli".to_string()];
            let case_args = case
                .get("args")
                .and_then(serde_json::Value::as_array)
                .ok_or("fixture args must be an array")?;
            args.extend(
                case_args
                    .iter()
                    .map(|value| value.as_str().ok_or("fixture arg must be a string"))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .map(str::to_string),
            );
            let cli = Cli::try_parse_from(args)?;
            let parsed = parse_phoneme_silence(&cli.phoneme_silence)?;
            let expected_values = case
                .get("expected")
                .and_then(serde_json::Value::as_object)
                .ok_or("fixture expected must be an object")?;
            for (phoneme, seconds) in expected_values {
                let expected = seconds.as_f64().ok_or("fixture seconds must be numeric")? as f32;
                assert_eq!(parsed.get(phoneme), Some(&expected));
            }
        }
        Ok(())
    }

    /// Write `count` float32 values as raw little-endian bytes to a temp file,
    /// return the file path (tempfile is kept alive via the returned handle).
    fn write_raw_floats(values: &[f32]) -> (tempfile::NamedTempFile, std::path::PathBuf) {
        let mut f = tempfile::NamedTempFile::new().expect("tempfile");
        for &v in values {
            f.write_all(&v.to_le_bytes()).expect("write");
        }
        f.flush().expect("flush");
        let path = f.path().to_path_buf();
        (f, path)
    }

    /// `tests/fixtures/speaker_embedding/cases.json` (Issue #1422): every
    /// `.npy` case gives its `values` (as read, no width adjustment) or fails
    /// with a message containing its `error`.
    #[test]
    fn speaker_embedding_npy_matches_shared_fixture() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/fixtures/speaker_embedding");
        let text = std::fs::read_to_string(dir.join("cases.json")).expect("cases.json readable");
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        let cases = doc["cases"].as_array().expect("cases");
        assert!(!cases.is_empty());
        let mut failures = Vec::new();
        for case in cases {
            let file = case["file"].as_str().expect("file");
            let result = read_speaker_embedding_values(&dir.join(file));
            if let Some(error) = case["error"].as_str() {
                match result {
                    Ok(values) => {
                        failures.push(format!("{file}: expected error '{error}', got {values:?}"))
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        if !msg.contains(error) {
                            failures.push(format!("{file}: error '{msg}' lacks '{error}'"));
                        }
                    }
                }
            } else {
                let expected: Vec<f32> = case["values"]
                    .as_array()
                    .expect("values")
                    .iter()
                    .map(|v| v.as_f64().expect("number") as f32)
                    .collect();
                match result {
                    Ok(values) if values == expected => {}
                    Ok(values) => {
                        failures.push(format!("{file}: got {values:?}, expected {expected:?}"))
                    }
                    Err(e) => failures.push(format!("{file}: unexpected error {e:#}")),
                }
            }
        }
        assert!(
            failures.is_empty(),
            "fixture mismatches:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn npy_header_without_a_required_key_is_an_error() {
        for (header, key) in [
            ("{'fortran_order': False, 'shape': (1,), }", "descr"),
            ("{'descr': '<f4', 'shape': (1,), }", "fortran_order"),
            ("{'descr': '<f4', 'fortran_order': False, }", "shape"),
        ] {
            let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
            bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(&1.0f32.to_le_bytes());
            let err = parse_npy_f32(&bytes).expect_err(key);
            assert!(format!("{err:#}").contains(key), "{key}: {err:#}");
        }
    }

    /// `[speaker_embedding.file]` codes: a missing file is
    /// `file-not-found`; a directory, a broken `.npy` or raw data that is not
    /// a multiple of 4 bytes is `unreadable`.
    #[test]
    fn speaker_embedding_file_error_codes() {
        let dir = tempfile::tempdir().unwrap();
        let code = |path: &std::path::Path| {
            let err = read_speaker_embedding_values(path).expect_err("must fail");
            error_line(&err)
        };
        let missing = code(&dir.path().join("missing.bin"));
        assert!(
            missing.starts_with("piper-plus: speaker_embedding: file-not-found"),
            "{missing}"
        );
        let directory = code(dir.path());
        assert!(
            directory.starts_with("piper-plus: speaker_embedding: unreadable"),
            "{directory}"
        );
        let odd = dir.path().join("odd.bin");
        std::fs::write(&odd, [0u8; 7]).unwrap();
        let odd = code(&odd);
        assert!(
            odd.starts_with("piper-plus: speaker_embedding: unreadable"),
            "{odd}"
        );
        let npy = dir.path().join("broken.npy");
        std::fs::write(&npy, b"\x93NUMPY\x01\x00").unwrap();
        let npy = code(&npy);
        assert!(
            npy.starts_with("piper-plus: speaker_embedding: unreadable"),
            "{npy}"
        );
        // A file with no values: 0-byte raw data and a shape (0,) `.npy`.
        let empty_raw = dir.path().join("empty.bin");
        std::fs::write(&empty_raw, b"").unwrap();
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (0,), }";
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        let empty_npy = dir.path().join("empty.npy");
        std::fs::write(&empty_npy, bytes).unwrap();
        for file in [&empty_raw, &empty_npy] {
            let line = code(file);
            assert!(
                line.starts_with("piper-plus: speaker_embedding: unreadable (")
                    && line.contains("no values"),
                "{line}"
            );
        }
    }

    #[test]
    fn test_load_speaker_embedding_raw_binary() {
        let values: Vec<f32> = (0..192).map(|i| i as f32 * 0.01).collect();
        let (_file, path) = write_raw_floats(&values);
        let emb = fit_speaker_embedding_to_model(
            read_speaker_embedding_values(&path).expect("read_speaker_embedding_values"),
            &speaker_embedding_capabilities(192, false),
        );
        assert_eq!(emb.len(), 192);
        for (i, &v) in emb.iter().enumerate() {
            assert!(
                (v - i as f32 * 0.01).abs() < 1e-5,
                "mismatch at index {}: got {}, expected {}",
                i,
                v,
                i as f32 * 0.01
            );
        }
    }

    fn speaker_embedding_capabilities(dim: usize, mask: bool) -> ModelCapabilities {
        ModelCapabilities {
            has_sid: false,
            has_spk_emb: true,
            has_lid: false,
            has_prosody: false,
            has_duration_output: false,
            has_speaker_embedding: true,
            has_speaker_embedding_mask: mask,
            speaker_embedding_dim: dim,
        }
    }

    /// A `--speaker-embedding` file of the wrong length is fitted to a
    /// zero-shot model's width (the one resolved at load, not a fixed 192):
    /// zeros after a short file, a long file cut.
    #[test]
    fn test_load_speaker_embedding_wrong_size_pads() {
        let values: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let (_file, path) = write_raw_floats(&values);
        let emb = read_speaker_embedding_values(&path).expect("read_speaker_embedding_values");
        assert_eq!(emb, values, "the loader keeps the values it read");

        for dim in [192, 256] {
            let fitted = fit_speaker_embedding_to_model(
                emb.clone(),
                &speaker_embedding_capabilities(dim, false),
            );
            assert_eq!(fitted.len(), dim, "padded to the model width {dim}");
            assert_eq!(&fitted[..100], values.as_slice());
            assert!(fitted[100..].iter().all(|&v| v == 0.0), "zero padding");
        }

        let long: Vec<f32> = (0..300).map(|i| i as f32).collect();
        let fitted = fit_speaker_embedding_to_model(
            long.clone(),
            &speaker_embedding_capabilities(192, false),
        );
        assert_eq!(fitted, long[..192].to_vec(), "truncated to the model width");
    }

    /// A model with `speaker_embedding_mask` gets the file's values unchanged
    /// (the engine fails with `wrong-dim`), and so does a model whose width
    /// already matches.
    #[test]
    fn test_speaker_embedding_is_not_fitted_for_a_mask_model() {
        let values = vec![0.5f32; 100];
        let mask = speaker_embedding_capabilities(192, true);
        assert_eq!(
            fit_speaker_embedding_to_model(values.clone(), &mask),
            values
        );
        let exact = vec![0.5f32; 192];
        assert_eq!(
            fit_speaker_embedding_to_model(
                exact.clone(),
                &speaker_embedding_capabilities(192, false)
            ),
            exact
        );
    }

    /// Only a `--speaker-embedding` file is fitted; an embedding from
    /// `--reference-audio` keeps its length.
    #[test]
    fn test_only_the_speaker_embedding_file_is_fitted() {
        let zero_shot = speaker_embedding_capabilities(192, false);
        let values = vec![0.5f32; 100];
        let file = Cli::parse_from(["piper-plus-cli", "--speaker-embedding", "emb.bin"]);
        assert_eq!(
            cli_speaker_embedding_for_model(&file, Some(values.clone()), &zero_shot)
                .map(|e| e.len()),
            Some(192)
        );
        let reference = Cli::parse_from([
            "piper-plus-cli",
            "--reference-audio",
            "ref.wav",
            "--speaker-encoder-model",
            "enc.onnx",
        ]);
        assert_eq!(
            cli_speaker_embedding_for_model(&reference, Some(values.clone()), &zero_shot),
            Some(values)
        );
        assert_eq!(
            cli_speaker_embedding_for_model(&file, None, &zero_shot),
            None
        );
    }

    #[test]
    fn test_load_speaker_embedding_rejects_an_empty_file() {
        let (_file, path) = write_raw_floats(&[]);
        let line = error_line(&read_speaker_embedding_values(&path).expect_err("empty file"));
        assert!(
            line.starts_with("piper-plus: speaker_embedding: unreadable ("),
            "{line}"
        );
    }

    /// Scale flags are optional: an omitted flag takes the config's
    /// `inference` section, else 0.4 / 1.0 / 0.5, and an explicit value, even
    /// one equal to the fallback, wins (#1071).
    #[test]
    fn test_scale_flags_fall_back_to_the_config_inference_section()
    -> Result<(), Box<dyn std::error::Error>> {
        // zs-v1 style config.
        let zs_v1 = VoiceConfig::from_json_str(
            r#"{"inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8}}"#,
        )?;
        let no_inference = VoiceConfig::from_json_str("{}")?;
        let scales =
            |params: SynthesisParams| (params.noise_scale, params.length_scale, params.noise_w);

        let unset = Cli::parse_from(["piper-plus-cli", "--text", "x"]);
        assert_eq!(
            (unset.noise_scale, unset.length_scale, unset.noise_w),
            (None, None, None)
        );
        assert_eq!(
            scales(build_synthesis_params(&unset, &zs_v1, None)?),
            (0.667, 1.0, 0.8)
        );
        assert_eq!(
            scales(build_synthesis_params(&unset, &no_inference, None)?),
            (0.4, 1.0, 0.5)
        );

        let explicit = Cli::parse_from([
            "piper-plus-cli",
            "--noise-scale",
            "0.4",
            "--length-scale",
            "1.2",
            "--noise-w",
            "0.5",
        ]);
        assert_eq!(
            scales(build_synthesis_params(&explicit, &zs_v1, None)?),
            (0.4, 1.2, 0.5)
        );
        let jsonl = resolve_cli_scales(&explicit, &zs_v1);
        assert_eq!(
            (jsonl.noise_scale, jsonl.length_scale, jsonl.noise_w),
            (0.4, 1.2, 0.5)
        );
        Ok(())
    }

    // --language (Issue #1019 / #1399)

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    fn six_language_config() -> serde_json::Result<VoiceConfig> {
        serde_json::from_str(
            r#"{
                "num_languages": 6,
                "phoneme_type": "multilingual",
                "language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
            }"#,
        )
    }

    #[test]
    fn resolve_cli_language_maps_the_five_portuguese_codes_to_pt() -> TestResult {
        let config = six_language_config()?;
        for code in ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"] {
            assert_eq!(
                resolve_cli_language(Some(code), &config).ok(),
                Some(LanguageChoice::Mapped {
                    code: code.to_string(),
                    id: 5
                }),
                "{code}"
            );
        }
        assert_eq!(
            resolve_cli_language(None, &config).ok(),
            Some(LanguageChoice::Auto)
        );
        Ok(())
    }

    #[test]
    fn resolve_cli_language_rejects_a_code_outside_the_model_map() -> TestResult {
        let config = six_language_config()?;
        for code in ["ko", "sv"] {
            let err = resolve_cli_language(Some(code), &config)
                .unwrap_err()
                .to_string();
            assert!(
                err.starts_with(config::UNKNOWN_LANGUAGE_CODE_PREFIX),
                "{err}"
            );
            assert!(err.contains(&format!("'{code}'")), "{err}");
            assert!(err.contains("available: en, es, fr, ja, pt, zh"), "{err}");
        }
        Ok(())
    }

    #[test]
    fn resolve_cli_language_rejects_spellings_outside_the_contract() -> TestResult {
        let config = six_language_config()?;
        for code in ["PT-pt", "pt_PT", "PT", "xx"] {
            let err = resolve_cli_language(Some(code), &config)
                .unwrap_err()
                .to_string();
            assert!(
                err.starts_with(&format!(
                    "{}('{code}' is not a supported language code",
                    config::UNKNOWN_LANGUAGE_CODE_PREFIX
                )),
                "{err}"
            );
            assert!(err.contains("pt-BR, pt-br, pt-PT, pt-pt"), "{err}");
        }
        Ok(())
    }

    #[test]
    fn resolve_cli_language_without_a_map_continues_with_a_warning() -> TestResult {
        let config: VoiceConfig = serde_json::from_str(r#"{"phoneme_type": "openjtalk"}"#)?;
        assert_eq!(
            resolve_cli_language(Some("ja"), &config).ok(),
            Some(LanguageChoice::Unmapped {
                code: "ja".to_string()
            })
        );
        assert_eq!(
            resolve_cli_language(None, &config).ok(),
            Some(LanguageChoice::Auto)
        );
        // An openjtalk model reads the text as Japanese whatever the code
        // (`[language_resolution]` no_map_openjtalk): the warning says so,
        // not that the language picks the phonemizer.
        let warning = no_language_map_warning("ja", &config);
        assert!(warning.starts_with("warning: --language ja:"), "{warning}");
        assert!(warning.contains("no language_id_map"), "{warning}");
        assert!(warning.contains("read"), "{warning}");
        assert!(warning.contains("as Japanese"), "{warning}");
        assert!(!warning.contains("phonemizer"), "{warning}");
        let multilingual: VoiceConfig =
            serde_json::from_str(r#"{"phoneme_type": "multilingual"}"#)?;
        let warning = no_language_map_warning("en", &multilingual);
        assert!(warning.contains("only selects the phonemizer"), "{warning}");
        // A code no G2P reads stops a map-less model, openjtalk too
        // (`[language_resolution]` no_map_unknown_text_code).
        for model in [&config, &multilingual] {
            let err = resolve_cli_language(Some("xx"), model).expect_err("xx on a map-less model");
            assert!(
                err.to_string()
                    .starts_with("piper-plus: language_id: unknown-language-code ("),
                "{err}"
            );
        }
        Ok(())
    }

    /// `--language ""` is no `--language`: auto-detection, neither an error
    /// nor the map-less warning (Issue #1399 rule 8).
    #[test]
    fn resolve_cli_language_reads_an_empty_code_as_auto_detection() -> TestResult {
        let single: VoiceConfig = serde_json::from_str(r#"{"phoneme_type": "openjtalk"}"#)?;
        for config in [six_language_config()?, single] {
            assert_eq!(
                resolve_cli_language(Some(""), &config).ok(),
                Some(LanguageChoice::Auto)
            );
        }
        let cli = Cli::try_parse_from(["piper-plus-cli", "--language", "", "--text", "a"])?;
        assert_eq!(cli_language(&cli), None);
        let cli = Cli::try_parse_from(["piper-plus-cli", "--language", "ja", "--text", "a"])?;
        assert_eq!(cli_language(&cli), Some("ja"));
        assert_eq!(
            build_synthesis_params(
                &Cli::try_parse_from(["piper-plus-cli", "-l", ""])?,
                &VoiceConfig::from_json_str("{}")?,
                None
            )?
            .language_override,
            None
        );
        Ok(())
    }

    /// A combined code (`ja-en`, `ja-pt-PT`) is not one language: the CLI
    /// rejects it like any code it does not know (Issue #1399 rule 9).
    #[test]
    fn resolve_cli_language_rejects_combined_codes() -> TestResult {
        let config = six_language_config()?;
        for code in ["ja-en", "ja-pt-PT", "en-ja"] {
            let err = resolve_cli_language(Some(code), &config)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default();
            assert!(
                err.starts_with(&format!(
                    "{}('{code}' is not a supported language code",
                    config::UNKNOWN_LANGUAGE_CODE_PREFIX
                )),
                "{code}: {err}"
            );
        }
        Ok(())
    }

    /// The width is the one resolved at load (graph, else config.json
    /// `speaker_embedding_dim`), not a fixed 192.
    #[test]
    fn speaker_embedding_file_is_fitted_to_a_width_other_than_192() {
        let values: Vec<f32> = (0..192).map(|i| i as f32).collect();
        assert_eq!(
            fit_speaker_embedding_to_model(
                values.clone(),
                &speaker_embedding_capabilities(100, false)
            ),
            values[..100]
        );
        let mut padded = values.clone();
        padded.resize(256, 0.0);
        assert_eq!(
            fit_speaker_embedding_to_model(values, &speaker_embedding_capabilities(256, false)),
            padded
        );
    }

    // -----------------------------------------------------------------
    // --streaming (Issue #1089)
    // -----------------------------------------------------------------

    #[test]
    fn streaming_flag_and_deprecated_stream_alias_parse() -> TestResult {
        let cli = Cli::try_parse_from(["piper-plus-cli", "--streaming"])?;
        assert!(cli.streaming());
        assert!(!cli.stream, "--streaming is not the deprecated name");

        let cli = Cli::try_parse_from(["piper-plus-cli", "--stream"])?;
        assert!(cli.streaming(), "--stream still turns streaming on");
        assert!(cli.stream, "--stream is recorded so main() can warn");

        let cli = Cli::try_parse_from(["piper-plus-cli"])?;
        assert!(!cli.streaming());
        Ok(())
    }

    /// Rule 5: each output flag the user names is refused with `--streaming`
    /// (and with the deprecated `--stream`); `--output-raw` is not.
    #[test]
    fn streaming_conflicting_flag_names_each_explicit_output_flag() -> TestResult {
        let cases: [(&str, &[&str]); 5] = [
            ("--output-file", &["--output-file", "out.wav"]),
            ("--output-dir", &["--output-dir", "out"]),
            ("--output-timing", &["--output-timing", "t.json"]),
            ("--timing", &["--timing", "json"]),
            ("--test-mode", &["--test-mode"]),
        ];
        for streaming_flag in ["--streaming", "--stream"] {
            for (flag, extra) in cases {
                let mut argv = vec!["piper-plus-cli", streaming_flag];
                argv.extend_from_slice(extra);
                assert_eq!(
                    streaming_conflicting_flag(&Cli::try_parse_from(&argv)?),
                    Some(flag),
                    "{argv:?}"
                );
                // Without --streaming the same flag is not a streaming conflict.
                let mut plain = vec!["piper-plus-cli"];
                plain.extend_from_slice(extra);
                assert_eq!(
                    streaming_conflicting_flag(&Cli::try_parse_from(&plain)?),
                    None
                );
            }
        }
        for argv in [
            vec!["piper-plus-cli", "--streaming"],
            vec!["piper-plus-cli", "--streaming", "--output-raw"],
            // Defaults (--timing-format json, --sentence-silence 0.2) are not
            // explicit output flags.
            vec!["piper-plus-cli", "--streaming", "--timing-format", "tsv"],
        ] {
            assert_eq!(
                streaming_conflicting_flag(&Cli::try_parse_from(&argv)?),
                None,
                "{argv:?}"
            );
        }
        Ok(())
    }

    /// `split_cases` of tests/fixtures/text_splitter/contract.json.
    fn text_splitter_split_cases()
    -> std::result::Result<Vec<(String, Vec<String>)>, Box<dyn std::error::Error>> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/fixtures/text_splitter/contract.json");
        let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        let as_str = |v: &serde_json::Value| -> std::result::Result<String, String> {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("not a string: {v}"))
        };
        let mut cases = Vec::new();
        for case in data["split_cases"].as_array().ok_or("split_cases array")? {
            let expected = case["expected"]
                .as_array()
                .ok_or("expected array")?
                .iter()
                .map(as_str)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            cases.push((as_str(&case["input"])?, expected));
        }
        Ok(cases)
    }

    /// Records, at every flush, the bytes written since the last flush and
    /// how many inference calls had run by then.
    struct RecordingWriter {
        calls: std::rc::Rc<std::cell::Cell<usize>>,
        pending: Vec<u8>,
        flushes: Vec<(usize, Vec<u8>)>,
    }

    impl std::io::Write for RecordingWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.pending.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            let bytes = std::mem::take(&mut self.pending);
            self.flushes.push((self.calls.get(), bytes));
            Ok(())
        }
    }

    /// A stand-in for one sentence's inference: `n` samples of value `n`.
    fn fake_result(n: usize) -> piper_plus::SynthesisResult {
        piper_plus::SynthesisResult {
            audio: vec![n as i16; n],
            sample_rate: 22050,
            infer_seconds: 0.0,
            audio_seconds: 0.0,
            durations: None,
            phoneme_ids: None,
            leading_silence_seconds: 0.0,
        }
    }

    /// A sentence stream like `PiperVoice::synthesize_sentences` whose
    /// inference is `fake_result(sentence length)`.
    fn fake_sentence_items(sentences: Vec<String>) -> impl Iterator<Item = StreamItem> {
        sentence_stream_items(piper_plus::streaming::SentenceStream::new(sentences, |s| {
            Ok(fake_result(s.chars().count()))
        }))
    }

    fn pcm_bytes(n: usize, silence_samples: usize) -> Vec<u8> {
        std::iter::repeat_n((n as i16).to_le_bytes(), n)
            .chain(std::iter::repeat_n([0u8; 2], silence_samples))
            .flatten()
            .collect()
    }

    fn texts(units: &[StreamUnit]) -> Vec<&str> {
        units
            .iter()
            .map(|unit| match unit {
                StreamUnit::Text { text, .. } => text.as_str(),
                StreamUnit::Phonemes(_) => "<phonemes>",
            })
            .collect()
    }

    /// Rules 1 and 4: the `--streaming` loop writes each sentence's raw PCM
    /// right after that sentence is synthesized by the sentence stream
    /// (`PiperVoice::synthesize_sentences`): when chunk i is written, exactly
    /// i + 1 inference calls have run (the whole input is never synthesized
    /// first, #1017). One write per `split_cases` sentence; the
    /// whitespace-only case is zero writes and zero inferences (rule 8).
    #[test]
    fn streaming_raw_output_writes_each_sentence_before_the_next_inference() -> TestResult {
        for (input, expected) in text_splitter_split_cases()? {
            let calls = std::rc::Rc::new(std::cell::Cell::new(0usize));
            let counter = std::rc::Rc::clone(&calls);
            let sentences = stream_sentences(&input, None);
            assert_eq!(sentences, expected, "sentences for {input:?}");
            let chunks = piper_plus::streaming::SentenceStream::new(sentences, move |s| {
                counter.set(counter.get() + 1);
                Ok(fake_result(s.chars().count()))
            });
            let mut writer = RecordingWriter {
                calls: std::rc::Rc::clone(&calls),
                pending: Vec::new(),
                flushes: Vec::new(),
            };

            let written = write_stream_chunks(sentence_stream_items(chunks), 0.0, &mut writer)?;

            assert_eq!(written, expected.len(), "chunks for {input:?}");
            assert_eq!(calls.get(), expected.len(), "inference calls for {input:?}");
            assert_eq!(writer.flushes.len(), expected.len(), "writes for {input:?}");
            for (i, (calls_at_write, bytes)) in writer.flushes.iter().enumerate() {
                assert_eq!(
                    *calls_at_write,
                    i + 1,
                    "inference calls when sentence {i} is written for {input:?}"
                );
                assert_eq!(
                    *bytes,
                    pcm_bytes(expected[i].chars().count(), 0),
                    "raw PCM int16 LE of sentence {i} for {input:?}"
                );
            }
        }
        Ok(())
    }

    /// Rule 2: `--sentence-silence` follows every chunk, the last one too.
    #[test]
    fn streaming_appends_sentence_silence_after_every_chunk() -> TestResult {
        let sentences = stream_sentences("One. Two words.", None);
        let mut out = Vec::new();
        let written = write_stream_chunks(fake_sentence_items(sentences), 0.01, &mut out)?;
        assert_eq!(written, 2);
        let silence = (22050.0f32 * 0.01) as usize;
        let mut expected = pcm_bytes("One.".len(), silence);
        expected.extend(pcm_bytes("Two words.".len(), silence));
        assert_eq!(out, expected);
        Ok(())
    }

    /// An SSML document is one unit that the library already ends with the
    /// sentence silence (docs/spec/ssml-contract.toml [synthesis],
    /// sentence_silence_added_by = "library"; #1080), so `--streaming` adds
    /// none after it, as the non-streaming output does not. A leading control
    /// character is removed before the SSML check, as at the library entry.
    #[test]
    fn streaming_adds_no_sentence_silence_after_ssml() -> TestResult {
        for text in ["<speak>One. Two.</speak>", "\u{1c}<speak>One. Two.</speak>"] {
            let sentences = stream_sentences(text, None);
            assert_eq!(sentences, ["<speak>One. Two.</speak>"], "{text:?}");
            let mut out = Vec::new();
            let written = write_stream_chunks(fake_sentence_items(sentences), 0.01, &mut out)?;
            assert_eq!(written, 1);
            assert_eq!(
                out,
                pcm_bytes("<speak>One. Two.</speak>".len(), 0),
                "{text:?}"
            );
        }
        Ok(())
    }

    /// Rule 8: whitespace-only input is zero chunks and zero inferences.
    #[test]
    fn streaming_whitespace_input_is_zero_chunks() -> TestResult {
        for input in ["", "   ", " \t\n "] {
            assert!(stream_sentences(input, None).is_empty(), "{input:?}");
            let params = SynthesisParams::default();
            let line = format!("{{\"text\": {}}}", serde_json::to_string(input)?);
            assert!(stream_units(&line, &params)?.is_empty(), "{line}");
        }
        assert!(stream_units("   ", &SynthesisParams::default())?.is_empty());

        let calls = std::cell::Cell::new(0usize);
        let chunks =
            piper_plus::streaming::SentenceStream::new(stream_sentences("   ", None), |s| {
                calls.set(calls.get() + 1);
                Ok(fake_result(s.len()))
            });
        let mut out = Vec::new();
        let written = write_stream_chunks(sentence_stream_items(chunks), 0.2, &mut out)?;
        assert_eq!((written, calls.get(), out.len()), (0, 0, 0));
        Ok(())
    }

    /// Rule 7: a `<speak>` envelope is one unit, not split at its full stops
    /// (the non-streaming SSML path synthesizes it whole).
    #[test]
    fn streaming_ssml_envelope_is_one_unit() {
        for ssml in [
            r#"<speak>One. <break time="200ms"/>Two.</speak>"#,
            "  <speak>今日は。明日は。</speak> Tail. More.",
        ] {
            assert_eq!(stream_sentences(ssml, None), vec![ssml]);
        }
    }

    /// Rule 2: the custom dictionary is applied to every streamed sentence.
    #[test]
    fn streaming_applies_the_custom_dictionary_per_sentence() {
        let mut dict = CustomDictionary::new();
        dict.add_word("TTS", "text to speech", 0);
        assert_eq!(
            stream_sentences("I like TTS. TTS is fun.", Some(&dict)),
            vec!["I like text to speech.", "text to speech is fun."]
        );
    }

    /// Rule 4: a JSONL `phoneme_ids` line is one unit read like the
    /// non-streaming path (prosody_features and all); `--speaker` /
    /// `--speaker-embedding` fill only what the line leaves out
    /// (`docs/spec/cli-flag-contract.toml` `[speaker_resolution]`).
    #[test]
    fn streaming_jsonl_phoneme_ids_line_is_one_unit() -> TestResult {
        let line = r#"{"phoneme_ids": [1, 10, 0, 2], "speaker_id": 4, "language_id": 2, "prosody_features": [null, [1, 2, 3], {"a1": -1, "a2": 0, "a3": 5}, null]}"#;
        let units = stream_units(line, &SynthesisParams::default())?;
        let [StreamUnit::Phonemes(request)] = units.as_slice() else {
            return Err(format!("one phoneme unit expected: {units:?}").into());
        };
        assert_eq!(request.phoneme_ids, vec![1, 10, 0, 2]);
        assert_eq!(request.speaker_id, Some(4));
        assert_eq!(request.language_id, Some(2));
        assert_eq!(
            request.prosody_features,
            Some(vec![[0, 0, 0], [1, 2, 3], [-1, 0, 5], [0, 0, 0]])
        );

        let params = SynthesisParams {
            speaker_id: Some(7),
            ..SynthesisParams::default()
        };
        let units = stream_units(line, &params)?;
        let [StreamUnit::Phonemes(request)] = units.as_slice() else {
            return Err("one phoneme unit expected".into());
        };
        assert_eq!(
            request.speaker_id,
            Some(4),
            "the line's speaker_id wins over --speaker (line_over_flag)"
        );
        let units = stream_units(r#"{"phoneme_ids": [1, 2]}"#, &params)?;
        let [StreamUnit::Phonemes(request)] = units.as_slice() else {
            return Err("one phoneme unit expected".into());
        };
        assert_eq!(request.speaker_id, Some(7), "--speaker fills a missing key");

        let params = SynthesisParams {
            speaker_embedding: Some(vec![0.5; 192]),
            ..SynthesisParams::default()
        };
        let units = stream_units(r#"{"phoneme_ids": [1, 2]}"#, &params)?;
        let [StreamUnit::Phonemes(request)] = units.as_slice() else {
            return Err("one phoneme unit expected".into());
        };
        assert_eq!(request.speaker_embedding, Some(vec![0.5; 192]));
        Ok(())
    }

    /// Rule 4: a JSONL `text` line is streamed sentence by sentence; a line
    /// with neither field, or a bad prosody shape, is an error, not skipped.
    #[test]
    fn streaming_jsonl_text_line_is_split_into_sentences() -> TestResult {
        let units = stream_units(
            r#"{"text": "One. Two.", "speaker_id": 2}"#,
            &SynthesisParams::default(),
        )?;
        assert_eq!(texts(&units), vec!["One.", "Two."]);
        assert!(units.iter().all(|unit| matches!(
            unit,
            StreamUnit::Text {
                speaker_id: Some(2),
                ..
            }
        )));

        let Err(err) = stream_units(r#"{"speaker_id": 1}"#, &SynthesisParams::default()) else {
            return Err("a line without phoneme_ids or text must fail".into());
        };
        assert!(
            error_line(&err).starts_with("piper-plus: phoneme_ids: missing"),
            "{err}"
        );

        let Err(err) = stream_units(
            r#"{"phoneme_ids": [1, 2], "prosody_features": [null]}"#,
            &SynthesisParams::default(),
        ) else {
            return Err("a prosody length mismatch must fail".into());
        };
        assert!(err.to_string().contains("wrong-shape-time-dim"), "{err}");
        Ok(())
    }

    /// Issue #1421: a JSONL `text` line is one input, so its sentences all
    /// carry the Strategy C decision for the whole line, not their own.
    #[test]
    fn streaming_jsonl_text_line_decides_strategy_c_once() -> TestResult {
        for (line, want) in [
            (r#"{"text": "Hello world. How are you?"}"#, false),
            (r#"{"text": "How are you? Hello world."}"#, false),
            (r#"{"text": "Hi. Yes."}"#, true),
            (r#"{"text": "How are you?"}"#, true),
        ] {
            let units = stream_units(line, &SynthesisParams::default())?;
            assert!(!units.is_empty(), "{line}");
            for unit in &units {
                let StreamUnit::Text { input_is_short, .. } = unit else {
                    return Err(format!("text unit expected: {unit:?}").into());
                };
                assert_eq!(*input_is_short, want, "{line}: {unit:?}");
            }
        }
        Ok(())
    }

    /// Issue #1421: each `--batch` line is one streaming input (the
    /// non-streaming batch synthesizes, and decides Strategy C for, one line
    /// at a time); blank lines are no input.
    #[test]
    fn streaming_batch_inputs_are_one_per_line() {
        assert_eq!(
            batch_stream_inputs("Hi. Yes.\n\n   \nHello world. How are you?\n", None),
            vec![
                vec!["Hi.".to_string(), "Yes.".to_string()],
                vec!["Hello world.".to_string(), "How are you?".to_string()],
            ]
        );
    }

    #[test]
    fn streaming_stops_at_the_first_failed_sentence() -> TestResult {
        let calls = std::cell::Cell::new(0usize);
        let chunks = piper_plus::streaming::SentenceStream::new(
            stream_sentences("Ok. Bad. Never.", None),
            |s| {
                calls.set(calls.get() + 1);
                if s == "Bad." {
                    Err(piper_plus::PiperError::Inference("boom".to_string()))
                } else {
                    Ok(fake_result(1))
                }
            },
        );
        let mut buf = Vec::new();
        let result = write_stream_chunks(sentence_stream_items(chunks), 0.0, &mut buf);
        let Err(err) = result else {
            return Err("the second sentence fails".into());
        };
        assert!(format!("{err:#}").contains("Synthesis failed for chunk 2"));
        assert_eq!(calls.get(), 2, "the third sentence is never synthesized");
        assert_eq!(
            buf,
            1i16.to_le_bytes().to_vec(),
            "only sentence 1 was written"
        );
        Ok(())
    }
}
