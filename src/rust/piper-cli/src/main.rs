use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;

use piper_plus::phonemize::custom_dict::CustomDictionary;
use piper_plus::{
    OnnxEngine, PiperVoice, SynthesisParams, VoiceConfig, audio, config, input::JsonlReader,
};

/// サポートされている言語コード
const SUPPORTED_LANGUAGES: &[&str] = &["ja", "en", "zh", "ko", "es", "fr", "pt", "sv"];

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

    /// 生成ノイズスケール
    #[arg(long, default_value_t = 0.4)]
    noise_scale: f32,

    /// 音素長さスケール
    #[arg(long, default_value_t = 1.0)]
    length_scale: f32,

    /// 音素幅ノイズ
    #[arg(long, default_value_t = 0.5)]
    noise_w: f32,

    /// 実行デバイス
    #[arg(long, default_value = "auto")]
    device: String,

    /// デバッグログ出力
    #[arg(long)]
    debug: bool,

    /// テキスト直接入力 (JSONL stdin をバイパス)
    #[arg(short, long)]
    text: Option<String>,

    /// 音素化の言語を指定 [ja, en, zh, ko, es, fr, pt, sv] (デフォルト: 自動検出)
    #[arg(short, long)]
    language: Option<String>,

    /// カスタム辞書パス (複数指定可)
    #[arg(long = "custom-dict")]
    custom_dicts: Vec<PathBuf>,

    /// ストリーミング合成 (センテンス単位で逐次出力)
    #[arg(long)]
    stream: bool,

    /// 音素タイミングを PATH に書き出す (- で stdout、形式は --timing-format、--text 入力のみ。duration 出力を持つモデルが必要)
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

    /// Pre-computed speaker embedding file (raw binary float32)
    #[arg(long, value_name = "PATH")]
    speaker_embedding: Option<PathBuf>,

    /// Speaker encoder ONNX model path (required for --reference-audio)
    #[arg(long, value_name = "PATH")]
    speaker_encoder_model: Option<PathBuf>,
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
    // ライブラリは制御文字を除いてから SSML を検出するので、同じ順で見る。
    let text = piper_plus::streaming::strip_control_chars(synthesized_text);
    if !piper_plus::ssml::SsmlParser::is_ssml(&text) {
        append_silence(audio, sample_rate, silence_seconds);
    }
}

/// f32 の値を、その最短の 10 進表記が表す f64 にする。`f64::from(0.03f32)` は
/// 0.029999999329… になり、SSML の文末無音 round_half_even(0.03 × 22050) が
/// 662 でなく 661 になる (#1080)。`--sentence-silence 0.03` を Python と同じ
/// 0.03 として扱うため、表記を経由する (平文の `append_silence` も同じ)。
fn f32_as_decimal_f64(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// CLI引数から SynthesisParams を構築する。
fn build_synthesis_params(cli: &Cli, speaker_emb: Option<Vec<f32>>) -> Result<SynthesisParams> {
    Ok(SynthesisParams {
        phoneme_silence: parse_phoneme_silence(&cli.phoneme_silence)?,
        speaker_id: cli.speaker,
        language_override: cli.language.clone(),
        noise_scale: cli.noise_scale,
        length_scale: cli.length_scale,
        noise_w: cli.noise_w,
        speaker_embedding: speaker_emb,
        sentence_silence: f32_as_decimal_f64(cli.sentence_silence),
    })
}

/// `--text` の合成結果から音素タイミングを組み立てる。モデルが durations を
/// 返さないときは `None`。
fn text_timing(
    result: &piper_plus::SynthesisResult,
    phoneme_id_map: &HashMap<String, Vec<i64>>,
) -> Result<Option<piper_plus::timing::TimingResult>> {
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
        piper_plus::timing::DEFAULT_HOP_LENGTH,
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

/// `--output-timing PATH` の書き出し。Go / C# の CLI と同じく、JSON は末尾に
/// 改行を付け、`-` は stdout に書く。
fn write_timing_output(
    path: &str,
    timing: &piper_plus::timing::TimingResult,
    format: &str,
) -> Result<()> {
    let mut data = format_timing(timing, format)?;
    if format == "json" {
        data.push('\n');
    }
    if path == "-" {
        use std::io::Write;
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(data.as_bytes())
            .and_then(|()| stdout.flush())
            .context("Failed to write timing to stdout")?;
    } else {
        std::fs::write(path, data).with_context(|| format!("Failed to write timing to {path}"))?;
        tracing::info!("Wrote phoneme timing ({}): {}", format, path);
    }
    Ok(())
}

fn jsonl_output_path(
    directory: Option<&std::path::Path>,
    file: Option<&str>,
    record: Option<&str>,
    index: u64,
) -> PathBuf {
    if let Some(directory) = directory {
        return directory.join(
            record
                .map(str::to_string)
                .unwrap_or_else(|| format!("{index}.wav")),
        );
    }
    if let Some(file) = file {
        return PathBuf::from(file);
    }
    directory.unwrap_or_else(|| std::path::Path::new(".")).join(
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
    if SHOWN.swap(true, Ordering::SeqCst) {
        return;
    }
    for line in lines {
        eprintln!("{line}");
    }
    eprintln!("{}", piper_plus::model_download::MODEL_NOTICE_FOOTER);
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

fn main() -> Result<()> {
    let cli = Cli::parse();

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
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(env_filter)),
        )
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
    // 黙って無視せず、モデルを読む前に止める。
    if cli.output_timing.is_some() && (cli.text.is_none() || cli.stream) {
        anyhow::bail!(
            "--output-timing is only supported with --text (not with --stream, --batch or JSONL stdin)"
        );
    }

    // Speaker conditioning の排他チェック (model 読み込みより前に fail-fast)。
    // engine 側 `SynthesisRequest::validate()` と仕様一致。
    if cli.reference_audio.is_some() && cli.speaker_embedding.is_some() {
        anyhow::bail!("--reference-audio and --speaker-embedding are mutually exclusive");
    }
    if cli.speaker.is_some() && cli.speaker_embedding.is_some() {
        anyhow::bail!("--speaker-id and --speaker-embedding are mutually exclusive");
    }

    // --model は standalone コマンド以外では必須 (env: PIPER_PLUS_DEFAULT_MODEL)
    // ファイルパス、モデル名、エイリアスのいずれかで指定可能
    let model_path = {
        let model_str = model_arg.as_ref().ok_or_else(|| {
            anyhow::anyhow!("--model is required for synthesis (or set PIPER_PLUS_DEFAULT_MODEL env var). Only --list-devices, --list-models, and --download-model work without it.")
        })?;
        let model_str = model_str.to_string_lossy();
        // 入力 (名前・パス・URL) で判定し、解決後のファイル名でも判定する
        // (部分一致や説明一致で解決したときもファイル名で拾うため)。
        print_model_notice_once(&[&model_str]);
        let resolved =
            piper_plus::model_download::resolve_model_path(&model_str, model_dir_arg.as_deref())
                .context("Failed to resolve model")?;
        print_model_notice_once(&[&resolved.to_string_lossy()]);
        resolved
    };

    // config.json 検出 (env: PIPER_PLUS_DEFAULT_CONFIG)
    let config_path = config::VoiceConfig::resolve_config_path(&model_path, config_arg.as_deref())
        .context("config.json not found")?;

    tracing::info!("Config: {}", config_path.display());

    // 設定読み込み
    let voice_config = VoiceConfig::load(&config_path).context("Failed to load config.json")?;

    tracing::info!(
        "Model: speakers={}, languages={}, type={:?}",
        voice_config.num_speakers,
        voice_config.num_languages,
        voice_config.phoneme_type,
    );

    // 出力ディレクトリ作成
    if let Some(ref dir) = cli.output_dir {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("Failed to create output dir: {}", dir.display()))?;
    }

    // stdout 出力モード判定
    let output_to_stdout = cli.output_file.as_deref() == Some("-");

    // --language バリデーション
    if let Some(ref lang) = cli.language
        && !SUPPORTED_LANGUAGES.contains(&lang.as_str())
    {
        anyhow::bail!(
            "Unsupported language: '{}'. Supported languages: {}",
            lang,
            SUPPORTED_LANGUAGES.join(", "),
        );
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

    let speaker_emb: Option<Vec<f32>> = if let Some(ref emb_path) = cli.speaker_embedding {
        Some(load_speaker_embedding(emb_path)?)
    } else if let Some(ref ref_audio) = cli.reference_audio {
        let enc_model = cli.speaker_encoder_model.as_ref().unwrap();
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

        // Load custom dictionaries
        let custom_dict = if !cli.custom_dicts.is_empty() {
            let mut dict = CustomDictionary::new();
            for path in &cli.custom_dicts {
                match dict.load_dictionary(path) {
                    Ok(()) => tracing::info!("Loaded custom dictionary: {}", path.display()),
                    Err(e) => {
                        tracing::error!(
                            "Failed to load custom dictionary {}: {}",
                            path.display(),
                            e
                        )
                    }
                }
            }
            Some(dict)
        } else {
            None
        };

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

        let params = build_synthesis_params(&cli, speaker_emb.clone())?;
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
            audio::write_wav(&path, sample_rate, &audio_data)
                .with_context(|| format!("Failed to write {}", path.display()))?;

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

        // Load custom dictionaries
        let custom_dict = if !cli.custom_dicts.is_empty() {
            let mut dict = CustomDictionary::new();
            for path in &cli.custom_dicts {
                match dict.load_dictionary(path) {
                    Ok(()) => tracing::info!("Loaded custom dictionary: {}", path.display()),
                    Err(e) => {
                        tracing::error!(
                            "Failed to load custom dictionary {}: {}",
                            path.display(),
                            e
                        )
                    }
                }
            }
            Some(dict)
        } else {
            None
        };

        // 言語ログ出力
        if let Some(ref lang) = cli.language {
            // 多言語モデルの場合: 指定言語が language_id_map に存在するか確認
            if voice_config.is_multilingual() {
                if let Some(&lid) = voice_config.language_id_map.get(lang.as_str()) {
                    tracing::info!("Language override: {} (lid={})", lang, lid);
                } else {
                    let available: Vec<&str> = voice_config
                        .language_id_map
                        .keys()
                        .map(|s| s.as_str())
                        .collect();
                    anyhow::bail!(
                        "Language '{}' is not available in this model. Available: {}",
                        lang,
                        available.join(", "),
                    );
                }
            } else {
                tracing::info!(
                    "Language specified: {} (model is monolingual, language detection handled by phonemizer)",
                    lang
                );
            }
        } else {
            tracing::info!("Language: auto-detect (from phonemizer)");
        }

        if cli.stream {
            // --stream --text: センテンス単位で分割して逐次合成
            // 制御文字を除いてから分ける (ライブラリの入口と同じ、#1080)。
            let sentences = piper_plus::streaming::split_input_sentences(text);
            if sentences.is_empty() {
                anyhow::bail!("No sentences found in input text");
            }

            tracing::info!("Streaming mode: {} sentence(s)", sentences.len());

            let output_dir = cli
                .output_dir
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("--output-dir is required for --stream mode"))?;

            let params = build_synthesis_params(&cli, speaker_emb.clone())?;
            // カスタム辞書は分割後の文ごとに当てる (置換結果の句読点で文境界が
            // 変わらないように)。合成は 1 文ずつ、チャンクを取り出すたびに走る。
            let texts_to_synth: Vec<String> = sentences
                .iter()
                .map(|sentence| match custom_dict {
                    Some(ref dict) => {
                        let modified = dict.apply_to_text(sentence);
                        if modified != *sentence {
                            tracing::debug!("Custom dict: \"{}\" -> \"{}\"", sentence, modified);
                        }
                        modified
                    }
                    None => sentence.clone(),
                })
                .collect();
            for (i, (chunk, sentence)) in voice
                .synthesize_sentences(texts_to_synth, &params)
                .zip(&sentences)
                .enumerate()
            {
                let idx = i + 1;
                let chunk =
                    chunk.with_context(|| format!("Synthesis failed for sentence {}", idx))?;
                let result = chunk.result;

                // --sentence-silence: 文末に無音を追加 (SSML はライブラリが足す)
                let sample_rate = result.sample_rate;
                let audio_seconds = result.audio_seconds;
                let mut audio_data = result.audio;
                append_sentence_silence(
                    &mut audio_data,
                    sample_rate,
                    cli.sentence_silence,
                    &chunk.sentence,
                );

                let filename = format!("chunk_{:04}.wav", idx);
                let path = output_dir.join(&filename);
                audio::write_wav(&path, sample_rate, &audio_data)
                    .with_context(|| format!("Failed to write {}", path.display()))?;

                tracing::info!(
                    "Stream chunk [{}/{}]: \"{}\", {:.3}s audio -> {}",
                    idx,
                    sentences.len(),
                    sentence,
                    audio_seconds,
                    path.display(),
                );
            }

            tracing::info!("Streaming complete: {} chunks written", sentences.len());
        } else {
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
                    .phonemize_to_ids_with_language(&text_to_synth, cli.language.as_deref())
                    .context("Failed to phonemize text")?;
                let json =
                    serde_json::to_string(&ids).context("Failed to serialize phoneme IDs")?;
                println!("{}", json);
                return Ok(());
            }

            let params = build_synthesis_params(&cli, speaker_emb.clone())?;
            let result = voice
                .synthesize_with_params(&text_to_synth, &params)
                .context("Failed to synthesize text")?;

            tracing::info!(
                "Synthesized: {:.3}s audio, {:.3}s infer, RTF={:.3}",
                result.audio_seconds,
                result.infer_seconds,
                result.real_time_factor(),
            );

            // --timing (非推奨): 音素タイミングを stderr に出力
            if let Some(ref format) = cli.timing {
                match text_timing(&result, &voice.config().phoneme_id_map) {
                    Ok(Some(timing)) => eprintln!("{}", format_timing(&timing, format)?),
                    Ok(None) => {
                        tracing::warn!("Model does not output duration tensor; --timing ignored.")
                    }
                    Err(e) => tracing::warn!("Timing extraction failed: {}", e),
                }
            }

            // --output-timing: 音素タイミングをファイル (- で stdout) に書き出す
            if let Some(ref path) = cli.output_timing {
                let timing = text_timing(&result, &voice.config().phoneme_id_map)
                    .context("Timing extraction failed")?
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "--output-timing needs a model with a 'durations' output; this model returned none"
                        )
                    })?;
                write_timing_output(path, &timing, &cli.timing_format)?;
            }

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
                audio::write_raw_to_stdout(&audio_data)
                    .context("Failed to write raw PCM to stdout")?;
            } else if output_to_stdout {
                audio::write_wav_to_stdout(sample_rate, &audio_data)
                    .context("Failed to write WAV to stdout")?;
            } else if let Some(ref dir) = cli.output_dir {
                let path = dir.join("output.wav");
                audio::write_wav(&path, sample_rate, &audio_data)
                    .with_context(|| format!("Failed to write {}", path.display()))?;
                tracing::info!("Wrote: {}", path.display());
            } else if let Some(ref file) = cli.output_file {
                let path = PathBuf::from(file);
                audio::write_wav(&path, sample_rate, &audio_data)
                    .with_context(|| format!("Failed to write {}", path.display()))?;
                tracing::info!("Wrote: {}", path.display());
            } else {
                // デフォルト: output.wav に出力
                let path = PathBuf::from("output.wav");
                audio::write_wav(&path, sample_rate, &audio_data)
                    .with_context(|| format!("Failed to write {}", path.display()))?;
                tracing::info!("Wrote: {}", path.display());
            }
        }
    } else {
        // JSONL stdin パイプライン (既存)
        let mut engine = OnnxEngine::load(&model_path, &voice_config, &cli.device)
            .context("Failed to load ONNX model")?;

        // ORT warmup: JIT 最適化キャッシュを温める (失敗は非致命的)
        if !cli.no_warmup {
            tracing::info!("Warming up ORT session...");
            if let Err(e) = engine.warmup(piper_plus::DEFAULT_WARMUP_RUNS) {
                tracing::warn!("Warmup failed (non-fatal): {}", e);
            }
        }

        let stdin = std::io::stdin();
        let reader = JsonlReader::new(stdin.lock());
        let mut utt_count = 0u64;

        for result in reader {
            let utterance = result.context("Failed to parse JSONL line")?;
            utt_count += 1;

            // output_file を先に取り出す (to_request が self を消費するため)
            let output_file = utterance.output_file.clone();

            // SynthesisRequest 構築 (move semantics — clone を回避)
            let mut request = utterance.to_request(cli.noise_scale, cli.length_scale, cli.noise_w);

            // CLI の speaker_id / speaker_embedding でオーバーライド
            if let Some(sid) = cli.speaker {
                request.speaker_id = Some(sid);
            }
            if speaker_emb.is_some() {
                request.speaker_embedding = speaker_emb.clone();
            }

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
            if output_to_stdout {
                audio::write_wav_to_stdout(sample_rate, &audio_data)
                    .context("Failed to write WAV to stdout")?;
            } else {
                let output_path = jsonl_output_path(
                    cli.output_dir.as_deref(),
                    cli.output_file.as_deref(),
                    output_file.as_deref(),
                    utt_count,
                );
                audio::write_wav(&output_path, sample_rate, &audio_data)
                    .with_context(|| format!("Failed to write {}", output_path.display()))?;
                tracing::info!("Wrote: {}", output_path.display());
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

/// Load speaker embedding from a raw binary file (192 float32 = 768 bytes)
/// or a NumPy .npy file (header + 192 float32).
fn load_speaker_embedding(path: &std::path::Path) -> Result<Vec<f32>> {
    const EXPECTED_DIM: usize = 192;

    let bytes = std::fs::read(path)
        .with_context(|| format!("Cannot open speaker embedding: {}", path.display()))?;

    let embedding: Vec<f32> = if bytes.len() >= 6 && bytes[0] == 0x93 && bytes[1..6] == *b"NUMPY" {
        // NumPy .npy format: bytes[6] = major version, bytes[7] = minor version
        let major = bytes[6];
        let data_offset = if major == 1 {
            // v1.0: header_len is u16 at bytes[8..10], data starts at 10 + header_len
            let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            10 + header_len
        } else {
            // v2.0+: header_len is u32 at bytes[8..12], data starts at 12 + header_len
            let header_len =
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            12 + header_len
        };
        let num_floats = (bytes.len() - data_offset) / 4;
        let mut emb = Vec::with_capacity(num_floats);
        for i in 0..num_floats {
            let offset = data_offset + i * 4;
            let val = f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            emb.push(val);
        }
        emb
    } else {
        // Raw binary
        let num_floats = bytes.len() / 4;
        let mut emb = Vec::with_capacity(num_floats);
        for i in 0..num_floats {
            let offset = i * 4;
            let val = f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            emb.push(val);
        }
        emb
    };

    if embedding.len() != EXPECTED_DIM {
        tracing::warn!(
            "Speaker embedding has {} values, expected {}; padding/truncating",
            embedding.len(),
            EXPECTED_DIM
        );
        let mut padded = vec![0.0f32; EXPECTED_DIM];
        let copy_len = embedding.len().min(EXPECTED_DIM);
        padded[..copy_len].copy_from_slice(&embedding[..copy_len]);
        return Ok(padded);
    }

    Ok(embedding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
        assert_eq!(
            jsonl_output_path(None, None, None, 1),
            PathBuf::from("./1.wav")
        );
        assert_eq!(
            jsonl_output_path(None, None, Some("named.wav"), 2),
            PathBuf::from("./named.wav")
        );
        assert_eq!(
            jsonl_output_path(None, Some("explicit.wav"), Some("ignored.wav"), 1),
            PathBuf::from("explicit.wav")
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
        let params = build_synthesis_params(&cli, None)?;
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

    #[test]
    fn test_load_speaker_embedding_raw_binary() {
        let values: Vec<f32> = (0..192).map(|i| i as f32 * 0.01).collect();
        let (_file, path) = write_raw_floats(&values);
        let emb = load_speaker_embedding(&path).expect("load_speaker_embedding");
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

    #[test]
    fn test_load_speaker_embedding_wrong_size_pads() {
        // Write only 100 floats — should be padded/truncated to 192
        let values: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let (_file, path) = write_raw_floats(&values);
        let emb = load_speaker_embedding(&path).expect("load_speaker_embedding");
        assert_eq!(emb.len(), 192, "result must be padded to 192");
        // First 100 values should match the input
        for (i, &v) in emb.iter().take(100).enumerate() {
            assert!(
                (v - i as f32).abs() < 1e-5,
                "value mismatch at index {}: got {}, expected {}",
                i,
                v,
                i as f32
            );
        }
        // Remaining values should be zero-padded
        for (i, &v) in emb.iter().enumerate().skip(100) {
            assert_eq!(v, 0.0f32, "expected zero padding at index {}, got {}", i, v);
        }
    }
}
