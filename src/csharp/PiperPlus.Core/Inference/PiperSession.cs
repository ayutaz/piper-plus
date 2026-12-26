using System;
using System.Collections.Generic;
using System.Threading;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Inference result containing synthesized audio and optional per-phoneme durations.
/// </summary>
/// <param name="Audio">Peak-normalized 16-bit PCM audio samples.</param>
/// <param name="Durations">
/// Per-phoneme durations (in frames) with shape <c>[phoneme_length]</c>, or
/// <c>null</c> when the model does not produce a <c>durations</c> output tensor.
/// </param>
public record SynthesisResult(short[] Audio, float[]? Durations);

/// <summary>
/// Input parameters for a single TTS synthesis call.
/// Mirrors the VITS inference signature used by the C++ and Python runtimes.
/// </summary>
/// <param name="PhonemeIds">Phoneme ID sequence produced by the phonemizer.</param>
/// <param name="SpeakerId">Speaker index for multi-speaker models (ignored when the model has no <c>sid</c> input).</param>
/// <param name="ProsodyFeatures">
/// Flat array of A1/A2/A3 values, length = <c>PhonemeIds.Length * 3</c>.
/// Layout: <c>[a1_0, a2_0, a3_0, a1_1, a2_1, a3_1, ...]</c>.
/// Pass <c>null</c> to use zeros (the model default).
/// </param>
/// <param name="NoiseScale">Noise scale for the stochastic duration predictor (higher = more variation). Range <c>[0, 5]</c>.</param>
/// <param name="LengthScale">Length / speed scale (higher = slower speech). Range <c>(0, 5]</c>.</param>
/// <param name="NoiseW">Noise scale W for the stochastic duration predictor. Range <c>[0, 5]</c>.</param>
/// <param name="SpeakerEmbedding">
/// Optional speaker embedding for voice cloning, as wide as the model's
/// <c>speaker_embedding</c> input declares (192 for zero-shot CAM++ exports,
/// 256 for v1.12 voice-cloning exports). A model that also declares
/// <c>sid</c> still gets <c>sid</c> (<see cref="SpeakerId"/>, which must then
/// be 0), and a declared <c>speaker_embedding_mask</c> gets 1
/// (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed]</c>).
/// </param>
public record SynthesisInput(
    long[] PhonemeIds,
    int SpeakerId = 0,
    int LanguageId = 0,
    long[]? ProsodyFeatures = null,
    float NoiseScale = 0.4f,
    float LengthScale = 1.0f,
    float NoiseW = 0.5f,
    float[]? SpeakerEmbedding = null)
{
    /// <summary>
    /// Validates that the scales are in range and that <see cref="SpeakerId"/>
    /// and <see cref="SpeakerEmbedding"/> are not both used in the same
    /// synthesis call. Every <see cref="PiperSession"/> synthesis method calls
    /// this first.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Speaker selection is mutually exclusive: a model is conditioned on either
    /// a discrete speaker index (<c>sid</c>) or a continuous speaker embedding
    /// vector (<c>speaker_embedding</c>), never both. Mixing them yields an
    /// undefined identity and is treated as a caller error rather than silently
    /// preferring one branch. <see cref="SpeakerId"/> is considered "set" when
    /// it is non-zero (the record's default is <c>0</c>); a non-empty
    /// <see cref="SpeakerEmbedding"/> array is considered "set".
    /// </para>
    /// <para>
    /// Mirrors the same check applied by the Python / Rust / Go runtimes when
    /// the user passes both <c>speaker_id</c> and a reference audio / embedding.
    /// </para>
    /// <para>
    /// Scale ranges (Issue #1084, <c>docs/spec/inference-input-contract.toml</c>
    /// <c>[scales]</c>): <see cref="NoiseScale"/> and <see cref="NoiseW"/> in
    /// <c>[0, 5]</c>, <see cref="LengthScale"/> in <c>(0, 5]</c>; NaN and the
    /// infinities are rejected.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when a scale is out of range, NaN or infinite. The message starts
    /// with <c>piper-plus: scales: &lt;code&gt;</c> followed by the value, e.g.
    /// <c>piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])</c>.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// Thrown when both a non-zero <see cref="SpeakerId"/> and a non-empty
    /// <see cref="SpeakerEmbedding"/> are supplied.
    /// </exception>
    public void Validate()
    {
        ScaleRange.Validate(NoiseScale, LengthScale, NoiseW);

        bool hasSpeakerId = SpeakerId != 0;
        bool hasSpeakerEmbedding = SpeakerEmbedding is not null && SpeakerEmbedding.Length > 0;

        if (hasSpeakerId && hasSpeakerEmbedding)
        {
            throw new ArgumentException(
                "SpeakerId and SpeakerEmbedding are mutually exclusive",
                nameof(SpeakerEmbedding));
        }
    }
}

/// <summary>
/// Runs ONNX inference against a loaded <see cref="PiperModel"/> and converts
/// the float32 audio output to int16 PCM samples.
/// </summary>
/// <remarks>
/// <para>
/// This class does <b>not</b> own the <see cref="PiperModel"/> and therefore does not
/// implement <see cref="IDisposable"/>. The caller (or the model itself) is responsible
/// for disposing the underlying <see cref="InferenceSession"/>.
/// </para>
/// <para>
/// The inference flow mirrors the C++ implementation in <c>piper.cpp:synthesize</c> and
/// the Python implementation in <c>infer_onnx.py</c>:
/// <list type="number">
///   <item>Build the input tensors the graph declares (<c>input</c>, <c>input_lengths</c>,
///         <c>scales</c>, and <c>sid</c> / <c>lid</c> / <c>prosody_features</c> /
///         <c>speaker_embedding</c> / <c>speaker_embedding_mask</c> when declared;
///         <c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed]</c>).</item>
///   <item>Run <c>session.Run()</c>.</item>
///   <item>Read the <c>output</c> tensor by name (a graph without it is
///         <c>piper-plus: output: missing</c>), check that it is float32
///         (otherwise <c>piper-plus: output: wrong-dtype</c>), and flatten it.
///         A <c>durations</c> output that is not float32 is treated as absent
///         and <see cref="Logger"/> gets a warning that starts with
///         <c>piper-plus: durations: wrong-dtype</c>.</item>
///   <item>Peak-normalize and convert to int16 PCM.</item>
/// </list>
/// </para>
/// </remarks>
public sealed class PiperSession
{
    private readonly PiperModel _model;
    private ILogger _logger = NullLogger.Instance;

    /// <summary>
    /// Initializes a new instance of the <see cref="PiperSession"/> class.
    /// Initializes a new <see cref="PiperSession"/> bound to the given model.
    /// </summary>
    /// <param name="model">
    /// A loaded <see cref="PiperModel"/>. Must remain alive (undisposed) for
    /// the lifetime of this session.
    /// </param>
    public PiperSession(PiperModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
    }

    /// <summary>
    /// Seconds of silence (zero samples) appended after the synthesized audio.
    /// Mirrors <c>SynthesisConfig.sentenceSilenceSeconds</c> in the C++ implementation.
    /// Set to <c>0</c> to disable.
    /// </summary>
    public float SentenceSilenceSeconds { get; set; } = 0.2f;

    /// <summary>
    /// Receives the warning for a <c>durations</c> output that is not
    /// float32 (<c>piper-plus: durations: wrong-dtype</c>; the audio is still
    /// returned, without durations) and, at debug level, the inputs fed to
    /// each run (<c>ONNX feed: ...</c>). Defaults to
    /// <see cref="NullLogger.Instance"/>; setting <c>null</c> restores it.
    /// </summary>
    public ILogger Logger
    {
        get => _logger;
        set => _logger = value ?? NullLogger.Instance;
    }

    /// <summary>
    /// Called with the input names and tensors of every ONNX run, just
    /// before the run. Tests set it to check the values fed through the
    /// public entry points against <c>tests/fixtures/onnx_io_kinds/cases.json</c>
    /// <c>expected_feed</c>; production code leaves it <c>null</c>.
    /// </summary>
    internal Action<IReadOnlyList<string>, IReadOnlyList<OrtValue>>? FeedObserver { get; set; }

    /// <summary>
    /// Called with the input of every ONNX run, just before the run. Tests
    /// set it to count inferences through the public entry points (issue
    /// #1089); production code leaves it <c>null</c>.
    /// </summary>
    internal Action<SynthesisInput>? InferenceObserver { get; set; }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// <summary>
    /// Synthesize audio from phoneme IDs and return peak-normalized 16-bit PCM samples.
    /// </summary>
    /// <param name="input">Synthesis parameters including phoneme IDs and optional speaker/prosody data.</param>
    /// <returns>Mono int16 PCM audio at the model's sample rate.</returns>
    public short[] Synthesize(SynthesisInput input)
    {
        ArgumentNullException.ThrowIfNull(input);
        input.Validate();

        float[] raw = SynthesizeToFloat(input);
        short[] pcm = ConvertToInt16(raw);

        return AppendSentenceSilence(pcm, SentenceSilenceSeconds, _model.SampleRate);
    }

    /// <summary>
    /// Synthesize audio from phoneme IDs and return raw float32 samples
    /// before peak normalization. Useful when the caller wants to apply
    /// custom post-processing (denoising, gain, concatenation, etc.).
    /// </summary>
    /// <param name="input">Synthesis parameters including phoneme IDs and optional speaker/prosody data.</param>
    /// <returns>Raw float32 audio as produced by the ONNX model.</returns>
    public float[] SynthesizeToFloat(SynthesisInput input)
    {
        ArgumentNullException.ThrowIfNull(input);
        input.Validate();

        if (input.PhonemeIds.Length == 0)
        {
            return [];
        }

        return RunInferenceCore(input, includeDurations: false).Audio;
    }

    /// <summary>
    /// Synthesize audio from phoneme IDs and return peak-normalized 16-bit PCM samples
    /// together with optional per-phoneme duration information.
    /// </summary>
    /// <remarks>
    /// When the model exposes a <c>durations</c> output tensor (shape <c>[1, phoneme_length]</c>),
    /// the durations are extracted and returned. Otherwise <see cref="SynthesisResult.Durations"/>
    /// is <c>null</c>. This mirrors the C++ implementation in <c>piper.cpp:synthesize</c>.
    /// </remarks>
    /// <param name="input">Synthesis parameters including phoneme IDs and optional speaker/prosody data.</param>
    /// <returns>A <see cref="SynthesisResult"/> containing PCM audio and optional durations.</returns>
    public SynthesisResult SynthesizeWithDurations(SynthesisInput input)
    {
        ArgumentNullException.ThrowIfNull(input);
        input.Validate();

        if (input.PhonemeIds.Length == 0)
        {
            return new SynthesisResult([], null);
        }

        (float[]? audioFloat, float[]? durations) = RunInferenceCore(input, includeDurations: true);
        short[] pcm = ConvertToInt16(audioFloat);

        // Append sentence silence if configured.
        pcm = AppendSentenceSilence(pcm, SentenceSilenceSeconds, _model.SampleRate);

        return new SynthesisResult(pcm, durations);
    }

    /// <summary>
    /// Synthesize text as one utterance, or an SSML document segment by
    /// segment (Issue #1080).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Control characters are removed first
    /// (<see cref="Phonemize.TextSanitizer.StripControlChars"/>), then the
    /// text is checked with <see cref="Ssml.SsmlParser.IsSsml"/>. Plain text
    /// is <see cref="Synthesize"/> of <c>encode(text)</c>, as before.
    /// </para>
    /// <para>
    /// SSML goes through <see cref="SsmlSynthesizer.Synthesize"/>: each
    /// segment is <c>encode(segment text)</c> synthesized with its
    /// <see cref="SynthesisInput.LengthScale"/> multiplied by the segment's
    /// rate, a <c>&lt;break&gt;</c> is silence, and
    /// <see cref="SentenceSilenceSeconds"/> follows the document once, as
    /// Python <c>PiperVoice._synthesize_ssml_segments</c>, Go
    /// <c>Voice.Synthesize</c> and Rust <c>PiperVoice::synthesize_with_params</c>
    /// do. Markup never reaches <paramref name="encode"/>.
    /// </para>
    /// </remarks>
    /// <param name="text">Plain text or an SSML document.</param>
    /// <param name="encode">
    /// Turns a text (the whole plain text, or one SSML segment) into a
    /// <see cref="SynthesisInput"/>: G2P plus the speaker, language and scales.
    /// </param>
    /// <returns>Mono int16 PCM audio at the model's sample rate.</returns>
    /// <exception cref="ArgumentNullException">An argument is <c>null</c>.</exception>
    /// <exception cref="ArgumentException">
    /// The text is SSML longer than the size limit of the SSML contract
    /// (100000 code points); nothing is synthesized.
    /// </exception>
    public short[] SynthesizeText(string text, Func<string, SynthesisInput> encode)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(encode);

        text = Phonemize.TextSanitizer.StripControlChars(text);
        if (!Ssml.SsmlParser.IsSsml(text))
        {
            return Synthesize(encode(text));
        }

        return SsmlSynthesizer.Synthesize(
            text,
            _model.SampleRate,
            SentenceSilenceSeconds,
            (segment, rate) =>
            {
                SynthesisInput input = encode(segment);
                return ConvertToInt16(SynthesizeToFloat(input with { LengthScale = input.LengthScale * rate }));
            });
    }

    /// <summary>
    /// Sentence-level streaming: split <paramref name="text"/> with
    /// <see cref="Phonemize.TextSplitter.SplitSentences"/> and yield the audio
    /// of each sentence as soon as its inference finishes.
    /// </summary>
    /// <remarks>
    /// One <see cref="Synthesize"/> call per sentence, so each chunk ends with
    /// <see cref="SentenceSilenceSeconds"/> of silence. The whole text is never
    /// synthesized as one utterance. G2P for all sentences runs first (in
    /// parallel, see <see cref="SentenceStreamSynthesizer"/>); inference runs on
    /// the enumerating thread, one sentence per <c>MoveNext</c>. An SSML
    /// <c>&lt;speak&gt;</c> envelope stays one sentence.
    /// </remarks>
    /// <param name="text">Text to synthesize.</param>
    /// <param name="encodeSentence">
    /// Turns one sentence into a <see cref="SynthesisInput"/> (G2P plus the
    /// speaker, language and scales). May be called from several threads at once.
    /// </param>
    /// <returns>One <see cref="SentenceAudio"/> per sentence, in order; none for empty or whitespace-only text.</returns>
    /// <exception cref="ArgumentNullException">An argument is <c>null</c>.</exception>
    public IEnumerable<SentenceAudio> SynthesizeStream(string text, Func<string, SynthesisInput> encodeSentence)
    {
        ArgumentNullException.ThrowIfNull(text);

        // Control characters go before sentence splitting, so a leading one
        // does not hide an SSML envelope (input-sanitize contract, #1080).
        return SentenceStreamSynthesizer.Synthesize(
            Phonemize.TextSplitter.SplitSentences(Phonemize.TextSanitizer.StripControlChars(text)),
            encodeSentence,
            Synthesize);
    }

    /// <summary>
    /// Asynchronous form of <see cref="SynthesizeStream"/>: G2P and each
    /// sentence's inference run on the thread pool, one sentence at a time.
    /// </summary>
    /// <param name="text">Text to synthesize.</param>
    /// <param name="encodeSentence">
    /// Turns one sentence into a <see cref="SynthesisInput"/>. May be called
    /// from several threads at once.
    /// </param>
    /// <param name="cancellationToken">
    /// Checked at every sentence boundary; the sentence being synthesized
    /// finishes, then the stream throws <see cref="OperationCanceledException"/>.
    /// </param>
    /// <returns>One <see cref="SentenceAudio"/> per sentence, in order.</returns>
    /// <exception cref="ArgumentNullException">An argument is <c>null</c>.</exception>
    public IAsyncEnumerable<SentenceAudio> SynthesizeStreamAsync(
        string text,
        Func<string, SynthesisInput> encodeSentence,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);

        // Control characters go before sentence splitting, so a leading one
        // does not hide an SSML envelope (input-sanitize contract, #1080).
        return SentenceStreamSynthesizer.SynthesizeAsync(
            Phonemize.TextSplitter.SplitSentences(Phonemize.TextSanitizer.StripControlChars(text)),
            encodeSentence,
            Synthesize,
            cancellationToken);
    }

    /// <summary>
    /// <paramref name="pcm"/> followed by the sentence silence of plain text:
    /// <see cref="SentenceSilence.PlainSamples"/> zero samples.
    /// </summary>
    /// <param name="pcm">The synthesized audio.</param>
    /// <param name="seconds">Sentence silence in seconds; 0 or less adds nothing.</param>
    /// <param name="sampleRate">Sample rate of the audio.</param>
    /// <returns>The audio with the silence appended.</returns>
    internal static short[] AppendSentenceSilence(short[] pcm, float seconds, int sampleRate)
    {
        int silenceSamples = SentenceSilence.PlainSamples(seconds, sampleRate);
        if (silenceSamples <= 0)
        {
            return pcm;
        }

        var result = new short[pcm.Length + silenceSamples];
        pcm.CopyTo(result.AsSpan());

        // Remaining elements are already zero-initialized.
        return result;
    }

    // ------------------------------------------------------------------
    // Shared inference helper
    // ------------------------------------------------------------------

    /// <summary>
    /// Build input tensors, run ONNX inference, and return the raw float32 audio
    /// together with optional per-phoneme durations.
    /// <para>
    /// When the phoneme sequence is shorter than <see cref="ShortTextProcessor.MinPhonemeIds"/>,
    /// Strategies A and B are applied automatically:
    /// <list type="bullet">
    ///   <item><b>A</b>: Pad with pause IDs (0) after BOS / before EOS, then
    ///         trim leading/trailing silence from the output.</item>
    ///   <item><b>B</b>: Reduce <c>noiseScale</c> and <c>noiseW</c>
    ///         proportionally to stabilise the duration predictor.</item>
    /// </list>
    /// </para>
    /// </summary>
    /// <param name="input">Synthesis parameters.</param>
    /// <param name="includeDurations">
    /// When <c>true</c> and the model exposes a <c>durations</c> output,
    /// the durations are returned. The tensor is requested whenever the model
    /// has it, because the post-inference trims need it either way.
    /// </param>
    /// <returns>
    /// Raw float32 audio (shape squeezed to 1-D) and optional durations array.
    /// </returns>
    private (float[] Audio, float[]? Durations) RunInferenceCore(
        SynthesisInput input, bool includeDurations)
    {
        InferenceObserver?.Invoke(input);
        long[] phonemeIds = input.PhonemeIds;
        long[]? prosodyFlat = input.ProsodyFeatures;
        float noiseScale = input.NoiseScale;
        float noiseW = input.NoiseW;

        // ----- Strategy A: Silence Padding -----
        bool wasPadded = ShortTextProcessor.NeedsPadding(phonemeIds);
        int frontPad = 0;
        int backPad = 0;
        if (wasPadded)
        {
            (phonemeIds, prosodyFlat, frontPad, backPad) =
                ShortTextProcessor.PadPhonemeIds(phonemeIds, prosodyFlat);
        }

        // ----- Strategy B: Dynamic Scales Adjustment -----
        // Use the *original* length (before padding) for the ratio calculation.
        if (input.PhonemeIds.Length < ShortTextProcessor.MinPhonemeIds)
        {
            (noiseScale, noiseW) = ShortTextProcessor.AdjustScales(
                input.PhonemeIds.Length, noiseScale, noiseW);
        }

        // ----- Build input tensors -----
        // The feed follows the graph (docs/spec/onnx-io-signature.toml
        // [runtime_feed]): sid / lid whenever declared (sid also alongside an
        // embedding), speaker_embedding or zeros of the graph width, and the
        // mask only when declared. The OrtValues pin managed arrays; the feed
        // disposes them after Run().
        using OnnxFeed feed = OnnxFeed.Build(
            _model.Session.InputMetadata,
            phonemeIds,
            [noiseScale, input.LengthScale, noiseW],
            input.SpeakerId,
            input.LanguageId,
            prosodyFlat,
            input.SpeakerEmbedding);

        // ----- Build output names -----
        // Always request durations when the model has them: the
        // Strategy A and Issue #499 EOS-region trims below depend on
        // them. Gating this on includeDurations left Synthesize() and
        // SynthesizeToFloat() untrimmed. A graph without "output" is
        // "piper-plus: output: missing"; no other output is the audio.
        string[] outputNames = OnnxFeed.OutputNames(_model.Session.OutputMetadata);
        bool requestDurations = outputNames.Length == 2;

        if (Logger.IsEnabled(LogLevel.Debug))
        {
            Logger.LogDebug("ONNX feed: {Feed}", feed.Describe());
        }

        FeedObserver?.Invoke(feed.Names, feed.Values);

        // ----- Run inference -----
        using var runOptions = new RunOptions();
        using IDisposableReadOnlyCollection<OrtValue> results = _model.Session.Run(
            runOptions,
            feed.Names,
            feed.Values,
            outputNames);

        // Outputs come back in the order of outputNames, so they are read
        // by name. The audio must be float32 (shape [1, 1, T], or
        // [1, 1, 1, T] for legacy exports; flattened either way).
        float[] audio = OnnxFeed.ReadAudio(results[0]);

        // Extract durations BEFORE post-trim so the precise trimmer can
        // use them. Always copy out the full padded-sequence durations
        // first; the value returned to callers is truncated below to the
        // original phoneme length so timing alignment is preserved. A
        // non-float32 durations output is null here, with a warning: the
        // synthesis goes on as for a graph without durations.
        float[]? paddedDurations = requestDurations && results.Count >= 2
            ? OnnxFeed.ReadDurations(results[1], Logger)
            : null;

        // ----- Strategy A: Post-inference padding-induced trim -----
        // Prefer durations-based precise trim (issue #356); fall back to
        // legacy RMS trim only when durations are unavailable.
        if (wasPadded)
        {
            if (paddedDurations is not null)
            {
                audio = ShortTextProcessor.TrimPaddingByDurations(
                    audio, paddedDurations, frontPad, backPad, _model.HopSize);
            }
            else
            {
                audio = ShortTextProcessor.TrimSilence(audio);
            }
        }
        else if (paddedDurations is not null)
        {
            // Tier 1 workaround for Issue #499: even without short-text
            // padding, the EOS region carries decoder leakage that
            // sounds like the final syllable was repeated. Strategy A
            // above already handles this for padded inputs; this branch
            // applies the same EOS-region drop to long-text outputs.
            audio = ShortTextProcessor.TrimEosRegion(
                audio, paddedDurations, _model.HopSize);
        }

        // Truncate durations back to the original phoneme length for
        // timing consumers (they treat the padded extras as out-of-band).
        float[]? durations = paddedDurations;
        if (durations is not null && wasPadded && durations.Length > input.PhonemeIds.Length)
        {
            var trimmed = new float[input.PhonemeIds.Length];
            Array.Copy(durations, trimmed, input.PhonemeIds.Length);
            durations = trimmed;
        }

        return (audio, includeDurations ? durations : null);
    }

    // ------------------------------------------------------------------
    // Static helpers
    // ------------------------------------------------------------------

    /// <summary>
    /// Peak-normalize float32 audio and convert to 16-bit signed PCM.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The algorithm finds the absolute peak of the input and scales the entire
    /// signal so that the peak maps to <see cref="short.MaxValue"/> (32767).
    /// A minimum peak of 0.01 is enforced to avoid division-by-zero on near-silent
    /// audio.
    /// </para>
    /// <para>
    /// This matches the C++ implementation in <c>piper.cpp</c> and the Python
    /// <c>audio_float_to_int16</c> in <c>vits/utils.py</c>:
    /// <code>
    /// scale = 32767 / max(0.01, max(|sample|))
    /// sample_i16 = clamp(sample * scale, -32768, 32767)
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="audio">Raw float32 samples from the model.</param>
    /// <returns>Peak-normalized int16 PCM samples.</returns>
    public static short[] ConvertToInt16(ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty)
        {
            return [];
        }

        // Find absolute peak value.
        float maxVal = 0f;
        for (int i = 0; i < audio.Length; i++)
        {
            float abs = Math.Abs(audio[i]);
            if (abs > maxVal)
            {
                maxVal = abs;
            }
        }

        // Scale so that the peak maps to 32767; clamp minimum peak to avoid
        // amplifying near-silence to full scale.
        float scale = 32767.0f / Math.Max(0.01f, maxVal);

        var result = new short[audio.Length];
        for (int i = 0; i < audio.Length; i++)
        {
            result[i] = (short)Math.Clamp(audio[i] * scale, -32767f, 32767f);
        }

        return result;
    }
}
