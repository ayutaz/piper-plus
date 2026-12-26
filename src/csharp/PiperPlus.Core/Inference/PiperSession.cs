using System;
using System.Buffers;
using System.Collections.Generic;
using System.Threading;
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
/// <param name="NoiseScale">
/// Noise scale for the stochastic duration predictor (higher = more variation).
/// <c>null</c> (the default) uses the config's <c>inference.noise_scale</c>,
/// else 0.4 (<see cref="Config.InferenceScales"/>). Range <c>[0, 5]</c>.
/// </param>
/// <param name="LengthScale">
/// Length / speed scale (higher = slower speech). <c>null</c> (the default)
/// uses the config's <c>inference.length_scale</c>, else 1.0. Range <c>(0, 5]</c>.
/// </param>
/// <param name="NoiseW">
/// Noise scale W for the stochastic duration predictor. <c>null</c> (the
/// default) uses the config's <c>inference.noise_w</c> (or the legacy
/// <c>noise_scale_w</c>), else 0.5. Range <c>[0, 5]</c>.
/// </param>
/// <param name="SpeakerEmbedding">
/// Optional speaker embedding for zero-shot TTS, exactly
/// <see cref="PiperModel.SpeakerEmbeddingDim"/> values long.
/// When provided and the model has a <c>speaker_embedding</c> input,
/// this takes priority over <see cref="SpeakerId"/>.
/// </param>
public record SynthesisInput(
    long[] PhonemeIds,
    int SpeakerId = 0,
    int LanguageId = 0,
    long[]? ProsodyFeatures = null,
    float? NoiseScale = null,
    float? LengthScale = null,
    float? NoiseW = null,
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
    /// infinities are rejected. A scale left <c>null</c> is not checked here:
    /// the session fills it from the config's <c>inference</c> section (#1071)
    /// and checks the filled value before running the model.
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
        // Unset scales are filled from the config later and checked there;
        // the fallbacks stand in here because they are in range.
        ScaleRange.Validate(
            NoiseScale ?? Config.InferenceScales.DefaultNoiseScale,
            LengthScale ?? Config.InferenceScales.DefaultLengthScale,
            NoiseW ?? Config.InferenceScales.DefaultNoiseW);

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
///   <item>Build input tensors (<c>input</c>, <c>input_lengths</c>, <c>scales</c>,
///         optional <c>sid</c>, optional <c>prosody_features</c>).</item>
///   <item>Run <c>session.Run()</c>.</item>
///   <item>Squeeze the output float32 audio from shape <c>[1, 1, samples]</c>.</item>
///   <item>Peak-normalize and convert to int16 PCM.</item>
/// </list>
/// </para>
/// </remarks>
public sealed class PiperSession
{
    private readonly PiperModel _model;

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

        return AppendSentenceSilence(SynthesizeUtterance(input), SentenceSilenceSeconds, _model.SampleRate);
    }

    /// <summary>
    /// The int16 audio of one validated input without the sentence silence:
    /// the whole model output is normalised, then the int16 is trimmed
    /// (#1084). <see cref="Synthesize"/> and each SSML segment of
    /// <see cref="SynthesizeText"/> share it, so a segment gets the same
    /// post-processing as plain text, as Python's
    /// <c>synthesize_ids_to_raw</c> does for both.
    /// </summary>
    private short[] SynthesizeUtterance(SynthesisInput input)
        => input.PhonemeIds.Length == 0
            ? []
            : NormalizeAndTrim(RunInferenceCore(input, includeDurations: false));

    /// <summary>
    /// Synthesize audio from phoneme IDs and return raw float32 samples
    /// before peak normalization. Useful when the caller wants to apply
    /// custom post-processing (denoising, gain, concatenation, etc.).
    /// </summary>
    /// <remarks>
    /// The post-inference trim is applied to the float samples. Converting
    /// the result with <see cref="ConvertToInt16"/> is not the same as
    /// <see cref="Synthesize"/>: that path normalises the whole model output
    /// before trimming, so a peak in the trimmed part still sets the level.
    /// </remarks>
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

        RawInference raw = RunInferenceCore(input, includeDurations: false);
        return ShortTextProcessor.ApplyPostTrim(
            raw.Audio, raw.TrimDurations, raw.WasPadded, raw.FrontPad, raw.BackPad, _model.HopSize);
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

        RawInference raw = RunInferenceCore(input, includeDurations: true);

        // Normalise the whole model output, then trim the int16 (#1084).
        short[] pcm = AppendSentenceSilence(NormalizeAndTrim(raw), SentenceSilenceSeconds, _model.SampleRate);

        return new SynthesisResult(pcm, raw.Durations);
    }

    /// <summary>
    /// The int16 post-processing shared by <see cref="Synthesize"/>,
    /// <see cref="SynthesizeWithDurations"/> and the SSML segments of
    /// <see cref="SynthesizeText"/>: <see cref="ShortTextProcessor.NormalizeAndTrim"/>
    /// on the untrimmed model output.
    /// </summary>
    private short[] NormalizeAndTrim(RawInference raw)
        => ShortTextProcessor.NormalizeAndTrim(
            raw.Audio, raw.TrimDurations, raw.WasPadded, raw.FrontPad, raw.BackPad, _model.HopSize);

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

                // An unset length scale is the config.json inference value
                // (#1071); resolve it before the rate, or null * rate stays
                // null and the segment loses its rate.
                (_, float baseLengthScale, _) = Config.InferenceScales.Resolve(
                    input.NoiseScale, input.LengthScale, input.NoiseW, _model.Inference);
                input = input with { LengthScale = baseLengthScale * rate };
                input.Validate();

                // The int16 path of Synthesize (normalise, then trim; #1084),
                // not ConvertToInt16(SynthesizeToFloat(...)), which trims
                // before it normalises. The sentence silence follows the
                // document once (SsmlSynthesizer), not each segment.
                return SynthesizeUtterance(input);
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
    /// Untrimmed model output plus what the post-inference trim needs.
    /// </summary>
    /// <param name="Audio">Model output, squeezed to 1-D, not trimmed.</param>
    /// <param name="TrimDurations">Durations of the (padded) sequence, for the trim; <c>null</c> when the model has none.</param>
    /// <param name="WasPadded">Whether Strategy A padding was applied.</param>
    /// <param name="FrontPad">Pause IDs inserted after BOS.</param>
    /// <param name="BackPad">Pause IDs inserted before EOS.</param>
    /// <param name="Durations">Durations for callers (original phoneme length), or <c>null</c>.</param>
    private readonly record struct RawInference(
        float[] Audio,
        float[]? TrimDurations,
        bool WasPadded,
        int FrontPad,
        int BackPad,
        float[]? Durations);

    /// <summary>
    /// Build input tensors, run ONNX inference, and return the untrimmed
    /// float32 audio together with the trim parameters and optional
    /// per-phoneme durations. The callers apply the post-inference trim:
    /// <see cref="ShortTextProcessor.NormalizeAndTrim"/> for int16,
    /// <see cref="ShortTextProcessor.ApplyPostTrim"/> for float.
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
    /// Untrimmed float32 audio (shape squeezed to 1-D), trim parameters and
    /// optional durations array.
    /// </returns>
    private RawInference RunInferenceCore(
        SynthesisInput input, bool includeDurations)
    {
        InferenceObserver?.Invoke(input);
        long[] phonemeIds = input.PhonemeIds;
        long[]? prosodyFlat = input.ProsodyFeatures;

        // Explicit > config.json inference > fallback (#1071).
        (float noiseScale, float lengthScale, float noiseW) = Config.InferenceScales.Resolve(
            input.NoiseScale, input.LengthScale, input.NoiseW, _model.Inference);

        // The contract checks the values after unset ones are filled from the
        // config (inference-input-contract.toml [scales], #1084).
        ScaleRange.Validate(noiseScale, lengthScale, noiseW);

        // A caller's embedding must have the width resolved at load (#1082).
        // Checked before any tensor is pinned.
        if (_model.HasSpeakerEmbedding
            && input.SpeakerEmbedding is { Length: > 0 } callerEmbedding
            && callerEmbedding.Length != _model.SpeakerEmbeddingDim)
        {
            throw new ArgumentException(
                SpeakerEmbeddingWidth.ErrorPrefix
                + $"wrong-dim (got {callerEmbedding.Length} values, "
                + $"the model's speaker_embedding input is {_model.SpeakerEmbeddingDim} wide)",
                nameof(input));
        }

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

        int phonemeLength = phonemeIds.Length;

        // ----- Build input tensors -----
        // All OrtValues pin managed arrays; dispose them after Run().

        // input: [1, phoneme_length]
        using var inputTensor = OrtValue.CreateTensorValueFromMemory(
            phonemeIds, new long[] { 1, phonemeLength });

        // input_lengths: [1]
        long[] lengths = new long[] { phonemeLength };
        using var inputLengths = OrtValue.CreateTensorValueFromMemory(
            lengths, new long[] { 1 });

        // scales: [3] -- noise_scale, length_scale, noise_w
        float[] scales = new float[] { noiseScale, lengthScale, noiseW };
        using var scalesTensor = OrtValue.CreateTensorValueFromMemory(
            scales, new long[] { 3 });

        // Collect names and values in order.
        var inputNames = new List<string>(6) { "input", "input_lengths", "scales" };
        var inputValues = new List<OrtValue>(6) { inputTensor, inputLengths, scalesTensor };

        // sid (optional): [1] — speaker ID for multi-speaker models.
        // Send sid when the model has a sid input AND either:
        //   - the model has no speaker_embedding input (sid-only model), or
        //   - the model has speaker_embedding but no embedding was provided (dual-mode fallback)
        OrtValue? sidTensor = null;
        if (_model.HasSpeakerId && (!_model.HasSpeakerEmbedding || input.SpeakerEmbedding is null))
        {
            long[] sidArray = new long[] { input.SpeakerId };
            sidTensor = OrtValue.CreateTensorValueFromMemory(sidArray, new long[] { 1 });
            inputNames.Add("sid");
            inputValues.Add(sidTensor);
        }

        // lid (optional): [1] -- language ID for multilingual models
        OrtValue? lidTensor = null;
        if (_model.HasLanguageId)
        {
            long[] lidArray = new long[] { input.LanguageId };
            lidTensor = OrtValue.CreateTensorValueFromMemory(lidArray, new long[] { 1 });
            inputNames.Add("lid");
            inputValues.Add(lidTensor);
        }

        // prosody_features (optional): [1, phoneme_length, 3]
        // Use ArrayPool for the zero-filled fallback array to avoid per-call allocations
        // when no prosody data is provided. The rented buffer must stay alive through
        // Session.Run() because OrtValue pins the managed array.
        OrtValue? prosodyTensor = null;
        long[]? rentedProsody = null;
        if (_model.HasProsody)
        {
            long[] prosodyArray;
            int prosodySize = phonemeLength * 3;
            if (prosodyFlat is not null
                && prosodyFlat.Length == prosodySize)
            {
                prosodyArray = prosodyFlat;
            }
            else if (prosodySize > 64)
            {
                // Pool the zero-fill buffer for non-trivial sizes.
                rentedProsody = ArrayPool<long>.Shared.Rent(prosodySize);
                Array.Clear(rentedProsody, 0, prosodySize);
                prosodyArray = rentedProsody;
            }
            else
            {
                // Small arrays: plain allocation is cheaper than pool overhead.
                prosodyArray = new long[prosodySize];
            }

            prosodyTensor = OrtValue.CreateTensorValueFromMemory(
                prosodyArray, new long[] { 1, phonemeLength, 3 });
            inputNames.Add("prosody_features");
            inputValues.Add(prosodyTensor);
        }

        // speaker_embedding (optional): [1, embedding_dim], the width
        // resolved when the model was loaded (#1082).
        OrtValue? speakerEmbTensor = null;
        bool hasEmbedding = input.SpeakerEmbedding is not null && input.SpeakerEmbedding.Length > 0;
        if (_model.HasSpeakerEmbedding)
        {
            int embDim = _model.SpeakerEmbeddingDim!.Value;
            if (hasEmbedding)
            {
                speakerEmbTensor = OrtValue.CreateTensorValueFromMemory(
                    input.SpeakerEmbedding, [1, embDim]);
                inputNames.Add("speaker_embedding");
                inputValues.Add(speakerEmbTensor);
            }
            else
            {
                // Model supports it but no embedding provided — send zeros.
                float[] zeroEmb = new float[embDim];
                speakerEmbTensor = OrtValue.CreateTensorValueFromMemory(zeroEmb, [1, embDim]);
                inputNames.Add("speaker_embedding");
                inputValues.Add(speakerEmbTensor);
            }
        }

        // speaker_embedding_mask (optional, Issue #426 dual-input path): [1, 1]
        // PR #222 ZS exports may omit this; only feed when the model declares it.
        // mask=1 → use embedding; mask=0 → fall back to sid (emb_g(sid)).
        OrtValue? speakerEmbMaskTensor = null;
        if (_model.HasSpeakerEmbeddingMask)
        {
            long[] maskValue = [hasEmbedding ? 1L : 0L];
            speakerEmbMaskTensor = OrtValue.CreateTensorValueFromMemory(maskValue, [1, 1]);
            inputNames.Add("speaker_embedding_mask");
            inputValues.Add(speakerEmbMaskTensor);
        }

        try
        {
            // ----- Build output names -----
            // Always request durations when the model has them: the
            // Strategy A and Issue #499 EOS-region trims below depend on
            // them. Gating this on includeDurations left Synthesize() and
            // SynthesizeToFloat() untrimmed.
            bool requestDurations = _model.HasDurationOutput;
            string[] outputNames = requestDurations
                ? ["output", "durations"]
                : ["output"];

            // ----- Run inference -----
            using var runOptions = new RunOptions();
            using IDisposableReadOnlyCollection<OrtValue> results = _model.Session.Run(
                runOptions,
                inputNames,
                inputValues,
                outputNames);

            // Output shape: [1, 1, audio_samples] -- squeeze to 1-D.
            ReadOnlySpan<float> outputSpan = results[0].GetTensorDataAsSpan<float>();
            float[] audio = outputSpan.ToArray();

            // Extract durations BEFORE post-trim so the precise trimmer can
            // use them. Always copy out the full padded-sequence durations
            // first; the value returned to callers is truncated below to the
            // original phoneme length so timing alignment is preserved.
            float[]? paddedDurations = null;
            if (requestDurations && results.Count >= 2)
            {
                ReadOnlySpan<float> durSpan = results[1].GetTensorDataAsSpan<float>();
                paddedDurations = durSpan.ToArray();
            }

            // ----- Strategy A: Post-inference padding-induced trim -----
            // Not applied here: the int16 paths normalise the whole output
            // first and trim afterwards (#1084), the float path trims the
            // float. Durations-based trim (issue #356), RMS fallback without
            // durations, EOS-region trim without padding (Issue #499 Tier 1).

            // Truncate durations back to the original phoneme length for
            // timing consumers (they treat the padded extras as out-of-band).
            float[]? durations = paddedDurations;
            if (durations is not null && wasPadded && durations.Length > input.PhonemeIds.Length)
            {
                var trimmed = new float[input.PhonemeIds.Length];
                Array.Copy(durations, trimmed, input.PhonemeIds.Length);
                durations = trimmed;
            }

            return new RawInference(
                audio, paddedDurations, wasPadded, frontPad, backPad,
                includeDurations ? durations : null);
        }
        finally
        {
            // Dispose optional tensors that were created outside the using declarations.
            sidTensor?.Dispose();
            lidTensor?.Dispose();
            prosodyTensor?.Dispose();
            speakerEmbTensor?.Dispose();

            // Return the pooled prosody buffer after the tensor is disposed.
            if (rentedProsody is not null)
            {
                ArrayPool<long>.Shared.Return(rentedProsody);
            }
        }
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
    /// Bit for bit the canonical <c>audio_float_to_int16</c> in
    /// <c>src/python/piper_train/vits/utils.py</c> (#1084, spec
    /// <c>docs/spec/audio-parity-contract.toml</c> <c>[int16_conversion]</c>,
    /// fixture <c>tests/fixtures/int16_conversion/cases.json</c>). Every step
    /// is float32 arithmetic:
    /// <code>
    /// scale      = float32(32767 / max(0.01, max(|sample|)))
    /// sample_i16 = truncate_toward_zero(clamp(float32(sample * scale), -32767, 32767))
    /// </code>
    /// No rounding to nearest: the <c>(short)</c> cast truncates.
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
