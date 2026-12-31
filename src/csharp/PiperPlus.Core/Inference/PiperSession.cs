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
/// <remarks>
/// <para>
/// <see cref="Durations"/> pairs one-to-one with <see cref="PhonemeIdsFed"/>,
/// the ids the model was fed. For a short input that Strategy A padded
/// (<c>[BOS, PAD x front, body, PAD x back, EOS]</c>) both are longer than
/// <see cref="SynthesisInput.PhonemeIds"/>; before Issue #1447 the durations
/// were cut back to the input length, which paired every body phoneme with
/// the duration of the slot <c>front</c> places earlier.
/// </para>
/// <para>
/// <see cref="TimingWriter.CalculateTimingFromConfig(SynthesisResult, Config.PiperConfig, int, int)"/>
/// turns a result into timing entries in <see cref="Audio"/>
/// (<c>docs/spec/phoneme-timing-contract.toml</c>
/// <c>[calculation.post_trim_offset]</c>).
/// </para>
/// </remarks>
/// <param name="Audio">Peak-normalized 16-bit PCM audio samples, after the post-inference trim.</param>
/// <param name="Durations">
/// Per-phoneme durations (in frames) of <see cref="PhonemeIdsFed"/>, same
/// length, or <c>null</c> when the model does not produce a <c>durations</c>
/// output tensor.
/// </param>
public record SynthesisResult(short[] Audio, float[]? Durations)
{
    /// <summary>
    /// The phoneme ids the model was fed: the input's ids, with the
    /// Strategy A pause ids when the input was padded. Empty for an empty
    /// input and for a result built with the constructor only.
    /// </summary>
    public long[] PhonemeIdsFed { get; init; } = [];

    /// <summary>
    /// Samples the post-inference trim removed from the start of the model's
    /// audio (the Strategy A trim's front cut; 0 when nothing was cut from the
    /// front, e.g. the EOS-region trim, which only shortens the tail). Timing
    /// that walks <see cref="Durations"/> from the model's first sample is
    /// this many samples late in <see cref="Audio"/>.
    /// </summary>
    public int FrontTrimSamples { get; init; }
}

/// <summary>
/// Input parameters for a single TTS synthesis call.
/// Mirrors the VITS inference signature used by the C++ and Python runtimes.
/// </summary>
/// <param name="PhonemeIds">Phoneme ID sequence produced by the phonemizer.</param>
/// <param name="SpeakerId">
/// Speaker index for multi-speaker models (not fed when the model has no
/// <c>sid</c> input). Checked before the run on every model
/// (<see cref="PiperModel.ValidateSpeakerId"/>): a negative id, or one
/// &gt;= config.json's <c>num_speakers</c> when that is greater than 1, is
/// <c>piper-plus: speaker_id: out-of-range</c>.
/// </param>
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
/// Optional speaker embedding for voice cloning, as wide as the model's
/// <c>speaker_embedding</c> input is wide (<see cref="PiperModel.SpeakerEmbeddingDim"/>,
/// resolved when the model is loaded; the public zs-v1 export takes the
/// 192-value CAM++ embedding, v1.12 voice-cloning exports 256). A
/// model that also declares <c>sid</c> still gets <c>sid</c>
/// (<see cref="SpeakerId"/>, which may be non-zero), and a declared
/// <c>speaker_embedding_mask</c> gets 1
/// (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed]</c>).
/// <c>null</c> is no embedding; an empty array is an embedding of the wrong
/// width (<c>piper-plus: speaker_embedding: wrong-dim</c>), and a NaN or
/// infinite value is <c>piper-plus: speaker_embedding: wrong-dtype</c>.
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
    /// Validates that the scales are in range. Every <see cref="PiperSession"/>
    /// synthesis method calls this first.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="SpeakerId"/> and <see cref="SpeakerEmbedding"/> may be given
    /// together: each goes to the input the graph declares for it, so a graph
    /// with both <c>sid</c> and <c>speaker_embedding</c> (the #426 and v1.12
    /// exports) gets both (<c>docs/spec/onnx-io-signature.toml</c>
    /// <c>[runtime_feed]</c> <c>sid</c>), and a graph without <c>sid</c>
    /// ignores the id as it always has.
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
    public void Validate()
    {
        // Unset scales are filled from the config later and checked there;
        // the fallbacks stand in here because they are in range.
        ScaleRange.Validate(
            NoiseScale ?? Config.InferenceScales.DefaultNoiseScale,
            LengthScale ?? Config.InferenceScales.DefaultLengthScale,
            NoiseW ?? Config.InferenceScales.DefaultNoiseW);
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
    /// Seconds of silence (zero samples) appended after each
    /// <see cref="Synthesize"/> call: after every sentence of plain text in
    /// <see cref="SynthesizeText"/> and <see cref="SynthesizeStream"/> (the
    /// last included), once after an SSML document.
    /// <c>trunc(seconds * sample_rate)</c> samples; the default is 0.2, as
    /// Python's <c>sentence_silence</c>. Set to <c>0</c> to disable.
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
            : NormalizeAndTrim(RunInferenceCore(input));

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

        RawInference raw = RunInferenceCore(input);
        return ShortTextProcessor.ApplyPostTrim(
            raw.Audio, raw.Durations, raw.WasPadded, raw.FrontPad, raw.BackPad, _model.HopSize);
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

        RawInference raw = RunInferenceCore(input);

        // Normalise the whole model output, then trim the int16 (#1084).
        (short[] trimmed, int frontTrim) = ShortTextProcessor.NormalizeAndTrimWithStart(
            raw.Audio, raw.Durations, raw.WasPadded, raw.FrontPad, raw.BackPad, _model.HopSize);
        short[] pcm = AppendSentenceSilence(trimmed, SentenceSilenceSeconds, _model.SampleRate);

        // The durations stay those of the ids fed (Strategy A pads included),
        // and the front cut goes with them, so the timing points into the
        // trimmed audio (Issue #1447, [calculation.post_trim_offset]).
        return new SynthesisResult(pcm, raw.Durations)
        {
            PhonemeIdsFed = raw.PhonemeIdsFed,
            FrontTrimSamples = frontTrim,
        };
    }

    /// <summary>
    /// The int16 post-processing shared by <see cref="Synthesize"/>,
    /// <see cref="SynthesizeWithDurations"/> and the SSML segments of
    /// <see cref="SynthesizeText"/>: <see cref="ShortTextProcessor.NormalizeAndTrim"/>
    /// on the untrimmed model output.
    /// </summary>
    private short[] NormalizeAndTrim(RawInference raw)
        => ShortTextProcessor.NormalizeAndTrim(
            raw.Audio, raw.Durations, raw.WasPadded, raw.FrontPad, raw.BackPad, _model.HopSize);

    /// <summary>
    /// Synthesize plain text sentence by sentence (Issue #1503), or an SSML
    /// document segment by segment (Issue #1080), and return the whole audio.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Control characters are removed first
    /// (<see cref="Phonemize.TextSanitizer.StripControlChars"/>), then the
    /// text is checked with <see cref="Ssml.SsmlParser.IsSsml"/>. Plain text
    /// is split with <see cref="Phonemize.TextSplitter.SplitSentences"/> and
    /// each sentence is <see cref="Synthesize"/> of <c>encode(sentence)</c>,
    /// one inference per sentence, in order: the audio is, per sentence, that
    /// sentence's audio followed by <see cref="SentenceSilenceSeconds"/> of
    /// silence (after the last sentence too), the chunks of
    /// <see cref="SynthesizeStream"/> joined, as Python's
    /// <c>PiperVoice.synthesize</c> (<c>docs/spec/streaming-api-contract.toml</c>
    /// <c>[non_streaming]</c>). Whitespace-only text is no sentence and no
    /// audio. <paramref name="encode"/> is called once per sentence, one at a
    /// time, on the caller's thread.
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
    /// Turns a text (one sentence of the plain text, or one SSML segment)
    /// into a <see cref="SynthesisInput"/>: G2P plus the speaker, language
    /// and scales.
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
            return SynthesizeSentences(text, encode);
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
    /// The plain-text path of <see cref="SynthesizeText"/>: one
    /// <see cref="Synthesize"/> per sentence (each followed by the sentence
    /// silence), joined in input order.
    /// </summary>
    private short[] SynthesizeSentences(string text, Func<string, SynthesisInput> encode)
    {
        IReadOnlyList<string> sentences = Phonemize.TextSplitter.SplitSentences(text);
        var chunks = new short[sentences.Count][];
        int total = 0;
        for (int i = 0; i < sentences.Count; i++)
        {
            chunks[i] = Synthesize(encode(sentences[i]));
            total += chunks[i].Length;
        }

        var result = new short[total];
        int offset = 0;
        foreach (short[] chunk in chunks)
        {
            chunk.CopyTo(result.AsSpan(offset));
            offset += chunk.Length;
        }

        return result;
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
    /// <param name="PhonemeIdsFed">The ids fed to the model (Strategy A pads included).</param>
    /// <param name="Durations">Durations of <paramref name="PhonemeIdsFed"/>, for the trim and the timing; <c>null</c> when the model has none.</param>
    /// <param name="WasPadded">Whether Strategy A padding was applied.</param>
    /// <param name="FrontPad">Pause IDs inserted after BOS.</param>
    /// <param name="BackPad">Pause IDs inserted before EOS.</param>
    private readonly record struct RawInference(
        float[] Audio,
        long[] PhonemeIdsFed,
        float[]? Durations,
        bool WasPadded,
        int FrontPad,
        int BackPad);

    /// <summary>
    /// Build input tensors, run ONNX inference, and return the untrimmed
    /// float32 audio together with the ids fed, the trim parameters and the
    /// durations of the ids fed. The callers apply the post-inference trim:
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
    /// <returns>
    /// Untrimmed float32 audio (shape squeezed to 1-D), the ids fed, trim
    /// parameters and the durations (requested whenever the model has them).
    /// </returns>
    private RawInference RunInferenceCore(SynthesisInput input)
    {
        // Before the run, also on a graph without sid ([speaker_id], B-2 D5).
        _model.ValidateSpeakerId(input.SpeakerId);
        InferenceObserver?.Invoke(input);
        long[] phonemeIds = input.PhonemeIds;
        long[]? prosodyFlat = input.ProsodyFeatures;

        // Explicit > config.json inference > fallback (#1071).
        (float noiseScale, float lengthScale, float noiseW) = Config.InferenceScales.Resolve(
            input.NoiseScale, input.LengthScale, input.NoiseW, _model.Inference);

        // The contract checks the values after unset ones are filled from the
        // config (inference-input-contract.toml [scales], #1084).
        ScaleRange.Validate(noiseScale, lengthScale, noiseW);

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
        // embedding), speaker_embedding or zeros of the resolved width, and the
        // mask only when declared. The OrtValues pin managed arrays; the feed
        // disposes them after Run().
        using OnnxFeed feed = OnnxFeed.Build(
            _model.Session.InputMetadata,
            phonemeIds,
            [noiseScale, lengthScale, noiseW],
            input.SpeakerId,
            input.LanguageId,
            prosodyFlat,
            input.SpeakerEmbedding,
            _model.SpeakerEmbeddingDim);

        // ----- Build output names -----
        // Always request durations when the model has them: the
        // Strategy A and Issue #499 EOS-region trims below depend on
        // them. Requesting them only for SynthesizeWithDurations() left
        // Synthesize() and SynthesizeToFloat() untrimmed. A graph without "output" is
        // "piper-plus: output: missing"; no other output is the audio.
        string[] outputNames = OnnxFeed.OutputNames(_model.Session.OutputMetadata);
        bool requestDurations = outputNames.Length == 2;

        if (Logger.IsEnabled(LogLevel.Debug))
        {
            Logger.LogDebug("ONNX feed: {Feed}", feed.Describe());
        }

        FeedObserver?.Invoke(feed.Names, feed.Values);

        // ----- Run inference -----
        // No ONNX Runtime log line for a failed run: the exception is the
        // report (docs/spec/output-file-contract.toml [ort_log]).
        using var runOptions = new RunOptions { LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL };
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
        // use them. They are the durations of the ids fed (the padded
        // sequence) and stay so for the timing: cutting them back to the
        // input length paired each body phoneme with the slot `front`
        // places earlier (Issue #1447, the #689 mistake). A non-float32
        // durations output is null here, with a warning: the synthesis goes
        // on as for a graph without durations.
        float[]? paddedDurations = requestDurations && results.Count >= 2
            ? OnnxFeed.ReadDurations(results[1], Logger)
            : null;

        // ----- Strategy A: Post-inference padding-induced trim -----
        // Not applied here: the int16 paths normalise the whole output
        // first and trim afterwards (#1084), the float path trims the
        // float. Durations-based trim (issue #356), RMS fallback without
        // durations, EOS-region trim without padding (Issue #499 Tier 1).
        return new RawInference(audio, phonemeIds, paddedDurations, wasPadded, frontPad, backPad);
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
