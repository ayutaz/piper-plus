using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Wraps an ONNX Runtime <see cref="InferenceSession"/> for a Piper TTS model,
/// exposing model capabilities detected from input tensor metadata.
/// </summary>
/// <remarks>
/// Capability detection mirrors the C++ implementation in <c>piper.cpp:loadModel</c>
/// and the Python implementation in <c>infer_onnx.py</c>, which inspect input names
/// for optional tensors such as <c>sid</c> (multi-speaker) and
/// <c>prosody_features</c> (A1/A2/A3 prosody).
/// </remarks>
public sealed class PiperModel : IDisposable
{
    private readonly InferenceSession _session;
    private bool _disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="PiperModel"/> class.
    /// Initializes a new <see cref="PiperModel"/> by inspecting the session's
    /// input metadata for optional capabilities.
    /// </summary>
    /// <param name="session">
    /// A pre-created <see cref="InferenceSession"/>. Ownership is transferred;
    /// the session will be disposed when this instance is disposed.
    /// </param>
    /// <param name="config">
    /// The parsed <c>config.json</c> that accompanies the ONNX model.
    /// </param>
    /// <exception cref="InvalidOperationException">
    /// The config's <c>phoneme_type</c> is not supported
    /// (<c>piper-plus: config: unsupported-phoneme-type</c>), or the
    /// <c>speaker_embedding</c> width cannot be resolved
    /// (<c>piper-plus: speaker_embedding: &lt;code&gt;</c>). The session is not
    /// disposed in that case; the caller still owns it.
    /// </exception>
    public PiperModel(InferenceSession session, PiperConfig config)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(config);

        // Interpret the config at load time (#1071 / #1082): an unsupported
        // phoneme_type or an unresolvable speaker_embedding width fails here,
        // not at the first synthesis.
        PiperConfig.ResolvePhonemeType(config.PhonemeType);
        SpeakerEmbeddingDim = SpeakerEmbeddingWidth.Resolve(session.InputMetadata, config.SpeakerEmbeddingDimJson);
        Inference = config.Inference;

        _session = session;

        // Materialise input names once for capability detection and public access.
        InputNames = _session.InputMetadata.Keys.ToList().AsReadOnly();

        // Detect optional capabilities from tensor names.
        HasSpeakerId = _session.InputMetadata.ContainsKey("sid");
        HasSpeakerEmbedding = _session.InputMetadata.ContainsKey("speaker_embedding");
        HasSpeakerEmbeddingMask = _session.InputMetadata.ContainsKey("speaker_embedding_mask");
        HasLanguageId = _session.InputMetadata.ContainsKey("lid");
        HasProsody = _session.InputMetadata.ContainsKey("prosody_features");

        // Detect duration output capability (mirrors C++ piper.cpp:loadModel).
        HasDurationOutput = _session.OutputMetadata.ContainsKey("durations");

        SampleRate = config.Audio.SampleRate;
        NumSpeakers = config.NumSpeakers;

        // Hop size needed for durations-based Strategy A trim (issue #356).
        // Falls back to ShortTextProcessor.DefaultHopSize when the config
        // omits audio.hop_size (older configs) or declares a non-positive one.
        HopSize = ResolveHopSize(config);
    }

    // ----------------------------------------------------------------
    // Model capabilities
    // ----------------------------------------------------------------

    /// <summary>
    /// <c>true</c> when the model accepts a <c>sid</c> (speaker-id) tensor,
    /// indicating a multi-speaker model.
    /// </summary>
    public bool HasSpeakerId { get; }

    /// <summary>
    /// config.json's <c>num_speakers</c> (0 when the key is absent). When it is
    /// greater than 1 it bounds the speaker id (<see cref="ValidateSpeakerId"/>).
    /// </summary>
    public int NumSpeakers { get; }

    /// <summary>
    /// <c>true</c> when the model accepts a <c>speaker_embedding</c> tensor
    /// (float32 <c>[1, <see cref="SpeakerEmbeddingDim"/>]</c>, the width
    /// resolved when the model is loaded). When the model also declares
    /// <c>sid</c>, both are fed (<c>docs/spec/onnx-io-signature.toml</c>
    /// <c>[runtime_feed]</c>).
    /// </summary>
    public bool HasSpeakerEmbedding { get; }

    /// <summary>
    /// Width of the <c>speaker_embedding</c> input, resolved when the model is
    /// loaded: the graph's static second axis, or config.json's
    /// <c>speaker_embedding_dim</c> when the axis is dynamic. <c>null</c> when
    /// the model has no <c>speaker_embedding</c> input.
    /// </summary>
    public int? SpeakerEmbeddingDim { get; }

    /// <summary>
    /// Checks a speaker id against the model before any run
    /// (<c>docs/spec/inference-input-contract.toml</c> <c>[speaker_id]</c>):
    /// a negative id, and an id &gt;= <see cref="NumSpeakers"/> when that is
    /// greater than 1, are refused, whether or not the graph declares
    /// <c>sid</c>. Every <see cref="PiperSession"/> synthesis checks the
    /// input's id this way; a caller can check one before it synthesizes.
    /// </summary>
    /// <param name="speakerId">The speaker id.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The id is out of range. The message is
    /// <c>piper-plus: speaker_id: out-of-range (got N; ...)</c>.
    /// </exception>
    public void ValidateSpeakerId(int speakerId) => SpeakerIdRange.Validate(speakerId, NumSpeakers);

    /// <summary>
    /// <c>true</c> when the model accepts a <c>speaker_embedding_mask</c>
    /// int64 input (Issue #426 dual-input path). PR #222 zero-shot exports
    /// may omit the mask (newer single-input format), so this must be
    /// checked separately from <see cref="HasSpeakerEmbedding"/>.
    /// </summary>
    public bool HasSpeakerEmbeddingMask { get; }

    /// <summary>
    /// <c>true</c> when the model accepts a <c>lid</c> (language-id) tensor,
    /// indicating a multilingual model.
    /// </summary>
    public bool HasLanguageId { get; }

    /// <summary>
    /// <c>true</c> when the model accepts a <c>prosody_features</c> tensor
    /// (A1/A2/A3 accent information from OpenJTalk).
    /// </summary>
    public bool HasProsody { get; }

    /// <summary>
    /// <c>true</c> when the model produces a <c>durations</c> output tensor,
    /// providing per-phoneme duration information.
    /// Mirrors <c>hasDurationOutput</c> in the C++ implementation (<c>piper.cpp</c>).
    /// </summary>
    public bool HasDurationOutput { get; }

    /// <summary>
    /// Audio sample rate in Hz, sourced from the accompanying config.json.
    /// </summary>
    public int SampleRate { get; }

    /// <summary>
    /// VITS hop length (samples per acoustic frame) used by the
    /// durations-based Strategy A post-trim (issue #356). Defaults to
    /// <see cref="ShortTextProcessor.DefaultHopSize"/> (256) when the
    /// config does not declare <c>audio.hop_size</c>.
    /// </summary>
    public int HopSize { get; }

    /// <summary>
    /// Hop length the runtime uses for a config: <c>audio.hop_size</c> when it
    /// is positive, otherwise <see cref="ShortTextProcessor.DefaultHopSize"/>
    /// (missing, zero or negative). Contract:
    /// <c>docs/spec/short-text-contract.toml</c> <c>[trim]</c> <c>hop_size_cases</c>.
    /// </summary>
    /// <param name="config">Parsed config.json.</param>
    /// <returns>The hop length in samples (always positive).</returns>
    internal static int ResolveHopSize(PiperConfig config)
    {
        int? hop = config.Audio.HopSize;
        return hop is > 0 ? hop.Value : ShortTextProcessor.DefaultHopSize;
    }

    /// <summary>
    /// Ordered list of input tensor names exposed by the ONNX model.
    /// </summary>
    public IReadOnlyList<string> InputNames { get; }

    /// <summary>
    /// The config's <c>inference</c> section, for
    /// <see cref="InferenceScales.Resolve"/> when the caller leaves a scale unset.
    /// </summary>
    internal InferenceConfig? Inference { get; }

    // ----------------------------------------------------------------
    // Internal access for the inference pipeline
    // ----------------------------------------------------------------

    /// <summary>
    /// The underlying ONNX Runtime session. Intended for use by the
    /// inference pipeline within this assembly.
    /// </summary>
    internal InferenceSession Session
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _session;
        }
    }

    /// <summary>
    /// Warms up the session like <see cref="SessionFactory.Warmup(InferenceSession, int, ILogger?)"/>,
    /// feeding a zero <c>speaker_embedding</c> of <see cref="SpeakerEmbeddingDim"/>
    /// values (the width resolved when the model was loaded). Never throws:
    /// a failure is logged as a warning.
    /// </summary>
    /// <param name="runs">Number of warmup inferences (default: <see cref="SessionFactory.DefaultWarmupRuns"/>).</param>
    /// <param name="logger">Optional logger for diagnostic messages.</param>
    public void Warmup(int runs = SessionFactory.DefaultWarmupRuns, ILogger? logger = null) =>
        Warmup(runs, logger, feedObserver: null);

    /// <summary>
    /// <see cref="Warmup(int, ILogger?)"/>, also handing the input names and
    /// tensors of each run to <paramref name="feedObserver"/> (tests check
    /// them against <c>tests/fixtures/onnx_io_kinds/cases.json</c>).
    /// </summary>
    /// <param name="runs">Number of warmup inferences.</param>
    /// <param name="logger">Optional logger for diagnostic messages.</param>
    /// <param name="feedObserver">Called before each run, or <c>null</c>.</param>
    internal void Warmup(
        int runs,
        ILogger? logger,
        Action<IReadOnlyList<string>, IReadOnlyList<OrtValue>>? feedObserver) =>
        SessionFactory.WarmupCore(Session, () => SpeakerEmbeddingDim, runs, logger, feedObserver);

    // ----------------------------------------------------------------
    // IDisposable
    // ----------------------------------------------------------------

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _session.Dispose();
        _disposed = true;
    }
}
