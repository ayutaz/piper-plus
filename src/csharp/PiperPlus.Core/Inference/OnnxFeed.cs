using System;
using System.Buffers;
using System.Collections.Generic;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PiperPlus.Core.Inference;

/// <summary>
/// The input tensors of one VITS run, built from the inputs the graph
/// declares, and the checked reading of its outputs.
/// </summary>
/// <remarks>
/// <para>
/// The rule is <c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed]</c>,
/// shared by every runtime; the cases are
/// <c>tests/fixtures/onnx_io_kinds/cases.json</c>:
/// </para>
/// <list type="bullet">
///   <item>an input is fed if and only if the graph declares it;</item>
///   <item><c>sid</c>: whenever declared, also when a speaker embedding is
///   given; the speaker id, else 0;</item>
///   <item><c>lid</c>: whenever declared; the language id, else 0;</item>
///   <item><c>speaker_embedding</c>: the caller's embedding, else zeros of
///   the width the graph declares (192 when the axis is symbolic);</item>
///   <item><c>speaker_embedding_mask</c>: only when declared; 1 with a
///   caller embedding, 0 for the zero fallback;</item>
///   <item>outputs are read by name; the audio output must be float32.</item>
/// </list>
/// <para>
/// <see cref="PiperSession"/> and <see cref="SessionFactory.Warmup"/> both
/// build their feed here, so the warmup run feeds what synthesis feeds.
/// </para>
/// </remarks>
internal sealed class OnnxFeed : IDisposable
{
    /// <summary>Width of the zero embedding when the graph leaves the axis symbolic (CAM++).</summary>
    internal const int DefaultSpeakerEmbeddingDim = 192;

    /// <summary>Message prefix of the error for a non-float32 audio output.</summary>
    internal const string WrongDtypeError = "piper-plus: output: wrong-dtype";

    /// <summary>Message prefix of the error for an embedding of another width than the graph's.</summary>
    internal const string WrongDimError = "piper-plus: speaker_embedding: wrong-dim";

    private readonly List<string> _names = new(8);
    private readonly List<OrtValue> _values = new(8);
    private long[]? _rentedProsody;
    private bool _disposed;

    private OnnxFeed()
    {
    }

    /// <summary>Input names, parallel to <see cref="Values"/>.</summary>
    internal IReadOnlyList<string> Names => _names;

    /// <summary>Input tensors, parallel to <see cref="Names"/>.</summary>
    internal IReadOnlyList<OrtValue> Values => _values;

    /// <summary>
    /// Builds the feed for one run.
    /// </summary>
    /// <param name="inputs">The session's input metadata.</param>
    /// <param name="phonemeIds">Phoneme ids, fed as <c>input</c> <c>[1, T]</c>.</param>
    /// <param name="scales">noise_scale, length_scale, noise_w.</param>
    /// <param name="speakerId">Value of <c>sid</c> when declared.</param>
    /// <param name="languageId">Value of <c>lid</c> when declared.</param>
    /// <param name="prosodyFlat">
    /// A1/A2/A3 rows, <c>T * 3</c> values; anything else (or <c>null</c>) feeds zeros.
    /// </param>
    /// <param name="speakerEmbedding">The caller's embedding, or <c>null</c> / empty for none.</param>
    /// <returns>The feed; the caller disposes it after the run.</returns>
    /// <exception cref="ArgumentException">
    /// The embedding's length differs from the fixed width the graph declares.
    /// The message starts with <see cref="WrongDimError"/>.
    /// </exception>
    internal static OnnxFeed Build(
        IReadOnlyDictionary<string, NodeMetadata> inputs,
        long[] phonemeIds,
        float[] scales,
        long speakerId,
        long languageId,
        long[]? prosodyFlat,
        float[]? speakerEmbedding)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(phonemeIds);
        ArgumentNullException.ThrowIfNull(scales);

        int phonemeLength = phonemeIds.Length;
        bool hasEmbedding = speakerEmbedding is { Length: > 0 };

        if (hasEmbedding && inputs.TryGetValue("speaker_embedding", out NodeMetadata? embMeta)
            && embMeta.Dimensions.Length >= 2 && embMeta.Dimensions[1] > 0
            && embMeta.Dimensions[1] != speakerEmbedding!.Length)
        {
            throw new ArgumentException(
                $"{WrongDimError} (got {speakerEmbedding.Length} values, the model takes {embMeta.Dimensions[1]})",
                nameof(speakerEmbedding));
        }

        var feed = new OnnxFeed();
        try
        {
            feed.Add("input", OrtValue.CreateTensorValueFromMemory(phonemeIds, [1, phonemeLength]));
            feed.Add("input_lengths", OrtValue.CreateTensorValueFromMemory(new long[] { phonemeLength }, [1]));
            feed.Add("scales", OrtValue.CreateTensorValueFromMemory(scales, [scales.Length]));

            if (inputs.ContainsKey("sid"))
            {
                feed.Add("sid", OrtValue.CreateTensorValueFromMemory(new long[] { speakerId }, [1]));
            }

            if (inputs.ContainsKey("lid"))
            {
                feed.Add("lid", OrtValue.CreateTensorValueFromMemory(new long[] { languageId }, [1]));
            }

            if (inputs.ContainsKey("prosody_features"))
            {
                int prosodySize = phonemeLength * 3;
                long[] prosodyArray;
                if (prosodyFlat is not null && prosodyFlat.Length == prosodySize)
                {
                    prosodyArray = prosodyFlat;
                }
                else if (prosodySize > 64)
                {
                    // Pool the zero-fill buffer for non-trivial sizes; it stays
                    // rented until Dispose because the OrtValue pins it.
                    feed._rentedProsody = ArrayPool<long>.Shared.Rent(prosodySize);
                    Array.Clear(feed._rentedProsody, 0, prosodySize);
                    prosodyArray = feed._rentedProsody;
                }
                else
                {
                    prosodyArray = new long[prosodySize];
                }

                feed.Add("prosody_features", OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance,
                    new Memory<long>(prosodyArray, 0, prosodySize),
                    [1, phonemeLength, 3]));
            }

            if (inputs.ContainsKey("speaker_embedding"))
            {
                float[] embedding = hasEmbedding
                    ? speakerEmbedding!
                    : new float[SpeakerEmbeddingDim(inputs)];
                feed.Add("speaker_embedding", OrtValue.CreateTensorValueFromMemory(
                    embedding, [1, embedding.Length]));
            }

            if (inputs.ContainsKey("speaker_embedding_mask"))
            {
                feed.Add("speaker_embedding_mask", OrtValue.CreateTensorValueFromMemory(
                    new long[] { hasEmbedding ? 1L : 0L }, [1, 1]));
            }

            return feed;
        }
        catch
        {
            feed.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The width of <c>speaker_embedding</c> the graph declares, or
    /// <see cref="DefaultSpeakerEmbeddingDim"/> when the axis is symbolic.
    /// </summary>
    /// <param name="inputs">The session's input metadata.</param>
    /// <returns>The embedding width.</returns>
    internal static int SpeakerEmbeddingDim(IReadOnlyDictionary<string, NodeMetadata> inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        return inputs.TryGetValue("speaker_embedding", out NodeMetadata? meta)
            && meta.Dimensions.Length >= 2 && meta.Dimensions[1] > 0
            ? meta.Dimensions[1]
            : DefaultSpeakerEmbeddingDim;
    }

    /// <summary>
    /// The output names to request: <c>output</c>, and <c>durations</c> when
    /// the graph declares it.
    /// </summary>
    /// <param name="outputs">The session's output metadata.</param>
    /// <returns>The names, audio first.</returns>
    internal static string[] OutputNames(IReadOnlyDictionary<string, NodeMetadata> outputs)
    {
        ArgumentNullException.ThrowIfNull(outputs);
        return outputs.ContainsKey("durations") ? ["output", "durations"] : ["output"];
    }

    /// <summary>
    /// Copies the audio output out of <paramref name="output"/>, which must
    /// be float32.
    /// </summary>
    /// <param name="output">The value returned for the output named <c>output</c>.</param>
    /// <returns>The samples, flattened.</returns>
    /// <exception cref="InvalidOperationException">
    /// The output is not float32. The message starts with <see cref="WrongDtypeError"/>.
    /// </exception>
    internal static float[] ReadAudio(OrtValue output)
    {
        ArgumentNullException.ThrowIfNull(output);
        TensorElementType type = output.GetTensorTypeAndShape().ElementDataType;
        if (type != TensorElementType.Float)
        {
            throw new InvalidOperationException(
                $"{WrongDtypeError} (the audio output \"output\" is {type}, expected float32)");
        }

        return output.GetTensorDataAsSpan<float>().ToArray();
    }

    /// <summary>
    /// Copies the durations output out of <paramref name="output"/>, or
    /// returns <c>null</c> when it is not float32 (the trims then fall back
    /// to the RMS-based ones).
    /// </summary>
    /// <param name="output">The value returned for the output named <c>durations</c>.</param>
    /// <returns>The durations, or <c>null</c>.</returns>
    internal static float[]? ReadDurations(OrtValue output)
    {
        ArgumentNullException.ThrowIfNull(output);
        return output.GetTensorTypeAndShape().ElementDataType == TensorElementType.Float
            ? output.GetTensorDataAsSpan<float>().ToArray()
            : null;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (OrtValue value in _values)
        {
            value.Dispose();
        }

        _values.Clear();

        // Return the pooled prosody buffer after its tensor is disposed.
        if (_rentedProsody is not null)
        {
            ArrayPool<long>.Shared.Return(_rentedProsody);
            _rentedProsody = null;
        }
    }

    private void Add(string name, OrtValue value)
    {
        _names.Add(name);
        _values.Add(value);
    }
}
