using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using Microsoft.Extensions.Logging;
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
///   the width resolved when the model was loaded
///   (<see cref="SpeakerEmbeddingWidth"/>: the graph's static axis, else
///   config.json's <c>speaker_embedding_dim</c>; no width is assumed); an
///   empty caller embedding is the wrong width, not "none";</item>
///   <item><c>speaker_embedding_mask</c>: only when declared; 1 with a
///   caller embedding, 0 for the zero fallback;</item>
///   <item>outputs are read by name; the audio output must be named
///   <c>output</c> and be float32; a <c>durations</c> output that is not
///   float32 is treated as absent, with a warning.</item>
/// </list>
/// <para>
/// <see cref="PiperSession"/> and <see cref="SessionFactory.Warmup"/> both
/// build their feed here, so the warmup run feeds what synthesis feeds.
/// </para>
/// </remarks>
internal sealed class OnnxFeed : IDisposable
{
    /// <summary>Message prefix of the error for a non-float32 audio output.</summary>
    internal const string WrongDtypeError = "piper-plus: output: wrong-dtype";

    /// <summary>Message prefix of the error for a graph without an output named <c>output</c>.</summary>
    internal const string MissingOutputError = "piper-plus: output: missing";

    /// <summary>Message prefix of the error for an embedding of another width than the graph's.</summary>
    internal const string WrongDimError = "piper-plus: speaker_embedding: wrong-dim";

    /// <summary>Message prefix of the error for an embedding that holds a NaN or an infinity.</summary>
    internal const string WrongDtypeEmbeddingError = "piper-plus: speaker_embedding: wrong-dtype";

    /// <summary>Message prefix of the warning for a <c>durations</c> output that is not float32.</summary>
    internal const string DurationsWrongDtypeWarning = "piper-plus: durations: wrong-dtype";

    /// <summary>The inputs <see cref="Describe"/> prints the values of.</summary>
    private static readonly string[] S_conditioningInputs =
        ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"];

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
    /// <param name="speakerEmbedding">
    /// The caller's embedding, or <c>null</c> for none. An empty array is an
    /// embedding of the wrong width, not "none"
    /// (<c>docs/spec/onnx-io-signature.toml</c> <c>[runtime_feed.jsonl_speaker_embedding]</c>).
    /// </param>
    /// <param name="speakerEmbeddingDim">
    /// The <c>speaker_embedding</c> width resolved at load
    /// (<see cref="PiperModel.SpeakerEmbeddingDim"/>); <c>null</c> when the
    /// graph declares no <c>speaker_embedding</c>.
    /// </param>
    /// <returns>The feed; the caller disposes it after the run.</returns>
    /// <exception cref="ArgumentException">
    /// The embedding holds a NaN or an infinity (the message starts with
    /// <see cref="WrongDtypeEmbeddingError"/>), or the graph declares
    /// <c>speaker_embedding</c> and the embedding's length differs from
    /// <paramref name="speakerEmbeddingDim"/> (the message starts with
    /// <see cref="WrongDimError"/>).
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// The graph declares <c>speaker_embedding</c> and no width was given
    /// (<c>piper-plus: speaker_embedding: dim-unknown</c>).
    /// </exception>
    internal static OnnxFeed Build(
        IReadOnlyDictionary<string, NodeMetadata> inputs,
        long[] phonemeIds,
        float[] scales,
        long speakerId,
        long languageId,
        long[]? prosodyFlat,
        float[]? speakerEmbedding,
        int? speakerEmbeddingDim)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(phonemeIds);
        ArgumentNullException.ThrowIfNull(scales);

        int phonemeLength = phonemeIds.Length;
        bool hasEmbedding = speakerEmbedding is not null;

        // A value that is not finite is refused on every graph, before the
        // width ([runtime_feed.jsonl_speaker_embedding], B-2 D1 / D13).
        if (speakerEmbedding is not null)
        {
            int bad = Array.FindIndex(speakerEmbedding, v => !float.IsFinite(v));
            if (bad >= 0)
            {
                throw new ArgumentException(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"{WrongDtypeEmbeddingError} (element {bad} is {speakerEmbedding[bad]}, expected a finite float32)"),
                    nameof(speakerEmbedding));
            }
        }

        bool declaresEmbedding = inputs.ContainsKey("speaker_embedding");
        if (declaresEmbedding && speakerEmbeddingDim is not > 0)
        {
            throw new InvalidOperationException(
                SpeakerEmbeddingWidth.ErrorPrefix + "dim-unknown (the model's speaker_embedding width "
                + "was not resolved; set speaker_embedding_dim in config.json)");
        }

        // The caller's embedding must have the resolved width, also when the
        // graph's axis is symbolic: ORT's own error would not carry the prefix.
        if (hasEmbedding && declaresEmbedding)
        {
            int width = speakerEmbeddingDim!.Value;
            if (width != speakerEmbedding!.Length)
            {
                throw new ArgumentException(
                    $"{WrongDimError} (got {speakerEmbedding.Length} values, "
                    + $"the model's speaker_embedding input is {width} wide)",
                    nameof(speakerEmbedding));
            }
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

            if (declaresEmbedding)
            {
                float[] embedding = hasEmbedding
                    ? speakerEmbedding!
                    : new float[speakerEmbeddingDim!.Value];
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
    /// The output names to request: <c>output</c>, and <c>durations</c> when
    /// the graph declares it.
    /// </summary>
    /// <param name="outputs">The session's output metadata.</param>
    /// <returns>The names, audio first.</returns>
    /// <exception cref="InvalidOperationException">
    /// The graph has no output named <c>output</c>. The message starts with
    /// <see cref="MissingOutputError"/>; no other output is read as the audio.
    /// </exception>
    internal static string[] OutputNames(IReadOnlyDictionary<string, NodeMetadata> outputs)
    {
        ArgumentNullException.ThrowIfNull(outputs);
        if (!outputs.ContainsKey("output"))
        {
            throw new InvalidOperationException(
                $"{MissingOutputError} (the model has no output named \"output\"; it has: "
                + string.Join(", ", outputs.Keys) + ")");
        }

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
                $"{WrongDtypeError} (the audio output \"output\" is {DtypeName(type)}, expected float32)");
        }

        return output.GetTensorDataAsSpan<float>().ToArray();
    }

    /// <summary>
    /// Copies the durations output out of <paramref name="output"/>, or
    /// returns <c>null</c> when it is not float32: the synthesis goes on as
    /// for a graph without durations (no timing, the trims fall back to the
    /// RMS-based ones) and <paramref name="logger"/> gets a warning that
    /// starts with <see cref="DurationsWrongDtypeWarning"/>.
    /// </summary>
    /// <param name="output">The value returned for the output named <c>durations</c>.</param>
    /// <param name="logger">Receives the warning for a non-float32 output.</param>
    /// <returns>The durations, or <c>null</c>.</returns>
    internal static float[]? ReadDurations(OrtValue output, ILogger logger)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(logger);
        TensorElementType type = output.GetTensorTypeAndShape().ElementDataType;
        if (type == TensorElementType.Float)
        {
            return output.GetTensorDataAsSpan<float>().ToArray();
        }

        logger.LogWarning(
            "{Prefix} (the durations output is {Type}, expected float32; synthesizing without durations)",
            DurationsWrongDtypeWarning,
            DtypeName(type));
        return null;
    }

    /// <summary>
    /// One line naming every input of the feed with its dtype and shape, and
    /// for <c>sid</c> / <c>lid</c> / <c>speaker_embedding</c> /
    /// <c>speaker_embedding_mask</c> its values (<c>fill v</c> when all
    /// elements are equal, else <c>values a,b,...</c>), e.g.
    /// <c>input int64[1,9]; lid int64[1] fill 1; speaker_embedding float32[1,192] fill 0</c>.
    /// Logged at debug level before each run (the CLI prints it with
    /// <c>--debug</c>).
    /// </summary>
    /// <returns>The description.</returns>
    internal string Describe()
    {
        var sb = new StringBuilder();
        for (int i = 0; i < _names.Count; i++)
        {
            if (i > 0)
            {
                sb.Append("; ");
            }

            OrtTensorTypeAndShapeInfo info = _values[i].GetTensorTypeAndShape();
            sb.Append(_names[i]).Append(' ').Append(DtypeName(info.ElementDataType))
                .Append('[').Append(string.Join(",", info.Shape)).Append(']');

            if (Array.IndexOf(S_conditioningInputs, _names[i]) < 0)
            {
                continue;
            }

            string[] values = info.ElementDataType switch
            {
                TensorElementType.Int64 => Array.ConvertAll(
                    _values[i].GetTensorDataAsSpan<long>().ToArray(),
                    v => v.ToString(CultureInfo.InvariantCulture)),
                TensorElementType.Float => Array.ConvertAll(
                    _values[i].GetTensorDataAsSpan<float>().ToArray(),
                    v => v.ToString("R", CultureInfo.InvariantCulture)),
                _ => [],
            };
            if (values.Length > 0 && Array.TrueForAll(values, v => v == values[0]))
            {
                sb.Append(" fill ").Append(values[0]);
            }
            else
            {
                sb.Append(" values ").Append(string.Join(",", values));
            }
        }

        return sb.ToString();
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

    /// <summary>The ONNX name of an element type (<c>float32</c>, <c>float16</c>, <c>int64</c>, ...).</summary>
    private static string DtypeName(TensorElementType type) => type switch
    {
        TensorElementType.Float => "float32",
        TensorElementType.Float16 => "float16",
        TensorElementType.Double => "float64",
        TensorElementType.Int64 => "int64",
        TensorElementType.Int32 => "int32",
        _ => type.ToString().ToLowerInvariant(),
    };

    private void Add(string name, OrtValue value)
    {
        _names.Add(name);
        _values.Add(value);
    }
}
