using Microsoft.ML.OnnxRuntime;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Resolves the width of the model's <c>speaker_embedding</c> input when the
/// model is loaded (Issue #1082, <c>docs/spec/inference-input-contract.toml</c>).
/// The graph's static second axis wins; config.json's optional
/// <c>speaker_embedding_dim</c> is checked against it, and is the width when
/// the axis is dynamic. No width is assumed: a dynamic axis without the
/// config key is an error, not 192 or 256.
/// </summary>
internal static class SpeakerEmbeddingWidth
{
    /// <summary>Prefix of every speaker-embedding error message.</summary>
    internal const string ErrorPrefix = "piper-plus: speaker_embedding: ";

    /// <summary>
    /// The static second axis of the <c>speaker_embedding</c> input, or
    /// <c>null</c> when the axis is symbolic, unknown or missing.
    /// </summary>
    /// <param name="inputs">The session's input metadata.</param>
    /// <returns>The static width, or <c>null</c>.</returns>
    internal static int? GraphDim(IReadOnlyDictionary<string, NodeMetadata> inputs)
    {
        if (inputs.TryGetValue("speaker_embedding", out NodeMetadata? meta)
            && meta.Dimensions.Length >= 2
            && meta.Dimensions[1] > 0)
        {
            return meta.Dimensions[1];
        }

        return null;
    }

    /// <summary>Resolve the width of a session's <c>speaker_embedding</c> input.</summary>
    /// <param name="inputs">The session's input metadata.</param>
    /// <param name="configDim">config.json's <c>speaker_embedding_dim</c>, or <c>null</c> when absent.</param>
    /// <returns>The width, or <c>null</c> when the model has no <c>speaker_embedding</c> input.</returns>
    internal static int? Resolve(IReadOnlyDictionary<string, NodeMetadata> inputs, int? configDim) =>
        Resolve(inputs.ContainsKey("speaker_embedding"), GraphDim(inputs), configDim);

    /// <summary>Resolve the width from the graph and the config.</summary>
    /// <param name="hasInput">The model has a <c>speaker_embedding</c> input.</param>
    /// <param name="graphDim">The input's static second axis, or <c>null</c> when dynamic.</param>
    /// <param name="configDim">config.json's <c>speaker_embedding_dim</c>, or <c>null</c> when absent.</param>
    /// <returns>The width, or <c>null</c> when <paramref name="hasInput"/> is <c>false</c>.</returns>
    /// <exception cref="InvalidOperationException">
    /// <c>invalid-config-dim</c> (config value &lt;= 0), <c>config-dim-mismatch</c>
    /// (config differs from the static axis), <c>dim-unknown</c> (dynamic axis, no config value).
    /// </exception>
    internal static int? Resolve(bool hasInput, int? graphDim, int? configDim)
    {
        if (!hasInput)
        {
            return null;
        }

        if (configDim is <= 0)
        {
            throw new InvalidOperationException(
                ErrorPrefix + $"invalid-config-dim (config.json speaker_embedding_dim is {configDim}; it must be > 0)");
        }

        if (graphDim is int fromGraph)
        {
            if (configDim is int fromConfig && fromConfig != fromGraph)
            {
                throw new InvalidOperationException(
                    ErrorPrefix + $"config-dim-mismatch (config.json speaker_embedding_dim is {fromConfig}, "
                    + $"the model's speaker_embedding input is {fromGraph} wide)");
            }

            return fromGraph;
        }

        return configDim ?? throw new InvalidOperationException(
            ErrorPrefix + "dim-unknown (the model's speaker_embedding width is dynamic; "
            + "set speaker_embedding_dim in config.json)");
    }
}
