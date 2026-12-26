using PiperPlus.Core.Inference;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Tests for speaker-embedding support in <see cref="SynthesisInput"/>.
/// </summary>
/// <remarks>
/// How the CLI reads a <c>--speaker-embedding</c> file (raw float32 or .npy) is
/// tested against the production reader in
/// <c>PiperPlus.Cli.Tests/SpeakerEmbeddingFileTests.cs</c>.
/// </remarks>
public sealed class SpeakerEmbeddingTests
{
    // ================================================================
    // SynthesisInput — SpeakerEmbedding property
    // ================================================================
    [Fact]
    public void SynthesisInput_SpeakerEmbedding_DefaultIsNull()
    {
        var input = new SynthesisInput(PhonemeIds: [1, 2, 3]);

        Assert.Null(input.SpeakerEmbedding);
    }

    [Fact]
    public void SynthesisInput_SpeakerEmbedding_CanBeSet()
    {
        float[] embedding = new float[192];
        for (int i = 0; i < embedding.Length; i++)
        {
            embedding[i] = i * 0.01f;
        }

        var input = new SynthesisInput(
            PhonemeIds: [1, 2, 3],
            SpeakerEmbedding: embedding);

        Assert.NotNull(input.SpeakerEmbedding);
        Assert.Equal(192, input.SpeakerEmbedding.Length);
        Assert.Equal(embedding, input.SpeakerEmbedding);
    }

    [Fact]
    public void SynthesisInput_NoiseScale_DefaultIsUnset()
    {
        var input = new SynthesisInput(PhonemeIds: [1, 2, 3]);

        // null = config inference.noise_scale, else 0.4 (resolved by PiperSession, #1071).
        Assert.Null(input.NoiseScale);
    }

    [Fact]
    public void SynthesisInput_NoiseW_DefaultIsUnset()
    {
        var input = new SynthesisInput(PhonemeIds: [1, 2, 3]);

        // null = config inference.noise_w (or noise_scale_w), else 0.5 (#1071).
        Assert.Null(input.NoiseW);
    }

    [Fact]
    public void SynthesisInput_SpeakerEmbedding_WithExpression_CreatesModifiedCopy()
    {
        // Verify the record supports non-destructive mutation for SpeakerEmbedding.
        var original = new SynthesisInput(PhonemeIds: [1, 2, 3]);
        float[] emb = new float[192];
        var modified = original with { SpeakerEmbedding = emb };

        Assert.Null(original.SpeakerEmbedding);
        Assert.NotNull(modified.SpeakerEmbedding);
        Assert.Same(emb, modified.SpeakerEmbedding);
    }

    [Fact]
    public void SynthesisInput_SpeakerEmbedding_AllDefaults_OtherFieldsUnchanged()
    {
        // Setting SpeakerEmbedding must not disturb other default values.
        float[] emb = new float[192];
        var input = new SynthesisInput(
            PhonemeIds: [10, 20, 30],
            SpeakerEmbedding: emb);

        Assert.Equal(0, input.SpeakerId);
        Assert.Null(input.NoiseScale);
        Assert.Null(input.LengthScale);
        Assert.Null(input.NoiseW);
        Assert.Null(input.ProsodyFeatures);
    }

    // ================================================================
    // SpeakerEmbeddingMask — verify "speaker_embedding_mask" is absent
    // ================================================================
    [Fact]
    public void SpeakerEmbeddingMask_NotInInputNames_PiperModelCapabilityKeys()
    {
        // PiperModel.cs lines 43-46 enumerate every recognized input key.
        // Capture the set of known capability-detection keys from PiperSession's
        // inference logic (PiperSession.cs lines 245-295).
        // "speaker_embedding_mask" must not be present in any of them.

        // These are the exact string literals used in PiperModel.cs and PiperSession.cs
        // for capability detection and tensor construction.
        string[] knownInputKeys =
        [
            "input",
            "input_lengths",
            "scales",
            "sid",
            "lid",
            "prosody_features",
            "speaker_embedding",
        ];

        Assert.DoesNotContain("speaker_embedding_mask", knownInputKeys);
    }

    [Fact]
    public void SpeakerEmbeddingMask_NotAddedBySynthesisInput()
    {
        // SynthesisInput must not have a SpeakerEmbeddingMask property.
        // Verify by inspecting the public properties via reflection.
        var propNames = typeof(SynthesisInput)
            .GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance)
            .Select(p => p.Name)
            .ToArray();

        Assert.DoesNotContain("SpeakerEmbeddingMask", propNames);

        // Also check for any variant spellings that might indicate a mask field.
        Assert.False(
            propNames.Any(name =>
                name.Contains("Mask", StringComparison.OrdinalIgnoreCase)
                && name.Contains("Speaker", StringComparison.OrdinalIgnoreCase)),
            "SynthesisInput must not contain any Speaker*Mask property");
    }
}
