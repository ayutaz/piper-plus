using System;
using System.IO;
using Microsoft.ML.OnnxRuntime;

namespace PiperPlus.Core.Inference;

/// <summary>
/// Feature front end that turns audio into the speaker encoder's input.
/// </summary>
public enum SpeakerFrontEnd
{
    /// <summary>
    /// Legacy ECAPA-TDNN mel spectrogram (linear resample, Hann window,
    /// 400-point DFT, 20-7600 Hz). The output is returned as the model produced it.
    /// </summary>
    Mel = 0,

    /// <summary>
    /// zs-v1 CAM++ recipe: kaiser_best resample, Kaldi fbank, mean subtraction.
    /// The output is L2-normalized.
    /// </summary>
    KaldiFbank = 1,
}

/// <summary>
/// Speaker encoder for voice cloning — loads a speaker encoder ONNX model
/// and extracts speaker embedding vectors from reference audio.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="SpeakerFrontEnd.KaldiFbank"/> reproduces the recipe the public
/// zs-v1 base's CAM++ encoder (192-d) was verified with (see
/// <see cref="KaldiFbank"/>). <see cref="SpeakerFrontEnd.Mel"/> keeps the legacy
/// ECAPA-TDNN (256-d) parameters, unified across all runtimes:
/// sr=16000, n_fft=400 (Kaldi 25ms @ 16kHz), hop=160, n_mels=80, fmin=20, fmax=7600.
/// <see cref="SpeakerEncoder(string)"/> picks the front end from the model's
/// output dimension.
/// </para>
/// <para>
/// The extracted embedding can be passed to
/// <see cref="SynthesisInput.SpeakerEmbedding"/> for voice cloning synthesis.
/// </para>
/// </remarks>
public sealed class SpeakerEncoder : IDisposable
{
    // These constants and the mel helpers below are `internal`, not
    // `private`, so PiperPlus.Core.Tests can call the production code.
    // SpeakerEncoderTests.cs used to carry its own copy of the whole mel
    // pipeline -- "Internal reimplementation for unit testing (mirrors
    // SpeakerEncoder private methods; identical algorithm)" -- and its
    // cross-runtime golden comparison ran against that copy, so it could not
    // catch drift in what ships (issue #703). Internal members are absent
    // from PublicAPI.Shipped.txt, so the public API surface is unchanged.
    internal const int MelSampleRate = 16000;
    internal const int MelNFft = 400; // Kaldi frame_length=25ms at 16kHz = 400 samples
    internal const int MelHopLength = 160;
    internal const int MelNMels = 80;
    internal const float MelFmin = 20f;
    internal const float MelFmax = 7600f;

    /// <summary>Embedding dimension of the CAM++ encoder bundled with the public zs-v1 base.</summary>
    internal const int CampplusEmbeddingDim = 192;

    private readonly InferenceSession _session;
    private bool _disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="SpeakerEncoder"/> class.
    /// Load a speaker encoder model from an ONNX file. The front end follows the
    /// model's output dimension: the zs-v1 CAM++ encoder (192) gets
    /// <see cref="SpeakerFrontEnd.KaldiFbank"/>, anything else
    /// <see cref="SpeakerFrontEnd.Mel"/>.
    /// </summary>
    /// <param name="modelPath">Path to the speaker encoder ONNX model.</param>
    public SpeakerEncoder(string modelPath)
    {
        // Load for the CAM++ front end first; the output dimension decides
        // whether the legacy optimization level is needed instead.
        _session = CreateSession(modelPath, SpeakerFrontEnd.KaldiFbank);
        try
        {
            FrontEnd = ForEmbeddingDim(OutputDim(_session));
        }
        catch
        {
            _session.Dispose();
            throw;
        }

        if (FrontEnd != SpeakerFrontEnd.KaldiFbank)
        {
            _session.Dispose();
            _session = CreateSession(modelPath, FrontEnd);
        }
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SpeakerEncoder"/> class
    /// with an explicit front end.
    /// </summary>
    /// <param name="modelPath">Path to the speaker encoder ONNX model.</param>
    /// <param name="frontEnd">Feature front end to use.</param>
    public SpeakerEncoder(string modelPath, SpeakerFrontEnd frontEnd)
    {
        if (!Enum.IsDefined(frontEnd))
        {
            throw new ArgumentOutOfRangeException(nameof(frontEnd), frontEnd, "Unknown speaker front end.");
        }

        FrontEnd = frontEnd;
        _session = CreateSession(modelPath, frontEnd);
    }

    /// <summary>
    /// Gets the feature front end this encoder uses.
    /// </summary>
    public SpeakerFrontEnd FrontEnd { get; }

    /// <summary>
    /// Front end for an encoder whose embedding has <paramref name="dim"/> values
    /// (0 when unknown).
    /// </summary>
    internal static SpeakerFrontEnd ForEmbeddingDim(int dim) =>
        dim == CampplusEmbeddingDim ? SpeakerFrontEnd.KaldiFbank : SpeakerFrontEnd.Mel;

    // Last dimension of the first output, or 0 when it is dynamic.
    internal static int OutputDim(InferenceSession session)
    {
        NodeMetadata? output = session.OutputMetadata.Values.FirstOrDefault();
        int[] dims = output?.Dimensions ?? [];
        return dims.Length > 0 && dims[^1] > 0 ? dims[^1] : 0;
    }

    private static InferenceSession CreateSession(string modelPath, SpeakerFrontEnd frontEnd)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException($"Speaker encoder model not found: {modelPath}", modelPath);
        }

        // ONNX Runtime 1.24-1.28 graph optimizations (even the basic level)
        // change CAM++ output (cosine 0.998 against the unoptimized and 1.29+
        // result); the encoder runs once per reference, so the unoptimized
        // graph costs little.
        using var options = new SessionOptions
        {
            GraphOptimizationLevel = frontEnd == SpeakerFrontEnd.KaldiFbank
                ? GraphOptimizationLevel.ORT_DISABLE_ALL
                : GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 2,
            InterOpNumThreads = 1,

            // No ONNX Runtime log line on stderr, as for the model's session
            // (docs/spec/output-file-contract.toml [ort_log]).
            LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL,
        };

        return new InferenceSession(modelPath, options);
    }

    /// <summary>
    /// Encode audio samples into a speaker embedding vector.
    /// </summary>
    /// <param name="audioSamples">Mono float32 PCM samples.</param>
    /// <param name="sampleRate">Sample rate of the input audio. Audio at other
    /// rates is resampled to 16 kHz first (kaiser_best sinc for
    /// <see cref="SpeakerFrontEnd.KaldiFbank"/>, linear interpolation for
    /// <see cref="SpeakerFrontEnd.Mel"/>).</param>
    /// <returns>Speaker embedding vector (192-d and L2-normalized for the zs-v1
    /// CAM++ encoder, 256-d for the legacy ECAPA-TDNN encoder).</returns>
    public float[] Encode(float[] audioSamples, int sampleRate)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audioSamples);

        if (audioSamples.Length == 0)
        {
            throw new ArgumentException("Audio samples cannot be empty.", nameof(audioSamples));
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        bool kaldi = FrontEnd == SpeakerFrontEnd.KaldiFbank;

        // Resample to 16kHz if needed, then compute features: frame-major
        // layout [nFrames, nMels]
        float[] mel;
        if (kaldi)
        {
            float[] resampled = KaldiFbank.ResampleKaiserBest(audioSamples, sampleRate, MelSampleRate);
            mel = KaldiFbank.Fbank(resampled);
            KaldiFbank.SubtractBandMeans(mel);
        }
        else
        {
            float[] resampled = sampleRate != MelSampleRate
                ? ResampleLinear(audioSamples, sampleRate, MelSampleRate)
                : audioSamples;
            mel = ComputeMelSpectrogram(resampled);
        }

        int nFrames = mel.Length / MelNMels;

        if (nFrames == 0)
        {
            throw new ArgumentException("Audio is too short for mel spectrogram computation.", nameof(audioSamples));
        }

        // Create input tensor: [1, n_frames, n_mels] — CAM++ expects frame-major (time, mel)
        using var melTensor = OrtValue.CreateTensorValueFromMemory(
            mel, [1, nFrames, MelNMels]);

        // Dynamically read the model's first input name (CAM++ uses "feats", not "input")
        string firstInputName = _session.InputMetadata.Keys.First();
        var inputNames = new List<string> { firstInputName };
        var inputValues = new List<OrtValue> { melTensor };

        string[] outputNames = _session.OutputMetadata.Keys.ToArray();
        if (outputNames.Length == 0)
        {
            outputNames = ["output"];
        }

        using var runOptions = new RunOptions { LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL };
        using IDisposableReadOnlyCollection<OrtValue> results = _session.Run(runOptions, inputNames, inputValues, outputNames);

        ReadOnlySpan<float> embedding = results[0].GetTensorDataAsSpan<float>();
        return kaldi ? L2Normalize(embedding) : embedding.ToArray();
    }

    /// <summary>
    /// Encode audio from a WAV file into a speaker embedding.
    /// </summary>
    /// <param name="audioPath">Path to a WAV audio file.</param>
    /// <returns>Speaker embedding vector.</returns>
    public float[] EncodeFile(string audioPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(audioPath);
        if (!File.Exists(audioPath))
        {
            throw new FileNotFoundException($"Audio file not found: {audioPath}", audioPath);
        }

        (float[]? samples, int sampleRate) = ReadWavFile(audioPath);
        return Encode(samples, sampleRate);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _session.Dispose();
        _disposed = true;
    }

    // ------------------------------------------------------------------
    // Internal: WAV reading
    // ------------------------------------------------------------------
    private static (float[] Samples, int SampleRate) ReadWavFile(string path)
    {
        using FileStream stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);

        // RIFF header
        string riff = new(reader.ReadChars(4));
        if (riff != "RIFF")
        {
            throw new InvalidDataException($"Not a WAV file: {path}");
        }

        reader.ReadInt32(); // file size
        string wave = new(reader.ReadChars(4));
        if (wave != "WAVE")
        {
            throw new InvalidDataException($"Not a WAV file: {path}");
        }

        // Find fmt chunk
        int sampleRate = 0;
        short channels = 0;
        short bitsPerSample = 0;
        short audioFormat = 0;

        while (stream.Position < stream.Length)
        {
            string chunkId = new(reader.ReadChars(4));
            int chunkSize = reader.ReadInt32();

            if (chunkId == "fmt ")
            {
                audioFormat = reader.ReadInt16();
                channels = reader.ReadInt16();
                sampleRate = reader.ReadInt32();
                reader.ReadInt32(); // byte rate
                reader.ReadInt16(); // block align
                bitsPerSample = reader.ReadInt16();
                int remaining = chunkSize - 16;
                if (remaining > 0)
                {
                    reader.ReadBytes(remaining);
                }
            }
            else if (chunkId == "data")
            {
                int numSamples = chunkSize / (bitsPerSample / 8);
                float[] samples;

                if (bitsPerSample == 16)
                {
                    samples = new float[numSamples];
                    for (int i = 0; i < numSamples; i++)
                    {
                        samples[i] = reader.ReadInt16() / 32768f;
                    }
                }
                else if (bitsPerSample == 32 && audioFormat == 3) // IEEE float
                {
                    samples = new float[numSamples];
                    for (int i = 0; i < numSamples; i++)
                    {
                        samples[i] = reader.ReadSingle();
                    }
                }
                else
                {
                    throw new NotSupportedException($"Unsupported WAV format: {bitsPerSample}-bit, format={audioFormat}");
                }

                // Convert to mono
                if (channels > 1)
                {
                    int monoLen = samples.Length / channels;
                    float[] mono = new float[monoLen];
                    for (int i = 0; i < monoLen; i++)
                    {
                        float sum = 0;
                        for (int ch = 0; ch < channels; ch++)
                        {
                            sum += samples[(i * channels) + ch];
                        }

                        mono[i] = sum / channels;
                    }

                    return (mono, sampleRate);
                }

                return (samples, sampleRate);
            }
            else
            {
                reader.ReadBytes(chunkSize);
            }
        }

        throw new InvalidDataException($"No data chunk found in WAV file: {path}");
    }

    // ------------------------------------------------------------------
    // Internal: Audio processing
    // ------------------------------------------------------------------
    internal static float[] L2Normalize(ReadOnlySpan<float> embedding)
    {
        double sum = 0;
        foreach (float v in embedding)
        {
            sum += (double)v * v;
        }

        double norm = Math.Sqrt(sum);
        if (!double.IsFinite(norm) || norm <= 0)
        {
            throw new InvalidOperationException("Speaker encoder returned a zero or non-finite embedding.");
        }

        float[] output = new float[embedding.Length];
        for (int i = 0; i < output.Length; i++)
        {
            output[i] = (float)(embedding[i] / norm);
        }

        return output;
    }

    internal static float[] ResampleLinear(float[] samples, int fromRate, int toRate)
    {
        double ratio = (double)fromRate / toRate;
        int outputLen = (int)Math.Ceiling(samples.Length / ratio);
        float[] output = new float[outputLen];

        for (int i = 0; i < outputLen; i++)
        {
            double srcPos = i * ratio;
            int idx = (int)srcPos;
            float frac = (float)(srcPos - idx);

            if (idx + 1 < samples.Length)
            {
                output[i] = (samples[idx] * (1f - frac)) + (samples[idx + 1] * frac);
            }
            else if (idx < samples.Length)
            {
                output[i] = samples[idx];
            }
        }

        return output;
    }

    internal static float[] ComputeMelSpectrogram(float[] samples)
    {
        float[] melFilters = CreateMelFilterbank();
        float[] window = HannWindow(MelNFft);

        int nFrames = samples.Length >= MelNFft
            ? ((samples.Length - MelNFft) / MelHopLength) + 1
            : 0;

        int fftBins = (MelNFft / 2) + 1;

        // Frame-major layout: melSpec[frameIdx * MelNMels + melIdx]
        // CAM++ expects input shape [batch, T, 80] (time-first)
        float[] melSpec = new float[nFrames * MelNMels];

        for (int frameIdx = 0; frameIdx < nFrames; frameIdx++)
        {
            int start = frameIdx * MelHopLength;

            // Power spectrum via DFT
            float[] powerSpec = new float[fftBins];
            for (int k = 0; k < fftBins; k++)
            {
                float real = 0, imag = 0;
                float freq = -2f * MathF.PI * k / MelNFft;
                for (int n = 0; n < MelNFft; n++)
                {
                    float sample = (start + n < samples.Length)
                        ? samples[start + n] * window[n]
                        : 0f;
                    float angle = freq * n;
                    real += sample * MathF.Cos(angle);
                    imag += sample * MathF.Sin(angle);
                }

                powerSpec[k] = (real * real) + (imag * imag);
            }

            // Apply mel filterbank — store in frame-major order
            for (int melIdx = 0; melIdx < MelNMels; melIdx++)
            {
                float energy = 0;
                for (int k = 0; k < fftBins; k++)
                {
                    energy += melFilters[(melIdx * fftBins) + k] * powerSpec[k];
                }

                melSpec[(frameIdx * MelNMels) + melIdx] = MathF.Log(MathF.Max(energy, 1e-10f));
            }
        }

        // CMVN: subtract per-band mean across time (mean normalisation)
        if (nFrames > 0)
        {
            for (int melIdx = 0; melIdx < MelNMels; melIdx++)
            {
                float sum = 0f;
                for (int frameIdx = 0; frameIdx < nFrames; frameIdx++)
                {
                    sum += melSpec[(frameIdx * MelNMels) + melIdx];
                }

                float mean = sum / nFrames;
                for (int frameIdx = 0; frameIdx < nFrames; frameIdx++)
                {
                    melSpec[(frameIdx * MelNMels) + melIdx] -= mean;
                }
            }
        }

        return melSpec;
    }

    internal static float[] HannWindow(int length)
    {
        float[] window = new float[length];
        for (int n = 0; n < length; n++)
        {
            window[n] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * n / length));
        }

        return window;
    }

    internal static float[] CreateMelFilterbank()
    {
        int fftBins = (MelNFft / 2) + 1;
        float[] filterbank = new float[MelNMels * fftBins];

        float melFmin = HzToMel(MelFmin);
        float melFmax = HzToMel(MelFmax);

        float[] melPoints = new float[MelNMels + 2];
        for (int i = 0; i < melPoints.Length; i++)
        {
            melPoints[i] = melFmin + ((melFmax - melFmin) * i / (MelNMels + 1));
        }

        float[] binPoints = new float[melPoints.Length];
        for (int i = 0; i < melPoints.Length; i++)
        {
            binPoints[i] = MelToHz(melPoints[i]) * MelNFft / MelSampleRate;
        }

        for (int m = 0; m < MelNMels; m++)
        {
            // Convert to integer bin indices (matching Python's np.floor().astype(int))
            int left = (int)MathF.Floor(binPoints[m]);
            int center = (int)MathF.Floor(binPoints[m + 1]);
            int right = (int)MathF.Floor(binPoints[m + 2]);

            // Edge case: if the triangle collapses to a single bin, widen it to
            // guarantee a non-zero response (matches Python reference).
            if (left == center && center == right)
            {
                center = Math.Min(center + 1, fftBins - 1);
                right = Math.Min(right + 2, fftBins - 1);
            }
            else if (left == center)
            {
                center = Math.Min(center + 1, fftBins - 1);
            }

            if (center == right)
            {
                right = Math.Min(right + 1, fftBins - 1);
            }

            // Rising slope
            for (int k = left; k < center; k++)
            {
                if (center > left)
                {
                    filterbank[(m * fftBins) + k] = (float)(k - left) / (center - left);
                }
            }

            // Falling slope
            for (int k = center; k < right; k++)
            {
                if (right > center)
                {
                    filterbank[(m * fftBins) + k] = (float)(right - k) / (right - center);
                }
            }

            // Ensure center bin always has weight >= 1.0
            if (center < fftBins)
            {
                filterbank[(m * fftBins) + center] = MathF.Max(filterbank[(m * fftBins) + center], 1.0f);
            }
        }

        return filterbank;
    }

    internal static float HzToMel(float hz) => 2595f * MathF.Log10(1f + (hz / 700f));

    internal static float MelToHz(float mel) => 700f * (MathF.Pow(10f, mel / 2595f) - 1f);
}
