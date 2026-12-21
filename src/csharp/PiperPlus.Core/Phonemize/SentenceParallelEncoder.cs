using System;
using System.Collections.Generic;
using System.Runtime.ExceptionServices;
using System.Threading.Tasks;

namespace PiperPlus.Core.Phonemize;

/// <summary>
/// Parallelizes per-sentence G2P encoding so multi-sentence inputs can encode
/// all sentences before sequentially running ONNX inference.
/// </summary>
/// <remarks>
/// <para>
/// This is Phase 1 of issue #383. The Python runtime ships the same design
/// (see <c>src/python_run/piper_plus/voice.py</c>: <c>_resolve_g2p_parallelism</c> /
/// <c>_map_sentences</c>). The G2P pass typically accounts for 19~26% of cold-cache
/// total latency on multi-sentence inputs; parallelising it leaves the ORT
/// inference pipeline unchanged while shaving that fraction.
/// </para>
/// <para>
/// <b>Thread-safety contract.</b> The supplied per-sentence delegate is invoked
/// from worker threads, so callers must ensure the captured phonemizer and
/// dictionary state is safe under concurrent reads. The bundled phonemizers
/// are immutable after construction, satisfying this contract.
/// </para>
/// <para>
/// <b>Auto cap = 4.</b> Mirrors the Python rationale: ORT typically uses
/// ~4 intra-op threads, and most G2P backends wrap native code where 2~4
/// threads already saturate available work. Setting
/// <c>PIPER_PLUS_G2P_PARALLELISM=1</c> restores the strictly-serial path.
/// </para>
/// </remarks>
public static class SentenceParallelEncoder
{
    /// <summary>Upper bound on the auto-resolved worker count.</summary>
    public const int AutoParallelismCap = 4;

    /// <summary>Environment variable that overrides the auto-resolved worker count.</summary>
    public const string ParallelismEnvVar = "PIPER_PLUS_G2P_PARALLELISM";

    /// <summary>
    /// Decide how many workers to spend on the G2P pass.
    /// </summary>
    /// <param name="sentenceCount">Number of sentences to encode.</param>
    /// <returns>
    /// <c>1</c> to take the strictly-serial path (zero <see cref="Parallel"/> overhead).
    /// <c>&gt;= 2</c> for parallel encoding.
    /// </returns>
    /// <remarks>
    /// Resolution order:
    /// <list type="bullet">
    ///   <item><c>PIPER_PLUS_G2P_PARALLELISM=N</c> (N &lt;= 1, including 0 and negatives): force serial.</item>
    ///   <item><c>PIPER_PLUS_G2P_PARALLELISM=N</c> (N &gt;= 2): force N workers
    ///     (capped at <paramref name="sentenceCount"/>).</item>
    ///   <item>Otherwise (auto): <c>min(sentenceCount, max(2, cores/2),
    ///     <see cref="AutoParallelismCap"/>)</c>. Falls back to 1 when
    ///     <paramref name="sentenceCount"/> &lt;= 1.</item>
    /// </list>
    /// A value that is not an integer falls through to auto (issue #1081,
    /// <c>[env_vars.parsing]</c> of docs/spec/ort-session-contract.toml).
    /// </remarks>
    public static int ResolveParallelism(int sentenceCount)
    {
        // Integer rule shared with every runtime (issue #1081): trimmed,
        // base-10, optional sign, 64-bit, so "99999999999" is an integer.
        if (EnvFlags.TryParseInteger(
            Environment.GetEnvironmentVariable(ParallelismEnvVar), out long n))
        {
            if (n <= 1)
            {
                return 1;
            }

            return (int)Math.Max(1, Math.Min(n, sentenceCount));
        }

        // Not an integer, or unset: fall through to auto.
        if (sentenceCount <= 1)
        {
            return 1;
        }

        int cores = Environment.ProcessorCount;
        int autoWorkers = Math.Min(Math.Max(2, cores / 2), AutoParallelismCap);
        return Math.Max(1, Math.Min(sentenceCount, autoWorkers));
    }

    /// <summary>
    /// Apply <paramref name="encodeOne"/> to each sentence and return the
    /// results in input order.
    /// </summary>
    /// <typeparam name="TResult">Encoded sentence payload type.</typeparam>
    /// <param name="sentences">Sentences to encode.</param>
    /// <param name="encodeOne">Per-sentence encoder. Must be safe to invoke from
    /// multiple threads concurrently when parallel mode is selected.</param>
    /// <param name="parallelismOverride">Optional explicit worker count.
    /// Pass <c>null</c> to use <see cref="ResolveParallelism"/>.</param>
    /// <returns>Per-sentence encoded results in the same order as <paramref name="sentences"/>.</returns>
    /// <remarks>
    /// When <paramref name="encodeOne"/> throws, the exception of the first
    /// failing sentence propagates as is, in serial and parallel mode alike
    /// (not wrapped in an <see cref="AggregateException"/>).
    /// </remarks>
    public static TResult[] EncodeAll<TResult>(
        IReadOnlyList<string> sentences,
        Func<string, TResult> encodeOne,
        int? parallelismOverride = null)
    {
        ArgumentNullException.ThrowIfNull(sentences);
        ArgumentNullException.ThrowIfNull(encodeOne);

        int parallelism = parallelismOverride ?? ResolveParallelism(sentences.Count);
        var results = new TResult[sentences.Count];

        if (parallelism <= 1 || sentences.Count <= 1)
        {
            for (int i = 0; i < sentences.Count; i++)
            {
                results[i] = encodeOne(sentences[i]);
            }

            return results;
        }

        // Parallel.For with index-based writes preserves output order even
        // though work units complete out-of-order.
        //
        // A failure is caught here, not left to Parallel.For, which would
        // throw an AggregateException where the serial path throws the
        // encoder's own exception. Break() still runs every lower index, so
        // the lowest failing index is the sentence the serial path stops at,
        // and its exception is rethrown with its original stack trace.
        var options = new ParallelOptions { MaxDegreeOfParallelism = parallelism };
        var failures = new ExceptionDispatchInfo?[sentences.Count];
        Parallel.For(0, sentences.Count, options, (i, state) =>
        {
            try
            {
                results[i] = encodeOne(sentences[i]);
            }
            catch (Exception ex)
            {
                failures[i] = ExceptionDispatchInfo.Capture(ex);
                state.Break();
            }
        });

        foreach (ExceptionDispatchInfo? failure in failures)
        {
            failure?.Throw();
        }

        return results;
    }
}
