using System.Text.Json;

namespace PiperPlus.Core.Config;

/// <summary>
/// Provides access to the piper-plus voice catalog.
/// Mirrors the C++ <c>loadVoiceCatalog()</c> function in <c>model_manager.cpp</c>.
/// </summary>
public static class VoiceCatalog
{
    // -------------------------------------------------------------------
    // Built-in catalog (object initializers — no JSON parsing at runtime)
    // -------------------------------------------------------------------
    private static readonly VoiceInfo[] BuiltInVoices =
    [
        new VoiceInfo(
            Key: "multilingual-zero-shot-base-zs-v1",
            Name: "zero-shot-base-zs-v1",
            LanguageCode: "multilingual", LanguageFamily: "multilingual",
            LanguageNameNative: "Multilingual", LanguageNameEnglish: "Multilingual",
            Quality: "experimental", NumSpeakers: 571, Source: "piper-plus",
            RepoId: "ayousanz/piper-plus-base",
            Files:
            [
                new VoiceFileInfo("releases/zs-v1/base.onnx", 40777457, string.Empty),
                new VoiceFileInfo("releases/zs-v1/base.onnx.json", 6417, string.Empty),
            ],
            Aliases: ["base", "zero-shot-base-zs-v1", "ayousanz/piper-plus-base"],
            Description: "Experimental zs-v1 base; requires a CAM++ 192-dimensional reference embedding; not quality-approved")
        {
            Revision = "3620ed788667cb76f08bd6cf2db8152c1f4c8bd1",
        },
        new VoiceInfo(
            Key: "ja_JP-tsukuyomi-chan-medium",
            Name: "tsukuyomi-chan",
            LanguageCode: "ja_JP",
            LanguageFamily: "ja",
            LanguageNameNative: "日本語",
            LanguageNameEnglish: "Japanese",
            Quality: "medium",
            NumSpeakers: 1,
            Source: "piper-plus",
            RepoId: "ayousanz/piper-plus-tsukuyomi-chan",
            Files:
            [
                new VoiceFileInfo("tsukuyomi-chan-6lang-fp16.onnx", 39652717, string.Empty),
                new VoiceFileInfo("config.json", 6901, string.Empty),
            ],
            Aliases:
            [
                "tsukuyomi",
                "tsukuyomi-chan",
                "ja-tsukuyomi",
                "ayousanz/piper-plus-tsukuyomi-chan",
            ],
            Description: "Tsukuyomi-chan 6-language TTS model fine-tuned from multilingual base (FP16, MB-iSTFT)")
        {
            // Canonical source: test/model_resolution_vectors.json (voice_catalog
            // notice / notice_files), checked by scripts/check_voice_catalog_parity.py.
            Notice =
            [
                "[piper-plus] つくよみちゃんモデルの利用条件 / Terms for the Tsukuyomi-chan model",
                "生成した音声を使うときは「Piper Plus:つくよみちゃん」のクレジット表記が必須です。",
                "Credit 'Piper Plus:つくよみちゃん' is required when you use the generated audio.",
                "非公式の作品です。夢前黎様は開発・サポートに携わっていません。お問い合わせは開発者へ。",
                "Unofficial work. Rei Yumesaki is not involved in development or support; contact the developer.",
                "禁止事項と規約 / Terms and prohibited uses: https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan",
            ],
            NoticeFiles = ["tsukuyomi-chan-6lang-fp16.onnx", "tsukuyomi.onnx"],
        },

        new VoiceInfo(
            Key: "ja_JP-css10-6lang-medium",
            Name: "css10-6lang",
            LanguageCode: "ja_JP",
            LanguageFamily: "ja",
            LanguageNameNative: "日本語",
            LanguageNameEnglish: "Japanese",
            Quality: "medium",
            NumSpeakers: 1,
            Source: "piper-plus",
            RepoId: "ayousanz/piper-plus-css10-ja-6lang",
            Files:
            [
                new VoiceFileInfo("css10-ja-6lang-fp16.onnx", 39652717, string.Empty),
                new VoiceFileInfo("config.json", 5912, string.Empty),
            ],
            Aliases:
            [
                "css10",
                "css10-6lang",
                "css10-ja",
                "ja-css10",
                "ayousanz/piper-plus-css10-ja-6lang",
            ],
            Description: "CSS10 Japanese 6-language TTS model fine-tuned from multilingual base (FP16, MB-iSTFT, 6841 utterances)"),
    ];

    /// <summary>
    /// Returns the embedded piper-plus catalog (no I/O).
    /// </summary>
    /// <returns></returns>
    public static IReadOnlyList<VoiceInfo> LoadBuiltInCatalog()
        => BuiltInVoices;

    /// <summary>
    /// Loads a voice catalog from an external <c>voices.json</c> file.
    /// The JSON format matches the C++ upstream catalog: a dictionary keyed by voice key.
    /// </summary>
    /// <exception cref="FileNotFoundException">Thrown when <paramref name="path"/> does not exist.</exception>
    /// <exception cref="InvalidOperationException">Thrown when deserialization fails.</exception>
    /// <returns></returns>
    public static IReadOnlyList<VoiceInfo> LoadFromFile(string path)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException(
                $"Voices catalog file not found: {path}", path);
        }

        using FileStream stream = File.OpenRead(path);
        Dictionary<string, VoiceJsonEntry>? dict = JsonSerializer.Deserialize(
            stream,
            VoiceCatalogJsonContext.Default.DictionaryStringVoiceJsonEntry);

        if (dict is null)
        {
            throw new InvalidOperationException(
                $"Failed to deserialize voice catalog from: {path}");
        }

        var result = new List<VoiceInfo>(dict.Count);
        foreach ((string? key, VoiceJsonEntry? entry) in dict)
        {
            result.Add(VoiceJsonConverter.ToVoiceInfo(key, entry));
        }

        return result;
    }

    private static readonly Lazy<IReadOnlyList<VoiceInfo>> S_cachedCatalog =
        new(() => LoadMergedCatalogInternal(null));

    /// <summary>
    /// Returns the built-in catalog merged with an optional external <c>voices.json</c>.
    /// Built-in entries take precedence when keys collide (same semantics as the C++ implementation).
    /// The result is sorted by language code, then by key.
    /// When <paramref name="externalVoicesJsonPath"/> is <c>null</c>, the result is cached
    /// (thread-safe via <see cref="Lazy{T}"/>).
    /// </summary>
    /// <returns></returns>
    public static IReadOnlyList<VoiceInfo> LoadMergedCatalog(string? externalVoicesJsonPath = null)
    {
        if (externalVoicesJsonPath is null)
        {
            return S_cachedCatalog.Value;
        }

        // External file specified — bypass cache
        return LoadMergedCatalogInternal(externalVoicesJsonPath);
    }

    private static IReadOnlyList<VoiceInfo> LoadMergedCatalogInternal(string? externalVoicesJsonPath)
    {
        IReadOnlyList<VoiceInfo> builtIn = LoadBuiltInCatalog();

        if (string.IsNullOrEmpty(externalVoicesJsonPath) || !File.Exists(externalVoicesJsonPath))
        {
            // Nothing to merge — return built-in sorted
            return SortCatalog(builtIn);
        }

        IReadOnlyList<VoiceInfo> external;
        try
        {
            external = LoadFromFile(externalVoicesJsonPath);
        }
        catch (Exception ex)
        {
            // If external file is unreadable, fall back to built-in only
            System.Diagnostics.Debug.WriteLine(
                $"Failed to load external voices catalog: {ex.Message}");
            return SortCatalog(builtIn);
        }

        // Merge: built-in keys win
        var merged = new Dictionary<string, VoiceInfo>(
            builtIn.Count + external.Count, StringComparer.Ordinal);

        foreach (VoiceInfo voice in builtIn)
        {
            merged[voice.Key] = voice;
        }

        foreach (VoiceInfo voice in external)
        {
            merged.TryAdd(voice.Key, voice);
        }

        return SortCatalog(merged.Values);
    }

    // -------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------

    /// <summary>
    /// Sorts voices by language code, then by key (same order as C++ loadVoiceCatalog).
    /// </summary>
    private static IReadOnlyList<VoiceInfo> SortCatalog(IEnumerable<VoiceInfo> voices)
    {
        var list = voices.ToList();
        list.Sort((a, b) =>
        {
            int cmp = string.Compare(a.LanguageCode, b.LanguageCode, StringComparison.Ordinal);
            return cmp != 0 ? cmp : string.Compare(a.Key, b.Key, StringComparison.Ordinal);
        });
        return list;
    }
}
