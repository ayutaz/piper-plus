using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace PiperPlus.Core.Phonemize;

/// <summary>
/// Text pre-processing custom dictionary.
/// <para>
/// Loads dictionary files in either TSV or JSON format. Case-sensitive keys
/// are applied before case-insensitive keys, and within each group longer
/// keys take priority over shorter ones (see <see cref="ApplyToText"/>).
/// </para>
/// <para>
/// Mirrors the custom dictionary functionality in the Python
/// (<c>src/python/g2p/piper_plus_g2p/custom_dict.py</c>), C++
/// (<c>src/cpp/custom_dictionary.cpp</c>) and Rust
/// (<c>src/rust/piper-plus-g2p/src/custom_dict.rs</c>) implementations.
/// </para>
/// </summary>
/// <remarks>
/// <para><b>TSV format</b> (UTF-8, tab-separated):</para>
/// <code>
/// # Comment lines start with '#'
/// source_text\treplacement_text
/// </code>
/// <para><b>JSON v1.0 format</b>:</para>
/// <code>
/// { "version": "1.0", "entries": { "API": "エーピーアイ" } }
/// </code>
/// <para><b>JSON v2.0 format</b> (with priority):</para>
/// <code>
/// { "version": "2.0", "entries": { "API": { "pronunciation": "エーピーアイ", "priority": 8 } } }
/// </code>
/// <para>Format is auto-detected by file extension: <c>.json</c> files use
/// JSON parsing, all other extensions use TSV parsing.</para>
/// <list type="bullet">
///   <item>Empty lines and comment lines (starting with <c>#</c>) are skipped in TSV.</item>
///   <item>Keys starting with <c>//</c> and metadata keys (<c>version</c>,
///         <c>description</c>, <c>metadata</c>) are skipped in JSON.</item>
///   <item>Higher priority values win when the same key appears in multiple files.</item>
/// </list>
/// <para><b>Thread safety:</b> Loading operations (<see cref="LoadDictionary"/>,
/// <see cref="LoadDictionaries"/>, <see cref="LoadDefaults"/>) are <i>not</i> safe
/// to invoke concurrently with each other or with <see cref="ApplyToText"/>.
/// The intended usage is: load all dictionaries from a single thread at startup,
/// then call <see cref="ApplyToText"/> concurrently from any thread thereafter.
/// The <c>volatile</c> on <c>_dirty</c>/<c>_sorted</c> covers the double-checked
/// locking read in <see cref="ApplyToText"/>; it does <i>not</i> make load-while-read
/// safe (a write to <c>_dirty</c> from <c>AddEntry</c> can be overwritten by the
/// reader's <c>_dirty = false</c>, leaving the cache stale).</para>
/// </remarks>
public sealed class CustomDictionary
{
    private static ILogger logger = NullLogger.Instance;

    // Keyed by (dictionary key, case-sensitive flag). Only ASCII-only keys are
    // compiled into a regex; keys with a non-ASCII character use plain
    // substring replacement and never reach this cache.
    private static readonly ConcurrentDictionary<(string Key, bool CaseSensitive), Regex> _regexCache = new();

    // An ASCII-only key matches only when the characters before and after it
    // are not ASCII letters or digits. "\b" is not used: .NET's Unicode \b
    // treats Japanese as word characters (so "AIです" would not match) and
    // finds no boundary after a key ending in a symbol (e.g. "C++ is").
    // "(?-i:...)" keeps the boundary class ASCII-only under IgnoreCase.
    private const string AsciiBoundaryBefore = "(?<!(?-i:[A-Za-z0-9]))";
    private const string AsciiBoundaryAfter = "(?!(?-i:[A-Za-z0-9]))";

    /// <summary>
    /// Replace the default (no-op) logger used for dictionary load warnings.
    /// Call once at application startup; not required for correct operation.
    /// </summary>
    public static void SetLogger(ILogger logger)
    {
        CustomDictionary.logger = logger ?? NullLogger.Instance;
    }

    private static Regex GetOrCreateRegex(string key, bool caseSensitive)
    {
        return _regexCache.GetOrAdd((key, caseSensitive), _ =>
        {
            var pattern = AsciiBoundaryBefore + Regex.Escape(key) + AsciiBoundaryAfter;
            RegexOptions options = RegexOptions.Compiled | RegexOptions.CultureInvariant;
            if (!caseSensitive)
            {
                options |= RegexOptions.IgnoreCase;
            }

            return new Regex(pattern, options);
        });
    }

    /// <summary>
    /// A single dictionary entry with key, value (replacement text), priority,
    /// and case-sensitivity flag.
    /// Higher priority wins when the same key is loaded from multiple files.
    /// </summary>
    /// <param name="Key">The original dictionary key (before any normalization).</param>
    /// <param name="Value">The replacement text (pronunciation).</param>
    /// <param name="Priority">Priority for conflict resolution (higher wins).</param>
    /// <param name="IsCaseSensitive">
    /// <c>true</c> for mixed-case keys (e.g. "PyTorch") that must match exactly;
    /// <c>false</c> for all-upper or all-lower keys that match case-insensitively.
    /// </param>
    private record DictionaryEntry(string Key, string Value, int Priority = 5, bool IsCaseSensitive = false);

    // Entries stored with priority support.
    // Kept in a list so we can sort by key length for longest-match-first application.
    private readonly List<DictionaryEntry> _entries = new();

    // Track whether the sorted cache is stale.
    // volatile: ApplyToText performs a double-checked read of this field outside
    // _sortLock; the volatile semantics ensure writes from AddEntry (invoked by
    // LoadDictionary/LoadDictionaries/LoadDefaults) become visible to readers.
    // See class XML doc for thread-safety scope — this does not make load-while-
    // read safe; loading must complete before concurrent ApplyToText calls.
    private volatile bool _dirty;

    // Sorted snapshot used by ApplyToText (rebuilt lazily when _dirty is true).
    // volatile: the same double-checked read path needs to observe the reference
    // published by another thread that rebuilt the list under _sortLock.
    private volatile List<DictionaryEntry>? _sorted;

    private readonly object _sortLock = new();

    /// <summary>
    /// Number of entries currently loaded.
    /// </summary>
    public int Count => _entries.Count;

    /// <summary>
    /// Load a single dictionary file.
    /// <para>
    /// Format is auto-detected by file extension: <c>.json</c> files are
    /// parsed as JSON (v1.0 / v2.0), all other extensions are parsed as TSV.
    /// </para>
    /// </summary>
    /// <param name="filePath">
    /// Path to a UTF-8 dictionary file (TSV or JSON).
    /// </param>
    /// <exception cref="FileNotFoundException">
    /// Thrown when <paramref name="filePath"/> does not exist.
    /// </exception>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="filePath"/> is <c>null</c>.
    /// </exception>
    /// <exception cref="JsonException">
    /// Thrown when a <c>.json</c> file contains malformed JSON.
    /// </exception>
    public void LoadDictionary(string filePath)
    {
        ArgumentNullException.ThrowIfNull(filePath);

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException(
                $"Dictionary file not found: {filePath}", filePath);
        }

        if (filePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
        {
            LoadJsonDictionary(filePath);
        }
        else
        {
            LoadTsvDictionary(filePath);
        }
    }

    // ----------------------------------------------------------------
    // TSV loading (original format)
    // ----------------------------------------------------------------
    private void LoadTsvDictionary(string filePath)
    {
        using var reader = new StreamReader(filePath, Encoding.UTF8);
        string? line;

        while ((line = reader.ReadLine()) is not null)
        {
            // Skip empty lines.
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }

            // Skip comment lines.
            if (line.StartsWith('#'))
            {
                continue;
            }

            // Split on the first tab.
            int tabIndex = line.IndexOf('\t');
            if (tabIndex < 0)
            {
                continue; // Malformed line — no tab found; skip silently.
            }

            string key = line[..tabIndex];
            string value = line[(tabIndex + 1)..];

            if (key.Length == 0)
            {
                continue; // Empty key — skip.
            }

            AddEntry(key, value, 5);
        }
    }

    // ----------------------------------------------------------------
    // JSON loading (v1.0 / v2.0 — matches C++/Rust format)
    // ----------------------------------------------------------------
    private void LoadJsonDictionary(string filePath)
    {
        string json = File.ReadAllText(filePath, Encoding.UTF8);
        using var doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;

        // Get entries — either from "entries" key or root level.
        JsonElement entries;
        if (root.TryGetProperty("entries", out JsonElement entriesObj)
            && entriesObj.ValueKind == JsonValueKind.Object)
        {
            entries = entriesObj;
        }
        else
        {
            entries = root;
        }

        foreach (JsonProperty prop in entries.EnumerateObject())
        {
            string word = prop.Name;

            // Skip metadata keys.
            if (word is "version" or "description" or "metadata")
            {
                continue;
            }

            // Skip comment keys (v2.0 convention).
            if (word.StartsWith("//"))
            {
                continue;
            }

            if (prop.Value.ValueKind == JsonValueKind.Object)
            {
                // V2.0: { "pronunciation": "...", "priority": N }
                if (prop.Value.TryGetProperty("pronunciation", out JsonElement pronEl))
                {
                    string pronunciation = pronEl.GetString() ?? string.Empty;
                    int priority = 5;
                    if (prop.Value.TryGetProperty("priority", out JsonElement priEl)
                        && priEl.ValueKind == JsonValueKind.Number)
                    {
                        priority = priEl.GetInt32();
                    }

                    AddEntry(word, pronunciation, priority);
                }
            }
            else if (prop.Value.ValueKind == JsonValueKind.String)
            {
                // V1.0: "word": "pronunciation"
                AddEntry(word, prop.Value.GetString() ?? string.Empty, 5);
            }
        }
    }

    // ----------------------------------------------------------------
    // Priority-aware entry insertion
    // ----------------------------------------------------------------
    private void AddEntry(string key, string value, int priority)
    {
        bool caseSensitive = IsMixedCase(key);

        // For case-insensitive entries, match by lowered key to deduplicate
        // (e.g. "API" and "api" should be treated as the same entry).
        var existing = _entries.FindIndex(e =>
            caseSensitive
                ? (e.IsCaseSensitive && e.Key == key)
                : (!e.IsCaseSensitive && string.Equals(e.Key, key, StringComparison.OrdinalIgnoreCase)));

        if (existing >= 0)
        {
            if (priority <= _entries[existing].Priority)
            {
                return; // Existing has higher or equal priority — keep it.
            }

            _entries[existing] = new DictionaryEntry(key, value, priority, caseSensitive);
        }
        else
        {
            _entries.Add(new DictionaryEntry(key, value, priority, caseSensitive));
        }

        _dirty = true;
    }

    /// <summary>
    /// Load default dictionaries from standard locations.
    /// <para>
    /// Searches for a <c>data/dictionaries/</c> directory relative to the
    /// application base directory, its parent directories, and the current
    /// working directory.  All <c>*.json</c> files in the first directory
    /// found are loaded in ordinal-sorted order (matching C++ behaviour).
    /// Files that fail to parse are silently skipped with a log warning.
    /// </para>
    /// </summary>
    public void LoadDefaults()
    {
        var searchPaths = new List<string>();

        // Exe-relative paths (matches C++ findDictDir candidates)
        var exeDir = AppContext.BaseDirectory.TrimEnd(
            Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        searchPaths.Add(Path.Join(exeDir, "data", "dictionaries"));
        searchPaths.Add(Path.Join(exeDir, "..", "data", "dictionaries"));
        searchPaths.Add(Path.Join(exeDir, "..", "..", "data", "dictionaries"));

        // Working directory
        searchPaths.Add(Path.Join(
            Directory.GetCurrentDirectory(), "data", "dictionaries"));

        foreach (var searchPath in searchPaths)
        {
            if (!Directory.Exists(searchPath))
            {
                continue;
            }

            // Load in sorted order (matching C++ behaviour)
            var files = Directory.GetFiles(searchPath, "*.json")
                .OrderBy(f => f, StringComparer.Ordinal)
                .ToArray();

            foreach (var file in files)
            {
                try
                {
                    LoadDictionary(file);
                }
                catch (Exception ex)
                {
                    logger.LogWarning(
                        "Failed to load default dictionary {File}: {Message}",
                        file, ex.Message);
                }
            }

            // Only load from first found directory
            return;
        }
    }

    /// <summary>
    /// Load multiple dictionary files. If loading one file fails, a warning
    /// is logged via <see cref="SetLogger"/> and the remaining files are still processed.
    /// </summary>
    /// <param name="filePaths">Paths to dictionary files.</param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="filePaths"/> is <c>null</c>.
    /// </exception>
    public void LoadDictionaries(IEnumerable<string> filePaths)
    {
        ArgumentNullException.ThrowIfNull(filePaths);

        foreach (var filePath in filePaths)
        {
            try
            {
                LoadDictionary(filePath);
            }
            catch (Exception ex)
            {
                logger.LogWarning(
                    "Failed to load dictionary {FilePath}: {Message}",
                    filePath, ex.Message);
            }
        }
    }

    /// <summary>
    /// Apply all dictionary entries to <paramref name="text"/>.
    /// <para>
    /// Matches the Python canonical implementation and the shared fixture
    /// <c>tests/fixtures/dictionary/apply_cases.json</c> (Issue #1085):
    /// </para>
    /// <list type="bullet">
    ///   <item>Mixed-case keys (e.g. "GitHub") match only their own spelling;
    ///         all-upper or all-lower keys (e.g. "AI", "python") match in any case.</item>
    ///   <item>All case-sensitive keys are applied first, then the
    ///         case-insensitive keys; within each group the longer key (counted
    ///         in Unicode code points) goes first.</item>
    ///   <item>An ASCII-only key is replaced only when the characters before and
    ///         after it are not ASCII letters or digits, so "AI" matches in
    ///         "AIです" and "AI_model" but not in "RAID"; "C++" matches in
    ///         "C++ is fast" but not in "C++17".</item>
    ///   <item>A key with any non-ASCII character (e.g. "APIキー") is replaced
    ///         wherever it occurs.</item>
    ///   <item>The replacement text is inserted literally (no <c>$</c> substitution).</item>
    ///   <item>Replacements are applied in sequence, so a later key may match
    ///         the output of an earlier one.</item>
    /// </list>
    /// </summary>
    /// <param name="text">Input text.</param>
    /// <returns>Text with all matching entries replaced.</returns>
    public string ApplyToText(string text)
    {
        if (string.IsNullOrEmpty(text) || _entries.Count == 0)
        {
            return text;
        }

        // Rebuild sorted snapshot when entries have changed.
        if (_dirty || _sorted is null)
        {
            lock (_sortLock)
            {
                if (_dirty || _sorted is null)
                {
                    // Case-sensitive group first, then case-insensitive; longest
                    // key (in code points) first within each group.
                    _sorted = _entries
                        .OrderByDescending(e => e.IsCaseSensitive)
                        .ThenByDescending(e => CodePointCount(e.Key))
                        .ThenBy(e => e.Key, StringComparer.Ordinal)
                        .ToList();
                    _dirty = false;
                }
            }
        }

        foreach (DictionaryEntry entry in _sorted)
        {
            if (IsAsciiOnly(entry.Key))
            {
                // Fast pre-check: skip regex if the key doesn't appear at all.
                if (text.IndexOf(entry.Key, entry.IsCaseSensitive ? StringComparison.Ordinal : StringComparison.OrdinalIgnoreCase) < 0)
                {
                    continue;
                }

                // ASCII-only keys: replace only between non-alphanumeric ASCII
                // boundaries. The evaluator inserts the value literally, so a
                // '$' in the pronunciation is not treated as a group reference.
                Regex regex = GetOrCreateRegex(entry.Key, entry.IsCaseSensitive);
                string value = entry.Value;
                text = regex.Replace(text, _ => value);
            }
            else
            {
                // Non-ASCII (Japanese, Chinese, etc.): simple substring replacement.
                StringComparison comparison = entry.IsCaseSensitive
                    ? StringComparison.Ordinal
                    : StringComparison.OrdinalIgnoreCase;
                text = text.Replace(entry.Key, entry.Value, comparison);
            }
        }

        return text;
    }

    // ----------------------------------------------------------------
    // Helper methods for case sensitivity and word boundary detection
    // ----------------------------------------------------------------

    /// <summary>
    /// Returns <c>true</c> when <paramref name="word"/> contains both
    /// upper-case and lower-case characters (e.g. "PyTorch", "iPhone").
    /// Such words are stored in the case-sensitive bucket and require
    /// exact-case matching.
    /// </summary>
    private static bool IsMixedCase(string word)
    {
        bool hasUpper = false, hasLower = false;
        foreach (char c in word)
        {
            if (char.IsUpper(c))
            {
                hasUpper = true;
            }

            if (char.IsLower(c))
            {
                hasLower = true;
            }

            if (hasUpper && hasLower)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Returns <c>true</c> when every character of <paramref name="word"/> is
    /// in the ASCII range (0-127). A key with a non-ASCII character anywhere
    /// (e.g. "APIキー") is replaced without a boundary check.
    /// </summary>
    private static bool IsAsciiOnly(string word)
    {
        foreach (char c in word)
        {
            if (c > 127)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Number of Unicode code points in <paramref name="word"/> (a surrogate
    /// pair counts once), matching Python's <c>len(str)</c>.
    /// </summary>
    private static int CodePointCount(string word)
    {
        int count = 0;
        foreach (char c in word)
        {
            if (!char.IsLowSurrogate(c))
            {
                count++;
            }
        }

        return count;
    }
}
