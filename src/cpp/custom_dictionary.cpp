#include "custom_dictionary.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <climits>
#else
#include <climits>
#endif

#include "json.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace piper {

// Get the directory containing the running executable (same logic as model_manager.cpp)
static fs::path getDictExeDir() {
#ifdef _WIN32
    wchar_t wbuf[MAX_PATH] = {0};
    DWORD len = GetModuleFileNameW(nullptr, wbuf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return fs::path(wbuf).parent_path();
    }
#elif defined(__APPLE__)
    char buf[PATH_MAX] = {0};
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) {
        return fs::path(buf).parent_path();
    }
#else
    try {
        return fs::canonical("/proc/self/exe").parent_path();
    } catch (...) {
        // fall through
    }
#endif
    return fs::current_path();
}

// Find the dictionaries directory: try exe-relative paths first, then
// fall back to the compile-time __FILE__-based path for development builds.
static fs::path findDictDir() {
    fs::path exeDir = getDictExeDir();
    std::error_code ec;

    // Exe-relative candidates (installed / packaged layout)
    std::vector<fs::path> candidates = {
        exeDir / "data" / "dictionaries",
        exeDir / ".." / "data" / "dictionaries",
        exeDir / ".." / "share" / "piper" / "dictionaries",
    };

    for (const auto& p : candidates) {
        if (fs::is_directory(p, ec)) {
            return fs::canonical(p, ec);
        }
    }

    // Compile-time fallback (development builds only)
    fs::path compilePath = fs::path(__FILE__).parent_path().parent_path().parent_path()
                           / "data" / "dictionaries";
    if (fs::is_directory(compilePath, ec)) {
        return compilePath;
    }

    // Last resort: return the first candidate (will simply fail to find files)
    return candidates.front();
}

CustomDictionary::CustomDictionary() : CustomDictionary(DefaultDictionaries::Load) {}

CustomDictionary::CustomDictionary(DefaultDictionaries defaults) {
    // デフォルト辞書ディレクトリを設定
    // 実行ファイルからの相対パスを優先、フォールバックで __FILE__ ベース
    defaultDictDir_ = findDictDir();

    if (defaults == DefaultDictionaries::Load) {
        loadDefaultDictionaries();
    }
}

CustomDictionary::CustomDictionary(const std::string& dictPath) : CustomDictionary() {
    loadDictionary(dictPath);
}

CustomDictionary::CustomDictionary(const std::vector<std::string>& dictPaths) : CustomDictionary() {
    for (const auto& path : dictPaths) {
        loadDictionary(path);
    }
}

void CustomDictionary::loadDefaultDictionaries() {
    std::vector<std::string> defaultDicts = {
        "default_tech_dict.json",
        "default_common_dict.json",
        "additional_tech_dict.json",  // 最新トレンドの技術用語
        "user_custom_dict.json"        // ユーザーカスタム辞書（日本語発音修正用）
    };

    for (const auto& dictName : defaultDicts) {
        auto dictPath = defaultDictDir_ / dictName;
        if (std::filesystem::exists(dictPath)) {
            try {
                loadDictionary(dictPath.string());
            } catch (const std::exception& e) {
                std::cerr << "Warning: Failed to load default dictionary "
                          << dictPath << ": " << e.what() << std::endl;
            }
        }
    }
}

void CustomDictionary::loadDictionary(const std::string& dictPath) {
    if (!std::filesystem::exists(dictPath)) {
        throw std::runtime_error("Dictionary file not found: " + dictPath);
    }

    std::ifstream file(dictPath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open dictionary file: " + dictPath);
    }

    json j;
    try {
        j = json::parse(file);
    } catch (const json::parse_error& e) {
        throw std::runtime_error("Failed to parse dictionary JSON: " + dictPath + ": " + e.what());
    }

    // バージョンチェック
    std::string version = "1.0";
    if (j.contains("version") && j["version"].is_string()) {
        version = j["version"].get<std::string>();
    }

    // エントリの取得（"entries" キーがあればその中、なければトップレベル）
    const json& entries = j.contains("entries") && j["entries"].is_object()
                          ? j["entries"] : j;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const std::string& word = it.key();

        // メタデータキーをスキップ
        if (word == "version" || word == "description" || word == "metadata") {
            continue;
        }

        // "//" で始まるキーはコメント (C# / Rust / Go と同じ)
        if (word.rfind("//", 0) == 0) {
            continue;
        }

        if (it.value().is_object()) {
            // V2形式: {"pronunciation": "...", "priority": N}
            const json& obj = it.value();
            if (obj.contains("pronunciation") && obj["pronunciation"].is_string()) {
                std::string pronunciation = obj["pronunciation"].get<std::string>();
                int priority = 5;
                if (obj.contains("priority") && obj["priority"].is_number_integer()) {
                    priority = obj["priority"].get<int>();
                }
                addEntry(word, DictionaryEntry(pronunciation, priority));
            }
        } else if (it.value().is_string()) {
            // V1形式: "word": "pronunciation"
            std::string pronunciation = it.value().get<std::string>();
            addEntry(word, DictionaryEntry(pronunciation, 5));
        }
    }
}

void CustomDictionary::addEntry(const std::string& word, const DictionaryEntry& entry) {
    if (isMixedCase(word)) {
        // 大文字小文字が混在している場合は区別する
        // (正本の Python と同じく priority を見ずに上書きする)
        caseSensitiveEntries_[word] = entry;
        caseSensitiveOrder_.emplace(word, nextOrder_++);
    } else {
        // 全て大文字または小文字の場合は正規化
        std::string normalizedWord = toLowerCase(word);

        // 既存エントリとの優先度比較
        auto it = entries_.find(normalizedWord);
        if (it != entries_.end()) {
            if (entry.priority <= it->second.priority) {
                return; // 既存の方が優先度が高い
            }
        }

        entries_[normalizedWord] = entry;
        entryOrder_.emplace(normalizedWord, nextOrder_++);
    }
}

namespace {

bool isAsciiAlnum(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

unsigned char asciiLower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c - 'A' + 'a') : c;
}

bool hasNonAscii(const std::string& s) {
    for (unsigned char c : s) {
        if (c > 0x7F) return true;
    }
    return false;
}

// UTF-8 の code point の数 (継続バイト 10xxxxxx を数えない)
size_t codePointCount(const std::string& s) {
    size_t count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++count;
    }
    return count;
}

bool matchesAt(const std::string& text, size_t pos, const std::string& word, bool caseSensitive) {
    for (size_t k = 0; k < word.size(); ++k) {
        unsigned char a = static_cast<unsigned char>(text[pos + k]);
        unsigned char b = static_cast<unsigned char>(word[k]);
        if (caseSensitive ? a != b : asciiLower(a) != asciiLower(b)) {
            return false;
        }
    }
    return true;
}

// word を左から重ならないように探して replacement に置き換える。
// ASCII だけのキーは、元のテキストで直前と直後の文字が ASCII 英数字でない
// ときだけ置換する (Python の (?<![a-zA-Z0-9])...(?![a-zA-Z0-9]) と同じ)。
// UTF-8 の多バイト文字のバイトはすべて 0x80 以上なので、直前・直後の 1 バイト
// を見れば足りる。境界で外れたときは 1 バイトだけ進めて探し直す。
// 非 ASCII のキーは境界を見ない。UTF-8 は先頭バイトと継続バイトが区別できる
// ため、正しい UTF-8 のテキストでは文字の途中から一致することはない。
// replacement は $ などを解釈せずにそのまま入れる。
std::string replaceWord(const std::string& text, const std::string& word,
                        const std::string& replacement, bool caseSensitive) {
    if (word.empty() || word.size() > text.size()) {
        return text;
    }

    const bool bounded = !hasNonAscii(word);
    std::string out;
    out.reserve(text.size());

    size_t i = 0;
    while (i < text.size()) {
        if (i + word.size() <= text.size() && matchesAt(text, i, word, caseSensitive)) {
            const size_t end = i + word.size();
            bool ok = true;
            if (bounded) {
                if (i > 0 && isAsciiAlnum(static_cast<unsigned char>(text[i - 1]))) ok = false;
                if (end < text.size() && isAsciiAlnum(static_cast<unsigned char>(text[end])))
                    ok = false;
            }
            if (ok) {
                out += replacement;
                i = end;
                continue;
            }
        }
        out += text[i];
        ++i;
    }
    return out;
}

struct SortedEntry {
    const std::string* word;
    const DictionaryEntry* entry;
    size_t length;  // code point の数
    std::uint64_t order;
};

// code point の数が多い順。同じ長さは登録順。
std::vector<SortedEntry> sortByLength(
    const std::unordered_map<std::string, DictionaryEntry>& entries,
    const std::unordered_map<std::string, std::uint64_t>& order) {
    std::vector<SortedEntry> sorted;
    sorted.reserve(entries.size());
    for (const auto& [word, entry] : entries) {
        auto it = order.find(word);
        const size_t length = codePointCount(word);
        sorted.push_back(
            {&word, &entry, length,
             it != order.end() ? it->second : std::numeric_limits<std::uint64_t>::max()});
    }
    std::sort(sorted.begin(), sorted.end(), [](const SortedEntry& a, const SortedEntry& b) {
        if (a.length != b.length) return a.length > b.length;
        return a.order < b.order;
    });
    return sorted;
}

}  // namespace

std::string CustomDictionary::applyToText(const std::string& text) const {
    std::string result = text;

    // 大文字小文字を区別するエントリを処理 (長い単語から)
    for (const auto& e : sortByLength(caseSensitiveEntries_, caseSensitiveOrder_)) {
        result = replaceWord(result, *e.word, e.entry->pronunciation, true);
    }

    // 大文字小文字を区別しないエントリを処理 (長い単語から)
    for (const auto& e : sortByLength(entries_, entryOrder_)) {
        result = replaceWord(result, *e.word, e.entry->pronunciation, false);
    }

    return result;
}

void CustomDictionary::addWord(const std::string& word, const std::string& pronunciation, int priority) {
    addEntry(word, DictionaryEntry(pronunciation, priority));
}

bool CustomDictionary::removeWord(const std::string& word) {
    bool removed = false;

    if (caseSensitiveEntries_.erase(word) > 0) {
        caseSensitiveOrder_.erase(word);
        removed = true;
    }

    std::string normalizedWord = toLowerCase(word);
    if (entries_.erase(normalizedWord) > 0) {
        entryOrder_.erase(normalizedWord);
        removed = true;
    }

    return removed;
}

std::optional<std::string> CustomDictionary::getPronunciation(const std::string& word) const {
    // 大文字小文字を区別してチェック
    auto it = caseSensitiveEntries_.find(word);
    if (it != caseSensitiveEntries_.end()) {
        return it->second.pronunciation;
    }

    // 正規化してチェック
    std::string normalizedWord = toLowerCase(word);
    auto it2 = entries_.find(normalizedWord);
    if (it2 != entries_.end()) {
        return it2->second.pronunciation;
    }

    return std::nullopt;
}

void CustomDictionary::saveDictionary(const std::string& outputPath) const {
    std::ofstream file(outputPath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open output file: " + outputPath);
    }

    // Use nlohmann::json to build the output so that keys and values
    // (which may contain " or \) are properly escaped.
    json root;
    root["version"] = "2.0";
    root["description"] = "Custom dictionary exported from Piper";
    root["metadata"] = {
        {"created", "auto-generated"},
        {"author", "Piper"},
        {"license", "MIT"}
    };

    json entries = json::object();

    for (const auto& [word, entry] : entries_) {
        entries[word] = {
            {"pronunciation", entry.pronunciation},
            {"priority", entry.priority}
        };
    }

    for (const auto& [word, entry] : caseSensitiveEntries_) {
        entries[word] = {
            {"pronunciation", entry.pronunciation},
            {"priority", entry.priority}
        };
    }

    root["entries"] = entries;

    file << root.dump(2) << "\n";
}

CustomDictionary::Stats CustomDictionary::getStats() const {
    return {
        entries_.size() + caseSensitiveEntries_.size(),
        entries_.size(),
        caseSensitiveEntries_.size()
    };
}

std::string CustomDictionary::toLowerCase(const std::string& str) const {
    std::string result = str;
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return result;
}

bool CustomDictionary::isMixedCase(const std::string& str) const {
    bool hasUpper = false;
    bool hasLower = false;

    // unsigned char: the bytes of a UTF-8 word are negative as char, and
    // passing a negative value other than EOF to <cctype> is undefined.
    for (unsigned char c : str) {
        if (std::isupper(c)) hasUpper = true;
        if (std::islower(c)) hasLower = true;
        if (hasUpper && hasLower) return true;
    }

    return false;
}

// 便利な関数の実装
std::unique_ptr<CustomDictionary> createDefaultDictionary() {
    return std::make_unique<CustomDictionary>();
}

std::string applyCustomDictionary(const std::string& text,
                                 const std::vector<std::string>& dictPaths) {
    CustomDictionary dict(dictPaths);
    return dict.applyToText(text);
}

} // namespace piper
