#ifndef PIPER_CUSTOM_DICTIONARY_HPP
#define PIPER_CUSTOM_DICTIONARY_HPP

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

namespace piper {

/**
 * カスタム辞書エントリ
 */
struct DictionaryEntry {
    std::string pronunciation;  // カタカナ読み
    int priority = 5;          // 優先度（0-10）

    DictionaryEntry() = default;
    DictionaryEntry(const std::string& pron, int pri = 5)
        : pronunciation(pron), priority(pri) {}
};

/**
 * 既定辞書 (data/dictionaries の default_tech_dict.json など) を読むかどうか
 */
enum class DefaultDictionaries {
    Load,  // 既定辞書を読む (既定のコンストラクタと同じ)
    Skip,  // 既定辞書を読まない (空の辞書から始める)
};

/**
 * カスタム辞書クラス
 * 技術用語や固有名詞の読みを管理し、テキスト前処理を行う
 *
 * 置換の規則 (正本: src/python/g2p/piper_plus_g2p/custom_dict.py、
 * 共通 fixture: tests/fixtures/dictionary/apply_cases.json):
 *   - キーのどこかに非 ASCII 文字があれば、境界を見ずにどこでも置換する。
 *   - ASCII だけのキーは、直前と直後の文字が ASCII 英数字でないときだけ置換する。
 *   - 大文字と小文字が両方あるキーは綴りどおりだけに一致し、ほかは ASCII の
 *     大文字小文字を区別しない。
 *   - 区別するキーの組を先に、区別しないキーの組を後に当てる。組の中では
 *     code point の数が多いキーが先 (同じ長さは登録順)。
 */
class CustomDictionary {
   public:
    // 既定辞書を読む
    CustomDictionary();
    // defaults が Skip なら既定辞書を読まずに空の辞書を作る
    explicit CustomDictionary(DefaultDictionaries defaults);
    explicit CustomDictionary(const std::string& dictPath);
    explicit CustomDictionary(const std::vector<std::string>& dictPaths);

    // 辞書の読み込み
    void loadDictionary(const std::string& dictPath);
    void loadDefaultDictionaries();

    // テキスト処理
    std::string applyToText(const std::string& text) const;

    // 単語管理
    void addWord(const std::string& word, const std::string& pronunciation, int priority = 5);
    bool removeWord(const std::string& word);
    std::optional<std::string> getPronunciation(const std::string& word) const;

    // 辞書の保存
    void saveDictionary(const std::string& outputPath) const;

    // 統計情報
    struct Stats {
        size_t totalEntries;
        size_t caseInsensitiveEntries;
        size_t caseSensitiveEntries;
    };
    Stats getStats() const;

   private:
    // 大文字小文字を区別しないエントリ（正規化済み）
    std::unordered_map<std::string, DictionaryEntry> entries_;

    // 大文字小文字を区別するエントリ
    std::unordered_map<std::string, DictionaryEntry> caseSensitiveEntries_;

    // 登録順 (長さが同じキーを登録順に当てるため)
    std::unordered_map<std::string, std::uint64_t> entryOrder_;
    std::unordered_map<std::string, std::uint64_t> caseSensitiveOrder_;
    std::uint64_t nextOrder_ = 0;

    // デフォルト辞書ディレクトリ
    std::filesystem::path defaultDictDir_;

    // ヘルパー関数
    void addEntry(const std::string& word, const DictionaryEntry& entry);
    std::string toLowerCase(const std::string& str) const;
    bool isMixedCase(const std::string& str) const;
};

// 便利な関数
std::unique_ptr<CustomDictionary> createDefaultDictionary();
std::string applyCustomDictionary(const std::string& text,
                                 const std::vector<std::string>& dictPaths = {});

} // namespace piper

#endif // PIPER_CUSTOM_DICTIONARY_HPP
