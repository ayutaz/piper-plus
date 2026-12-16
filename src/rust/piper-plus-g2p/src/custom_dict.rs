//! カスタム辞書モジュール
//!
//! 技術用語や固有名詞の読みを管理し、テキスト前処理を行う。
//! Python `custom_dict.py` と同一ロジックの Rust 移植。
//!
//! ## JSON 辞書フォーマット
//!
//! **v1.0** (単純形式):
//! ```json
//! { "version": "1.0", "entries": { "API": "エーピーアイ" } }
//! ```
//!
//! **v2.0** (詳細形式):
//! ```json
//! { "version": "2.0", "entries": { "API": { "pronunciation": "エーピーアイ", "priority": 5 } } }
//! ```

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use regex::{NoExpand, Regex};
use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};

use crate::error::G2pError;

/// 辞書ファイルの最大サイズ (10 MB) — Python 側の制限と一致
const MAX_DICT_SIZE: u64 = 10 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// 辞書エントリ
#[derive(Debug, Clone)]
pub struct DictEntry {
    pub pronunciation: String,
    pub priority: i32,
}

/// JSON v2.0 のエントリ表現 (デシリアライズ用)
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawEntry {
    /// v1.0 互換: 文字列のみ
    Simple(String),
    /// v2.0: pronunciation + optional priority
    Detailed(DetailedEntry),
}

#[derive(Debug, Deserialize)]
struct DetailedEntry {
    pronunciation: String,
    #[serde(default = "default_priority")]
    priority: i32,
}

fn default_priority() -> i32 {
    5
}

/// JSON 辞書ファイルのトップレベル構造
#[derive(Debug, Deserialize)]
struct DictFile {
    /// バージョン文字列 (将来の拡張用に保持)
    #[serde(default = "default_version")]
    #[allow(dead_code)]
    version: String,
    /// ファイルに書かれた順のエントリ (Python の `dict` と同じく、重複キーは
    /// 最初の位置に最後の値を残す)。
    #[serde(default, deserialize_with = "deserialize_ordered_entries")]
    entries: Vec<(String, RawEntry)>,
}

/// `entries` オブジェクトを書かれた順のまま読む。
///
/// 同じ優先度のキーは先に登録した方が残り、同じ長さのキーは先に登録した方を
/// 先に当てるため、順序を `HashMap` で失わないようにする。
fn deserialize_ordered_entries<'de, D>(deserializer: D) -> Result<Vec<(String, RawEntry)>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OrderedEntries;

    impl<'de> Visitor<'de> for OrderedEntries {
        type Value = Vec<(String, RawEntry)>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a map of dictionary entries")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut out: Vec<(String, RawEntry)> = Vec::new();
            let mut index: HashMap<String, usize> = HashMap::new();
            while let Some((word, entry)) = map.next_entry::<String, RawEntry>()? {
                match index.get(&word) {
                    Some(&i) => out[i].1 = entry,
                    None => {
                        index.insert(word.clone(), out.len());
                        out.push((word, entry));
                    }
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_map(OrderedEntries)
}

fn default_version() -> String {
    "1.0".to_string()
}

// ---------------------------------------------------------------------------
// CustomDictionary
// ---------------------------------------------------------------------------

/// カスタム辞書
///
/// 技術用語・固有名詞の読みを保持し、テキスト中の該当箇所を置換する。
///
/// - 大文字小文字混在の単語 (例: "GitHub") は case-sensitive マップに格納
/// - 全大文字/全小文字の単語は lowercase 正規化して case-insensitive マップに格納
/// - 非 ASCII 文字をどこかに含む単語は単純部分文字列マッチ
/// - ASCII のみの単語は、直前と直後が ASCII 英数字 `[A-Za-z0-9]` でないときだけ
///   マッチ (日本語・記号・`_`・文字列の端は境界)
///
/// 正本は Python `custom_dict.py`。共通 fixture
/// `tests/fixtures/dictionary/apply_cases.json` で一致を確かめている。
pub struct CustomDictionary {
    /// Case-insensitive エントリ (キーは lowercase 正規化済み)
    entries: HashMap<String, DictEntry>,
    /// Case-sensitive エントリ (混在ケースの単語)
    case_sensitive_entries: HashMap<String, DictEntry>,
    /// `entries` の登録順 (Python の `dict` の挿入順に相当)
    entries_order: HashMap<String, u64>,
    /// `case_sensitive_entries` の登録順
    case_sensitive_order: HashMap<String, u64>,
    /// 次に振る登録順の番号
    next_order: u64,
    /// コンパイル済み正規表現キャッシュ (interior mutability で &self から挿入可能)
    pattern_cache: Mutex<HashMap<String, Regex>>,
}

impl CustomDictionary {
    /// 空の辞書を作成
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            case_sensitive_entries: HashMap::new(),
            entries_order: HashMap::new(),
            case_sensitive_order: HashMap::new(),
            next_order: 0,
            pattern_cache: Mutex::new(HashMap::new()),
        }
    }

    /// JSON 辞書ファイルを読み込む (v1.0 / v2.0 対応)
    pub fn load_dictionary(&mut self, path: &Path) -> Result<(), G2pError> {
        // ファイルサイズチェック (DoS 防止)
        let metadata = std::fs::metadata(path).map_err(|_| G2pError::DictionaryLoad {
            path: path.display().to_string(),
        })?;
        if metadata.len() > MAX_DICT_SIZE {
            return Err(G2pError::DictionaryLoad {
                path: format!(
                    "{}: file too large ({} bytes, max {})",
                    path.display(),
                    metadata.len(),
                    MAX_DICT_SIZE,
                ),
            });
        }

        let content = std::fs::read_to_string(path).map_err(|_| G2pError::DictionaryLoad {
            path: path.display().to_string(),
        })?;

        let dict_file: DictFile =
            serde_json::from_str(&content).map_err(|e| G2pError::DictionaryLoad {
                path: format!("{}: {}", path.display(), e),
            })?;

        for (word, raw_entry) in dict_file.entries {
            // v2.0: コメント行スキップ
            if word.starts_with("//") {
                continue;
            }

            let entry = match raw_entry {
                RawEntry::Simple(pronunciation) => DictEntry {
                    pronunciation,
                    priority: default_priority(),
                },
                RawEntry::Detailed(d) => DictEntry {
                    pronunciation: d.pronunciation,
                    priority: d.priority,
                },
            };

            self.add_entry(&word, entry);
        }

        Ok(())
    }

    /// テキストに辞書を適用して単語を置換
    ///
    /// 1. Case-sensitive エントリを長い順に処理
    /// 2. Case-insensitive エントリを長い順に処理
    ///
    /// 長さは code point の数 (UTF-8 のバイト数ではない)。同じ長さのキーは
    /// 登録順 (Python の安定ソートと同じ)。置換は順に適用する。
    pub fn apply_to_text(&self, text: &str) -> String {
        let mut result = text.to_string();

        for (word, entry) in Self::ordered(&self.case_sensitive_entries, &self.case_sensitive_order)
        {
            result = self.replace_word(&result, word, &entry.pronunciation, true);
        }

        for (word, entry) in Self::ordered(&self.entries, &self.entries_order) {
            result = self.replace_word(&result, word, &entry.pronunciation, false);
        }

        result
    }

    /// 単語と読みを追加
    ///
    /// 既存エントリより優先度が低い場合は追加しない。
    /// パターンキャッシュはクリアされる。
    pub fn add_word(&mut self, word: &str, pronunciation: &str, priority: i32) {
        let entry = DictEntry {
            pronunciation: pronunciation.to_string(),
            priority,
        };
        self.add_entry(word, entry);
        self.pattern_cache.lock().unwrap().clear();
    }

    /// 単語の読みを取得
    ///
    /// Case-sensitive マップを先に検索し、見つからなければ case-insensitive マップを検索。
    pub fn get_pronunciation(&self, word: &str) -> Option<&str> {
        // Case-sensitive を先にチェック
        if let Some(entry) = self.case_sensitive_entries.get(word) {
            return Some(&entry.pronunciation);
        }

        // Case-insensitive (lowercase 正規化)
        let normalized = word.to_lowercase();
        self.entries
            .get(&normalized)
            .map(|e| e.pronunciation.as_str())
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// エントリを適切なマップに追加
    ///
    /// 大文字小文字を区別するキーは priority を見ずに上書きする (正本の Python と
    /// 同じ)。区別しないキーは priority が大きいときだけ置き換える。
    fn add_entry(&mut self, word: &str, entry: DictEntry) {
        let lower = word.to_lowercase();
        let upper = word.to_uppercase();

        if word != lower && word != upper {
            // 大文字小文字混在 → case-sensitive マップ
            if !self.case_sensitive_order.contains_key(word) {
                self.case_sensitive_order
                    .insert(word.to_string(), self.next_order);
                self.next_order += 1;
            }
            self.case_sensitive_entries.insert(word.to_string(), entry);
        } else {
            // 全大文字 or 全小文字 → lowercase 正規化して case-insensitive マップ
            let normalized = lower;

            if let Some(existing) = self.entries.get(&normalized)
                && entry.priority <= existing.priority
            {
                return; // 既存の方が優先度が高い (または同じ)
            }

            if !self.entries_order.contains_key(&normalized) {
                self.entries_order
                    .insert(normalized.clone(), self.next_order);
                self.next_order += 1;
            }
            self.entries.insert(normalized, entry);
        }
    }

    /// エントリを当てる順に並べる: code point の数が多い順、同じなら登録順。
    fn ordered<'a>(
        map: &'a HashMap<String, DictEntry>,
        order: &HashMap<String, u64>,
    ) -> Vec<(&'a String, &'a DictEntry)> {
        let mut items: Vec<_> = map
            .iter()
            .map(|(word, entry)| {
                let seq = order.get(word).copied().unwrap_or(u64::MAX);
                (word.chars().count(), seq, word, entry)
            })
            .collect();
        items.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(b.2)));
        items
            .into_iter()
            .map(|(_, _, word, entry)| (word, entry))
            .collect()
    }

    /// `text` の中の `word` を `pronunciation` に置換する。
    ///
    /// 非 ASCII 文字を含むキーは境界を見ずに置換する。ASCII だけのキーは、
    /// 一致の直前と直後の文字が ASCII 英数字でないときだけ置換する
    /// (Python の `(?<![a-zA-Z0-9])...(?![a-zA-Z0-9])` と同じ)。`regex` クレートには
    /// 先読み・後読みが無いため、一致の前後の文字をここで調べる。`\b` は記号で
    /// 終わるキー (`C++`) の後ろや記号で始まるキー (`.NET`) の前で境界にならず、
    /// `_` を単語文字とみなすので使わない。読みは `$` を展開せずにそのまま入れる。
    fn replace_word(
        &self,
        text: &str,
        word: &str,
        pronunciation: &str,
        case_sensitive: bool,
    ) -> String {
        let pattern = self.get_word_pattern(word, case_sensitive);

        if !word.is_ascii() {
            return pattern
                .replace_all(text, NoExpand(pronunciation))
                .into_owned();
        }

        let is_word_char = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
        let mut out = String::with_capacity(text.len());
        let mut copied = 0; // text[..copied] は out に移し済み
        let mut pos = 0; // 次に探し始める位置
        while pos <= text.len() {
            let Some(m) = pattern.find_at(text, pos) else {
                break;
            };
            let before = text[..m.start()].chars().next_back();
            let after = text[m.end()..].chars().next();
            let bounded = !is_word_char(before) && !is_word_char(after);

            if bounded {
                out.push_str(&text[copied..m.start()]);
                out.push_str(pronunciation);
                copied = m.end();
            }
            if bounded && !m.is_empty() {
                pos = m.end();
            } else {
                // 境界で弾かれた一致 (または空の一致) の次の文字から探し直す。
                // 例: "AAI" のキー "AI" は位置 1 で弾かれ、位置 2 からは一致しない。
                match text[m.start()..].chars().next() {
                    Some(c) => pos = m.start() + c.len_utf8(),
                    None => break,
                }
            }
        }
        out.push_str(&text[copied..]);
        out
    }

    /// 単語の正規表現 (キーをエスケープしただけのもの) を取得 (キャッシュ利用)
    fn get_word_pattern(&self, word: &str, case_sensitive: bool) -> Regex {
        let cache_key = format!("{}_{}", word, case_sensitive);

        let mut cache = self.pattern_cache.lock().unwrap();
        if let Some(cached) = cache.get(&cache_key) {
            return cached.clone();
        }

        let escaped = regex::escape(word);
        let pattern = if case_sensitive {
            Regex::new(&escaped)
        } else {
            Regex::new(&format!("(?i){}", escaped))
        };

        let pat = pattern.expect("failed to compile regex pattern");
        cache.insert(cache_key, pat.clone());
        pat
    }
}

impl Default for CustomDictionary {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    /// テスト用に一時 JSON ファイルを作成するヘルパー
    fn write_temp_json(content: &str) -> std::path::PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "piper_test_dict_{}_{}.json",
            std::process::id(),
            id
        ));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        f.flush().unwrap();
        path
    }

    // ----- v1.0 / v2.0 ロード -----

    #[test]
    fn test_load_v1_dictionary() {
        let json = r#"{
            "version": "1.0",
            "entries": {
                "API": "エーピーアイ",
                "CPU": "シーピーユー"
            }
        }"#;
        let f = write_temp_json(json);

        let mut dict = CustomDictionary::new();
        dict.load_dictionary(&f).unwrap();

        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ"));
        assert_eq!(dict.get_pronunciation("cpu"), Some("シーピーユー"));
    }

    #[test]
    fn test_load_v2_dictionary() {
        let json = r#"{
            "version": "2.0",
            "entries": {
                "API": {"pronunciation": "エーピーアイ", "priority": 8},
                "GPU": {"pronunciation": "ジーピーユー"}
            }
        }"#;
        let f = write_temp_json(json);

        let mut dict = CustomDictionary::new();
        dict.load_dictionary(&f).unwrap();

        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ"));
        assert_eq!(dict.get_pronunciation("gpu"), Some("ジーピーユー"));
    }

    #[test]
    fn test_v2_comment_lines_skipped() {
        let json = r#"{
            "version": "2.0",
            "entries": {
                "// this is a comment": {"pronunciation": "ignored", "priority": 1},
                "API": {"pronunciation": "エーピーアイ", "priority": 5}
            }
        }"#;
        let f = write_temp_json(json);

        let mut dict = CustomDictionary::new();
        dict.load_dictionary(&f).unwrap();

        // コメント行は登録されない
        assert_eq!(dict.get_pronunciation("// this is a comment"), None);
        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ"));
    }

    #[test]
    fn test_load_nonexistent_file() {
        let mut dict = CustomDictionary::new();
        let result = dict.load_dictionary(Path::new("/no/such/file.json"));
        assert!(result.is_err());
    }

    #[test]
    fn test_load_file_too_large() {
        // MAX_DICT_SIZE (10 MB) を超えるファイルは拒否される
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "piper_test_dict_large_{}_{}.json",
            std::process::id(),
            id,
        ));
        // 10 MB + 1 byte のダミーファイルを作成
        let size = (super::MAX_DICT_SIZE + 1) as usize;
        let data = vec![b' '; size];
        std::fs::write(&path, &data).unwrap();

        let mut dict = CustomDictionary::new();
        let result = dict.load_dictionary(&path);
        assert!(result.is_err());

        let err_msg = format!("{}", result.unwrap_err());
        assert!(
            err_msg.contains("file too large"),
            "error should mention 'file too large': {}",
            err_msg
        );

        // テスト後クリーンアップ
        let _ = std::fs::remove_file(&path);
    }

    // ----- Case sensitivity -----

    #[test]
    fn test_case_sensitivity() {
        let mut dict = CustomDictionary::new();

        // 混在ケース → case-sensitive マップ
        dict.add_word("GitHub", "ギットハブ", 5);
        // 全大文字 → case-insensitive マップ (lowercase 正規化)
        dict.add_word("API", "エーピーアイ", 5);

        // case-sensitive: 完全一致のみ
        assert_eq!(dict.get_pronunciation("GitHub"), Some("ギットハブ"));
        // "github" (全小文字) は case-sensitive マップにないので None
        // ただし case-insensitive マップにも登録されていないので None
        assert_eq!(dict.get_pronunciation("github"), None);

        // case-insensitive: どのケースでも取得可能
        assert_eq!(dict.get_pronunciation("API"), Some("エーピーアイ"));
        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ"));
        assert_eq!(dict.get_pronunciation("Api"), Some("エーピーアイ"));
    }

    // ----- Priority -----

    #[test]
    fn test_priority_ordering() {
        let mut dict = CustomDictionary::new();

        dict.add_word("API", "エーピーアイ低", 3);
        dict.add_word("API", "エーピーアイ高", 7);
        // 優先度 7 > 3 なので上書きされる
        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ高"));

        // 同じ優先度では上書きされない
        dict.add_word("API", "エーピーアイ同", 7);
        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ高"));

        // 低い優先度では上書きされない
        dict.add_word("API", "エーピーアイ低2", 2);
        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ高"));
    }

    // ----- Japanese word matching -----

    #[test]
    fn test_japanese_word_matching() {
        let mut dict = CustomDictionary::new();
        dict.add_word("東京都", "トウキョウト", 5);

        let result = dict.apply_to_text("私は東京都に住んでいます");
        assert_eq!(result, "私はトウキョウトに住んでいます");
    }

    #[test]
    fn test_japanese_substring_no_boundary() {
        let mut dict = CustomDictionary::new();
        dict.add_word("京都", "キョウト", 5);
        dict.add_word("東京都", "トウキョウト", 5);

        // 長い方が先にマッチ → 「東京都」が置換される
        let result = dict.apply_to_text("東京都と京都");
        assert_eq!(result, "トウキョウトとキョウト");
    }

    // ----- English word boundary matching -----

    #[test]
    fn test_english_word_boundary() {
        let mut dict = CustomDictionary::new();
        dict.add_word("API", "エーピーアイ", 5);

        // 単語境界あり → マッチ
        assert_eq!(dict.apply_to_text("Use API here"), "Use エーピーアイ here");

        // 英数字に隣接 → マッチしない
        assert_eq!(dict.apply_to_text("UseAPIhere"), "UseAPIhere");

        // 記号に隣接 → マッチ
        assert_eq!(dict.apply_to_text("(API)"), "(エーピーアイ)");
    }

    #[test]
    fn test_english_case_insensitive_matching() {
        let mut dict = CustomDictionary::new();
        dict.add_word("CPU", "シーピーユー", 5);

        // case-insensitive: 大文字小文字問わずマッチ
        assert_eq!(dict.apply_to_text("my cpu"), "my シーピーユー");
        assert_eq!(dict.apply_to_text("my CPU"), "my シーピーユー");
    }

    // ----- apply_to_text with mixed text -----

    #[test]
    fn test_apply_mixed_ja_en_text() {
        let mut dict = CustomDictionary::new();
        dict.add_word("GitHub", "ギットハブ", 5);
        dict.add_word("API", "エーピーアイ", 5);
        dict.add_word("東京", "トウキョウ", 5);

        let input = "東京のGitHubでAPI開発";
        let result = dict.apply_to_text(input);
        assert_eq!(result, "トウキョウのギットハブでエーピーアイ開発");
    }

    #[test]
    fn test_apply_case_sensitive_before_insensitive() {
        let mut dict = CustomDictionary::new();
        // "iOS" は混在ケース → case-sensitive
        dict.add_word("iOS", "アイオーエス", 5);
        // "android" は全小文字 → case-insensitive
        dict.add_word("android", "アンドロイド", 5);

        let result = dict.apply_to_text("iOS and Android");
        assert_eq!(result, "アイオーエス and アンドロイド");

        // "ios" (全小文字) は case-sensitive マップの "iOS" にマッチしない
        // case-insensitive マップにも無いのでそのまま
        let result2 = dict.apply_to_text("ios test");
        assert_eq!(result2, "ios test");
    }

    // ----- Longest match first -----

    #[test]
    fn test_longest_match_first() {
        let mut dict = CustomDictionary::new();
        dict.add_word("DB", "ディービー", 5);
        dict.add_word("DBMS", "ディービーエムエス", 5);

        // "DBMS" が先にマッチし、残った部分に "DB" はマッチしない
        let result = dict.apply_to_text("DBMS and DB");
        assert_eq!(result, "ディービーエムエス and ディービー");
    }

    // ----- Word boundaries without look-around (Issue #1085) -----

    #[test]
    fn test_rejected_match_retries_next_char() {
        let mut dict = CustomDictionary::new();
        dict.add_word("AI", "エーアイ", 5);

        // 位置 1 の "AI" は直前が英字で弾かれ、その後も一致しない (Python と同じ)
        assert_eq!(dict.apply_to_text("AAI"), "AAI");
        assert_eq!(dict.apply_to_text("AIAI"), "AIAI");
        assert_eq!(dict.apply_to_text("AAI AI"), "AAI エーアイ");
        assert_eq!(dict.apply_to_text("AI_AI"), "エーアイ_エーアイ");
        assert_eq!(dict.apply_to_text(""), "");
    }

    #[test]
    fn test_symbol_edged_keys() {
        let mut dict = CustomDictionary::new();
        dict.add_word("C++", "シープラスプラス", 5);
        dict.add_word(".NET", "ドットネット", 5);

        assert_eq!(
            dict.apply_to_text("C++ と .NET"),
            "シープラスプラス と ドットネット"
        );
        assert_eq!(dict.apply_to_text("C++17 ASP.NET"), "C++17 ASP.NET");
    }

    #[test]
    fn test_pronunciation_is_inserted_literally() {
        let mut dict = CustomDictionary::new();
        dict.add_word("API", "$0${1}$$", 5);
        dict.add_word("東京", "$0", 5);

        assert_eq!(dict.apply_to_text("API 東京"), "$0${1}$$ $0");
    }

    #[test]
    fn test_length_counts_code_points() {
        let mut dict = CustomDictionary::new();
        // "データ" は 3 文字 (9 バイト)、"タAPI" は 4 文字 (6 バイト)。長い "タAPI" が先。
        dict.add_word("データ", "でーた", 5);
        dict.add_word("タAPI", "たえーぴーあい", 5);

        assert_eq!(dict.apply_to_text("データAPI"), "デーたえーぴーあい");
    }

    #[test]
    fn test_equal_length_keys_apply_in_registration_order() {
        // 同じ長さのキーは登録順に当てる (Python の安定ソートと同じ)
        let mut first = CustomDictionary::new();
        first.add_word("あい", "X", 5);
        first.add_word("いう", "Y", 5);
        assert_eq!(first.apply_to_text("あいう"), "Xう");

        let mut second = CustomDictionary::new();
        second.add_word("いう", "Y", 5);
        second.add_word("あい", "X", 5);
        assert_eq!(second.apply_to_text("あいう"), "あY");
    }

    #[test]
    fn test_equal_priority_within_file_keeps_first_key() {
        // ファイルに書かれた順に読むので、同じ優先度なら先のキーが残る
        let json = r#"{
            "version": "2.0",
            "entries": {
                "api": {"pronunciation": "先", "priority": 5},
                "API": {"pronunciation": "後", "priority": 5}
            }
        }"#;
        let f = write_temp_json(json);

        let mut dict = CustomDictionary::new();
        dict.load_dictionary(&f).unwrap();
        assert_eq!(dict.get_pronunciation("api"), Some("先"));
    }

    // ----- Default constructor -----

    #[test]
    fn test_default_empty() {
        let dict = CustomDictionary::default();
        assert_eq!(dict.get_pronunciation("anything"), None);
    }

    // ----- Multiple dictionaries -----

    #[test]
    fn test_load_multiple_dictionaries() {
        let json1 = r#"{
            "version": "2.0",
            "entries": {
                "API": {"pronunciation": "エーピーアイ", "priority": 3}
            }
        }"#;
        let json2 = r#"{
            "version": "2.0",
            "entries": {
                "API": {"pronunciation": "エーピーアイ改", "priority": 8},
                "GPU": {"pronunciation": "ジーピーユー", "priority": 5}
            }
        }"#;
        let f1 = write_temp_json(json1);
        let f2 = write_temp_json(json2);

        let mut dict = CustomDictionary::new();
        dict.load_dictionary(&f1).unwrap();
        dict.load_dictionary(&f2).unwrap();

        // 2番目のファイルの方が優先度が高い → 上書き
        assert_eq!(dict.get_pronunciation("api"), Some("エーピーアイ改"));
        assert_eq!(dict.get_pronunciation("gpu"), Some("ジーピーユー"));
    }
}
