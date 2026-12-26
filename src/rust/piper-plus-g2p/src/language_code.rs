//! Language codes a caller may name, and what each one selects.
//!
//! `docs/spec/pt-dialect-contract.toml` `[language_codes]`: `pt` / `pt-BR` /
//! `pt-br` are Brazilian Portuguese and `pt-PT` / `pt-pt` European
//! Portuguese (Issue #1399). A model's `language_id_map` has only `"pt"`, so
//! all five take that ID; the dialect only picks the phonemizer. Other
//! spellings (`PT-pt`, `pt_PT`, ...) are not in the contract and are left as
//! they are, so a `language_id_map` lookup rejects them.

use std::collections::HashMap;

use crate::phonemizer::Phonemizer;

/// The Portuguese codes of the contract, BR first.
pub const PORTUGUESE_CODES: [&str; 5] = ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"];

/// The phonemizer key of the European Portuguese phonemizer.
pub const EUROPEAN_PORTUGUESE: &str = "pt-PT";

/// The phonemizer key for `code`: `pt-BR` / `pt-br` → `pt`, `pt-pt` →
/// `pt-PT`. Every other code is returned unchanged.
pub fn phonemizer_language(code: &str) -> &str {
    match code {
        "pt-BR" | "pt-br" => "pt",
        "pt-pt" => EUROPEAN_PORTUGUESE,
        other => other,
    }
}

/// The language a caller named, if any: an empty code is no code, so the
/// caller gets auto-detection, neither an error nor a warning (Issue #1399).
pub fn specified(language: Option<&str>) -> Option<&str> {
    language.filter(|code| !code.is_empty())
}

/// The `language_id_map` key for `code`: the five Portuguese codes → `pt`.
/// Every other code is returned unchanged.
pub fn language_id_key(code: &str) -> &str {
    match code {
        "pt" | "pt-BR" | "pt-br" | "pt-PT" | "pt-pt" => "pt",
        other => other,
    }
}

/// Add the European Portuguese phonemizer next to a model's `pt`.
///
/// `languages` / `phonemizers` are what a caller builds from a model's
/// `language_id_map` for [`crate::multilingual::MultilingualPhonemizer`].
/// When `pt` is among them, `pt-PT` is added so that a `pt-PT` / `pt-pt`
/// request reaches [`crate::portuguese::EuropeanPortuguesePhonemizer`].
/// Without `pt` (or without the `portuguese` feature) nothing changes.
///
/// Choose the default Latin language before calling this: `pt-PT` is only
/// for callers that name it.
pub fn register_portuguese_dialects(
    languages: &mut Vec<String>,
    phonemizers: &mut HashMap<String, Box<dyn Phonemizer>>,
) {
    #[cfg(feature = "portuguese")]
    if languages.iter().any(|l| l == "pt") && !languages.iter().any(|l| l == EUROPEAN_PORTUGUESE) {
        languages.push(EUROPEAN_PORTUGUESE.to_string());
        phonemizers.insert(
            EUROPEAN_PORTUGUESE.to_string(),
            Box::new(crate::portuguese::EuropeanPortuguesePhonemizer::new()),
        );
    }
    #[cfg(not(feature = "portuguese"))]
    let _ = (languages, phonemizers);
}
