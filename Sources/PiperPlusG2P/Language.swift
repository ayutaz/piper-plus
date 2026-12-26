// Language.swift — supported G2P languages.
//
// The raw values match the language codes used by the underlying Rust
// piper-plus-g2p crate (and its C FFI). Adding a new case here only
// matters if the Rust side gains a new language; otherwise the new code
// would never be registered by piper_plus_g2p_create.

import Foundation

public enum Language: String, CaseIterable, Sendable {
    case japanese = "ja"
    case english = "en"
    case chinese = "zh"
    case korean = "ko"
    case spanish = "es"
    case french = "fr"
    /// Brazilian Portuguese (`pt`, the default dialect).
    case portuguese = "pt"
    /// European Portuguese (`pt-PT`): the Brazilian rules plus the European
    /// post-processing of docs/spec/pt-dialect-contract.toml.
    case europeanPortuguese = "pt-PT"
    case swedish = "sv"

    /// The language of a code from docs/spec/pt-dialect-contract.toml
    /// [language_codes] or a case's own code (Issue #1399).
    ///
    /// `pt` / `pt-BR` / `pt-br` give ``portuguese`` and `pt-PT` / `pt-pt`
    /// ``europeanPortuguese``; every other case takes its `rawValue` only.
    /// Other spellings (`PT-pt`, `pt_PT`, `pt-AO`, `""`, ...) give `nil`,
    /// as the C FFI rejects them.
    ///
    /// `init(rawValue:)` keeps one code per case (`rawValue` round-trips,
    /// and ``Phonemizer/availableLanguages`` reads the FFI's codes with
    /// it); this initializer is the entry for a code a user typed.
    public init?(code: String) {
        switch code {
        case "pt-BR", "pt-br": self = .portuguese
        case "pt-pt": self = .europeanPortuguese
        default: self.init(rawValue: code)
        }
    }
}
