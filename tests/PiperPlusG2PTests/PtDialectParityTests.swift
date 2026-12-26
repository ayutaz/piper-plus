// PtDialectParityTests.swift — Portuguese BR / EU dialect parity.
//
// Contract: docs/spec/pt-dialect-contract.toml (the Swift G2P row of
// [[consumers]], [language_codes]).
// Cases: tests/fixtures/g2p/pt_dialect_parity.json, the tokens the canonical
// Python PortuguesePhonemizer gives for each word under BR and EU, read from
// the source tree like the golden fixtures. Every runtime has the same test.
// The fixture spells the affricates tʃ / dʒ in IPA; the Rust G2P under this
// wrapper returns them as one PUA codepoint, so the expected tokens go
// through PUAMap first.

import XCTest
@testable import PiperPlusG2P

final class PtDialectParityTests: XCTestCase {
    private struct Example {
        let phenomenon: String
        let word: String
        let br: [String]
        let eu: [String]
    }

    private func examples() throws -> [Example] {
        let fixture = try GoldenFixtures.json("tests/fixtures/g2p/pt_dialect_parity.json")
        let cases = try XCTUnwrap(fixture["test_cases"] as? [[String: Any]])
        var out: [Example] = []
        for c in cases {
            let phenomenon = try XCTUnwrap(c["phenomenon"] as? String)
            for ex in try XCTUnwrap(c["examples"] as? [[String: Any]]) {
                out.append(Example(
                    phenomenon: phenomenon,
                    word: try XCTUnwrap(ex["word"] as? String),
                    br: try XCTUnwrap(ex["br"] as? [String]),
                    eu: try XCTUnwrap(ex["eu"] as? [String])
                ))
            }
        }
        return out
    }

    /// The fixture's IPA token as the Rust G2P returns it.
    private func expected(_ tokens: [String]) -> [String] {
        tokens.map { token in
            token.unicodeScalars.count > 1 ? PUAMap.tokenToPua(token).map(String.init) ?? token : token
        }
    }

    private func check(_ language: Language, _ pick: (Example) -> [String]) throws {
        let phonemizer = try Phonemizer(languages: [language])
        let all = try examples()
        XCTAssertFalse(all.isEmpty)
        for ex in all {
            XCTAssertEqual(
                try phonemizer.phonemize(ex.word, language: language).tokens,
                expected(pick(ex)),
                "\(language.rawValue) \(ex.phenomenon) / \(ex.word)"
            )
        }
    }

    func testBrazilianMatchesFixture() throws {
        try check(.portuguese) { $0.br }
    }

    func testEuropeanMatchesFixture() throws {
        try check(.europeanPortuguese) { $0.eu }
    }

    /// Both dialects on one handle: the language argument picks the rules.
    func testDefaultPhonemizerReadsBothDialects() throws {
        let phonemizer = try Phonemizer()
        let ex = try XCTUnwrap(try examples().first { $0.word == "altitude" })
        XCTAssertEqual(try phonemizer.phonemize(ex.word, language: .portuguese).tokens, expected(ex.br))
        XCTAssertEqual(try phonemizer.phonemize(ex.word, language: .europeanPortuguese).tokens, expected(ex.eu))
    }

    /// All five codes of [language_codes] (Issue #1399), through the C API
    /// the wrapper calls: `pt` / `pt-BR` / `pt-br` read Brazilian and
    /// `pt-PT` / `pt-pt` European Portuguese, on the default handle and on
    /// a handle created with the code itself. `Language` has a case for
    /// `pt` and `pt-PT` only (`Language(code:)` maps the other three to
    /// them, tested below), so this test passes the five strings as they are.
    func testEveryContractCodeReadsItsDialectThroughTheCApi() throws {
        let codes: [(code: String, european: Bool)] = [
            ("pt", false), ("pt-BR", false), ("pt-br", false), ("pt-PT", true), ("pt-pt", true),
        ]
        let all = try examples()
        XCTAssertFalse(all.isEmpty)
        for (code, european) in codes {
            for created in [nil, code] as [String?] {
                let raw: OpaquePointer? = created.map { c in c.withCString { piper_plus_g2p_create($0) } }
                    ?? piper_plus_g2p_create(nil)
                let handle = try XCTUnwrap(raw, "create(\(created ?? "default"))")
                defer { piper_plus_g2p_free(handle) }
                for ex in all {
                    let result = ex.word.withCString { text in
                        code.withCString { lang in piper_plus_g2p_phonemize(handle, text, lang) }
                    }
                    let json = try XCTUnwrap(result, "\(code) \(ex.word) returned NULL")
                    defer { piper_plus_g2p_free_string(json) }
                    let decoded = try JSONDecoder().decode(
                        PhonemizeResult.self, from: Data(String(cString: json).utf8)
                    )
                    XCTAssertEqual(
                        decoded.tokens,
                        expected(european ? ex.eu : ex.br),
                        "create(\(created ?? "default")) \(code) \(ex.phenomenon) / \(ex.word)"
                    )
                    XCTAssertEqual(decoded.language, code)
                }
            }
        }
    }

    /// The five [language_codes] codes through the Swift entry (Issue
    /// #1399): `Language(code:)` takes each one, and the `Language` it
    /// gives reads the fixture's BR / EU side through `Phonemizer`, on a
    /// handle registered with that language and on the default handle.
    func testEveryContractCodeReadsItsDialectThroughLanguage() throws {
        let codes: [(code: String, language: Language, european: Bool)] = [
            ("pt", .portuguese, false),
            ("pt-BR", .portuguese, false),
            ("pt-br", .portuguese, false),
            ("pt-PT", .europeanPortuguese, true),
            ("pt-pt", .europeanPortuguese, true),
        ]
        let all = try examples()
        XCTAssertFalse(all.isEmpty)
        let shared = try Phonemizer()
        for (code, want, european) in codes {
            let language = try XCTUnwrap(Language(code: code), code)
            XCTAssertEqual(language, want, code)
            let own = try Phonemizer(languages: [language])
            for (name, phonemizer) in [("own", own), ("default", shared)] {
                for ex in all {
                    XCTAssertEqual(
                        try phonemizer.phonemize(ex.word, language: language).tokens,
                        expected(european ? ex.eu : ex.br),
                        "\(name) \(code) \(ex.phenomenon) / \(ex.word)"
                    )
                }
            }
        }
    }

    /// `Language(code:)` takes every case's own code, and nothing outside
    /// the contract: no other case or separator of a Portuguese code, no
    /// other region. `rawValue` stays the one code per case.
    func testLanguageCodeTakesOnlyContractSpellings() {
        for language in Language.allCases {
            XCTAssertEqual(Language(code: language.rawValue), language, language.rawValue)
        }
        for code in ["PT-pt", "PT-PT", "Pt-pt", "pt-Pt", "PT-br", "pt-bR", "PT", "pt_PT", "pt_BR",
                     "pt-AO", "pt-", " pt", "pt-PT ", "", "portuguese", "JA", "en-US"] {
            XCTAssertNil(Language(code: code), code)
        }
        XCTAssertEqual(Language.portuguese.rawValue, "pt")
        XCTAssertEqual(Language.europeanPortuguese.rawValue, "pt-PT")
        XCTAssertNil(Language(rawValue: "pt-BR"), "rawValue keeps one code per case")
    }

    /// Spellings outside the contract are not Portuguese.
    func testSpellingsOutsideTheContractAreRejected() throws {
        let handle = try XCTUnwrap(piper_plus_g2p_create(nil))
        defer { piper_plus_g2p_free(handle) }
        for code in ["PT-pt", "pt_PT", "PT"] {
            let result = "altitude".withCString { text in
                code.withCString { lang in piper_plus_g2p_phonemize(handle, text, lang) }
            }
            XCTAssertNil(result, code)
            if let result { piper_plus_g2p_free_string(result) }
        }
    }
}
