// PtDialectParityTests.swift — Portuguese BR / EU dialect parity.
//
// Contract: docs/spec/pt-dialect-contract.toml (the Swift G2P row of [[consumers]]).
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
}
