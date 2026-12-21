// CjkPunctuationContractTests.swift — CJK punctuation contract (#823, #1096).
//
// Cases: tests/fixtures/g2p/cjk_punctuation_cases.json, built from
// docs/spec/cjk-punctuation-contract.toml. The Swift API exposes neither the
// detector nor the replacement, so both are checked through phonemize:
//   - a neutral character between two Latin letters is read as its `latin`
//     string, in every Latin-script language;
//   - a fullwidth Latin letter is read as the default Latin language, so
//     registering the CJK languages does not change how it is read.

import XCTest
@testable import PiperPlusG2P

final class CjkPunctuationContractTests: XCTestCase {
    private static func fixture() throws -> [String: Any] {
        try GoldenFixtures.json("tests/fixtures/g2p/cjk_punctuation_cases.json")
    }

    private static func languages(_ fixture: [String: Any], _ key: String) throws -> [Language] {
        let codes = fixture[key] as? [String] ?? []
        let languages = codes.compactMap(Language.init(rawValue:))
        XCTAssertEqual(languages.count, codes.count, "\(key) has a code Swift does not know: \(codes)")
        XCTAssertFalse(languages.isEmpty, "\(key) is empty")
        return languages
    }

    func testNeutralCharacterReadAsItsLatinString() throws {
        let fixture = try Self.fixture()
        XCTAssertEqual(fixture["schema_version"] as? Int, 1)
        let phonemizer = try Phonemizer(languages: Self.languages(fixture, "detector_languages"))
        let neutral = fixture["neutral"] as? [[String: Any]] ?? []
        XCTAssertFalse(neutral.isEmpty)
        for language in try Self.languages(fixture, "latin_languages") {
            for entry in neutral {
                let codePoint = entry["code_point"] as? String ?? "?"
                let char = try XCTUnwrap(entry["char"] as? String)
                let latin = try XCTUnwrap(entry["latin"] as? String)
                let read = try phonemizer.phonemize("a" + char + "b", language: language).tokens
                let expected = try phonemizer.phonemize("a" + latin + "b", language: language).tokens
                XCTAssertEqual(read, expected, "\(codePoint) in a \(language.rawValue) segment")
            }
        }
    }

    func testFullwidthLatinReadAsDefaultLatin() throws {
        let fixture = try Self.fixture()
        let defaultLatin = try XCTUnwrap(
            (fixture["default_latin"] as? String).flatMap(Language.init(rawValue:))
        )
        let all = try Phonemizer(languages: Self.languages(fixture, "detector_languages"))
        let latinOnly = try Phonemizer(languages: [defaultLatin])
        let letters = fixture["fullwidth_latin"] as? [[String: Any]] ?? []
        XCTAssertFalse(letters.isEmpty)
        for entry in letters {
            let codePoint = entry["code_point"] as? String ?? "?"
            let char = try XCTUnwrap(entry["char"] as? String)
            let text = "a" + char + "b"
            XCTAssertEqual(
                try all.phonemize(text, language: defaultLatin).tokens,
                try latinOnly.phonemize(text, language: defaultLatin).tokens,
                "\(codePoint) is not read as \(defaultLatin.rawValue)"
            )
        }
    }
}
