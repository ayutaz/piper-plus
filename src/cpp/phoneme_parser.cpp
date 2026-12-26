#include "phoneme_parser.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <sstream>
#include <unordered_map>

#include "inline_phoneme_assembly.hpp"

namespace piper {

// Multi-codepoint phoneme token -> PUA codepoint, for every language.
// Same table as src/python/g2p/piper_plus_g2p/data/pua.json (all entries, in
// its order). scripts/check_pua_consistency.py compares the two, so edit
// pua.json first and then this table (docs/spec/pua-contract.toml).
// Tokens are unique across languages, so one table serves every phoneme type.
static const std::unordered_map<std::string, char32_t> kPuaTokenTable = {
    // ja
    {"a:", 0xE000},        // Long vowel a
    {"i:", 0xE001},        // Long vowel i
    {"u:", 0xE002},        // Long vowel u
    {"e:", 0xE003},        // Long vowel e
    {"o:", 0xE004},        // Long vowel o
    {"cl", 0xE005},        // Geminate consonant (sokuon)
    {"ky", 0xE006},        // Palatalized velar stop k
    {"kw", 0xE007},        // Labialized velar stop k
    {"gy", 0xE008},        // Palatalized voiced velar stop g
    {"gw", 0xE009},        // Labialized voiced velar stop g
    {"ty", 0xE00A},        // Palatalized alveolar stop t
    {"dy", 0xE00B},        // Palatalized voiced alveolar stop d
    {"py", 0xE00C},        // Palatalized bilabial stop p
    {"by", 0xE00D},        // Palatalized voiced bilabial stop b
    {"ch", 0xE00E},        // Voiceless postalveolar affricate
    {"ts", 0xE00F},        // Voiceless alveolar affricate
    {"sh", 0xE010},        // Voiceless postalveolar fricative
    {"zy", 0xE011},        // Palatalized voiced alveolar fricative
    {"hy", 0xE012},        // Palatalized glottal fricative
    {"ny", 0xE013},        // Palatalized alveolar nasal
    {"my", 0xE014},        // Palatalized bilabial nasal
    {"ry", 0xE015},        // Palatalized alveolar lateral
    {"?!", 0xE016},        // Emphatic question marker
    {"?.", 0xE017},        // Neutral/rhetorical question marker
    {"?~", 0xE018},        // Tag question marker
    {"N_m", 0xE019},       // Moraic nasal before bilabial
    {"N_n", 0xE01A},       // Moraic nasal before alveolar
    {"N_ng", 0xE01B},      // Moraic nasal before velar
    {"N_uvular", 0xE01C},  // Moraic nasal uvular (word-final/pre-vocalic)
    // shared
    {"rr", 0xE01D},       // Alveolar trill (Spanish rr)
    {"y_vowel", 0xE01E},  // Close front rounded vowel [y]
    // zh
    {"p\u02B0", 0xE020},        // pʰ  Aspirated bilabial stop
    {"t\u02B0", 0xE021},        // tʰ  Aspirated alveolar stop
    {"k\u02B0", 0xE022},        // kʰ  Aspirated velar stop
    {"t\u0255", 0xE023},        // tɕ  Alveolo-palatal affricate
    {"t\u0255\u02B0", 0xE024},  // tɕʰ  Aspirated alveolo-palatal affricate
    {"t\u0282", 0xE025},        // tʂ  Retroflex affricate
    {"t\u0282\u02B0", 0xE026},  // tʂʰ  Aspirated retroflex affricate
    {"ts\u02B0", 0xE027},       // tsʰ  Aspirated alveolar affricate
    {"a\u026A", 0xE028},        // aɪ  Diphthong ai
    {"e\u026A", 0xE029},        // eɪ  Diphthong ei
    {"a\u028A", 0xE02A},        // aʊ  Diphthong ao
    {"o\u028A", 0xE02B},        // oʊ  Diphthong ou
    {"an", 0xE02C},             // Nasal final an
    {"\u0259n", 0xE02D},        // ən  Nasal final en
    {"a\u014B", 0xE02E},        // aŋ  Nasal final ang
    {"\u0259\u014B", 0xE02F},   // əŋ  Nasal final eng
    {"u\u014B", 0xE030},        // uŋ  Nasal final ong
    {"ia", 0xE031},             // Compound final ia
    {"i\u025B", 0xE032},        // iɛ  Compound final ie
    {"iou", 0xE033},            // Compound final iou
    {"ia\u028A", 0xE034},       // iaʊ  Compound final iao
    {"i\u025Bn", 0xE035},       // iɛn  Compound final ian
    {"in", 0xE036},             // Compound final in
    {"ia\u014B", 0xE037},       // iaŋ  Compound final iang
    {"i\u014B", 0xE038},        // iŋ  Compound final ing
    {"iu\u014B", 0xE039},       // iuŋ  Compound final iong
    {"ua", 0xE03A},             // Compound final ua
    {"uo", 0xE03B},             // Compound final uo
    {"ua\u026A", 0xE03C},       // uaɪ  Compound final uai
    {"ue\u026A", 0xE03D},       // ueɪ  Compound final uei
    {"uan", 0xE03E},            // Compound final uan
    {"u\u0259n", 0xE03F},       // uən  Compound final uen
    {"ua\u014B", 0xE040},       // uaŋ  Compound final uang
    {"u\u0259\u014B", 0xE041},  // uəŋ  Compound final ueng
    {"y\u025B", 0xE042},        // yɛ  Compound final ye
    {"y\u025Bn", 0xE043},       // yɛn  Compound final yuan
    {"yn", 0xE044},             // Compound final yn
    {"\u027B\u0329", 0xE045},   // ɻ̩  Syllabic retroflex approximant
    {"tone1", 0xE046},          // Tone 1 (high level)
    {"tone2", 0xE047},          // Tone 2 (rising)
    {"tone3", 0xE048},          // Tone 3 (dipping)
    {"tone4", 0xE049},          // Tone 4 (falling)
    {"tone5", 0xE04A},          // Tone 5 (neutral)
    // ko
    {"p\u0348", 0xE04B},        // p͈  Tense bilabial stop
    {"t\u0348", 0xE04C},        // t͈  Tense alveolar stop
    {"k\u0348", 0xE04D},        // k͈  Tense velar stop
    {"s\u0348", 0xE04E},        // s͈  Tense sibilant fricative
    {"t\u0348\u0255", 0xE04F},  // t͈ɕ  Tense alveolo-palatal affricate
    {"k\u031A", 0xE050},        // k̚  Unreleased velar stop
    {"t\u031A", 0xE051},        // t̚  Unreleased alveolar stop
    {"p\u031A", 0xE052},        // p̚  Unreleased bilabial stop
    // es
    {"t\u0283", 0xE054},  // tʃ  Voiceless postalveolar affricate
    {"d\u0292", 0xE055},  // dʒ  Voiced postalveolar affricate
    // fr
    {"\u025B\u0303", 0xE056},  // ɛ̃  Nasal open-mid front unrounded vowel
    {"\u0251\u0303", 0xE057},  // ɑ̃  Nasal open back unrounded vowel
    {"\u0254\u0303", 0xE058},  // ɔ̃  Nasal open-mid back rounded vowel
    // sv
    {"i\u02D0", 0xE059},       // iː  close front unrounded long
    {"y\u02D0", 0xE05A},       // yː  close front rounded long
    {"e\u02D0", 0xE05B},       // eː  close-mid front unrounded long
    {"\u025B\u02D0", 0xE05C},  // ɛː  open-mid front unrounded long
    {"\u00F8\u02D0", 0xE05D},  // øː  close-mid front rounded long
    {"\u0251\u02D0", 0xE05E},  // ɑː  open back unrounded long
    {"o\u02D0", 0xE05F},       // oː  close-mid back rounded long
    {"u\u02D0", 0xE060},       // uː  close back rounded long
    {"\u0289\u02D0", 0xE061},  // ʉː  close central rounded long
    // en
    {"\u0254\u026A", 0xE062},  // ɔɪ  Diphthong ɔɪ (English OY)
    // fr
    {"\u0153\u0303", 0xE063},  // œ̃  Nasal open-mid front rounded vowel œ̃
    // pt
    {"\u0250\u0303", 0xE064},  // ɐ̃  Nasal near-open central vowel ɐ̃
};

std::vector<TextOrPhonemes> parsePhonemeNotation(const std::string& input) {
    std::vector<TextOrPhonemes> result;
    std::regex phonemeRegex(R"(\[\[\s*([^\]]*)\s*\]\])");

    size_t lastPos = 0;
    auto begin = std::sregex_iterator(input.begin(), input.end(), phonemeRegex);
    auto end = std::sregex_iterator();

    for (std::sregex_iterator i = begin; i != end; ++i) {
        std::smatch match = *i;

        // Add text before the phoneme notation
        if (static_cast<size_t>(match.position()) > lastPos) {
            TextOrPhonemes textSegment;
            textSegment.isPhonemes = false;
            textSegment.text = input.substr(lastPos, match.position() - lastPos);
            result.push_back(textSegment);
        }

        // Add the phonemes
        TextOrPhonemes phonemeSegment;
        phonemeSegment.isPhonemes = true;
        std::string phonemeStr = match[1].str();
        // Trim trailing whitespace
        phonemeStr.erase(phonemeStr.find_last_not_of(" \t\n\r") + 1);
        phonemeSegment.text = phonemeStr; // Store trimmed phoneme string
        // Phonemes will be parsed later based on the phoneme type
        result.push_back(phonemeSegment);

        lastPos = match.position() + match.length();
    }

    // Add any remaining text
    if (lastPos < input.length()) {
        TextOrPhonemes textSegment;
        textSegment.isPhonemes = false;
        textSegment.text = input.substr(lastPos);
        result.push_back(textSegment);
    }

    return result;
}

// Decode a UTF-8 token into codepoints. Malformed bytes are skipped.
static std::vector<char32_t> decodeUtf8Codepoints(const std::string& token) {
    std::vector<char32_t> codepoints;
    const char* str = token.c_str();
    size_t len = token.length();
    size_t i = 0;

    while (i < len) {
        char32_t codepoint = 0;
        unsigned char c = str[i];

        if ((c & 0x80) == 0) {
            // ASCII character
            codepoint = c;
            i++;
        } else if ((c & 0xE0) == 0xC0) {
            // 2-byte UTF-8
            if (i + 1 < len) {
                codepoint = ((c & 0x1F) << 6) | (str[i + 1] & 0x3F);
                i += 2;
            } else {
                i++;
            }
        } else if ((c & 0xF0) == 0xE0) {
            // 3-byte UTF-8
            if (i + 2 < len) {
                codepoint = ((c & 0x0F) << 12) | ((str[i + 1] & 0x3F) << 6) | (str[i + 2] & 0x3F);
                i += 3;
            } else {
                i++;
            }
        } else if ((c & 0xF8) == 0xF0) {
            // 4-byte UTF-8
            if (i + 3 < len) {
                codepoint = ((c & 0x07) << 18) | ((str[i + 1] & 0x3F) << 12) |
                            ((str[i + 2] & 0x3F) << 6) | (str[i + 3] & 0x3F);
                i += 4;
            } else {
                i++;
            }
        } else {
            // Invalid UTF-8, skip
            i++;
            continue;
        }

        if (codepoint > 0) {
            codepoints.push_back(codepoint);
        }
    }
    return codepoints;
}

std::vector<Phoneme> phonemeTokenToPhonemes(const std::string& token, const PhonemeIdMap* idMap) {
    std::vector<Phoneme> phonemes;
    if (token.empty()) {
        return phonemes;
    }

    // 1. Pause markers
    if (token == "pau" || token == "_") {
        phonemes.push_back(static_cast<Phoneme>('_'));
        return phonemes;
    }

    // 2. Multi-codepoint tokens in pua.json ("ch", "N_m", "a:", "ɔɪ", "tʃ", ...),
    //    when the model has that PUA symbol (or no model map is given)
    const auto codepoints = decodeUtf8Codepoints(token);
    auto it = kPuaTokenTable.find(token);
    if (it != kPuaTokenTable.end()) {
        if (idMap == nullptr || idMap->count(it->second) > 0) {
            phonemes.push_back(it->second);
            return phonemes;
        }
        // pua.json matches tokens in any language ("iː" is the Swedish
        // U+E059); a model without that symbol gets the characters.
        spdlog::warn(
            "Phoneme '{}' (U+{:04X}) is not in the model's phoneme_id_map; "
            "reading it as {} separate symbols",
            token, static_cast<uint32_t>(it->second), codepoints.size());
    } else if (codepoints.size() > 1) {
        // 4. Not in the table: keep every codepoint rather than drop input.
        spdlog::warn(
            "Phoneme '{}' is not a known multi-character phoneme; "
            "reading it as {} separate symbols",
            token, codepoints.size());
    }

    // 3. A single codepoint (ASCII, IPA, a space, or a PUA codepoint written
    //    directly)
    phonemes.insert(phonemes.end(), codepoints.begin(), codepoints.end());
    return phonemes;
}

std::vector<Phoneme> parsePhonemeString(const std::string& phonemeStr,
                                        PhonemeTypeInt /*phonemeType*/, const PhonemeIdMap* idMap) {
    // One rule for every phoneme type (Issue #1011). The PUA table holds every
    // language's tokens and no token is shared between languages, as in C#
    // (RawPhonemeParser), which skips a token the model lacks where this
    // splits it (#1014).
    std::vector<Phoneme> phonemes;
    std::istringstream iss(phonemeStr);
    std::string token;

    // Split by whitespace; each token by phonemeTokenToPhonemes.
    while (iss >> token) {
        const auto symbols = phonemeTokenToPhonemes(token, idMap);
        phonemes.insert(phonemes.end(), symbols.begin(), symbols.end());
    }

    spdlog::debug("Parsed {} phonemes from string: {}", phonemes.size(), phonemeStr);
    return phonemes;
}

std::vector<Phoneme> parseRawPhonemeLine(const std::string& line, PhonemeTypeInt phonemeType,
                                         const PhonemeIdMap* idMap) {
    // Exactly what "[[ line ]]" gives (rules.raw): the assembler with one
    // phoneme segment and no text.
    struct NoRow {};
    TextOrPhonemes segment;
    segment.isPhonemes = true;
    segment.text = line;
    const auto utterance = assembleInlineUtterance<NoRow>(
        {segment}, phonemeType, idMap,
        [](const std::string&) { return std::vector<G2PSentence<NoRow>>{}; });
    return utterance.phonemes;
}

bool isBlankRawPhonemeLine(const std::string& line) {
    for (char32_t cp : decodeUtf8Codepoints(line)) {
        // Unicode White_Space, as C# string.IsNullOrWhiteSpace and Python
        // str.strip() read it.
        const bool space = (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
                           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
                           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
        if (!space) {
            return false;
        }
    }
    return true;
}

std::vector<Phoneme> parseInlinePhonemeBlock(const std::string& phonemes,
                                             PhonemeTypeInt phonemeType,
                                             const PhonemeIdMap* idMap) {
    std::vector<Phoneme> symbols = parsePhonemeString(phonemes, phonemeType, idMap);
    if (idMap == nullptr || idMap->empty()) {
        return symbols;
    }
    std::vector<Phoneme> known;
    known.reserve(symbols.size());
    for (Phoneme p : symbols) {
        if (idMap->count(p) > 0) {
            known.push_back(p);
        } else {
            spdlog::warn("Inline phoneme U+{:04X} is not in the model's phoneme_id_map (skipped)",
                         static_cast<uint32_t>(p));
        }
    }
    return known;
}

} // namespace piper
