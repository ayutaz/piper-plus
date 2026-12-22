// Basic SSML subset parser (W3C subset).
//
// Implementation notes:
//   * Standard library only — no pugixml / tinyxml dependency. The canonical
//     runtimes parse with their language's XML library (quick-xml /
//     ElementTree / System.Xml / encoding/xml). Pulling in an XML library
//     just for `<speak>` / `<break>` / `<prosody>` would be overkill, so we
//     hand-roll a tiny tag scanner. The grammar we accept is a strict
//     subset: tags, self-closing tags, attributes (`name="value"` or
//     `name='value'`), text content, basic XML entities. CDATA, comments,
//     processing instructions, and DOCTYPE are skipped (no DOCTYPE support
//     also means no entity-expansion DoS surface — billion-laughs is
//     impossible by construction).
//   * Tag-matching errors (unclosed / mismatched tags) trigger the same
//     graceful fallback as the canonical runtimes: strip all `<…>` and
//     return the remaining text as a single segment.
//   * The output shape (vector<SsmlSegment>) matches the contract — the
//     ssml-contract.toml fixture is the source of truth, and the
//     accompanying test_ssml.cpp asserts the constants here match.

#include "ssml.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ios>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace piper {
namespace ssml {

namespace {

// ---------------------------------------------------------------------------
// Case / whitespace helpers
// ---------------------------------------------------------------------------

inline char asciiLower(char c) {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

std::string toLowerAscii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(asciiLower(c));
    }
    return out;
}

inline bool isXmlSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// ---------------------------------------------------------------------------
// Unicode White_Space (docs/spec/ssml-contract.toml [whitespace], #1080)
//
// The 25 code points U+0009..U+000D, U+0020, U+0085, U+00A0, U+1680,
// U+2000..U+200A, U+2028, U+2029, U+202F, U+205F, U+3000, matched on the
// UTF-8 bytes. std::isspace is locale dependent and ASCII only, so it is not
// used. U+FEFF (BOM) and U+001C..U+001F are NOT whitespace.
// ---------------------------------------------------------------------------

// Byte length of the White_Space code point that starts at s[pos], or 0.
size_t whiteSpaceAt(const std::string& s, size_t pos) {
    const size_t n = s.size();
    if (pos >= n) {
        return 0;
    }
    const auto b0 = static_cast<unsigned char>(s[pos]);
    if ((b0 >= 0x09 && b0 <= 0x0D) || b0 == 0x20) {
        return 1;
    }
    if (pos + 1 >= n) {
        return 0;
    }
    const auto b1 = static_cast<unsigned char>(s[pos + 1]);
    if (b0 == 0xC2) {
        return (b1 == 0x85 || b1 == 0xA0) ? 2 : 0;  // U+0085, U+00A0
    }
    if (pos + 2 >= n) {
        return 0;
    }
    const auto b2 = static_cast<unsigned char>(s[pos + 2]);
    if (b0 == 0xE1) {
        return (b1 == 0x9A && b2 == 0x80) ? 3 : 0;  // U+1680
    }
    if (b0 == 0xE2 && b1 == 0x80) {
        // U+2000..U+200A, U+2028, U+2029, U+202F
        return ((b2 >= 0x80 && b2 <= 0x8A) || b2 == 0xA8 || b2 == 0xA9 || b2 == 0xAF) ? 3 : 0;
    }
    if (b0 == 0xE2 && b1 == 0x81) {
        return b2 == 0x9F ? 3 : 0;  // U+205F
    }
    if (b0 == 0xE3) {
        return (b1 == 0x80 && b2 == 0x80) ? 3 : 0;  // U+3000
    }
    return 0;
}

// Number of leading bytes of `s` that are White_Space code points.
size_t leadingWhiteSpaceBytes(const std::string& s) {
    size_t i = 0;
    while (size_t len = whiteSpaceAt(s, i)) {
        i += len;
    }
    return i;
}

// `s` without leading and trailing White_Space code points.
std::string trimWhiteSpace(const std::string& s) {
    const size_t a = leadingWhiteSpaceBytes(s);
    size_t b = s.size();
    while (b > a) {
        // A White_Space code point is 1, 2 or 3 bytes long; find the one that
        // ends at b (a UTF-8 sequence starts with a non-continuation byte, so at
        // most one length can match).
        size_t len = 0;
        for (size_t k = 1; k <= 3 && k <= b - a; ++k) {
            if (whiteSpaceAt(s, b - k) == k) {
                len = k;
                break;
            }
        }
        if (len == 0) {
            break;
        }
        b -= len;
    }
    return s.substr(a, b - a);
}

// Unicode code points in a UTF-8 string: every byte that is not a
// continuation byte (10xxxxxx) starts one.
size_t countCodePoints(const std::string& s) {
    size_t count = 0;
    for (char c : s) {
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

// ---------------------------------------------------------------------------
// UTF-8 and XML 1.0 character classes
// ---------------------------------------------------------------------------

// Decode the UTF-8 sequence at s[pos] into `cp`. Returns its byte length, or
// 0 for an invalid sequence (truncated, overlong, surrogate, > U+10FFFF).
size_t decodeUtf8(const std::string& s, size_t pos, uint32_t& cp) {
    const size_t n = s.size();
    const auto b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        cp = b0;
        return 1;
    }
    size_t len = 0;
    uint32_t minimum = 0;
    if ((b0 & 0xE0) == 0xC0) {
        len = 2;
        cp = b0 & 0x1F;
        minimum = 0x80;
    } else if ((b0 & 0xF0) == 0xE0) {
        len = 3;
        cp = b0 & 0x0F;
        minimum = 0x800;
    } else if ((b0 & 0xF8) == 0xF0) {
        len = 4;
        cp = b0 & 0x07;
        minimum = 0x10000;
    } else {
        return 0;
    }
    if (pos + len > n) {
        return 0;
    }
    for (size_t k = 1; k < len; ++k) {
        const auto b = static_cast<unsigned char>(s[pos + k]);
        if ((b & 0xC0) != 0x80) {
            return 0;
        }
        cp = (cp << 6) | (b & 0x3F);
    }
    if (cp < minimum || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    return len;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// XML 1.0 `Char`. Anything else (NUL, U+0001..U+0008, VT, FF, U+001C..U+001F,
// U+FFFE, U+FFFF) makes the document not well-formed, as in expat.
bool isXmlChar(uint32_t c) {
    return c == 0x9 || c == 0xA || c == 0xD || (c >= 0x20 && c <= 0xD7FF) ||
           (c >= 0xE000 && c <= 0xFFFD) || (c >= 0x10000 && c <= 0x10FFFF);
}

// XML 1.0 (5th edition) `NameStartChar` without ':' (namespaces give the
// colon its own meaning).
bool isNameStartChar(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' ||
           (c >= 0xC0 && c <= 0xD6) || (c >= 0xD8 && c <= 0xF6) || (c >= 0xF8 && c <= 0x2FF) ||
           (c >= 0x370 && c <= 0x37D) || (c >= 0x37F && c <= 0x1FFF) ||
           (c >= 0x200C && c <= 0x200D) || (c >= 0x2070 && c <= 0x218F) ||
           (c >= 0x2C00 && c <= 0x2FEF) || (c >= 0x3001 && c <= 0xD7FF) ||
           (c >= 0xF900 && c <= 0xFDCF) || (c >= 0xFDF0 && c <= 0xFFFD) ||
           (c >= 0x10000 && c <= 0xEFFFF);
}

bool isNameChar(uint32_t c) {
    return isNameStartChar(c) || c == '-' || c == '.' || (c >= '0' && c <= '9') || c == 0xB7 ||
           (c >= 0x300 && c <= 0x36F) || (c >= 0x203F && c <= 0x2040);
}

// ---------------------------------------------------------------------------
// Detection (docs/spec/ssml-contract.toml [detection]): any number of
// White_Space code points, then `<speak` followed by a White_Space code
// point or `>`. Case-sensitive, matches at the start. We avoid pulling in
// <regex> for a six-character literal.
// ---------------------------------------------------------------------------

bool detectionMatch(const std::string& text) {
    const size_t i = leadingWhiteSpaceBytes(text);
    static const char kLit[] = "<speak";
    static constexpr size_t kLitLen = sizeof(kLit) - 1;
    if (i + kLitLen >= text.size()) {
        // Need at least one char after "<speak" (White_Space or '>')
        return false;
    }
    if (std::memcmp(text.data() + i, kLit, kLitLen) != 0) {
        return false;
    }
    // After the tag name: any White_Space code point (multi-byte UTF-8
    // included, e.g. U+3000) or '>'. Not '/', so `<speak/>` is plain text.
    const size_t next = i + kLitLen;
    return text[next] == '>' || whiteSpaceAt(text, next) > 0;
}

// ---------------------------------------------------------------------------
// Graceful fallback: the regex `<[^>]*>` replaced by "" (Python's re.sub).
// A `<` with no `>` after it is NOT a match and stays in the text.
// ---------------------------------------------------------------------------

std::string stripTags(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '<') {
            const size_t gt = s.find('>', i + 1);
            if (gt != std::string::npos) {
                i = gt + 1;
                continue;
            }
            out.append(s, i, std::string::npos);
            break;
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

// ---------------------------------------------------------------------------
// XML walker.
//
// A small non-validating XML 1.0 + Namespaces parser that accepts exactly
// the documents expat (Python's xml.etree.ElementTree, the canonical
// parser) accepts for this subset, and walks them the way
// SSMLParser._walk does. Anything that is not well-formed makes run()
// return false, and the caller falls back to stripping tags. Checked:
// every character is an XML Char (invalid UTF-8 included); names and QNames
// (one colon at most, declared prefixes, no `xmlns:` element prefix, no
// empty namespace for a prefix); attributes (quoted, separated by
// whitespace, no duplicates, no `<`); references (only the five predefined
// entities and character references to an XML Char); comments (no `--`
// inside); processing instructions (target not `xml`); CDATA; no DOCTYPE
// inside the element; `]]>` not in text; matching end tags; nothing but
// whitespace, comments and PIs after the root element.
//
// ElementTree joins the character data around comments, PIs and CDATA into
// one text / tail, normalizes CR LF and CR to LF, and normalizes literal
// tab / LF / CR in attribute values to spaces. <break> content is ignored
// (_walk does not descend into it), but must still be well-formed. Element
// and attribute names are matched by their local name; a prefixed attribute
// (`p:time`) is in a namespace and is not `time`.
// ---------------------------------------------------------------------------

constexpr const char* kXmlNamespace = "http://www.w3.org/XML/1998/namespace";
constexpr const char* kXmlnsNamespace = "http://www.w3.org/2000/xmlns/";

struct Attr {
    std::string name;  // qualified name as written
    std::string value;
};

uint32_t resolveBreak(const std::vector<Attr>& attrs);

class XmlWalker {
   public:
    XmlWalker(const std::string& doc, std::vector<SsmlSegment>& out) : s_(doc), out_(out) {}

    bool run() {
        if (!allCharsValid()) {
            return false;
        }
        // The document starts with the root element (detection put `<speak`
        // at the start), so there is no prolog to read.
        if (!startsWith("<") || !startTag()) {
            return false;
        }
        while (!stack_.empty()) {
            if (pos_ >= s_.size()) {
                return false;  // unclosed element
            }
            if (s_[pos_] == '<') {
                if (!markup()) {
                    return false;
                }
            } else if (s_[pos_] == '&') {
                if (!reference(text_)) {
                    return false;
                }
            } else if (!charData()) {
                return false;
            }
        }
        return epilogue();
    }

   private:
    struct Frame {
        std::string qname;  // as written, to match the end tag
        float rate;         // <prosody rate> in effect inside the element
        bool skip;          // inside a <break>: its content is ignored
        std::vector<std::pair<std::string, std::string>> bindings;  // xmlns:p declared here
    };

    bool startsWith(const char* lit) const { return s_.compare(pos_, std::strlen(lit), lit) == 0; }

    bool allCharsValid() const {
        size_t i = 0;
        while (i < s_.size()) {
            uint32_t cp = 0;
            const size_t len = decodeUtf8(s_, i, cp);
            if (len == 0 || !isXmlChar(cp)) {
                return false;
            }
            i += len;
        }
        return true;
    }

    bool skipSpace() {
        const size_t start = pos_;
        while (pos_ < s_.size() && isXmlSpace(s_[pos_])) {
            ++pos_;
        }
        return pos_ > start;
    }

    // A run of name characters and colons; the first one must start a name.
    bool readName(std::string& name) {
        const size_t start = pos_;
        bool first = true;
        while (pos_ < s_.size()) {
            uint32_t cp = 0;
            const size_t len = decodeUtf8(s_, pos_, cp);
            const bool ok =
                first ? (isNameStartChar(cp) || cp == ':') : (isNameChar(cp) || cp == ':');
            if (len == 0 || !ok) {
                break;
            }
            pos_ += len;
            first = false;
        }
        name = s_.substr(start, pos_ - start);
        return !name.empty();
    }

    // Namespaces 1.0 QName: at most one colon, a non-empty prefix and local
    // part, and the local part starts with a NameStartChar.
    static bool splitQName(const std::string& qname, std::string& prefix, std::string& local) {
        const size_t colon = qname.find(':');
        if (colon == std::string::npos) {
            prefix.clear();
            local = qname;
            return true;
        }
        if (qname.find(':', colon + 1) != std::string::npos || colon == 0 ||
            colon + 1 == qname.size()) {
            return false;
        }
        prefix = qname.substr(0, colon);
        local = qname.substr(colon + 1);
        uint32_t cp = 0;
        return decodeUtf8(local, 0, cp) > 0 && isNameStartChar(cp);
    }

    bool prefixBound(const std::string& prefix,
                     const std::vector<std::pair<std::string, std::string>>& own) const {
        if (prefix == "xml") {
            return true;
        }
        for (const auto& b : own) {
            if (b.first == prefix) {
                return true;
            }
        }
        for (auto it = stack_.rbegin(); it != stack_.rend(); ++it) {
            for (const auto& b : it->bindings) {
                if (b.first == prefix) {
                    return true;
                }
            }
        }
        return false;
    }

    // `&...;` at pos_; appends the replacement to `dst`.
    bool reference(std::string& dst) {
        const size_t semi = s_.find(';', pos_ + 1);
        if (semi == std::string::npos) {
            return false;
        }
        const std::string body = s_.substr(pos_ + 1, semi - pos_ - 1);
        pos_ = semi + 1;
        if (!body.empty() && body[0] == '#') {
            const bool hex = body.size() > 1 && body[1] == 'x';
            const size_t start = hex ? 2 : 1;
            if (start >= body.size()) {
                return false;
            }
            uint32_t value = 0;
            for (size_t k = start; k < body.size(); ++k) {
                const char c = body[k];
                uint32_t digit = 0;
                if (c >= '0' && c <= '9') {
                    digit = static_cast<uint32_t>(c - '0');
                } else if (hex && c >= 'a' && c <= 'f') {
                    digit = static_cast<uint32_t>(c - 'a' + 10);
                } else if (hex && c >= 'A' && c <= 'F') {
                    digit = static_cast<uint32_t>(c - 'A' + 10);
                } else {
                    return false;
                }
                value = value * (hex ? 16 : 10) + digit;
                if (value > 0x10FFFF) {
                    return false;
                }
            }
            if (!isXmlChar(value)) {
                return false;
            }
            appendUtf8(dst, value);
            return true;
        }
        // No DTD: only the predefined entities exist.
        if (body == "amp") {
            dst.push_back('&');
        } else if (body == "lt") {
            dst.push_back('<');
        } else if (body == "gt") {
            dst.push_back('>');
        } else if (body == "apos") {
            dst.push_back('\'');
        } else if (body == "quot") {
            dst.push_back('"');
        } else {
            return false;  // undefined entity (or not a name at all)
        }
        return true;
    }

    // Character data up to the next '<' or '&'; CR LF and CR become LF.
    bool charData() {
        while (pos_ < s_.size() && s_[pos_] != '<' && s_[pos_] != '&') {
            if (s_[pos_] == ']' && startsWith("]]>")) {
                return false;
            }
            if (s_[pos_] == '\r') {
                text_.push_back('\n');
                ++pos_;
                if (pos_ < s_.size() && s_[pos_] == '\n') {
                    ++pos_;
                }
                continue;
            }
            text_.push_back(s_[pos_++]);
        }
        return true;
    }

    bool comment() {
        // pos_ at "<!--"; the first "--" inside must be the one of "-->".
        const size_t dashes = s_.find("--", pos_ + 4);
        if (dashes == std::string::npos || dashes + 2 >= s_.size() || s_[dashes + 2] != '>') {
            return false;
        }
        pos_ = dashes + 3;
        return true;
    }

    bool processingInstruction() {
        pos_ += 2;  // "<?"
        std::string target;
        if (!readName(target)) {
            return false;
        }
        if (toLowerAscii(target) == "xml") {
            return false;  // an XML declaration is only allowed at the very start
        }
        if (startsWith("?>")) {
            pos_ += 2;
            return true;
        }
        if (!skipSpace()) {
            return false;
        }
        const size_t end = s_.find("?>", pos_);
        if (end == std::string::npos) {
            return false;
        }
        pos_ = end + 2;
        return true;
    }

    bool markup() {
        if (startsWith("</")) {
            return endTag();
        }
        if (startsWith("<!--")) {
            return comment();
        }
        if (startsWith("<![CDATA[")) {
            const size_t end = s_.find("]]>", pos_ + 9);
            if (end == std::string::npos) {
                return false;
            }
            for (size_t k = pos_ + 9; k < end; ++k) {
                if (s_[k] == '\r') {
                    text_.push_back('\n');
                    if (k + 1 < end && s_[k + 1] == '\n') {
                        ++k;
                    }
                } else {
                    text_.push_back(s_[k]);
                }
            }
            pos_ = end + 3;
            return true;
        }
        if (startsWith("<?")) {
            return processingInstruction();
        }
        if (startsWith("<!")) {
            return false;  // DOCTYPE and other declarations inside the element
        }
        return startTag();
    }

    // Emit the pending character data (an element's text or a child's
    // tail) with the rate of the element that holds it.
    void flush() {
        if (text_.empty()) {
            return;
        }
        if (!stack_.empty() && !stack_.back().skip) {
            std::string t = trimWhiteSpace(text_);
            if (!t.empty()) {
                SsmlSegment seg;
                seg.text = std::move(t);
                seg.breakMs = 0;
                seg.rate = stack_.back().rate;
                out_.push_back(std::move(seg));
            }
        }
        text_.clear();
    }

    bool attributeValue(std::string& value) {
        if (pos_ >= s_.size() || (s_[pos_] != '"' && s_[pos_] != '\'')) {
            return false;  // unquoted
        }
        const char quote = s_[pos_++];
        while (true) {
            if (pos_ >= s_.size()) {
                return false;
            }
            const char c = s_[pos_];
            if (c == quote) {
                ++pos_;
                return true;
            }
            if (c == '<') {
                return false;
            }
            if (c == '&') {
                if (!reference(value)) {
                    return false;
                }
                continue;
            }
            if (c == '\r') {
                value.push_back(' ');
                ++pos_;
                if (pos_ < s_.size() && s_[pos_] == '\n') {
                    ++pos_;
                }
                continue;
            }
            value.push_back((c == '\n' || c == '\t') ? ' ' : c);
            ++pos_;
        }
    }

    bool startTag() {
        ++pos_;  // '<'
        std::string qname;
        if (!readName(qname)) {
            return false;  // e.g. `< break/>`, `<1x/>`
        }
        std::vector<Attr> attrs;
        bool selfClosing = false;
        while (true) {
            const bool hadSpace = skipSpace();
            if (pos_ >= s_.size()) {
                return false;
            }
            if (s_[pos_] == '>') {
                ++pos_;
                break;
            }
            if (s_[pos_] == '/') {
                if (pos_ + 1 < s_.size() && s_[pos_ + 1] == '>') {
                    pos_ += 2;
                    selfClosing = true;
                    break;
                }
                return false;  // `<break / >`
            }
            if (!hadSpace) {
                return false;  // attributes must be separated by whitespace
            }
            Attr attr;
            if (!readName(attr.name)) {
                return false;
            }
            skipSpace();
            if (pos_ >= s_.size() || s_[pos_] != '=') {
                return false;
            }
            ++pos_;
            skipSpace();
            if (!attributeValue(attr.value)) {
                return false;
            }
            for (const auto& a : attrs) {
                if (a.name == attr.name) {
                    return false;  // duplicate attribute
                }
            }
            attrs.push_back(std::move(attr));
        }

        // Namespace declarations made by this element.
        std::vector<std::pair<std::string, std::string>> bindings;
        for (const auto& a : attrs) {
            std::string prefix;
            std::string local;
            if (!splitQName(a.name, prefix, local)) {
                return false;
            }
            if (prefix != "xmlns") {
                continue;
            }
            if (local == "xmlns" || a.value.empty() || a.value == kXmlnsNamespace) {
                return false;
            }
            if ((local == "xml") != (a.value == kXmlNamespace)) {
                return false;
            }
            bindings.emplace_back(local, a.value);
        }

        std::string prefix;
        std::string local;
        if (!splitQName(qname, prefix, local) || prefix == "xmlns") {
            return false;
        }
        if (!prefix.empty() && !prefixBound(prefix, bindings)) {
            return false;  // undeclared prefix
        }
        // Attributes taking part in the walk: unprefixed ones (a prefixed
        // attribute is in a namespace and is a different name).
        std::vector<Attr> plain;
        for (const auto& a : attrs) {
            std::string aprefix;
            std::string alocal;
            splitQName(a.name, aprefix, alocal);
            if (aprefix.empty()) {
                if (a.name != "xmlns") {
                    plain.push_back(a);
                }
            } else if (aprefix != "xmlns" && !prefixBound(aprefix, bindings)) {
                return false;  // undeclared attribute prefix
            }
        }

        // The pending text belongs to the parent (its text or a tail).
        flush();
        const bool parentSkip = !stack_.empty() && stack_.back().skip;
        const float parentRate = stack_.empty() ? 1.0f : stack_.back().rate;
        Frame frame{qname, parentRate, parentSkip, std::move(bindings)};
        if (!parentSkip) {
            if (local == "break") {
                SsmlSegment seg;
                seg.breakMs = resolveBreak(plain);
                seg.rate = parentRate;
                out_.push_back(std::move(seg));
                frame.skip = true;
            } else if (local == "prosody") {
                for (const auto& a : plain) {
                    if (a.name == "rate") {
                        frame.rate = parseRate(a.value);
                    }
                }
            }
        }
        if (!selfClosing) {
            stack_.push_back(std::move(frame));
        }
        return true;
    }

    bool endTag() {
        pos_ += 2;  // "</"
        std::string qname;
        if (!readName(qname)) {
            return false;  // e.g. `</ speak>`
        }
        skipSpace();
        if (pos_ >= s_.size() || s_[pos_] != '>') {
            return false;
        }
        ++pos_;
        if (stack_.empty() || stack_.back().qname != qname) {
            return false;  // mismatched
        }
        flush();
        stack_.pop_back();
        return true;
    }

    // After the root element: only XML whitespace, comments and PIs.
    bool epilogue() {
        while (pos_ < s_.size()) {
            if (isXmlSpace(s_[pos_])) {
                ++pos_;
            } else if (startsWith("<!--")) {
                if (!comment()) {
                    return false;
                }
            } else if (startsWith("<?")) {
                if (!processingInstruction()) {
                    return false;
                }
            } else {
                return false;  // text, U+3000 or a second root element
            }
        }
        return true;
    }

    const std::string& s_;
    std::vector<SsmlSegment>& out_;
    size_t pos_ = 0;
    std::string text_;
    std::vector<Frame> stack_;
};

uint32_t resolveBreak(const std::vector<Attr>& attrs) {
    const std::string* time = nullptr;
    const std::string* strength = nullptr;
    for (const auto& a : attrs) {
        if (a.name == "time") {
            time = &a.value;
        } else if (a.name == "strength") {
            strength = &a.value;
        }
    }
    // A present `time` wins, even when empty (time="" -> 0 ms).
    if (time != nullptr) {
        return parseBreakTime(*time);
    }
    if (strength != nullptr) {
        return breakStrengthMs(*strength);
    }
    // Bare `<break/>` => medium (400 ms) per W3C spec.
    return breakStrengthMs("medium");
}

// Drop empty-text segments with zero break (no-ops) — matches the canonical
// merge() implementations.
std::vector<SsmlSegment> mergeSegments(std::vector<SsmlSegment>&& in) {
    std::vector<SsmlSegment> out;
    out.reserve(in.size());
    for (auto& s : in) {
        if (!trimWhiteSpace(s.text).empty() || s.breakMs > 0) {
            out.push_back(std::move(s));
        }
    }
    return out;
}

// Clamp a break duration in ms (binary64) to [0, kMaxBreakMs], truncating
// toward zero (docs/spec/ssml-contract.toml [break_time]): >= kMaxBreakMs
// (including +inf) -> kMaxBreakMs, <= 0 (including -inf) -> 0.
uint32_t sanitizeMs(double v) {
    if (std::isnan(v)) {
        return 0;  // not produced by the number grammar; kept for safety
    }
    if (v >= static_cast<double>(kMaxBreakMs)) {
        return kMaxBreakMs;
    }
    if (v <= 0.0) {
        return 0;
    }
    return static_cast<uint32_t>(v);
}

// Does `s` match `^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$` in full
// (docs/spec/ssml-contract.toml [number])? No exponent, no inf / nan, no
// hex, no '_', no full-width digits, no whitespace.
bool matchesNumberGrammar(const std::string& s) {
    size_t i = 0;
    const size_t n = s.size();
    if (i < n && (s[i] == '+' || s[i] == '-')) {
        ++i;
    }
    size_t intDigits = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') {
        ++i;
        ++intDigits;
    }
    size_t fracDigits = 0;
    if (i < n && s[i] == '.') {
        ++i;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            ++i;
            ++fracDigits;
        }
    }
    return i == n && (intDigits > 0 || fracDigits > 0);
}

// Parse a strict decimal number as binary64, independent of the C and C++
// global locales. std::stod / strtod use the C locale's decimal separator
// (under de_DE "1.5" reads as 1) and accept a prefix, hex, exponents and
// "inf", so the grammar is checked first and the conversion runs in a stream
// pinned to the classic locale. A grammar-valid number too long for binary64
// is +inf (-inf with a minus sign); one too small is 0.
bool tryParseDouble(const std::string& s, double& out) {
    if (!matchesNumberGrammar(s)) {
        return false;
    }
    std::istringstream in(s);
    in.imbue(std::locale::classic());
    double v = 0.0;
    in >> v;
    if (in.fail()) {
        // The grammar already matched, so this is a range error. A non-zero
        // digit before the '.' means |value| >= 1: overflow. Otherwise the
        // value is below 1: underflow.
        const bool negative = !s.empty() && s[0] == '-';
        bool overflow = false;
        for (char c : s) {
            if (c == '.') {
                break;
            }
            if (c >= '1' && c <= '9') {
                overflow = true;
                break;
            }
        }
        if (overflow) {
            v = negative ? -std::numeric_limits<double>::infinity()
                         : std::numeric_limits<double>::infinity();
        } else {
            v = negative ? -0.0 : 0.0;
        }
    } else if (in.peek() != std::char_traits<char>::eof()) {
        return false;  // cannot happen after the grammar check
    }
    out = v;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

bool isSsml(const std::string& text) { return detectionMatch(text); }

bool isSsmlEnvelope(const std::string& text) {
    const size_t i = leadingWhiteSpaceBytes(text);
    static const char kLit[] = "<speak";
    static constexpr size_t kLitLen = sizeof(kLit) - 1;
    if (i + kLitLen >= text.size()) {
        return false;  // a bare `<speak` (or less) is plain text
    }
    if (std::memcmp(text.data() + i, kLit, kLitLen) != 0) {
        return false;
    }
    const size_t next = i + kLitLen;
    return text[next] == '>' || text[next] == '/' || whiteSpaceAt(text, next) > 0;
}

void checkInputSize(const std::string& text) {
    if (!isSsml(text)) {
        return;  // plain text is not checked here
    }
    const size_t count = countCodePoints(text);
    if (count > kMaxSsmlCodePoints) {
        throw std::length_error("SSML input too large: " + std::to_string(count) +
                                " code points (max: " + std::to_string(kMaxSsmlCodePoints) + ")");
    }
}

uint32_t breakStrengthMs(const std::string& strength) {
    std::string s = toLowerAscii(trimWhiteSpace(strength));
    if (s == "none") return 0;
    if (s == "x-weak") return 100;
    if (s == "weak") return 200;
    if (s == "medium") return 400;
    if (s == "strong") return 700;
    if (s == "x-strong") return 1000;
    return 400;  // unknown -> medium
}

uint32_t parseBreakTime(const std::string& timeStr) {
    std::string s = toLowerAscii(trimWhiteSpace(timeStr));
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "ms") == 0) {
        double v;
        if (!tryParseDouble(s.substr(0, s.size() - 2), v)) {
            return 0;
        }
        return sanitizeMs(v);
    }
    if (s.size() >= 1 && s.back() == 's') {
        double v;
        if (!tryParseDouble(s.substr(0, s.size() - 1), v)) {
            return 0;
        }
        return sanitizeMs(v * 1000.0);
    }
    double v;
    if (!tryParseDouble(s, v)) {
        return 0;
    }
    return sanitizeMs(v);
}

float parseRate(const std::string& rateStr) {
    std::string s = toLowerAscii(trimWhiteSpace(rateStr));
    if (s == "x-slow") return 1.5f;
    if (s == "slow") return 1.25f;
    if (s == "medium") return 1.0f;
    if (s == "fast") return 0.8f;
    if (s == "x-fast") return 0.6f;

    double value = 0.0;
    if (!s.empty() && s.back() == '%') {
        double pct = 0.0;
        if (!tryParseDouble(s.substr(0, s.size() - 1), pct) || !(pct > 0.0)) {
            return 1.0f;
        }
        // 120% speaking rate is faster -> length_scale 100 / 120.
        value = 100.0 / pct;
    } else if (!tryParseDouble(s, value)) {
        return 1.0f;
    }
    // Non-finite or non-positive -> default; above the ceiling -> clamped
    // (docs/spec/ssml-contract.toml [prosody_rate], #1080).
    if (!std::isfinite(value) || value <= 0.0) {
        return 1.0f;
    }
    if (value > static_cast<double>(kMaxRate)) {
        return kMaxRate;
    }
    return static_cast<float>(value);
}

std::vector<SsmlSegment> parse(const std::string& ssmlText) {
    if (!isSsml(ssmlText)) {
        // Plain text — single segment, rate 1.0.
        return std::vector<SsmlSegment>{SsmlSegment{ssmlText, 0, 1.0f}};
    }

    // Throws std::length_error above kMaxSsmlCodePoints code points.
    checkInputSize(ssmlText);

    // Leading U+3000 / U+00A0 / U+0085 etc. pass detection but are not XML
    // whitespace, so they are removed before the markup is walked.
    const std::string body = ssmlText.substr(leadingWhiteSpaceBytes(ssmlText));

    std::vector<SsmlSegment> raw;
    if (!XmlWalker(body, raw).run()) {
        // Graceful fallback: strip tags, trim White_Space, return as one
        // segment (the original input when nothing is left).
        std::string stripped = trimWhiteSpace(stripTags(body));
        if (stripped.empty()) {
            return std::vector<SsmlSegment>{SsmlSegment{ssmlText, 0, 1.0f}};
        }
        return std::vector<SsmlSegment>{SsmlSegment{stripped, 0, 1.0f}};
    }

    auto merged = mergeSegments(std::move(raw));
    if (merged.empty()) {
        // Empty <speak></speak> — return one empty segment (parity contract).
        return std::vector<SsmlSegment>{SsmlSegment{"", 0, 1.0f}};
    }
    return merged;
}

}  // namespace ssml
}  // namespace piper
