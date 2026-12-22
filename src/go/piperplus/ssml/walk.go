package ssml

import (
	"encoding/xml"
	"errors"
	"io"
	"regexp"
	"strconv"
	"strings"
)

// The XML layer reads a document the way the canonical Python parser
// (xml.etree.ElementTree on expat, with namespace processing) does, so that
// the same inputs are well-formed (otherwise Parse falls back to stripping
// tags) and give the same text. encoding/xml alone accepts more: undeclared
// prefixes, duplicate attributes, attributes not separated by whitespace,
// text or a second element after the root, DOCTYPE and <?xml?> inside the
// document, and character references to surrogates. walk reads raw tokens
// and checks these itself. Cases: "xml_cases" in
// tests/fixtures/ssml/contract.json (#1080).

const (
	xmlNamespaceURL   = "http://www.w3.org/XML/1998/namespace"
	xmlnsNamespaceURL = "http://www.w3.org/2000/xmlns/"
)

var errNotWellFormed = errors.New("ssml: not well-formed XML")

// reCharRef matches a numeric character reference.
var reCharRef = regexp.MustCompile(`&#(x[0-9A-Fa-f]+|[0-9]+);`)

// element is one open element of the document.
type element struct {
	raw  xml.Name          // name as written: prefix in Space
	rate float32           // prosody rate in effect inside the element
	ns   map[string]string // prefixes declared on this element
	skip bool              // inside <break>: content is ignored
}

// isXMLSpace reports whether every byte of b is XML whitespace (S).
func isXMLSpace(b []byte) bool {
	for _, c := range b {
		if c != ' ' && c != '\t' && c != '\n' && c != '\r' {
			return false
		}
	}
	return true
}

// isXMLChar reports whether r matches the XML 1.0 Char production.
func isXMLChar(r rune) bool {
	return r == 0x09 || r == 0x0A || r == 0x0D ||
		(r >= 0x20 && r <= 0xD7FF) ||
		(r >= 0xE000 && r <= 0xFFFD) ||
		(r >= 0x10000 && r <= 0x10FFFF)
}

// checkCharRefs rejects a numeric character reference to a code point that
// is not an XML Char. encoding/xml turns "&#xD800;" into U+FFFD instead.
func checkCharRefs(raw string) error {
	for _, m := range reCharRef.FindAllStringSubmatch(raw, -1) {
		digits, base := m[1], 10
		if digits[0] == 'x' {
			digits, base = digits[1:], 16
		}
		n, err := strconv.ParseUint(digits, base, 32)
		// Check the bound before the conversion: a value of 2^31 or more
		// would wrap to a negative rune.
		if err != nil || n > 0x10FFFF || !isXMLChar(rune(n)) {
			return errNotWellFormed
		}
	}
	return nil
}

// checkStartTag checks the raw text of a start tag for what encoding/xml
// does not: an attribute value must be followed by whitespace, "/" or ">".
func checkStartTag(raw string) error {
	var quote byte
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		switch {
		case quote == 0 && (c == '"' || c == '\''):
			quote = c
		case quote != 0 && c == quote:
			quote = 0
			if i+1 < len(raw) {
				switch raw[i+1] {
				case ' ', '\t', '\n', '\r', '/', '>':
				default:
					return errNotWellFormed
				}
			}
		}
	}
	return checkCharRefs(raw)
}

// resolvePrefix returns the namespace bound to prefix in the open elements
// (innermost first) and in decl, the declarations of the element being
// opened.
func resolvePrefix(prefix string, stack []element, decl map[string]string) (string, bool) {
	if prefix == "xml" {
		return xmlNamespaceURL, true
	}
	if u, ok := decl[prefix]; ok {
		return u, true
	}
	for i := len(stack) - 1; i >= 0; i-- {
		if u, ok := stack[i].ns[prefix]; ok {
			return u, true
		}
	}
	return "", false
}

// checkNamespaces applies the namespace rules of an expat parser with
// namespace processing to a raw start element and returns the prefixes it
// declares.
func checkNamespaces(t xml.StartElement, stack []element) (map[string]string, error) {
	var decl map[string]string
	seenRaw := make(map[xml.Name]bool, len(t.Attr))
	for _, a := range t.Attr {
		if seenRaw[a.Name] {
			return nil, errNotWellFormed // duplicate attribute
		}
		seenRaw[a.Name] = true
		if strings.Contains(a.Name.Local, ":") {
			return nil, errNotWellFormed
		}
		switch {
		case a.Name.Space == "xmlns":
			prefix := a.Name.Local
			if prefix == "xmlns" || a.Value == "" || a.Value == xmlnsNamespaceURL ||
				(prefix == "xml") != (a.Value == xmlNamespaceURL) {
				return nil, errNotWellFormed
			}
			if decl == nil {
				decl = make(map[string]string)
			}
			decl[prefix] = a.Value
		case a.Name.Space == "" && a.Name.Local == "xmlns":
			if a.Value == xmlNamespaceURL || a.Value == xmlnsNamespaceURL {
				return nil, errNotWellFormed
			}
		}
	}

	name := t.Name
	if strings.Contains(name.Local, ":") || name.Space == "xmlns" {
		return nil, errNotWellFormed
	}
	if name.Space != "" {
		if _, ok := resolvePrefix(name.Space, stack, decl); !ok {
			return nil, errNotWellFormed // undeclared prefix
		}
	}

	// Attributes are compared by expanded name: "a:x" and "b:x" bound to
	// the same namespace are duplicates.
	seen := make(map[xml.Name]bool, len(t.Attr))
	for _, a := range t.Attr {
		if a.Name.Space == "xmlns" || (a.Name.Space == "" && a.Name.Local == "xmlns") {
			continue
		}
		expanded := xml.Name{Local: a.Name.Local}
		if a.Name.Space != "" {
			u, ok := resolvePrefix(a.Name.Space, stack, decl)
			if !ok {
				return nil, errNotWellFormed // undeclared attribute prefix
			}
			expanded.Space = u
		}
		if seen[expanded] {
			return nil, errNotWellFormed
		}
		seen[expanded] = true
	}
	return decl, nil
}

// walk parses input (an SSML document with no leading whitespace) and
// returns its segments, or an error when it is not well-formed XML.
//
// It mirrors the Python recursive _walk: the text of an element (before its
// first child) takes the element's rate, the tail after a child takes the
// parent's rate, and the content of <break> is ignored. Text separated only
// by comments, processing instructions or CDATA sections is one text, as in
// ElementTree.
func walk(input string) ([]Segment, error) {
	d := xml.NewDecoder(strings.NewReader(input))
	d.Strict = true

	var segments []Segment
	var stack []element
	var text strings.Builder
	rootDone := false

	// flush emits the text collected since the last tag, with the rate of
	// the innermost open element.
	flush := func() {
		if len(stack) > 0 && !stack[len(stack)-1].skip {
			if s := strings.TrimFunc(text.String(), isWhiteSpace); s != "" {
				segments = append(segments, Segment{Text: s, Rate: stack[len(stack)-1].rate})
			}
		}
		text.Reset()
	}

	for {
		start := d.InputOffset()
		tok, err := d.RawToken()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		raw := input[start:d.InputOffset()]

		switch t := tok.(type) {
		case xml.StartElement:
			if rootDone {
				return nil, errNotWellFormed // second root element
			}
			if err := checkStartTag(raw); err != nil {
				return nil, err
			}
			decl, err := checkNamespaces(t, stack)
			if err != nil {
				return nil, err
			}
			flush()

			parentRate := float32(1.0)
			parentSkip := false
			if len(stack) > 0 {
				parentRate = stack[len(stack)-1].rate
				parentSkip = stack[len(stack)-1].skip
			}
			el := element{raw: t.Name, rate: parentRate, ns: decl, skip: parentSkip}
			if !parentSkip {
				switch t.Name.Local {
				case "break":
					segments = append(segments, Segment{BreakMs: resolveBreak(t.Attr), Rate: parentRate})
					el.skip = true
				case "prosody":
					if rateAttr, ok := lookupAttr(t.Attr, "rate"); ok {
						el.rate = parseRate(rateAttr)
					}
				}
			}
			stack = append(stack, el)

		case xml.EndElement:
			if len(stack) == 0 || stack[len(stack)-1].raw != t.Name {
				return nil, errNotWellFormed // mismatched end tag
			}
			flush()
			stack = stack[:len(stack)-1]
			if len(stack) == 0 {
				rootDone = true
			}

		case xml.CharData:
			if len(stack) == 0 {
				// Only XML whitespace may follow the root element.
				if !isXMLSpace(t) {
					return nil, errNotWellFormed
				}
				continue
			}
			if !strings.HasPrefix(raw, "<![CDATA[") {
				if err := checkCharRefs(raw); err != nil {
					return nil, err
				}
			}
			text.Write(t)

		case xml.ProcInst:
			if strings.EqualFold(t.Target, "xml") {
				return nil, errNotWellFormed // XML declaration not at the start
			}

		case xml.Directive:
			return nil, errNotWellFormed // DOCTYPE etc. inside the document

		case xml.Comment:
			// Ignored; the text around it is one text.
		}
	}

	if !rootDone || len(stack) != 0 {
		return nil, errNotWellFormed // unclosed element
	}
	return segments, nil
}
