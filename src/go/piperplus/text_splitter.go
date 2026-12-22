package piperplus

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ayutaz/piper-plus/src/go/piperplus/ssml"
)

// SplitSentences splits text into individual sentences for streaming synthesis.
// It handles multiple languages: Japanese (。！？．), Chinese (。！？), and
// Western (.!?). Punctuation is kept attached to the preceding sentence.
// A run of terminators ("Wait...", "Really?!", "えっ！？") is one sentence
// boundary (Issue #1079), and the closing punctuation right after the run
// (e.g. 」 ） ”) is consumed greedily as part of the same sentence so that
// 「こんにちは。」 stays in one chunk.
//
// Mirrors Python/Rust/C++ canonical implementations — see
// docs/spec/text-splitter-contract.toml for the shared character set spec.
//
// SSML envelopes (`<speak>...</speak>`) are preserved as single units. If the
// text begins with `<speak` (after leading whitespace) and contains a matching
// `</speak>` close tag, the entire envelope is yielded as one unit and only
// any trailing text after `</speak>` is split using the normal sentence-
// splitting logic. If the `<speak>` tag is unclosed, the function falls back
// to normal splitting.
//
// A full stop between two digits ("3.14") or inside "e.g." / "i.e." does not
// end a sentence (Issue #831). A [[ phonemes ]] inline phoneme block is never
// split, even when its phonemes hold "?" or "."; an unclosed "[[" is text
// (inline_phoneme_blocks in the contract, Issue #1016).
func SplitSentences(text string) []string {
	if len(text) == 0 {
		return nil
	}

	if envelope, tail, ok := extractSpeakEnvelope(text); ok {
		var result []string
		if envelope != "" {
			result = append(result, envelope)
		}
		if tail != "" {
			result = append(result, splitSentencesPlain(tail)...)
		}
		return result
	}

	return splitSentencesPlain(text)
}

// splitSentencesPlain is the SSML-unaware sentence splitter. Invoked by
// SplitSentences after stripping any SSML envelope (or directly when no
// envelope is present). Implements the post-consume strategy defined by
// docs/spec/text-splitter-contract.toml — see the canonical Python
// implementation in src/python_run/piper_plus/text_splitter.py::split_sentences.
//
// Note: Go recognizes all 7 sentence terminators including U+FF0E (．),
// as do the other runtimes (Rust/C# since Issue #1093).
func splitSentencesPlain(text string) []string {
	if len(text) == 0 {
		return nil
	}

	var sentences []string
	var current strings.Builder

	runes := []rune(text)
	n := len(runes)
	inPhonemes := inlinePhonemeRunes(text, n)
	i := 0
	for i < n {
		r := runes[i]
		current.WriteRune(r)
		i++

		if !isSentenceTerminator(r) || !endsSentence(runes, i-1) ||
			(inPhonemes != nil && inPhonemes[i-1]) {
			continue
		}

		// The terminators right after this one belong to the same boundary,
		// so "Wait..." and "Really?!" stay whole and no chunk is made of
		// terminators alone (terminator_runs = "one-boundary", Issue #1079).
		// They need no full-stop check: a full stop right after a terminator
		// has neither a digit nor a letter before it. Whitespace ends the run.
		for i < n && isSentenceTerminator(runes[i]) &&
			(inPhonemes == nil || !inPhonemes[i]) {
			current.WriteRune(runes[i])
			i++
		}

		// Then greedily consume trailing closing punctuation (e.g. 」 ） ”)
		// so that 「こんにちは。」 stays in one chunk. Issue #346. The run is
		// taken first: "本当？」！" gives ["本当？」", "！"].
		for i < n && isClosingPunctuation(runes[i]) {
			current.WriteRune(runes[i])
			i++
		}

		if s := strings.TrimSpace(current.String()); s != "" {
			sentences = append(sentences, s)
		}
		current.Reset()

		for i < n && unicode.IsSpace(runes[i]) {
			i++
		}
	}

	if s := strings.TrimSpace(current.String()); s != "" {
		sentences = append(sentences, s)
	}

	return sentences
}

// inlinePhonemeRunes marks the runes of text (n of them, as []rune(text)
// counts them) that lie inside a complete [[ phonemes ]] block, or returns
// nil when there is none. A terminator there ("?!" is a Japanese phoneme)
// does not end a sentence, so a block is never cut in two (Issue #1087).
func inlinePhonemeRunes(text string, n int) []bool {
	spans := inlinePhonemeSpans(text)
	if spans == nil {
		return nil
	}
	mask := make([]bool, n)
	idx := 0
	for off := range text {
		for _, s := range spans {
			if off >= s[0] && off < s[1] {
				mask[idx] = true
				break
			}
		}
		idx++
	}
	return mask
}

// SplitTextChunks splits text into chunks of approximately maxChars,
// preferring to break at sentence boundaries. Single sentences that exceed
// maxChars are kept intact (not broken mid-sentence).
func SplitTextChunks(text string, maxChars int) []string {
	sentences := SplitSentences(text)
	if len(sentences) == 0 {
		return nil
	}

	var chunks []string
	var current strings.Builder

	for _, s := range sentences {
		sLen := utf8.RuneCountInString(s)
		curLen := utf8.RuneCountInString(current.String())

		if curLen == 0 {
			current.WriteString(s)
			continue
		}

		// +1 for the joining space.
		if curLen+1+sLen > maxChars {
			chunks = append(chunks, current.String())
			current.Reset()
			current.WriteString(s)
		} else {
			current.WriteRune(' ')
			current.WriteString(s)
		}
	}

	if current.Len() > 0 {
		chunks = append(chunks, current.String())
	}

	return chunks
}

// extractSpeakEnvelope detects an SSML `<speak>...</speak>` envelope at the
// start of text (after leading whitespace) and returns:
//
//   - envelope: the trimmed envelope string (`<speak ...>...</speak>`)
//   - tail:     trimmed text after `</speak>` (empty if none)
//   - ok:       true if a complete envelope was found
//
// The start is judged by ssml.IsEnvelope: after leading Unicode White_Space
// (U+3000 included), the lowercase `<speak`; the character after it is not
// looked at (`<SPEAK>` does not match, `<speaker>` does; #1080). The closing tag match is case-insensitive on the tag name (matching Python's
// `re.IGNORECASE` and Rust's `find_speak_close`). If the prefix matches but no
// `</speak>` is found, ok is false (caller falls back to normal splitting).
func extractSpeakEnvelope(text string) (envelope, tail string, ok bool) {
	if !ssml.IsEnvelope(text) {
		return "", "", false
	}
	trimmed := strings.TrimLeftFunc(text, unicode.IsSpace)
	closeOff := findSpeakClose(trimmed)
	if closeOff < 0 {
		return "", "", false
	}
	end := closeOff + len("</speak>")
	envelope = strings.TrimSpace(trimmed[:end])
	tail = strings.TrimSpace(trimmed[end:])
	return envelope, tail, true
}

// findSpeakClose returns the byte offset of the closing `</speak>` tag in
// text. The match is case-insensitive on the tag name (matching Python's
// `re.IGNORECASE` and Rust's `find_speak_close`). Returns -1 if no closing
// tag is found.
func findSpeakClose(text string) int {
	const needleLen = len("</speak>")
	if len(text) < needleLen {
		return -1
	}
	lower := []byte("</speak>")
	upper := []byte("</SPEAK>")
	for i := 0; i+needleLen <= len(text); i++ {
		match := true
		for j := 0; j < needleLen; j++ {
			b := text[i+j]
			if b != lower[j] && b != upper[j] {
				match = false
				break
			}
		}
		if match {
			return i
		}
	}
	return -1
}

// isSentenceEnd is retained for backward compatibility (was used by depth-
// tracking implementation). Equivalent to isSentenceTerminator.
//
// Deprecated: use isSentenceTerminator.
func isSentenceEnd(r rune) bool { return isSentenceTerminator(r) }

// isSentenceTerminator reports whether r is a sentence-ending terminator.
// Mirrors docs/spec/text-splitter-contract.toml (7 codepoints).
func isSentenceTerminator(r rune) bool {
	switch r {
	case '.', '!', '?': // Western
		return true
	case '。': // 。 CJK fullstop
		return true
	case '！': // ！ fullwidth exclamation
		return true
	case '？': // ？ fullwidth question
		return true
	case '．': // ．fullwidth full stop
		return true
	}
	return false
}

// nonTerminatingAbbreviations lists abbreviations whose full stops do not end
// a sentence. g2p_en reads them as words ("e.g." is "for example"), and the
// training data is phonemized without splitting, so splitting inside them
// changes the phonemes. Issue #831; mirrors [[non_terminating_abbreviations]]
// in docs/spec/text-splitter-contract.toml and Python's
// _NON_TERMINATING_ABBREVIATIONS.
var nonTerminatingAbbreviations = []string{"e.g.", "i.e."}

// endsSentence reports whether the terminator runes[i] ends a sentence.
// A full stop (U+002E or U+FF0E) does not when it sits between two digits
// ("3.14", "３．５") or is one of the full stops of a
// nonTerminatingAbbreviations entry that starts the text or follows a
// character that is not an ASCII letter or digit (Issue #831). Mirrors
// Python's _ends_sentence.
func endsSentence(runes []rune, i int) bool {
	if runes[i] != '.' && runes[i] != '．' {
		return true
	}
	n := len(runes)
	if i > 0 && i < n-1 && isSplitterDigit(runes[i-1]) && isSplitterDigit(runes[i+1]) {
		return false
	}
	for _, abbr := range nonTerminatingAbbreviations {
		abbrRunes := []rune(abbr)
		for j, ar := range abbrRunes {
			if ar != '.' {
				continue
			}
			start := i - j
			end := start + len(abbrRunes)
			if start < 0 || end > n {
				continue
			}
			if !asciiEqualFold(runes[start:end], abbrRunes) {
				continue
			}
			if start == 0 || !isASCIIAlnum(runes[start-1]) {
				return false
			}
		}
	}
	return true
}

// isSplitterDigit reports whether r is an ASCII or fullwidth (U+FF10-FF19)
// digit.
func isSplitterDigit(r rune) bool {
	return ('0' <= r && r <= '9') || ('０' <= r && r <= '９')
}

// isASCIIAlnum reports whether r is an ASCII letter or digit.
func isASCIIAlnum(r rune) bool {
	return ('0' <= r && r <= '9') || ('a' <= r && r <= 'z') || ('A' <= r && r <= 'Z')
}

// asciiEqualFold reports whether a and b are equal, ignoring ASCII case only.
func asciiEqualFold(a, b []rune) bool {
	if len(a) != len(b) {
		return false
	}
	for k := range a {
		if asciiLower(a[k]) != asciiLower(b[k]) {
			return false
		}
	}
	return true
}

func asciiLower(r rune) rune {
	if 'A' <= r && r <= 'Z' {
		return r + ('a' - 'A')
	}
	return r
}

// isClosingPunctuation reports whether r is a closing punctuation mark that
// should be consumed greedily after a sentence terminator.
// Mirrors docs/spec/text-splitter-contract.toml (14 codepoints) and matches
// Python's _CLOSING_PUNCTUATION / Rust's is_closing_punctuation.
func isClosingPunctuation(r rune) bool {
	switch r {
	case ')', ']', '}', '"', '\'':
		return true
	case '」', // 」 Right Corner Bracket
		'』', // 』 Right White Corner Bracket
		'）', // ） Fullwidth Right Parenthesis
		'］', // ］ Fullwidth Right Square Bracket
		'】', // 】 Right Black Lenticular Bracket
		'｣', // ｣ Halfwidth Right Corner Bracket
		'”', // ” Right Double Quotation Mark
		'’', // ’ Right Single Quotation Mark
		'»': // » Right-Pointing Double Angle Quotation Mark
		return true
	}
	return false
}

// isCloseBracket is retained for backward compatibility with external callers
// (e.g. existing parity helpers). Equivalent to isClosingPunctuation.
//
// Deprecated: use isClosingPunctuation, which carries the contract-aligned
// name. The two are kept in sync.
func isCloseBracket(r rune) bool {
	return isClosingPunctuation(r)
}

// isPunctuation reports whether r is counted for the punctuation density of
// CalculateDynamicChunkSize. The set is the C++ isPunctCodepoint in
// src/cpp/sentence_split.hpp (。、！？.!?,;:); there is no Python
// counterpart. Fullwidth ． (U+FF0E) and ， (U+FF0C) are not counted (#1080).
func isPunctuation(r rune) bool {
	switch r {
	case '。', '、', '！', '？',
		'.', '!', '?', ',', ';', ':':
		return true
	}
	return false
}

// CalculateDynamicChunkSize returns an appropriate chunk size based on punctuation density.
// This mirrors the C++ calculateDynamicChunkSize() in src/cpp/sentence_split.hpp,
// including its float32 density: > 0.05 gives baseChunkSize, < 0.02 gives
// baseChunkSize*3, otherwise baseChunkSize*2.
func CalculateDynamicChunkSize(text string, baseChunkSize int) int {
	if baseChunkSize <= 0 {
		baseChunkSize = 50
	}
	runes := []rune(text)
	n := len(runes)
	if n < baseChunkSize*2 {
		return n // short text, no chunking
	}
	punctCount := 0
	for _, r := range runes {
		if isPunctuation(r) {
			punctCount++
		}
	}
	density := float32(punctCount) / float32(n)
	switch {
	case density > 0.05:
		return baseChunkSize
	case density < 0.02:
		return baseChunkSize * 3
	default:
		return baseChunkSize * 2
	}
}

// SplitTextForStreaming splits text into chunks optimized for streaming synthesis.
// It uses dynamic chunk sizing based on punctuation density and groups small sentences.
func SplitTextForStreaming(text string, baseChunkSize int) []string {
	sentences := SplitSentences(text)
	if len(sentences) <= 1 {
		return sentences
	}
	chunkSize := CalculateDynamicChunkSize(text, baseChunkSize)
	var chunks []string
	var current strings.Builder
	currentLen := 0
	for _, s := range sentences {
		sLen := len([]rune(s))
		if currentLen > 0 && currentLen+sLen > chunkSize {
			chunks = append(chunks, current.String())
			current.Reset()
			currentLen = 0
		}
		current.WriteString(s)
		currentLen += sLen
	}
	if current.Len() > 0 {
		chunks = append(chunks, current.String())
	}
	return chunks
}
