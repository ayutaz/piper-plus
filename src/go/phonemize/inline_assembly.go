package phonemize

import (
	"log/slog"
	"strings"
	"unicode/utf8"
)

// InlinePhonemeSpans returns the byte ranges [start, end) of the complete
// [[ phonemes ]] blocks in text, or nil when there are none. A sentence
// splitter uses it to keep a block in one piece.
func InlinePhonemeSpans(text string) [][2]int {
	matches := inlinePhonemeRe.FindAllStringIndex(text, -1)
	if len(matches) == 0 {
		return nil
	}
	spans := make([][2]int, len(matches))
	for i, m := range matches {
		spans[i] = [2]int{m[0], m[1]}
	}
	return spans
}

// RawPhonemesToIDs converts the space-separated phonemes of a [[ ]] block
// (or of raw phoneme input) to phoneme IDs, with no BOS / EOS / PAD added.
//
// Per token, in order (tests/fixtures/phoneme_input/inline_cases.json,
// C# RawPhonemeParser):
//  1. a key of phonemeIDMap is used as is;
//  2. "pau" (OpenJTalk's pause) is "_";
//  3. a multi-character token of the fixed PUA table (pua.json) is its PUA
//     character, when phonemeIDMap has it;
//  4. a single codepoint missing from phonemeIDMap is skipped with a warning;
//  5. any other token is split into codepoints, each looked up on its own; a
//     missing one is skipped with a warning.
//
// Unlike [RegisterToken], no dynamic PUA codepoint is ever allocated.
func RawPhonemesToIDs(phonemes string, phonemeIDMap map[string][]int64) []int64 {
	var ids []int64
	for _, tok := range strings.Split(phonemes, " ") {
		if tok == "" {
			continue
		}
		if v, ok := phonemeIDMap[tok]; ok {
			ids = append(ids, v...)
			continue
		}
		if tok == "pau" {
			if v, ok := phonemeIDMap["_"]; ok {
				ids = append(ids, v...)
				continue
			}
		}
		pua, isPUA := fixedPUA[tok]
		if isPUA {
			if v, ok := phonemeIDMap[string(pua)]; ok {
				ids = append(ids, v...)
				continue
			}
		}
		if utf8.RuneCountInString(tok) == 1 {
			slog.Warn("inline phonemes: unknown phoneme, skipping", "token", tok)
			continue
		}
		if isPUA {
			slog.Warn("inline phonemes: phoneme is not in the model's phoneme_id_map; reading it as separate symbols",
				"token", tok, "pua", string(pua))
		} else {
			slog.Warn("inline phonemes: not a known multi-character phoneme; reading it as separate symbols",
				"token", tok)
		}
		for _, r := range tok {
			if v, ok := phonemeIDMap[string(r)]; ok {
				ids = append(ids, v...)
			} else {
				slog.Warn("inline phonemes: unknown symbol, skipping", "symbol", string(r), "token", tok)
			}
		}
	}
	return ids
}

// InlineLayout is how [AssembleInlinePhonemeIDs] frames the joined phonemes.
type InlineLayout int

const (
	// InlineLayoutPadded is the [PostProcessIDs] layout of multilingual and
	// other non-OpenJTalk models: BOS, PAD, (id, PAD)..., EOS, where an id
	// that is PAD gets no extra PAD.
	InlineLayoutPadded InlineLayout = iota
	// InlineLayoutOpenJTalk is the training layout of single-language
	// OpenJTalk models: BOS, id..., EOS with no PAD (Issue #1068).
	InlineLayoutOpenJTalk
)

// inlineEOSTokens are the sentence ends a Japanese G2P or a [[ ]] block can
// end an OpenJTalk utterance with.
var inlineEOSTokens = []string{
	"$", "?", "?!", "?.", "?~",
	string(rune(0xE016)), string(rune(0xE017)), string(rune(0xE018)),
}

// eosMapKey is the phoneme_id_map key of an EOS token ("?!" is U+E016).
func eosMapKey(tok string) string {
	if r, ok := fixedPUA[tok]; ok {
		return string(r)
	}
	return tok
}

// AssembleInlinePhonemeIDs joins the segments of [ParseInlinePhonemes] into
// the phoneme IDs of one utterance (Issue #1087, C# InlinePhonemeAssembler,
// rules in tests/fixtures/phoneme_input/inline_cases.json).
//
// Text segments go through phonemizeText (a whitespace-only one adds
// nothing) and keep the G2P's prosody; [[ ]] segments go through
// [RawPhonemesToIDs] and have nil prosody. The joined phonemes are framed
// once, in layout. The EOS is the one the last text segment ends with when
// the utterance ends with text, otherwise "$"; a question EOS of an earlier
// text segment is dropped. In [InlineLayoutOpenJTalk] a [[ ]] segment that
// ends with an EOS id ("$", "?", or the "?!" "?." "?~" PUA symbols) and ends
// the utterance ends it with that id, and a leading BOS id of a [[ ]]
// segment is dropped (the frame adds one).
//
// The returned prosody has one entry per returned ID.
func AssembleInlinePhonemeIDs(
	segments []TextSegment,
	phonemizeText func(text string) (*PhonemizeResult, error),
	phonemeIDMap map[string][]int64,
	layout InlineLayout,
) ([]int64, []*ProsodyInfo, error) {
	openjtalk := layout == InlineLayoutOpenJTalk
	bosIDs := phonemeIDMap["^"]

	eosIDSet := make(map[int64]bool)
	eosTokenSet := make(map[string]bool, len(inlineEOSTokens))
	for _, tok := range inlineEOSTokens {
		eosTokenSet[tok] = true
		if v := phonemeIDMap[tok]; len(v) == 1 {
			eosIDSet[v[0]] = true
		}
	}

	var ids []int64
	var prosody []*ProsodyInfo
	eosToken := "$"
	var userEOS []int64 // an OpenJTalk [[ ]] segment's own EOS id

	for _, seg := range segments {
		if !seg.IsPhoneme {
			if strings.TrimSpace(seg.Text) == "" {
				continue
			}
			result, err := phonemizeText(seg.Text)
			if err != nil {
				return nil, nil, err
			}
			tokens, tokProsody := result.Tokens, result.Prosody
			if len(tokProsody) != len(tokens) {
				tokProsody = nil
			}
			// Drop the G2P's own sentence frame: "^" and its EOS token
			// (Japanese), or "^" / "$" (other languages, where "?" is an
			// ordinary phoneme).
			if len(tokens) > 0 && tokens[0] == "^" {
				tokens = tokens[1:]
				if tokProsody != nil {
					tokProsody = tokProsody[1:]
				}
			}
			if n := len(tokens); n > 0 && (tokens[n-1] == "$" || (openjtalk && eosTokenSet[tokens[n-1]])) {
				tokens = tokens[:n-1]
				if tokProsody != nil {
					tokProsody = tokProsody[:n-1]
				}
			}
			for i, tok := range tokens {
				v, ok := phonemeIDMap[RegisterToken(tok)]
				if !ok {
					slog.Warn("unknown phoneme token, skipping", "token", tok)
					continue
				}
				var p *ProsodyInfo
				if tokProsody != nil {
					p = tokProsody[i]
				}
				for _, id := range v {
					ids = append(ids, id)
					prosody = append(prosody, p)
				}
			}
			eosToken = result.EOSToken
			if eosToken == "" {
				eosToken = "$"
			}
			userEOS = nil
			continue
		}

		raw := RawPhonemesToIDs(seg.Phonemes, phonemeIDMap)
		eosToken = "$"
		userEOS = nil
		if openjtalk {
			if len(raw) > 0 && len(bosIDs) == 1 && raw[0] == bosIDs[0] {
				raw = raw[1:]
			}
			if n := len(raw); n > 0 && eosIDSet[raw[n-1]] {
				userEOS = []int64{raw[n-1]}
				raw = raw[:n-1]
			}
		}
		for _, id := range raw {
			ids = append(ids, id)
			prosody = append(prosody, nil)
		}
	}

	if !openjtalk {
		// The EOS token as the G2P reports it, as in the plain-text path:
		// "?!" is not a map key, so PostProcessIDs ends with "$" as the
		// training data does (Python runtime phonemes_to_ids).
		outIDs, outProsody := PostProcessIDs(ids, prosody, phonemeIDMap, eosToken)
		return outIDs, outProsody, nil
	}

	eosIDs := userEOS
	if eosIDs == nil {
		eosIDs = phonemeIDMap[eosMapKey(eosToken)]
		if len(eosIDs) == 0 {
			eosIDs = phonemeIDMap["$"]
		}
	}
	outIDs := make([]int64, 0, len(bosIDs)+len(ids)+len(eosIDs))
	outProsody := make([]*ProsodyInfo, 0, cap(outIDs))
	for _, id := range bosIDs {
		outIDs = append(outIDs, id)
		outProsody = append(outProsody, nil)
	}
	outIDs = append(outIDs, ids...)
	outProsody = append(outProsody, prosody...)
	for _, id := range eosIDs {
		outIDs = append(outIDs, id)
		outProsody = append(outProsody, nil)
	}
	return outIDs, outProsody, nil
}
