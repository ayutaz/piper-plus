package phonemize

import (
	"errors"
	"strings"
)

// ErrEmptyInput is returned when raw phoneme input is empty.
var ErrEmptyInput = errors.New("phonemize: empty input")

// ParseRawPhonemes splits a space-separated phoneme string into individual tokens.
//
// It only splits: it resolves no PUA token and assigns no IDs, BOS, EOS or
// PAD. The Go CLI has no --raw-phonemes; the C++ and C# CLIs frame a raw line
// by the raw_cases of tests/fixtures/phoneme_input/inline_cases.json (Issue
// #1088).
func ParseRawPhonemes(input string) ([]string, error) {
	tokens := strings.Fields(input)
	if len(tokens) == 0 {
		return nil, ErrEmptyInput
	}
	return tokens, nil
}
