//go:build openjtalk

package piperplus

import (
	"os"
	"testing"
)

// TestTextProsodyMatchesTrainingSideJapanese runs the Japanese cases of
// tests/fixtures/g2p/text_prosody_cases.json (see
// text_prosody_parity_test.go) with libopenjtalk.
func TestTextProsodyMatchesTrainingSideJapanese(t *testing.T) {
	if os.Getenv("OPENJTALK_DICTIONARY_PATH") == "" {
		// GitHub Actions sets CI=true; there the dictionary must be provided.
		if os.Getenv("CI") != "" {
			t.Fatal("OPENJTALK_DICTIONARY_PATH is not set")
		}
		t.Skip("OPENJTALK_DICTIONARY_PATH is not set")
	}
	f := loadTextProsodyFixture(t)
	var cases []textProsodyCase
	for _, c := range f.Cases {
		if c.Language == "ja" {
			cases = append(cases, c)
		}
	}
	if len(cases) == 0 {
		t.Fatal("fixture has no Japanese cases")
	}
	runTextProsodyCases(t, f, cases)
}
