package phonemize

// The Japanese question marker (EOS) is read from the end of a sentence
// after trailing whitespace and closing punctuation are skipped, so a
// question inside brackets keeps its marker (Issue #204 / #1079).
//
// Cases: tests/fixtures/g2p/ja_question_marker_cases.json, read here directly
// like the golden parity test reads its fixtures, so one edit there re-tests
// Go too.
//
// Regression focus: "元気ですか？」" returned "$" because only whitespace was
// trimmed before the "?" suffix check.

import (
	"sort"
	"testing"
)

type questionMarkerCase struct {
	Text     string `json:"text"`
	Expected string `json:"expected"`
}

type questionMarkerCases struct {
	ClosingPunctuation []string             `json:"closing_punctuation"`
	Cases              []questionMarkerCase `json:"cases"`
}

func loadQuestionMarkerCases(t *testing.T) questionMarkerCases {
	t.Helper()
	var c questionMarkerCases
	readRepoJSON(t, "tests/fixtures/g2p/ja_question_marker_cases.json", &c)
	if len(c.Cases) == 0 {
		t.Fatal("ja_question_marker_cases.json has no cases")
	}
	return c
}

func TestGetQuestionType_FixtureCases(t *testing.T) {
	c := loadQuestionMarkerCases(t)
	failed := 0
	for _, tc := range c.Cases {
		if got := getQuestionType(tc.Text); got != tc.Expected {
			failed++
			t.Errorf("getQuestionType(%q) = %q, want %q", tc.Text, got, tc.Expected)
		}
	}
	if failed > 0 {
		t.Logf("%d of %d fixture cases failed", failed, len(c.Cases))
	}
}

// The closing set skipped before the marker is read must be the one the
// fixture lists (the text-splitter contract's closing punctuation).
func TestQuestionClosingPunctuation_MatchesFixture(t *testing.T) {
	c := loadQuestionMarkerCases(t)
	var want []string
	for _, s := range c.ClosingPunctuation {
		runes := []rune(s)
		if len(runes) != 1 {
			t.Fatalf("closing_punctuation entry %q is not one codepoint", s)
		}
		want = append(want, s)
	}
	var got []string
	for r := range questionClosingPunctuation {
		got = append(got, string(r))
	}
	sort.Strings(want)
	sort.Strings(got)
	if len(got) != len(want) {
		t.Fatalf("closing set has %d entries, fixture lists %d: got %q want %q", len(got), len(want), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("closing set = %q, fixture lists %q", got, want)
		}
	}
}
