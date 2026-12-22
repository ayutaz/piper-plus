package phonemize

// Language segmentation contract (Issue #1095).
//
// Reads tests/fixtures/g2p/language_segmentation_cases.json, which
// scripts/regenerate_language_segmentation_fixture.py generates from
// Python's _segment_text_multilingual. For every case a detector is built
// from the case's languages and default_latin, the text is split with
// SegmentText, and the (language, text) segments must equal the expected
// ones exactly. Every runtime runs the same cases.
//
// Cases listed under known_divergences["go"] must still differ; a listed
// case that now matches fails, so the entry is removed once the runtime is
// fixed.

import (
	"fmt"
	"strings"
	"testing"
)

const languageSegmentationRuntime = "go"

type languageSegmentationSegment struct {
	Language string `json:"language"`
	Text     string `json:"text"`
}

type languageSegmentationCase struct {
	ID           string                        `json:"id"`
	Note         string                        `json:"note"`
	Languages    []string                      `json:"languages"`
	DefaultLatin string                        `json:"default_latin"`
	Text         string                        `json:"text"`
	Expected     []languageSegmentationSegment `json:"expected"`
}

type languageSegmentationFixture struct {
	SchemaVersion    int                          `json:"schema_version"`
	KnownDivergences map[string]map[string]string `json:"known_divergences"`
	Cases            []languageSegmentationCase   `json:"cases"`
}

func formatLanguageSegments(segs []languageSegmentationSegment) string {
	parts := make([]string, len(segs))
	for i, s := range segs {
		parts[i] = fmt.Sprintf("(%s, %q)", s.Language, s.Text)
	}
	return "[" + strings.Join(parts, " ") + "]"
}

func segmentationMatches(got, want []languageSegmentationSegment) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

func TestLanguageSegmentationContract(t *testing.T) {
	var f languageSegmentationFixture
	readRepoJSON(t, "tests/fixtures/g2p/language_segmentation_cases.json", &f)
	if f.SchemaVersion != 1 {
		t.Fatalf("schema_version = %d, want 1", f.SchemaVersion)
	}
	if len(f.Cases) == 0 {
		t.Fatal("fixture has no cases")
	}

	ids := make(map[string]bool, len(f.Cases))
	for _, c := range f.Cases {
		if ids[c.ID] {
			t.Errorf("duplicate case id %q", c.ID)
		}
		ids[c.ID] = true
	}
	divergent := f.KnownDivergences[languageSegmentationRuntime]
	for id := range divergent {
		if !ids[id] {
			t.Errorf("known_divergences[%q] names unknown case id %q", languageSegmentationRuntime, id)
		}
	}

	var failures []string
	for _, c := range f.Cases {
		d := NewUnicodeLanguageDetector(c.Languages, c.DefaultLatin)
		got := make([]languageSegmentationSegment, 0)
		for _, s := range SegmentText(c.Text, d) {
			got = append(got, languageSegmentationSegment{Language: s.Language, Text: s.Text})
		}
		want := c.Expected
		if want == nil {
			want = []languageSegmentationSegment{}
		}
		matches := segmentationMatches(got, want)
		reason, listed := divergent[c.ID]
		switch {
		case listed && matches:
			failures = append(failures, fmt.Sprintf(
				"%s: listed in known_divergences[%q] (%s) but now matches; remove it from known_divergences\n  text:     %q\n  segments: %s",
				c.ID, languageSegmentationRuntime, reason, c.Text, formatLanguageSegments(got)))
		case !listed && !matches:
			failures = append(failures, fmt.Sprintf(
				"%s (%s): languages=%v default_latin=%q\n  text:     %q\n  expected: %s\n  actual:   %s",
				c.ID, c.Note, c.Languages, c.DefaultLatin, c.Text,
				formatLanguageSegments(want), formatLanguageSegments(got)))
		}
	}
	if len(failures) > 0 {
		t.Errorf("%d of %d language segmentation case(s) failed:\n%s",
			len(failures), len(f.Cases), strings.Join(failures, "\n"))
	}
}
