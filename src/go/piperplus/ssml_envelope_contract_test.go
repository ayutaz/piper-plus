// Cross-runtime SSML envelope contract test (#1080).
//
// Loads "envelope_cases" from tests/fixtures/ssml/contract.json (generated
// from the canonical Python piper_plus_g2p.ssml.is_ssml_envelope) and runs
// every text through the production sentence splitter, SplitSentences. Each
// text is a complete <speak> envelope whose body holds two sentences
// ("A. B."): whole_unit=true means the splitter hands the whole document on
// as one unit, false means it is split like plain text.

package piperplus

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"unicode"

	"github.com/ayutaz/piper-plus/src/go/piperplus/ssml"
)

type ssmlEnvelopeCase struct {
	ID        string `json:"id"`
	Text      string `json:"text"`
	WholeUnit bool   `json:"whole_unit"`
}

func loadSSMLEnvelopeCases(t *testing.T) []ssmlEnvelopeCase {
	t.Helper()
	path := filepath.Join("..", "..", "..", "tests", "fixtures", "ssml", "contract.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read SSML contract fixture %s: %v", path, err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("decode SSML contract fixture %s: %v", path, err)
	}
	rawCases, ok := raw["envelope_cases"]
	if !ok {
		t.Fatalf("SSML contract fixture %s has no \"envelope_cases\" key", path)
	}
	var cases []ssmlEnvelopeCase
	if err := json.Unmarshal(rawCases, &cases); err != nil {
		t.Fatalf("decode envelope_cases: %v", err)
	}
	if len(cases) == 0 {
		t.Fatal("fixture \"envelope_cases\" is empty")
	}
	return cases
}

// trimWhiteSpace trims Unicode White_Space (unicode.IsSpace is that set).
func trimWhiteSpace(s string) string {
	return strings.TrimFunc(s, unicode.IsSpace)
}

func TestSSMLEnvelopeContract_SplitSentences(t *testing.T) {
	for _, tc := range loadSSMLEnvelopeCases(t) {
		tc := tc
		t.Run(tc.ID, func(t *testing.T) {
			got := SplitSentences(tc.Text)
			if tc.WholeUnit {
				if len(got) != 1 || trimWhiteSpace(got[0]) != trimWhiteSpace(tc.Text) {
					t.Fatalf("SplitSentences(%q) = %q, want the whole envelope as one unit", tc.Text, got)
				}
			} else if len(got) < 2 {
				t.Fatalf("SplitSentences(%q) = %q, want it split as plain text (2+ units)", tc.Text, got)
			}
			// SplitTextForStreaming goes through the same splitter.
			if stream := SplitTextForStreaming(tc.Text, 50); tc.WholeUnit && len(stream) != 1 {
				t.Errorf("SplitTextForStreaming(%q) = %q, want one unit", tc.Text, stream)
			}
			if ssml.IsEnvelope(tc.Text) != tc.WholeUnit {
				t.Errorf("ssml.IsEnvelope(%q) = %v, fixture whole_unit %v", tc.Text, !tc.WholeUnit, tc.WholeUnit)
			}
		})
	}
}

// The short-text strategy (Strategy C) does not use the envelope rule: it
// leaves the input alone only when ssml.IsSSML detects it ("<speak" then
// White_Space or ">"), so "<speaker>" stays plain text (#1092, #1080).
func TestSSMLEnvelopeContract_ShortTextUsesDetection(t *testing.T) {
	for _, tc := range loadSSMLEnvelopeCases(t) {
		short := strings.Replace(tc.Text, "A. B.", "A", 1)
		if !ssml.IsSSML(short) {
			continue // too long to be short text anyway
		}
		if _, pad := wrapShortTextWithBreaks(short); pad {
			t.Errorf("%s: wrapShortTextWithBreaks(%q) pads detected SSML", tc.ID, short)
		}
	}
	// "<speaker>" (9 code points) is not SSML, so it is short text and padded.
	if _, pad := wrapShortTextWithBreaks("<speaker>"); !pad {
		t.Error(`wrapShortTextWithBreaks("<speaker>") must pad: it is not SSML for Strategy C`)
	}
	if _, pad := wrapShortTextWithBreaks("<speak　>A"); pad {
		t.Error("<speak U+3000> is SSML for Strategy C and must not be padded")
	}
	// "<speak/>A" is an envelope for the splitter but not detected SSML (an
	// empty document has nothing to synthesize), so Strategy C pads it.
	if !ssml.IsEnvelope("<speak/>A") || ssml.IsSSML("<speak/>A") {
		t.Error(`"<speak/>A" must be an envelope but not detected SSML`)
	}
	if _, pad := wrapShortTextWithBreaks("<speak/>A"); !pad {
		t.Error(`wrapShortTextWithBreaks("<speak/>A") must pad: it is not detected SSML`)
	}
}

// discardSink is an AudioSink that drops the audio.
type discardSink struct{}

func (discardSink) WriteAudio([]int16, int) error { return nil }
func (discardSink) Close() error                  { return nil }

// The entries remove control characters before they look for SSML
// (docs/spec/input-sanitize-contract.toml), so envelope case
// leading_info_separator ("\x1c<speak>A. B.</speak>"), which the helper
// alone does not take as an envelope, is one SSML unit at the entries.
func TestSSMLEnvelopeContract_EntriesStripControlCharsFirst(t *testing.T) {
	var text string
	for _, tc := range loadSSMLEnvelopeCases(t) {
		if tc.ID == "leading_info_separator" {
			text = tc.Text
			if tc.WholeUnit || ssml.IsEnvelope(text) {
				t.Fatalf("leading_info_separator: helper whole_unit %v, IsEnvelope %v; want both false", tc.WholeUnit, ssml.IsEnvelope(text))
			}
		}
	}
	if text == "" {
		t.Fatal(`envelope_cases has no "leading_info_separator"`)
	}

	// Voice.Synthesize reads it as SSML: one segment, "A. B.", no tags.
	v, ph, _ := newFakeSSMLVoice(22050, 1.0)
	if _, err := v.Synthesize(context.Background(), text); err != nil {
		t.Fatalf("Synthesize(%q): %v", text, err)
	}
	if want := []string{"A. B."}; !reflect.DeepEqual(ph.texts, want) {
		t.Errorf("Synthesize(%q) phonemized %q, want %q", text, ph.texts, want)
	}

	// SynthesizeStream keeps it as one unit (one phonemizer call).
	v, ph, _ = newFakeSSMLVoice(22050, 1.0)
	if err := v.SynthesizeStream(context.Background(), text, discardSink{}); err != nil {
		t.Fatalf("SynthesizeStream(%q): %v", text, err)
	}
	if len(ph.texts) != 1 {
		t.Errorf("SynthesizeStream(%q) phonemized %d units %q, want 1", text, len(ph.texts), ph.texts)
	}
}
