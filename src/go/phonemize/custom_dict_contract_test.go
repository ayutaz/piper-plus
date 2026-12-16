package phonemize

// Custom-dictionary apply contract (Issue #1085).
//
// Reads tests/fixtures/dictionary/apply_cases.json, which
// scripts/regenerate_custom_dict_fixture.py builds from the Python
// CustomDictionary (src/python/g2p/piper_plus_g2p/custom_dict.py). Each case
// writes its dictionaries to files, loads them in order with
// LoadTextDictJSONFiles, and checks ApplyToText against the expected text.
// Cases that use a format Go does not read (TSV) are skipped.

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

const customDictApplyFixture = "tests/fixtures/dictionary/apply_cases.json"

type customDictFixture struct {
	FormatSupport map[string][]string `json:"format_support"`
	Cases         []struct {
		ID           string `json:"id"`
		Dictionaries []struct {
			Format  string          `json:"format"`
			Content json.RawMessage `json:"content"`
		} `json:"dictionaries"`
		Inputs []struct {
			Text     string `json:"text"`
			Expected string `json:"expected"`
		} `json:"inputs"`
	} `json:"cases"`
}

func TestCustomDictApplyContract(t *testing.T) {
	var f customDictFixture
	readRepoJSON(t, customDictApplyFixture, &f)
	if len(f.Cases) == 0 {
		t.Fatalf("%s has no cases", customDictApplyFixture)
	}

	goFormats := map[string]bool{}
	for format, runtimes := range f.FormatSupport {
		for _, r := range runtimes {
			if r == "go" {
				goFormats[format] = true
			}
		}
	}
	if !goFormats["json"] {
		t.Fatalf("format_support does not list go for json: %v", f.FormatSupport)
	}

	checked := 0
	for _, c := range f.Cases {
		supported := true
		for _, d := range c.Dictionaries {
			if !goFormats[d.Format] {
				supported = false
			}
		}
		if !supported {
			continue
		}

		dir := t.TempDir()
		paths := make([]string, 0, len(c.Dictionaries))
		for i, d := range c.Dictionaries {
			p := filepath.Join(dir, fmt.Sprintf("dict%d.json", i))
			if err := os.WriteFile(p, d.Content, 0o600); err != nil {
				t.Fatalf("case %s: write %s: %v", c.ID, p, err)
			}
			paths = append(paths, p)
		}
		td, err := LoadTextDictJSONFiles(paths)
		if err != nil {
			t.Errorf("case %s: LoadTextDictJSONFiles: %v", c.ID, err)
			continue
		}
		for _, in := range c.Inputs {
			if got := td.ApplyToText(in.Text); got != in.Expected {
				t.Errorf("case %s: ApplyToText(%q) = %q, want %q",
					c.ID, in.Text, got, in.Expected)
			}
			checked++
		}
	}
	if checked == 0 {
		t.Fatal("no fixture input was checked")
	}
}
