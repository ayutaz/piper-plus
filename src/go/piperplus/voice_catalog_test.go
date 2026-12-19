package piperplus

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestFindVoice_ExactKey(t *testing.T) {
	e, ok := FindVoice("ja_JP-tsukuyomi-chan-medium")
	if !ok {
		t.Fatal("expected to find voice")
	}
	if e.Key != "ja_JP-tsukuyomi-chan-medium" {
		t.Errorf("unexpected key: %s", e.Key)
	}
}

func TestFindVoice_Alias(t *testing.T) {
	e, ok := FindVoice("tsukuyomi-chan")
	if !ok {
		t.Fatal("expected to find voice by alias")
	}
	if e.Key != "ja_JP-tsukuyomi-chan-medium" {
		t.Errorf("unexpected key: %s", e.Key)
	}
}

func TestFindVoice_NotFound(t *testing.T) {
	_, ok := FindVoice("nonexistent")
	if ok {
		t.Error("expected not found")
	}
}

func TestListVoices_All(t *testing.T) {
	voices := ListVoices("")
	if len(voices) < 2 {
		t.Errorf("expected at least 2 voices, got %d", len(voices))
	}
}

func TestListVoices_Filter(t *testing.T) {
	voices := ListVoices("ja")
	for _, v := range voices {
		if v.LanguageFamily != "ja" && !strings.HasPrefix(v.LanguageCode, "ja") {
			t.Errorf("unexpected language: %s", v.LanguageCode)
		}
	}
}

func TestVoiceCatalogEntry_OnnxFileName(t *testing.T) {
	e, _ := FindVoice("tsukuyomi-chan")
	name := e.OnnxFileName()
	if name != "tsukuyomi-chan-6lang-fp16.onnx" {
		t.Errorf("unexpected onnx name: %s", name)
	}
}

func TestPublicBasePinnedPair(t *testing.T) {
	for _, alias := range []string{"base", "zero-shot-base-zs-v1", "ayousanz/piper-plus-base"} {
		entry, ok := FindVoice(alias)
		if !ok {
			t.Fatalf("missing alias %s", alias)
		}
		if entry.Revision != "3620ed788667cb76f08bd6cf2db8152c1f4c8bd1" || entry.Quality != "experimental" || entry.NumSpeakers != 571 {
			t.Fatalf("wrong base metadata: %+v", entry)
		}
		if len(entry.Files) != 2 || entry.Files[0].RelativePath != "releases/zs-v1/base.onnx" || entry.Files[1].RelativePath != "releases/zs-v1/base.onnx.json" {
			t.Fatalf("wrong TTS pair: %+v", entry.Files)
		}
	}
}

// TestVoiceCatalog_NoticeMatchesCanonical compares the notice and notice_files
// of every embedded entry with test/model_resolution_vectors.json, the
// canonical source (docs/reference/model-resolution.md section 9).
func TestVoiceCatalog_NoticeMatchesCanonical(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", "..", "test", "model_resolution_vectors.json"))
	if err != nil {
		t.Skipf("canonical vectors not available: %v", err)
	}
	var vectors struct {
		VoiceCatalog map[string]json.RawMessage `json:"voice_catalog"`
	}
	if err := json.Unmarshal(data, &vectors); err != nil {
		t.Fatalf("parse vectors: %v", err)
	}
	for _, e := range embeddedCatalog {
		raw, ok := vectors.VoiceCatalog[e.Key]
		if !ok {
			continue
		}
		var canon struct {
			Notice      []string `json:"notice"`
			NoticeFiles []string `json:"notice_files"`
		}
		if err := json.Unmarshal(raw, &canon); err != nil {
			t.Fatalf("parse %s: %v", e.Key, err)
		}
		if !reflect.DeepEqual(e.Notice, canon.Notice) {
			t.Errorf("%s: notice = %q, want %q", e.Key, e.Notice, canon.Notice)
		}
		if !reflect.DeepEqual(e.NoticeFiles, canon.NoticeFiles) {
			t.Errorf("%s: notice_files = %q, want %q", e.Key, e.NoticeFiles, canon.NoticeFiles)
		}
	}
}

// TestFindVoice_EveryCanonicalName resolves every key and alias of
// test/model_resolution_vectors.json, so a name missing here fails.
func TestFindVoice_EveryCanonicalName(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", "..", "test", "model_resolution_vectors.json"))
	if err != nil {
		t.Fatalf("read canonical vectors: %v", err)
	}
	var vectors struct {
		VoiceCatalog map[string]json.RawMessage `json:"voice_catalog"`
	}
	if err := json.Unmarshal(data, &vectors); err != nil {
		t.Fatalf("parse vectors: %v", err)
	}
	for key, raw := range vectors.VoiceCatalog {
		if strings.HasPrefix(key, "_") {
			continue
		}
		var canon struct {
			RepoID   string   `json:"repo_id"`
			OnnxFile string   `json:"onnx_file"`
			Revision string   `json:"revision"`
			Aliases  []string `json:"aliases"`
		}
		if err := json.Unmarshal(raw, &canon); err != nil {
			t.Fatalf("parse %s: %v", key, err)
		}
		for _, name := range append([]string{key}, canon.Aliases...) {
			entry, ok := FindVoice(name)
			if !ok {
				t.Errorf("FindVoice(%q) not found, want %s", name, key)
				continue
			}
			if entry.Key != key || entry.RepoID != canon.RepoID || entry.Revision != canon.Revision {
				t.Errorf("FindVoice(%q) = %s %s@%q, want %s %s@%q",
					name, entry.Key, entry.RepoID, entry.Revision, key, canon.RepoID, canon.Revision)
			}
			if entry.OnnxFileName() != filepath.Base(canon.OnnxFile) {
				t.Errorf("FindVoice(%q) onnx = %q, want %q", name, entry.OnnxFileName(), canon.OnnxFile)
			}
		}
	}
}

// TestFindVoice_TopLevelAliases resolves every short name of the top-level
// `aliases` map of test/model_resolution_vectors.json to its repo, files and
// revision (#1083), so a short name that drifts from the canonical fails.
func TestFindVoice_TopLevelAliases(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", "..", "test", "model_resolution_vectors.json"))
	if err != nil {
		t.Fatalf("read canonical vectors: %v", err)
	}
	var vectors struct {
		Aliases map[string]struct {
			RepoID     string `json:"repo_id"`
			OnnxFile   string `json:"onnx_file"`
			ConfigFile string `json:"config_file"`
			Revision   string `json:"revision"`
		} `json:"aliases"`
	}
	if err := json.Unmarshal(data, &vectors); err != nil {
		t.Fatalf("parse vectors: %v", err)
	}
	if len(vectors.Aliases) == 0 {
		t.Fatal("vectors define no top-level aliases")
	}
	for name, want := range vectors.Aliases {
		entry, ok := FindVoice(name)
		if !ok {
			t.Errorf("FindVoice(%q) not found", name)
			continue
		}
		if entry.RepoID != want.RepoID || entry.Revision != want.Revision {
			t.Errorf("FindVoice(%q) = %s@%q, want %s@%q",
				name, entry.RepoID, entry.Revision, want.RepoID, want.Revision)
		}
		files := map[string]bool{}
		for _, f := range entry.Files {
			files[f.RelativePath] = true
		}
		if !files[want.OnnxFile] || !files[want.ConfigFile] {
			t.Errorf("FindVoice(%q) files = %v, want %s and %s",
				name, entry.Files, want.OnnxFile, want.ConfigFile)
		}
	}
}
