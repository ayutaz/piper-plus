package piperplus

// Reads tests/fixtures/speaker_embedding/cases.json (Issue #1422), shared
// with the other runtimes, and checks how LoadSpeakerEmbeddingFile reads each
// .npy file: the float32 values it gives, or that it is an error whose
// message names the reason.

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	ort "github.com/yalue/onnxruntime_go"
)

type speakerEmbeddingCase struct {
	File   string    `json:"file"`
	Note   string    `json:"note"`
	Error  string    `json:"error"`
	Values []float64 `json:"values"`
}

type speakerEmbeddingCases struct {
	SchemaVersion int                    `json:"schema_version"`
	Cases         []speakerEmbeddingCase `json:"cases"`
}

// findSpeakerEmbeddingFixtureDir walks up from the package directory to the
// repo root and returns tests/fixtures/speaker_embedding.
func findSpeakerEmbeddingFixtureDir(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("os.Getwd: %v", err)
	}
	dir := wd
	for i := 0; i < 6; i++ {
		candidate := filepath.Join(dir, "tests", "fixtures", "speaker_embedding")
		if _, err := os.Stat(filepath.Join(candidate, "cases.json")); err == nil {
			return candidate
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	t.Fatalf("could not locate tests/fixtures/speaker_embedding starting from %s", wd)
	return ""
}

func TestLoadSpeakerEmbeddingFile_SharedFixture(t *testing.T) {
	dir := findSpeakerEmbeddingFixtureDir(t)
	raw, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		t.Fatalf("read cases.json: %v", err)
	}
	var doc speakerEmbeddingCases
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse cases.json: %v", err)
	}
	if doc.SchemaVersion != 1 {
		t.Fatalf("schema_version = %d, want 1", doc.SchemaVersion)
	}
	if len(doc.Cases) == 0 {
		t.Fatal("cases.json has no cases")
	}

	for _, tc := range doc.Cases {
		t.Run(tc.File, func(t *testing.T) {
			got, err := LoadSpeakerEmbeddingFile(filepath.Join(dir, tc.File))
			if tc.Error != "" {
				if err == nil {
					t.Fatalf("%s (%s): want error containing %q, got values %v", tc.File, tc.Note, tc.Error, got)
				}
				if !strings.Contains(err.Error(), tc.Error) {
					t.Fatalf("%s (%s): error %q does not contain %q", tc.File, tc.Note, err.Error(), tc.Error)
				}
				return
			}
			if err != nil {
				t.Fatalf("%s (%s): unexpected error: %v", tc.File, tc.Note, err)
			}
			if len(got) != len(tc.Values) {
				t.Fatalf("%s (%s): got %d values %v, want %d %v", tc.File, tc.Note, len(got), got, len(tc.Values), tc.Values)
			}
			for i, want := range tc.Values {
				if math.Float32bits(got[i]) != math.Float32bits(float32(want)) {
					t.Errorf("%s (%s): value[%d] = %v, want %v", tc.File, tc.Note, i, got[i], float32(want))
				}
			}
		})
	}
}

// TestLoadSpeakerEmbeddingFile_RawFloat32 pins that a file without the .npy
// magic is still read as raw little-endian float32.
func TestLoadSpeakerEmbeddingFile_RawFloat32(t *testing.T) {
	want := []float32{0.5, -1.25, 2.0}
	buf := make([]byte, 4*len(want))
	for i, v := range want {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	path := filepath.Join(t.TempDir(), "emb.bin")
	if err := os.WriteFile(path, buf, 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := LoadSpeakerEmbeddingFile(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("value[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

// npyFile builds an .npy file (format 1.0) with the given header dict text
// and data, padded as numpy pads it.
func npyFile(header string, data []byte) []byte {
	h := header + " "
	for (10+len(h)+1)%64 != 0 {
		h += " "
	}
	h += "\n"
	out := []byte{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0}
	binary.LittleEndian.PutUint16(out[8:10], uint16(len(h)))
	out = append(out, h...)
	return append(out, data...)
}

// TestLoadSpeakerEmbeddingFile_MalformedHeader pins that a header missing a
// key, or with one that cannot be read, is an error.
func TestLoadSpeakerEmbeddingFile_MalformedHeader(t *testing.T) {
	data := make([]byte, 8)
	cases := map[string]string{
		"no descr":         "{'fortran_order': False, 'shape': (2,), }",
		"no fortran_order": "{'descr': '<f4', 'shape': (2,), }",
		"no shape":         "{'descr': '<f4', 'fortran_order': False, }",
		"bad shape":        "{'descr': '<f4', 'fortran_order': False, 'shape': (two,), }",
		"bad fortran":      "{'descr': '<f4', 'fortran_order': Maybe, 'shape': (2,), }",
		"not a dict":       "'descr'",
	}
	for name, header := range cases {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "emb.npy")
			if err := os.WriteFile(path, npyFile(header, data), 0o600); err != nil {
				t.Fatal(err)
			}
			if got, err := LoadSpeakerEmbeddingFile(path); err == nil {
				t.Fatalf("header %q: want error, got %v", header, got)
			}
		})
	}
}

func TestFitSpeakerEmbedding(t *testing.T) {
	t.Run("shorter is padded with zeros", func(t *testing.T) {
		got := FitSpeakerEmbedding([]float32{1, 2, 3}, 5)
		want := []float32{1, 2, 3, 0, 0}
		if len(got) != len(want) {
			t.Fatalf("got %v, want %v", got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("got %v, want %v", got, want)
			}
		}
	})
	t.Run("longer is truncated", func(t *testing.T) {
		got := FitSpeakerEmbedding([]float32{1, 2, 3, 4, 5, 6}, 4)
		want := []float32{1, 2, 3, 4}
		if len(got) != len(want) {
			t.Fatalf("got %v, want %v", got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("got %v, want %v", got, want)
			}
		}
	})
	t.Run("exact length is unchanged", func(t *testing.T) {
		in := []float32{1, 2, 3}
		got := FitSpeakerEmbedding(in, 3)
		if len(got) != 3 || got[0] != 1 || got[1] != 2 || got[2] != 3 {
			t.Fatalf("got %v, want %v", got, in)
		}
	})
	t.Run("input is not modified", func(t *testing.T) {
		in := []float32{1, 2, 3}
		got := FitSpeakerEmbedding(in, 2)
		got[0] = 9
		if in[0] != 1 {
			t.Fatalf("FitSpeakerEmbedding changed its input: %v", in)
		}
	})
	if ZeroShotSpeakerEmbeddingDim != 192 {
		t.Fatalf("ZeroShotSpeakerEmbeddingDim = %d, want 192", ZeroShotSpeakerEmbeddingDim)
	}
}

// An embedding given to the library is used as read: one whose count is not
// the width resolved when the voice is loaded is wrong-dim, never padded or
// truncated to it (#1082, docs/spec/inference-input-contract.toml). Only the
// CLI fits a --speaker-embedding file to a zero-shot model's width.
func TestSpeakerEmbeddingOfAnotherWidthIsWrongDim(t *testing.T) {
	// A non-nil session that is never run: the check comes before inference.
	// The graph has a float32 "output", so the audio output check (which
	// comes first) passes.
	e := &OnnxEngine{
		session:             &ort.DynamicAdvancedSession{},
		capabilities:        ModelCapabilities{HasSpeakerEmbedding: true},
		speakerEmbeddingDim: 192,
		hasAudioOutput:      true,
		audioDtype:          ort.TensorElementDataTypeFloat,
	}
	for _, n := range []int{4, 191, 193, 256} {
		req := &SynthesisRequest{
			PhonemeIDs:       []int64{1, 2, 3},
			NoiseScale:       DefaultNoiseScale,
			LengthScale:      DefaultLengthScale,
			NoiseW:           DefaultNoiseW,
			SpeakerEmbedding: make([]float32, n),
		}
		_, err := e.Synthesize(context.Background(), req)
		var serr *SpeakerEmbeddingError
		if err == nil || !errors.As(err, &serr) || serr.Code != SpeakerEmbeddingErrWrongDim ||
			!strings.Contains(err.Error(), "piper-plus: speaker_embedding: wrong-dim") {
			t.Fatalf("%d values on a 192-wide model: error = %v, want wrong-dim", n, err)
		}
	}
}

func TestIsZeroShotInputs(t *testing.T) {
	cases := []struct {
		name string
		caps ModelCapabilities
		mask bool
		want bool
	}{
		{"speaker_embedding without mask", ModelCapabilities{HasSpeakerEmbedding: true}, false, true},
		{"speaker_embedding with mask", ModelCapabilities{HasSpeakerEmbedding: true, HasSpeakerID: true}, true, false},
		{"no speaker_embedding", ModelCapabilities{HasSpeakerID: true}, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := &OnnxEngine{capabilities: tc.caps, hasSpeakerEmbeddingMask: tc.mask}
			if got := e.IsZeroShot(); got != tc.want {
				t.Fatalf("IsZeroShot() = %v, want %v", got, tc.want)
			}
			v := &Voice{engine: e}
			if got := v.IsZeroShot(); got != tc.want {
				t.Fatalf("Voice.IsZeroShot() = %v, want %v", got, tc.want)
			}
		})
	}
}

// A file that does not exist is "piper-plus: speaker_embedding:
// file-not-found"; one that cannot be read or parsed is "...: unreadable"
// (*SpeakerEmbeddingFileError), as the CLI's --speaker-embedding reports.
func TestLoadSpeakerEmbeddingFile_ErrorCodes(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, data []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, data, 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	// npy builds a v<major> .npy file with the given header dict and payload.
	npy := func(major byte, header string, payload []byte) []byte {
		b := append([]byte("\x93NUMPY"), major, 0, byte(len(header)), byte(len(header)>>8))
		return append(append(b, header...), payload...)
	}
	four := make([]byte, 16)
	fixtures := findSpeakerEmbeddingFixtureDir(t)
	for _, tc := range []struct {
		name, path, code string
	}{
		{"missing", filepath.Join(dir, "missing.npy"), SpeakerEmbeddingFileNotFound},
		{"directory", dir, SpeakerEmbeddingFileUnreadable},
		{"empty", write("empty.bin", nil), SpeakerEmbeddingFileUnreadable},
		{"raw not a multiple of 4", write("five.bin", []byte{1, 2, 3, 4, 5}), SpeakerEmbeddingFileUnreadable},
		{"npy dtype", filepath.Join(fixtures, "i4.npy"), SpeakerEmbeddingFileUnreadable},
		{"npy truncated", filepath.Join(fixtures, "f4_short.npy"), SpeakerEmbeddingFileUnreadable},
		{"npy bad header", write("bad.npy", append([]byte("\x93NUMPY\x01\x00\x04\x00"), []byte("{}  ")...)), SpeakerEmbeddingFileUnreadable},
		// Zero values (shape (0,)) is unreadable, as an empty raw file is.
		{"npy shape (0,)", write("zero.npy", npy(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (0,), }\n", nil)), SpeakerEmbeddingFileUnreadable},
		{"npy version 9", write("v9.npy", npy(9, "{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }\n", four)), SpeakerEmbeddingFileUnreadable},
		{"npy fortran_order 2-D", write("f.npy", npy(1, "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }\n", four)), SpeakerEmbeddingFileUnreadable},
		{"npy magic only", write("magic.npy", []byte("\x93NUMPY")), SpeakerEmbeddingFileUnreadable},
	} {
		_, err := LoadSpeakerEmbeddingFile(tc.path)
		var ferr *SpeakerEmbeddingFileError
		if !errors.As(err, &ferr) || ferr.Code != tc.code {
			t.Errorf("%s: err = %v, want *SpeakerEmbeddingFileError with code %s", tc.name, err, tc.code)
			continue
		}
		if prefix := "piper-plus: speaker_embedding: " + tc.code; !strings.HasPrefix(err.Error(), prefix) {
			t.Errorf("%s: error %q does not start with %q", tc.name, err, prefix)
		}
	}
}

// Voice.SpeakerEmbeddingDim is the width resolved at load time, the one the
// CLI fits a --speaker-embedding file to on a zero-shot model.
func TestVoiceSpeakerEmbeddingDim(t *testing.T) {
	for _, dim := range []int64{0, 192, 256} {
		v := &Voice{engine: &OnnxEngine{speakerEmbeddingDim: dim}}
		if got := v.SpeakerEmbeddingDim(); got != int(dim) {
			t.Fatalf("SpeakerEmbeddingDim() = %d, want %d", got, dim)
		}
	}
}
