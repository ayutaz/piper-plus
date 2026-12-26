//go:build integration

package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// The CLI side of docs/spec/onnx-io-signature.toml [runtime_feed],
// [runtime_feed.cli] and [runtime_feed.jsonl_ids], over every case of
// tests/fixtures/onnx_io_kinds/cases.json. The CLI runs as a child process
// (runCLI) with --debug; the engine logs every conditioning input it hands
// to the session as an "onnx feed" record, which is compared with the case's
// expected_feed (dtype is implied by the tensor the engine builds; shape
// and values are compared).

type cliFeedSpec struct {
	Dtype  string    `json:"dtype"`
	Shape  []int64   `json:"shape"`
	Fill   *float64  `json:"fill"`
	Values []float64 `json:"values"`
}

type cliOnnxCase struct {
	Name    string                     `json:"name"`
	Model   string                     `json:"model"`
	Config  string                     `json:"config"`
	Inputs  map[string]json.RawMessage `json:"inputs"`
	Outputs map[string]struct {
		Dtype string `json:"dtype"`
	} `json:"outputs"`
	SpeakerEmbeddingWidth *int                              `json:"speaker_embedding_width"`
	WrongDimWidth         *int                              `json:"wrong_dim_width"`
	LanguageID            *int64                            `json:"language_id"`
	Language              *string                           `json:"language"`
	Expect                string                            `json:"expect"`
	Error                 string                            `json:"error"`
	Warning               string                            `json:"warning"`
	Durations             string                            `json:"durations"`
	ExpectedFeed          map[string]map[string]cliFeedSpec `json:"expected_feed"`
}

type cliOnnxFixture struct {
	PhonemeIDs []int64           `json:"phoneme_ids"`
	Errors     map[string]string `json:"errors"`
	Warnings   map[string]string `json:"warnings"`
	Cases      []cliOnnxCase     `json:"cases"`
}

func loadCLIOnnxFixture(t *testing.T) cliOnnxFixture {
	t.Helper()
	if os.Getenv("ONNX_RUNTIME_SHARED_LIBRARY_PATH") == "" {
		t.Skip("ONNX_RUNTIME_SHARED_LIBRARY_PATH not set")
	}
	raw, err := os.ReadFile(repoFixturePath(t, "tests/fixtures/onnx_io_kinds/cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fx cliOnnxFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	if len(fx.Cases) == 0 || len(fx.PhonemeIDs) == 0 {
		t.Fatal("no cases or no phoneme_ids")
	}
	return fx
}

// feedRecord is one "onnx feed" debug record.
type feedRecord struct {
	shape  string
	values []float64
}

var feedRecordRE = regexp.MustCompile(`msg="onnx feed" run=(\w+) input=(\w+) shape="?(\[[^\]]*\])"? (fill|values)=(\S+)`)

// feedRecords returns run -> list of feeds (input -> record), in order: a new
// feed starts when an input repeats.
func feedRecords(t *testing.T, stderr string) map[string][]map[string]feedRecord {
	t.Helper()
	out := map[string][]map[string]feedRecord{}
	for _, m := range feedRecordRE.FindAllStringSubmatch(stderr, -1) {
		run, input, shape, kind, raw := m[1], m[2], m[3], m[4], strings.Trim(m[5], `"`)
		var vals []float64
		for _, s := range strings.Split(raw, ",") {
			v, err := strconv.ParseFloat(s, 64)
			if err != nil {
				t.Fatalf("feed record %q: %v", m[0], err)
			}
			vals = append(vals, v)
		}
		rec := feedRecord{shape: shape, values: vals}
		if kind == "fill" {
			rec.values = nil
			n := 1
			for _, d := range strings.Fields(strings.Trim(shape, "[]")) {
				k, _ := strconv.Atoi(d)
				n *= k
			}
			for i := 0; i < n; i++ {
				rec.values = append(rec.values, vals[0])
			}
		}
		feeds := out[run]
		if len(feeds) == 0 {
			feeds = append(feeds, map[string]feedRecord{})
		}
		if _, seen := feeds[len(feeds)-1][input]; seen {
			feeds = append(feeds, map[string]feedRecord{})
		}
		feeds[len(feeds)-1][input] = rec
		out[run] = feeds
	}
	return out
}

func checkCLIFeed(t *testing.T, label string, got map[string]feedRecord, want map[string]cliFeedSpec) {
	t.Helper()
	for _, name := range []string{"sid", "lid", "speaker_embedding", "speaker_embedding_mask"} {
		g, fed := got[name]
		w, expected := want[name]
		switch {
		case fed && !expected:
			t.Errorf("%s: feeds %s, which expected_feed does not list", label, name)
			continue
		case !fed && expected:
			t.Errorf("%s: does not feed %s", label, name)
			continue
		case !fed:
			continue
		}
		if g.shape != fmt.Sprint(w.Shape) {
			t.Errorf("%s: %s shape %s, want %v", label, name, g.shape, w.Shape)
		}
		wantData := w.Values
		if w.Fill != nil {
			n := int64(1)
			for _, d := range w.Shape {
				n *= d
			}
			wantData = make([]float64, n)
			for i := range wantData {
				wantData[i] = *w.Fill
			}
		}
		if len(g.values) != len(wantData) {
			t.Errorf("%s: %s has %d values, want %d", label, name, len(g.values), len(wantData))
			continue
		}
		for i := range wantData {
			if math.Abs(g.values[i]-wantData[i]) > 1e-6 {
				t.Errorf("%s: %s[%d] = %v, want %v", label, name, i, g.values[i], wantData[i])
				break
			}
		}
	}
}

// writeRawEmbedding writes dim float32 little-endian values of 1/sqrt(dim).
func writeRawEmbedding(t *testing.T, dir string, dim int) string {
	t.Helper()
	buf := make([]byte, 4*dim)
	v := float32(1 / math.Sqrt(float64(dim)))
	for i := 0; i < dim; i++ {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
	}
	path := filepath.Join(dir, fmt.Sprintf("emb%d.bin", dim))
	if err := os.WriteFile(path, buf, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func unitEmbeddingValues(dim int) []float32 {
	out := make([]float32, dim)
	for i := range out {
		out[i] = float32(1 / math.Sqrt(float64(dim)))
	}
	return out
}

func writeLines(t *testing.T, dir, name string, lines ...map[string]any) string {
	t.Helper()
	var buf bytes.Buffer
	for _, l := range lines {
		raw, err := json.Marshal(l)
		if err != nil {
			t.Fatal(err)
		}
		buf.Write(raw)
		buf.WriteByte('\n')
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// cliWithSpeakerID1AndEmbedding is a scenario the test derives from the
// fixture: a JSONL line with speaker_id 1 and speaker_embedding together.
// sid, when the graph declares it, is always fed the caller's id, also with
// an embedding (docs/spec/onnx-io-signature.toml [runtime_feed]), so the
// expected feed is with_embedding's with sid taken from with_speaker_id_1.
// A graph without sid does not read the id.
const cliWithSpeakerID1AndEmbedding = "with_speaker_id_1_and_embedding"

// cliScenarioFeeds returns the case's expected_feed scenarios plus
// cliWithSpeakerID1AndEmbedding when the case has with_embedding.
func cliScenarioFeeds(t *testing.T, c cliOnnxCase) map[string]map[string]cliFeedSpec {
	t.Helper()
	out := map[string]map[string]cliFeedSpec{}
	for name, feed := range c.ExpectedFeed {
		out[name] = feed
	}
	emb, ok := c.ExpectedFeed["with_embedding"]
	if !ok {
		return out
	}
	both := map[string]cliFeedSpec{}
	for name, spec := range emb {
		both[name] = spec
	}
	if _, declaresSid := both["sid"]; declaresSid {
		sid, ok := c.ExpectedFeed["with_speaker_id_1"]["sid"]
		if !ok {
			t.Fatalf("%s: with_embedding feeds sid but with_speaker_id_1 has no sid", c.Name)
		}
		both["sid"] = sid
	}
	out[cliWithSpeakerID1AndEmbedding] = both
	return out
}

// cliRun is one CLI invocation of a case.
type cliRun struct {
	label    string
	scenario string // expected_feed scenario
	args     []string
	stdin    []byte
	// out is the file the run writes ("" for stdout).
	out string
	// stdoutAudio: the audio goes to stdout (--streaming).
	stdoutAudio bool
}

func (c cliOnnxCase) jsonlLine(fx cliOnnxFixture) map[string]any {
	line := map[string]any{"phoneme_ids": fx.PhonemeIDs}
	if c.LanguageID != nil {
		line["language_id"] = *c.LanguageID
	}
	return line
}

func caseRuns(t *testing.T, fx cliOnnxFixture, c cliOnnxCase, dir string) []cliRun {
	t.Helper()
	base := []string{"--model", repoFixturePath(t, c.Model), "--config", repoFixturePath(t, c.Config), "--debug"}
	with := func(extra ...string) []string { return append(append([]string(nil), base...), extra...) }
	var runs []cliRun
	n := 0
	outDir := func() string {
		n++
		return filepath.Join(dir, fmt.Sprintf("out%d", n))
	}

	for scenario := range cliScenarioFeeds(t, c) {
		line := c.jsonlLine(fx)
		var flags []string
		switch scenario {
		case "with_embedding":
			line["speaker_embedding"] = unitEmbeddingValues(*c.SpeakerEmbeddingWidth)
			flags = []string{"--speaker-embedding", writeRawEmbedding(t, dir, *c.SpeakerEmbeddingWidth)}
		case "with_speaker_id_1":
			line["speaker_id"] = 1
			flags = []string{"--speaker", "1"}
		case cliWithSpeakerID1AndEmbedding:
			// JSONL only: --speaker with --speaker-embedding is a flag
			// error, not a feed.
			line["speaker_id"] = 1
			line["speaker_embedding"] = unitEmbeddingValues(*c.SpeakerEmbeddingWidth)
			if c.Language != nil {
				textLine := map[string]any{
					"text": "a bad cab", "language": *c.Language,
					"speaker_id": 1, "speaker_embedding": line["speaker_embedding"],
				}
				textBatch := writeLines(t, dir, scenario+"-text.jsonl", textLine)
				d := outDir()
				runs = append(runs, cliRun{
					label: "batch-jsonl-text/" + scenario, scenario: scenario,
					args: with("--batch", textBatch, "--output-dir", d), out: filepath.Join(d, "line_001.wav"),
				}, cliRun{
					label: "streaming-jsonl-text/" + scenario, scenario: scenario,
					args: with("--streaming", "--batch", textBatch), stdoutAudio: true,
				})
			}
		}
		// JSONL fields.
		batch := writeLines(t, dir, scenario+"-fields.jsonl", line)
		d := outDir()
		runs = append(runs, cliRun{
			label: "batch-jsonl/" + scenario, scenario: scenario,
			args: with("--batch", batch, "--output-dir", d), out: filepath.Join(d, "line_001.wav"),
		})
		raw, _ := json.Marshal(line)
		d = outDir()
		runs = append(runs, cliRun{
			label: "stdin-jsonl/" + scenario, scenario: scenario,
			args: with("--json-input", "--output-dir", d), stdin: append(raw, '\n'), out: filepath.Join(d, "line_001.wav"),
		})
		runs = append(runs, cliRun{
			label: "streaming-jsonl/" + scenario, scenario: scenario,
			args: with("--streaming", "--batch", batch), stdoutAudio: true,
		})
		// CLI flags.
		if flags != nil {
			plain := writeLines(t, dir, scenario+"-flags.jsonl", c.jsonlLine(fx))
			d = outDir()
			runs = append(runs, cliRun{
				label: "batch-flags/" + scenario, scenario: scenario,
				args: with(append([]string{"--batch", plain, "--output-dir", d}, flags...)...), out: filepath.Join(d, "line_001.wav"),
			})
		}
		// Text (needs a language to read the text in); the speaker comes
		// from the flags, so the JSONL-only scenario has no text run.
		if c.Language != nil && scenario != cliWithSpeakerID1AndEmbedding {
			out := filepath.Join(dir, fmt.Sprintf("text-%s.wav", scenario))
			runs = append(runs, cliRun{
				label: "text/" + scenario, scenario: scenario,
				args: with(append([]string{"--text", "a bad cab", "--language", *c.Language, "--output-file", out}, flags...)...), out: out,
			})
			runs = append(runs, cliRun{
				label: "streaming-text/" + scenario, scenario: scenario,
				args: with(append([]string{"--streaming", "--text", "a bad cab", "--language", *c.Language}, flags...)...), stdoutAudio: true,
			})
		}
	}
	return runs
}

// TestCLI_OnnxIOKinds runs every case through the CLI entry points (--batch
// and stdin JSONL, --streaming, --text, --speaker-embedding, --speaker) and
// checks the values fed, the audio written, the durations warning, and for
// the error cases the one "piper-plus: " line, the exit code and that no
// output file is left (an existing one is not touched).
func TestCLI_OnnxIOKinds(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	for _, c := range fx.Cases {
		if c.Expect == "load-error" {
			continue // TestCLI_OnnxIOKinds_LoadError
		}
		t.Run(c.Name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			scenarioFeeds := cliScenarioFeeds(t, c)
			for _, r := range caseRuns(t, fx, c, dir) {
				const existing = "existing file, must stay"
				if c.Expect == "error" && r.out != "" && strings.HasPrefix(r.label, "text/") {
					// An existing output file is not truncated by a failure.
					if err := os.WriteFile(r.out, []byte(existing), 0o600); err != nil {
						t.Fatal(err)
					}
				}
				res := runCLI(t, r.stdin, r.args...)
				switch c.Expect {
				case "audio":
					if res.code != 0 {
						t.Errorf("%s: exit %d:\n%s", r.label, res.code, res.stderr)
						continue
					}
					if r.stdoutAudio {
						if len(res.stdout) == 0 {
							t.Errorf("%s: no audio on stdout", r.label)
						}
					} else if info, err := os.Stat(r.out); err != nil || info.Size() <= 44 {
						t.Errorf("%s: no audio written to %s (%v)", r.label, r.out, err)
					}
					feeds := feedRecords(t, res.stderr)
					if len(feeds["synthesis"]) == 0 {
						t.Errorf("%s: no synthesis feed logged:\n%s", r.label, res.stderr)
					}
					for _, f := range feeds["synthesis"] {
						checkCLIFeed(t, r.label, f, scenarioFeeds[r.scenario])
					}
					// Warmup: sid / lid 0, the zero embedding, mask 0.
					warm := map[string]cliFeedSpec{}
					for name, spec := range c.ExpectedFeed["default"] {
						if name == "sid" || name == "lid" {
							zero := 0.0
							spec.Fill, spec.Values = &zero, nil
						}
						warm[name] = spec
					}
					if len(feeds["warmup"]) != 1 {
						t.Errorf("%s: %d warmup feeds logged, want 1", r.label, len(feeds["warmup"]))
					}
					for _, f := range feeds["warmup"] {
						checkCLIFeed(t, r.label+"/warmup", f, warm)
					}
					warning := fx.Warnings["durations-dtype"]
					if got := strings.Contains(res.stderr, warning); got != (c.Warning == "durations-dtype") {
						t.Errorf("%s: durations warning logged = %v, want %v", r.label, got, c.Warning == "durations-dtype")
					}
					if len(res.errorLines()) != 0 {
						t.Errorf("%s: error lines on a successful run: %q", r.label, res.errorLines())
					}
				case "error":
					requireErrorLine(t, r.label, res, fx.Errors[c.Error])
					if r.stdoutAudio && len(res.stdout) != 0 {
						t.Errorf("%s: %d bytes on stdout from a failed run", r.label, len(res.stdout))
					}
					if r.out == "" {
						continue
					}
					data, err := os.ReadFile(r.out)
					switch {
					case strings.HasPrefix(r.label, "text/"):
						if string(data) != existing {
							t.Errorf("%s: existing output file changed to %d bytes (%v)", r.label, len(data), err)
						}
					case err == nil:
						t.Errorf("%s: failed run left %s (%d bytes)", r.label, r.out, len(data))
					}
				default:
					t.Fatalf("unknown expect %q", c.Expect)
				}
			}
			// The quiet run prints nothing but the error line.
			if c.Expect == "error" {
				batch := writeLines(t, dir, "quiet.jsonl", c.jsonlLine(fx))
				res := runCLI(t, nil, "--model", repoFixturePath(t, c.Model), "--config", repoFixturePath(t, c.Config),
					"-q", "--batch", batch, "--output-dir", filepath.Join(dir, "quiet"))
				requireErrorLine(t, "quiet", res, fx.Errors[c.Error])
				if strings.TrimRight(res.stderr, "\n") != strings.Join(res.errorLines(), "\n") {
					t.Errorf("quiet: stderr has more than the error line:\n%s", res.stderr)
				}
			}
		})
	}
}

// TestCLI_OnnxIOKinds_LoadError: a case whose voice does not load (expect
// "load-error": a dynamic speaker_embedding width without
// speaker_embedding_dim in config.json) fails every CLI entry point with one
// "piper-plus: " line starting with the case's error, exit 1, before any
// output file is written; under --quiet that line is all of stderr.
func TestCLI_OnnxIOKinds_LoadError(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	n := 0
	for _, c := range fx.Cases {
		if c.Expect != "load-error" {
			continue
		}
		n++
		want := fx.Errors[c.Error]
		if want == "" {
			t.Fatalf("case %s: error %q has no message in the fixture", c.Name, c.Error)
		}
		t.Run(c.Name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			base := []string{"--model", repoFixturePath(t, c.Model), "--config", repoFixturePath(t, c.Config)}
			with := func(extra ...string) []string { return append(append([]string(nil), base...), extra...) }
			batch := writeLines(t, dir, "load.jsonl", c.jsonlLine(fx))
			raw, _ := json.Marshal(c.jsonlLine(fx))
			emb := writeRawEmbedding(t, dir, 192)
			for _, r := range []struct {
				label string
				args  []string
				stdin []byte
				out   string // a file the run must not write
				quiet bool
			}{
				{label: "batch", args: with("--batch", batch, "--output-dir", filepath.Join(dir, "b")), out: filepath.Join(dir, "b", "line_001.wav")},
				{label: "stdin", args: with("--json-input", "--output-dir", filepath.Join(dir, "s")), stdin: append(raw, '\n'), out: filepath.Join(dir, "s", "line_001.wav")},
				{label: "streaming", args: with("--streaming", "--batch", batch)},
				{label: "text", args: with("--text", "a bad cab", "--language", *c.Language, "--output-file", filepath.Join(dir, "t.wav")), out: filepath.Join(dir, "t.wav")},
				{label: "speaker-embedding", args: with("--text", "a bad cab", "--language", *c.Language, "--speaker-embedding", emb, "--output-file", filepath.Join(dir, "e.wav")), out: filepath.Join(dir, "e.wav")},
				{label: "quiet", args: with("-q", "--batch", batch, "--output-dir", filepath.Join(dir, "q")), out: filepath.Join(dir, "q", "line_001.wav"), quiet: true},
			} {
				res := runCLI(t, r.stdin, r.args...)
				requireErrorLine(t, r.label, res, want)
				if res.code != 1 {
					t.Errorf("%s: exit %d, want 1", r.label, res.code)
				}
				if len(res.stdout) != 0 {
					t.Errorf("%s: %d bytes on stdout from a failed load", r.label, len(res.stdout))
				}
				if r.out != "" {
					if _, err := os.Stat(r.out); err == nil {
						t.Errorf("%s: failed load wrote %s", r.label, r.out)
					}
				}
				if r.quiet && strings.TrimRight(res.stderr, "\n") != strings.Join(res.errorLines(), "\n") {
					t.Errorf("%s: stderr has more than the error line:\n%s", r.label, res.stderr)
				}
			}
		})
	}
	if n == 0 {
		t.Fatal("the fixture has no load-error case")
	}
}

// TestCLI_OnnxIOKinds_WrongDim: an embedding whose size is not the graph's
// width is refused with "piper-plus: speaker_embedding: wrong-dim" before
// the session runs, as one error line, leaving no output file: from a JSONL
// speaker_embedding (every model) and from --speaker-embedding on a model
// with a mask (the CLI fits the file only to a zero-shot model). Lines
// before the failing one keep their files.
func TestCLI_OnnxIOKinds_WrongDim(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	want := fx.Errors["speaker-embedding-wrong-dim"]
	for _, c := range fx.Cases {
		if c.Expect != "audio" || c.WrongDimWidth == nil {
			continue
		}
		t.Run(c.Name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			base := []string{"--model", repoFixturePath(t, c.Model), "--config", repoFixturePath(t, c.Config)}
			good := c.jsonlLine(fx)
			bad := c.jsonlLine(fx)
			bad["speaker_embedding"] = unitEmbeddingValues(*c.WrongDimWidth)

			outDir := filepath.Join(dir, "jsonl")
			batch := writeLines(t, dir, "wrong-dim.jsonl", good, bad)
			res := runCLI(t, nil, append(base, "--batch", batch, "--output-dir", outDir)...)
			requireErrorLine(t, "jsonl", res, want)
			if info, err := os.Stat(filepath.Join(outDir, "line_001.wav")); err != nil || info.Size() <= 44 {
				t.Errorf("jsonl: the line before the failure lost its file (%v)", err)
			}
			if _, err := os.Stat(filepath.Join(outDir, "line_002.wav")); err == nil {
				t.Error("jsonl: the failing line left line_002.wav")
			}
			assertNoTempFiles(t, outDir)

			raw, _ := json.Marshal(bad)
			res = runCLI(t, append(raw, '\n'), append(base, "--json-input", "--output-dir", filepath.Join(dir, "stdin"))...)
			requireErrorLine(t, "stdin-jsonl", res, want)

			_, hasMask := c.Inputs["speaker_embedding_mask"]
			emb := writeRawEmbedding(t, dir, *c.WrongDimWidth)
			out := filepath.Join(dir, "flag.wav")
			plain := writeLines(t, dir, "plain.jsonl", good)
			flagDir := filepath.Join(dir, "flag")
			res = runCLI(t, nil, append(base, "--speaker-embedding", emb, "--batch", plain, "--output-dir", flagDir, "--debug")...)
			if hasMask {
				requireErrorLine(t, "--speaker-embedding", res, want)
				if _, err := os.Stat(filepath.Join(flagDir, "line_001.wav")); err == nil {
					t.Error("--speaker-embedding: failed run left line_001.wav")
				}
			} else {
				// Zero-shot: the file is fitted to the graph's width.
				if res.code != 0 {
					t.Errorf("--speaker-embedding on zero-shot: exit %d:\n%s", res.code, res.stderr)
				}
				wantMsg := fmt.Sprintf("Speaker embedding has %d values, expected %d", *c.WrongDimWidth, *c.SpeakerEmbeddingWidth)
				if !strings.Contains(res.stderr, wantMsg) {
					t.Errorf("--speaker-embedding on zero-shot: no %q warning:\n%s", wantMsg, res.stderr)
				}
				for _, f := range feedRecords(t, res.stderr)["synthesis"] {
					if got, w := f["speaker_embedding"].shape, fmt.Sprintf("[1 %d]", *c.SpeakerEmbeddingWidth); got != w {
						t.Errorf("--speaker-embedding on zero-shot: fed shape %s, want %s", got, w)
					}
				}
			}
			if c.Language != nil {
				if err := os.WriteFile(out, []byte("keep"), 0o600); err != nil {
					t.Fatal(err)
				}
				res = runCLI(t, nil, append(base, "--text", "a bad cab", "--language", *c.Language, "--output-file", out,
					"--speaker-embedding", emb)...)
				if hasMask {
					requireErrorLine(t, "--text --speaker-embedding", res, want)
					if data, _ := os.ReadFile(out); string(data) != "keep" {
						t.Errorf("--text: existing output file changed (%d bytes)", len(data))
					}
				}
			}
		})
	}
}

func assertNoTempFiles(t *testing.T, dir string) {
	t.Helper()
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Errorf("temporary file left in %s: %s", dir, e.Name())
		}
	}
}

// TestCLI_JSONLIDTypes: speaker_id / language_id in a JSONL line must be a
// JSON integer >= 0 (docs/spec/onnx-io-signature.toml
// [runtime_feed.jsonl_ids]); --batch and stdin JSONL refuse anything else
// with one error line and write no file for that line.
func TestCLI_JSONLIDTypes(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	var c cliOnnxCase
	for _, x := range fx.Cases {
		if x.Name == "fixture-426-sid-mask" {
			c = x
		}
	}
	if c.Name == "" {
		t.Fatal("fixture-426-sid-mask case missing")
	}
	base := []string{"--model", repoFixturePath(t, c.Model), "--config", repoFixturePath(t, c.Config)}
	for _, field := range []string{"speaker_id", "language_id"} {
		for _, tc := range []struct {
			value any
			code  string
		}{
			{"1", "wrong-dtype"},
			{1.5, "wrong-dtype"},
			{true, "wrong-dtype"},
			{[]int{1}, "wrong-dtype"},
			{-1, "out-of-range"},
		} {
			t.Run(fmt.Sprintf("%s=%v", field, tc.value), func(t *testing.T) {
				t.Parallel()
				dir := t.TempDir()
				line := c.jsonlLine(fx)
				line[field] = tc.value
				want := "piper-plus: " + field + ": " + tc.code
				batch := writeLines(t, dir, "ids.jsonl", line)
				out := filepath.Join(dir, "batch")
				res := runCLI(t, nil, append(base, "--batch", batch, "--output-dir", out)...)
				requireErrorLine(t, "batch", res, want)
				if _, err := os.Stat(filepath.Join(out, "line_001.wav")); err == nil {
					t.Error("batch: failed line left line_001.wav")
				}
				raw, _ := json.Marshal(line)
				res = runCLI(t, append(raw, '\n'), append(base, "--json-input", "--output-dir", filepath.Join(dir, "stdin"))...)
				requireErrorLine(t, "stdin", res, want)
			})
		}
	}
	// 1.0 is a float in JSON text, not an integer.
	t.Run("speaker_id=1.0", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		path := filepath.Join(dir, "float.jsonl")
		ids, _ := json.Marshal(fx.PhonemeIDs)
		if err := os.WriteFile(path, []byte(`{"phoneme_ids": `+string(ids)+`, "speaker_id": 1.0}`+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		res := runCLI(t, nil, append(base, "--batch", path, "--output-dir", filepath.Join(dir, "out"))...)
		requireErrorLine(t, "batch", res, "piper-plus: speaker_id: wrong-dtype")
	})
	// null means "not given".
	t.Run("speaker_id=null", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		line := c.jsonlLine(fx)
		line["speaker_id"] = nil
		batch := writeLines(t, dir, "null.jsonl", line)
		res := runCLI(t, nil, append(base, "--batch", batch, "--output-dir", filepath.Join(dir, "out"))...)
		if res.code != 0 {
			t.Errorf("speaker_id null: exit %d:\n%s", res.code, res.stderr)
		}
	})
}

// TestCLI_SpeakerEmbeddingFileErrors: a --speaker-embedding file that does
// not exist is "piper-plus: speaker_embedding: file-not-found"; one that
// cannot be read or parsed (a directory, an empty file, raw bytes not a
// multiple of 4, an .npy of another dtype, a truncated .npy) is
// "piper-plus: speaker_embedding: unreadable". Each is one error line,
// exit 1, and no output file.
func TestCLI_SpeakerEmbeddingFileErrors(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	var c cliOnnxCase
	for _, x := range fx.Cases {
		if x.Name == "zero-shot-multilingual-prosody" {
			c = x
		}
	}
	if c.Name == "" {
		t.Fatal("zero-shot-multilingual-prosody case missing")
	}
	dir := t.TempDir()
	write := func(name string, data []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, data, 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	npyDir := repoFixturePath(t, "tests/fixtures/speaker_embedding")
	for _, tc := range []struct {
		name, path, code string
	}{
		{"missing file", filepath.Join(dir, "no-such-embedding.npy"), "file-not-found"},
		{"directory", dir, "unreadable"},
		{"empty file", write("empty.bin", nil), "unreadable"},
		{"raw not a multiple of 4", write("five.bin", []byte{1, 2, 3, 4, 5}), "unreadable"},
		{"npy int32", filepath.Join(npyDir, "i4.npy"), "unreadable"},
		{"npy truncated", filepath.Join(npyDir, "f4_short.npy"), "unreadable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			out := filepath.Join(t.TempDir(), "out.wav")
			res := runCLI(t, nil, "--model", repoFixturePath(t, c.Model), "--config", repoFixturePath(t, c.Config),
				"--speaker-embedding", tc.path, "--text", "a bad cab", "--language", *c.Language, "--output-file", out)
			requireErrorLine(t, tc.name, res, "piper-plus: speaker_embedding: "+tc.code)
			if res.code != 1 {
				t.Errorf("%s: exit %d, want 1", tc.name, res.code)
			}
			if _, err := os.Stat(out); err == nil {
				t.Errorf("%s: failed run wrote %s", tc.name, out)
			}
		})
	}
}

// TestCLI_OutputTimingWithoutDurations: --output-timing on a synthesis
// without usable durations writes the audio, leaves the timing file
// unwritten (an existing one keeps its content) and exits 0, with exactly
// one stderr line containing "piper-plus: durations:" per timing file not
// written, "piper-plus: durations: <code> (<reason>); no timing written to
// <path>", also under --quiet. The engine's per-synthesis wrong-dtype
// warning is not printed besides it. code: wrong-dtype (int64 durations),
// missing (no durations output), unavailable (float32 durations, but an
// SSML synthesis has no aligned durations).
func TestCLI_OutputTimingWithoutDurations(t *testing.T) {
	t.Parallel()
	fx := loadCLIOnnxFixture(t)
	const ssmlText = `<speak>a bad <break time="100ms"/>cab</speak>`
	for _, tc := range []struct {
		name string // case name
		code string // "" = timing written
		ssml string // code for an SSML --text ("" = timing written)
	}{
		{"int64-durations", "wrong-dtype", "wrong-dtype"},
		{"legacy-upstream-multispeaker", "missing", "missing"},
		{"multilingual-prosody", "", "unavailable"},
	} {
		var c cliOnnxCase
		for _, x := range fx.Cases {
			if x.Name == tc.name {
				c = x
			}
		}
		if c.Name == "" {
			t.Fatalf("case %s missing", tc.name)
		}
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			base := []string{"--model", repoFixturePath(t, c.Model), "--config", repoFixturePath(t, c.Config)}
			type run struct {
				label   string
				wavs    []string
				timings []string // timing files, in the order of the lines
				code    string
				args    []string
				quiet   bool
			}
			args := func(extra ...string) []string { return append(append([]string(nil), base...), extra...) }
			batch := writeLines(t, dir, "timing.jsonl", c.jsonlLine(fx), c.jsonlLine(fx))
			var runs []run
			for _, quiet := range []bool{false, true} {
				q := map[bool]string{false: "", true: "-quiet"}[quiet]
				var qf []string
				if quiet {
					qf = []string{"--quiet"}
				}
				bdir := filepath.Join(dir, "batch"+q)
				runs = append(runs, run{
					label: "batch" + q, quiet: quiet, code: tc.code,
					wavs:    []string{filepath.Join(bdir, "line_001.wav"), filepath.Join(bdir, "line_002.wav")},
					timings: []string{filepath.Join(dir, "b"+q+"_001.json"), filepath.Join(dir, "b"+q+"_002.json")},
					args: args(append([]string{
						"--batch", batch, "--output-dir", bdir,
						"--output-timing", filepath.Join(dir, "b"+q+".json"),
					}, qf...)...),
				})
				for _, text := range []struct{ label, text, code string }{
					{"text", "a bad cab", tc.code},
					{"ssml", ssmlText, tc.ssml},
				} {
					wav := filepath.Join(dir, text.label+q+".wav")
					timing := filepath.Join(dir, text.label+q+".json")
					runs = append(runs, run{
						label: text.label + q, quiet: quiet, code: text.code,
						wavs: []string{wav}, timings: []string{timing},
						args: args(append([]string{
							"--text", text.text, "--language", *c.Language,
							"--output-file", wav, "--output-timing", timing,
						}, qf...)...),
					})
				}
			}
			const existing = "existing timing, must stay"
			for _, r := range runs {
				if r.code != "" {
					// An existing timing file keeps its content.
					if err := os.WriteFile(r.timings[0], []byte(existing), 0o600); err != nil {
						t.Fatal(err)
					}
				}
				res := runCLI(t, nil, r.args...)
				if res.code != 0 {
					t.Errorf("%s: exit %d, want 0:\n%s", r.label, res.code, res.stderr)
					continue
				}
				for _, wav := range r.wavs {
					if info, err := os.Stat(wav); err != nil || info.Size() <= 44 {
						t.Errorf("%s: no audio written to %s (%v)", r.label, wav, err)
					}
				}
				var durLines []string
				for _, line := range strings.Split(res.stderr, "\n") {
					if strings.Contains(line, "piper-plus: durations:") {
						durLines = append(durLines, line)
					}
				}
				if r.code == "" {
					for _, timing := range r.timings {
						if _, err := os.Stat(timing); err != nil {
							t.Errorf("%s: no timing file: %v", r.label, err)
						}
					}
					if len(durLines) != 0 || len(res.errorLines()) != 0 {
						t.Errorf("%s: unexpected lines %q / %q", r.label, durLines, res.errorLines())
					}
					continue
				}
				for i, timing := range r.timings {
					data, err := os.ReadFile(timing)
					switch {
					case i == 0 && string(data) != existing:
						t.Errorf("%s: existing timing file %s changed to %q (%v)", r.label, timing, data, err)
					case i > 0 && err == nil:
						t.Errorf("%s: timing file %s written without durations", r.label, timing)
					}
				}
				if len(durLines) != len(r.timings) {
					t.Errorf("%s: %d lines contain \"piper-plus: durations:\", want %d (one per timing file):\n%s",
						r.label, len(durLines), len(r.timings), res.stderr)
					continue
				}
				for i, line := range durLines {
					re := regexp.MustCompile(`^piper-plus: durations: ` + regexp.QuoteMeta(r.code) +
						` \(.+\); no timing written to ` + regexp.QuoteMeta(r.timings[i]) + `$`)
					if !re.MatchString(line) {
						t.Errorf("%s: line %q does not match %s", r.label, line, re)
					}
				}
				if r.quiet && strings.TrimRight(res.stderr, "\n") != strings.Join(durLines, "\n") {
					t.Errorf("%s: --quiet stderr has more than the durations lines:\n%s", r.label, res.stderr)
				}
			}
		})
	}
}
