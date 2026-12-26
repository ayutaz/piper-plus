package piperplus

import (
	"strings"
	"testing"
	"unicode/utf8"
)

// ---------------------------------------------------------------------------
// SplitSentences
// ---------------------------------------------------------------------------

func TestSplitSentences_English(t *testing.T) {
	got := SplitSentences("Hello world. How are you? I'm fine!")
	want := []string{"Hello world.", "How are you?", "I'm fine!"}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sentence[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}

func TestSplitSentences_Japanese(t *testing.T) {
	got := SplitSentences("こんにちは。お元気ですか？元気です！")
	want := []string{"こんにちは。", "お元気ですか？", "元気です！"}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sentence[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}

func TestSplitSentences_Mixed(t *testing.T) {
	got := SplitSentences("Hello. こんにちは。")
	want := []string{"Hello.", "こんにちは。"}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sentence[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}

func TestSplitSentences_NoSplit(t *testing.T) {
	got := SplitSentences("Hello world")
	want := []string{"Hello world"}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	if got[0] != want[0] {
		t.Errorf("expected %q, got %q", want[0], got[0])
	}
}

func TestSplitSentences_Empty(t *testing.T) {
	got := SplitSentences("")
	if got != nil {
		t.Errorf("expected nil, got %v", got)
	}
}

func TestSplitSentences_KeepPunctuation(t *testing.T) {
	got := SplitSentences("Hello.")
	want := []string{"Hello."}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	if got[0] != want[0] {
		t.Errorf("expected %q, got %q", want[0], got[0])
	}
}

func TestSplitSentences_QuotesGreedyConsume(t *testing.T) {
	// Canonical behavior: each terminator splits; trailing closing
	// punctuation (including ASCII '"') is consumed with the preceding chunk.
	// Mirrors Python/Rust/C++ implementations — see docs/spec/text-splitter-
	// contract.toml.
	got := SplitSentences(`He said "Hello. Goodbye." Then left.`)
	want := []string{`He said "Hello.`, `Goodbye."`, "Then left."}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sentence[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}

func TestSplitSentences_ParensGreedyConsume(t *testing.T) {
	// Canonical behavior: each '.' triggers a split; trailing ')' is consumed
	// with the preceding chunk if it immediately follows a terminator.
	got := SplitSentences("Check (see fig. 1) for details. Done.")
	want := []string{"Check (see fig.", "1) for details.", "Done."}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sentence[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}

func TestSplitSentences_JapaneseQuotes(t *testing.T) {
	got := SplitSentences("彼は「元気です。」と言った。終わり。")
	// Issue #346: closing bracket after CJK terminator triggers split.
	// Mirrors Python/Rust/C++ canonical behavior — see
	// docs/spec/text-splitter-contract.toml.
	want := []string{"彼は「元気です。」", "と言った。", "終わり。"}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sentence[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}

func TestSplitSentences_Issue346_CJKClosingBracket(t *testing.T) {
	// Issue #346 regression: closing bracket after CJK terminator must trigger
	// an immediate split. Without the fix, the entire input collapses into a
	// single sentence because the closing bracket prevents the CJK split path
	// from firing. Mirrors C++ SplitSentencesTest.CJKClosingBracket_* tests.
	tests := []struct {
		name  string
		input string
		want  []string
	}{
		{
			name:  "basic kakko",
			input: "「こんにちは。」次の文。",
			want:  []string{"「こんにちは。」", "次の文。"},
		},
		{
			name:  "double corner bracket",
			input: "『素晴らしい！』感動した。",
			want:  []string{"『素晴らしい！』", "感動した。"},
		},
		{
			name:  "fullwidth paren",
			input: "結果は（成功です。）次へ。",
			want:  []string{"結果は（成功です。）", "次へ。"},
		},
		{
			name:  "sumitsuki",
			input: "【テスト。】次。",
			want:  []string{"【テスト。】", "次。"},
		},
		{
			name:  "consecutive bracketed sentences",
			input: "「あ。」「い。」う。",
			want:  []string{"「あ。」", "「い。」", "う。"},
		},
		{
			name:  "fullwidth question mark inside bracket",
			input: "「本当？」と聞いた。",
			want:  []string{"「本当？」", "と聞いた。"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := SplitSentences(tt.input)
			if len(got) != len(tt.want) {
				t.Fatalf("input %q: expected %d sentences, got %d: %v",
					tt.input, len(tt.want), len(got), got)
			}
			for i := range tt.want {
				if got[i] != tt.want[i] {
					t.Errorf("input %q: sentence[%d]: expected %q, got %q",
						tt.input, i, tt.want[i], got[i])
				}
			}
		})
	}
}

func TestSplitSentences_Issue1079_TerminatorRuns(t *testing.T) {
	// Issue #1079: a run of terminators, then the closing punctuation right
	// after the run, is one sentence boundary. These are the examples of
	// [behavior].terminator_runs in docs/spec/text-splitter-contract.toml that
	// split_cases does not carry.
	tests := []struct {
		name  string
		input string
		want  []string
	}{
		{
			name:  "contract example",
			input: "Wait... what?! 「本当？！」次。",
			want:  []string{"Wait...", "what?!", "「本当？！」", "次。"},
		},
		{
			name:  "run before closing punctuation",
			input: "本当？」！",
			want:  []string{"本当？」", "！"},
		},
		{
			name:  "whitespace ends the run",
			input: "Wait. . .",
			want:  []string{"Wait.", ".", "."},
		},
		{
			name:  "run after a number",
			input: "It is 3.14... Yes.",
			want:  []string{"It is 3.14...", "Yes."},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := SplitSentences(tt.input)
			if len(got) != len(tt.want) {
				t.Fatalf("input %q: expected %d sentences, got %d: %q",
					tt.input, len(tt.want), len(got), got)
			}
			for i := range tt.want {
				if got[i] != tt.want[i] {
					t.Errorf("input %q: sentence[%d]: expected %q, got %q",
						tt.input, i, tt.want[i], got[i])
				}
			}
		})
	}
}

func TestSplitSentences_WhitespaceOnly(t *testing.T) {
	got := SplitSentences("   ")
	if got != nil {
		t.Errorf("expected nil for whitespace-only input, got %v", got)
	}
}

func TestSplitSentences_Chinese(t *testing.T) {
	got := SplitSentences("你好。今天天气很好！你觉得呢？")
	want := []string{"你好。", "今天天气很好！", "你觉得呢？"}

	if len(got) != len(want) {
		t.Fatalf("expected %d sentences, got %d: %v", len(want), len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sentence[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}

// ---------------------------------------------------------------------------
// SplitTextChunks
// ---------------------------------------------------------------------------

func TestSplitTextChunks_Basic(t *testing.T) {
	text := "Hello world. How are you? I'm fine! Thank you very much."
	chunks := SplitTextChunks(text, 50)

	for i, c := range chunks {
		n := utf8.RuneCountInString(c)
		if n > 50 {
			// Only allowed if it's a single sentence.
			sentences := SplitSentences(c)
			if len(sentences) > 1 {
				t.Errorf("chunk[%d] has %d runes (>50) and %d sentences: %q",
					i, n, len(sentences), c)
			}
		}
	}

	// All original text should be recoverable.
	joined := strings.Join(chunks, " ")
	for _, s := range SplitSentences(text) {
		if !strings.Contains(joined, s) {
			t.Errorf("missing sentence in chunks: %q", s)
		}
	}
}

func TestSplitTextChunks_SingleLongSentence(t *testing.T) {
	long := "This is a very long sentence that exceeds the maximum character limit by quite a lot and should not be broken."
	chunks := SplitTextChunks(long, 20)

	// A single sentence exceeding maxChars is kept as-is.
	if len(chunks) != 1 {
		t.Fatalf("expected 1 chunk for single long sentence, got %d: %v", len(chunks), chunks)
	}
	if chunks[0] != long {
		t.Errorf("expected chunk to equal original, got %q", chunks[0])
	}
}

func TestSplitTextChunks_Empty(t *testing.T) {
	chunks := SplitTextChunks("", 50)
	if chunks != nil {
		t.Errorf("expected nil for empty input, got %v", chunks)
	}
}

func TestSplitTextChunks_Japanese(t *testing.T) {
	text := "こんにちは。お元気ですか？元気です！ありがとう。"
	chunks := SplitTextChunks(text, 15)

	// Each chunk should be at most 15 runes (unless a single sentence is longer).
	for i, c := range chunks {
		n := utf8.RuneCountInString(c)
		if n > 15 {
			sentences := SplitSentences(c)
			if len(sentences) > 1 {
				t.Errorf("chunk[%d] has %d runes (>15) and multiple sentences: %q",
					i, n, c)
			}
		}
	}
}

func TestSplitTextChunks_AllFitInOne(t *testing.T) {
	text := "Hello. World."
	chunks := SplitTextChunks(text, 100)

	if len(chunks) != 1 {
		t.Fatalf("expected 1 chunk, got %d: %v", len(chunks), chunks)
	}
	if chunks[0] != "Hello. World." {
		t.Errorf("expected %q, got %q", "Hello. World.", chunks[0])
	}
}

// ---------------------------------------------------------------------------
// CalculateDynamicChunkSize
// ---------------------------------------------------------------------------

func TestCalculateDynamicChunkSize_Short(t *testing.T) {
	size := CalculateDynamicChunkSize("Hello.", 50)
	if size != 6 {
		t.Errorf("expected 6, got %d", size)
	}
}

func TestCalculateDynamicChunkSize_HighPunct(t *testing.T) {
	// Need >= 100 runes (baseChunkSize*2) with density > 0.05.
	// 34 repetitions of "Ab. " = 136 runes, 34 periods -> density ~0.25.
	text := strings.Repeat("Ab. ", 34)
	size := CalculateDynamicChunkSize(text, 50)
	if size != 50 {
		t.Errorf("expected 50, got %d", size)
	}
}

// TestCalculateDynamicChunkSize_PunctuationSet pins the code points counted
// for the punctuation density to the C++ isPunctCodepoint set in
// src/cpp/sentence_split.hpp (。、！？.!?,;:). There is no Python
// counterpart; C++ is the reference. Fullwidth ． (U+FF0E) and ，
// (U+FF0C) are not counted (#1080).
func TestCalculateDynamicChunkSize_PunctuationSet(t *testing.T) {
	counted := []rune{'。', '、', '！', '？', '.', '!', '?', ',', ';', ':'}
	notCounted := []rune{'．', '，', '；', '：', '…', '-', '」', '"', 'a', ' '}
	// 100 code points, 6 of them r: density 0.06 > 0.05 -> base size when
	// r is counted, 0 -> base*3 when it is not.
	build := func(r rune) string {
		return strings.Repeat(string(r), 6) + strings.Repeat("x", 94)
	}
	for _, r := range counted {
		if got := CalculateDynamicChunkSize(build(r), 50); got != 50 {
			t.Errorf("%q is counted in C++: got %d, want 50", r, got)
		}
	}
	for _, r := range notCounted {
		if got := CalculateDynamicChunkSize(build(r), 50); got != 150 {
			t.Errorf("%q is not counted in C++: got %d, want 150", r, got)
		}
	}
	// Thresholds: > 0.05 -> base, < 0.02 -> base*3, otherwise base*2.
	for _, tc := range []struct {
		punct int
		want  int
	}{{5, 100}, {2, 100}, {1, 150}, {6, 50}} {
		text := strings.Repeat(".", tc.punct) + strings.Repeat("x", 100-tc.punct)
		if got := CalculateDynamicChunkSize(text, 50); got != tc.want {
			t.Errorf("%d%% punctuation: got %d, want %d", tc.punct, got, tc.want)
		}
	}
}

// ---------------------------------------------------------------------------
// SplitTextForStreaming
// ---------------------------------------------------------------------------

func TestSplitTextForStreaming_Empty(t *testing.T) {
	chunks := SplitTextForStreaming("", 50)
	if len(chunks) != 0 {
		t.Errorf("expected 0 chunks, got %d", len(chunks))
	}
}

func TestSplitTextForStreaming_Short(t *testing.T) {
	chunks := SplitTextForStreaming("Hello.", 50)
	if len(chunks) != 1 || chunks[0] != "Hello." {
		t.Errorf("unexpected: %v", chunks)
	}
}

// ---------------------------------------------------------------------------
// SSML envelope preservation
// ---------------------------------------------------------------------------
// Per docs/spec/text-splitter-contract.toml, an SSML `<speak>...</speak>`
// envelope must be preserved as a single unit so that the inner XML structure
// is not destroyed by sentence-terminator splitting.

func TestSplitSentences_PreservesSpeakEnvelope(t *testing.T) {
	got := SplitSentences("<speak>A. B.</speak>")
	want := []string{"<speak>A. B.</speak>"}

	if len(got) != len(want) {
		t.Fatalf("expected %d unit(s), got %d: %v", len(want), len(got), got)
	}
	if got[0] != want[0] {
		t.Errorf("expected %q, got %q", want[0], got[0])
	}
}

func TestSplitSentences_SpeakWithAttributes(t *testing.T) {
	input := `<speak version="1.0">A. B.</speak>`
	got := SplitSentences(input)
	want := []string{input}

	if len(got) != len(want) {
		t.Fatalf("expected %d unit(s), got %d: %v", len(want), len(got), got)
	}
	if got[0] != want[0] {
		t.Errorf("expected %q, got %q", want[0], got[0])
	}
}

func TestSplitSentences_SpeakWithInnerPeriods(t *testing.T) {
	got := SplitSentences("<speak>A.B.C.</speak>")
	want := []string{"<speak>A.B.C.</speak>"}

	if len(got) != len(want) {
		t.Fatalf("expected %d unit(s), got %d: %v", len(want), len(got), got)
	}
	if got[0] != want[0] {
		t.Errorf("expected %q, got %q", want[0], got[0])
	}
}

func TestSplitSentences_TextAfterSpeakCloseSplitsNormally(t *testing.T) {
	// Per spec, the envelope is one unit; trailing text is split normally.
	got := SplitSentences("<speak>X.</speak> Plain. Text.")

	if len(got) < 2 {
		t.Fatalf("expected at least 2 units, got %d: %v", len(got), got)
	}
	// First unit must be the full envelope (no trailing text fused in).
	if got[0] != "<speak>X.</speak>" {
		t.Errorf("expected first unit %q, got %q", "<speak>X.</speak>", got[0])
	}
	// Subsequent units must come from splitting the tail "Plain. Text."
	tail := got[1:]
	wantTail := []string{"Plain.", "Text."}
	if len(tail) != len(wantTail) {
		t.Fatalf("expected tail %v, got %v", wantTail, tail)
	}
	for i := range wantTail {
		if tail[i] != wantTail[i] {
			t.Errorf("tail[%d]: expected %q, got %q", i, wantTail[i], tail[i])
		}
	}
}

func TestSplitSentences_UnclosedSpeakFallsBackToNormalSplit(t *testing.T) {
	// No matching </speak> — must NOT preserve as a single unit; instead
	// fall back to the regular sentence splitter.
	got := SplitSentences("<speak>A. B.")
	if len(got) <= 1 {
		t.Fatalf("expected normal split (>1 sentence), got %d: %v", len(got), got)
	}
	// Verify we got the same chunks as the fallback splitter would
	// produce (no SSML preservation).
	want := []string{"<speak>A.", "B."}
	if len(got) != len(want) {
		t.Fatalf("expected %v, got %v", want, got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("unit[%d]: expected %q, got %q", i, want[i], got[i])
		}
	}
}
