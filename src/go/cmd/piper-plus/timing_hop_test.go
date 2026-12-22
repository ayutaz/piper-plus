package main

import (
	"io"
	"log/slog"
	"math"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// The CLI timing used the default hop 256 whatever config.json said, while
// the trims used audio.hop_size (#1084). Frames are audio.hop_size samples
// long, or 256 when it is missing or not positive.
func TestBuildTiming_FramesFollowTheConfigHopSize(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	result := &piperplus.SynthesisResult{
		Audio:      make([]int16, 22050),
		SampleRate: 22050,
		Durations:  []float32{2, 3},
		PhonemeIDs: []int64{10, 11},
	}
	for _, tc := range []struct {
		hop, want int
	}{{512, 512}, {256, 256}, {0, 256}, {-1, 256}} {
		cfg := &piperplus.VoiceConfig{
			Audio:        piperplus.AudioConfig{SampleRate: 22050, HopSize: tc.hop},
			PhonemeIDMap: map[string][]int64{"a": {10}, "b": {11}},
		}
		timing, err := buildTiming(result, cfg, logger)
		if err != nil {
			t.Fatalf("hop %d: %v", tc.hop, err)
		}
		frameMs := float64(tc.want) / 22050 * 1000
		if got := timing.Phonemes[1].EndMs; math.Abs(got-5*frameMs) > 1e-6 {
			t.Errorf("hop %d: end_ms = %v, want %v", tc.hop, got, 5*frameMs)
		}
	}
}
