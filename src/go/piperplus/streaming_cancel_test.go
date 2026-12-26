package piperplus

// Stopping SynthesizeStream part way stops the inference of the sentences
// left (Issue #1416). The inference stub (countInference in
// streaming_inference_count_test.go) ignores its context, so only the
// stream's own checks between sentences can stop it.
//
// These tests swap streamSentenceSynthesize, a package variable, so they
// must not call t.Parallel.

import (
	"context"
	"errors"
	"testing"
)

// stopSink calls onWrite on each WriteAudio and returns its error.
type stopSink struct {
	writes  int
	closes  int
	onWrite func() error
}

func (s *stopSink) WriteAudio([]int16, int) error {
	s.writes++
	if s.onWrite != nil {
		return s.onWrite()
	}
	return nil
}

func (s *stopSink) Close() error {
	s.closes++
	return nil
}

// streamCancelText has three sentences, so three inferences when nothing
// stops the stream.
const streamCancelText = "This is the first sentence. This is the second one. And this is the third."

// TestSynthesizeStreamContextCancelStopsInference: a context canceled in the
// first WriteAudio stops the stream before the second inference, and the
// stream returns context.Canceled with the sink closed once.
func TestSynthesizeStreamContextCancelStopsInference(t *testing.T) {
	calls := countInference(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sink := &stopSink{onWrite: func() error {
		cancel()
		return nil
	}}

	err := newCountTestVoice().SynthesizeStream(ctx, streamCancelText, sink)

	if !errors.Is(err, context.Canceled) {
		t.Errorf("SynthesizeStream = %v, want context.Canceled", err)
	}
	if *calls != 1 {
		t.Errorf("ran %d inferences, want 1 (canceled after the first sentence)", *calls)
	}
	if sink.writes != 1 {
		t.Errorf("wrote %d chunks, want 1", sink.writes)
	}
	if sink.closes != 1 {
		t.Errorf("sink closed %d times, want 1", sink.closes)
	}
}

// TestSynthesizeStreamSinkErrorStopsInference: a WriteAudio error stops the
// stream before the second inference, and the stream returns that error
// with the sink closed once.
func TestSynthesizeStreamSinkErrorStopsInference(t *testing.T) {
	calls := countInference(t)
	errSink := errors.New("sink refused")
	sink := &stopSink{onWrite: func() error { return errSink }}

	err := newCountTestVoice().SynthesizeStream(context.Background(), streamCancelText, sink)

	if !errors.Is(err, errSink) {
		t.Errorf("SynthesizeStream = %v, want the sink's error", err)
	}
	if *calls != 1 {
		t.Errorf("ran %d inferences, want 1 (the sink failed on the first sentence)", *calls)
	}
	if sink.writes != 1 {
		t.Errorf("wrote %d chunks, want 1", sink.writes)
	}
	if sink.closes != 1 {
		t.Errorf("sink closed %d times, want 1", sink.closes)
	}
}
