package piperplus

import (
	"testing"
)

// TestValidate_SpeakerIDOnly_OK ensures a request with only SpeakerID set
// (and no SpeakerEmbedding) passes validation. This is the standard
// multi-speaker model path.
func TestValidate_SpeakerIDOnly_OK(t *testing.T) {
	req := &SynthesisRequest{
		PhonemeIDs: []int64{1, 2, 3},
		SpeakerID:  3,
	}
	if err := req.Validate(); err != nil {
		t.Fatalf("expected nil error for speaker_id-only request, got %v", err)
	}
}

// TestValidate_SpeakerEmbeddingOnly_OK ensures a request with only
// SpeakerEmbedding set (SpeakerID at zero default) passes validation. This
// is the voice-cloning path (single-speaker FT model + reference audio).
func TestValidate_SpeakerEmbeddingOnly_OK(t *testing.T) {
	req := &SynthesisRequest{
		PhonemeIDs:       []int64{1, 2, 3},
		SpeakerEmbedding: make([]float32, 256),
	}
	if err := req.Validate(); err != nil {
		t.Fatalf("expected nil error for embedding-only request, got %v", err)
	}
}

// TestValidate_BothSet_OK ensures a non-zero SpeakerID and a non-empty
// SpeakerEmbedding may be given together: sid (when declared) is fed the
// caller's id beside the embedding (docs/spec/onnx-io-signature.toml
// [runtime_feed]), so ErrSpeakerIDEmbeddingExclusive is no longer returned.
func TestValidate_BothSet_OK(t *testing.T) {
	req := &SynthesisRequest{
		PhonemeIDs:       []int64{1, 2, 3},
		SpeakerID:        3,
		SpeakerEmbedding: make([]float32, 256),
	}
	if err := req.Validate(); err != nil {
		t.Fatalf("expected nil error when both speaker_id and speaker_embedding are set, got %v", err)
	}
}

// TestValidate_NeitherSet_OK ensures the default zero-value request
// (SpeakerID == 0, SpeakerEmbedding == nil) passes validation. This is the
// single-speaker model path.
func TestValidate_NeitherSet_OK(t *testing.T) {
	req := &SynthesisRequest{
		PhonemeIDs: []int64{1, 2, 3},
	}
	if err := req.Validate(); err != nil {
		t.Fatalf("expected nil error for neither-set request, got %v", err)
	}
}

// TestValidate_NilRequest_OK ensures a nil receiver returns nil. Defensive:
// callers should never pass nil, but Validate should not panic.
func TestValidate_NilRequest_OK(t *testing.T) {
	var req *SynthesisRequest
	if err := req.Validate(); err != nil {
		t.Fatalf("expected nil error for nil request, got %v", err)
	}
}

// TestValidate_EmptyEmbeddingSlice_OK ensures a non-nil but empty
// SpeakerEmbedding slice (len == 0) with a non-zero SpeakerID passes.
func TestValidate_EmptyEmbeddingSlice_OK(t *testing.T) {
	req := &SynthesisRequest{
		PhonemeIDs:       []int64{1, 2, 3},
		SpeakerID:        3,
		SpeakerEmbedding: []float32{},
	}
	if err := req.Validate(); err != nil {
		t.Fatalf("expected nil error for empty embedding slice with speaker_id, got %v", err)
	}
}

// TestValidateOptions_OK ensures SynthesisOptions.Validate accepts in-range
// scales whatever the speaker fields hold. The scale ranges are tested
// against the shared fixture in scale_range_test.go.
func TestValidateOptions_OK(t *testing.T) {
	opts := &SynthesisOptions{SpeakerID: 5, NoiseScale: 0.4, LengthScale: 1.0, NoiseW: 0.5}
	if err := opts.Validate(); err != nil {
		t.Fatalf("expected nil error from SynthesisOptions.Validate, got %v", err)
	}
	var nilOpts *SynthesisOptions
	if err := nilOpts.Validate(); err != nil {
		t.Fatalf("expected nil error from nil SynthesisOptions.Validate, got %v", err)
	}
}

// ---------------------------------------------------------------------------
// WithSpeakerEmbedding
// ---------------------------------------------------------------------------

func TestWithSpeakerEmbedding(t *testing.T) {
	emb := []float32{0.1, 0.2, 0.3}
	var opts SynthesisOptions
	WithSpeakerEmbedding(emb)(&opts)

	if len(opts.SpeakerEmbedding) != len(emb) {
		t.Fatalf("SpeakerEmbedding length: expected %d, got %d", len(emb), len(opts.SpeakerEmbedding))
	}
	for i, v := range emb {
		if opts.SpeakerEmbedding[i] != v {
			t.Errorf("SpeakerEmbedding[%d]: expected %v, got %v", i, v, opts.SpeakerEmbedding[i])
		}
	}
}

func TestWithSpeakerEmbedding_Nil(t *testing.T) {
	var opts SynthesisOptions
	WithSpeakerEmbedding(nil)(&opts)

	if opts.SpeakerEmbedding != nil {
		t.Errorf("SpeakerEmbedding: expected nil, got %v", opts.SpeakerEmbedding)
	}
}

func TestWithSpeakerEmbedding_ApplySynthesisOptions(t *testing.T) {
	emb := []float32{0.4, 0.5, 0.6}
	so := applySynthesisOptions([]SynthesisOption{WithSpeakerEmbedding(emb)})

	if len(so.SpeakerEmbedding) != len(emb) {
		t.Fatalf("SpeakerEmbedding length: expected %d, got %d", len(emb), len(so.SpeakerEmbedding))
	}
	for i, v := range emb {
		if so.SpeakerEmbedding[i] != v {
			t.Errorf("SpeakerEmbedding[%d]: expected %v, got %v", i, v, so.SpeakerEmbedding[i])
		}
	}
}
