package piperplus

import (
	"fmt"
	"reflect"
	"strings"

	ort "github.com/yalue/onnxruntime_go"
)

// The ONNX feed rule (docs/spec/onnx-io-signature.toml [runtime_feed]):
// feed exactly the inputs the graph declares, with the declared dtype and
// width, and read the outputs by name. Synthesize and warmup both build
// their tensors here so the two cannot drift apart.

// feedInputs holds the values of one inference.
type feedInputs struct {
	phonemeIDs []int64
	scales     []float32
	// speakerID feeds sid (when declared): the caller's speaker id, else 0.
	speakerID int64
	// languageID feeds lid (when declared): the language id, else 0.
	languageID int64
	// prosody is [phonemeLen*3] A1/A2/A3 values; nil feeds zeros.
	prosody []int64
	// speakerEmbedding feeds speaker_embedding; empty feeds zeros of the
	// graph's width (symbolicSpeakerEmbeddingDim when symbolic).
	speakerEmbedding []float32
	// embeddingFromCaller sets speaker_embedding_mask (when declared) to 1;
	// false (the zero fallback) feeds 0.
	embeddingFromCaller bool
}

// buildFeed returns one tensor per session input, in e.inputNames order.
// The caller destroys them (destroyValues).
func (e *OnnxEngine) buildFeed(f feedInputs) ([]ort.Value, error) {
	n := int64(len(f.phonemeIDs))
	values := make([]ort.Value, 0, len(e.inputNames))
	for _, name := range e.inputNames {
		var v ort.Value
		var err error
		switch name {
		case "input":
			v, err = newTensorValue(ort.NewShape(1, n), f.phonemeIDs)
		case "input_lengths":
			v, err = newTensorValue(ort.NewShape(1), []int64{n})
		case "scales":
			v, err = newTensorValue(ort.NewShape(int64(len(f.scales))), f.scales)
		case "sid":
			v, err = newTensorValue(ort.NewShape(1), []int64{f.speakerID})
		case "lid":
			v, err = newTensorValue(ort.NewShape(1), []int64{f.languageID})
		case "prosody_features":
			prosody := f.prosody
			if prosody == nil {
				prosody = make([]int64, n*3)
			}
			v, err = newTensorValue(ort.NewShape(1, n, 3), prosody)
		case "speaker_embedding":
			emb := f.speakerEmbedding
			if len(emb) == 0 {
				emb = make([]float32, speakerEmbeddingFeedDim(e.speakerEmbeddingDim))
			}
			v, err = newTensorValue(ort.NewShape(1, int64(len(emb))), emb)
		case "speaker_embedding_mask":
			mask := int64(0)
			if f.embeddingFromCaller {
				mask = 1
			}
			v, err = newTensorValue(ort.NewShape(1, 1), []int64{mask})
		default:
			err = fmt.Errorf("no feed rule for input %q", name)
		}
		if err != nil {
			destroyValues(values)
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		values = append(values, v)
	}
	return values, nil
}

// checkAudioDtype returns an *OutputDtypeError when the graph declares the
// audio output with an element type other than float32.
func (e *OnnxEngine) checkAudioDtype() error {
	if e.audioDtype == ort.TensorElementDataTypeFloat {
		return nil
	}
	return &OutputDtypeError{Output: audioOutputName, Dtype: dtypeName(e.audioDtype)}
}

// dtypeName returns "float16" for ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16.
func dtypeName(t ort.TensorElementDataType) string {
	return strings.ToLower(strings.TrimPrefix(t.String(), "ONNX_TENSOR_ELEMENT_DATA_TYPE_"))
}

// valueDtype names the Go type of an output value (the element type is
// part of it, e.g. *onnxruntime_go.Tensor[uint16]).
func valueDtype(v ort.Value) string {
	return fmt.Sprintf("%T", v)
}

// indexOfName returns the position of name in names, or -1.
func indexOfName(names []string, name string) int {
	for i, n := range names {
		if n == name {
			return i
		}
	}
	return -1
}

// isNilValue reports whether v is nil, including a typed nil pointer held in
// the interface (onnxruntime_go can leave one in an output slot when it
// fails to convert an output).
func isNilValue(v ort.Value) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	return rv.Kind() == reflect.Pointer && rv.IsNil()
}

// destroyValues destroys every non-nil value and clears its slot.
func destroyValues(values []ort.Value) {
	for i, v := range values {
		if !isNilValue(v) {
			_ = v.Destroy()
		}
		values[i] = nil
	}
}
