package piperplus

import (
	"context"
	"fmt"
	"log/slog"
	"reflect"
	"strconv"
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

// checkAudioOutput returns an *OutputMissingError when the graph has no
// output named "output", and an *OutputDtypeError when it declares it with
// an element type other than float32.
func (e *OnnxEngine) checkAudioOutput() error {
	if !e.hasAudioOutput {
		return &OutputMissingError{Outputs: append([]string(nil), e.graphOutputs...)}
	}
	if e.audioDtype == ort.TensorElementDataTypeFloat {
		return nil
	}
	return &OutputDtypeError{Output: audioOutputName, Dtype: dtypeName(e.audioDtype)}
}

// checkSpeakerEmbeddingDim returns a *SpeakerEmbeddingDimError when a caller
// embedding (non-empty emb) does not have the width the graph's
// speaker_embedding input takes (symbolicSpeakerEmbeddingDim when the axis
// is symbolic). A graph without speaker_embedding does not read emb.
func (e *OnnxEngine) checkSpeakerEmbeddingDim(emb []float32) error {
	if len(emb) == 0 || !e.capabilities.HasSpeakerEmbedding {
		return nil
	}
	want := speakerEmbeddingFeedDim(e.speakerEmbeddingDim)
	if int64(len(emb)) != want {
		return &SpeakerEmbeddingDimError{Got: len(emb), Want: int(want)}
	}
	return nil
}

// SpeakerEmbeddingDim returns the number of values the model's
// speaker_embedding input takes: the declared width, or 192 when the axis is
// symbolic. It returns 0 when the model has no speaker_embedding input.
func (e *OnnxEngine) SpeakerEmbeddingDim() int {
	if !e.capabilities.HasSpeakerEmbedding {
		return 0
	}
	return int(speakerEmbeddingFeedDim(e.speakerEmbeddingDim))
}

// observeFeed hands the feed to feedObserver (tests) and, at debug level,
// logs the conditioning inputs (sid / lid / speaker_embedding /
// speaker_embedding_mask) as one "onnx feed" record per input: the run
// ("synthesis" or "warmup"), name, shape and either the one value every
// element has (fill) or the values.
func (e *OnnxEngine) observeFeed(run string, values []ort.Value) {
	if e.feedObserver != nil {
		e.feedObserver(run, e.inputNames, values)
	}
	if e.logger == nil || !e.logger.Enabled(context.Background(), slog.LevelDebug) {
		return
	}
	for i, name := range e.inputNames {
		switch name {
		case "sid", "lid", "speaker_embedding", "speaker_embedding_mask":
		default:
			continue
		}
		var shape ort.Shape
		var data []string
		switch t := values[i].(type) {
		case *ort.Tensor[int64]:
			shape = t.GetShape()
			for _, x := range t.GetData() {
				data = append(data, strconv.FormatInt(x, 10))
			}
		case *ort.Tensor[float32]:
			shape = t.GetShape()
			for _, x := range t.GetData() {
				data = append(data, strconv.FormatFloat(float64(x), 'g', -1, 32))
			}
		default:
			continue
		}
		attrs := []any{"run", run, "input", name, "shape", []int64(shape)}
		if fill, uniform := uniformValue(data); uniform {
			attrs = append(attrs, "fill", fill)
		} else {
			attrs = append(attrs, "values", strings.Join(data, ","))
		}
		e.logger.Debug("onnx feed", attrs...)
	}
}

// uniformValue returns the value every element of data has, if they all
// have the same one.
func uniformValue(data []string) (string, bool) {
	if len(data) == 0 {
		return "", false
	}
	for _, x := range data[1:] {
		if x != data[0] {
			return "", false
		}
	}
	return data[0], true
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
