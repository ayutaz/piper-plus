package piperplus

// Language codes on the SSML path (Issue #1399 with the SSML synthesis of
// #1080 / #1415).
//
// docs/spec/pt-dialect-contract.toml [language_codes]: a pt dialect code reads
// the text of every SSML segment in its dialect and takes the language ID of
// "pt", as on the plain-text path. Synthesize and SynthesizeStream render
// SSML through synthesizeSSMLText; the fake model behind inferHook records
// the request of each segment.

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
)

func TestPtDialectCodes_SSMLSegments(t *testing.T) {
	f := loadPtDialectCodeFixture(t)
	config := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"en": 0, "pt": 1},
		PhonemeIDMap:  ptPhonemeIDMap(f),
	}
	config.Audio.SampleRate = 22050
	config.Inference = InferenceConfig{NoiseScale: 0.667, LengthScale: 1, NoiseW: 0.8}
	ex := f.TestCases[0].Examples[0]
	ssmlText := `<speak>` + ex.Word + `<break time="10ms"/>` + ex.Word + `</speak>`

	for _, c := range ptDialectCodes {
		want := ex.BR
		if c.eu {
			want = ex.EU
		}
		w := make([]string, 0, len(want))
		for _, tok := range phonemize.MapSequence(want) {
			w = append(w, phonemize.RegisterToken(tok))
		}

		for _, entry := range []string{"Synthesize", "SynthesizeStream"} {
			v := newCodeTestVoice(t, config, nil)
			var reqs []*SynthesisRequest
			v.inferHook = func(_ context.Context, req *SynthesisRequest) (*SynthesisResult, error) {
				reqs = append(reqs, req)
				return &SynthesisResult{Audio: []int16{1}, SampleRate: 22050}, nil
			}
			var err error
			if entry == "Synthesize" {
				_, err = v.Synthesize(context.Background(), ssmlText, WithLanguage(c.code))
			} else {
				err = v.SynthesizeStream(context.Background(), ssmlText, discardSink{}, WithLanguage(c.code))
			}
			if err != nil {
				t.Fatalf("%s %s: %v", entry, c.code, err)
			}
			if len(reqs) != 2 {
				t.Fatalf("%s %s: %d segment inferences, want 2", entry, c.code, len(reqs))
			}
			for i, req := range reqs {
				if req.LanguageID != 1 {
					t.Errorf("%s %s segment %d: LanguageID = %d, want 1", entry, c.code, i, req.LanguageID)
				}
				got := requestTokens(t, req.PhonemeIDs, config.PhonemeIDMap)
				if !reflect.DeepEqual(got, w) {
					t.Errorf("%s %s segment %d on %q: got %q, want %q", entry, c.code, i, ex.Word, got, w)
				}
			}
		}
	}
}

// TestLanguageCode_SSMLNotInMap: a code the model does not take is an error on
// SSML too, also for a document with only a break (no segment to phonemize).
func TestLanguageCode_SSMLNotInMap(t *testing.T) {
	config := &VoiceConfig{
		NumLanguages:  2,
		LanguageIDMap: map[string]int64{"en": 0, "pt": 1},
		PhonemeIDMap:  map[string][]int64{"_": {0}, "^": {1}, "$": {2}, " ": {3}, "a": {4}},
	}
	config.Audio.SampleRate = 22050
	config.Inference = InferenceConfig{NoiseScale: 0.667, LengthScale: 1, NoiseW: 0.8}
	for _, text := range []string{`<speak>a</speak>`, `<speak><break time="10ms"/></speak>`} {
		v := newCodeTestVoice(t, config, nil)
		v.inferHook = func(_ context.Context, _ *SynthesisRequest) (*SynthesisResult, error) {
			t.Fatalf("%q: inference ran for an unknown code", text)
			return nil, nil
		}
		_, err := v.Synthesize(context.Background(), text, WithLanguage("de"))
		if !errors.Is(err, ErrUnsupportedLang) {
			t.Errorf("Synthesize %q: error %v is not ErrUnsupportedLang", text, err)
		}
		err = v.SynthesizeStream(context.Background(), text, discardSink{}, WithLanguage("de"))
		if !errors.Is(err, ErrUnsupportedLang) {
			t.Errorf("SynthesizeStream %q: error %v is not ErrUnsupportedLang", text, err)
		}
	}
}
