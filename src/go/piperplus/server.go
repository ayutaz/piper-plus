package piperplus

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// Server is an HTTP TTS server.
type Server struct {
	voice  *Voice
	logger *slog.Logger
	mux    *http.ServeMux
}

type synthesizeRequest struct {
	Text        string   `json:"text"`
	Language    string   `json:"language,omitempty"`
	SpeakerID   *int64   `json:"speaker_id,omitempty"`
	NoiseScale  *float32 `json:"noise_scale,omitempty"`
	LengthScale *float32 `json:"length_scale,omitempty"`
	NoiseW      *float32 `json:"noise_w,omitempty"`
}

// UnmarshalJSON decodes a POST body. speaker_id must be a JSON integer >= 0
// within int64: a string ("1"), a boolean or a float is
// "piper-plus: speaker_id: wrong-dtype", a negative or larger value
// "piper-plus: speaker_id: out-of-range" (*JSONLIDError;
// docs/spec/onnx-io-signature.toml [runtime_feed.http] json_speaker_id).
//
// noise_scale / length_scale / noise_w must be JSON numbers: another type
// is "piper-plus: scales: wrong-dtype"; null is not given. A number beyond
// float32 is read as infinite and refused by the range check.
func (req *synthesizeRequest) UnmarshalJSON(data []byte) error {
	type plain synthesizeRequest // no methods: avoids recursing
	var aux struct {
		plain
		SpeakerID   json.RawMessage `json:"speaker_id,omitempty"`
		NoiseScale  json.RawMessage `json:"noise_scale,omitempty"`
		LengthScale json.RawMessage `json:"length_scale,omitempty"`
		NoiseW      json.RawMessage `json:"noise_w,omitempty"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	*req = synthesizeRequest(aux.plain)
	id, err := parseJSONLID("speaker_id", aux.SpeakerID)
	if err != nil {
		return err
	}
	req.SpeakerID = id
	for _, f := range []struct {
		name string
		raw  json.RawMessage
		dst  **float32
	}{
		{"noise_scale", aux.NoiseScale, &req.NoiseScale},
		{"length_scale", aux.LengthScale, &req.LengthScale},
		{"noise_w", aux.NoiseW, &req.NoiseW},
	} {
		raw := bytes.TrimSpace(f.raw)
		if isJSONNull(raw) {
			continue
		}
		if raw[0] != '-' && (raw[0] < '0' || raw[0] > '9') {
			return &scaleDtypeError{name: f.name, value: string(raw)}
		}
		v, err := parseScaleNumber(f.name, string(raw))
		if err != nil {
			return err
		}
		*f.dst = v
	}
	return nil
}

// scaleDtypeError reports a scale given as something other than a number
// (docs/spec/inference-input-contract.toml [scales.error_codes]
// wrong-dtype).
type scaleDtypeError struct {
	name  string
	value string
}

func (e *scaleDtypeError) Error() string {
	return fmt.Sprintf("%swrong-dtype (%s=%s, expected a number)", scaleErrorPrefix, e.name, e.value)
}

// parseScaleNumber reads a scale written as a number. Text that is not a
// number is a *scaleDtypeError; a number beyond float32 becomes an infinity,
// which the range check refuses (NaN and infinities are out of range).
func parseScaleNumber(name, text string) (*float32, error) {
	f, err := strconv.ParseFloat(text, 64)
	if err != nil && !errors.Is(err, strconv.ErrRange) {
		return nil, &scaleDtypeError{name: name, value: strconv.Quote(text)}
	}
	v := float32(f)
	return &v, nil
}

// synthesisOptions returns the options of the fields the request gives.
// Absent scale fields are left out, so Voice.Synthesize takes them from the
// config's "inference" section, then the fallback (ResolveSynthesisOptions,
// #1071). An empty language ("language": "" or ?lang=) is no language: the
// model's automatic detection, as when the field is absent.
func (req *synthesizeRequest) synthesisOptions() []SynthesisOption {
	var opts []SynthesisOption
	if req.Language != "" {
		opts = append(opts, WithLanguage(req.Language))
	}
	if req.SpeakerID != nil {
		opts = append(opts, WithSpeakerID(*req.SpeakerID))
	}
	if req.NoiseScale != nil {
		opts = append(opts, WithNoiseScale(*req.NoiseScale))
	}
	if req.LengthScale != nil {
		opts = append(opts, WithLengthScale(*req.LengthScale))
	}
	if req.NoiseW != nil {
		opts = append(opts, WithNoiseW(*req.NoiseW))
	}
	return opts
}

type healthResponse struct {
	Status string `json:"status"`
}

type infoResponse struct {
	NumSpeakers  int               `json:"num_speakers"`
	NumLanguages int               `json:"num_languages"`
	Languages    map[string]int64  `json:"languages,omitempty"`
	Capabilities ModelCapabilities `json:"capabilities"`
	SampleRate   int               `json:"sample_rate"`
}

// NewServer creates a new TTS HTTP server.
func NewServer(voice *Voice, logger *slog.Logger) *Server {
	if logger == nil {
		logger = slog.Default()
	}
	s := &Server{
		voice:  voice,
		logger: logger,
		mux:    http.NewServeMux(),
	}
	s.mux.HandleFunc("/synthesize", s.handleSynthesize)
	s.mux.HandleFunc("/health", s.handleHealth)
	s.mux.HandleFunc("/info", s.handleInfo)
	return s
}

// Handler returns the http.Handler for this server.
func (s *Server) Handler() http.Handler {
	return s.mux
}

// ListenAndServe starts the server on the given address.
func (s *Server) ListenAndServe(addr string) error {
	s.logger.Info("starting TTS server", "addr", addr)
	srv := &http.Server{
		Addr:              addr,
		Handler:           s.mux,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      120 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	return srv.ListenAndServe()
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(healthResponse{Status: "ok"})
}

func (s *Server) handleInfo(w http.ResponseWriter, r *http.Request) {
	cfg := s.voice.Config()
	resp := infoResponse{
		NumSpeakers:  cfg.NumSpeakers,
		NumLanguages: cfg.NumLanguages,
		Languages:    cfg.LanguageIDMap,
		Capabilities: s.voice.Capabilities(),
		SampleRate:   cfg.Audio.SampleRate,
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *Server) handleSynthesize(w http.ResponseWriter, r *http.Request) {
	var req synthesizeRequest
	var err error

	switch r.Method {
	case http.MethodGet:
		req, err = parseSynthesizeQuery(r)
	case http.MethodPost:
		ct := r.Header.Get("Content-Type")
		if !strings.Contains(ct, "application/json") {
			writeError(w, http.StatusUnsupportedMediaType, "Content-Type must be application/json")
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, 1*1024*1024) // 1 MB limit
		err = json.NewDecoder(r.Body).Decode(&req)
	default:
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if err != nil {
		if isContractError(err) {
			// "piper-plus: speaker_id: wrong-dtype (...)": the line itself.
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid request: %v", err))
		return
	}

	if req.Text == "" {
		writeError(w, http.StatusBadRequest, "text is required")
		return
	}

	opts := req.synthesisOptions()

	ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
	defer cancel()

	result, err := s.voice.Synthesize(ctx, req.Text, opts...)
	if err != nil {
		status, msg := synthesisErrorResponse(err)
		if status == http.StatusInternalServerError {
			s.logger.Error("synthesis failed", "error", err, "text_len", len(req.Text))
		}
		writeError(w, status, msg)
		return
	}

	s.logger.Info(
		"synthesized",
		"text_len", len(req.Text),
		"duration", result.Duration,
		"rtf", fmt.Sprintf("%.2f", result.RTF()),
	)

	w.Header().Set("Content-Type", "audio/wav")
	if _, err := result.WriteTo(w); err != nil {
		s.logger.Error("failed to write response", "error", err)
	}
}

// synthesizeOptions builds the synthesis options of a request; see
// synthesizeRequest.synthesisOptions.
func synthesizeOptions(req synthesizeRequest) []SynthesisOption {
	return req.synthesisOptions()
}

// synthesisErrorResponse is the status and error text of a failed synthesis
// (docs/spec/onnx-io-signature.toml [runtime_feed.http]): an error of the
// request's input (speaker_id, language, speaker_embedding, prosody,
// scales) is 400, an error of the model (no float32 "output") 500, both
// with the contract line as the text. Anything else is the generic 500,
// with no ONNX Runtime text in the response. An explicit 0 is a value, not
// "unset": length_scale=0 is rejected, noise_scale=0 and noise_w=0 are
// accepted (docs/spec/inference-input-contract.toml [scales]).
func synthesisErrorResponse(err error) (int, string) {
	var (
		idErr      *JSONLIDError
		langErr    *LanguageCodeError
		embErr     *SpeakerEmbeddingError
		prosodyErr *ProsodyFeaturesError
		scaleErr   *scaleRangeError
		dtypeScale *scaleDtypeError
		missingErr *OutputMissingError
		dtypeErr   *OutputDtypeError
	)
	switch {
	case errors.As(err, &idErr), errors.As(err, &langErr), errors.As(err, &embErr),
		errors.As(err, &prosodyErr), errors.As(err, &scaleErr), errors.As(err, &dtypeScale):
		return http.StatusBadRequest, contractLine(err)
	case errors.Is(err, ErrUnsupportedLang):
		return http.StatusBadRequest, err.Error()
	case errors.As(err, &missingErr), errors.As(err, &dtypeErr):
		return http.StatusInternalServerError, contractLine(err)
	default:
		return http.StatusInternalServerError, "synthesis failed"
	}
}

// contractLine returns the innermost error of err's chain whose text starts
// with "piper-plus: ", else err's own text.
func contractLine(err error) string {
	line := err.Error()
	for e := err; e != nil; e = errors.Unwrap(e) {
		if strings.HasPrefix(e.Error(), "piper-plus: ") {
			line = e.Error()
		}
	}
	return line
}

// isContractError reports whether err's text is a contract line.
func isContractError(err error) bool {
	return strings.HasPrefix(err.Error(), "piper-plus: ")
}

func parseSynthesizeQuery(r *http.Request) (synthesizeRequest, error) {
	q := r.URL.Query()
	req := synthesizeRequest{
		Text:     q.Get("text"),
		Language: q.Get("lang"),
	}

	if q.Has("speaker") {
		// Not an integer: "piper-plus: speaker_id: wrong-dtype"; a negative
		// or too large one: "piper-plus: speaker_id: out-of-range".
		raw := q.Get("speaker")
		if !jsonIntegerLiteral([]byte(raw)) {
			return req, &JSONLIDError{
				Field: "speaker_id", Code: JSONLIDErrWrongDtype,
				Value: strconv.Quote(raw), Want: "want an integer >= 0",
			}
		}
		id, err := parseJSONLID("speaker_id", json.RawMessage(raw))
		if err != nil {
			return req, err
		}
		req.SpeakerID = id
	}
	// A scale that is not a number: "piper-plus: scales: wrong-dtype".
	for _, f := range []struct {
		name string
		dst  **float32
	}{
		{"noise_scale", &req.NoiseScale},
		{"length_scale", &req.LengthScale},
		{"noise_w", &req.NoiseW},
	} {
		if !q.Has(f.name) {
			continue
		}
		v, err := parseScaleNumber(f.name, q.Get(f.name))
		if err != nil {
			return req, err
		}
		*f.dst = v
	}
	return req, nil
}

func writeError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}
