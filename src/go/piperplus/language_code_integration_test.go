//go:build integration

package piperplus

import (
	"bytes"
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestHandler_EmptyLanguage_EndToEnd: with the test model, the HTTP server
// answers "language": "" (POST) and ?lang= (GET) like a request without a
// language: 200 and the same audio. An unmapped code is still a 400.
func TestHandler_EmptyLanguage_EndToEnd(t *testing.T) {
	modelPath := testModelPath(t)
	v, err := LoadVoice(context.Background(), modelPath,
		WithLogger(slog.New(slog.NewTextHandler(io.Discard, nil))))
	if err != nil {
		t.Fatalf("LoadVoice: %v", err)
	}
	defer v.Close()
	s := NewServer(v, slog.New(slog.NewTextHandler(io.Discard, nil)))

	serve := func(req *http.Request) *httptest.ResponseRecorder {
		t.Helper()
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, req)
		return w
	}
	post := func(body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/synthesize", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		return serve(req)
	}
	const det = `"noise_scale":0,"noise_w":0`

	none := post(`{"text":"hola",` + det + `}`)
	if none.Code != http.StatusOK {
		t.Fatalf("no language: %d %s", none.Code, none.Body.String())
	}
	empty := post(`{"text":"hola","language":"",` + det + `}`)
	if empty.Code != http.StatusOK {
		t.Fatalf(`"language": "": %d %s`, empty.Code, empty.Body.String())
	}
	if !bytes.Equal(none.Body.Bytes(), empty.Body.Bytes()) {
		t.Error(`"language": "" answered different audio from no language`)
	}
	get := serve(httptest.NewRequest(http.MethodGet, "/synthesize?text=hola&lang=&noise_scale=0&noise_w=0", nil))
	if get.Code != http.StatusOK {
		t.Fatalf("?lang=: %d %s", get.Code, get.Body.String())
	}
	if !bytes.Equal(none.Body.Bytes(), get.Body.Bytes()) {
		t.Error("?lang= answered different audio from no language")
	}

	if w := post(`{"text":"hola","language":"de"}`); w.Code != http.StatusBadRequest {
		t.Errorf(`"language": "de": %d, want 400 (%s)`, w.Code, w.Body.String())
	}
}
