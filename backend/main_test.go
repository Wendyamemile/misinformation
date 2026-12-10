package main

import (
	"encoding/csv"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"testing"
)

func makeAPI(t *testing.T) *API {
	t.Helper()
	m, e := loadModel("models/tfidf.json")
	if e != nil {
		t.Fatal(e)
	}
	return &API{model: m, origins: map[string]bool{"http://localhost:3000": true}, slots: make(chan struct{}, 4), client: http.DefaultClient}
}
func TestSavedPredictions(t *testing.T) {
	a := makeAPI(t)
	f, e := os.Open("models/demo_test_results.csv")
	if e != nil {
		t.Fatal(e)
	}
	defer f.Close()
	rows, e := csv.NewReader(f).ReadAll()
	if e != nil {
		t.Fatal(e)
	}
	for _, r := range rows[1:] {
		p := a.model.predict(r[0])
		want, _ := strconv.ParseFloat(r[3], 64)
		if p.Label != r[1] || math.Abs(p.Fake*100-want) > .005001 {
			t.Errorf("%q got %s %.4f want %s %s", r[0], p.Label, p.Fake*100, r[1], r[3])
		}
		sum := *p.Bias
		for _, c := range p.Contributions {
			sum += c.Value
		}
		if math.Abs(sigmoid(sum)-p.Fake) > 1e-12 {
			t.Fatal("feature contributions do not sum")
		}
	}
}
func TestHTTP(t *testing.T) {
	a := makeAPI(t)
	h := a.handler()
	for _, x := range []struct {
		method, path, origin, body string
		code                       int
	}{{"OPTIONS", "/api/predict", "http://localhost:3000", "", 204}, {"POST", "/api/predict", "https://evil.example", `{"text":"hello"}`, 403}, {"POST", "/api/predict", "http://localhost:3000", `{"text":"NASA announces new mission to explore the Moon","model":"tfidf"}`, 200}, {"POST", "/api/predict", "", `{"text":""}`, 400}, {"POST", "/api/predict", "", `{"text":"hello","model":"minilm"}`, 503}, {"GET", "/health", "", "", 200}} {
		r := httptest.NewRequest(x.method, x.path, strings.NewReader(x.body))
		r.Header.Set("Origin", x.origin)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != x.code {
			t.Fatalf("%+v got %d: %s", x, w.Code, w.Body.String())
		}
		if x.origin == "http://localhost:3000" && w.Header().Get("Access-Control-Allow-Origin") != x.origin {
			t.Fatal("CORS header missing")
		}
		if x.method == "POST" && x.code == 200 {
			var p Prediction
			if json.Unmarshal(w.Body.Bytes(), &p) != nil || p.Source != "Go API" || len(p.Contributions) == 0 {
				t.Fatal("invalid prediction response")
			}
		}
	}
}
func TestWorkerContract(t *testing.T) {
	a := makeAPI(t)
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(200)
			return
		}
		var in struct {
			Text, Model string
			Fake        float64 `json:"tfidf_fake"`
		}
		if json.NewDecoder(r.Body).Decode(&in) != nil || in.Model != "hybrid" || in.Fake <= 0 || in.Fake >= 1 {
			t.Error("invalid worker request")
		}
		_, _ = w.Write([]byte(`{"fake":0.7}`))
	}))
	defer mock.Close()
	a.worker = mock.URL
	w := httptest.NewRecorder()
	a.handler().ServeHTTP(w, httptest.NewRequest("POST", "/api/predict", strings.NewReader(`{"text":"NASA mission","model":"hybrid"}`)))
	if w.Code != 200 {
		t.Fatal(w.Code, w.Body.String())
	}
	var p Prediction
	_ = json.Unmarshal(w.Body.Bytes(), &p)
	if p.Fake != 0.7 || p.Label != "Fake" || p.Contributions == nil {
		t.Fatal(p)
	}
}
