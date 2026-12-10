package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"sort"
	"strings"
	"syscall"
	"time"
	"unicode"
	"unicode/utf8"
)

type Model struct {
	Vocab map[string][2]float64 `json:"vocab"`
	Stop  []string              `json:"stop"`
	Bias  float64               `json:"bias"`
	stop  map[string]bool
}
type Contribution struct {
	Term  string  `json:"term"`
	Value float64 `json:"value"`
}
type Prediction struct {
	Text          string         `json:"text"`
	Model         string         `json:"model"`
	Label         string         `json:"label"`
	Real          float64        `json:"real"`
	Fake          float64        `json:"fake"`
	Contributions []Contribution `json:"contributions"`
	Bias          *float64       `json:"bias,omitempty"`
	Matched       *int           `json:"matched,omitempty"`
	TokenCount    *int           `json:"tokenCount,omitempty"`
	Method        string         `json:"method"`
	Source        string         `json:"source"`
}
type Request struct {
	Text  string `json:"text"`
	Model string `json:"model"`
}

var ids = []string{"tfidf", "minilm", "average", "hybrid_text", "hybrid"}

func loadModel(path string) (*Model, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return nil, e
	}
	m := new(Model)
	if e = json.Unmarshal(b, m); e != nil {
		return nil, e
	}
	if len(m.Vocab) != 10000 {
		return nil, fmt.Errorf("unexpected feature count %d", len(m.Vocab))
	}
	m.stop = map[string]bool{}
	for _, s := range m.Stop {
		m.stop[s] = true
	}
	return m, nil
}
func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}
func (m *Model) predict(text string) Prediction {
	// Match Python's dotted-I lowercasing; the classifier is trained for English headlines.
	lower := strings.ToLower(strings.ReplaceAll(text, "İ", "i\u0307"))
	tokens := strings.FieldsFunc(lower, func(r rune) bool { return !(unicode.IsLetter(r) || unicode.IsNumber(r) || r == '_') })
	filtered := make([]string, 0, len(tokens))
	for _, t := range tokens {
		if utf8.RuneCountInString(t) >= 2 && !m.stop[t] {
			filtered = append(filtered, t)
		}
	}
	counts := map[string]int{}
	add := func(t string) {
		if _, ok := m.Vocab[t]; ok {
			counts[t]++
		}
	}
	for i, t := range filtered {
		add(t)
		if i > 0 {
			add(filtered[i-1] + " " + t)
		}
	}
	terms := make([]string, 0, len(counts))
	for t := range counts {
		terms = append(terms, t)
	}
	sort.Strings(terms)
	norm := 0.
	for _, t := range terms {
		x := float64(counts[t]) * m.Vocab[t][0]
		norm += x * x
	}
	norm = math.Sqrt(norm)
	if norm == 0 {
		norm = 1
	}
	cs := make([]Contribution, 0, len(terms))
	logit := m.Bias
	for _, t := range terms {
		v := float64(counts[t]) * m.Vocab[t][0] / norm * m.Vocab[t][1]
		logit += v
		cs = append(cs, Contribution{t, v})
	}
	sort.SliceStable(cs, func(i, j int) bool { return math.Abs(cs[i].Value) > math.Abs(cs[j].Value) })
	f := sigmoid(logit)
	label := "Real"
	if logit > 0 {
		label = "Fake"
	}
	n, k := len(counts), len(filtered)
	return Prediction{text, "tfidf", label, 1 - f, f, cs, &m.Bias, &n, &k, "Exact linear contribution to Fake log-odds", "Go API"}
}
func env(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}
func loadEnv(path string) {
	b, e := os.ReadFile(path)
	if e != nil {
		return
	}
	for _, l := range strings.Split(string(b), "\n") {
		l = strings.TrimSpace(l)
		if l == "" || strings.HasPrefix(l, "#") {
			continue
		}
		k, v, ok := strings.Cut(l, "=")
		k = strings.TrimSpace(k)
		if ok && k != "" {
			if _, exists := os.LookupEnv(k); !exists {
				_ = os.Setenv(k, strings.Trim(strings.TrimSpace(v), "\"'"))
			}
		}
	}
}
func write(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
func fail(w http.ResponseWriter, status int, msg string) {
	write(w, status, map[string]string{"error": msg})
}

type API struct {
	model   *Model
	worker  string
	client  *http.Client
	origins map[string]bool
	slots   chan struct{}
}

func (a *API) workerReady(ctx context.Context) bool {
	if a.worker == "" {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, e := http.NewRequestWithContext(ctx, "GET", a.worker+"/health", nil)
	if e != nil {
		return false
	}
	res, e := a.client.Do(req)
	if e != nil {
		return false
	}
	defer res.Body.Close()
	return res.StatusCode == 200
}
func (a *API) predict(ctx context.Context, r Request) (Prediction, error) {
	base := a.model.predict(r.Text)
	if r.Model == "tfidf" {
		return base, nil
	}
	if a.worker == "" {
		return Prediction{}, fmt.Errorf("Semantic worker is not configured")
	}
	body, _ := json.Marshal(map[string]any{"text": r.Text, "model": r.Model, "tfidf_fake": base.Fake})
	req, e := http.NewRequestWithContext(ctx, "POST", a.worker+"/predict", strings.NewReader(string(body)))
	if e != nil {
		return Prediction{}, e
	}
	req.Header.Set("Content-Type", "application/json")
	res, e := a.client.Do(req)
	if e != nil {
		return Prediction{}, e
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return Prediction{}, fmt.Errorf("semantic worker returned HTTP %d", res.StatusCode)
	}
	var p struct {
		Fake *float64 `json:"fake"`
	}
	if e = json.NewDecoder(io.LimitReader(res.Body, 65536)).Decode(&p); e != nil {
		return Prediction{}, e
	}
	if p.Fake == nil || *p.Fake < 0 || *p.Fake > 1 || math.IsNaN(*p.Fake) {
		return Prediction{}, fmt.Errorf("invalid worker probability")
	}
	f := *p.Fake
	label := "Real"
	if f > 0.5 || (f == 0.5 && r.Model != "minilm") {
		label = "Fake"
	}
	return Prediction{Text: r.Text, Model: r.Model, Label: label, Real: 1 - f, Fake: f, Contributions: []Contribution{}, Method: "Live feature attribution is not available for this model", Source: "Go API / Python ML worker"}, nil
}
func (a *API) cors(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		origin := r.Header.Get("Origin")
		w.Header().Add("Vary", "Origin")
		if origin != "" {
			if !a.origins[origin] {
				fail(w, 403, "Origin is not allowed")
				return
			}
			w.Header().Set("Access-Control-Allow-Origin", origin)
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
			w.Header().Set("Access-Control-Max-Age", "600")
		}
		if r.Method == "OPTIONS" {
			w.WriteHeader(204)
			return
		}
		next.ServeHTTP(w, r)
	})
}
func (a *API) handler() http.Handler {
	m := http.NewServeMux()
	m.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		ready := a.workerReady(r.Context())
		models := map[string]bool{"tfidf": true}
		for _, id := range ids[1:] {
			models[id] = ready
		}
		write(w, 200, map[string]any{"status": "ok", "models": models, "semantic_worker_ready": ready})
	})
	m.HandleFunc("GET /api/models", func(w http.ResponseWriter, r *http.Request) {
		ready := a.workerReady(r.Context())
		models := map[string]bool{"tfidf": true}
		for _, id := range ids[1:] {
			models[id] = ready
		}
		write(w, 200, map[string]any{"models": models})
	})
	m.HandleFunc("POST /api/predict", func(w http.ResponseWriter, r *http.Request) {
		r.Body = http.MaxBytesReader(w, r.Body, 16384)
		var in Request
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if e := dec.Decode(&in); e != nil {
			fail(w, 400, "Invalid JSON request")
			return
		}
		if dec.Decode(new(any)) != io.EOF {
			fail(w, 400, "Expected a single JSON object")
			return
		}
		in.Text = strings.TrimSpace(in.Text)
		if in.Text == "" || utf8.RuneCountInString(in.Text) > 2000 {
			fail(w, 400, "Headline must contain 1–2000 characters")
			return
		}
		if in.Model == "" {
			in.Model = "tfidf"
		}
		valid := false
		for _, id := range ids {
			valid = valid || in.Model == id
		}
		if !valid {
			fail(w, 400, "Unknown model")
			return
		}
		if in.Model != "tfidf" {
			select {
			case a.slots <- struct{}{}:
				defer func() { <-a.slots }()
			default:
				fail(w, 429, "Model worker is busy; retry shortly")
				return
			}
		}
		start := time.Now()
		log.Printf("[PREDICT] model=%s origin=%q", in.Model, r.Header.Get("Origin"))
		p, e := a.predict(r.Context(), in)
		if e != nil {
			log.Printf("inference %s: %v", in.Model, e)
			fail(w, 503, "Semantic model unavailable; check worker health or select TF-IDF")
			return
		}
		log.Printf("[PREDICT] status=200 model=%s source=%q label=%s real=%.4f fake=%.4f duration=%s", p.Model, p.Source, p.Label, p.Real, p.Fake, time.Since(start))
		write(w, 200, p)
	})
	return a.cors(m)
}
func main() {
	loadEnv(".env")
	model, e := loadModel(env("TFIDF_MODEL_PATH", "models/tfidf.json"))
	if e != nil {
		log.Fatal(e)
	}
	origins := map[string]bool{}
	for _, o := range strings.Split(env("CORS_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"), ",") {
		o = strings.TrimSuffix(strings.TrimSpace(o), "/")
		if o != "" {
			origins[o] = true
		}
	}
	a := &API{model: model, worker: strings.TrimRight(env("ML_WORKER_URL", ""), "/"), client: &http.Client{Timeout: 55 * time.Second}, origins: origins, slots: make(chan struct{}, 4)}
	srv := &http.Server{Addr: ":" + env("PORT", "8080"), Handler: a.handler(), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 10 * time.Second, WriteTimeout: 65 * time.Second, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 16384}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		c, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(c)
	}()
	log.Printf("Beyond Go API on %s", srv.Addr)
	if e = srv.ListenAndServe(); e != nil && e != http.ErrServerClosed {
		log.Fatal(e)
	}
}
