# Beyond v2 — Go API + private ML worker

Production-oriented inference runtime for the original Beyond research. Go exposes the public HTTP API, runs the trained TF-IDF + Logistic Regression model natively, and forwards semantic requests to a private Python worker. The worker runs the original MiniLM classifier and two XGBoost models with the same feature order and averaging rule as the research notebooks. No retraining, random scores, browser-side model or LLM service is required.

The `models/` folder contains exports of the original trained model parameters. `RESEARCH.md` is the original research README. Keep your original research archive for training data, notebooks and pickle files; those large files are not required by this runtime. The pretrained all-MiniLM-L6-v2 encoder is downloaded separately on first startup and cached. The original notebook did not record a model revision, so byte-for-byte reproduction of the original encoder cannot be guaranteed.

## Quick start — Docker (recommended)

```sh
cd backend
# .env already contains local development settings; edit as needed.
docker compose up --build -d
docker compose logs -f worker
```

Go becomes available independently of MiniLM. The worker downloads its encoder on first start (network and disk space needed). Check `curl http://localhost:8080/health` for per-model readiness. The worker is not published to the host. A Mac with Apple Silicon or Linux server can run CPU inference; allow sufficient memory and disk space for PyTorch and the encoder. Docker builds and first model download require internet.

## Run natively without Docker

Go 1.23+, Python 3.11, and internet for Python packages and encoder are required for all five models. TF-IDF alone needs only Go.

Terminal 1 (from `backend/`):

```sh
python3.11 -m venv .venv
source .venv/bin/activate
# macOS: pip install torch==2.6.0
# Linux CPU: pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch==2.6.0
pip install -r worker/requirements.txt
uvicorn worker.app:app --host 127.0.0.1 --port 8001 --workers 1
```

Terminal 2 (from `backend/`):

```sh
go run .
```

Go reads `.env` automatically; existing exported environment variables take precedence. The native Python worker uses its default encoder or the `MINILM_MODEL` environment variable if exported. For TF-IDF only, skip terminal 1; semantic routes return 503 rather than inventing a prediction.

## Environment

Local `.env` is included and has no secrets. Production example (replace domains with your actual domains):

```dotenv
PORT=8080
CORS_ALLOWED_ORIGINS=https://beyond.example.com,https://www.beyond.example.com
ML_WORKER_URL=http://worker:8001
TFIDF_MODEL_PATH=models/tfidf.json
MINILM_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Compose sets the internal worker URL and container port automatically. For native hosting, keep `ML_WORKER_URL=http://127.0.0.1:8001`. The browser origin must exactly match scheme, domain and port, without a path. For Vercel preview deployments add the actual preview origin if needed. Do not use `*` as the allowlist. Configure HTTPS on the public API with your hosting provider/reverse proxy; the Go service listens on HTTP internally.

In your existing Next.js project's root `.env.local` (or Vercel Environment Variables):

```dotenv
NEXT_PUBLIC_API_URL=http://localhost:8080
```

For production set `NEXT_PUBLIC_API_URL=https://api.example.com` and redeploy the frontend. The frontend archive includes `src/.env.example` as a reference only. `NEXT_PUBLIC_` variables are build-time and public. Never put secrets in them.

## API

```sh
curl http://localhost:8080/health
curl http://localhost:8080/api/models
curl -X POST http://localhost:8080/api/predict \
  -H 'Content-Type: application/json' \
  -H 'Origin: http://localhost:3000' \
  -d '{"text":"NASA announces new mission to explore the Moon","model":"tfidf"}'
```

Model IDs: `tfidf`, `minilm`, `average`, `hybrid_text`, `hybrid`. `GET /health` returns `status`, `models` readiness map, and `semantic_worker_ready`. Inference returns `{text, model, label, real, fake, contributions, method, source}` with optional TF-IDF `bias`, `matched`, `tokenCount`. Probabilities are fractions from zero to one. `contributions` are real signed linear log-odds contributions for TF-IDF; other models return an empty list and an honest explanation status. Saved SHAP and LIME artifacts remain in the frontend research page.

HTTP 400 invalid input, 403 origin not allowed, 429 semantic capacity reached, 503 worker unavailable. Requests are bounded to 2,000 characters and 16 KiB JSON. Worker has bounded concurrency and network timeouts. Batch and comparison are orchestrated by the frontend using this endpoint.

## Deployment / security

Deploy the frontend on Vercel (or any Next.js host) and run this backend as a long-lived container service on a Docker-compatible host. This is **not** a Vercel Functions package: the private Python worker loads a large model and stays running. Keep port 8001 private, configure HTTPS and ingress rate limits on the public API, and add authentication if access should be restricted. CORS controls browsers; it does not authenticate direct HTTP clients. No server-side history/database is implemented. No secret key in the browser. Do not log user headlines in your proxy if not needed.

## Verification

`go test -v ./...` checks the six saved research examples, exact contribution summation, CORS, validation, health, failure handling and the Go-to-worker contract (with a mock worker). Original XGBoost pickle predictions and exported Booster predictions were compared on synthetic feature vectors. Python syntax and frontend JSX syntax checked. Full MiniLM startup / Docker build / Next.js build were not executed in the generation environment; pretrained encoder and frontend dependencies were unavailable. Run the actual health and prediction smoke tests after deployment.
