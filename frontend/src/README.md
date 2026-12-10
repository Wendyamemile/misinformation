# Beyond v2 — frontend (Go API)

Replace your existing Next.js `src/` directory with this one. No new npm dependencies. Existing Beyond design, animations, navigation, research metrics and local history are preserved. All five live configurations now call the Go API; the trained weights are no longer in the frontend.

## Configuration

Copy `src/.env.example` to `.env.local` in the **Next.js project root**, beside `package.json` (not inside `src/`). Set `NEXT_PUBLIC_API_URL=http://localhost:8080` for local development. For production set it in Vercel or your host's build environment to the public HTTPS Go API URL, then rebuild/redeploy. It is a public URL, not a secret. No API key is embedded in the browser. Add the frontend's exact origin to the backend's `CORS_ALLOWED_ORIGINS`.

## Run

1. Start the backend with `docker compose up --build -d` from its `backend/` directory.
2. In the existing Next.js project, run `npm run dev`.
3. Visit `http://localhost:3000`. Check the live API status; MiniLM can take time to download on the first start. The TF-IDF model works as soon as Go is ready.

## Contract

- `GET /health`: live API and per-model readiness, polled every 15 seconds.
- `GET /api/models`: available model IDs.
- `POST /api/predict`: `{ "text": "Headline", "model": "tfidf" }`, response includes actual class, real/fake probabilities, model name, and linear contributions for TF-IDF. Other model types explicitly do not provide live word-level explanation; saved SHAP/LIME remain in Research.
- Single, batch, model comparison and What If all use the same API; no local inference fallback.

## Privacy and limitations

Headlines are sent to the Go API, and semantic requests also reach its private Python worker. History stays in localStorage; no database or server-side history is implemented. CORS limits browser origins, not direct clients. Predictions are not independent fact checks. A publicly deployed API needs ingress rate limits and optional authentication according to intended usage.
