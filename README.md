# AI Travel Architect — Multi-LLM, Web RAG, Extraction & Prompt Guardrails

> **Live Production App:** https://ai-travel-architect.vercel.app

A modular, production-ready AI travel planner combining **strict prompt & SSRF guardrails**, **multi-source Web + Wikivoyage + JSON-LD extraction**, **multi-LLM synthesis with automatic failover**, **interactive itinerary refinement**, **Docker**, and **GitHub Actions CI/CD**.

---

## Key Capabilities

- **Multi-LLM Synthesis with Automatic Failover (`src/core/llm.py`)**:
  - Supports **Anthropic Claude** (`claude-sonnet-4-20250514`), **OpenAI / OpenAI-compatible** (`gpt-4o-mini`, plus custom `OPENAI_BASE_URL` for OpenRouter, Vercel AI Gateway, Azure, or Ollama), **Google Gemini** (`gemini-3.1-flash-lite` → `gemini-flash-lite-latest` with native JSON MIME), and **Groq** (`openai/gpt-oss-120b` → `openai/gpt-oss-20b` → `qwen/qwen3.8-27b`).
  - Smart retry on transient 5xx/rate-limit errors, immediate skip on permanent billing/quota 429s, secret-redacted failover notices, and token/latency telemetry (`llm_meta`).
  - Works out of the box with **zero API keys** via grounded **Web Research Mode** (Wikivoyage + DuckDuckGo + `wttr.in`).
- **Multi-Source Live Extraction & In-Memory RAG (`src/core/scraping.py`, `wikivoyage.py`, `extraction.py`, `rag.py`)**:
  - Live search cascade: **Tavily → Bing → Google CSE → DuckDuckGo**, executed concurrently with **Wikivoyage MediaWiki structured extraction** (`Districts`, `See`, `Do`, `Eat`, `Drink`, `Sleep`).
  - SSRF-protected parallel scraper prioritizing `<main>` / `<article>` content, **JSON-LD structured entities** (`TouristAttraction`, `Restaurant`, `Hotel`), **FX-to-INR price signals**, and pure-Python BM25 + TF-IDF cosine retrieval with bounded thread-safe **TTL caching**.
- **Strict Input & Output Guardrails (`src/core/guardrails.py`, `synthesizer.py`)**:
  - Validates bounds (`1–21` days, `₹1,000–₹10,00,00,000`), blocks prompt-injection / XSS payloads, enforces exact day count, eliminates placeholders and cross-slot attraction duplicates, and reconciles all INR item totals (`stay + food_local_transport + activities == day total`, `sum(days) == estimated_total_cost`).
- **Reactive Web UI (`public/`)**:
  - Dynamically syncs the **Planning Engine** selector, clickable provider pills, live engine banner, and submit button with active `/api/health` API keys and default models.
  - Includes **Explore Destination Intel**, **Interactive Itinerary Refinement** with preset chips, **Engine Failover Notice**, **Copy Markdown**, **Download JSON**, **Print / Save PDF**, and **Recent Plans** (`localStorage`).

---

## Modular Architecture

```text
api/
├── index.py                  # FastAPI app factory, middleware & Vercel entrypoint (api.index:app)
├── schemas.py                # Pydantic request contracts
└── routes/
    ├── system.py             # /api/health, /api/recommendations, /api/weather, /api/validate
    └── planner.py            # /api/extract, /api/plan, /api/plan/refine

src/
├── planner.py                # Backwards-compatible public facade
└── core/
    ├── config.py             # Constants, provider aliases, FX rates & readiness checks
    ├── cache.py              # Thread-safe bounded LRU TTLCache (weather, search, Wikivoyage)
    ├── guardrails.py         # Input, prompt-injection, SSRF, JSON & INR guardrails
    ├── rag.py                # Pure-Python BM25 + TF-IDF cosine RAG retriever
    ├── scraping.py           # Search cascade (Tavily/Bing/Google/DDG), SSRF scraper & JSON-LD
    ├── wikivoyage.py         # Wikivoyage structured parser, weather, entities & INR signals
    ├── extraction.py         # Dynamic context retrieval & destination intelligence orchestration
    ├── llm.py                # Anthropic, OpenAI/compatible, Gemini & Groq synthesis with fallback
    ├── synthesizer.py        # Deterministic synthesis, recommendations & output reconciliation
    └── orchestrator.py       # Multi-agent generation & interactive refinement workflows

public/
├── index.html                # Dark-mode responsive UI with reactive provider sync
├── styles.css                # Layout, status pills, provider banners & print/PDF rules
├── favicon.svg               # Vector app icon
├── app.js                    # State controller & event handlers
└── js/
    ├── api.js                # REST client, localStorage history & Markdown export
    └── render.js             # Dynamic provider UI, intel cards & itinerary renderer

tests/
└── test_pipeline.py          # 34 unit, guardrail, extraction, LLM & FastAPI endpoint tests

.github/workflows/
├── ci.yml                    # Syntax, config, pytest & Docker container smoke test
└── deploy.yml                # Automated Vercel Preview & Production CD

Dockerfile                    # Multi-stage non-root Python 3.12-slim container + HEALTHCHECK
docker-compose.yml            # One-command container orchestration
vercel.json                   # Vercel function duration, exclusions & security headers
pyproject.toml                # Python metadata, Vercel entrypoint & pytest config
```

---

## API Endpoints (`api/index.py`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, active LLM/search providers, default models, cache metrics & UI options |
| `GET` | `/api/recommendations` | Curated trip recommendations for a given `origin` |
| `GET` | `/api/weather` | Cached live weather & advisories for `destination` |
| `POST` | `/api/validate` | Fast input & prompt-injection guardrail pre-check |
| `POST` | `/api/extract` | Standalone destination extraction (zones, landmarks, dining, hotels, INR price signals, sources) |
| `POST` | `/api/plan` | Full multi-agent Web RAG + Multi-LLM + Guardrail itinerary generation |
| `POST` | `/api/plan/refine` | Interactive refinement of an existing itinerary with guardrail re-verification |

Every response includes `X-Request-ID` and `X-Process-Time-Ms` headers for observability.

---

## Environment Variables (`.env`)

Copy `.env.example` to `.env` and add any subset of keys (all optional; zero keys defaults to live Wikivoyage + DuckDuckGo Web Research Mode):

| Variable | Provider | Default Model |
| --- | --- | --- |
| `GEMINI_API_KEY` | Google Gemini | `gemini-3.1-flash-lite` |
| `GROQ_API_KEY` | Groq | `openai/gpt-oss-120b` |
| `OPENAI_API_KEY` | OpenAI / Compatible (`OPENAI_BASE_URL`) | `gpt-4o-mini` |
| `ANTHROPIC_API_KEY` | Anthropic Claude | `claude-sonnet-4-20250514` |
| `TAVILY_API_KEY` | Tavily live web search *(optional)* | — |
| `GOOGLE_API_KEY` + `GOOGLE_CSE_ID` | Google Programmable Search *(optional)* | — |
| `BING_SEARCH_V7_SUBSCRIPTION_KEY` | Bing Web Search *(optional)* | — |

---

## Run with Docker

```bash
# Build and start with Docker Compose
docker compose up --build -d

# Or build and run directly
docker build -t ai-travel-architect .
docker run -p 8000:8000 --env-file .env ai-travel-architect
```

Open `http://127.0.0.1:8000`.

---

## Run Locally

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn api.index:app --reload --port 8000
```

Open `http://127.0.0.1:8000` (Web UI) or `http://127.0.0.1:8000/docs` (Interactive OpenAPI docs).

### CLI & Streamlit Interfaces

```bash
# CLI — full itinerary
python cli_app.py --origin "Pune, India" --destination "Kyoto, Japan" --days 3 --budget 150000 --interests Food History

# CLI — destination extraction only
python cli_app.py --origin "Pune, India" --destination "Kyoto, Japan" --extract-only

# Streamlit (optional; requires requirements-local.txt)
streamlit run app.py
```

---

## Deploy to Vercel & CI/CD

- **Live Production URL:** https://ai-travel-architect.vercel.app
- **Vercel Deployment:** Automatically configured via `pyproject.toml` (`entrypoint = "api.index:app"`), `vercel.json`, `requirements.txt`, and `public/`. Import `.env` under **Project Settings → Environment Variables** to enable LLM synthesis in production.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Runs Python syntax & config checks, `pytest -v` (`34` tests), and a full Docker build + container health/route smoke test on every push and PR.
- **GitHub Actions CD (`.github/workflows/deploy.yml`):** Deploys Vercel Previews on pull requests and Production on `main` when `VERCEL_TOKEN`, `VERCEL_ORG_ID`, and `VERCEL_PROJECT_ID` repository secrets are configured.

---

## Run Tests

```bash
pip install pytest httpx
pytest -v
```
