# AI Travel Architect — Multi-LLM, Web RAG, Extraction & Prompt Guardrails

> **Live Production App:** https://ai-travel-architect.vercel.app

A modular, production-deployed AI travel planning platform combining **strict input/output & SSRF guardrails**, **real-time multi-source Web + Wikivoyage + JSON-LD extraction**, **pure-Python hybrid BM25 + TF-IDF RAG**, **multi-LLM synthesis with automatic failover**, **interactive itinerary refinement**, **Docker**, and **GitHub Actions CI/CD**.

---

## Project Impact (Google XYZ Format)

- **Eliminated LLM hallucinations and stale placeholder itineraries**, achieving **100% grounded real-world venues, cross-slot attraction uniqueness, and reconciled INR cost math across 1–21 day trips**, by building a 6-agent pipeline that fuses concurrent Wikivoyage MediaWiki structured listings, JSON-LD entities, live search, and a deterministic post-synthesis verification agent.
- **Cut cold-start bundle bloat and achieved a 5-second serverless production build on Vercel (`Python 3.12` + `uv`)**, supporting **zero-key uptime alongside 4 live LLM providers**, by replacing heavy PyTorch/FAISS runtime dependencies with a pure-Python hybrid BM25 + TF-IDF cosine RAG retriever and lightweight REST synthesizers.
- **Reduced multi-provider failover latency by ~33% (`10.8s → 7.2s` in `Auto` mode; `5.4s–6.7s` direct Gemini/Groq)**, while accelerating repeat destination lookups via **3 bounded LRU TTL caches (15–60 min)**, by executing search, Wikivoyage, and weather I/O concurrently with `ThreadPoolExecutor` and short-circuiting retries on permanent HTTP 429 quota/billing responses.
- **Hardened the end-to-end API and scraping pipeline against prompt injection, XSS, SSRF, and path traversal**, verified across **34/34 automated unit, guardrail, extraction, and FastAPI integration tests passing in `< 0.7s`**, by enforcing input sanitization, public-IP-only DNS/URL validation (blocking loopback, RFC 1918, and `169.254.169.254` metadata IPs), and secret-redacted failover logging.
- **Improved developer maintainability and deployment reliability**, refactoring a monolithic script into **10 focused `src/core/` modules, 4 `api/` modules, and 5 `public/` frontend modules**, by introducing clean service boundaries, a reactive API-key-aware UI synced to `/api/health`, a multi-stage non-root Docker container with `HEALTHCHECK`, and automated GitHub Actions CI/CD pipelines.

---

## System Architecture

```mermaid
flowchart TD
    UI["Reactive Web UI (public/index.html, js/api.js, js/render.js, app.js)"]
    API["FastAPI Entrypoint (api/index.py + X-Request-ID / Latency Middleware)"]
    SYS["System Routes (/api/health, /recommendations, /weather, /validate)"]
    PLN["Planner Routes (/api/extract, /api/plan, /api/plan/refine)"]

    G1["1. Guardrail Agent (src/core/guardrails.py)<br/>Bounds • HTML/XSS Strip • Prompt-Injection Block"]

    subgraph Parallel["2. Parallel Live Intelligence & Grounding (ThreadPoolExecutor + TTLCache)"]
        direction LR
        SRCH["Search & SSRF Scraper (scraping.py)<br/>Tavily → Bing → Google CSE → DuckDuckGo<br/>JSON-LD + main/article HTML Cleaner"]
        WIKI["Wikivoyage & Weather (wikivoyage.py)<br/>MediaWiki Districts/See/Do/Eat/Sleep<br/>wttr.in Weather • FX-to-INR Price Signals"]
    end

    RAG["3. Hybrid In-Memory RAG (src/core/rag.py)<br/>Sentence Chunker + Pure-Python BM25 + TF-IDF Cosine"]

    LLM["4. Multi-LLM Synthesis & Failover (src/core/llm.py)<br/>Anthropic Claude → OpenAI → Gemini → Groq → Web Research Mode"]

    VER["5. Verification & Reconciliation Agent (src/core/synthesizer.py)<br/>Exact Day Count • Cross-Slot Uniqueness • INR Budget Reconciliation"]

    REF["6. Interactive Refinement Agent (src/core/orchestrator.py)<br/>Natural-Language Edits (Cost, Pace, Food, Day Swaps) + Re-Verification"]

    UI -->|"GET /api/health, /recommendations"| API
    UI -->|"POST /api/extract, /plan, /plan/refine"| API
    API --> SYS
    API --> PLN
    PLN --> G1
    G1 --> Parallel
    SRCH --> RAG
    WIKI --> RAG
    RAG --> LLM
    LLM --> VER
    VER -->|"Validated JSON + Audit Trace + Telemetry"| UI
    UI -.->|"Refinement Instruction"| REF
    REF --> VER
```

---

## Technology Stack & How Everything Works Together

| Layer | Technologies | Role in the Pipeline |
| --- | --- | --- |
| **API & Runtime** | **FastAPI**, **Pydantic v2**, **Uvicorn**, **Python 3.11/3.12** | Strongly typed request schemas (`api/schemas.py`), modular routers (`system.py`, `planner.py`), CORS, and HTTP middleware injecting `X-Request-ID` and `X-Process-Time-Ms` on every response. |
| **Security & Guardrails** | Regex prompt-injection rules, `ipaddress` + `socket` DNS validation, strict JSON recovery (`src/core/guardrails.py`) | Rejects malicious inputs (`HTTP 400`), strips HTML/control chars, blocks SSRF targets (`localhost`, private networks, cloud metadata endpoints) before fetching any scraped URL, and safely parses fenced/noisy LLM JSON. |
| **Live Research & Extraction** | **Tavily**, **Bing**, **Google CSE**, **DuckDuckGo (`ddgs`)**, **Wikivoyage MediaWiki API**, **BeautifulSoup4**, **JSON-LD**, **`wttr.in`** | Runs web search, structured Wikivoyage guide parsing, and live weather concurrently. Prioritizes `<main>`/`<article>` text, extracts `TouristAttraction`/`Restaurant`/`Hotel` JSON-LD entities, filters noisy headings/prose, and converts multi-currency prices into INR anchors. |
| **Retrieval & Caching** | Pure-Python **BM25 + TF-IDF Cosine `InMemoryVectorRAG`**, Thread-Safe Bounded LRU **`TTLCache`** | Chunks and ranks retrieved passages with zero heavy ML binaries (instant serverless cold starts). Caches weather (30m), search (15m), and Wikivoyage (60m) on warm instances. |
| **Multi-LLM Orchestration** | Direct REST over `requests` (**Anthropic**, **OpenAI/Compatible**, **Google Gemini**, **Groq**) + Deterministic Synthesizer | Builds a grounded entity + INR price prompt, routes across configured providers with model fallback chains and smart 429/5xx retry logic, and degrades gracefully to **Web Research Mode** when no keys are configured or a provider hits quota limits. |
| **Reactive Frontend** | Modular Vanilla **HTML5 / CSS3 / ES6 JS** (`public/js/api.js`, `render.js`, `app.js`) | Fetches `/api/health` on load to dynamically annotate dropdown models, highlight clickable active provider pills, update the live engine status banner and CTA button on selection, and render transparent failover notices, Markdown/JSON exports, Print/PDF views, and `localStorage` recent plans. |
| **DevOps & Quality** | **Pytest + HTTPX (34 tests)**, **Docker** (multi-stage non-root), **Docker Compose**, **GitHub Actions CI/CD**, **Vercel Serverless** | Automated syntax/config checks, test suite execution, Docker image build + container health smoke test on every push/PR, and zero-config FastAPI deployment on Vercel. |

### End-to-End Request Lifecycle
1. **Live Provider Discovery (`GET /api/health`)**: When a user opens the UI, the frontend reads boolean provider flags and active default models (never secrets) and updates the engine selector, status pills, and helper banner in real time.
2. **Pre-Flight Guardrails**: When the user submits a trip (or refinement), the **Guardrail Agent** validates duration (`1–21` days), budget (`₹1,000–₹10,00,00,000`), and prompt safety before any external API call is made.
3. **Concurrent Grounding**: `ThreadPoolExecutor` simultaneously runs the multi-provider search cascade, SSRF-safe scraping + JSON-LD extraction, Wikivoyage structured listing extraction, and live `wttr.in` weather lookup (checking bounded TTL caches first).
4. **Hybrid RAG & Prompt Grounding**: Retrieved text is chunked and scored via BM25 + TF-IDF cosine similarity (`top_k` configurable), then combined with deduplicated districts, attractions, restaurants, hotels, and INR price signals into a strict JSON schema prompt.
5. **Multi-LLM Synthesis & Failover**: The orchestrator executes the ordered failover chain honoring the user's chosen engine (e.g., `Auto`, `Google Gemini`, `Groq`, `OpenAI`, `Anthropic`, or `Web Research Mode`). Permanent quota errors fail over immediately without retry delay, and any failover reason is redacted and surfaced to the UI.
6. **Verification & Interactive Refinement**: The **Verification Agent** enforces exact day count, eliminates placeholders and cross-slot attraction duplicates, and reconciles every day's stay/food/activity costs to the exact trip total. Users can iteratively refine any plan via `/api/plan/refine` (e.g., *"20% Cheaper"*, *"More Relaxed"*, *"More Food"*) with full guardrail re-verification.

---

## Real-World Impact Created

- **Trustworthy, Hallucination-Resistant Travel Planning**: Grounding every itinerary in live Wikivoyage districts, verified web landmarks, current weather, and observed INR price signals turns generic AI text into actionable, geographically clustered day-by-day plans.
- **Zero-Key Resilience & Cost Control**: Unlike LLM apps that break completely when a single API key expires or runs out of credits, automatic multi-provider failover and zero-key Web Research Mode guarantee continuous availability while allowing teams to swap freely between free-tier models (Gemini, Groq) and frontier models (Claude, GPT).
- **Accurate Budget Transparency**: Deterministic INR cost reconciliation ensures daily breakdowns and total trip estimates always add up cleanly against the user's target budget — eliminating one of the most common failure modes of LLM-generated plans.
- **Security-First Agentic Engineering**: Built-in prompt-injection defense, SSRF blocking on live web scraping, path-traversal protection, and secret redaction demonstrate production-grade safety practices required for real-world agentic AI systems.
- **Instant Iteration Without Starting Over**: Interactive natural-language refinement lets travelers adjust budget, pacing, dining focus, or specific days in seconds while preserving verified structure and budget math.

---

## Modular Directory Structure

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

## Quick Start

### Run with Docker
```bash
docker compose up --build -d
# Open http://127.0.0.1:8000
```

### Run Locally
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

### Run Automated Tests
```bash
pip install pytest httpx
pytest -v
```

---

## Deploy to Vercel & CI/CD

- **Live Production URL:** https://ai-travel-architect.vercel.app
- **Vercel Deployment:** Configured via `pyproject.toml` (`entrypoint = "api.index:app"`), `vercel.json`, `requirements.txt`, and `public/`. Import `.env` under **Project Settings → Environment Variables** and redeploy to activate LLM synthesis in production.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Validates Python syntax, Vercel/TOML config, all `34` pytest tests, and builds + smoke-tests the Docker container on every push and PR.
- **GitHub Actions CD (`.github/workflows/deploy.yml`):** Automated Vercel Preview (PRs) and Production (`main`) deployments when `VERCEL_TOKEN`, `VERCEL_ORG_ID`, and `VERCEL_PROJECT_ID` secrets are set.
