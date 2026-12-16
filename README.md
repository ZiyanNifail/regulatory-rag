# RegRadar: hybrid-search RAG over US federal regulations

Ask what new US rules mean for a business and get a cited answer drawn from the latest Federal Register rules and proposed rules. Built for compliance, legal-ops and fintech teams that need to track regulatory change without reading hundreds of pages a week.

> "Which agencies proposed changes to anti-money laundering requirements?" → a short brief naming each proposal, its agency, what it requires and its comment deadline, with a link to every source document.

![stack](https://img.shields.io/badge/FastAPI-Claude-1d4ed8) ![stack](https://img.shields.io/badge/Supabase-pgvector%20%2B%20FTS-3ecf8e) ![license](https://img.shields.io/badge/license-MIT-blue)

## What it shows

| Technique | Where |
|---|---|
| **Hybrid retrieval**: dense vectors (pgvector HNSW) plus Postgres full-text search, merged with **Reciprocal Rank Fusion** so exact terms like "FinCEN" or a CFR part number still match | `app/engine.py`, `app/store.py` |
| **Result diversity**: at most two chunks per document, so one 300-page rule can't crowd out the rest | `RegulatoryEngine.retrieve` |
| **Contextual chunk headers** (type, agency, publication date, FR document number) and a separate *Summary* chunk per document | `app/sources.py` → `chunk_document` |
| **Metadata filters** by agency, document type and year, backed by a GIN index on JSONB | `app/store.py` |
| **Daily incremental ingestion** in GitHub Actions; re-runs are idempotent (upserts by chunk id) | `.github/workflows/ingest.yml` |
| **Grounded, streamed answers** with numbered citations and a prompt-injection guard | `app/rag.py`, `POST /api/ask/stream` |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion [GitHub Actions, weekdays]
        A[Federal Register API] --> B[Full text + summary chunker]
        B --> C[Embeddings API<br/>Voyage / OpenAI / Gemini]
        C --> D[(Supabase Postgres<br/>pgvector + tsvector)]
    end
    subgraph Serving [Render web service]
        U[Browser UI] --> F[FastAPI]
        F -->|vector search| D
        F -->|keyword search| D
        D --> R[Reciprocal Rank Fusion<br/>max 2 chunks per doc]
        R -->|sources + question| G[Claude]
        G -->|cited answer, streamed| U
    end
```

## Tech stack

Python 3.12 · FastAPI · Anthropic Claude (`claude-sonnet-5-5`, configurable) · Voyage AI embeddings (or OpenAI / Gemini) · Supabase Postgres + pgvector + full-text search · Docker · Render · GitHub Actions · pytest

## Data source and licence

- **FederalRegister.gov API** (`https://www.federalregister.gov/api/v1/documents.json`), no API key needed.
- Federal Register documents are **works of the US government and are not subject to copyright**, so reuse (including commercial) is allowed. This project does not use NARA or Office of the Federal Register logos and is not affiliated with or endorsed by them.
- FederalRegister.gov is **not the official legal edition**. Check the official PDF on [govinfo.gov](https://www.govinfo.gov/app/collection/fr) before relying on any text.

## Deploy it (all cloud, free tiers)

1. **Database**: create a free [Supabase](https://supabase.com) project and copy the *transaction pooler* connection string (Project Settings → Database). The app creates the `vector` extension, table and indexes on first run.
2. **Keys**: get an [Anthropic API key](https://console.anthropic.com) and a [Voyage AI](https://www.voyageai.com) key (or use OpenAI / Gemini embeddings, see `.env.example`).
3. **Index documents**: in your GitHub repo add secrets `EMBED_API_KEY` and `DATABASE_URL`, then run **Actions → Ingest Federal Register → Run workflow** with `days` = `120` for the first load. After that the scheduled run picks up each weekday's new documents.
4. **Serve**: on [Render](https://render.com) choose *New → Blueprint*, pick this repo (it reads `render.yaml`), and fill in `ANTHROPIC_API_KEY`, `EMBED_API_KEY` and `DATABASE_URL`.
5. Open the Render URL and ask away.

The same Docker image also runs on Railway, Fly.io, Google Cloud Run or Azure Container Apps.

## Run locally (optional)

```bash
cp .env.example .env          # fill in keys
pip install -r requirements.txt
python -m app.ingest --topics "artificial intelligence,anti-money laundering" --days 90
uvicorn app.main:app --reload # http://localhost:8000
```

No keys yet? `EMBED_PROVIDER=hash LLM_PROVIDER=echo VECTOR_STORE=memory` runs the whole pipeline offline (useful for UI work; the in-memory store uses a simple term-overlap keyword search, and Qdrant runs dense-only).

Ingestion options: `--topics` (comma-separated search terms), `--days` (look-back window), `--max-docs` (per topic), `--types` (`RULE,PRORULE,NOTICE,PRESDOCU`).

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/api/ask` | `{"question": "...", "filters": {"agency": "Treasury Department", "type": "Proposed Rule", "year": "2026"}}` | `{"answer", "sources": [...]}` |
| `POST` | `/api/ask/stream` | same | SSE events: `sources`, `token`, `done` |
| `GET` | `/api/options/agency` · `/type` · `/year` | | filter values |
| `GET` | `/api/stats` | | number of indexed chunks |
| `GET` | `/docs` | | interactive OpenAPI docs |

## Example questions

- What recent rules affect how companies report cybersecurity incidents?
- Summarise the newest proposed rules on artificial intelligence and their comment deadlines.
- Which agencies proposed changes to anti-money laundering requirements, and what do they require?
- What do recent export control rules say about advanced semiconductors?

## Configuration

All settings are environment variables; see [`.env.example`](.env.example). Key ones: `CLAUDE_MODEL`, `CLAUDE_EFFORT`, `EMBED_BASE_URL`, `EMBED_MODEL`, `EMBED_DIM`, `VECTOR_STORE`, `DATABASE_URL`, `TOP_K`, `RATE_LIMIT_PER_MINUTE`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q                     # offline; set TEST_DATABASE_URL to also test pgvector + full-text search
```

CI runs the suite against a real pgvector Postgres service on every push.

## Project layout

```
app/
  sources.py     Federal Register client + chunker
  engine.py      hybrid retrieval + reciprocal rank fusion
  rag.py         prompt, citations, streaming
  store.py       pgvector (+FTS) / Qdrant / in-memory adapters
  embeddings.py  OpenAI-compatible embeddings client
  llm.py         Claude client (Anthropic SDK)
  web.py, main.py, static/index.html
tests/
```

## Limitations

Answers summarise long legal text and can miss nuance. This is a demo of retrieval engineering, **not legal advice**. Very long documents are truncated at 60,000 characters before chunking; the summary chunk and a link to the full text are always kept.

## License

MIT for the code. Federal Register content is a US government work.
