# RAG Agent — Retrieval-Augmented Assistant with a LangGraph Agent

An agentic RAG assistant: a **LangGraph** `StateGraph` agent with **tool calling**
that retrieves from a vector store, generates grounded answers with citations,
and is served over **FastAPI**. Runs on OpenAI `gpt-4o-mini` or a local Ollama
model; vector store is Chroma (default) or pgvector/PostgreSQL.

## Quick start (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        REM then edit .env and paste your OpenAI key
python -m app.ingest          REM indexes everything in data\
uvicorn app.api:api --reload
```
Open http://localhost:8000/docs and POST to `/chat` with `{"question": "..."}`.

First run downloads the embedding model (~130 MB), so give it a minute.

## Architecture
user -> agent (LLM, may call tools) <-> retrieve_docs (vector search) -> grounded, cited answer

## Switch to pgvector (earns the Postgres keyword)
Set `VECTOR_STORE=pgvector` in `.env`, start Postgres with `docker compose up db`,
then re-run ingestion.

## Eval
`python -m eval.run_eval` reports per-question latency and whether answers were cited.
Add more rows to `eval/dataset.jsonl` and extend with retrieval@k / groundedness.

## Local model (on-prem / data-sovereign)
Set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=llama3.1:8b` (after `ollama pull llama3.1:8b`).
