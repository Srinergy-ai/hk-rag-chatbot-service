#!/bin/sh
cd "$(dirname "$0")"
exec .venv/bin/uvicorn app.main:app --host "${RAG_HOST:-127.0.0.1}" --port "${RAG_PORT:-8000}"
