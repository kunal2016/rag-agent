# RAG Agent — Project Overview

This project is a retrieval-augmented generation (RAG) assistant built as a
LangGraph agent. A user asks a question; the agent decides to call a retrieval
tool, fetches the most relevant document chunks from a vector store, and
generates an answer grounded in that context with inline citations.

## Architecture
It is implemented as a LangGraph StateGraph with an LLM "agent" node that can
call tools, a ToolNode that runs the retrieval tool, and conditional edges that
loop the tool result back to the agent before producing a final cited answer.

## Stack
By default it uses the Chroma vector store (no external infrastructure) and can
switch to pgvector on PostgreSQL via an environment variable. Embeddings run
locally with sentence-transformers. The chat model is OpenAI gpt-4o-mini by
default, and can switch to a local Ollama model for on-premise, data-sovereign
deployments.
