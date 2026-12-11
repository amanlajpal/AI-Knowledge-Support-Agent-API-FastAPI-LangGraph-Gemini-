# AI Knowledge & Support Agent API (FastAPI + LangGraph + Gemini)

A simple, beginner-friendly backend API built with **FastAPI**, **LangChain / LangGraph**, **Google Gemini (free tier)**, and **FAISS** (local vector database).

## Project Structure

- `app/main.py` — FastAPI app and REST endpoints (`/health`, `/ingest`, `/ask`, `/tickets`)
- `app/agent.py` — LangGraph ReAct agent powered by Gemini with 2 tools (`search_knowledge_base`, `create_support_ticket`)
- `app/rag.py` — Splits text into chunks, creates Gemini embeddings, and stores/searches them in FAISS

## Quick Setup (5 Minutes)

1. **Get a free Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey).
2. **Create `.env` from `.env.example`** and paste your key:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env`:
   ```env
   GOOGLE_API_KEY=your_actual_api_key_here
   ```
3. **Activate the virtual environment and start the API server**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   uvicorn app.main:app --reload
   ```
4. **Open Swagger UI** in your browser to test every endpoint visually:
   - http://127.0.0.1:8000/docs

## Endpoints

| Method | Endpoint | What it does |
| --- | --- | --- |
| `GET` | `/health` | Checks if the API is running |
| `POST` | `/ingest` | Chunks JSON text and saves embeddings to FAISS |
| `POST` | `/ingest-file` | Uploads a `.txt` or `.pdf` file and saves embeddings to FAISS |
| `POST` | `/ask` | Runs the LangGraph + Gemini agent to answer or log a ticket |
| `GET` | `/tickets` | Lists all JSON support tickets created by the agent |

## 1-Hour Study Guide

1. **First 15 min (`app/main.py`)**: Learn how `@app.get(...)` and `@app.post(...)` define routes and how Pydantic `BaseModel` validates JSON input/output.
2. **Next 20 min (`app/rag.py`)**: Learn how `RecursiveCharacterTextSplitter` breaks text into chunks and `FAISS` stores embeddings for similarity search.
3. **Last 25 min (`app/agent.py`)**: Learn how `@tool` exposes Python functions to Gemini and how `create_react_agent` decides which tool to call.
