# Cloud RAG Studio

A lightweight, production-ready **Retrieval-Augmented Generation (RAG)** application built with **Python**, **FastAPI**, **NumPy (TF-IDF + Cosine Similarity)**, and a zero-build **HTML/CSS/JS** web UI.

## Architecture

1. **Ingestion & Chunking (`app/rag.py`)**: Accepts raw text, `.txt`, `.md`, or `.pdf` files and splits them into overlapping whitespace-aligned chunks.
2. **Vector Indexing (`TfidfVectorStore`)**: Builds a normalized TF-IDF matrix with NumPy for fast cosine-similarity retrieval—no heavy GPU or model downloads required on cold start.
3. **Grounded Generation (`RAGPipeline`)**:
   - Uses **OpenAI-compatible** (`OPENAI_API_KEY`) or **Hugging Face Inference** (`HF_TOKEN`) LLMs when configured.
   - Automatically falls back to a **deterministic extractive synthesizer** when no API key is set, so the app works out of the box anywhere.
4. **Automated CI/CD (`.github/workflows/ci-cd.yml`)**: Runs unit and API tests on every push/PR and deploys automatically to Hugging Face Spaces (Docker SDK, port `7860`).

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 7860
```

Open `http://localhost:7860` in your browser.

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Docker

```bash
docker build -t cloud-rag-studio .
docker run -p 7860:7860 cloud-rag-studio
```

## Automated Cloud Deployment (Hugging Face Spaces)

1. Create a public Docker Space on Hugging Face (e.g. `username/cloud-rag-studio`).
2. In your GitHub repository settings:
   - Add **Secret** `HF_TOKEN` (Hugging Face write token).
   - Add **Variable** `HF_SPACE` (e.g. `username/cloud-rag-studio`).
3. Push to `main`—GitHub Actions will run the test suite and deploy the Space automatically.
