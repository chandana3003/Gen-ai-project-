# 🔍 Hallucination Detection & Verification System

A production-grade, full-stack system designed to detect and verify AI-generated content. It combines **Retrieval-Augmented Generation (RAG)**, **Natural Language Inference (NLI)**, **multi-signal semantic scoring**, **LLM self-reflection**, and **live Wikipedia cross-referencing** to identify hallucinations in GenAI responses.

Featuring a beautiful **React & Tailwind CSS Dashboard**, the system allows users to intuitively drill down into atomic claims and verify sources visually.

---

## 🏗️ Architecture

```mermaid
graph TD
    A[User Query via React UI] --> B[FastAPI Backend - /analyze]
    B --> C[Clean Query & Domain Detect]
    C --> D[Generate Base LLM Response]
    D --> E[Claim Extractor]
    E --> F{Parallel Async Verification}
    F --> |RAG FAISS| G[Local Knowledge Base]
    F --> |Wikipedia API| H[Live Encyclopedia]
    F --> |Self-Reflection| I[LLM Meta-Check]
    G --> J[Fact Verifier]
    H --> J
    J --> K[Semantic Similarity & NLI Cross-Encoder]
    I --> L[Confidence Scorer]
    K --> L
    L --> M[Decision Engine]
    M --> N[Output Formatter Structuring]
    N --> O[React SPA Visualize Pie Charts & Claims]
```

---

## 🚀 Key Features

* **Advanced Verification Pipeline**: Combines Sentence Transformers (cosine similarity) and Cross-Encoder NLI Models (`nli-deberta-v3-small` / `ms-marco-MiniLM-L-6-v2`) to accurately deduce entailment, neutral, and contradictory claims.
* **Modern React Dashboard**: Built with Vite, Tailwind CSS, and Recharts. Includes Dark/Light modes, confidence pie-charts, and evidence accordion breakdowns.
* **Asynchronous Performance**: Leverages `asyncio.gather` and background thread pool execution to resolve dozens of claims concurrently.
* **Robust Docker Architecture**: Fully containerized using `python:3.10-slim` and `nginx:alpine` multi-stage builds.

---

## 🐳 Getting Started with Docker

The fastest and easiest way to run the entire system (Frontend + Backend + Model Caches) is via Docker Compose.

### Prerequisites
* Docker & Docker Compose installed

### Launch Instruction

```bash
# Start the full stack in detached mode
docker compose up --build -d
```

* **Frontend Dashboard**: [http://localhost:3000](http://localhost:3000)
* **Backend API**: [http://localhost:8000](http://localhost:8000)
* **API Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

> **Note**: The first run will download HuggingFace ML models (approx. 1GB). Docker maps these to a persistent volume so subsequent runs boot instantly.

---

## 💻 Manual Local Development

If you prefer to run the system without Docker:

### 1. Backend Setup

```bash
# Virtual environment setup
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt

# Configure env
# Set your OPENAI_API_KEY in .env, or use mock mode
cp .env.example .env

# Run FastAPI Server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Setup

```bash
cd frontend
npm install

# Start Vite dev server
npm run dev
```

Browse to `http://localhost:5173` to view the Dashboard.

---

## ⚙️ Configuration

Configure the `.env` file to customize thresholds and models:

| Variable               | Default                              | Description                    |
|------------------------|--------------------------------------|--------------------------------|
| `LLM_PROVIDER`         | `openai`                             | `openai` or `mock`             |
| `EMBEDDING_MODEL`      | `all-MiniLM-L6-v2`                   | Local sentence transformer     |
| `NLI_MODEL`            | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Fast Cross-Encoder           |
| `WIKIPEDIA_ENABLED`    | `true`                               | Live factual validation        |
| `VERIFIED_THRESHOLD`   | `0.8`                                | Score cut-off for "Verified"   |

---

## 🔮 Future Improvements

1. **Redis Caching**: Map the `_VERIFICATION_CACHE` to a centralized Redis instance for long-term claim resolutions.
2. **Postgres Storage**: Store historical queries and hallucination rates over time.
3. **Multi-LLM consensus**: Ask multiple models (Anthropic, Gemini, OpenAI) and form consensus confidence scores.
