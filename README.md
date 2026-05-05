# AI Talent Matcher

The **AI Talent Matcher** is a **Hybrid RAG (Retrieval-Augmented Generation)** system designed to **evaluate candidate resumes against complex Job Descriptions (JDs)** at scale.

It combines **semantic intelligence + lexical precision + caching optimization** to deliver **highly accurate, low-cost candidate ranking**.



# Database & Memory Strategy

## 1️. Vector Database (Qdrant)

Used for **mathematical similarity search**.

## Hybrid Search Model

Each resume is mapped across **two planes**:

### Dense Semantic Plane

* Uses **OpenAI Embeddings**
* Captures meaning & context
  Example:

  * "Leader" → "Manager"
  * "Backend Developer" → "API Engineer"

### Sparse Lexical Plane

* Uses **BM25 / FastEmbed**
* Captures exact keywords:

  * "React"
  * "Docker"
  * "Kubernetes"

Prevents **LLM hallucination + missing keywords**

---

## 2️. Relational Database (PostgreSQL)

Used for:

* State management
* Caching
* Deduplication

### Key Features

### 1. Idempotent Chunking (`is_embedded`)

* Prevents duplicate resume ingestion
* Saves compute + storage

---

### 2. 30-Day Smart Cache (`cached_results`)

* If same JD is queried:
  → Skip entire pipeline
  → Return stored JSON instantly

---

### 3. Auto Expiration (`cached_at`)

* If cache > 30 days:
  → Auto refresh triggered
  → New retrieval + evaluation
  → DB updated automatically

---

#  Technical Features

## 1. Intelligent Cache Bypassing

* JD text is matched with existing records
* If identical:

  * Skip Qdrant
  * Skip LLM
  * Return cached JSON instantly

---

## 2. Background Resume Ingestion

* Uses FastAPI `BackgroundTasks`
* Upload large datasets without blocking UI

---

## 3. Hybrid Retrieval Engine

* Combines:

  * Semantic similarity
  * Keyword matching
* Ensures **high precision ranking**

---

## 4. LangSmith Tracing

* Full observability of:

  * Token usage
  * Execution path
  * Debugging pipelines

---

#  Tech Stack

| Layer         | Technology            |
| ------------- | --------------------- |
| Backend       | FastAPI               |
| Frontend      | Streamlit             |
| Vector DB     | Qdrant                |
| Database      | PostgreSQL + SQLModel |
| Embeddings    | OpenAI                |
| Retrieval     | Hybrid (Dense + BM25) |
| Orchestration | LangChain + LangGraph |
| Monitoring    | LangSmith             |
| Dev Tooling   | Docker + uv           |

---

# Environment Setup

Create a `.env` file:

```env
OPENAI_API_KEY="sk-xxxxxxxxxxxxxxxx"
LANGCHAIN_API_KEY="lsv2-xxxxxxxxxxxxxxxx"
```

---

# Docker Setup

### Step 1: Install Docker

### Step 2: Run

```bash
docker-compose up --build
```

### Services

| Service    | Port |
| ---------- | ---- |
| PostgreSQL | 5432 |
| Qdrant     | 6333 |
| FastAPI    | 8000 |
| Streamlit  | 8501 |

Open UI:

```
http://localhost:8501
```

---

# Manual Developer Mode

### Step 1: Start DB services

```bash
docker-compose up postgres qdrant -d
```

### Step 2: Install dependencies

```bash
uv sync
```

### Step 3: Run backend

```bash
uv run uvicorn api:app --reload --port 8000
```

### Step 4: Run frontend

```bash
uv run streamlit run app.py
```

---

# API Reference

## POST `/api/analyze`

### Mode A: Upload Job Description

```json
file: UploadFile (PDF)
```

### Behavior:

* Parses JD
* Stores in DB
* Returns tracking ID

---

### Mode B: Evaluate Candidates

```json
{
  "jd_id": 1
}
```

### Pipeline:

1. Check cache
2. If miss → query Qdrant
3. Retrieve Top-K resumes
4. Run evaluation via LangGraph
5. Return structured JSON

