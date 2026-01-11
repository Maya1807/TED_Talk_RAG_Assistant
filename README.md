# TED Talk RAG Assistant

A Retrieval-Augmented Generation (RAG) system that answers questions about TED talks using semantic search and LLM generation.

## Live Demo

**Deployed URL:** `https://ted-talk-rag.vercel.app`

## Quick API Test

### GET /api/stats

Returns the RAG configuration:

```bash
curl https://ted-talk-rag.vercel.app/api/stats
```

**Response:**
```json
{
  "chunk_size": 1024,
  "overlap_ratio": 0.2,
  "top_k": 10
}
```

### POST /api/prompt

Query the RAG system with a question:

```bash
curl -X POST https://ted-talk-rag.vercel.app/api/prompt \
  -H "Content-Type: application/json" \
  -d '{"question": "Find a TED talk about education. Return the title and speaker."}'
```

**Response format:**
```json
{
  "response": "Based on the TED Talk data, I found...",
  "context": [
    {
      "talk_id": "123",
      "title": "Talk Title",
      "speaker": "Speaker Name",
      "chunk": "transcript excerpt...",
      "score": 0.89
    }
  ],
  "Augmented_prompt": {
    "System": "You are a TED Talk assistant...",
    "User": "Based on the following TED Talk excerpts..."
  }
}
```

## Supported Query Types

| Type | Example Query |
|------|---------------|
| **Fact Retrieval** | "Find a TED talk that discusses overcoming fear. Provide the title and speaker." |
| **Topic Listing** | "Which TED talks focus on education? Return a list of exactly 3 talk titles." |
| **Key Idea Summary** | "Find a talk about technology improving lives. Provide the title and a short summary." |
| **Recommendation** | "Recommend a TED talk about climate change and what individuals can do." |

## RAG Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `chunk_size` | 1024 | Tokens per chunk (max: 2048) |
| `overlap_ratio` | 0.2 | 20% overlap between chunks (max: 0.3) |
| `top_k` | 10 | Number of chunks to retrieve (max: 30) |

## Tech Stack

- **Vector Database:** Pinecone (1536 dimensions, cosine similarity)
- **Embeddings:** text-embedding-3-small via LLMod.ai
- **LLM:** GPT-5-mini via LLMod.ai
- **Backend:** Python with FastAPI
- **Deployment:** Vercel Serverless Functions

---

## Local Development Setup

### 1. Clone and Install

```bash
git clone <repository-url>
cd TED_Talk_RAG_Assignment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

Copy the template and add your API keys:

```bash
cp env.template .env
```

Edit `.env`:
```
LLMOD_API_KEY=your-llmod-api-key
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=ted-talks-rag
```

### 3. Run Local Server

```bash
python local_server.py
```

Server runs on `http://localhost:8001`

### 4. Test Locally

```bash
# Test GET endpoint
curl http://localhost:8001/api/stats

# Test POST endpoint
curl -X POST http://localhost:8001/api/prompt \
  -H "Content-Type: application/json" \
  -d '{"question": "Find a TED talk about creativity"}'
```

## Project Structure

```
├── api/
│   ├── prompt.py          # POST /api/prompt endpoint
│   └── stats.py           # GET /api/stats endpoint
├── lib/
│   ├── config.py          # RAG hyperparameters
│   ├── embeddings.py      # Embedding client
│   ├── llm.py             # LLM client
│   ├── pinecone_client.py # Vector DB operations
│   └── rag.py             # Core RAG pipeline
├── scripts/               # Data processing scripts
├── tests/                 # Test files
├── env.template           # Environment template
├── requirements.txt       # Dependencies
├── vercel.json            # Vercel config
└── local_server.py        # Local dev server
```

## Dataset

- **Source:** TED Talks English dataset
- **Size:** 4,005 talks indexed
- **Content:** Transcripts chunked and embedded for semantic search
