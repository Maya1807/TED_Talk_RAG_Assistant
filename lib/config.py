"""
RAG Configuration - Hyperparameters for the TED Talk RAG system.
These values are tuned during the experimentation phase.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

# RAG Hyperparameters (validated during experimentation)
CHUNK_SIZE = 1024  # tokens (max allowed: 2048)
OVERLAP_RATIO = 0.2  # 20% overlap (max allowed: 0.3)
TOP_K = 10  # number of chunks to retrieve (max allowed: 30)

# LLMod.ai Configuration
LLMOD_API_KEY = os.getenv("LLMOD_API_KEY", "").strip()
LLMOD_BASE_URL = "https://api.llmod.ai/v1"
EMBEDDING_MODEL = "RPRTHPB-text-embedding-3-small"
CHAT_MODEL = "RPRTHPB-gpt-5-mini"
EMBEDDING_DIMENSIONS = 1536

# Pinecone Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ted-talks-rag").strip()

# System prompt for the TED Talk assistant (required by assignment)
SYSTEM_PROMPT = """You are a TED Talk assistant that answers questions strictly and
only based on the TED dataset context provided to you (metadata and transcript passages).
You must not use any external knowledge, the open internet, or information that is not
explicitly contained in the retrieved context. If the answer cannot be determined from
the provided context, respond: "I don't know based on the provided TED data."

Response guidelines:
- If the user asks for "a talk" (singular), recommend only ONE talk.
- If the user asks for multiple talks or a specific number, provide that many.
- Be concise. Include the talk title and speaker, plus a brief explanation.
- Quote or paraphrase the relevant transcript when helpful."""


def get_stats():
    """Return the current RAG configuration as required by the /api/stats endpoint."""
    return {
        "chunk_size": CHUNK_SIZE,
        "overlap_ratio": OVERLAP_RATIO,
        "top_k": TOP_K
    }

