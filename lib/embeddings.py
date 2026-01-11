"""
Embedding client using LLMod.ai API.
Includes caching to avoid re-embedding the same queries.
Uses requests library in serverless for better compatibility.
"""
from __future__ import annotations
import json
import hashlib
import os
import requests
from pathlib import Path
from typing import List, Optional
from lib.config import LLMOD_API_KEY, LLMOD_BASE_URL, EMBEDDING_MODEL

# Cache file for query embeddings (local only, not in serverless)
# Check if we're in a serverless environment
IS_SERVERLESS = os.environ.get('VERCEL', '') != '' or os.environ.get('AWS_LAMBDA_FUNCTION_NAME', '') != ''

if IS_SERVERLESS:
    CACHE_DIR = Path("/tmp/cache")
else:
    CACHE_DIR = Path(__file__).parent.parent / "cache"
QUERY_CACHE_FILE = CACHE_DIR / "query_embeddings.json"

# In-memory cache (used in serverless to avoid filesystem)
_query_cache: Optional[dict] = None


def _get_cache_key(text: str) -> str:
    """Generate a cache key for a text string."""
    return hashlib.md5(text.encode()).hexdigest()


def _load_cache() -> dict:
    """Load the query embedding cache from disk (or memory in serverless)."""
    global _query_cache
    if _query_cache is not None:
        return _query_cache
    
    # In serverless, just use in-memory cache
    if IS_SERVERLESS:
        _query_cache = {}
        return _query_cache
    
    if QUERY_CACHE_FILE.exists():
        try:
            with open(QUERY_CACHE_FILE, 'r') as f:
                _query_cache = json.load(f)
        except Exception:
            _query_cache = {}
    else:
        _query_cache = {}
    
    return _query_cache


def _save_cache(cache: dict):
    """Save the query embedding cache to disk (skip in serverless)."""
    global _query_cache
    _query_cache = cache
    
    # In serverless, don't try to write to disk
    if IS_SERVERLESS:
        return
    
    CACHE_DIR.mkdir(exist_ok=True)
    with open(QUERY_CACHE_FILE, 'w') as f:
        json.dump(cache, f)


def _embed_with_requests(text: str) -> List[float]:
    """Call embedding API directly using requests library (for serverless compatibility)."""
    url = f"{LLMOD_BASE_URL}/embeddings"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLMOD_API_KEY}"
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": text
    }

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()

    data = response.json()
    return data["data"][0]["embedding"]


def _embed_with_langchain(text: str) -> List[float]:
    """Call embedding API using LangChain OpenAI client (for local development)."""
    from langchain_openai import OpenAIEmbeddings
    client = OpenAIEmbeddings(
        api_key=LLMOD_API_KEY,
        base_url=LLMOD_BASE_URL,
        model=EMBEDDING_MODEL,
    )
    return client.embed_query(text)


def embed_query(text: str, use_cache: bool = True) -> List[float]:
    """
    Embed a single query text and return the vector.

    Args:
        text: The text to embed
        use_cache: If True, use cached embedding if available

    Returns:
        List of floats representing the embedding vector
    """
    if use_cache:
        cache = _load_cache()
        cache_key = _get_cache_key(text)

        if cache_key in cache:
            print(f"  Using cached embedding for query")
            return cache[cache_key]

    # Debug logging
    api_key_preview = LLMOD_API_KEY[:10] + "..." if LLMOD_API_KEY else "NOT SET"
    print(f"  [DEBUG] API Key: {api_key_preview}")
    print(f"  [DEBUG] Base URL: {LLMOD_BASE_URL}")
    print(f"  [DEBUG] Serverless: {IS_SERVERLESS}")

    # Call the API - use requests in serverless, langchain locally
    try:
        if IS_SERVERLESS:
            print(f"  [DEBUG] Using requests library")
            embedding = _embed_with_requests(text)
        else:
            print(f"  [DEBUG] Using LangChain client")
            embedding = _embed_with_langchain(text)
    except Exception as e:
        print(f"  [ERROR] Embedding API call failed: {type(e).__name__}: {e}")
        raise

    # Save to cache
    if use_cache:
        cache[cache_key] = embedding
        _save_cache(cache)
        print(f"  Cached new embedding")

    return embedding


def embed_documents(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    """
    Embed multiple documents with batching for efficiency.
    
    Args:
        texts: List of text strings to embed
        batch_size: Number of texts to embed per batch
        
    Returns:
        List of embedding vectors
    """
    client = OpenAIEmbeddings(
        api_key=LLMOD_API_KEY,
        base_url=LLMOD_BASE_URL,
        model=EMBEDDING_MODEL,
        chunk_size=batch_size,
    )
    return client.embed_documents(texts)


def clear_cache():
    """Clear the query embedding cache."""
    global _query_cache
    _query_cache = {}
    if QUERY_CACHE_FILE.exists():
        QUERY_CACHE_FILE.unlink()
    print("🗑️  Query embedding cache cleared")


def get_cache_stats() -> dict:
    """Get statistics about the query embedding cache."""
    cache = _load_cache()
    return {
        "cached_queries": len(cache),
        "cache_file": str(QUERY_CACHE_FILE),
        "cache_exists": QUERY_CACHE_FILE.exists()
    }
