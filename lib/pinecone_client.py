"""
Pinecone vector database client for TED Talk RAG.
"""
from __future__ import annotations
from typing import List, Dict
from pinecone import Pinecone
from lib.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_DIMENSIONS


def get_pinecone_client():
    """Create and return a Pinecone client."""
    return Pinecone(api_key=PINECONE_API_KEY)


def get_index():
    """Get the Pinecone index for TED talks."""
    pc = get_pinecone_client()
    return pc.Index(PINECONE_INDEX_NAME)


def create_index_if_not_exists():
    """
    Create the Pinecone index if it doesn't exist.
    Uses cosine similarity and the embedding dimension from config.
    """
    pc = get_pinecone_client()
    
    # Check if index exists
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    
    if PINECONE_INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSIONS,
            metric="cosine",
            spec={
                "serverless": {
                    "cloud": "aws",
                    "region": "us-east-1"
                }
            }
        )
        print(f"Created index: {PINECONE_INDEX_NAME}")
    else:
        print(f"Index already exists: {PINECONE_INDEX_NAME}")
    
    return get_index()


def upsert_vectors(vectors: List[Dict], namespace: str = ""):
    """
    Upsert vectors to Pinecone.
    
    Args:
        vectors: List of dicts with 'id', 'values', and 'metadata'
        namespace: Optional namespace for organizing vectors
    """
    index = get_index()
    
    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)
    
    print(f"Upserted {len(vectors)} vectors to namespace '{namespace}'")


def query_vectors(query_vector: List[float], top_k: int, namespace: str = "",
                  exclude_talk_ids: List[str] = None) -> List[Dict]:
    """
    Query Pinecone for similar vectors.

    Args:
        query_vector: The query embedding
        top_k: Number of results to return
        namespace: Optional namespace to search in
        exclude_talk_ids: Optional list of talk_ids to exclude from results

    Returns:
        List of matches with id, score, and metadata
    """
    index = get_index()

    # Build filter to exclude already-seen talks
    filter_dict = None
    if exclude_talk_ids:
        filter_dict = {"talk_id": {"$nin": exclude_talk_ids}}

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace,
        filter=filter_dict
    )

    return results.matches


def delete_namespace(namespace: str):
    """Delete all vectors in a namespace."""
    index = get_index()
    index.delete(delete_all=True, namespace=namespace)
    print(f"Deleted all vectors in namespace '{namespace}'")

