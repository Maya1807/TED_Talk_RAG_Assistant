"""
Embedding and Indexing Script for TED Talk RAG.

Embeds preprocessed chunks and indexes them in Pinecone.
"""
from __future__ import annotations
import json
import os
import sys
import time
from typing import Optional, List, Dict

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.embeddings import embed_documents
from lib.pinecone_client import (
    create_index_if_not_exists,
    upsert_vectors,
    get_index,
    delete_namespace
)
from scripts.preprocess import load_chunks, get_chunk_stats, count_tokens


def embed_chunks(chunks: List[Dict], batch_size: int = 100) -> List[Dict]:
    """
    Embed all chunks and prepare for Pinecone upsert.
    
    Args:
        chunks: List of chunk dicts with 'text' and 'metadata'
        batch_size: Number of chunks to embed at once
        
    Returns:
        List of vectors ready for Pinecone upsert
    """
    print(f"Embedding {len(chunks)} chunks in batches of {batch_size}...")
    
    # Extract texts for embedding
    texts = [chunk['text'] for chunk in chunks]
    
    # Embed in batches
    all_vectors = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_chunks = chunks[i:i + batch_size]
        
        print(f"  Embedding batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}...")
        
        # Get embeddings
        embeddings = embed_documents(batch_texts, batch_size=batch_size)
        
        # Prepare vectors for Pinecone
        for chunk, embedding in zip(batch_chunks, embeddings):
            vector = {
                "id": chunk['id'],
                "values": embedding,
                "metadata": {
                    **chunk['metadata'],
                    "chunk": chunk['chunk'],  # Store the raw chunk text
                    "text": chunk['text'][:1000],  # Store truncated full text for reference
                }
            }
            all_vectors.append(vector)
        
        # Small delay to avoid rate limiting
        time.sleep(0.1)
    
    print(f"Created {len(all_vectors)} vectors")
    return all_vectors


def index_vectors(vectors: List[Dict], namespace: str = ""):
    """
    Index vectors in Pinecone.
    
    Args:
        vectors: List of vector dicts with 'id', 'values', 'metadata'
        namespace: Pinecone namespace (use for experimentation)
    """
    # Ensure index exists
    create_index_if_not_exists()
    
    # Upsert vectors
    print(f"Indexing {len(vectors)} vectors to namespace '{namespace}'...")
    upsert_vectors(vectors, namespace=namespace)
    
    # Verify
    index = get_index()
    stats = index.describe_index_stats()
    print(f"Index stats: {stats}")


def embed_and_index(
    chunks_path: str,
    namespace: str = "",
    batch_size: int = 100,
    clear_namespace: bool = False,
    auto_confirm: bool = False
):
    """
    Full embedding and indexing pipeline.
    
    Args:
        chunks_path: Path to JSON file with preprocessed chunks
        namespace: Pinecone namespace
        batch_size: Embedding batch size
        clear_namespace: If True, delete existing vectors in namespace first
        auto_confirm: If True, skip confirmation prompt
    """
    # Load chunks
    chunks = load_chunks(chunks_path)
    
    # Show stats
    stats = get_chunk_stats(chunks)
    print("\nChunk Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:,.2f}" if isinstance(value, float) else f"  {key}: {value:,}")
    
    # Estimate cost
    cost_per_million = 0.02
    estimated_cost = (stats['total_tokens'] / 1_000_000) * cost_per_million
    print(f"\nEstimated embedding cost: ${estimated_cost:.4f}")
    
    # Confirm before proceeding
    if not auto_confirm:
        response = input("\nProceed with embedding and indexing? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return
    else:
        print("\nAuto-confirming (--yes flag provided)...")
    
    # Clear namespace if requested
    if clear_namespace and namespace:
        print(f"Clearing namespace '{namespace}'...")
        delete_namespace(namespace)
    
    # Embed chunks
    vectors = embed_chunks(chunks, batch_size=batch_size)
    
    # Index vectors
    index_vectors(vectors, namespace=namespace)
    
    print("\nDone! Vectors are now indexed in Pinecone.")


def save_vectors(vectors: List[Dict], output_path: str):
    """Save vectors to JSON for debugging (without the actual embeddings)."""
    # Create a summary version without full embedding vectors
    summary = []
    for v in vectors:
        summary.append({
            "id": v['id'],
            "metadata": v['metadata'],
            "vector_length": len(v['values'])
        })
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved vector summary to {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Embed and index TED talk chunks")
    parser.add_argument("--chunks", default="data/chunks.json", help="Path to chunks JSON")
    parser.add_argument("--namespace", default="", help="Pinecone namespace")
    parser.add_argument("--batch-size", type=int, default=100, help="Embedding batch size")
    parser.add_argument("--clear", action="store_true", help="Clear namespace before indexing")
    parser.add_argument("--dry-run", action="store_true", help="Show stats only, don't embed")
    parser.add_argument("--yes", "-y", action="store_true", help="Auto-confirm prompts (non-interactive mode)")
    
    args = parser.parse_args()
    
    if args.dry_run:
        chunks = load_chunks(args.chunks)
        stats = get_chunk_stats(chunks)
        print("\nChunk Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value:,.2f}" if isinstance(value, float) else f"  {key}: {value:,}")
        
        cost_per_million = 0.02
        estimated_cost = (stats['total_tokens'] / 1_000_000) * cost_per_million
        print(f"\nEstimated embedding cost: ${estimated_cost:.4f}")
    else:
        embed_and_index(
            chunks_path=args.chunks,
            namespace=args.namespace,
            batch_size=args.batch_size,
            clear_namespace=args.clear,
            auto_confirm=args.yes
        )

