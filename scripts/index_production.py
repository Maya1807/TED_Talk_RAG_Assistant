#!/usr/bin/env python3
"""
Production Indexing Script for TED Talk RAG.

This script indexes the full TED talks dataset to Pinecone.
Run this after experimentation to set up the production index.

Usage:
    python scripts/index_production.py

Make sure environment variables are set:
    export LLMOD_API_KEY="your-key"
    export PINECONE_API_KEY="your-key"
    export PINECONE_INDEX_NAME="ted-talks-rag"
"""
from __future__ import annotations
import os
import sys
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.preprocess import load_ted_data, preprocess_talks, save_chunks, get_chunk_stats
from lib.embeddings import embed_documents
from lib.pinecone_client import create_index_if_not_exists, upsert_vectors, delete_namespace, get_index
from lib.config import CHUNK_SIZE, OVERLAP_RATIO


def main():
    # Check environment
    required = ["LLMOD_API_KEY", "PINECONE_API_KEY"]
    missing = [var for var in required if not os.getenv(var)]
    if missing:
        print("❌ Missing environment variables:", missing)
        sys.exit(1)
    
    print("="*60)
    print("TED Talk RAG - Production Indexing")
    print("="*60)
    
    print(f"\nConfiguration from lib/config.py:")
    print(f"  CHUNK_SIZE: {CHUNK_SIZE}")
    print(f"  OVERLAP_RATIO: {OVERLAP_RATIO}")
    
    # Step 1: Load and preprocess
    print("\n--- Step 1: Loading and Preprocessing ---")
    df = load_ted_data("data/ted_talks_en.csv")
    
    chunks = preprocess_talks(
        df,
        chunk_size=CHUNK_SIZE,
        overlap_ratio=OVERLAP_RATIO
    )
    
    stats = get_chunk_stats(chunks)
    print(f"\nDataset stats:")
    print(f"  Talks: {stats['unique_talks']}")
    print(f"  Chunks: {stats['total_chunks']}")
    print(f"  Total tokens: {stats['total_tokens']:,}")
    
    embedding_cost = (stats['total_tokens'] / 1_000_000) * 0.02
    print(f"  Estimated embedding cost: ${embedding_cost:.4f}")
    
    # Confirm
    print("\n⚠️  This will embed and index the FULL dataset to production.")
    response = input(f"Proceed? Cost: ~${embedding_cost:.2f} (y/n): ")
    if response.lower() != 'y':
        print("Aborted.")
        return
    
    # Step 2: Create index
    print("\n--- Step 2: Creating/Verifying Pinecone Index ---")
    create_index_if_not_exists()
    
    # Clear production namespace
    print("Clearing production namespace...")
    try:
        delete_namespace("")
        time.sleep(3)
    except Exception as e:
        print(f"  Note: {e}")
    
    # Step 3: Embed in batches
    print("\n--- Step 3: Embedding ---")
    batch_size = 100
    all_vectors = []
    
    texts = [c['text'] for c in chunks]
    total_batches = (len(texts) + batch_size - 1) // batch_size
    
    for i in range(0, len(texts), batch_size):
        batch_num = i // batch_size + 1
        print(f"  Batch {batch_num}/{total_batches}...")
        
        batch_texts = texts[i:i + batch_size]
        batch_chunks = chunks[i:i + batch_size]
        
        embeddings = embed_documents(batch_texts, batch_size=batch_size)
        
        for chunk, embedding in zip(batch_chunks, embeddings):
            vector = {
                "id": chunk['id'],
                "values": embedding,
                "metadata": {
                    **chunk['metadata'],
                    "chunk": chunk['chunk'],
                    "text": chunk['text'][:1000],
                }
            }
            all_vectors.append(vector)
        
        time.sleep(0.1)  # Rate limiting
    
    print(f"\nCreated {len(all_vectors)} vectors")
    
    # Step 4: Index
    print("\n--- Step 4: Indexing to Pinecone ---")
    upsert_batch_size = 100
    for i in range(0, len(all_vectors), upsert_batch_size):
        batch = all_vectors[i:i + upsert_batch_size]
        upsert_vectors(batch, namespace="")
        print(f"  Upserted {min(i + upsert_batch_size, len(all_vectors))}/{len(all_vectors)}")
    
    # Verify
    print("\n--- Step 5: Verification ---")
    time.sleep(5)
    index = get_index()
    stats = index.describe_index_stats()
    print(f"Index stats: {stats}")
    
    print("\n" + "="*60)
    print("✅ Production indexing complete!")
    print("="*60)
    print("\nYour RAG system is ready. Deploy to Vercel:")
    print("  vercel --prod")
    print("\nThen set environment variables in Vercel dashboard:")
    print("  - LLMOD_API_KEY")
    print("  - PINECONE_API_KEY")
    print("  - PINECONE_INDEX_NAME")


if __name__ == "__main__":
    main()

