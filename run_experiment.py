#!/usr/bin/env python3
"""
Quick Experiment Runner for TED Talk RAG.

This script runs the complete experimentation workflow:
1. Preprocess a subset of data
2. Embed and index to Pinecone (skipped if already indexed)
3. Test retrieval quality
4. Run full RAG tests

Usage:
    python run_experiment.py              # Uses existing embeddings if available
    python run_experiment.py --yes        # Auto-confirm all prompts
    python run_experiment.py --reindex    # Force re-embedding (costs money!)

Make sure to set environment variables first:
    export LLMOD_API_KEY="your-key"
    export PINECONE_API_KEY="your-key"
    export PINECONE_INDEX_NAME="ted-talks-rag"
"""
from __future__ import annotations
import os
import sys
import json
import time
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path)

# Global flags
AUTO_CONFIRM = False
FORCE_REINDEX = False

def confirm(prompt: str) -> bool:
    """Ask for confirmation, or auto-confirm if --yes flag is set."""
    if AUTO_CONFIRM:
        print(f"{prompt} [auto-confirmed]")
        return True
    response = input(prompt)
    return response.lower() == 'y'

# Check for environment variables
def check_env():
    required = ["LLMOD_API_KEY", "PINECONE_API_KEY"]
    missing = [var for var in required if not os.getenv(var)]
    if missing:
        print("❌ Missing environment variables:")
        for var in missing:
            print(f"   - {var}")
        print("\nPlease set them before running:")
        print('   export LLMOD_API_KEY="your-key"')
        print('   export PINECONE_API_KEY="your-key"')
        sys.exit(1)
    print("✅ Environment variables configured")


def check_existing_embeddings(namespace: str) -> int:
    """Check if embeddings already exist in Pinecone namespace."""
    from lib.pinecone_client import get_index
    try:
        index = get_index()
        stats = index.describe_index_stats()
        namespaces = stats.get('namespaces', {})
        if namespace in namespaces:
            return namespaces[namespace].get('vector_count', 0)
        return 0
    except Exception as e:
        print(f"  Warning: Could not check existing embeddings: {e}")
        return 0


def run_experiment():
    """Run the complete experimentation workflow."""
    global FORCE_REINDEX
    
    check_env()
    
    from scripts.preprocess import load_ted_data, preprocess_talks, save_chunks, get_chunk_stats
    from scripts.embed_and_index import embed_chunks, index_vectors
    from lib.pinecone_client import create_index_if_not_exists, delete_namespace
    from lib.rag import query_rag
    
    print("\n" + "="*60)
    print("TED Talk RAG Experimentation")
    print("="*60)
    
    # Configuration
    CHUNK_SIZE = 1024
    OVERLAP_RATIO = 0.2
    TOP_K = 10
    NUM_TALKS = 50  # Small subset for experimentation
    NAMESPACE = "experiment"
    
    print(f"\nConfiguration:")
    print(f"  Chunk size: {CHUNK_SIZE} tokens")
    print(f"  Overlap: {OVERLAP_RATIO*100}%")
    print(f"  Top-K: {TOP_K}")
    print(f"  Test subset: {NUM_TALKS} talks")
    
    # Check if embeddings already exist
    print("\n--- Checking existing embeddings ---")
    existing_count = check_existing_embeddings(NAMESPACE)
    
    if existing_count > 0 and not FORCE_REINDEX:
        print(f"✅ Found {existing_count} existing vectors in namespace '{NAMESPACE}'")
        print("   Skipping embedding step (use --reindex to force re-embedding)")
        skip_embedding = True
    else:
        if FORCE_REINDEX and existing_count > 0:
            print(f"⚠️  --reindex flag set. Will re-embed {existing_count} existing vectors.")
        skip_embedding = False
    
    if not skip_embedding:
        # Step 1: Preprocess
        print("\n--- Step 1: Preprocessing ---")
        df = load_ted_data("data/ted_talks_en.csv")
        chunks = preprocess_talks(
            df,
            chunk_size=CHUNK_SIZE,
            overlap_ratio=OVERLAP_RATIO,
            max_talks=NUM_TALKS,
            random_sample=True
        )
        
        stats = get_chunk_stats(chunks)
        print(f"\nChunk stats:")
        print(f"  Total chunks: {stats['total_chunks']}")
        print(f"  Total tokens: {stats['total_tokens']:,}")
        
        embedding_cost = (stats['total_tokens'] / 1_000_000) * 0.02
        print(f"  Estimated embedding cost: ${embedding_cost:.4f}")
        
        # Step 2: Embed and Index
        print("\n--- Step 2: Embedding and Indexing ---")
        if not confirm("Proceed with embedding? This will cost ~${:.4f} (y/n): ".format(embedding_cost)):
            print("Aborted.")
            return
        
        # Create index if needed
        create_index_if_not_exists()
        
        # Clear namespace
        print(f"Clearing namespace '{NAMESPACE}'...")
        try:
            delete_namespace(NAMESPACE)
            time.sleep(2)
        except Exception as e:
            print(f"  Note: {e}")
        
        # Embed and index
        vectors = embed_chunks(chunks, batch_size=50)
        index_vectors(vectors, namespace=NAMESPACE)
        
        print("Waiting for index to be ready...")
        time.sleep(5)
    
    # Step 3: Test Retrieval
    print("\n--- Step 3: Testing Retrieval ---")
    test_queries = [
        "Find a TED talk about overcoming fear or anxiety",
        "Which TED talks focus on education?",
        "Find a talk about technology improving lives",
        "Recommend a TED talk about climate change",
    ]
    
    print("\nRetrieval test (embedding queries only, minimal cost)...")
    from lib.embeddings import embed_query
    from lib.pinecone_client import query_vectors
    from lib.rag import format_context_for_response, deduplicate_by_talk
    
    for query in test_queries[:2]:  # Just test 2 queries
        print(f"\nQuery: {query[:50]}...")
        query_vec = embed_query(query)
        results = query_vectors(query_vec, top_k=TOP_K, namespace=NAMESPACE)
        
        # Format and deduplicate
        context = format_context_for_response(results)
        deduplicated = deduplicate_by_talk(context)
        
        print(f"  Retrieved {len(results)} chunks → {len(deduplicated)} unique talks:")
        for c in deduplicated[:5]:
            print(f"    - [{c['talk_id']}] {c['title']} (score: {c['score']:.3f})")
    
    # Step 4: Test Full RAG
    print("\n--- Step 4: Testing Full RAG (with LLM) ---")
    if not confirm("Run full RAG test with LLM? This will cost ~$0.01 per query (y/n): "):
        print("Skipped LLM testing.")
        return
    
    # Temporarily update config to use experiment namespace
    import lib.rag as rag_module
    original_query = rag_module.query_rag
    
    def query_with_namespace(question, top_k=None, namespace=NAMESPACE):
        return original_query(question, top_k=top_k, namespace=namespace)
    
    rag_module.query_rag = query_with_namespace
    
    for query in test_queries[:2]:
        print(f"\n📝 Query: {query}")
        result = query_rag(query, top_k=TOP_K, namespace=NAMESPACE)
        print(f"✅ Response: {result['response'][:300]}...")
        print(f"   Sources: {[c['title'] for c in result['context'][:3]]}")
    
    print("\n" + "="*60)
    print("Experimentation Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review the results above")
    print("2. Adjust CHUNK_SIZE, OVERLAP_RATIO, TOP_K if needed")
    print("3. Run full indexing: python scripts/embed_and_index.py --chunks data/chunks_production.json")
    print("4. Deploy to Vercel: vercel --prod")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TED Talk RAG experimentation")
    parser.add_argument("--yes", "-y", action="store_true", 
                        help="Auto-confirm all prompts (non-interactive mode)")
    parser.add_argument("--reindex", action="store_true",
                        help="Force re-embedding even if vectors already exist (costs money!)")
    args = parser.parse_args()
    
    AUTO_CONFIRM = args.yes
    FORCE_REINDEX = args.reindex
    run_experiment()
