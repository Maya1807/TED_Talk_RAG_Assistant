#!/usr/bin/env python3
"""
Retrieval-Only Testing Script for TED Talk RAG.

Tests embedding and Pinecone retrieval WITHOUT LLM calls.
Cost: ~$0.0001 total (just query embeddings, cached after first run).

Usage:
    python test_retrieval.py
"""
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.embeddings import embed_query, get_cache_stats
from lib.pinecone_client import get_index
from lib.config import TOP_K


# Test queries for each query type (from assignment)
TEST_QUERIES = [
    {
        "type": "1. Fact Retrieval",
        "query": "Find a TED talk that discusses overcoming fear or anxiety",
        "expect": "Should return talks about fear, anxiety, stage fright, etc."
    },
    {
        "type": "2. Topic Listing",
        "query": "Which TED talks focus on education or learning?",
        "expect": "Should return multiple distinct talks about education"
    },
    {
        "type": "3. Key Idea Summary",
        "query": "Find a TED talk about technology improving people's lives",
        "expect": "Should return talks about technology and human impact"
    },
    {
        "type": "4. Recommendation",
        "query": "TED talk about climate change and what individuals can do",
        "expect": "Should return talks about climate action and individual responsibility"
    },
]


def test_retrieval(query: str, top_k: int = None) -> dict:
    """
    Test retrieval for a single query without LLM.

    Returns:
        dict with query, results, and unique talks count
    """
    if top_k is None:
        top_k = TOP_K

    # Embed query (uses cache if available)
    embedding = embed_query(query)

    # Query Pinecone
    index = get_index()
    results = index.query(
        vector=embedding,
        top_k=top_k,
        include_metadata=True,
        namespace=""
    )

    # Extract results
    matches = []
    seen_talks = set()

    for match in results.matches:
        talk_id = match.metadata.get("talk_id", "unknown")
        title = match.metadata.get("title", "Unknown")

        matches.append({
            "score": round(match.score, 4),
            "talk_id": talk_id,
            "title": title,
            "is_new_talk": talk_id not in seen_talks
        })
        seen_talks.add(talk_id)

    return {
        "query": query,
        "top_k": top_k,
        "total_chunks": len(matches),
        "unique_talks": len(seen_talks),
        "matches": matches
    }


def print_results(result: dict, query_type: str, expectation: str):
    """Pretty print retrieval results."""
    print(f"\n{'='*60}")
    print(f"Query Type: {query_type}")
    print(f"{'='*60}")
    print(f"Query: {result['query']}")
    print(f"Expected: {expectation}")
    print(f"\nResults: {result['total_chunks']} chunks from {result['unique_talks']} unique talks")
    print(f"\nTop matches:")

    for i, match in enumerate(result['matches'][:5], 1):
        new_marker = " [NEW TALK]" if match['is_new_talk'] else ""
        print(f"  {i}. Score: {match['score']:.4f} | {match['title']}{new_marker}")

    # Check diversity for topic listing queries
    if "2." in query_type:
        if result['unique_talks'] >= 3:
            print(f"\n  [PASS] Retrieved {result['unique_talks']} unique talks (need >= 3)")
        else:
            print(f"\n  [WARN] Only {result['unique_talks']} unique talks (need >= 3)")


def main():
    print("="*60)
    print("TED Talk RAG - Retrieval-Only Testing")
    print("="*60)
    print(f"Configuration: TOP_K = {TOP_K}")

    # Show cache stats
    cache_stats = get_cache_stats()
    print(f"Query cache: {cache_stats['cached_queries']} cached queries")

    print("\nRunning retrieval tests (NO LLM CALLS)...")

    all_results = []

    for test in TEST_QUERIES:
        result = test_retrieval(test["query"])
        all_results.append(result)
        print_results(result, test["type"], test["expect"])

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    total_unique = sum(r['unique_talks'] for r in all_results)
    avg_unique = total_unique / len(all_results)

    print(f"Total queries tested: {len(TEST_QUERIES)}")
    print(f"Average unique talks per query: {avg_unique:.1f}")

    # Updated cache stats
    cache_stats = get_cache_stats()
    print(f"Query cache now has: {cache_stats['cached_queries']} cached queries")

    print("\nCost breakdown:")
    print(f"  - Embedding calls: {len(TEST_QUERIES)} queries")
    print(f"  - Estimated cost: ~$0.0001 (or $0 if cached)")
    print(f"  - LLM calls: $0 (retrieval only)")

    print("\n[INFO] Next step: Run full RAG tests with 'python tests/test_api.py'")


if __name__ == "__main__":
    main()
