"""
Experimentation Framework for TED Talk RAG.

This script helps optimize hyperparameters while staying within budget.
Run experiments on small subsets before scaling to full dataset.
"""
from __future__ import annotations
import json
import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Optional

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.embeddings import embed_query, embed_documents
from lib.pinecone_client import query_vectors, get_index, delete_namespace, upsert_vectors, create_index_if_not_exists
from lib.llm import generate_response
from lib.config import SYSTEM_PROMPT, CHUNK_SIZE, OVERLAP_RATIO, TOP_K
from scripts.preprocess import load_ted_data, preprocess_talks, save_chunks, load_chunks, get_chunk_stats, count_tokens


# Test queries covering all 4 query types from the assignment
TEST_QUERIES = [
    # Type 1: Precise Fact Retrieval
    {
        "type": "fact_retrieval",
        "query": "Find a TED talk that discusses overcoming fear or anxiety. Provide the title and speaker.",
    },
    {
        "type": "fact_retrieval", 
        "query": "Which TED talk discusses the importance of sleep?",
    },
    
    # Type 2: Multi-Result Topic Listing
    {
        "type": "topic_listing",
        "query": "Which TED talks focus on education or learning? Return a list of exactly 3 talk titles.",
    },
    {
        "type": "topic_listing",
        "query": "List 3 TED talks about technology and innovation.",
    },
    
    # Type 3: Key Idea Summary
    {
        "type": "summary",
        "query": "Find a TED talk where the speaker talks about technology improving people's lives. Provide the title and a short summary of the key idea.",
    },
    {
        "type": "summary",
        "query": "Find a TED talk about creativity. Summarize the main message.",
    },
    
    # Type 4: Recommendation with Justification
    {
        "type": "recommendation",
        "query": "I'm looking for a TED talk about climate change and what individuals can do. Which talk would you recommend?",
    },
    {
        "type": "recommendation",
        "query": "Recommend a TED talk for someone interested in leadership.",
    },
]


def run_retrieval_test(
    query: str,
    namespace: str = "experiment",
    top_k_values: List[int] = None
) -> Dict:
    """
    Test retrieval quality for a query without calling the LLM.
    
    Args:
        query: The test query
        namespace: Pinecone namespace to search
        top_k_values: List of top_k values to test
        
    Returns:
        Dict with results for each top_k value
    """
    if top_k_values is None:
        top_k_values = [3, 5, 10]
    
    # Embed query
    query_vector = embed_query(query)
    
    results = {}
    
    for top_k in top_k_values:
        matches = query_vectors(query_vector, top_k=top_k, namespace=namespace)
        
        results[f"top_k_{top_k}"] = {
            "matches": [
                {
                    "talk_id": m.metadata.get("talk_id"),
                    "title": m.metadata.get("title"),
                    "speaker": m.metadata.get("speaker"),
                    "score": float(m.score),
                    "chunk_preview": m.metadata.get("chunk", "")[:200] + "..."
                }
                for m in matches
            ]
        }
    
    return results


def run_full_rag_test(
    query: str,
    namespace: str = "experiment",
    top_k: int = 5
) -> Dict:
    """
    Run a full RAG test including LLM call.
    
    Args:
        query: The test query
        namespace: Pinecone namespace to search
        top_k: Number of chunks to retrieve
        
    Returns:
        Dict with response and cost estimate
    """
    from lib.rag import query_rag, build_user_prompt
    
    # Get results (this calls the LLM)
    result = query_rag(query, top_k=top_k, namespace=namespace)
    
    # Estimate token usage
    user_prompt = result["Augmented_prompt"]["User"]
    system_prompt = result["Augmented_prompt"]["System"]
    response = result["response"]
    
    input_tokens = count_tokens(user_prompt) + count_tokens(system_prompt)
    output_tokens = count_tokens(response)
    
    # Cost estimation (gpt-5-mini pricing)
    input_cost = (input_tokens / 1_000_000) * 0.25
    output_cost = (output_tokens / 1_000_000) * 2.00
    total_cost = input_cost + output_cost
    
    return {
        "query": query,
        "response": result["response"],
        "context_talks": [c["title"] for c in result["context"]],
        "tokens": {
            "input": input_tokens,
            "output": output_tokens,
        },
        "estimated_cost": total_cost,
    }


def experiment_chunking(
    csv_path: str,
    chunk_sizes: List[int] = None,
    overlap_ratios: List[float] = None,
    num_talks: int = 50,
    output_dir: str = "experiments"
) -> Dict:
    """
    Test different chunking configurations on a subset of talks.
    
    Args:
        csv_path: Path to TED talks CSV
        chunk_sizes: List of chunk sizes to test
        overlap_ratios: List of overlap ratios to test  
        num_talks: Number of talks to sample
        output_dir: Directory to save experiment results
        
    Returns:
        Dict with stats for each configuration
    """
    if chunk_sizes is None:
        chunk_sizes = [512, 1024, 1536]
    if overlap_ratios is None:
        overlap_ratios = [0.1, 0.2, 0.25]
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    df = load_ted_data(csv_path)
    
    results = {}
    
    for chunk_size in chunk_sizes:
        for overlap in overlap_ratios:
            config_name = f"cs{chunk_size}_ov{int(overlap*100)}"
            print(f"\n--- Testing {config_name} ---")
            
            # Preprocess with this configuration
            chunks = preprocess_talks(
                df,
                chunk_size=chunk_size,
                overlap_ratio=overlap,
                max_talks=num_talks,
                random_sample=True
            )
            
            # Get stats
            stats = get_chunk_stats(chunks)
            
            # Estimate embedding cost
            embedding_cost = (stats['total_tokens'] / 1_000_000) * 0.02
            
            results[config_name] = {
                "chunk_size": chunk_size,
                "overlap_ratio": overlap,
                "num_talks": num_talks,
                **stats,
                "estimated_embedding_cost": embedding_cost
            }
            
            # Save chunks for this config
            chunks_path = os.path.join(output_dir, f"chunks_{config_name}.json")
            save_chunks(chunks, chunks_path)
    
    # Save results summary
    summary_path = os.path.join(output_dir, "chunking_experiment_results.json")
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved experiment results to {summary_path}")
    
    return results


def experiment_retrieval(
    chunks_path: str,
    namespace: str = "experiment",
    test_queries: List[Dict] = None,
    top_k_values: List[int] = None,
    clear_first: bool = True,
    output_dir: str = "experiments"
) -> Dict:
    """
    Test retrieval quality with different top_k values.
    
    Args:
        chunks_path: Path to chunks JSON
        namespace: Pinecone namespace to use
        test_queries: List of test query dicts
        top_k_values: List of top_k values to test
        clear_first: If True, reindex before testing
        output_dir: Directory to save results
        
    Returns:
        Dict with retrieval results
    """
    if top_k_values is None:
        top_k_values = [3, 5, 10]
    
    os.makedirs(output_dir, exist_ok=True)
    
    if test_queries is None:
        test_queries = TEST_QUERIES
    
    if clear_first:
        print("Reindexing chunks...")
        chunks = load_chunks(chunks_path)
        
        # Embed and index
        texts = [c['text'] for c in chunks]
        print(f"Embedding {len(texts)} chunks...")
        embeddings = embed_documents(texts)
        
        # Prepare vectors
        vectors = [
            {
                "id": chunk['id'],
                "values": emb,
                "metadata": {
                    **chunk['metadata'],
                    "chunk": chunk['chunk'],
                    "text": chunk['text'][:1000],
                }
            }
            for chunk, emb in zip(chunks, embeddings)
        ]
        
        # Index
        create_index_if_not_exists()
        delete_namespace(namespace)
        time.sleep(1)  # Wait for deletion
        upsert_vectors(vectors, namespace=namespace)
        time.sleep(2)  # Wait for indexing
    
    # Run retrieval tests
    print("\nRunning retrieval tests...")
    results = []
    
    for q in test_queries:
        print(f"  Testing: {q['query'][:50]}...")
        result = run_retrieval_test(q['query'], namespace=namespace, top_k_values=top_k_values)
        result["query_info"] = q
        results.append(result)
    
    # Save results
    results_path = os.path.join(output_dir, "retrieval_experiment_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved retrieval results to {results_path}")
    
    return results


def experiment_full_rag(
    namespace: str = "experiment",
    test_queries: List[Dict] = None,
    top_k: int = 5,
    output_dir: str = "experiments"
) -> Dict:
    """
    Run full RAG tests with LLM calls (uses budget!).
    
    Args:
        namespace: Pinecone namespace to search
        test_queries: List of test query dicts (uses subset by default)
        top_k: Number of chunks to retrieve
        output_dir: Directory to save results
        
    Returns:
        Dict with RAG results and cost summary
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if test_queries is None:
        # Use a small subset for cost control
        test_queries = TEST_QUERIES[:4]  # One of each type
    
    print(f"\n⚠️  This will make {len(test_queries)} LLM calls!")
    response = input("Proceed? (y/n): ")
    if response.lower() != 'y':
        print("Aborted.")
        return {}
    
    results = []
    total_cost = 0
    
    for q in test_queries:
        print(f"\nTesting: {q['query'][:50]}...")
        result = run_full_rag_test(q['query'], namespace=namespace, top_k=top_k)
        result["query_type"] = q['type']
        results.append(result)
        total_cost += result["estimated_cost"]
        print(f"  Cost: ${result['estimated_cost']:.6f}")
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "top_k": top_k,
        "namespace": namespace,
        "total_queries": len(results),
        "total_estimated_cost": total_cost,
        "results": results
    }
    
    # Save results
    results_path = os.path.join(output_dir, "rag_experiment_results.json")
    with open(results_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📊 Experiment Summary:")
    print(f"  Queries tested: {len(results)}")
    print(f"  Total estimated cost: ${total_cost:.6f}")
    print(f"  Saved to: {results_path}")
    
    return summary


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Experimentation Framework")
    subparsers = parser.add_subparsers(dest="command", help="Experiment type")
    
    # Chunking experiment
    chunk_parser = subparsers.add_parser("chunking", help="Test chunking configurations")
    chunk_parser.add_argument("--csv", default="data/ted_talks_en.csv", help="CSV file path")
    chunk_parser.add_argument("--talks", type=int, default=50, help="Number of talks to sample")
    chunk_parser.add_argument("--output", default="experiments", help="Output directory")
    
    # Retrieval experiment
    retrieve_parser = subparsers.add_parser("retrieval", help="Test retrieval quality")
    retrieve_parser.add_argument("--chunks", required=True, help="Chunks JSON path")
    retrieve_parser.add_argument("--namespace", default="experiment", help="Pinecone namespace")
    retrieve_parser.add_argument("--output", default="experiments", help="Output directory")
    retrieve_parser.add_argument("--no-reindex", action="store_true", help="Skip reindexing")
    
    # Full RAG experiment
    rag_parser = subparsers.add_parser("rag", help="Test full RAG pipeline (uses budget!)")
    rag_parser.add_argument("--namespace", default="experiment", help="Pinecone namespace")
    rag_parser.add_argument("--top-k", type=int, default=5, help="Top K for retrieval")
    rag_parser.add_argument("--output", default="experiments", help="Output directory")
    
    args = parser.parse_args()
    
    if args.command == "chunking":
        experiment_chunking(
            csv_path=args.csv,
            num_talks=args.talks,
            output_dir=args.output
        )
    
    elif args.command == "retrieval":
        experiment_retrieval(
            chunks_path=args.chunks,
            namespace=args.namespace,
            clear_first=not args.no_reindex,
            output_dir=args.output
        )
    
    elif args.command == "rag":
        experiment_full_rag(
            namespace=args.namespace,
            top_k=args.top_k,
            output_dir=args.output
        )
    
    else:
        parser.print_help()

