"""
RAG Pipeline - Core retrieval and generation logic.
"""
from __future__ import annotations
from typing import List, Dict
from lib.config import SYSTEM_PROMPT, TOP_K
from lib.embeddings import embed_query
from lib.llm import generate_response
from lib.pinecone_client import query_vectors


def build_user_prompt(question: str, context_chunks: List[Dict]) -> str:
    """
    Build the user prompt with retrieved context.
    
    Args:
        question: The user's question
        context_chunks: List of retrieved chunks with metadata
        
    Returns:
        Formatted user prompt with context
    """
    context_parts = []
    
    for i, chunk in enumerate(context_chunks, 1):
        # Context is already flattened from format_context_for_response
        title = chunk.get("title", "Unknown")
        speaker = chunk.get("speaker", "Unknown")
        text = chunk.get("chunk", chunk.get("text", ""))
        
        context_parts.append(
            f"[{i}] Talk: \"{title}\" by {speaker}\n"
            f"Transcript excerpt:\n{text}\n"
        )
    
    context_text = "\n---\n".join(context_parts)
    
    user_prompt = f"""Based on the following TED Talk excerpts, please answer the question.\n\n

CONTEXT:\n
{context_text}\n\n

QUESTION: {question}\n\n

Please provide a helpful answer based only on the context above."""
    
    return user_prompt


def format_context_for_response(matches: list) -> List[Dict]:
    """
    Format Pinecone matches for the API response.
    
    Args:
        matches: List of Pinecone match objects
        
    Returns:
        List of context dicts with talk_id, title, speaker, chunk, score
    """
    context = []
    
    for match in matches:
        metadata = match.metadata if hasattr(match, 'metadata') else match.get('metadata', {})
        context.append({
            "talk_id": str(metadata.get("talk_id", "")),
            "title": metadata.get("title", ""),
            "speaker": metadata.get("speaker", ""),
            "chunk": metadata.get("chunk", metadata.get("text", "")),
            "score": float(match.score if hasattr(match, 'score') else match.get('score', 0))
        })
    
    return context


def deduplicate_by_talk(context: List[Dict]) -> List[Dict]:
    """
    Deduplicate context chunks by talk_id, keeping only the highest-scoring chunk per talk.

    Args:
        context: List of context dicts with talk_id and score

    Returns:
        Deduplicated list with one chunk per unique talk
    """
    # Group by talk_id, keeping the highest score for each
    best_by_talk = {}

    for chunk in context:
        talk_id = chunk.get("talk_id", "")
        score = chunk.get("score", 0)

        if talk_id not in best_by_talk or score > best_by_talk[talk_id]["score"]:
            best_by_talk[talk_id] = chunk

    # Return sorted by score (highest first)
    deduplicated = list(best_by_talk.values())
    deduplicated.sort(key=lambda x: x.get("score", 0), reverse=True)

    return deduplicated


def retrieve_with_diversity(query_vector: List[float], min_unique_talks: int = 3,
                            initial_top_k: int = None, namespace: str = "") -> list:
    """
    Retrieve chunks ensuring minimum unique talks for list queries.
    Re-queries Pinecone with exclusion filter if initial results lack diversity.

    Args:
        query_vector: The embedded query vector
        min_unique_talks: Minimum number of unique talks to retrieve (default 3)
        initial_top_k: Number of chunks per query (uses config default if None)
        namespace: Pinecone namespace to search

    Returns:
        List of Pinecone match objects

    Cost: Only 1 embedding call. May do 1-3 Pinecone queries (free).
    """
    if initial_top_k is None:
        initial_top_k = TOP_K

    all_matches = []
    seen_talk_ids = set()
    max_iterations = 3  # Safety limit

    for _ in range(max_iterations):
        # Query with exclusion filter (if not first iteration)
        exclude = list(seen_talk_ids) if seen_talk_ids else None
        matches = query_vectors(query_vector, top_k=initial_top_k,
                               namespace=namespace, exclude_talk_ids=exclude)

        if not matches:
            break  # No more results

        # Add new matches and track seen talks
        for match in matches:
            metadata = match.metadata if hasattr(match, 'metadata') else match.get('metadata', {})
            talk_id = metadata.get("talk_id", "")
            all_matches.append(match)
            seen_talk_ids.add(talk_id)

        # Check if we have enough unique talks
        if len(seen_talk_ids) >= min_unique_talks:
            break

    return all_matches


def query_rag(question: str, top_k: int = None, namespace: str = "", deduplicate: bool = True,
              min_unique_talks: int = 3) -> dict:
    """
    Main RAG query function.

    Args:
        question: The user's question
        top_k: Number of chunks to retrieve (uses config default if not specified)
        namespace: Pinecone namespace to search
        deduplicate: If True, keep only the best chunk per talk (default: True)
        min_unique_talks: Minimum unique talks to retrieve for list queries (default: 3)

    Returns:
        Dict with response, context, and Augmented_prompt
    """
    if top_k is None:
        top_k = TOP_K

    # Step 1: Embed the question
    query_vector = embed_query(question)

    # Step 2: Search Pinecone with diversity guarantee (ensures min unique talks)
    matches = retrieve_with_diversity(
        query_vector,
        min_unique_talks=min_unique_talks,
        initial_top_k=top_k,
        namespace=namespace
    )
    
    # Step 3: Format context for the response
    context = format_context_for_response(matches)
    
    # Step 4: Deduplicate by talk_id (keep best chunk per talk)
    if deduplicate:
        context = deduplicate_by_talk(context)
    
    # Step 5: Build the augmented prompt
    user_prompt = build_user_prompt(question, context)
    
    # Step 6: Generate response from LLM
    try:
        response_text = generate_response(user_prompt, SYSTEM_PROMPT)
    except Exception as e:
        # If LLM is unavailable, return error message with context still available
        response_text = (
            f"⚠️ Unable to generate response: {str(e)}\n\n"
            f"However, I found {len(context)} relevant TED talk(s). "
            f"Here are the talks that might answer your question:\n\n"
        )
        for i, ctx in enumerate(context[:5], 1):
            response_text += f"{i}. \"{ctx.get('title', 'Unknown')}\" by {ctx.get('speaker', 'Unknown')}\n"
    
    # Return the complete response
    return {
        "response": response_text,
        "context": context,
        "Augmented_prompt": {
            "System": SYSTEM_PROMPT,
            "User": user_prompt
        }
    }

