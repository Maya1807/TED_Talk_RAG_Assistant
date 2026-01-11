"""
Data Preprocessing Script for TED Talk RAG.

Loads the TED talks CSV, chunks transcripts, and saves for embedding.
"""
from __future__ import annotations
import pandas as pd
import tiktoken
import json
import os
import sys
from typing import Generator, Tuple, List, Dict, Optional

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.config import CHUNK_SIZE, OVERLAP_RATIO

# Initialize tokenizer for accurate token counting
ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in a text string."""
    return len(ENCODING.encode(text))


def create_chunks(text: str, chunk_size: int, overlap_ratio: float) -> Generator[Tuple[str, int], None, None]:
    """
    Chunk text into overlapping segments based on token count.
    
    Args:
        text: The text to chunk
        chunk_size: Maximum tokens per chunk
        overlap_ratio: Fraction of overlap between chunks (0-0.3)
        
    Yields:
        Tuple of (chunk_text, chunk_index)
    """
    if not text or not text.strip():
        return
    
    # Encode text to tokens
    tokens = ENCODING.encode(text)
    total_tokens = len(tokens)
    
    if total_tokens == 0:
        return
    
    # If text fits in one chunk, return it
    if total_tokens <= chunk_size:
        yield ENCODING.decode(tokens), 0
        return
    
    # Calculate step size (how many tokens to advance)
    overlap_tokens = int(chunk_size * overlap_ratio)
    step_size = chunk_size - overlap_tokens
    
    chunk_index = 0
    start = 0
    
    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)
        chunk_tokens = tokens[start:end]
        chunk_text = ENCODING.decode(chunk_tokens)
        
        yield chunk_text, chunk_index
        
        chunk_index += 1
        start += step_size
        
        # Prevent infinite loop if step_size is 0
        if step_size <= 0:
            break


def load_ted_data(csv_path: str) -> pd.DataFrame:
    """Load TED talks data from CSV."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} TED talks")
    return df


def preprocess_talks(
    df: pd.DataFrame,
    chunk_size: int = None,
    overlap_ratio: float = None,
    max_talks: int = None,
    random_sample: bool = False,
    random_seed: int = 42
) -> List[Dict]:
    """
    Preprocess TED talks into chunks ready for embedding.
    
    Args:
        df: DataFrame with TED talks data
        chunk_size: Token size per chunk (uses config default if None)
        overlap_ratio: Overlap between chunks (uses config default if None)
        max_talks: Limit number of talks to process (for experimentation)
        random_sample: If True, randomly sample talks; otherwise take first N
        random_seed: Random seed for reproducible sampling
        
    Returns:
        List of chunk dictionaries with text and metadata
    """
    if chunk_size is None:
        chunk_size = CHUNK_SIZE
    if overlap_ratio is None:
        overlap_ratio = OVERLAP_RATIO
    
    # Optionally limit talks for experimentation
    if max_talks is not None:
        if random_sample:
            df = df.sample(n=min(max_talks, len(df)), random_state=random_seed)
        else:
            df = df.head(max_talks)
        print(f"Processing {len(df)} talks (subset)")
    
    chunks = []
    
    for _, row in df.iterrows():
        talk_id = str(row.get('talk_id', ''))
        title = str(row.get('title', ''))
        speaker = str(row.get('speaker_1', ''))
        description = str(row.get('description', ''))
        transcript = str(row.get('transcript', ''))
        topics = str(row.get('topics', ''))
        
        # Skip talks without transcripts
        if not transcript or transcript == 'nan' or len(transcript.strip()) < 50:
            continue
        
        # Create metadata header for context
        metadata_header = f"Title: {title}\nSpeaker: {speaker}\nTopics: {topics}\n\n"
        
        # Chunk the transcript
        for chunk_text, chunk_index in create_chunks(transcript, chunk_size, overlap_ratio):
            # Prepend metadata to first chunk only (to save tokens)
            if chunk_index == 0:
                full_text = metadata_header + chunk_text
            else:
                full_text = chunk_text
            
            chunk_data = {
                "id": f"{talk_id}_chunk_{chunk_index}",
                "text": full_text,
                "chunk": chunk_text,  # Raw chunk without metadata header
                "metadata": {
                    "talk_id": talk_id,
                    "title": title,
                    "speaker": speaker,
                    "description": description,
                    "topics": topics,
                    "chunk_index": chunk_index,
                }
            }
            chunks.append(chunk_data)
    
    print(f"Created {len(chunks)} chunks from {len(df)} talks")
    print(f"Chunk size: {chunk_size} tokens, Overlap: {overlap_ratio*100}%")
    
    return chunks


def save_chunks(chunks: List[Dict], output_path: str):
    """Save chunks to JSON file for reuse."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(chunks)} chunks to {output_path}")


def load_chunks(input_path: str) -> List[Dict]:
    """Load chunks from JSON file."""
    with open(input_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks from {input_path}")
    return chunks


def get_chunk_stats(chunks: List[Dict]) -> Dict:
    """Calculate statistics about the chunks."""
    token_counts = [count_tokens(chunk['text']) for chunk in chunks]
    
    return {
        "total_chunks": len(chunks),
        "total_tokens": sum(token_counts),
        "avg_tokens_per_chunk": sum(token_counts) / len(token_counts) if chunks else 0,
        "min_tokens": min(token_counts) if token_counts else 0,
        "max_tokens": max(token_counts) if token_counts else 0,
        "unique_talks": len(set(c['metadata']['talk_id'] for c in chunks)),
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess TED talks for RAG")
    parser.add_argument("--csv", default="data/ted_talks_en.csv", help="Path to CSV file")
    parser.add_argument("--output", default="data/chunks.json", help="Output JSON file")
    parser.add_argument("--chunk-size", type=int, default=None, help="Chunk size in tokens")
    parser.add_argument("--overlap", type=float, default=None, help="Overlap ratio (0-0.3)")
    parser.add_argument("--max-talks", type=int, default=None, help="Limit number of talks")
    parser.add_argument("--random", action="store_true", help="Randomly sample talks")
    parser.add_argument("--stats-only", action="store_true", help="Only show stats, don't save")
    
    args = parser.parse_args()
    
    # Load data
    df = load_ted_data(args.csv)
    
    # Preprocess
    chunks = preprocess_talks(
        df,
        chunk_size=args.chunk_size,
        overlap_ratio=args.overlap,
        max_talks=args.max_talks,
        random_sample=args.random,
    )
    
    # Show stats
    stats = get_chunk_stats(chunks)
    print("\nChunk Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:,.2f}" if isinstance(value, float) else f"  {key}: {value:,}")
    
    # Estimate embedding cost
    cost_per_million = 0.02  # text-embedding-3-small
    estimated_cost = (stats['total_tokens'] / 1_000_000) * cost_per_million
    print(f"\nEstimated embedding cost: ${estimated_cost:.4f}")
    
    # Save chunks
    if not args.stats_only:
        save_chunks(chunks, args.output)

