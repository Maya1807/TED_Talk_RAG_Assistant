#!/usr/bin/env python3
"""
Test script for the TED Talk RAG API.

Tests both endpoints locally or against a deployed URL.

Usage:
    python test_api.py                    # Test localhost:8000
    python test_api.py https://your-app.vercel.app  # Test deployed app
"""
from __future__ import annotations
import json
import sys
import urllib.request
import urllib.error


def test_stats(base_url: str) -> bool:
    """Test GET /api/stats endpoint."""
    print("\n📊 Testing GET /api/stats")
    url = f"{base_url}/api/stats"
    
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode())
            
            print(f"   Status: {response.status}")
            print(f"   Response: {json.dumps(data, indent=2)}")
            
            # Validate response format
            required_fields = ["chunk_size", "overlap_ratio", "top_k"]
            for field in required_fields:
                if field not in data:
                    print(f"   ❌ Missing field: {field}")
                    return False
            
            print("   ✅ Stats endpoint working correctly")
            return True
            
    except urllib.error.URLError as e:
        print(f"   ❌ Error: {e}")
        return False


def test_prompt(base_url: str, question: str) -> bool:
    """Test POST /api/prompt endpoint."""
    print(f"\n💬 Testing POST /api/prompt")
    print(f"   Question: {question}")
    url = f"{base_url}/api/prompt"
    
    try:
        payload = json.dumps({"question": question}).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=payload,
            headers={'Content-Type': 'application/json'},
            method='POST'
        )
        
        with urllib.request.urlopen(req, timeout=60) as response:
            data = json.loads(response.read().decode())
            
            print(f"   Status: {response.status}")
            
            # Validate response format
            if "response" in data:
                print(f"   Response: {data['response'][:200]}...")
            else:
                print(f"   ❌ Missing 'response' field")
                return False
            
            if "context" in data:
                print(f"   Context chunks: {len(data['context'])}")
                for ctx in data['context'][:2]:
                    print(f"      - {ctx.get('title', 'Unknown')} (score: {ctx.get('score', 0):.3f})")
            else:
                print(f"   ❌ Missing 'context' field")
                return False
            
            if "Augmented_prompt" in data:
                ap = data['Augmented_prompt']
                if "System" in ap and "User" in ap:
                    print(f"   Augmented_prompt: ✓ System, ✓ User")
                else:
                    print(f"   ❌ Augmented_prompt missing System or User")
                    return False
            else:
                print(f"   ❌ Missing 'Augmented_prompt' field")
                return False
            
            print("   ✅ Prompt endpoint working correctly")
            return True
            
    except urllib.error.URLError as e:
        print(f"   ❌ Error: {e}")
        return False


def main():
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001"
    
    print("="*60)
    print("TED Talk RAG API Test")
    print("="*60)
    print(f"Testing: {base_url}")
    
    # Test queries covering all 4 types
    test_queries = [
        "Find a TED talk that discusses overcoming fear or anxiety. Provide the title and speaker.",
        "Which TED talks focus on education or learning? Return a list of exactly 3 talk titles.",
        "Find a TED talk about technology improving people's lives. Provide a short summary.",
        "Recommend a TED talk about climate change and what individuals can do.",
    ]
    
    # Test stats endpoint
    stats_ok = test_stats(base_url)
    
    # Test prompt endpoint (just one query to save budget)
    prompt_ok = test_prompt(base_url, test_queries[0])
    
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    print(f"   /api/stats:  {'✅ PASS' if stats_ok else '❌ FAIL'}")
    print(f"   /api/prompt: {'✅ PASS' if prompt_ok else '❌ FAIL'}")
    
    if stats_ok and prompt_ok:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n⚠️  Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

