#!/usr/bin/env python3
"""
Local development server for testing the RAG API.

Usage:
    python local_server.py

Then test with:
    curl http://localhost:8001/api/stats
    curl -X POST http://localhost:8001/api/prompt -H "Content-Type: application/json" -d '{"question": "Find a TED talk about education"}'
"""
from __future__ import annotations
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib.config import get_stats
from lib.rag import query_rag


class RAGHandler(BaseHTTPRequestHandler):
    """HTTP handler for the RAG API."""
    
    def do_GET(self):
        """Handle GET requests."""
        if self.path == '/api/stats':
            self._send_json(200, get_stats())
        else:
            self._send_json(404, {"error": "Not found"})
    
    def do_POST(self):
        """Handle POST requests."""
        if self.path == '/api/prompt':
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(content_length)
                data = json.loads(body.decode('utf-8'))
                
                question = data.get("question", "")
                if not question:
                    self._send_json(400, {"error": "Question is required"})
                    return
                
                result = query_rag(question)
                self._send_json(200, result)
                
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON"})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
        else:
            self._send_json(404, {"error": "Not found"})
    
    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()
    
    def _send_json(self, status: int, data: dict):
        """Send JSON response."""
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode('utf-8'))
    
    def _set_cors_headers(self):
        """Set CORS headers."""
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
    
    def log_message(self, format, *args):
        """Custom log format."""
        print(f"[{self.log_date_time_string()}] {args[0]}")


def main():
    port = 8001
    server = HTTPServer(('localhost', port), RAGHandler)
    print(f"🚀 RAG API Server running at http://localhost:{port}")
    print(f"   GET  /api/stats  - Get configuration")
    print(f"   POST /api/prompt - Query the RAG system")
    print(f"\nPress Ctrl+C to stop")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Server stopped")


if __name__ == "__main__":
    main()

