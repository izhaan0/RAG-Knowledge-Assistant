#!/usr/bin/env python3
"""
Startup script for RAG Knowledge Assistant
Starts both FastAPI backend and Streamlit frontend
"""

import subprocess
import sys
import time
import os
from threading import Thread

def start_backend():
    """Start FastAPI backend"""
    print("🚀 Starting FastAPI backend...")
    subprocess.run([
        sys.executable, "-m", "uvicorn", 
        "app.main:app", 
        "--host", "127.0.0.1", 
        "--port", "8000",
        "--reload"
    ])

def start_frontend():
    """Start Streamlit frontend"""
    print("🎨 Starting Streamlit frontend...")
    time.sleep(3)  # Wait for backend to start
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", 
        "frontend/app.py",
        "--server.port", "8501",
        "--server.address", "127.0.0.1"
    ])

def main():
    """Start both services"""
    print("🤖 RAG Knowledge Assistant")
    print("=" * 50)
    
    # Check if .env file exists
    if not os.path.exists('.env'):
        print("⚠️  Warning: .env file not found. Please create one with your API keys.")
        print("   Copy .env.example to .env and fill in your OpenAI API key.")
    
    # Start backend in a separate thread
    backend_thread = Thread(target=start_backend, daemon=True)
    backend_thread.start()
    
    # Start frontend in main thread
    try:
        start_frontend()
    except KeyboardInterrupt:
        print("\n👋 Shutting down RAG Knowledge Assistant...")
        sys.exit(0)

if __name__ == "__main__":
    main()