#!/bin/bash

cd "$(dirname "$0")"

source venv/bin/activate

echo "Starting Backend..."
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &

# wait for backend to boot
sleep 5

echo "Starting Frontend..."
streamlit run ui/app.py --server.port 8501
