#!/bin/bash
cd "$(dirname "$0")"
echo "Installing / checking requirements (first time takes 2-3 minutes)..."
python3 -m pip install -r requirements.txt --quiet || { echo "Install Python 3.11+ from python.org first."; read; exit 1; }
echo "Starting KAVACH... your browser will open at http://localhost:8501"
python3 -m streamlit run app.py
