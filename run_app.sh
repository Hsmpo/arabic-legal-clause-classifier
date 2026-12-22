#!/usr/bin/env bash
# One-click start on macOS / Linux
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi
[ -f models/a5_char_svm.joblib ] || python -m src.train
streamlit run app/app.py
