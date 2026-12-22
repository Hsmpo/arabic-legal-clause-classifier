@echo off
REM One-click start on Windows: creates a virtual environment the first time, then opens the app.
cd /d %~dp0
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
  call .venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
if not exist models\a5_char_svm.joblib python -m src.train
streamlit run app\app.py
