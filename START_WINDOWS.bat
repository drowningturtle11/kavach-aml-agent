@echo off
cd /d "%~dp0"
echo Installing / checking requirements (first time takes 2-3 minutes)...
python -m pip install -r requirements.txt --quiet
if errorlevel 1 (
  echo.
  echo Python was not found. Install Python 3.11+ from python.org and TICK "Add Python to PATH", then run this again.
  pause
  exit /b
)
echo Starting KAVACH... your browser will open at http://localhost:8501
python -m streamlit run app.py
pause
