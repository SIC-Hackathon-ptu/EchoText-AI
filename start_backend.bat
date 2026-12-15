@echo off
cd /d "%~dp0"

echo Starting EchoText-AI Backend...

.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000 --reload

pause