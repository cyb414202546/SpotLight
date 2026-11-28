@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. In this folder run: uv sync
  pause
  exit /b 1
)
netstat -ano | findstr "LISTENING" | findstr ":8080 " >nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:8080/"
  exit /b 0
)
start "" /b cmd /c "ping -n 3 127.0.0.1 >nul & start "" http://127.0.0.1:8080/"
".venv\Scripts\python.exe" -m highlight.cli serve
