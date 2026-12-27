@echo off
rem ChatLM-2 launcher (Windows): sets up a local environment on first run, then opens the app.
rem   chatlm2\app\run.bat               -> uses models\chatlm-2-Q8_0.gguf
rem   chatlm2\app\run.bat --port 8000 --no-vision
setlocal
cd /d "%~dp0..\.."

if not exist ".venv\Scripts\python.exe" (
  echo [ChatLM-2] Creating a local Python environment, one time only...
  python -m venv .venv || goto :error
)
".venv\Scripts\python.exe" -c "import llama_cpp, fastapi, uvicorn, jinja2" >nul 2>nul || (
  echo [ChatLM-2] Installing what the app needs, one time only...
  ".venv\Scripts\python.exe" -m pip install --quiet -r chatlm2\app\requirements.txt || goto :error
)

".venv\Scripts\python.exe" chatlm2\app\server.py %*
goto :eof

:error
echo [ChatLM-2] Setup failed. Make sure Python 3.10+ is installed and on PATH.
pause
