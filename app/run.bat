@echo off
rem ChatLM launcher (Windows): sets up a local environment on first run, then opens the app.
rem   app\run.bat                     -> auto-picks the model (models\chatlm if present, else the base model)
rem   app\run.bat --model path\to\model --port 8000
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
  echo [ChatLM] Creating a local Python environment, one time only...
  python -m venv .venv || goto :error
  ".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
  ".venv\Scripts\python.exe" -m pip install --quiet -r app\requirements.txt || goto :error
)

".venv\Scripts\python.exe" app\server.py %*
goto :eof

:error
echo [ChatLM] Setup failed. Make sure Python 3.10+ is installed and on PATH.
pause
