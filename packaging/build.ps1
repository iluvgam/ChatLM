# Builds the ChatLM Windows app and its installer.
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
# Output: dist\ChatLM\ChatLM.exe (the app folder) and dist\ChatLM-Setup.exe (the installer).
# Needs: the project's .venv (with pyinstaller, pywebview, llama-cpp-python, torch, transformers),
# the models (models\chatlm-360m-persona-Q8_0.gguf, SmolVLM-500M-Instruct in the Hugging Face cache)
# and Inno Setup 6.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"

& $python packaging\prepare.py
if ($LASTEXITCODE) { throw "prepare.py failed" }

& $python -m PyInstaller packaging\chatlm.spec --noconfirm --distpath dist --workpath packaging\build --log-level WARN
if ($LASTEXITCODE) { throw "PyInstaller failed" }

$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
          "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found: install it from jrsoftware.org" }
& $iscc /Q packaging\installer.iss
if ($LASTEXITCODE) { throw "Inno Setup failed" }
Get-Item dist\ChatLM-Setup.exe | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB) } }
