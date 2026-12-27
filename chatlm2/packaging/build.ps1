# Builds the ChatLM-2 Windows app and its installer.
#   powershell -ExecutionPolicy Bypass -File chatlm2\packaging\build.ps1
# Output: dist\ChatLM-2\ChatLM-2.exe and dist\ChatLM-2-Setup.exe. Needs the project's .venv and Inno Setup 6.
$ErrorActionPreference = "Stop"
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"

& $python chatlm2\packaging\prepare.py
if ($LASTEXITCODE) { throw "prepare.py failed" }

& $python -m PyInstaller chatlm2\packaging\chatlm2.spec --noconfirm --distpath dist --workpath chatlm2\packaging\build --log-level WARN
if ($LASTEXITCODE) { throw "PyInstaller failed" }

$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
          "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found: install it from jrsoftware.org" }
& $iscc /Q chatlm2\packaging\installer.iss
if ($LASTEXITCODE) { throw "Inno Setup failed" }
Get-Item dist\ChatLM-2-Setup.exe | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB) } }
