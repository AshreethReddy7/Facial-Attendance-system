$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
$VenvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) { & powershell -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot "setup.ps1") }
& $VenvPython .\main.py
