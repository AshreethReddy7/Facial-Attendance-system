$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
Write-Host "Face Attendance System - setup" -ForegroundColor Cyan
$python311 = $null
try { $python311 = (& py -3.11 -c "import sys; print(sys.executable)").Trim() } catch {}
if (-not $python311) { Write-Host "Python 3.11 is required. Install it from https://www.python.org/downloads/release/python-3119/" -ForegroundColor Red; exit 1 }
$ExistingVenv = ".\venv\Scripts\python.exe"
if (Test-Path $ExistingVenv) {
    $venvVersion = (& $ExistingVenv -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
    if ($venvVersion -ne "3.11") {
        Write-Host "Replacing venv made with Python $venvVersion..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force ".\venv"
    }
}
if (-not (Test-Path $ExistingVenv)) { & py -3.11 -m venv .\venv }
$VenvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r .\requirements.txt
& $VenvPython -m pip install facenet-pytorch==2.6.0 --no-deps
& $VenvPython -c "import gradio, torch, torchvision, facenet_pytorch, faiss, pandas, sklearn; print('Dependencies OK')"
if ($LASTEXITCODE -ne 0) { throw "Dependency check failed." }
Write-Host "Setup complete. Run .\run.ps1" -ForegroundColor Green
