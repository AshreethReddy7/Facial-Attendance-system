"""Stable entry point for the Face Attendance System."""
from pathlib import Path
import os
import sys
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
try:
    from src.app import build_app
except ModuleNotFoundError as exc:
    print(f"Missing dependency: {exc.name or 'a dependency'}")
    print("Run .\\setup.ps1 in PowerShell, then run .\\run.ps1")
    sys.exit(1)
if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
