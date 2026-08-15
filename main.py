"""
Entry point: launches the Face Attendance System's Gradio UI.

Run with:
    python main.py
"""
from src.app import build_app

if __name__ == "__main__":
    app = build_app()
    app.launch()
