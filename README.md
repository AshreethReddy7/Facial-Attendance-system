# Facial Attendance System

## One-time setup

Use **Python 3.11** on Windows. From this folder, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Or double-click `setup.bat`.

The setup creates `venv` and installs the pinned versions of PyTorch, FaceNet, FAISS, Gradio, pandas, and the other required packages.

## Start the application

Every time you reopen VS Code, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Or double-click `run.bat`.

The browser opens at http://127.0.0.1:7860.

## Project structure

```text
main.py                 Stable application entry point
setup.ps1 / setup.bat   One-time environment setup
run.ps1 / run.bat       Start the application
config.py               Paths and recognition settings
src/app.py              Original tab-based Gradio UI and callbacks
src/face_database.py    FAISS face storage
src/face_embedding_model.py  Face detection and embeddings
src/attendance_manager.py    CSV attendance storage
src/rag_assistant.py    Offline TF-IDF assistant, optional Anthropic API
registered_faces/       Saved registration photos
data/embeddings/       FAISS index and metadata
```

Do not run `src/modern_app.py`. The supported UI is `src/app.py`, launched only through `main.py`.

## If setup fails

Check that Python 3.11 is installed:

```powershell
py -3.11 --version
```

If you previously created a broken environment, remove only the project `venv` folder and run setup again:

```powershell
Remove-Item -Recurse -Force .\venv
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```
