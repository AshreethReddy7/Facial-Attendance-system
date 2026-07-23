# Facial Attendance System

AI-powered attendance system that recognizes faces in real time and logs attendance automatically, with a retrieval-augmented (RAG) assistant for querying the attendance history in plain English.

## How it works

1. **Detect + embed** — [MTCNN](https://github.com/timesler/facenet-pytorch) detects and aligns faces in a webcam frame or photo; a pretrained **InceptionResnetV1** (VGGFace2 weights) turns each face into a 512-dimensional embedding.
2. **Match** — the embedding is compared against a **FAISS** index of enrolled faces using cosine similarity. A match above a configurable threshold identifies the person.
3. **Log** — a match is written to a per-day CSV under `data/attendance/`, with duplicate check-ins for the same day ignored.
4. **Query** — the RAG assistant turns attendance rows into short sentences, retrieves the ones relevant to a natural-language question (TF-IDF), and optionally summarizes them with Claude if an API key is configured.

## Tech stack

`Python` · `PyTorch` · `facenet-pytorch (MTCNN + InceptionResnetV1)` · `FAISS` · `pandas` · `scikit-learn` · `Gradio` · `Anthropic API (optional)`

## Project structure

```
facial-attendance-system/
├── config.py                  # paths + tunable parameters
├── main.py                    # launches the Gradio app
├── register_face.py           # CLI to enroll a face from a photo or webcam
├── requirements.txt
├── src/
│   ├── face_embedder.py       # MTCNN detection + InceptionResnetV1 embeddings
│   ├── face_database.py       # FAISS-backed store of enrolled faces
│   ├── attendance_manager.py  # CSV-based attendance logging
│   ├── rag_assistant.py       # TF-IDF retrieval + optional LLM summarization
│   └── app.py                 # Gradio UI (4 tabs)
└── data/                      # enrolled faces, FAISS index, attendance logs (gitignored)
```

## Setup

```bash
git clone https://github.com/AshreethReddy7/Facial-Attendance-system.git
cd Facial-Attendance-system

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

Optional — enable LLM-generated answers in the assistant tab instead of raw retrieved records:

```bash
set ANTHROPIC_API_KEY=your-key-here     # Windows
# export ANTHROPIC_API_KEY=your-key-here  # macOS/Linux
```

## Usage

**Enroll a face** (from the command line, or from the "Register Face" tab in the UI):

```bash
python register_face.py --name "Ashreeth Reddy" --webcam
# or: python register_face.py --name "Ashreeth Reddy" --image photo.jpg
```

**Launch the app:**

```bash
python main.py
```

This opens a local Gradio UI with four tabs: mark attendance from a webcam/photo, register a new face, browse the attendance log by date, and ask the assistant natural-language questions like *"Who was present on 2026-07-20?"*

## Notes

- The match threshold (`MATCH_THRESHOLD` in `config.py`) trades off false accepts vs. false rejects — tune it against your own enrollment photos.
- Enrolled face data and attendance logs are personal data and are gitignored by default; they live only in your local `data/` folder.

## Author

Ashreeth Reddy — [LinkedIn](http://www.linkedin.com/in/ashreethreddy)
