# Face Attendance System

CNN-based facial recognition attendance system with morning/evening
session tracking, built with MTCNN + InceptionResnetV1 face embeddings
and a FAISS similarity index, wrapped in a 4-tab Gradio UI. Built for the
*Facial Attendance System with CNN-RAG* B.Tech major project (St. Peter's
Engineering College, 2024-2025).

## How it works

1. **Detect + embed** — [MTCNN](https://github.com/timesler/facenet-pytorch) detects and aligns the face in an uploaded photo; a pretrained **InceptionResnetV1** (VGGFace2 weights) turns it into a 512-dimensional embedding.
2. **Match** — the embedding is compared against a **FAISS** index of registered faces using cosine similarity, searching the top-3 nearest candidates. A match at or above the 0.40 threshold (0.35 as a backup) identifies the person — see `config.py` and Table 2 of the project report for how these were tuned.
3. **Log** — a match is written to `attendance_records.csv`, one row per person per day, with separate Morning/Evening check-in and check-out timestamps and a computed `Total_Hours` column.
4. **Review** — attendance can be browsed by today, all records, a specific person, or a specific date, and `System Stats` reports database size, attendance totals, and whether each data file exists on disk.

## Tech stack

`Python` · `PyTorch` · `facenet-pytorch (MTCNN + InceptionResnetV1)` · `FAISS` · `pandas` · `Gradio` · `scikit-learn` + `Anthropic API` (optional, RAG assistant module)

## Project structure

```
Facial-Attendance-system/
├── config.py                     # paths + tunable parameters (thresholds, dirs)
├── main.py                       # launches the Gradio app
├── register_face.py              # CLI to enroll a face from a photo or webcam
├── requirements.txt
├── src/
│   ├── face_embedding_model.py   # MTCNN detection + InceptionResnetV1 embeddings
│   ├── face_database.py          # FAISS-backed store of registered faces
│   ├── attendance_manager.py     # CSV attendance logging (morning/evening sessions)
│   ├── rag_assistant.py          # TF-IDF retrieval + optional LLM summarization
│   └── app.py                    # Gradio UI — Register New Face / Take Attendance /
│                                  # View Attendance Records / System Stats /
│                                  # Ask Assistant
├── registered_faces/             # enrolled face photos (gitignored)
├── attendance_records.csv        # attendance log (gitignored)
└── data/embeddings/              # FAISS index + face metadata (gitignored)
```

## Setup

```bash
git clone https://github.com/AshreethReddy7/Facial-Attendance-system.git
cd Facial-Attendance-system

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
pip install facenet-pytorch --no-deps
```

`facenet-pytorch`'s published metadata still pins `torch<2.3.0` and
`numpy<2.0.0` (from before Python 3.13 existed), which breaks a plain
`pip install -r requirements.txt` on newer Python — hence the separate
`--no-deps` install above. Its actual code works fine with modern
torch/numpy; only the packaging metadata is stale.

Optional — enable LLM-generated answers from the RAG assistant module instead of raw retrieved records:

```bash
set ANTHROPIC_API_KEY=your-key-here     # Windows
# export ANTHROPIC_API_KEY=your-key-here  # macOS/Linux
```

## Usage

**Launch the app:**

```bash
python main.py
```

This opens a local Gradio UI with five tabs:

- **Register New Face** — upload a photo, enter and confirm the person's name, register.
- **Take Attendance** — upload a photo; the system recognizes the face and logs a morning or evening check-in/out (Auto/Morning/Evening).
- **View Attendance Records** — browse today's attendance, all records, a specific person, or a specific date.
- **System Stats** — registered person/embedding counts, attendance totals, and data-file persistence status.
- **Ask Assistant** — ask questions about attendance in plain language (e.g. "Who checked in late this week?"); retrieval-augmented over the attendance records (report Chapter 5.3).

**Enroll from the command line instead:**

```bash
python register_face.py --name "Ashreeth Reddy" --webcam
# or: python register_face.py --name "Ashreeth Reddy" --image photo.jpg
```

## Notes

- `MATCH_THRESHOLD` / `BACKUP_THRESHOLD` / `SEARCH_TOP_K` in `config.py` control recognition — tune against your own enrollment photos if you see false accepts/rejects.
- The **Ask Assistant** tab works without any setup (it shows the matching attendance records directly). Set an `ANTHROPIC_API_KEY` environment variable for it to summarize those records in natural language via Claude instead.
- Registered face photos and attendance logs are personal data and are gitignored by default; they live only in your local `registered_faces/` folder and `attendance_records.csv`.

## Author

Ashreeth Reddy — [LinkedIn](http://www.linkedin.com/in/ashreethreddy)
