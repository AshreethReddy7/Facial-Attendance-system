"""
Gradio UI for the Facial Attendance System.

Four tabs:
  1. Mark Attendance  - webcam/photo -> recognize -> log to today's CSV
  2. Register Face    - enroll a new person by name + photo
  3. Attendance Log    - browse a given day's attendance as a table
  4. Ask the Assistant - natural-language questions over attendance history
"""
from datetime import datetime

import gradio as gr
from PIL import Image

from src.face_embedder import FaceEmbedder
from src.face_database import FaceDatabase
from src.attendance_manager import AttendanceManager
from src.rag_assistant import RAGAssistant

embedder = FaceEmbedder()
db = FaceDatabase()
attendance = AttendanceManager()
assistant = RAGAssistant(attendance)


def mark_attendance(image: Image.Image):
    if image is None:
        return "Please provide a photo or webcam capture first."

    faces = embedder.get_embeddings(image)
    if not faces:
        return "No face detected. Try better lighting or a more front-facing angle."

    results = []
    for embedding, _box in faces:
        name, score = db.search(embedding)
        if name is None:
            results.append(f"Unrecognized face (best match score: {score:.2f})")
            continue

        newly_marked = attendance.mark_attendance(name)
        if newly_marked:
            results.append(f"{name} — marked present (match score: {score:.2f})")
        else:
            results.append(f"{name} — already marked present today (match score: {score:.2f})")

    return "\n".join(results)


def register_face(name: str, image: Image.Image):
    if not name or not name.strip():
        return "Enter a name before registering."
    if image is None:
        return "Provide a clear, front-facing photo to register."

    embedding = embedder.get_single_embedding(image)
    if embedding is None:
        return "No face detected in that photo. Try again with better lighting."

    db.add_face(name.strip(), embedding)
    return f"Registered '{name.strip()}'. {len(db.enrolled_names())} unique person(s) enrolled so far."


def view_attendance(date_str: str):
    date_str = (date_str or "").strip() or datetime.now().strftime("%Y-%m-%d")
    df = attendance.get_attendance(date_str)
    if df.empty:
        return f"No attendance records for {date_str}.", df
    return f"{len(df)} record(s) for {date_str}.", df


def ask_assistant(question: str):
    if not question or not question.strip():
        return "Ask a question about the attendance history, e.g. 'Who was present today?'"
    return assistant.answer(question.strip())


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Facial Attendance System") as demo:
        gr.Markdown("# Facial Attendance System\nCNN-based face recognition with a RAG assistant over attendance history.")

        with gr.Tab("Mark Attendance"):
            image_in = gr.Image(type="pil", label="Webcam / Photo", sources=["webcam", "upload"])
            mark_btn = gr.Button("Mark Attendance", variant="primary")
            mark_out = gr.Textbox(label="Result", lines=4)
            mark_btn.click(mark_attendance, inputs=image_in, outputs=mark_out)

        with gr.Tab("Register Face"):
            name_in = gr.Textbox(label="Full Name")
            reg_image_in = gr.Image(type="pil", label="Photo", sources=["webcam", "upload"])
            reg_btn = gr.Button("Register", variant="primary")
            reg_out = gr.Textbox(label="Result")
            reg_btn.click(register_face, inputs=[name_in, reg_image_in], outputs=reg_out)

        with gr.Tab("Attendance Log"):
            date_in = gr.Textbox(label="Date (YYYY-MM-DD, blank = today)")
            log_btn = gr.Button("Load")
            log_summary = gr.Textbox(label="Summary")
            log_table = gr.Dataframe(headers=["Name", "Date", "Time", "Status"])
            log_btn.click(view_attendance, inputs=date_in, outputs=[log_summary, log_table])

        with gr.Tab("Ask the Assistant"):
            question_in = gr.Textbox(label="Question", placeholder="Who was present on 2026-07-20?")
            ask_btn = gr.Button("Ask", variant="primary")
            ask_out = gr.Textbox(label="Answer", lines=6)
            ask_btn.click(ask_assistant, inputs=question_in, outputs=ask_out)

    return demo


if __name__ == "__main__":
    build_app().launch()
