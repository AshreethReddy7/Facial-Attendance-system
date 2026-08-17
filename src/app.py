"""
Gradio UI for the Face Attendance System.

Five tabs. The first four match the interface shown in the project report
(Figs. 4.3-4.6); the fifth realizes the RAG module described in the
report's Chapter 5.3, which wasn't shown in those screenshots:
  1. Register New Face       - enroll a person by name + photo
  2. Take Attendance         - recognize a face and log a session check-in/out
  3. View Attendance Records - browse and filter logged attendance
  4. System Stats            - database, attendance, and persistence status
  5. Ask Assistant           - natural-language Q&A over attendance records (RAG)
"""
import os
from datetime import datetime

import gradio as gr
import pandas as pd
from PIL import Image

from config import (
    REGISTERED_FACES_DIR,
    ATTENDANCE_CSV_PATH,
    FAISS_INDEX_PATH,
    FACE_METADATA_PATH,
    EMBEDDING_DIM,
)
from src.face_embedding_model import FaceEmbeddingExtractor
from src.face_database import FaceDatabase
from src.attendance_manager import AttendanceManager
from src.rag_assistant import RAGAssistant

extractor = FaceEmbeddingExtractor()
db = FaceDatabase()
attendance = AttendanceManager()
rag_assistant = RAGAssistant(attendance)


def _save_registered_photo(name: str, image: Image.Image) -> str:
    os.makedirs(REGISTERED_FACES_DIR, exist_ok=True)
    safe_name = name.strip().replace(" ", "_")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(REGISTERED_FACES_DIR, f"{safe_name}_{stamp}.jpg")
    image.convert("RGB").save(path)
    return path


def register_new_face(image, person_name, confirm_name):
    """Register a new person in the system."""
    if not person_name or not person_name.strip():
        return "Please enter the person's full name."
    if not confirm_name or not confirm_name.strip():
        return "Please re-enter the name to confirm."
    if person_name.strip().lower() != confirm_name.strip().lower():
        return "Names do not match. Please confirm the same name in both fields."
    if image is None:
        return "Please upload a clear, front-facing photo."

    name = person_name.strip()
    if name in db.enrolled_names():
        return f"'{name}' is already registered. Names must be unique."

    embedding = extractor.extract_embedding(image)
    if embedding is None:
        return "No face detected in that photo. Try a clearer, front-facing image with good lighting."

    _save_registered_photo(name, image)
    db.add_face(name, embedding)
    return f"Registered '{name}'. {db.count()} person(s) enrolled so far."


def take_attendance(image, session_type):
    """Mark attendance by face recognition."""
    if image is None:
        return "Please upload a photo to mark attendance.", _current_time_str()

    embedding = extractor.extract_embedding(image)
    if embedding is None:
        return "No face detected. Try better lighting or a more front-facing angle.", _current_time_str()

    match = db.search_person(embedding)
    if match is None:
        return "Face not recognized. Please register first, or try a clearer photo.", _current_time_str()

    name, similarity = match
    session = (session_type or "Auto").lower()
    result = attendance.mark_attendance(name, session=session)
    status = f"{result['status']} at {result['time']} (similarity: {similarity:.2f})"
    return status, _current_time_str()


def _current_time_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def view_records(view_type, person_name, specific_date):
    """View and analyze attendance records."""
    if view_type == "Today's Attendance":
        df = attendance.get_today_attendance()
    elif view_type == "Specific Person":
        df = attendance.get_attendance_records(name=(person_name or "").strip() or None)
    elif view_type == "Specific Date":
        df = attendance.get_attendance_records(date=(specific_date or "").strip() or None)
    else:  # "All Records"
        df = attendance.get_attendance_records()
    return df


def ask_assistant(query):
    """Answer a natural-language question about attendance records (RAG)."""
    if not query or not query.strip():
        return 'Ask a question about attendance, e.g. "How many hours did Ashreeth work today?"'
    return rag_assistant.answer(query.strip())


def system_stats():
    """System information and statistics."""
    names = db.enrolled_names()
    summary = attendance.generate_attendance_summary()
    now = datetime.now()
    session = "Morning" if 6 <= now.hour < 14 else "Evening"

    def _exists(path):
        return "\u2705 Exists" if os.path.exists(path) else "\u274c Missing"

    lines = [
        "### System Statistics",
        "",
        "**Database Info**",
        f"- Total Registered Persons: {len(names)}",
        f"- Total Face Embeddings: {db.count()}",
        f"- Embedding Dimension: {EMBEDDING_DIM}",
        "",
        "**Attendance Info**",
        f"- Total Attendance Records: {summary['total_records']}",
        f"- Today's Attendance: {summary['today_attendance']}",
        f"- Average Working Hours: {summary['average_hours']} hours",
        "",
        "**Data Persistence Status**",
        f"- FAISS Index: {_exists(FAISS_INDEX_PATH)}",
        f"- Face Metadata: {_exists(FACE_METADATA_PATH)}",
        f"- Attendance CSV: {_exists(ATTENDANCE_CSV_PATH)}",
        f"- Registered Faces Dir: {_exists(REGISTERED_FACES_DIR)}",
        "",
        "**Current Time**",
        f"- System Time: {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Session: {session}",
        "",
        "**Quick Actions**",
        "- All data is automatically saved to disk",
        "- Database loads on system restart",
        f"- Face images stored in `{os.path.basename(REGISTERED_FACES_DIR)}/`",
        f"- Attendance data in `{os.path.basename(ATTENDANCE_CSV_PATH)}`",
    ]
    return "\n".join(lines)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Face Attendance System") as demo:
        gr.Markdown(
            "# Face Attendance System\n"
            "**Powered by CNN Face Embeddings + FAISS Search**\n\n"
            "Welcome to the intelligent face recognition attendance system! This system uses "
            "advanced CNN models to generate face embeddings and FAISS for ultra-fast similarity search."
        )

        with gr.Tab("Register New Face"):
            gr.Markdown("**Register a new person in the system**")
            with gr.Row():
                with gr.Column():
                    reg_image = gr.Image(type="pil", label="Upload Face Photo")
                    reg_name = gr.Textbox(label="Person's Name", placeholder="Enter the person's full name")
                    reg_confirm = gr.Textbox(label="Confirm Name", placeholder="Re-enter the name to confirm")
                    reg_btn = gr.Button("Register Face", variant="primary")
                with gr.Column():
                    reg_status = gr.Textbox(label="Registration Status", lines=4)
                    gr.Markdown(
                        "**Registration Guidelines:**\n"
                        "- Upload a clear, front-facing photo\n"
                        "- Ensure good lighting\n"
                        "- One face per image\n"
                        "- High resolution preferred\n"
                        "- Name must be unique"
                    )
            reg_btn.click(register_new_face, inputs=[reg_image, reg_name, reg_confirm], outputs=reg_status)

        with gr.Tab("Take Attendance"):
            gr.Markdown("**Mark attendance by face recognition**")
            with gr.Row():
                with gr.Column():
                    att_image = gr.Image(type="pil", label="Upload Face Photo")
                    att_session = gr.Radio(
                        ["Auto", "Morning", "Evening"], value="Auto", label="Session Type",
                        info="Auto will determine session based on current time"
                    )
                    att_btn = gr.Button("Mark Attendance", variant="primary")
                with gr.Column():
                    att_status = gr.Textbox(label="Attendance Status", lines=4)
                    att_time = gr.Textbox(label="Current Time", value=_current_time_str, interactive=False)
                    gr.Markdown(
                        "**Session Times:**\n"
                        "- Morning: 6:00 AM - 2:00 PM\n"
                        "- Evening: 2:00 PM - 10:00 PM\n"
                        "- Auto: Automatically determines session"
                    )
            att_btn.click(take_attendance, inputs=[att_image, att_session], outputs=[att_status, att_time])

        with gr.Tab("View Attendance Records"):
            gr.Markdown("**View and analyze attendance records**")
            view_type = gr.Radio(
                ["Today's Attendance", "All Records", "Specific Person", "Specific Date"],
                value="Today's Attendance", label="View Type"
            )
            with gr.Row():
                person_filter = gr.Textbox(label="Person Name (used when View Type = Specific Person)")
                date_filter = gr.Textbox(label="Date YYYY-MM-DD (used when View Type = Specific Date)")
            with gr.Row():
                refresh_btn = gr.Button("Refresh Data")
                view_btn = gr.Button("View Records", variant="primary")
            records_table = gr.Dataframe(label="Attendance Records", headers=list(attendance.get_attendance_records().columns) or None)
            view_btn.click(view_records, inputs=[view_type, person_filter, date_filter], outputs=records_table)
            refresh_btn.click(view_records, inputs=[view_type, person_filter, date_filter], outputs=records_table)

        with gr.Tab("System Stats"):
            gr.Markdown("**System information and statistics**")
            stats_btn = gr.Button("Refresh Stats", variant="primary")
            stats_out = gr.Markdown()
            stats_btn.click(system_stats, outputs=stats_out)
            demo.load(system_stats, outputs=stats_out)

        with gr.Tab("Ask Assistant"):
            gr.Markdown("**Ask questions about attendance records in plain language**")
            with gr.Row():
                with gr.Column():
                    query_box = gr.Textbox(
                        label="Your Question",
                        placeholder="e.g. How many hours did Ashreeth work today?",
                        lines=2,
                    )
                    ask_btn = gr.Button("Ask", variant="primary")
                with gr.Column():
                    answer_box = gr.Textbox(label="Answer", lines=8)
            ask_btn.click(ask_assistant, inputs=query_box, outputs=answer_box)
            gr.Markdown(
                "*Retrieves the most relevant attendance records with TF-IDF and, if an "
                "ANTHROPIC_API_KEY environment variable is set, asks Claude to summarize "
                "them in plain language. Without a key, the matching records are shown "
                "directly instead.*"
            )

        gr.Markdown("---\n*Face Attendance System v1.0 | Built with CNN + FAISS + Gradio*")

    return demo


if __name__ == "__main__":
    build_app().launch()
