"""
Face Attendance System
Modern Gradio UI for the existing CNN + FAISS + Attendance + RAG backend.

The UI layer is redesigned; the recognition/attendance backend remains the same.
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


# ============================================================
# EXISTING BACKEND OBJECTS
# ============================================================

extractor = FaceEmbeddingExtractor()
db = FaceDatabase()
attendance = AttendanceManager()
rag_assistant = RAGAssistant(attendance)


# ============================================================
# FACE REGISTRATION
# ============================================================

def _save_registered_photo(name: str, image: Image.Image) -> str:
    os.makedirs(REGISTERED_FACES_DIR, exist_ok=True)

    safe_name = name.strip().replace(" ", "_")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    path = os.path.join(
        REGISTERED_FACES_DIR,
        f"{safe_name}_{stamp}.jpg"
    )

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
        return (
            "No face detected in that photo. "
            "Try a clearer, front-facing image with good lighting."
        )

    _save_registered_photo(name, image)
    db.add_face(name, embedding)

    return (
        f"Registered '{name}' successfully. "
        f"{db.count()} person(s) enrolled."
    )


# ============================================================
# ATTENDANCE
# ============================================================

def _current_time_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def take_attendance(image, session_type):
    """Recognize a face and mark attendance."""

    if image is None:
        return (
            "Please upload a photo to mark attendance.",
            _current_time_str()
        )

    embedding = extractor.extract_embedding(image)

    if embedding is None:
        return (
            "No face detected. Try better lighting or a more "
            "front-facing angle.",
            _current_time_str()
        )

    match = db.search_person(embedding)

    if match is None:
        return (
            "Face not recognized. Please register first, "
            "or try a clearer photo.",
            _current_time_str()
        )

    name, similarity = match

    session = (session_type or "Auto").lower()

    result = attendance.mark_attendance(
        name,
        session=session
    )

    status = (
        f"{result['status']} at {result['time']} "
        f"(similarity: {similarity:.2f})"
    )

    return status, _current_time_str()


# ============================================================
# ATTENDANCE RECORDS
# ============================================================

def view_records(view_type, person_name, specific_date):
    """View attendance records according to selected filter."""

    if view_type == "Today's Attendance":
        return attendance.get_today_attendance()

    if view_type == "Specific Person":
        return attendance.get_attendance_records(
            name=(person_name or "").strip() or None
        )

    if view_type == "Specific Date":
        return attendance.get_attendance_records(
            date=(specific_date or "").strip() or None
        )

    return attendance.get_attendance_records()


# ============================================================
# MANAGE REGISTERED FACES
# ============================================================

def _photo_gallery():
    """Return saved registration photos for the gallery."""

    items = []

    if os.path.isdir(REGISTERED_FACES_DIR):

        for fname in sorted(os.listdir(REGISTERED_FACES_DIR)):

            if fname == ".gitkeep":
                continue

            path = os.path.join(
                REGISTERED_FACES_DIR,
                fname
            )

            if os.path.isfile(path):

                caption = fname

                stem = os.path.splitext(fname)[0]

                parts = stem.rsplit("_", 2)

                if len(parts) == 3:
                    caption = parts[0].replace("_", " ")

                items.append(
                    (path, caption)
                )

    return items


def list_registered_faces():
    """Return registered people, photos and delete choices."""

    rows = [
        {
            "Name": m["name"],
            "Registered At": m["registered_at"],
        }
        for m in db.list_registered()
    ]

    table = pd.DataFrame(
        rows,
        columns=[
            "Name",
            "Registered At"
        ]
    )

    dropdown = gr.update(
        choices=db.enrolled_names(),
        value=None
    )

    return (
        table,
        _photo_gallery(),
        dropdown
    )


def delete_registered_face(name):
    """Delete a person's face embeddings and registration photos."""

    if not name or not name.strip():

        status = "Select a name to delete."

    else:

        name = name.strip()

        removed = db.remove_face(name)

        if removed:

            deleted_files = 0

            safe_name = name.replace(
                " ",
                "_"
            )

            if os.path.isdir(
                REGISTERED_FACES_DIR
            ):

                for fname in os.listdir(
                    REGISTERED_FACES_DIR
                ):

                    if fname.startswith(
                        f"{safe_name}_"
                    ):

                        os.remove(
                            os.path.join(
                                REGISTERED_FACES_DIR,
                                fname
                            )
                        )

                        deleted_files += 1

            status = (
                f"Removed '{name}' "
                f"({removed} embedding(s), "
                f"{deleted_files} photo(s)). "
                "Past attendance records were kept."
            )

        else:

            status = (
                f"No registered face found "
                f"for '{name}'."
            )

    table, gallery, dropdown_update = (
        list_registered_faces()
    )

    return (
        status,
        table,
        gallery,
        dropdown_update
    )


# ============================================================
# SYSTEM STATISTICS
# ============================================================

def _exists(path):
    """Return simple storage status."""

    return (
        "Available"
        if os.path.exists(path)
        else "Missing"
    )


def system_stats():
    """Generate system statistics."""

    names = db.enrolled_names()

    summary = (
        attendance.generate_attendance_summary()
    )

    now = datetime.now()

    if 6 <= now.hour < 14:
        session = "Morning"

    elif 14 <= now.hour < 22:
        session = "Evening"

    else:
        session = "Outside session"

    return f"""
## System Overview

### Face Database

- **Registered Persons:** {len(names)}
- **Face Embeddings:** {db.count()}
- **Embedding Dimension:** {EMBEDDING_DIM}

### Attendance

- **Total Records:** {summary['total_records']}
- **Today's Attendance:** {summary['today_attendance']}
- **Average Working Hours:** {summary['average_hours']} hours

### Storage

- FAISS Index: **{_exists(FAISS_INDEX_PATH)}**
- Face Metadata: **{_exists(FACE_METADATA_PATH)}**
- Attendance CSV: **{_exists(ATTENDANCE_CSV_PATH)}**
- Registered Faces Directory: **{_exists(REGISTERED_FACES_DIR)}**

### Current Session

- **Time:** {now.strftime("%Y-%m-%d %H:%M:%S")}
- **Session:** {session}
"""


# ============================================================
# DASHBOARD
# ============================================================

def dashboard_summary():
    """Create the main dashboard summary."""

    summary = (
        attendance.generate_attendance_summary()
    )

    names = db.enrolled_names()

    try:

        today = (
            attendance.get_today_attendance()
        )

    except Exception:

        today = pd.DataFrame()

    total_people = len(names)

    present = summary["today_attendance"]

    if total_people:

        percentage = (
            present / total_people
        ) * 100

    else:

        percentage = 0

    if (
        isinstance(today, pd.DataFrame)
        and not today.empty
    ):

        recent = today.tail(6).copy()

        try:

            recent_text = recent.to_markdown(
                index=False
            )

        except Exception:

            recent_text = recent.to_string(
                index=False
            )

    else:

        recent_text = (
            "No attendance recorded today."
        )

    return f"""
# Face Attendance System

### Today's overview

Your attendance system is ready for today's session.

<div class="stats-grid">

<div class="stat-card">
<div class="stat-number">{total_people}</div>
<div class="stat-label">Registered People</div>
</div>

<div class="stat-card">
<div class="stat-number">{present}</div>
<div class="stat-label">Today's Attendance</div>
</div>

<div class="stat-card">
<div class="stat-number">{percentage:.0f}%</div>
<div class="stat-label">Attendance Rate</div>
</div>

</div>

### Recent Attendance

{recent_text}

---

**System status:** Online

**Face recognition:** CNN embeddings + FAISS

**Last refreshed:** {
    datetime.now().strftime(
        "%d %b %Y, %I:%M %p"
    )
}
"""


# ============================================================
# RAG / AI ASSISTANT
# ============================================================

def ask_assistant(query):
    """Answer natural-language attendance questions."""

    if not query or not query.strip():

        return (
            'Ask a question about attendance, '
            'for example: '
            '"How many hours did Ashreeth work today?"'
        )

    return rag_assistant.answer(
        query.strip()
    )


# ============================================================
# UI CSS
# ============================================================

CSS = """

/* Clean visual reskin. The original tab layout and components remain unchanged. */

html,
body {
    background: #eef2f6 !important;
}

.gradio-container {
    max-width: 1320px !important;
    margin: auto !important;
    background: #eef2f6 !important;
    color: #172033 !important;
    padding: 22px 28px 36px !important;
}

#app-header {
    background: linear-gradient(135deg, #172033 0%, #243b53 100%) !important;
    color: #ffffff !important;
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 18px;
    box-shadow: 0 10px 24px rgba(23, 32, 51, 0.14);
}

#app-title {
    color: #ffffff !important;
    font-size: 30px;
    font-weight: 700;
    margin-bottom: 5px;
}

#app-subtitle {
    color: #cbd5e1 !important;
    opacity: 1;
    font-size: 15px;
}

.tabs {
    border: 0 !important;
}

.tab-nav {
    gap: 6px;
    border-bottom: 1px solid #d7dee8 !important;
    margin-bottom: 22px;
}

.gradio-container .tab-nav button,
.gradio-container .tab-nav button:not(.selected) {
    color: #526174 !important;
    font-weight: 600 !important;
    border-radius: 9px 9px 0 0 !important;
}

.gradio-container .tab-nav button.selected {
    color: #176b87 !important;
    border-color: #176b87 !important;
}

.section-card {
    background: #ffffff !important;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #dce3eb;
    box-shadow: 0 5px 16px rgba(23, 32, 51, 0.06);
}

.stat-card {
    background: #ffffff !important;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #dce3eb;
    min-height: 105px;
    box-shadow: 0 5px 16px rgba(23, 32, 51, 0.06);
}

.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 18px 0 28px;
}

.stat-number {
    color: #172033 !important;
    font-size: 30px;
    font-weight: 750;
}

.stat-label {
    color: #64748b !important;
    opacity: 1;
    margin-top: 5px;
    font-size: 14px;
}

.primary-action {
    background: #176b87 !important;
    border-color: #176b87 !important;
    color: #ffffff !important;
    min-height: 48px;
    font-weight: 650;
}

.primary-action:hover {
    background: #12566d !important;
    border-color: #12566d !important;
}

.danger-action {
    background: #b54747 !important;
    border-color: #b54747 !important;
    color: #ffffff !important;
    min-height: 46px;
}

.page-note {
    color: #64748b !important;
    opacity: 1;
    font-size: 13px;
}

.gradio-container .prose,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3,
.gradio-container .prose h4,
.gradio-container .prose p,
.gradio-container .prose li,
.gradio-container .prose strong,
.gradio-container .prose label,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container p,
.gradio-container label {
    color: #172033 !important;
}

.gradio-container input,
.gradio-container textarea,
.gradio-container select {
    background: #ffffff !important;
    border-color: #cbd5e1 !important;
    color: #172033 !important;
}

@media (max-width: 800px) {

    .stats-grid {
        grid-template-columns: 1fr;
    }

}

"""


# ============================================================
# BUILD APPLICATION
# ============================================================

def build_app() -> gr.Blocks:

    with gr.Blocks(
        title="Face Attendance System",
        css=CSS,
        theme=gr.themes.Soft(),
    ) as demo:

        # ----------------------------------------------------
        # Header
        # ----------------------------------------------------

        with gr.Group(
            elem_id="app-header"
        ):

            gr.Markdown(
                '<div id="app-title">'
                'Face Attendance System'
                '</div>'
                '<div id="app-subtitle">'
                'Smart attendance powered by '
                'CNN face embeddings and FAISS'
                '</div>'
            )

        # ----------------------------------------------------
        # Dashboard
        # ----------------------------------------------------

        with gr.Tab("Dashboard"):

            dashboard_out = gr.Markdown()

            refresh_dashboard = gr.Button(
                "Refresh Dashboard",
                variant="primary",
                elem_classes=[
                    "primary-action"
                ],
            )

            refresh_dashboard.click(
                dashboard_summary,
                outputs=dashboard_out,
            )

            demo.load(
                dashboard_summary,
                outputs=dashboard_out,
            )

        # ----------------------------------------------------
        # Take Attendance
        # ----------------------------------------------------

        with gr.Tab("Take Attendance"):

            gr.Markdown(
                "## Mark Attendance"
            )

            gr.Markdown(
                "Upload a clear face photo and "
                "the system will recognize "
                "the enrolled person."
            )

            with gr.Row():

                with gr.Column(
                    scale=1,
                    elem_classes=[
                        "section-card"
                    ],
                ):

                    att_image = gr.Image(
                        type="pil",
                        label="Face Photo",
                        height=360,
                    )

                    att_session = gr.Radio(
                        [
                            "Auto",
                            "Morning",
                            "Evening"
                        ],
                        value="Auto",
                        label="Session",
                    )

                    att_btn = gr.Button(
                        "Mark Attendance",
                        variant="primary",
                        elem_classes=[
                            "primary-action"
                        ],
                    )

                with gr.Column(
                    scale=1,
                    elem_classes=[
                        "section-card"
                    ],
                ):

                    att_status = gr.Textbox(
                        label="Recognition Result",
                        lines=6,
                        interactive=False,
                    )

                    att_time = gr.Textbox(
                        label="Current Time",
                        value=_current_time_str(),
                        interactive=False,
                    )

                    gr.Markdown(
                        """
**Tips**

- Use a front-facing image
- Keep the face clearly visible
- Use good lighting
- Register the person before attendance
"""
                    )

            att_btn.click(
                take_attendance,
                inputs=[
                    att_image,
                    att_session
                ],
                outputs=[
                    att_status,
                    att_time
                ],
            )

        # ----------------------------------------------------
        # Register Face
        # ----------------------------------------------------

        with gr.Tab("Register Face"):

            gr.Markdown(
                "## Register a New Face"
            )

            gr.Markdown(
                "Create a face profile using "
                "one clear, front-facing photo."
            )

            with gr.Row():

                with gr.Column(
                    elem_classes=[
                        "section-card"
                    ],
                ):

                    reg_image = gr.Image(
                        type="pil",
                        label="Registration Photo",
                        height=360,
                    )

                with gr.Column(
                    elem_classes=[
                        "section-card"
                    ],
                ):

                    reg_name = gr.Textbox(
                        label="Full Name",
                        placeholder=(
                            "Enter the person's "
                            "full name"
                        ),
                    )

                    reg_confirm = gr.Textbox(
                        label="Confirm Name",
                        placeholder=(
                            "Re-enter the same name"
                        ),
                    )

                    reg_btn = gr.Button(
                        "Register Face",
                        variant="primary",
                        elem_classes=[
                            "primary-action"
                        ],
                    )

                    reg_status = gr.Textbox(
                        label="Registration Status",
                        lines=4,
                        interactive=False,
                    )

            reg_btn.click(
                register_new_face,
                inputs=[
                    reg_image,
                    reg_name,
                    reg_confirm
                ],
                outputs=reg_status,
            )

            gr.Markdown(
                """
**Registration guidelines:**
clear photo • one face • good lighting •
front-facing • high resolution
""",
                elem_classes=[
                    "page-note"
                ],
            )

        # ----------------------------------------------------
        # Manage Faces
        # ----------------------------------------------------

        with gr.Tab("Manage Faces"):

            gr.Markdown(
                "## Registered Faces"
            )

            gr.Markdown(
                "Review enrolled people and "
                "remove a face profile when needed."
            )

            refresh_manage_btn = gr.Button(
                "Refresh Registered Faces",
                variant="primary",
            )

            registered_table = gr.Dataframe(
                label="Registered People",
                headers=[
                    "Name",
                    "Registered At"
                ],
                interactive=False,
            )

            registered_gallery = gr.Gallery(
                label="Registered Photos",
                columns=4,
                height="auto",
                object_fit="cover",
            )

            with gr.Row():

                delete_dropdown = gr.Dropdown(
                    label="Select Person to Delete",
                    choices=db.enrolled_names(),
                )

                delete_btn = gr.Button(
                    "Delete Selected Face",
                    variant="stop",
                    elem_classes=[
                        "danger-action"
                    ],
                )

            delete_status = gr.Textbox(
                label="Status",
                lines=2,
                interactive=False,
            )

            refresh_manage_btn.click(
                list_registered_faces,
                outputs=[
                    registered_table,
                    registered_gallery,
                    delete_dropdown,
                ],
            )

            demo.load(
                list_registered_faces,
                outputs=[
                    registered_table,
                    registered_gallery,
                    delete_dropdown,
                ],
            )

            delete_btn.click(
                delete_registered_face,
                inputs=delete_dropdown,
                outputs=[
                    delete_status,
                    registered_table,
                    registered_gallery,
                    delete_dropdown,
                ],
            )

            gr.Markdown(
                """
Deleting removes the person's face embedding(s)
and registered photo(s).

Previous attendance records remain unchanged.
""",
                elem_classes=[
                    "page-note"
                ],
            )

        # ----------------------------------------------------
        # Attendance Records
        # ----------------------------------------------------

        with gr.Tab("Attendance Records"):

            gr.Markdown(
                "## Attendance Records"
            )

            view_type = gr.Radio(
                [
                    "Today's Attendance",
                    "All Records",
                    "Specific Person",
                    "Specific Date",
                ],
                value="Today's Attendance",
                label="View",
            )

            with gr.Row():

                person_filter = gr.Textbox(
                    label="Person Name",
                    placeholder=(
                        "Used for Specific Person"
                    ),
                )

                date_filter = gr.Textbox(
                    label="Date",
                    placeholder="YYYY-MM-DD",
                )

            with gr.Row():

                view_btn = gr.Button(
                    "View Records",
                    variant="primary",
                )

                refresh_btn = gr.Button(
                    "Refresh"
                )

            records_table = gr.Dataframe(
                label="Attendance",
                interactive=False,
            )

            view_btn.click(
                view_records,
                inputs=[
                    view_type,
                    person_filter,
                    date_filter
                ],
                outputs=records_table,
            )

            refresh_btn.click(
                view_records,
                inputs=[
                    view_type,
                    person_filter,
                    date_filter
                ],
                outputs=records_table,
            )

        # ----------------------------------------------------
        # System Statistics
        # ----------------------------------------------------

        with gr.Tab("System Stats"):

            gr.Markdown(
                "## System Statistics"
            )

            stats_btn = gr.Button(
                "Refresh Statistics",
                variant="primary",
            )

            stats_out = gr.Markdown()

            stats_btn.click(
                system_stats,
                outputs=stats_out,
            )

            demo.load(
                system_stats,
                outputs=stats_out,
            )

        # ----------------------------------------------------
        # AI Assistant
        # ----------------------------------------------------

        with gr.Tab("AI Assistant"):

            gr.Markdown(
                "## Attendance Assistant"
            )

            gr.Markdown(
                "Ask questions about your attendance "
                "records in natural language."
            )

            with gr.Row():

                with gr.Column(
                    elem_classes=[
                        "section-card"
                    ],
                ):

                    query_box = gr.Textbox(
                        label="Your Question",
                        placeholder=(
                            "e.g. How many hours did "
                            "Ashreeth work today?"
                        ),
                        lines=3,
                    )

                    ask_btn = gr.Button(
                        "Ask Assistant",
                        variant="primary",
                    )

                with gr.Column(
                    elem_classes=[
                        "section-card"
                    ],
                ):

                    answer_box = gr.Textbox(
                        label="Assistant Response",
                        lines=10,
                        interactive=False,
                    )

            ask_btn.click(
                ask_assistant,
                inputs=query_box,
                outputs=answer_box,
            )

        # ----------------------------------------------------
        # Footer
        # ----------------------------------------------------

        gr.Markdown(
            """
Face Attendance System • CNN Embeddings • FAISS •
Attendance Analytics • RAG Assistant
""",
            elem_classes=[
                "page-note"
            ],
        )

    return demo


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    build_app().launch()

