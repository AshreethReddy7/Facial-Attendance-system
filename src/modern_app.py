"""
Face Attendance System
Modern Gradio UI (sidebar dashboard layout) for the existing
CNN + FAISS + Attendance + RAG backend.

The UI layer is redesigned; the recognition/attendance backend remains the same.
"""

import os
import html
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

        # Show only the latest 8 records on the dashboard.
        # The full history remains available under Attendance Records.
        recent = today.tail(8).copy()

        # Build a proper HTML table instead of relying on
        # Markdown table rendering.
        headers = list(recent.columns)

        header_html = "".join(
            f"<th>{html.escape(str(column).replace('_', ' '))}</th>"
            for column in headers
        )

        rows_html = ""

        for _, row in recent.iterrows():

            cells = ""

            for column in headers:

                value = row[column]

                if pd.isna(value):
                    value = "—"

                cells += (
                    f"<td>{html.escape(str(value))}</td>"
                )

            rows_html += (
                f"<tr>{cells}</tr>"
            )

        recent_text = f"""
<div class="attendance-table-wrap">

<table class="attendance-table">

<thead>
<tr>
{header_html}
</tr>
</thead>

<tbody>
{rows_html}
</tbody>

</table>

</div>
"""

    else:

        recent_text = """
<div class="empty-attendance">
No attendance recorded today.
</div>
"""

    return f"""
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

**System status:** Online &nbsp;·&nbsp; **Face recognition:** CNN embeddings + FAISS &nbsp;·&nbsp; **Last refreshed:** {
    datetime.now().strftime("%d %b %Y, %I:%M %p")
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
# THEME
# ============================================================
# A neutral slate palette everywhere (no default orange/purple),
# with muted blue-grey as the single accent color.

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.slate,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=[
        gr.themes.GoogleFont("Inter"),
        "ui-sans-serif",
        "system-ui",
        "sans-serif",
    ],
).set(
    body_background_fill="#f3f4f6",
    background_fill_primary="#ffffff",
    background_fill_secondary="#f3f4f6",
    block_background_fill="#ffffff",
    block_border_color="#e5e7eb",
    block_label_text_color="#4b5563",
    block_title_text_color="#1f2430",
    body_text_color="#1f2430",
    body_text_color_subdued="#6b7280",
    border_color_primary="#e5e7eb",
    input_background_fill="#ffffff",
    input_border_color="#e5e7eb",
    button_primary_background_fill="#3f5372",
    button_primary_background_fill_hover="#334462",
    button_primary_border_color="#3f5372",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#eef0f3",
    button_secondary_background_fill_hover="#e2e5ea",
    button_secondary_border_color="#e5e7eb",
    button_secondary_text_color="#374151",
    button_cancel_background_fill="#b3452f",
    button_cancel_background_fill_hover="#963a27",
    button_cancel_border_color="#b3452f",
    button_cancel_text_color="#ffffff",
)


# ============================================================
# UI CSS
# ============================================================

CSS = """

:root {
    --fa-bg: #f3f4f6;
    --fa-card: #ffffff;
    --fa-border: #e5e7eb;
    --fa-text: #1f2430;
    --fa-text-muted: #6b7280;
    --fa-accent: #3f5372;
    --fa-sidebar-bg: #1c212c;
    --fa-sidebar-text: #a7b0c2;
    --fa-sidebar-active-bg: rgba(255,255,255,0.10);
}

.gradio-container {
    max-width: 1440px !important;
    margin: 28px auto !important;
    background: var(--fa-bg) !important;
}

/* ---------- App shell ---------- */

#app-shell {
    border-radius: 20px;
    overflow: hidden;
    border: 1px solid var(--fa-border);
    box-shadow: 0 18px 45px rgba(15, 23, 42, 0.10);
    align-items: stretch !important;
    gap: 0 !important;
}

/* ---------- Sidebar ---------- */

#sidebar {
    background: var(--fa-sidebar-bg) !important;
    padding: 22px 14px !important;
    min-width: 240px !important;
    max-width: 240px !important;

    --button-primary-background-fill: var(--fa-sidebar-active-bg);
    --button-primary-background-fill-hover: var(--fa-sidebar-active-bg);
    --button-primary-text-color: #ffffff;
    --button-primary-border-color: transparent;
    --button-primary-border-color-hover: transparent;

    --button-secondary-background-fill: transparent;
    --button-secondary-background-fill-hover: rgba(255,255,255,0.06);
    --button-secondary-text-color: var(--fa-sidebar-text);
    --button-secondary-border-color: transparent;
    --button-secondary-border-color-hover: transparent;
}

#brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 4px 8px 20px 8px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 14px;
}

#brand-mark {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: var(--fa-accent);
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 14px;
    flex-shrink: 0;
}

#brand-title {
    color: #ffffff;
    font-weight: 650;
    font-size: 14.5px;
    line-height: 1.3;
}

#brand-sub {
    color: var(--fa-sidebar-text);
    font-size: 11.5px;
}

#sidebar .nav-btn {
    width: 100%;
    justify-content: flex-start !important;
    text-align: left;
    border-radius: 9px !important;
    padding: 10px 12px !important;
    margin-bottom: 3px !important;
    font-weight: 500;
    font-size: 13.5px;
    box-shadow: none !important;
    min-height: 38px !important;
}

#sidebar-footer {
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid rgba(255,255,255,0.08);
    color: rgba(255,255,255,0.32);
    font-size: 10.5px;
    letter-spacing: 0.02em;
    padding-left: 8px;
}

/* ---------- Main content ---------- */

#main-content {
    background: var(--fa-bg) !important;
    padding: 26px 30px !important;
}

.page-heading {
    font-size: 19px;
    font-weight: 650;
    color: var(--fa-text);
    margin-bottom: 2px;
}

.page-subtext {
    color: var(--fa-text-muted);
    font-size: 13.5px;
    margin-bottom: 16px;
}
/* Fix Markdown text visibility */
#main-content .prose,
#main-content .prose p,
#main-content .prose li,
#main-content .prose strong,
#main-content .prose h1,
#main-content .prose h2,
#main-content .prose h3,
#main-content .prose h4 {
    color: #1f2937 !important;
}

/* ---------- Component readability fixes ----------
   Keep dark Gradio component surfaces dark, but make their
   labels/text readable. Light surfaces keep dark text.
*/

/* Labels belonging to controls placed inside the dark component cards. */
.section-card .label-wrap,
.section-card .label-wrap span,
.section-card > label,
.section-card > .block > label,
.section-card .gradio-label,
.section-card .gradio-label span {
    color: #ffffff !important;
}

/* Image/Gallery component labels sit on dark Gradio surfaces. */
.section-card .gradio-image .label-wrap,
.section-card .gradio-gallery .label-wrap {
    color: #ffffff !important;
}

.section-card .gradio-image .label-wrap *,
.section-card .gradio-gallery .label-wrap * {
    color: #ffffff !important;
}

/* Radio options: white text on the existing dark/slate controls. */
.section-card .gradio-radio label,
.section-card .gradio-radio label span,
.section-card .gradio-radio .wrap,
.section-card .gradio-radio input + span {
    color: #ffffff !important;
}

/* Preserve the existing slate radio backgrounds. */
.section-card .gradio-radio label {
    background: #4b5d77 !important;
}

/* Text inputs remain light with dark readable text. */
.section-card input,
.section-card textarea {
    background: #ffffff !important;
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
}

.section-card input::placeholder,
.section-card textarea::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #64748b !important;
}

/* Dropdown field remains light; only its surrounding label is white. */
.section-card .gradio-dropdown input {
    background: #ffffff !important;
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
}

.section-card .gradio-dropdown input::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
}

/* Dropdown popup is light and therefore uses dark text. */
.section-card .gradio-dropdown [role="listbox"],
.section-card .gradio-dropdown [role="option"] {
    background: #ffffff !important;
    color: #1f2937 !important;
}

/* Keep Gallery itself dark; only its label is corrected above. */
.section-card .gradio-gallery,
.section-card .gradio-gallery .grid-wrap,
.section-card .gradio-gallery .grid-container {
    color: #ffffff !important;
}

/* Dataframe labels sit above the table on the light page background.
   Gradio 4.44 can render the label as a sibling/outer block rather than
   a descendant of .gradio-dataframe, so target the known dataframe label
   classes as well as the dataframe container. */
#main-content .gradio-dataframe .label-wrap,
#main-content .gradio-dataframe .label-wrap *,
#main-content .gradio-dataframe > label,
#main-content .gradio-dataframe > label *,
#main-content .block.gradio-dataframe + .label-wrap,
#main-content .block.gradio-dataframe + .label-wrap *,
#main-content .block.gradio-dataframe ~ .label-wrap,
#main-content .block.gradio-dataframe ~ .label-wrap * {
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
    opacity: 1 !important;
}

/* Gradio's standalone block label used by Dataframe/Gallery components. */
#main-content .block-label {
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
    opacity: 1 !important;
}

#main-content .block-label span,
#main-content .block-label > * {
    color: inherit !important;
    -webkit-text-fill-color: inherit !important;
}

/* Dataframe cells/headers stay light with dark readable text. */
#main-content .gradio-dataframe thead th {
    color: #111827 !important;
    background: #f3f5f8 !important;
}

#main-content .gradio-dataframe tbody td {
    color: #1f2937 !important;
    background: #ffffff !important;
}

/* ---------- ONLY the two light-page labels requested ---------- */
#registered-people-heading,
#registered-people-heading *,
#attendance-heading,
#attendance-heading * {
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
    opacity: 1 !important;
    visibility: visible !important;
}

#registered-people-heading,
#attendance-heading {
    display: block !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    margin: 2px 0 8px !important;
}

/* ---------- Session radio: make the selected option obvious ---------- */
.session-radio label {
    position: relative !important;
    background: #4b5d77 !important;
    color: #ffffff !important;
    border: 2px solid transparent !important;
    box-sizing: border-box !important;
}

.session-radio label:has(input[type="radio"]:checked) {
    background: #334462 !important;
    border-color: #9fb4d0 !important;
    color: #ffffff !important;
    box-shadow: 0 0 0 1px rgba(159, 180, 208, 0.25) !important;
}

.session-radio label:has(input[type="radio"]:checked) span {
    color: #ffffff !important;
}

.session-radio input[type="radio"] {
    accent-color: #9fb4d0 !important;
}

.session-radio input[type="radio"]:checked {
    accent-color: #9fb4d0 !important;
}

/* ---------- Deterministic light-page component headings ---------- */
.component-heading {
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
    font-size: 13px;
    font-weight: 600;
    line-height: 1.4;
    margin: 8px 0 8px;
    opacity: 1 !important;
    visibility: visible !important;
}

.section-card {
    border-radius: 14px !important;
    border: 1px solid var(--fa-border) !important;
    background: var(--fa-card) !important;
    padding: 18px !important;
}

.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 4px 0 22px;
}

.stat-card {
    border-radius: 14px;
    padding: 18px 20px;
    border: 1px solid var(--fa-border);
    background: var(--fa-card);
    min-height: 96px;
}

.stat-number {
    font-size: 27px;
    font-weight: 700;
    color: var(--fa-accent);
}

.stat-label {
    color: var(--fa-text-muted);
    margin-top: 4px;
    font-size: 13px;
}

.primary-action {
    min-height: 46px;
    font-weight: 600;
}

.danger-action {
    min-height: 44px;
    font-weight: 600;
}

.page-note {
    color: var(--fa-text-muted);
    font-size: 12.5px;
}

@media (max-width: 900px) {

    #app-shell {
        flex-direction: column;
    }

    #sidebar {
        max-width: 100% !important;
        min-width: 100% !important;
    }

    .stats-grid {
        grid-template-columns: 1fr;
    }

}
/* ============================================================
   RECENT ATTENDANCE TABLE
   ============================================================ */

.attendance-table-wrap {
    width: 100%;
    overflow-x: auto;
    overflow-y: hidden;
    margin-top: 14px;
    border: 1px solid #e2e6eb;
    border-radius: 12px;
    background: #ffffff;
}

.attendance-table {
    width: 100%;
    min-width: 760px;
    border-collapse: collapse;
    table-layout: auto;
    font-size: 14px;
}

.attendance-table th {
    padding: 12px 14px;
    text-align: left;
    font-weight: 600;
    color: #24344d;
    background: #f3f5f8;
    border-bottom: 1px solid #dfe4ea;
    white-space: nowrap;
}

.attendance-table td {
    padding: 12px 14px;
    color: #334155;
    background: #ffffff;
    border-bottom: 1px solid #edf0f3;
    white-space: nowrap;
}

.attendance-table tbody tr:last-child td {
    border-bottom: none;
}

.attendance-table tbody tr:hover td {
    background: #f8fafc;
}

.empty-attendance {
    padding: 20px;
    margin-top: 14px;
    border: 1px solid #e2e6eb;
    border-radius: 12px;
    background: #ffffff;
    color: #64748b;
}
"""


# ============================================================
# NAVIGATION
# ============================================================

NAV_ITEMS = [
    ("dashboard", "Dashboard"),
    ("attendance", "Take Attendance"),
    ("register", "Register Face"),
    ("manage", "Manage Faces"),
    ("records", "Attendance Records"),
    ("stats", "System Stats"),
    ("assistant", "AI Assistant"),
]


# ============================================================
# BUILD APPLICATION
# ============================================================

def build_app() -> gr.Blocks:

    with gr.Blocks(
        title="Face Attendance System",
        css=CSS,
        theme=THEME,
    ) as demo:

        pages = {}
        nav_buttons = {}

        with gr.Row(elem_id="app-shell"):

            # ------------------------------------------------
            # Sidebar
            # ------------------------------------------------

            with gr.Column(scale=0, elem_id="sidebar"):

                gr.HTML(
                    '<div id="brand">'
                    '<div id="brand-mark">FA</div>'
                    '<div>'
                    '<div id="brand-title">Face Attendance</div>'
                    '<div id="brand-sub">Recognition System</div>'
                    '</div>'
                    '</div>'
                )

                for key, label in NAV_ITEMS:

                    nav_buttons[key] = gr.Button(
                        label,
                        elem_classes=["nav-btn"],
                        variant=(
                            "primary"
                            if key == "dashboard"
                            else "secondary"
                        ),
                    )

                gr.HTML(
                    '<div id="sidebar-footer">'
                    'CNN&nbsp;EMBEDDINGS&nbsp;&middot;&nbsp;FAISS&nbsp;'
                    '&middot;&nbsp;RAG ASSISTANT'
                    '</div>'
                )

            # ------------------------------------------------
            # Main content
            # ------------------------------------------------

            with gr.Column(scale=1, elem_id="main-content"):

                # ---- Dashboard ----

                with gr.Column(visible=True) as pages["dashboard"]:

                    gr.HTML(
                        '<div class="page-heading">Dashboard</div>'
                        '<div class="page-subtext">'
                        'Today\u2019s attendance overview.'
                        '</div>'
                    )

                    dashboard_out = gr.Markdown()

                    refresh_dashboard = gr.Button(
                        "Refresh",
                        variant="primary",
                        elem_classes=["primary-action"],
                    )

                    refresh_dashboard.click(
                        dashboard_summary,
                        outputs=dashboard_out,
                    )

                    demo.load(
                        dashboard_summary,
                        outputs=dashboard_out,
                    )

                # ---- Take Attendance ----

                with gr.Column(visible=False) as pages["attendance"]:

                    gr.HTML(
                        '<div class="page-heading">Take Attendance</div>'
                        '<div class="page-subtext">'
                        'Upload a clear face photo and the system will '
                        'recognize the enrolled person.'
                        '</div>'
                    )

                    with gr.Row():

                        with gr.Column(
                            scale=1,
                            elem_classes=["section-card"],
                        ):

                            att_image = gr.Image(
                                type="pil",
                                label="Face Photo",
                                height=340,
                            )

                            att_session = gr.Radio(
                                ["Auto", "Morning", "Evening"],
                                value="Auto",
                                label="Session",
                                elem_classes=["session-radio"],
                            )

                            att_btn = gr.Button(
                                "Mark Attendance",
                                variant="primary",
                                elem_classes=["primary-action"],
                            )

                        with gr.Column(
                            scale=1,
                            elem_classes=["section-card"],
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
                        inputs=[att_image, att_session],
                        outputs=[att_status, att_time],
                    )

                # ---- Register Face ----

                with gr.Column(visible=False) as pages["register"]:

                    gr.HTML(
                        '<div class="page-heading">Register a New Face</div>'
                        '<div class="page-subtext">'
                        'Create a face profile using one clear, '
                        'front-facing photo.'
                        '</div>'
                    )

                    with gr.Row():

                        with gr.Column(
                            elem_classes=["section-card"],
                        ):

                            reg_image = gr.Image(
                                type="pil",
                                label="Registration Photo",
                                height=340,
                            )

                        with gr.Column(
                            elem_classes=["section-card"],
                        ):

                            reg_name = gr.Textbox(
                                label="Full Name",
                                placeholder="Enter the person's full name",
                            )

                            reg_confirm = gr.Textbox(
                                label="Confirm Name",
                                placeholder="Re-enter the same name",
                            )

                            reg_btn = gr.Button(
                                "Register Face",
                                variant="primary",
                                elem_classes=["primary-action"],
                            )

                            reg_status = gr.Textbox(
                                label="Registration Status",
                                lines=4,
                                interactive=False,
                            )

                    reg_btn.click(
                        register_new_face,
                        inputs=[reg_image, reg_name, reg_confirm],
                        outputs=reg_status,
                    )

                    gr.Markdown(
                        "**Registration guidelines:** clear photo &middot; "
                        "one face &middot; good lighting &middot; "
                        "front-facing &middot; high resolution",
                        elem_classes=["page-note"],
                    )

                # ---- Manage Faces ----

                with gr.Column(visible=False) as pages["manage"]:

                    gr.HTML(
                        '<div class="page-heading">Registered Faces</div>'
                        '<div class="page-subtext">'
                        'Review enrolled people and remove a face '
                        'profile when needed.'
                        '</div>'
                    )

                    refresh_manage_btn = gr.Button(
                        "Refresh Registered Faces",
                        variant="primary",
                        elem_classes=["primary-action"],
                    )

                    gr.HTML(
                        '<div id="registered-people-heading" class="component-heading">Registered People</div>'
                    )

                    registered_table = gr.Dataframe(
                        headers=["Name", "Registered At"],
                        interactive=False,
                        show_label=False,
                    )

                    gr.HTML(
                        '<div class="component-heading">Registered Photos</div>'
                    )

                    registered_gallery = gr.Gallery(
                        columns=4,
                        height="auto",
                        object_fit="cover",
                        show_label=False,
                    )

                    with gr.Row():

                        delete_dropdown = gr.Dropdown(
                            label="Select Person to Delete",
                            choices=db.enrolled_names(),
                        )

                        delete_btn = gr.Button(
                            "Delete Selected Face",
                            variant="stop",
                            elem_classes=["danger-action"],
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
                        "Deleting removes the person's face embedding(s) "
                        "and registered photo(s). Previous attendance "
                        "records remain unchanged.",
                        elem_classes=["page-note"],
                    )

                # ---- Attendance Records ----

                with gr.Column(visible=False) as pages["records"]:

                    gr.HTML(
                        '<div class="page-heading">Attendance Records</div>'
                        '<div class="page-subtext">'
                        'Browse and filter recorded attendance.'
                        '</div>'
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
                            placeholder="Used for Specific Person",
                        )

                        date_filter = gr.Textbox(
                            label="Date",
                            placeholder="YYYY-MM-DD",
                        )

                    with gr.Row():

                        view_btn = gr.Button(
                            "View Records",
                            variant="primary",
                            elem_classes=["primary-action"],
                        )

                        refresh_btn = gr.Button("Refresh")

                    gr.HTML(
                        '<div id="attendance-heading" class="component-heading">Attendance</div>'
                    )

                    records_table = gr.Dataframe(
                        interactive=False,
                        show_label=False,
                    )

                    view_btn.click(
                        view_records,
                        inputs=[view_type, person_filter, date_filter],
                        outputs=records_table,
                    )

                    refresh_btn.click(
                        view_records,
                        inputs=[view_type, person_filter, date_filter],
                        outputs=records_table,
                    )

                # ---- System Stats ----

                with gr.Column(visible=False) as pages["stats"]:

                    gr.HTML(
                        '<div class="page-heading">System Statistics</div>'
                        '<div class="page-subtext">'
                        'Face database, attendance and storage health.'
                        '</div>'
                    )

                    stats_btn = gr.Button(
                        "Refresh Statistics",
                        variant="primary",
                        elem_classes=["primary-action"],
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

                # ---- AI Assistant ----

                with gr.Column(visible=False) as pages["assistant"]:

                    gr.HTML(
                        '<div class="page-heading">Attendance Assistant</div>'
                        '<div class="page-subtext">'
                        'Ask questions about your attendance records in '
                        'natural language.'
                        '</div>'
                    )

                    with gr.Row():

                        with gr.Column(
                            elem_classes=["section-card"],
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
                                elem_classes=["primary-action"],
                            )

                        with gr.Column(
                            elem_classes=["section-card"],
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
        # Wire up sidebar navigation
        # ----------------------------------------------------

        page_keys = [key for key, _ in NAV_ITEMS]

        nav_outputs = (
            [pages[key] for key in page_keys]
            + [nav_buttons[key] for key in page_keys]
        )

        def _make_nav_handler(active_key):

            def _handler():

                visibility = [
                    gr.update(visible=(key == active_key))
                    for key in page_keys
                ]

                variants = [
                    gr.update(
                        variant=(
                            "primary"
                            if key == active_key
                            else "secondary"
                        )
                    )
                    for key in page_keys
                ]

                return visibility + variants

            return _handler

        for key in page_keys:

            nav_buttons[key].click(
                _make_nav_handler(key),
                outputs=nav_outputs,
            )

    return demo


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    build_app().launch()