"""
Central configuration: file paths and tunable parameters.
Keeping these in one place makes it easy to move data elsewhere
(e.g. onto a shared drive) without touching the rest of the code.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Registered face photos and the attendance log live at the project root,
# matching the layout shown in the system's own "System Stats" tab.
REGISTERED_FACES_DIR = os.path.join(BASE_DIR, "registered_faces")
ATTENDANCE_CSV_PATH = os.path.join(BASE_DIR, "attendance_records.csv")

# FAISS index + face metadata (name, registration timestamp per embedding).
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "data", "embeddings")
FAISS_INDEX_PATH = os.path.join(EMBEDDINGS_DIR, "face_index.faiss")
FACE_METADATA_PATH = os.path.join(EMBEDDINGS_DIR, "face_metadata.pkl")

EMBEDDING_DIM = 512

# Recognition parameters, tuned as described in the project report (Table 2,
# "Threshold Evaluation Before and After Fix"): the initial 0.15 threshold
# let very similar-looking but different people match each other (Table 1),
# so it was raised to 0.40, with a 0.35 backup threshold and a top-3
# candidate search added for more reliable matching.
MATCH_THRESHOLD = 0.40
BACKUP_THRESHOLD = 0.35
SEARCH_TOP_K = 3

for _dir in (REGISTERED_FACES_DIR, EMBEDDINGS_DIR):
    os.makedirs(_dir, exist_ok=True)
