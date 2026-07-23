"""
Central configuration: file paths and tunable parameters.
Keeping these in one place makes it easy to move data elsewhere
(e.g. onto a shared drive) without touching the rest of the code.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

KNOWN_FACES_DIR = os.path.join(DATA_DIR, "known_faces")
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
ATTENDANCE_DIR = os.path.join(DATA_DIR, "attendance")

FAISS_INDEX_PATH = os.path.join(EMBEDDINGS_DIR, "face_index.faiss")
FACE_NAMES_PATH = os.path.join(EMBEDDINGS_DIR, "face_names.pkl")

# Embeddings are L2-normalized, so this is a cosine-similarity threshold.
# 1.0 = identical vectors. 0.75 is a reasonable starting point for
# InceptionResnetV1 (vggface2) embeddings; tune based on false-match rate.
MATCH_THRESHOLD = 0.75

EMBEDDING_DIM = 512

for _dir in (KNOWN_FACES_DIR, EMBEDDINGS_DIR, ATTENDANCE_DIR):
    os.makedirs(_dir, exist_ok=True)
