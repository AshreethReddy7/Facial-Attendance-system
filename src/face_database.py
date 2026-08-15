"""
FAISS-backed store of enrolled face embeddings.

Embeddings from FaceEmbeddingExtractor are L2-normalized 512-d vectors, so
an inner-product FAISS index (IndexFlatIP) doubles as an exact
cosine-similarity nearest-neighbor search.

Recognition parameters were tuned during testing (see the project report,
Table 1 and Table 2): the initial 0.15 threshold let different people
match each other, so the working threshold was raised to 0.40, with a 0.35
backup threshold and a top-3 candidate search for more reliable matching.
"""
import os
import pickle
from datetime import datetime

import faiss
import numpy as np

from config import (
    FAISS_INDEX_PATH,
    FACE_METADATA_PATH,
    EMBEDDING_DIM,
    MATCH_THRESHOLD,
    SEARCH_TOP_K,
)


class FaceDatabase:
    def __init__(self):
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.metadata = []  # metadata[i] = {"name": ..., "registered_at": ...} for the i-th vector
        self._load()

    def _load(self):
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FACE_METADATA_PATH):
            self.index = faiss.read_index(FAISS_INDEX_PATH)
            with open(FACE_METADATA_PATH, "rb") as f:
                self.metadata = pickle.load(f)

    def save(self):
        os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        with open(FACE_METADATA_PATH, "wb") as f:
            pickle.dump(self.metadata, f)

    def add_face(self, name: str, embedding: np.ndarray):
        vec = embedding.reshape(1, -1).astype("float32")
        self.index.add(vec)
        self.metadata.append({"name": name, "registered_at": datetime.now().isoformat()})
        self.save()

    def is_empty(self) -> bool:
        return self.index.ntotal == 0

    def count(self) -> int:
        return self.index.ntotal

    def enrolled_names(self):
        return sorted({m["name"] for m in self.metadata})

    def search_person(self, embedding: np.ndarray, threshold: float = MATCH_THRESHOLD):
        """
        Searches the top-K nearest enrolled faces and returns (name, similarity)
        for the closest one if it clears `threshold`, otherwise None.

        A top-K (rather than top-1) search is used so close runner-up scores
        can be inspected/logged — this was the fix for the ambiguous, easily
        -confused matches documented in Table 1 of the report.
        """
        if self.is_empty():
            return None

        vec = embedding.reshape(1, -1).astype("float32")
        k = min(SEARCH_TOP_K, self.index.ntotal)
        scores, indices = self.index.search(vec, k=k)

        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.metadata) and score >= threshold:
                return self.metadata[idx]["name"], float(score)
        return None
