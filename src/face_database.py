"""
FAISS-backed store of known face embeddings.

Embeddings coming out of FaceEmbedder are L2-normalized 512-d vectors,
so an inner-product FAISS index (IndexFlatIP) doubles as an exact
cosine-similarity nearest-neighbor search.
"""
import os
import pickle

import faiss
import numpy as np

from config import FAISS_INDEX_PATH, FACE_NAMES_PATH, EMBEDDING_DIM, MATCH_THRESHOLD


class FaceDatabase:
    def __init__(self):
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.names = []  # names[i] corresponds to the i-th vector in self.index
        self._load()

    def _load(self):
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FACE_NAMES_PATH):
            self.index = faiss.read_index(FAISS_INDEX_PATH)
            with open(FACE_NAMES_PATH, "rb") as f:
                self.names = pickle.load(f)

    def save(self):
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        with open(FACE_NAMES_PATH, "wb") as f:
            pickle.dump(self.names, f)

    def add_face(self, name: str, embedding: np.ndarray):
        vec = embedding.reshape(1, -1).astype("float32")
        self.index.add(vec)
        self.names.append(name)
        self.save()

    def is_empty(self) -> bool:
        return self.index.ntotal == 0

    def search(self, embedding: np.ndarray, threshold: float = MATCH_THRESHOLD):
        """
        Returns (name, score) for the closest known face if the cosine
        similarity clears `threshold`, otherwise (None, best_score) so the
        caller can still see how close the nearest match was.
        """
        if self.is_empty():
            return None, 0.0

        vec = embedding.reshape(1, -1).astype("float32")
        scores, indices = self.index.search(vec, k=1)
        best_score = float(scores[0][0])
        best_idx = int(indices[0][0])

        if best_score >= threshold and 0 <= best_idx < len(self.names):
            return self.names[best_idx], best_score
        return None, best_score

    def enrolled_names(self):
        return sorted(set(self.names))
