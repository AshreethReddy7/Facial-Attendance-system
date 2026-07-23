"""
Face detection + embedding extraction.

Uses MTCNN (facenet-pytorch) to detect and align faces, and a pretrained
InceptionResnetV1 (VGGFace2 weights) to turn each face crop into a 512-d
embedding vector. Embeddings are L2-normalized so that cosine similarity
can be computed with a simple inner product downstream (see
src/face_database.py).
"""
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MIN_DETECTION_CONFIDENCE = 0.90


class FaceEmbedder:
    def __init__(self, device: str = None):
        self.device = device or _DEVICE
        self.mtcnn = MTCNN(keep_all=True, device=self.device)
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    def get_embeddings(self, image: Image.Image):
        """
        Detect every face in a PIL image and return a list of
        (embedding: np.ndarray[512] float32, box: (x1, y1, x2, y2)) tuples,
        sorted by nothing in particular. Returns [] if no face is found.
        """
        boxes, probs = self.mtcnn.detect(image)
        if boxes is None:
            return []

        faces = self.mtcnn.extract(image, boxes, save_path=None)
        if faces is None:
            return []

        with torch.no_grad():
            raw_embeddings = self.resnet(faces.to(self.device)).cpu().numpy()

        results = []
        for embedding, box, prob in zip(raw_embeddings, boxes, probs):
            if prob is None or prob < _MIN_DETECTION_CONFIDENCE:
                continue
            normed = embedding / (np.linalg.norm(embedding) + 1e-10)
            results.append((normed.astype("float32"), tuple(int(v) for v in box)))

        return results

    def get_single_embedding(self, image: Image.Image):
        """
        Convenience method for enrollment, where the input photo is
        expected to contain exactly one person. If several faces are
        detected, the largest bounding box (closest to the camera) wins.
        """
        faces = self.get_embeddings(image)
        if not faces:
            return None
        faces.sort(key=lambda f: (f[1][2] - f[1][0]) * (f[1][3] - f[1][1]), reverse=True)
        return faces[0][0]
