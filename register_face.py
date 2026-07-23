"""
CLI tool to enroll a new person into the face database.

Usage:
    python register_face.py --name "Ashreeth Reddy" --image path/to/photo.jpg
    python register_face.py --name "Ashreeth Reddy" --webcam

The photo (or webcam capture) should contain exactly one clear, front-facing
view of the person's face.
"""
import argparse
import sys

import cv2
from PIL import Image

from src.face_embedder import FaceEmbedder
from src.face_database import FaceDatabase


def capture_from_webcam() -> Image.Image:
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Could not access the webcam.")

    print("Press SPACE to capture, ESC to cancel.")
    frame = None
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                raise RuntimeError("Failed to read from webcam.")
            cv2.imshow("Register Face - press SPACE to capture", frame)
            key = cv2.waitKey(1)
            if key % 256 == 27:  # ESC
                frame = None
                break
            if key % 256 == 32:  # SPACE
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    if frame is None:
        raise RuntimeError("Capture cancelled.")

    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def main():
    parser = argparse.ArgumentParser(description="Enroll a new face into the attendance system.")
    parser.add_argument("--name", required=True, help="Full name of the person to enroll.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Path to a photo containing the person's face.")
    source.add_argument("--webcam", action="store_true", help="Capture a photo from the webcam.")
    args = parser.parse_args()

    if args.webcam:
        image = capture_from_webcam()
    else:
        image = Image.open(args.image).convert("RGB")

    embedder = FaceEmbedder()
    embedding = embedder.get_single_embedding(image)

    if embedding is None:
        print(f"No face detected for '{args.name}'. Try a clearer, front-facing photo.")
        sys.exit(1)

    db = FaceDatabase()
    db.add_face(args.name, embedding)
    print(f"Enrolled '{args.name}'. Database now has {len(db.enrolled_names())} unique person(s).")


if __name__ == "__main__":
    main()
