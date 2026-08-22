# Face Attendance System

An AI-powered face attendance system built with Python, CNN-based face embeddings, FAISS, Gradio, and a RAG-based attendance assistant.

## Features

- Face registration with a person's name
- CNN-based face embedding extraction
- FAISS-based face similarity search
- Automatic face recognition
- Morning and evening attendance sessions
- Attendance record management
- Attendance dashboard
- Registered face management
- Attendance statistics
- Natural-language attendance queries using the RAG assistant
- Local storage of face data and attendance records
- Modern Gradio web interface

## Technologies

- Python
- Gradio
- Pandas
- Pillow
- OpenCV
- FAISS
- PyTorch
- Torchvision
- Scikit-learn
- CNN / Deep Learning
- RAG (Retrieval-Augmented Generation)

## Project Structure

```text
Facial-Attendance-system/
│
├── main.py
├── register_face.py
├── config.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── run.bat
├── run.ps1
├── setup.bat
├── setup.ps1
│
├── src/
│   ├── app.py
│   ├── modern_app.py
│   ├── face_database.py
│   ├── face_embedding_model.py
│   ├── attendance_manager.py
│   └── rag_assistant.py
│
├── registered_faces/
│   └── .gitkeep
│
└── data/
    └── embeddings/
        └── .gitkeep