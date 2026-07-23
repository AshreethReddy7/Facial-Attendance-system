"""
Lightweight RAG assistant over attendance records.

Each attendance row is turned into a short natural-language sentence,
e.g. "On 2026-07-23, Ashreeth Reddy was marked present at 09:04:12."
A TF-IDF retriever pulls the sentences most relevant to a question. If
an ANTHROPIC_API_KEY is set, the retrieved context is handed to Claude
to produce a natural-language answer; without a key, the retrieved
records are returned directly, so the assistant still works fully
offline end to end.
"""
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.attendance_manager import AttendanceManager

# If the fallback LLM call is ever wired up to a different provider or
# model, update this constant. Current as of this project's setup:
# see https://docs.claude.com/en/docs/about-claude/models for the
# latest available model names.
LLM_MODEL = "claude-sonnet-5"


def _row_to_sentence(row) -> str:
    return f"On {row['Date']}, {row['Name']} was marked {row['Status'].lower()} at {row['Time']}."


class RAGAssistant:
    def __init__(self, attendance_manager: AttendanceManager = None):
        self.attendance_manager = attendance_manager or AttendanceManager()

    def _build_corpus(self):
        df = self.attendance_manager.get_all_records()
        return [_row_to_sentence(row) for _, row in df.iterrows()]

    def retrieve(self, query: str, top_k: int = 8):
        corpus = self._build_corpus()
        if not corpus:
            return []

        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus + [query])
        query_vec = matrix[-1]
        doc_matrix = matrix[:-1]

        scores = cosine_similarity(query_vec, doc_matrix).flatten()
        ranked = sorted(zip(corpus, scores), key=lambda pair: pair[1], reverse=True)
        return [sentence for sentence, score in ranked[:top_k] if score > 0]

    def answer(self, query: str) -> str:
        context = self.retrieve(query)
        if not context:
            return "I couldn't find any attendance records matching that question."

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return "Relevant attendance records:\n" + "\n".join(f"- {c}" for c in context)

        try:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
            prompt = (
                "Answer the question using only the attendance records below. "
                "Be concise and only state what the records support.\n\n"
                "Records:\n" + "\n".join(context) + f"\n\nQuestion: {query}"
            )
            response = client.messages.create(
                model=LLM_MODEL,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception:
            # Fail gracefully to the raw retrieved records rather than
            # crashing the UI if the API call errors out for any reason.
            return "Relevant attendance records:\n" + "\n".join(f"- {c}" for c in context)
