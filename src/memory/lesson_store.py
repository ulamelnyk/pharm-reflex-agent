import uuid
from typing import List
import chromadb
from src.config import settings


class LessonMemoryStore:
    """
    Persistent vector memory (ChromaDB) that stores generalizable drug-discovery
    lessons extracted from past reflection cycles and retrieves relevant rules
    for new targets.
    """

    def __init__(self, persist_dir: str = settings.chroma_persist_dir):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name="pharm_reflex_lessons")

    def add_lesson(self, target_name: str, lesson_text: str) -> None:
        """Save a new generalizable lesson into vector memory."""
        if not lesson_text or not lesson_text.strip():
            return

        doc_id = str(uuid.uuid4())
        self.collection.add(
            documents=[lesson_text.strip()],
            metadatas=[{"target": target_name}],
            ids=[doc_id]
        )
        print(f"[Memory] Saved new lesson for '{target_name}': {lesson_text}")

    def retrieve_relevant_lessons(self, query_text: str, n_results: int = 3) -> List[str]:
        """Retrieve the most semantically relevant past lessons for the current goal."""
        count = self.collection.count()
        if count == 0:
            return []

        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(n_results, count)
        )
        documents = results.get("documents", [[]])[0]
        return documents

    def get_all_lessons(self) -> List[dict]:
        """Return all stored lessons for display in the Streamlit UI."""
        data = self.collection.get()
        lessons = []
        for doc, meta in zip(data.get("documents", []), data.get("metadatas", [])):
            lessons.append({"target": meta.get("target", "General"), "lesson": doc})
        return lessons