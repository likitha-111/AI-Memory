"""
Memory Store: Manages semantic and episodic memory using ChromaDB.
- Semantic memory: stable facts, preferences, and routines extracted from conversations
- Episodic memory: specific user events or experiences extracted from conversations
"""

import json
import uuid
from datetime import datetime
from typing import Optional
import chromadb
from chromadb.utils import embedding_functions


class MemoryStore:
    def __init__(self, persist_dir: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        # Two collections: one for semantic facts, one for episodic conversations
        self.semantic = self.client.get_or_create_collection(
            name="semantic_memory",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )
        self.episodic = self.client.get_or_create_collection(
            name="episodic_memory",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )

        self.SEMANTIC_DUPLICATE_THRESHOLD = 0.82

    # ── Semantic Helper Methods ─────────────────────────────────────────────────

    def find_similar_semantic(self, memory_text: str, n: int = 5) -> list[dict]:
        count = self.semantic.count()
        if count == 0:
            return []

        results = self.semantic.query(
            query_texts=[memory_text],
            n_results=min(n, count),
            include=["documents", "metadatas", "distances"],
        )

        similar = []
        for _id, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similar.append({
                "id": _id,
                "document": doc,
                "metadata": meta,
                "relevance_score": 1 - dist,
            })
        return similar

    def add_memory(self, memory_text: str, source_session: str, session_id: str, importance: float) -> str:
        memory_id = str(uuid.uuid4())
        metadata = {
            "source_session": source_session,
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "importance": float(importance),
            "access_count": 0,
            "memory_type": "semantic",
        }
        self.semantic.add(ids=[memory_id], documents=[memory_text], metadatas=[metadata])
        return memory_id

    def update_memory(self, memory_id: str, memory_text: str, metadata: dict):
        updated_meta = metadata.copy()
        updated_meta["updated_at"] = datetime.now().isoformat()
        if "created_at" not in updated_meta:
            updated_meta["created_at"] = datetime.now().isoformat()
        if "access_count" not in updated_meta:
            updated_meta["access_count"] = 0
        try:
            self.semantic.update(ids=[memory_id], documents=[memory_text], metadatas=[updated_meta])
        except Exception:
            try:
                self.semantic.delete(ids=[memory_id])
            except Exception:
                pass
            self.semantic.add(ids=[memory_id], documents=[memory_text], metadatas=[updated_meta])

    def merge_memory(self, memory_id: str, existing_text: str, new_text: str, existing_metadata: dict, new_importance: float):
        merged_text = self._merge_memory_text(existing_text, new_text)
        updated_meta = existing_metadata.copy()
        updated_meta["importance"] = max(float(updated_meta.get("importance", 0.5)), float(new_importance))
        updated_meta["updated_at"] = datetime.now().isoformat()
        self.update_memory(memory_id, merged_text, updated_meta)

    def _merge_memory_text(self, existing_text: str, new_text: str) -> str:
        if existing_text == new_text:
            return existing_text
        if existing_text in new_text:
            return new_text
        if new_text in existing_text:
            return existing_text
        return new_text if len(new_text) >= len(existing_text) else existing_text

    def _normalize_text_set(self, text: str) -> set[str]:
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        stop_words = {"user", "is", "are", "was", "were", "do", "does", "did", "the", "a", "an", "their", "his", "her", "my", "me", "i", "no", "not", "has", "have", "had", "now", "currently", "still"}
        return {token for token in tokens if token not in stop_words}

    def _contains_negation(self, text: str) -> bool:
        lower = text.lower()
        negation_phrases = [
            "no longer",
            "quit",
            "stopped",
            "no longer drinks",
            "doesn't",
            "does not",
            "isn't",
            "is not",
            "never",
            "left",
            "changed jobs",
            "changed career",
            "new job",
            "no longer",
        ]
        return any(phrase in lower for phrase in negation_phrases)

    def _subject_overlap(self, text_a: str, text_b: str) -> bool:
        tokens_a = self._normalize_text_set(text_a)
        tokens_b = self._normalize_text_set(text_b)
        return len(tokens_a.intersection(tokens_b)) >= 2

    def _is_contradiction(self, existing_text: str, new_text: str) -> bool:
        if self._contains_negation(new_text) and not self._contains_negation(existing_text) and self._subject_overlap(existing_text, new_text):
            return True
        if self._contains_negation(existing_text) and not self._contains_negation(new_text) and self._subject_overlap(existing_text, new_text):
            return True
        if "changed jobs" in new_text.lower() and self._subject_overlap(existing_text, new_text):
            return True
        return False

    # ── Episodic Memory ──────────────────────────────────────────────────────

    def save_episodic_events(self, events: list[dict], source_session: str, session_id: str):
        """Save specific episodic memory events extracted from the conversation."""
        if not events:
            return

        ids = [str(uuid.uuid4()) for _ in events]
        documents = [event["memory"] for event in events]
        metadatas = [
            {
                "source_session": source_session,
                "session_id": session_id,
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "importance": float(event.get("importance", 0.5)),
                "access_count": 0,
                "memory_type": "episodic",
            }
            for event in events
        ]
        self.episodic.add(ids=ids, documents=documents, metadatas=metadatas)

    def get_relevant_episodes(self, query: str, n: int = 4) -> list[dict]:
        """Retrieve episodic memories most relevant to current query."""
        try:
            results = self.episodic.query(
                query_texts=[query],
                n_results=min(n, self.episodic.count() or 1),
                include=["documents", "metadatas", "distances"],
            )
            episodes = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                episodes.append({
                    "content": doc,
                    "metadata": meta,
                    "relevance_score": 1 - dist,
                })
            return episodes
        except Exception:
            return []

    def get_relevant_episodes_for_intents(self, intents: list[str], n: int = 6) -> list[dict]:
        """Retrieve episodic memories for a list of retrieval intents."""
        if not intents or self.episodic.count() == 0:
            return []

        candidates = {}
        for intent in intents:
            try:
                results = self.episodic.query(
                    query_texts=[intent],
                    n_results=min(n, self.episodic.count()),
                    include=["documents", "metadatas", "distances"],
                )
                for _id, doc, meta, dist in zip(
                    results["ids"][0],
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                ):
                    score = 1 - dist
                    if _id not in candidates or score > candidates[_id]["relevance_score"]:
                        candidates[_id] = {
                            "id": _id,
                            "content": doc,
                            "metadata": meta,
                            "relevance_score": score,
                        }
            except Exception:
                continue

        results = sorted(candidates.values(), key=lambda item: item["relevance_score"], reverse=True)
        if results:
            return results[:n]
        return self.get_relevant_episodes(intents[0], n=n)

    def get_relevant_facts_for_intents(self, intents: list[str], n: int = 8) -> list[dict]:
        """Retrieve semantic facts for a list of retrieval intents."""
        if not intents or self.semantic.count() == 0:
            return []

        candidates = {}
        for intent in intents:
            try:
                results = self.semantic.query(
                    query_texts=[intent],
                    n_results=min(n, self.semantic.count()),
                    include=["documents", "metadatas", "distances"],
                )
                for _id, doc, meta, dist in zip(
                    results["ids"][0],
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                ):
                    score = 1 - dist
                    if _id not in candidates or score > candidates[_id]["relevance_score"]:
                        candidates[_id] = {
                            "id": _id,
                            "fact": doc,
                            "metadata": meta,
                            "relevance_score": score,
                        }
            except Exception:
                continue

        results = sorted(candidates.values(), key=lambda item: item["relevance_score"], reverse=True)
        if results:
            return results[:n]
        return self.get_relevant_facts(intents[0], n=n)

    # ── Semantic Memory ──────────────────────────────────────────────────────

    def save_semantic_memories(self, memories: list[dict], source_session: str, session_id: str):
        """Save extracted semantic memories with deduplication and contradiction handling."""
        if not memories:
            return

        for memory in memories:
            memory_text = memory.get("memory", "").strip()
            importance = float(memory.get("importance", 0.5))
            if not memory_text:
                continue

            similar = self.find_similar_semantic(memory_text)
            if similar and similar[0]["relevance_score"] >= self.SEMANTIC_DUPLICATE_THRESHOLD:
                best = similar[0]
                if self._is_contradiction(best["document"], memory_text):
                    updated_meta = best["metadata"].copy()
                    updated_meta["importance"] = max(float(updated_meta.get("importance", 0.5)), importance)
                    updated_meta["updated_at"] = datetime.now().isoformat()
                    self.update_memory(best["id"], memory_text, updated_meta)
                else:
                    self.merge_memory(
                        best["id"],
                        best["document"],
                        memory_text,
                        best["metadata"],
                        importance,
                    )
            else:
                self.add_memory(memory_text, source_session, session_id, importance)

    def get_relevant_facts(self, query: str, n: int = 5) -> list[dict]:
        """Retrieve semantic facts most relevant to current query."""
        try:
            count = self.semantic.count()
            if count == 0:
                return []
            results = self.semantic.query(
                query_texts=[query],
                n_results=min(n, count),
                include=["documents", "metadatas", "distances"],
            )
            facts = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                facts.append({
                    "fact": doc,
                    "metadata": meta,
                    "relevance_score": 1 - dist,
                })
            return facts
        except Exception:
            return []

    # ── Stats ────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return {
            "total_episodes": self.episodic.count(),
            "total_facts": self.semantic.count(),
        }

    def clear_all(self):
            """Delete all memories by resetting both collections. No folder deletion — avoids Windows file lock and tenant errors."""
            try:
                self.client.delete_collection("episodic_memory")
                self.client.delete_collection("semantic_memory")
            except Exception:
                pass
            # Recreate fresh empty collections
            self.episodic = self.client.get_or_create_collection(
                name="episodic_memory",
                embedding_function=self.ef,
                metadata={"hnsw:space": "cosine"},
            )
            self.semantic = self.client.get_or_create_collection(
                name="semantic_memory",
                embedding_function=self.ef,
                metadata={"hnsw:space": "cosine"},
            )

    def close(self):
        """Close the persistent ChromaDB client to release file handles."""
        try:
            self.client.close()
        except Exception:
            pass