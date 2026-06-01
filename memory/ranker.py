"""
Memory Ranker: Generates retrieval intents and scores memories using relevance, recency, importance, and specificity.
"""

import json
import re
from datetime import datetime, timezone
from typing import Optional
from groq import Groq


INTENT_GENERATION_PROMPT = """You are a retrieval intent generator.
Given a user's message, produce a short list of retrieval intent phrases that describe the topics or memory axes most useful for searching memory.
Return ONLY a valid JSON array of short intent strings.
Do not include additional explanation.
Example: ["running progress", "guitar progress", "recent achievements"]

User message:
{user_message}
"""

RANKING_PROMPT = """You are a memory relevance judge. Given a user's current message and a list of memories,
score each memory from 0.0 to 1.0 based on how useful it would be for answering the current message.

Consider:
- Direct topical relevance
- Contextual usefulness
- Recency of the memory
- Importance of the memory
- Specificity and concreteness of the memory
- Whether the memory is likely to change the response

Current message: {query}
Memory type: {memory_type}

Memories to rank (JSON list):
{memories}

Respond ONLY with a JSON array of scores in the same order as the input memories.
Example: [0.9, 0.2, 0.7]
"""


class RetrievalIntentGenerator:
    def __init__(self, groq_client: Optional[Groq] = None):
        self.groq = groq_client

    def generate(self, user_message: str) -> list[str]:
        if not user_message:
            return []

        if not self.groq:
            return self._heuristic_intents(user_message)

        try:
            response = self.groq.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "Generate only short retrieval intents in JSON."},
                    {"role": "user", "content": INTENT_GENERATION_PROMPT.format(user_message=user_message)}
                ],
                temperature=0.0,
                max_tokens=150,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
            intents = json.loads(raw)
            if isinstance(intents, list):
                return [intent.strip() for intent in intents if isinstance(intent, str) and intent.strip()]
        except Exception:
            pass

        return self._heuristic_intents(user_message)

    def _heuristic_intents(self, user_message: str) -> list[str]:
        lower = user_message.lower()
        intents = []

        if any(keyword in lower for keyword in ["guitar", "music", "piano", "practice", "song"]):
            intents.append("guitar progress")
        if any(keyword in lower for keyword in ["run", "running", "jog", "mile", "km", "race"]):
            intents.append("running progress")
        if any(keyword in lower for keyword in ["job", "work", "career", "position", "role"]):
            intents.append("career update")
        if any(keyword in lower for keyword in ["weekend", "productive", "achievement", "accomplished", "today", "yesterday"]):
            intents.append("recent achievements")
        if any(keyword in lower for keyword in ["health", "wellness", "sleep", "exercise", "fitness"]):
            intents.append("health and fitness")
        if not intents:
            return [user_message.strip()]
        if user_message.strip() not in intents:
            intents.append(user_message.strip())
        return list(dict.fromkeys(intents))


class MemoryRanker:
    def __init__(self, groq_client: Optional[Groq] = None):
        self.groq = groq_client

    def rank(self, query: str, memories: list[dict], memory_type: str = "episode", use_llm: bool = False) -> list[dict]:
        if not memories:
            return []

        key = "content" if memory_type == "episode" else "fact"

        scored = []
        for mem in memories:
            mem = mem.copy()
            mem_text = mem.get(key, "")
            metadata = mem.get("metadata", {}) or {}
            mem["vector_score"] = float(mem.get("relevance_score", 0.0))
            mem["importance_score"] = self._importance_score(metadata.get("importance", 0.5))
            mem["recency_score"] = self._recency_score(metadata)
            mem["specificity_score"] = self._specificity_score(mem_text)
            mem["access_count_score"] = self._access_count_score(metadata.get("access_count", 0))
            mem["final_score"] = self._combined_score(mem)
            scored.append(mem)

        if use_llm and self.groq and len(scored) <= 8:
            scored = self._apply_llm_relevance(query, scored, key, memory_type)

        return sorted(scored, key=lambda x: x["final_score"], reverse=True)

    def _apply_llm_relevance(self, query: str, memories: list[dict], key: str, memory_type: str) -> list[dict]:
        memory_texts = [m[key] for m in memories]
        prompt = RANKING_PROMPT.format(query=query, memory_type=memory_type, memories=json.dumps(memory_texts, indent=2))
        try:
            response = self.groq.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
            scores = json.loads(raw)
            if isinstance(scores, list) and len(scores) == len(memories):
                ranked = []
                for mem, llm_score in zip(memories, scores):
                    mem = mem.copy()
                    mem["llm_relevance"] = float(llm_score)
                    mem["final_score"] = 0.6 * mem["final_score"] + 0.4 * float(llm_score)
                    ranked.append(mem)
                return ranked
        except Exception:
            pass
        return memories

    @staticmethod
    def _importance_score(value) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.5

    @staticmethod
    def _access_count_score(value) -> float:
        try:
            count = float(value)
        except (TypeError, ValueError):
            count = 0.0
        return max(0.0, min(1.0, count / 10.0))

    @staticmethod
    def _recency_score(metadata: dict) -> float:
        timestamp = metadata.get("updated_at") or metadata.get("created_at")
        if not timestamp:
            return 0.5
        try:
            timestamp = timestamp.replace("Z", "+00:00")
            dt = datetime.fromisoformat(timestamp)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds() / 86400.0
            return max(0.0, 1.0 - min(age_days / 30.0, 1.0))
        except Exception:
            return 0.5

    @staticmethod
    def _specificity_score(text: str) -> float:
        lowered = text.lower()
        if any(token in lowered for token in ["yesterday", "last week", "last month", "today", "this week", "completed", "recorded", "without stopping", "quit", "no longer", "changed jobs", "for", "5 km", "3 km", "km", "miles", "runs", "practice every"]):
            return 1.0
        if re.search(r"\b\d+\b", lowered):
            return 0.95
        generic_phrases = ["user is", "user likes", "user enjoys", "user has", "user wants", "user is getting", "user is learning"]
        if any(phrase in lowered for phrase in generic_phrases):
            return 0.35
        if len(lowered) < 40:
            return 0.6
        return 0.8

    @staticmethod
    def _combined_score(mem: dict) -> float:
        return (
            0.35 * mem.get("vector_score", 0.0)
            + 0.25 * mem.get("importance_score", 0.5)
            + 0.20 * mem.get("recency_score", 0.5)
            + 0.15 * mem.get("specificity_score", 0.5)
            + 0.05 * mem.get("access_count_score", 0.0)
        )
