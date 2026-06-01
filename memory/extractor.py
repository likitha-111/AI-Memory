import json
import re
from groq import Groq

SEMANTIC_MEMORY_PROMPT = """
<role>
You are a memory extraction system responsible for identifying stable, enduring facts about the user.
</role>

<conversation>
{conversation}
</conversation>

<objective>
Extract only specific user facts that are likely to remain useful across future conversations.
Prefer concrete, enduring statements over abstract summaries or goals.
Do not extract temporary requests, questions, or general aspirations.
Ignore assistant text and extract only what the user explicitly claims about themselves.
If no valid facts are present in the conversation, return an empty JSON array: []
Do NOT return the examples provided below.
</objective>

<examples>
Good semantic memories (Do NOT extract these):
- User is learning guitar
- User practices guitar every evening
- User is getting back into running

Bad semantic memories:
- User wants to improve music skills
- User is looking for help
- User may start running soon
</examples>

<output_format>
Return only a valid JSON array of objects. If there are no facts to extract, return [].

Each object must contain:
- "memory": a concise string starting with "User"
- "importance": a number between 0.0 and 1.0

No markdown.
No explanations.
No additional text.
</output_format>
"""

EPISODIC_MEMORY_PROMPT = """
<role>
You are a memory extraction system responsible for identifying specific events or experiences the user mentions.
</role>

<conversation>
{conversation}
</conversation>

<objective>
Extract only concrete episodic events or episodes described by the user.
Prefer time-bound experiences, outcomes, or single incidents.
Do not store generic habits, broad goals, or abstract summaries.
If no valid events are present in the conversation, return an empty JSON array: []
Do NOT return the examples provided below.
**Ensure the architecture generalizes across domains and does not rely on hardcoded examples, keywords, or specific conversation topics.**
</objective>

<examples>
Good episodic memories (Do NOT extract these):
- User recorded their guitar playing last week and was disappointed with the result.
- User completed a 3 km run without stopping yesterday.

Bad episodic memories:
- User practices guitar every evening
- User is learning guitar
- User wants to improve music skills
</examples>

<output_format>
Return only a valid JSON array of objects. If there are no events to extract, return [].

Each object must contain:
- "memory": a concise string starting with "User"
- "importance": a number between 0.0 and 1.0

No markdown.
No explanations.
No additional text.
</output_format>
"""


class BaseMemoryExtractor:
    def __init__(self, groq_client: Groq):
        self.groq = groq_client

    @staticmethod
    def _clean_raw_response(raw: str) -> str:
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        return raw.strip()

    @staticmethod
    def _normalize_importance(value) -> float:
        try:
            importance = float(value)
        except (TypeError, ValueError):
            importance = 0.5
        return max(0.0, min(1.0, importance))

    @staticmethod
    def _is_memory_worthy(text: str) -> bool:
        normalized = text.strip().lower()
        if len(normalized) < 20:
            return False

        reject_patterns = [
            r"\\b(?:likely|probably|appears|seems|might|may|could|should|perhaps|maybe|would like|wants to|hopes to|plans to|intend to)\\b",
            r"\\b(?:strong analytical mind|busy schedule|recurring activity|current turn|temporary|question|asking|assistant suggestion|assistant recommendations?)\\b",
        ]
        if any(re.search(pattern, normalized) for pattern in reject_patterns):
            return False

        vague_phrases = [
            "is looking for advice",
            "is looking for help",
            "is asking",
            "currently planning",
            "current conversation",
            "has a busy schedule",
            "has a strong analytical mind",
            "asks a question",
            "is interested in",
        ]
        if any(phrase in normalized for phrase in vague_phrases):
            return False

        return True

    def _parse_memories(self, raw: str) -> list[dict]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return []

        memories = []
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, str):
                    memory = item.strip()
                    importance = 0.5
                elif isinstance(item, dict):
                    memory = (item.get("memory") or item.get("event") or item.get("fact") or "").strip()
                    importance = item.get("importance", 0.5)
                else:
                    continue

                if not memory or not memory.lower().startswith("user"):
                    continue

                importance = self._normalize_importance(importance)
                if self._is_memory_worthy(memory):
                    memories.append({"memory": memory, "importance": importance})

        return memories

    def _extract(self, user_msg: str, assistant_msg: str, prompt_template: str) -> list[dict]:
        if not user_msg:
            return []

        conversation = f"User: {user_msg}\nAssistant: {assistant_msg}"
        try:
            response = self.groq.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "You extract structured memories and return only valid JSON. Never use markdown or explanatory text."},
                    {"role": "user", "content": prompt_template.format(conversation=conversation)}
                ],
                temperature=0.0,
                max_tokens=300,
            )
            raw = self._clean_raw_response(response.choices[0].message.content)
            return self._parse_memories(raw)
        except Exception as e:
            raw_display = raw if 'raw' in locals() else 'N/A'
            print(f"[Extractor] Failed to parse memory extraction response: {e!r} | raw={raw_display!r}")
            return []


class SemanticMemoryExtractor(BaseMemoryExtractor):
    def extract(self, user_msg: str, assistant_msg: str) -> list[dict]:
        """Extract stable semantic memories from a conversation turn."""
        return self._extract(user_msg, assistant_msg, SEMANTIC_MEMORY_PROMPT)


class EpisodicMemoryExtractor(BaseMemoryExtractor):
    def extract(self, user_msg: str, assistant_msg: str) -> list[dict]:
        """Extract specific episodic memories from a conversation turn."""
        return self._extract(user_msg, assistant_msg, EPISODIC_MEMORY_PROMPT)
