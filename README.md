# 🧠 Long-Term Memory AI Assistant

An AI assistant that remembers previous conversations and retrieves relevant memories intelligently — using semantic memory, episodic memory, and LLM-judged memory ranking.

---


### Memory Types

| Type | What it stores | Collection |
|------|---------------|------------|
| **Episodic** | Full conversation turns (user + assistant) | `episodic_memory` |
| **Semantic** | Extracted facts & preferences | `semantic_memory` |

### Memory Pipeline per Turn

1. **Retrieve** — Query both ChromaDB collections with the user message
2. **Rank** — Send retrieved memories to LLM for contextual relevance scoring (not a static formula)
3. **Generate** — Inject top-ranked memories into system context, call Groq LLaMA 3
4. **Save** — Store episode + extract new semantic facts via LLM

### Memory Ranking (LLM-judged)

Instead of a static formula, the ranker sends all retrieved memories to a fast LLaMA 3 8B model and asks it to score each one 0–1 based on contextual usefulness. The final score blends:
- `0.4 × vector_similarity` (from ChromaDB cosine distance)
- `0.6 × llm_relevance_score` (contextual judgment)

---

## Project Structure

```
memory-ai/
├── app.py              # Streamlit UI
├── agent.py            # LangGraph agent (retrieve → generate → save)
├── memory/
│   ├── store.py        # ChromaDB semantic + episodic storage
│   ├── ranker.py       # LLM-based memory ranking
│   └── extractor.py    # Fact extraction from conversations
├── requirements.txt
└── .env
```

---

## Setup

### 1. Install dependencies

```bash
cd memory-ai
pip install -r requirements.txt
```

### 2. Set your Groq API key

Either create a `.env` file:
```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...
```

Or enter it directly in the Streamlit sidebar.

Get a free Groq API key at: https://console.groq.com

### 3. Run

```bash
streamlit run app.py
```

---