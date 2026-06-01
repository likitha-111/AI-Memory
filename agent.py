"""
Agent: LangGraph-powered conversational agent with memory retrieval.
Graph flow: retrieve_memories → generate_response → save_memories
"""

import os
from typing import TypedDict, Annotated
from groq import Groq
from langgraph.graph import StateGraph, END
from memory.store import MemoryStore 
from memory.ranker import MemoryRanker, RetrievalIntentGenerator
from memory.extractor import SemanticMemoryExtractor, EpisodicMemoryExtractor


# ── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    session_id: str
    user_message: str
    retrieved_episodes: list
    retrieved_facts: list
    response: str
    extracted_facts: list
    extracted_events: list
    retrieval_intents: list

# ── Node functions ────────────────────────────────────────────────────────────

def retrieve_memories(
    state: AgentState,
    store: MemoryStore,
    ranker: MemoryRanker,
    intent_generator: RetrievalIntentGenerator,
) -> AgentState:
    """Create retrieval intents, search separately, and rank relevant memories."""
    query = state["user_message"]
    intents = intent_generator.generate(query)
    if not intents:
        intents = [query]

    raw_facts = store.get_relevant_facts_for_intents(intents, n=8)
    raw_episodes = store.get_relevant_episodes_for_intents(intents, n=6)

    ranked_facts = ranker.rank(query, raw_facts, memory_type="fact", use_llm=False)
    ranked_episodes = ranker.rank(query, raw_episodes, memory_type="episode", use_llm=False)

    filtered_facts = [fact for fact in ranked_facts if fact.get("final_score", 0.0) >= 0.48][:4]
    filtered_episodes = [episode for episode in ranked_episodes if episode.get("final_score", 0.0) >= 0.45][:3]

    return {
        **state,
        "retrieved_episodes": filtered_episodes,
        "retrieved_facts": filtered_facts,
        "retrieval_intents": intents,
    }


def generate_response(state: AgentState, groq_client: Groq) -> AgentState:
    """Generate a response using the LLM with memory context injected."""
    query = state["user_message"]
    episodes = state["retrieved_episodes"]
    facts = state["retrieved_facts"]

    # Only include memories that scored highly enough to be genuinely relevant
    RELEVANCE_THRESHOLD = 0.65

    memory_sections = []

    if facts:
        fact_lines = "\n".join(
            f"• {f['fact']}"
            for f in facts if f["final_score"] >= RELEVANCE_THRESHOLD
        )
        if fact_lines:
            memory_sections.append(f"[Known facts about user]\n{fact_lines}")

    if episodes:
        ep_lines = "\n\n".join(
            f"{e['content'][:400]}"
            for e in episodes if e["final_score"] >= RELEVANCE_THRESHOLD
        )
        if ep_lines:
            memory_sections.append(f"[Relevant past conversations]\n{ep_lines}")

    memory_context = "\n\n".join(memory_sections)

    system_prompt = """You are a helpful AI assistant. Answer the user's message directly and naturally.

You may have memory context from past conversations provided below. Use it ONLY if it is directly relevant to what the user is asking right now.

STRICT RULES:
- Never mention, reference, or allude to past conversations unless the user explicitly asks about them.
- Never say things like "as we discussed", "you mentioned before", "since you enjoy X" unless the user asked you to recall something.
- If the user asks a factual or technical question, just answer it — do not connect it to past topics.
- Memory context is background awareness only. It should influence your answer silently when truly helpful, not be narrated back to the user."""

    user_content = query
    if memory_context:
        user_content = f"[Memory Context — use silently only if directly relevant]\n{memory_context}\n\n[User Message]\n{query}"

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.7,
        max_tokens=1024,
    )

    return {**state, "response": response.choices[0].message.content}


def save_memories(
    state: AgentState,
    store: MemoryStore,
    semantic_extractor: SemanticMemoryExtractor,
    episodic_extractor: EpisodicMemoryExtractor,
) -> AgentState:
    """Save extracted semantic and episodic memories after generating response."""
    semantic_memories = semantic_extractor.extract(state["user_message"], state["response"])
    episodic_events = episodic_extractor.extract(state["user_message"], state["response"])

    if semantic_memories:
        store.save_semantic_memories(
            semantic_memories,
            source_session=state["session_id"],
            session_id=state["session_id"],
        )
    if episodic_events:
        store.save_episodic_events(
            episodic_events,
            source_session=state["session_id"],
            session_id=state["session_id"],
        )

    return {
        **state,
        "extracted_facts": semantic_memories,
        "extracted_events": episodic_events,
    }


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_agent(groq_api_key: str, persist_dir: str = "./chroma_db"):
    """Build and compile the LangGraph agent."""
    groq_client = Groq(api_key=groq_api_key)
    store = MemoryStore(persist_dir=persist_dir)
    ranker = MemoryRanker(groq_client)
    intent_generator = RetrievalIntentGenerator(groq_client)
    semantic_extractor = SemanticMemoryExtractor(groq_client)
    episodic_extractor = EpisodicMemoryExtractor(groq_client)

    # Bind dependencies via closures
    def _retrieve(state): return retrieve_memories(state, store, ranker, intent_generator)
    def _generate(state): return generate_response(state, groq_client)
    def _save(state): return save_memories(state, store, semantic_extractor, episodic_extractor)

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("generate", _generate)
    graph.add_node("save", _save)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "save")
    graph.add_edge("save", END)

    return graph.compile(), store