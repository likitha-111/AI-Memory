"""
Streamlit UI for the Long-Term Memory AI Assistant.
"""

import os
import uuid
import warnings
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
import streamlit as st
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
from agent import build_agent

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY", "")

st.set_page_config(
    page_title="Memory AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --border: #1e1e2e;
    --accent: #7c6af7;
    --accent-dim: #3d3680;
    --text: #e8e8f0;
    --muted: #6b6b80;
    --green: #4ade80;
    --amber: #fbbf24;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
}

.stApp { background: var(--bg); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

/* Header */
.mem-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 24px;
}
.mem-header h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.6rem;
    margin: 0;
    background: linear-gradient(135deg, #a78bfa, #7c6af7 50%, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.mem-badge {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    background: var(--accent-dim);
    color: #c4b5fd;
    padding: 3px 8px;
    border-radius: 20px;
    text-transform: uppercase;
}

/* Stat cards */
.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.stat-label {
    font-size: 0.7rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600;
}
.stat-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--accent);
    line-height: 1.2;
}

/* Memory pill */
.mem-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent-dim);
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 0.8rem;
    color: #b0b0c8;
}
.mem-pill .score {
    float: right;
    font-size: 0.7rem;
    color: var(--accent);
    font-weight: 600;
}
.mem-pill.fact { border-left-color: #059669; }

/* Chat messages */
.chat-user {
    background: linear-gradient(135deg, #1e1b4b, #1a1730);
    border: 1px solid var(--accent-dim);
    border-radius: 14px 14px 4px 14px;
    padding: 14px 18px;
    margin: 8px 0;
    margin-left: 20%;
    font-size: 0.92rem;
}
.chat-assistant {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px 14px 14px 4px;
    padding: 14px 18px;
    margin: 8px 0;
    margin-right: 10%;
    font-size: 0.92rem;
    line-height: 1.65;
}
.chat-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 6px;
}

/* New facts notification */
.new-facts {
    background: linear-gradient(135deg, #052e16, #064e3b);
    border: 1px solid #065f46;
    border-radius: 8px;
    padding: 10px 14px;
    margin-top: 8px;
    font-size: 0.78rem;
    color: #6ee7b7;
}

/* Input */
.stTextInput > div > div > input {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #6c5be6 !important;
    transform: translateY(-1px);
}

/* Divider */
hr { border-color: var(--border) !important; }

/* Scrollable memory panel */
.memory-scroll {
    max-height: 300px;
    overflow-y: auto;
}
</style>
""", unsafe_allow_html=True)


def init_session():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_memories" not in st.session_state:
        st.session_state.last_memories = {"episodes": [], "facts": [], "new_facts": [], "new_events": [], "expanded_query": ""}
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "store" not in st.session_state:
        st.session_state.store = None


def load_agent(api_key: str):
    agent, store = build_agent(groq_api_key=api_key)
    st.session_state.agent = agent
    st.session_state.store = store


def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="mem-header">
            <span style="font-size:1.8rem">🧠</span>
            <div>
                <h1>Memory AI</h1>
                <span class="mem-badge">Long-Term Memory</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        api_key = API_KEY

        if api_key and st.session_state.agent is None:
            with st.spinner("Initializing memory system..."):
                load_agent(api_key)
            st.success("Memory system ready!")
        elif api_key and st.session_state.agent is not None:
            st.markdown(
                '<div style="color:#4ade80;font-size:0.8rem;margin-bottom:12px">✓ Connected</div>',
                unsafe_allow_html=True
            )
        elif not api_key:
            st.error("GROQ_API_KEY not found in environment variables.")
        st.markdown("---")


        # Stats
        if st.session_state.store:
            stats = st.session_state.store.get_stats()
            logging.info(f"Memory Stats - Episodes: {stats['total_episodes']}, Facts: {stats['total_facts']}")

        st.markdown("---")

        # Memory retrieved for last turn
        mem = st.session_state.last_memories

        if mem.get("expanded_query"):
            st.markdown(f'<div style="font-size:0.7rem;color:#6b6b80;margin-bottom:8px">🔍 Query: <em>{mem["expanded_query"][:80]}</em></div>', unsafe_allow_html=True)

        if mem["facts"]:
            st.markdown("**🔵 Semantic Memories**")
            for f in mem["facts"][:4]:
                score = f.get("final_score", 0)
                st.markdown(f"""
                <div class="mem-pill fact">
                    <span class="score">{score:.2f}</span>
                    {f['fact'][:100]}
                </div>""", unsafe_allow_html=True)

        if mem["episodes"]:
            st.markdown("**🟣 Episodic Memories**")
            for e in mem["episodes"][:3]:
                score = e.get("final_score", 0)
                preview = e["content"][:120].replace("\n", " ")
                st.markdown(f"""
                <div class="mem-pill">
                    <span class="score">{score:.2f}</span>
                    {preview}...
                </div>""", unsafe_allow_html=True)

        if not mem["facts"] and not mem["episodes"]:
            st.markdown('<div style="color:#6b6b80;font-size:0.8rem">No memories retrieved yet. Start chatting!</div>', unsafe_allow_html=True)

        st.markdown("---")

        # Session controls
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🔄 New Session", use_container_width=True):
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.messages = []
                st.session_state.last_memories = {"episodes": [], "facts": [], "new_facts": [], "expanded_query": ""}
                st.rerun()
        with col_b:
            if st.button("🗑️ Clear All Memory", use_container_width=True):
                store = st.session_state.get("store")
                if store:
                    store.clear_all()
                st.session_state.messages = []
                st.session_state.last_memories = {"episodes": [], "facts": [], "new_facts": [], "expanded_query": ""}
                st.rerun()

        st.markdown("""
        <div style="margin-top:20px;color:#6b6b80;font-size:0.72rem;line-height:1.6">
            <strong style="color:#9090a8">Architecture</strong><br>
            🔷 Vector DB: ChromaDB<br>
            🔷 Embeddings: MiniLM-L6<br>
            🔷 LLM: Groq (LLaMA 3)<br>
            🔷 Ranking: LLM-judged<br>
            🔷 Flow: LangGraph DAG
        </div>
        """, unsafe_allow_html=True)


def render_chat():
    st.markdown("""
    <div style="padding: 4px 0 20px">
        <h2 style="font-family:'Syne',sans-serif;font-weight:700;font-size:1.3rem;margin:0;color:#e8e8f0">
            Conversation
        </h2>
        <p style="color:#6b6b80;font-size:0.82rem;margin:4px 0 0">
            I remember our past conversations across sessions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Display history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="chat-user">
                <div class="chat-label">You</div>
                {msg['content']}
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="chat-assistant">
                <div class="chat-label">🧠 Memory AI</div>
                {msg['content']}
            </div>""", unsafe_allow_html=True)


    # Input
    with st.form("chat_form", clear_on_submit=True):
        col1, col2 = st.columns([5, 1])
        with col1:
            user_input = st.text_input(
                "Message",
                placeholder="Ask me anything — I remember our past conversations...",
                label_visibility="collapsed",
            )
        with col2:
            send = st.form_submit_button("Send →", use_container_width=True)

    if send and user_input.strip():
        if st.session_state.agent is None:
            st.warning("Please enter your Groq API key in the sidebar.")
            return

        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("Retrieving memories & thinking..."):
            result = st.session_state.agent.invoke({
                "session_id": st.session_state.session_id,
                "user_message": user_input,
                "retrieved_episodes": [],
                "retrieved_facts": [],
                "response": "",
                "extracted_facts": [],
            })

        # Update sidebar memory display
        st.session_state.last_memories = {
            "episodes": result.get("retrieved_episodes", []),
            "facts": result.get("retrieved_facts", []),
            "new_facts": result.get("extracted_facts", []),
            "new_events": result.get("extracted_events", []),
            "expanded_query": result.get("expanded_query", ""),
        } 

        logging.info(f"Retrieved Facts: {result.get('retrieved_facts')}")
        logging.info(f"New Facts Extracted: {result.get('extracted_facts', [])}")
        logging.info(f"New Events Extracted: {result.get('extracted_events', [])}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "new_facts": result.get("extracted_facts", []),
            "new_events": result.get("extracted_events", []),
        })

        st.rerun()


def main():
    init_session()
    render_sidebar()

    if not st.session_state.messages:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px 40px;color:#6b6b80">
            <div style="font-size:3rem;margin-bottom:16px">🧠</div>
            <h2 style="font-family:'Syne',sans-serif;color:#9090b0;font-size:1.2rem;font-weight:600">
                I remember everything we've talked about
            </h2>
            <p style="font-size:0.85rem;max-width:400px;margin:0 auto;line-height:1.7">
                Start a conversation. I use semantic + episodic memory with LLM-ranked retrieval 
                to bring up relevant context from our past interactions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    render_chat()


if __name__ == "__main__":
    main()