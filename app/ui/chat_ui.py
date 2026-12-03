import streamlit as st
import httpx
import json
import uuid
from pathlib import Path
from datetime import datetime
from typing import List, Dict

st.set_page_config(
    page_title="CRAG AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .stChatMessage {
        border-radius: 15px;
        padding: 10px;
        margin-bottom: 10px;
    }
    .stSidebar {
        background-color: #f8f9fa;
    }
    .source-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 10px;
        margin-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Configuration 
API_URL = "http://localhost:8000"
SESSIONS_FILE = Path("data/sessions.json")
DOCS_DIR = Path("docs")

if not DOCS_DIR.exists():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

#Ensure session file exists
if not SESSIONS_FILE.exists():
    SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SESSIONS_FILE, "w") as f:
        json.dump({}, f)

#Helpers
def load_sessions() -> Dict:
    try:
        with open(SESSIONS_FILE, "r") as f:
            return json.load(f)
    except:
        return {}

def save_sessions(sessions: Dict):
    with open(SESSIONS_FILE, "w") as f:
        json.dump(sessions, f, indent=4)

def add_message(session_id: str, role: str, content: str):
    sessions = load_sessions()
    if session_id not in sessions:
        sessions[session_id] = {
            "name": f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "messages": []
        }
    sessions[session_id]["messages"].append({
        "role": role,
        "content": content
    })
    save_sessions(sessions)

# Session state
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

#Sidebar
with st.sidebar:
    st.title("💬 CRAG Chats")

    if st.button("➕ New Chat", use_container_width=True):
        sid = str(uuid.uuid4())
        st.session_state.current_session_id = sid
        st.session_state.chat_history = []
        add_message(sid, "system", "You are a helpful assistant.")
        st.rerun()

    st.divider()

    st.subheader("📂 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload documents", 
        type=["txt", "pdf", "docx", "md"], 
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        if st.button("🚀 Process Documents", use_container_width=True):
            with st.status("Processing files...", expanded=True) as status:
                for uploaded_file in uploaded_files:
                    st.write(f"Saving {uploaded_file.name}...")
                    with open(DOCS_DIR / uploaded_file.name, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                
                st.write("Refreshing Vector Database...")
                try:
                    with httpx.Client(timeout=None) as client:
                        resp = client.post(f"{API_URL}/initialize", json={"force_reload": False})
                        if resp.status_code == 200:
                            status.update(label="✅ Database Updated!", state="complete")
                        else:
                            st.error(f"Failed to refresh DB: {resp.text}")
                except Exception as e:
                    st.error(f"Error: {e}")

    st.divider()

    sessions = load_sessions()
    for sid, sdata in reversed(list(sessions.items())):
        col1, col2 = st.columns([0.8, 0.2])

        with col1:
            label = sdata["name"]
            if sid == st.session_state.current_session_id:
                label = "👉 " + label

            if st.button(label, key=sid, use_container_width=True):
                st.session_state.current_session_id = sid
                st.session_state.chat_history = sdata["messages"]
                st.rerun()

        with col2:
            if st.button("🗑️", key=f"del_{sid}"):
                sessions.pop(sid)
                save_sessions(sessions)
                st.rerun()

    if sessions:
        st.divider()
        if st.button("🗑️ Clear All Chats", use_container_width=True, type="secondary"):
            save_sessions({})
            st.session_state.current_session_id = None
            st.session_state.chat_history = []
            st.rerun()

#Main UI
st.title("🤖 CRAG AI Assistant")

if st.session_state.current_session_id is None:
    st.info("Create or select a chat to begin.")
else:
    # Display history
    for msg in st.session_state.chat_history:
        if msg["role"] == "system":
            continue

        avatar = "🧑" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # Input
    if prompt := st.chat_input("Ask something..."):

        # Show user msg
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        add_message(st.session_state.current_session_id, "user", prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        # Clean history for API (IMPORTANT FIX)
        history_for_api = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in st.session_state.chat_history[:-1]
            if msg.get("role") in ["user", "assistant"] and msg.get("content")
        ]

        #Assistant response
        with st.chat_message("assistant", avatar="🤖"):
            response_placeholder = st.empty()
            response_placeholder.markdown("🤔 Thinking...")

            full_response = ""
            sources = []

            try:
                with httpx.Client(timeout=None) as client:
                    with client.stream(
                        "POST",
                        f"{API_URL}/stream",
                        json={
                            "query": prompt,
                            "history": history_for_api,
                            "k": 5
                        },
                        headers={"Content-Type": "application/json"}
                    ) as response:

                        if response.status_code != 200:
                            st.error(response.text)
                        else:
                            for line in response.iter_lines():
                                if line:
                                    data = json.loads(line)

                                    if data["type"] == "metadata":
                                        sources = data["data"]["sources"]

                                    elif data["type"] == "content":
                                        full_response += data["data"]
                                        response_placeholder.markdown(full_response + "▌")

                                    elif data["type"] == "done":
                                        break

                                    elif data["type"] == "error":
                                        st.error(data["data"])
                                        break

                response_placeholder.markdown(full_response)

                #Save assistant msg
                add_message(
                    st.session_state.current_session_id,
                    "assistant",
                    full_response
                )
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": full_response
                })

                # Show sources
                if sources:
                    with st.expander("📚 Sources & Relevance"):
                        cols = st.columns(len(sources[:3])) # Show top 3 in columns if possible
                        for i, src in enumerate(sources):
                            with st.container():
                                st.markdown(f"""
                                <div class="source-card">
                                    <strong>📄 {src['source']}</strong><br>
                                    <small>Relevance Score: {round(src['relevance_score'], 3)}</small>
                                </div>
                                """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Connection Error: {e}")

# Footer
st.divider()