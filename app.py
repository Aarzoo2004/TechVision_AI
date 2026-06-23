import streamlit as st
import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.rag_graph import build_graph

# ============================================================================
# PAGE CONFIGURATION & CUSTOM CSS
# ============================================================================

st.set_page_config(
    page_title="Techvision Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium chatbot UI
custom_css = """
<style>
    /* Color Palette */
    :root {
        --primary-blue: #1E40AF;
        --primary-blue-dark: #1E3A8A;
        --off-white: #FAFBFC;
        --light-gray: #F3F4F6;
        --border-gray: #E5E7EB;
        --text-dark: #1F2937;
        --text-muted: #9CA3AF;
    }

    /* Main Layout */
    .main {
        background: linear-gradient(135deg, #fafbfc 0%, #f3f4f6 100%);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        box-shadow: 2px 0 8px rgba(0, 0, 0, 0.04);
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        padding-top: 20px;
    }

    /* Header Styling */
    .main h1 {
        color: var(--text-dark);
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .main .stCaption {
        color: var(--text-muted);
        font-size: 14px;
        margin-bottom: 24px;
    }

    /* Subheader Styling */
    .main h2 {
        color: var(--text-dark);
        font-size: 18px;
        font-weight: 600;
        margin-top: 20px;
        margin-bottom: 16px;
    }

    /* Chat Message Styling */
    .stChatMessage {
        background: transparent;
        padding: 12px 0;
    }

    /* User Message Bubble */
    .stChatMessage[data-testid="chat-message"]:has([data-testid="chatAvatarIcon-user"]) {
        flex-direction: row-reverse;
    }

    .stChatMessage[data-testid="chat-message"]:has([data-testid="chatAvatarIcon-user"]) > div:last-child {
        background: var(--primary-blue);
        color: white;
        border-radius: 12px;
        border-bottom-right-radius: 4px;
        padding: 12px 16px;
        max-width: 70%;
        box-shadow: 0 2px 8px rgba(30, 64, 175, 0.15);
        margin-left: 12px;
    }

    /* Assistant Message Bubble */
    .stChatMessage[data-testid="chat-message"]:has([data-testid="chatAvatarIcon-assistant"]) > div:last-child {
        background: white;
        color: var(--text-dark);
        border: 1px solid var(--border-gray);
        border-radius: 12px;
        border-bottom-left-radius: 4px;
        padding: 12px 16px;
        max-width: 70%;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
        margin-right: 12px;
    }

    /* Chat Input Styling */
    .stChatInputContainer {
        background: white;
        border-top: 1px solid var(--border-gray);
        padding: 16px;
        border-radius: 0;
        box-shadow: 0 -2px 8px rgba(0, 0, 0, 0.04);
    }

    .stChatInputContainer input {
        border: 1px solid var(--border-gray);
        border-radius: 8px;
        padding: 12px 16px;
        font-size: 15px;
        background: white;
        color: var(--text-dark);
    }

    .stChatInputContainer input:focus {
        border-color: var(--primary-blue);
        box-shadow: 0 0 0 3px rgba(30, 64, 175, 0.1);
    }

    /* Button Styling */
    .stButton > button {
        background: var(--primary-blue);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 20px;
        font-weight: 500;
        font-size: 14px;
        transition: all 160ms ease-out;
        box-shadow: 0 2px 8px rgba(30, 64, 175, 0.1);
    }

    .stButton > button:hover {
        background: var(--primary-blue-dark);
        box-shadow: 0 4px 12px rgba(30, 64, 175, 0.2);
    }

    .stButton > button:active {
        transform: scale(0.97);
    }

    /* Info Box Styling */
    .stInfo {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 8px;
        padding: 12px 16px;
        color: var(--text-dark);
    }

    /* Metric Styling */
    .stMetric {
        background: white;
        border: 1px solid var(--border-gray);
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }

    .stMetric label {
        color: var(--text-muted);
        font-size: 12px;
        font-weight: 500;
    }

    .stMetric [data-testid="stMetricValue"] {
        color: var(--primary-blue);
        font-size: 24px;
        font-weight: 700;
    }

    /* Expander Styling */
    .streamlit-expanderHeader {
        background: white;
        border: 1px solid var(--border-gray);
        border-radius: 8px;
        padding: 12px 16px;
        color: var(--text-dark);
        font-weight: 500;
    }

    .streamlit-expanderHeader:hover {
        background: #F9FAFB;
    }

    /* Spinner Styling */
    .stSpinner {
        color: var(--primary-blue);
    }

    /* Code Block Styling */
    .stCodeBlock {
        background: #1F2937;
        border-radius: 8px;
        border: 1px solid var(--border-gray);
    }

    /* Divider Styling */
    .stDivider {
        border-color: var(--border-gray);
    }

    /* Text Styling */
    .stMarkdown p {
        color: var(--text-dark);
        line-height: 1.6;
        font-size: 15px;
    }

    /* Sidebar Title */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--text-dark);
        font-weight: 600;
    }

    /* Column Styling */
    [data-testid="stColumn"] {
        background: transparent;
    }

    /* Scrollbar Styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }

    ::-webkit-scrollbar-track {
        background: transparent;
    }

    ::-webkit-scrollbar-thumb {
        background: #D1D5DB;
        border-radius: 4px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #9CA3AF;
    }

    /* Responsive */
    @media (max-width: 768px) {
        .stChatMessage[data-testid="chat-message"]:has([data-testid="chatAvatarIcon-user"]) > div:last-child,
        .stChatMessage[data-testid="chat-message"]:has([data-testid="chatAvatarIcon-assistant"]) > div:last-child {
            max-width: 85%;
        }
    }
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "rag" not in st.session_state:
    with st.spinner("Loading knowledge base..."):
        st.session_state.rag = build_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "graph_state" not in st.session_state:
    st.session_state.graph_state = {
        "question": "",
        "context": [],
        "sources": [],
        "answer": "",
        "messages": [],
        "transparency": {}
    }

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def clean_answer(text: str) -> str:
    """Remove thinking tags and clean the answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()

# ============================================================================
# SIDEBAR - CONVERSATION HISTORY & TRANSPARENCY
# ============================================================================

with st.sidebar:
    st.markdown("### 📚 Techvision Assistant")
    
    # New Chat Button
    if st.button("➕ New Chat", use_container_width=True, key="new_chat_btn"):
        st.session_state.messages = []
        st.session_state.graph_state = {
            "question": "",
            "context": [],
            "sources": [],
            "answer": "",
            "messages": [],
            "transparency": {}
        }
        st.rerun()
    
    st.divider()
    
    # Conversation History
    st.markdown("### 💬 Chat History")
    if st.session_state.messages:
        for i, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                # Display user messages as clickable items
                preview = msg["content"][:50] + "..." if len(msg["content"]) > 50 else msg["content"]
                st.caption(f"👤 {preview}")
    else:
        st.caption("No conversations yet. Start chatting!")
    
    st.divider()
    
    # Transparency Panel
    st.markdown("### 🔍 Transparency Panel")
    
    if st.session_state.graph_state["transparency"]:
        transparency = st.session_state.graph_state["transparency"]
        
        # Sources
        st.markdown("**📄 Sources Used**")
        for source in transparency["sources"]:
            st.info(f"📖 {source}")
        
        # Token Usage
        st.markdown("**🔢 Token Usage**")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Prompt", transparency["prompt_tokens"])
        with col2:
            st.metric("Answer", transparency["answer_tokens"])
        
        st.metric("Total Tokens", transparency["total_tokens"])
        
        # Full Prompt
        with st.expander("📋 View Full Prompt"):
            st.code(transparency["prompt"], language="text")
    else:
        st.info("💡 Ask a question to see transparency details here.")

# ============================================================================
# MAIN CHAT AREA
# ============================================================================

st.markdown("### 💬 Chat")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input and processing
if prompt := st.chat_input("Ask about Techvision Consulting..."):
    
    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Process and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            
            # Update graph state with question
            st.session_state.graph_state["question"] = prompt
            
            # Invoke RAG pipeline
            result = st.session_state.rag.invoke(
                st.session_state.graph_state
            )
            
            # Update graph state with result
            st.session_state.graph_state = result
            
            # Clean and display answer
            clean = clean_answer(result["answer"])
            st.markdown(clean)
    
    # Add assistant message to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": clean
    })
    
    st.rerun()