"""
Page 3: Chat With Paper — E04 (RAG-Based Question Answering)
"""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from utils.prompting import get_llm
from utils.vector_store import load_vector_store, get_retriever
from utils.rag_chain import create_rag_chain, get_rag_response

st.set_page_config(page_title="PaperMind — Deep Chat", page_icon="💬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Outfit', sans-serif; }
.page-header {
    background: linear-gradient(135deg, #60A5FA 0%, #3B82F6 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 800;
}
.source-card {
    background: #1E293B;
    border-radius: 10px; padding: 0.8rem 1rem;
    border-left: 3px solid #60A5FA; margin: 4px 0;
    font-size: 0.85rem; color: #94A3B8;
}
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stButton > button {
    background: #3B82F6 !important;
    color: white !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="page-header">💬 Deep Chat</h1>', unsafe_allow_html=True)
st.markdown("Engage in a contextual conversation with your documents to extract precise information.")
st.markdown("---")

# Check if vector store exists
vector_store = load_vector_store()
if vector_store is None:
    st.warning("⚠️ Knowledge base is empty. Please upload a paper in the **File Center** first.")
    st.stop()

# Initialize
llm = get_llm()
retriever = get_retriever(vector_store, k=4)
rag_chain = create_rag_chain(llm, retriever)

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# Settings sidebar
with st.sidebar:
    st.markdown("### ⚙️ Chat Settings")
    show_sources = st.toggle("Show References", value=True)
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.chat_messages = []
        st.rerun()

# Display paper name
paper_name = st.session_state.get("paper_name", "Selected Paper")
st.markdown(f"📍 **Current Context:** `{paper_name}`")

# Display chat history
for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources and "sources" in msg:
            with st.expander("📚 Verification Sources"):
                for i, src in enumerate(msg["sources"]):
                    st.markdown(
                        f'<div class="source-card"><b>Segment {i+1}</b> '
                        f'(Page {src.get("page", "N/A")})<br>{src["content"][:300]}...</div>',
                        unsafe_allow_html=True
                    )

# Chat input
if prompt := st.chat_input("Ask anything about the paper..."):
    # Display user message
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Reviewing paper..."):
            try:
                response = get_rag_response(
                    rag_chain, prompt,
                    chat_history=st.session_state.chat_history
                )

                answer = response["answer"]
                st.markdown(answer)

                # Show sources
                sources = []
                if show_sources and response.get("source_documents"):
                    with st.expander("📚 Verification Sources"):
                        for i, doc in enumerate(response["source_documents"]):
                            src_info = {
                                "page": doc.metadata.get("page", "N/A"),
                                "content": doc.page_content
                            }
                            sources.append(src_info)
                            st.markdown(
                                f'<div class="source-card"><b>Segment {i+1}</b> '
                                f'(Page {src_info["page"]})<br>{doc.page_content[:300]}...</div>',
                                unsafe_allow_html=True
                            )

                # Update history
                st.session_state.chat_history.append((prompt, answer))
                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"❌ Error: {e}")

# Suggested questions
if not st.session_state.chat_messages:
    st.markdown("---")
    st.markdown("### 💡 Recommended Queries")
    suggestions = [
        "What is the theoretical framework used?",
        "Explain the methodology in simple terms.",
        "What are the main results and conclusions?",
        "Are there any conflicting arguments?",
    ]
    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        with cols[i % 2]:
            st.info(f"**Try:** {suggestion}")
