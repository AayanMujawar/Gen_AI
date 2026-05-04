"""
Page 1: Prompting Lab — E01 (Basic Prompting) + E02 (Advanced Prompting)
"""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from utils.prompting import (
    get_llm, basic_summarize, basic_qa, basic_tldr,
    chain_of_thought_prerequisites, chain_of_thought_analyze,
    few_shot_jargon_buster, few_shot_difficulty_rater, few_shot_flashcard_generator
)

st.set_page_config(page_title="PaperMind — Virtual Tutor", page_icon="📝", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Outfit', sans-serif; }
.page-header {
    background: linear-gradient(135deg, #A5B4FC 0%, #818CF8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 800;
}
.result-box {
    background: #1E293B;
    border-radius: 12px; padding: 1.5rem;
    border: 1px solid #334155; margin-top: 1rem;
}
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stButton > button {
    background: #6366F1 !important;
    color: white !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="page-header">🤖 Virtual Tutor</h1>', unsafe_allow_html=True)
st.markdown("Leverage advanced AI to break down dense text into understandable insights.")
st.markdown("---")

# Check for paper text in session state
paper_text = st.session_state.get("paper_text", "")

# Text input
input_text = st.text_area(
    "📄 Research Paper Text:",
    value=paper_text[:3000] if paper_text else "",
    height=200,
    placeholder="Paste a section of your research paper here or upload a file first..."
)

if not input_text:
    st.info("👆 Provide some text or upload a paper in the File Center to begin.")
    st.stop()

# Initialize LLM
try:
    llm = get_llm()
except Exception as e:
    st.error(f"❌ Error initializing LLM: {e}. Check your GROQ_API_KEY in .env")
    st.stop()

# ==================== TABS ====================
tab1, tab2 = st.tabs(["⚡ Quick Insights", "🧠 Deep Reasoning"])

# ==================== QUICK INSIGHTS ====================
with tab1:
    st.markdown("### Rapid Comprehension Tools")
    
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📋 Professional Summary", key="basic_summarize", use_container_width=True):
            with st.spinner("Analyzing..."):
                result = basic_summarize(llm, input_text)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)

    with col2:
        if st.button("🧒 Student-Friendly (ELI5)", key="basic_tldr", use_container_width=True):
            with st.spinner("Simplifying..."):
                result = basic_tldr(llm, input_text)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)

    with col3:
        question = st.text_input("❓ Specific Question:", placeholder="e.g. What is the main problem?", key="basic_q")
        if st.button("Query Text", key="basic_qa_btn", use_container_width=True) and question:
            with st.spinner("Finding answer..."):
                result = basic_qa(llm, question, input_text)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)

# ==================== DEEP REASONING ====================
with tab2:
    st.markdown("### Advanced Analytical Tools")

    st.markdown("#### 🔗 Chain-of-Thought Analysis")
    st.caption("Detailed step-by-step reasoning for complex academic concepts.")

    cot_col1, cot_col2 = st.columns(2)

    with cot_col1:
        if st.button("📚 Prerequisites Finder", key="cot_prereq", use_container_width=True):
            with st.spinner("Mapping knowledge graph..."):
                result = chain_of_thought_prerequisites(llm, input_text)
            st.markdown(f'<div class="result-box"><b>Needed Knowledge:</b><br>{result}</div>', unsafe_allow_html=True)

    with cot_col2:
        cot_question = st.text_input(
            "❓ Deep Analytical Query:",
            placeholder="e.g. Validate the methodology choice.",
            key="cot_q"
        )
        if st.button("Perform Deep Analysis", key="cot_analyze_btn", use_container_width=True) and cot_question:
            with st.spinner("Reasoning..."):
                result = chain_of_thought_analyze(llm, input_text, cot_question)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📸 Contextual Learning")
    
    fs_col1, fs_col2, fs_col3 = st.columns(3)

    with fs_col1:
        if st.button("🔤 Technical Jargon Buster", key="fs_jargon", use_container_width=True):
            with st.spinner("Decoding terms..."):
                result = few_shot_jargon_buster(llm, input_text)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)

    with fs_col2:
        if st.button("📊 Difficulty Assessment", key="fs_difficulty", use_container_width=True):
            with st.spinner("Rating..."):
                result = few_shot_difficulty_rater(llm, input_text)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)

    with fs_col3:
        if st.button("🎴 Flashcard Generator", key="fs_flashcards", use_container_width=True):
            with st.spinner("Creating study materials..."):
                result = few_shot_flashcard_generator(llm, input_text)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)
