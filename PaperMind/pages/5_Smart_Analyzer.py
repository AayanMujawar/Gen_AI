"""
Page 5: Smart Workflow — E07 (LangChain) + E08 (LangGraph)
"""

import streamlit as st
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from utils.prompting import get_llm
from utils.vector_store import load_vector_store, get_retriever
from utils.graph_workflow import create_paper_workflow, run_workflow, get_workflow_diagram

st.set_page_config(page_title="PaperMind — Smart Analyzer", page_icon="⚡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Outfit', sans-serif; }
.page-header {
    background: linear-gradient(135deg, #F87171 0%, #EF4444 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 800;
}
.step-log {
    background: #1E293B;
    border-radius: 10px; padding: 0.8rem 1.2rem;
    border-left: 3px solid #EF4444; margin: 6px 0;
    font-size: 0.9rem; color: #E2E8F0;
}
.quality-card {
    background: #1E293B;
    border-radius: 16px; padding: 1.5rem; text-align: center;
    border: 2px solid;
}
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stButton > button {
    background: #EF4444 !important;
    color: white !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="page-header">⚡ Smart Analyzer</h1>', unsafe_allow_html=True)
st.markdown("A multi-agent autonomous workflow that handles classification, retrieval, and quality-assured generation.")
st.markdown("---")

# ==================== ARCHITECTURE ====================
with st.expander("🛠️ How the Multi-Agent System Works"):
    mermaid_code = get_workflow_diagram()
    st.markdown(f"```mermaid\n{mermaid_code}\n```")
    st.info("The system uses a state-machine logic to ensure every answer is quality-checked. If the AI feels the answer is incomplete, it automatically loops back to refine it.")

# ==================== RUN WORKFLOW ====================
st.markdown("### 🔍 Initiate Deep Analysis")

paper_text = st.session_state.get("paper_text", "")
retriever = None
vector_store = load_vector_store()
if vector_store:
    retriever = get_retriever(vector_store, k=4)

if not paper_text and not retriever:
    st.warning("⚠️ For best results, please upload and index a paper in the **File Center** first.")

query = st.text_input(
    "🔎 Target Query:",
    placeholder="e.g. Extract the core innovation and compare it with the current industry standards.",
    key="workflow_query"
)

if st.button("🚀 Start Analysis Engine", key="run_workflow", use_container_width=True) and query:
    llm = get_llm(temperature=0.2)
    workflow = create_paper_workflow(llm, retriever)

    st.markdown("---")
    trace_col, result_col = st.columns([1, 2])

    with trace_col:
        st.markdown("### 📋 Process Trace")
        progress_bar = st.progress(0, text="Initializing...")
        step_container = st.container()

    with result_col:
        st.markdown("### 📄 Insights Generated")
        result_placeholder = st.empty()
        result_placeholder.info("Processing agents... please wait.")

    # Execution
    result = run_workflow(workflow, query, paper_text)

    # Display steps
    steps = result.get("steps_log", [])
    for i, step in enumerate(steps):
        progress_bar.progress((i + 1) / max(len(steps), 1), text=f"Agent Step {i+1}")
        with step_container:
            st.markdown(f'<div class="step-log">{step}</div>', unsafe_allow_html=True)
        time.sleep(0.4)

    # Final Result
    progress_bar.progress(1.0, text="✅ Logic Finalized")
    
    with result_col:
        result_placeholder.empty()
        
        # Quality score visualization
        quality = result.get("quality_score", 0)
        q_color = "#34D399" if quality >= 7 else "#FBBF24" if quality >= 5 else "#F87171"
        
        st.markdown(f"""
        <div class="quality-card" style="border-color: {q_color}; color: {q_color};">
            <div style="font-size: 2rem; font-weight: 800;">{quality}/10</div>
            <div style="font-size: 0.8rem; text-transform: uppercase; color: #94A3B8;">Confidence Score</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"**Classification:** `{result.get('query_type', 'General')}`")
        st.markdown(result.get("final_output", "No response generated."))
