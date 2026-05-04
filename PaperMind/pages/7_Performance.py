"""
Page 7: RAG Evaluation — E10 (RAGAS Evaluation Metrics)
"""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from utils.prompting import get_llm
from utils.vector_store import load_vector_store, get_retriever
from utils.rag_chain import create_simple_rag_chain
from utils.evaluation import (
    evaluate_with_ragas, evaluate_with_llm_judge,
    get_sample_eval_data, get_metric_explanations
)

st.set_page_config(page_title="PaperMind — Performance", page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Outfit', sans-serif; }
.page-header {
    background: linear-gradient(135deg, #10B981 0%, #064E3B 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 800;
}
.metric-card {
    background: #1E293B;
    border-radius: 14px; padding: 1.5rem; text-align: center;
    border: 1px solid #334155;
}
.metric-score {
    font-size: 2.5rem; font-weight: 800;
}
.score-high { color: #34D399; }
.score-mid { color: #FBBF24; }
.score-low { color: #F87171; }
.metric-name { color: #94A3B8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.5px; }
.info-card {
    background: #1E293B;
    border-radius: 12px; padding: 1.2rem;
    border: 1px solid #334155; margin: 6px 0;
}
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stButton > button {
    background: #10B981 !important;
    color: white !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="page-header">📊 Performance</h1>', unsafe_allow_html=True)
st.markdown("Quantify the accuracy, relevance, and truthfulness of the AI's research assistance.")
st.markdown("---")

# ==================== METRIC EXPLANATIONS ====================
st.markdown("### 📖 Quality Metrics")

metrics = get_metric_explanations()
m_cols = st.columns(3)

for i, (name, info) in enumerate(metrics.items()):
    with m_cols[i % 3]:
        st.markdown(f"""
        <div class="info-card">
            <h4 style="color:#34D399; margin:0;">{info['icon']} {name}</h4>
            <p style="color:#94A3B8; font-size:0.85rem; margin:6px 0;">{info['description']}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ==================== EVALUATION SETUP ====================
st.markdown("### ⚙️ Benchmark Configuration")

vector_store = load_vector_store()
has_rag = vector_store is not None

if has_rag:
    st.success("📦 Knowledge base detected. Benchmarking against current documents.")
else:
    st.info("💡 No documents found. Running demonstration with synthetic data.")

# Evaluation data input
st.markdown("#### 📝 Truth Sets")
st.caption("Define the questions and the expected ground truth to measure AI precision.")

sample_data = get_sample_eval_data()
num_questions = st.number_input("Test Samples:", min_value=1, max_value=5, value=2)

questions = []
ground_truths = []

for i in range(num_questions):
    col1, col2 = st.columns(2)
    with col1:
        q = st.text_input(f"Question {i+1}:", value=sample_data["questions"][i] if i < len(sample_data["questions"]) else "", key=f"eval_q_{i}")
        questions.append(q)
    with col2:
        gt = st.text_input(f"Truth {i+1}:", value=sample_data["ground_truths"][i] if i < len(sample_data["ground_truths"]) else "", key=f"eval_gt_{i}")
        ground_truths.append(gt)

st.markdown("---")

# ==================== RUN EVALUATION ====================
eval_method = st.radio("Analytics Engine:", ["🤖 LLM-as-Judge (High Accuracy)", "📊 Matrix Scoring (Standard)"], horizontal=True)

if st.button("🚀 Execute Benchmark", key="run_eval", use_container_width=True):
    if not all(questions) or not all(ground_truths):
        st.error("❌ Please provide both questions and ground truths for benchmarking.")
        st.stop()

    llm = get_llm(temperature=0.1)
    answers = []
    contexts = []

    with st.spinner("🔍 Simulating RAG responses..."):
        if has_rag:
            retriever = get_retriever(vector_store, k=2)
            rag_chain = create_simple_rag_chain(llm, retriever)
            for q in questions:
                try:
                    answers.append(rag_chain.invoke(q))
                    docs = retriever.invoke(q)
                    contexts.append([doc.page_content for doc in docs])
                except Exception as e:
                    answers.append("Error during generation.")
                    contexts.append([])
        else:
            from utils.prompting import basic_qa
            for q in questions:
                answers.append(basic_qa(llm, q, "Mock content."))
                contexts.append(["Demonstration data."])

    # Score
    with st.spinner("📊 Calculating precision metrics..."):
        if "LLM" in eval_method:
            result = evaluate_with_llm_judge(llm, questions, answers, [" ".join(c) for c in contexts])
        else:
            result = evaluate_with_ragas(questions, answers, contexts, ground_truths, llm)
            if not result["success"]:
                result = evaluate_with_llm_judge(llm, questions, answers, [" ".join(c) for c in contexts])

    if result["success"]:
        st.markdown("### 📋 Final Scorecard")
        scores = result["scores"]
        score_cols = st.columns(len(scores) + 1)

        for i, (metric_name, score) in enumerate(scores.items()):
            s_class = "score-high" if score >= 0.7 else "score-mid" if score >= 0.5 else "score-low"
            with score_cols[i]:
                st.markdown(f"""<div class="metric-card"><div class="metric-score {s_class}">{score:.2f}</div><div class="metric-name">{metric_name.replace('_', ' ')}</div></div>""", unsafe_allow_html=True)

        with score_cols[-1]:
            overall = result.get("overall", 0)
            o_class = "score-high" if overall >= 0.7 else "score-mid" if overall >= 0.5 else "score-low"
            st.markdown(f"""<div class="metric-card" style="border-color: #34D399;"><div class="metric-score {o_class}">{overall:.2f}</div><div class="metric-name">Global Accuracy</div></div>""", unsafe_allow_html=True)

        st.markdown("---")
        with st.expander("👁️ Detailed Analysis Report"):
            for i, (q, a) in enumerate(zip(questions, answers)):
                st.markdown(f"**Sample {i+1}:** {q}")
                st.markdown(f"> {a}")
                st.markdown("---")
    else:
        st.error(f"Analysis failed: {result.get('error')}")
