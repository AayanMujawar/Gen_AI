"""
Page 4: Research Agent — E05 (Tool-Using Agent) + E06 (ReAct Loop)
"""

import streamlit as st
import os
import sys
import io
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from utils.prompting import get_llm
from utils.agent_tools import get_all_tools, get_tool_descriptions
from utils.react_agent import create_react_agent_executor, run_react_agent

st.set_page_config(page_title="PaperMind — Web Research", page_icon="🕵️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Outfit', sans-serif; }
.page-header {
    background: linear-gradient(135deg, #34D399 0%, #10B981 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 800;
}
.tool-card {
    background: #1E293B;
    border-radius: 12px; padding: 1rem 1.2rem;
    border: 1px solid #334155; margin: 6px 0;
}
.step-card {
    background: #1E293B;
    border-radius: 10px; padding: 1rem;
    border-left: 4px solid; margin: 12px 0;
}
.thought { border-left-color: #FBBF24; }
.action { border-left-color: #34D399; }
.observation { border-left-color: #60A5FA; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stButton > button {
    background: #10B981 !important;
    color: white !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="page-header">🕵️ Web Research</h1>', unsafe_allow_html=True)
st.markdown("Launch autonomous agents to gather external intelligence and validate information beyond the document.")
st.markdown("---")

# ==================== TOOL DESCRIPTIONS ====================
st.markdown("### 🧰 Agent Capabilities")

tool_info = [
    ("🔍 Global Search", "Scans the web for the latest research, related papers, and real-world applications.", "#34D399"),
    ("📖 Academic Wiki", "Extracts foundational knowledge and technical definitions from Wikipedia.", "#FBBF24"),
    ("🧮 Computation", "Handles complex mathematical derivations and statistical unit conversions.", "#60A5FA"),
]

tool_cols = st.columns(3)
for col, (name, desc, color) in zip(tool_cols, tool_info):
    with col:
        st.markdown(f"""
        <div class="tool-card">
            <h4 style="color:{color}; margin:0;">{name}</h4>
            <p style="color:#94A3B8; font-size:0.85rem; margin:4px 0 0 0;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ==================== AGENT QUERY ====================
st.markdown("### 🤖 Command the Agent")
st.markdown("The agent will think, act, and observe in real-time to fulfill your request.")

# Initialize LLM and agent
llm = get_llm(temperature=0.1)
tools = get_all_tools()

# Query input
query = st.text_area(
    "🔎 Search Query:",
    placeholder="e.g. Find the latest 2024 breakthroughs in RAG optimization and compare them to the paper's approach.",
    height=100,
    key="agent_query"
)

if st.button("🚀 Execute Research", key="run_agent", use_container_width=True) and query:
    executor = create_react_agent_executor(llm, tools)

    st.markdown("---")
    st.markdown("### 🧠 Live Reasoning Trace")
    
    with st.spinner("🕵️ Agent is analyzing..."):
        result = run_react_agent(executor, query)

    if result["success"]:
        # Display reasoning steps
        for step in result["steps"]:
            st.markdown(f"""
            <div class="step-card thought">
                <b>💭 Reasoning</b><br>
                <p style="color:#CBD5E1; margin:0;">{step['thought'] if step['thought'] else 'Formulating next step...'}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="step-card action">
                <b>⚡ Using Tool: {step['action']}</b><br>
                <p style="color:#CBD5E1; margin:0;">Input Reference: {step['action_input']}</p>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("👁️ View Raw Data"):
                st.markdown(f"""
                <div style="background:#0F172A; padding:10px; border-radius:8px; font-size:0.85rem;">
                {step['observation']}
                </div>
                """, unsafe_allow_html=True)

        # Final answer
        st.markdown("### ✅ Research Findings")
        st.success(result["output"])
    else:
        st.error(f"⚠️ Research Interrupted: {result['output']}")
