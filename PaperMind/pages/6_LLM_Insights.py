"""
Page 6: LoRA Demo — E09 (Fine-Tuning with LoRA)
"""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from utils.lora_demo import (
    get_lora_explanation, get_lora_config_dict, get_lora_config_code,
    try_load_lora, get_comparison_table
)

st.set_page_config(page_title="PaperMind — LoRA Demo", page_icon="🧬", layout="wide")

st.set_page_config(page_title="PaperMind — LLM Insights", page_icon="🧬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Outfit', sans-serif; }
.page-header {
    background: linear-gradient(135deg, #C084FC 0%, #9333EA 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 800;
}
.concept-card {
    background: #1E293B;
    border-radius: 14px; padding: 1.5rem;
    border: 1px solid #334155; margin: 8px 0;
}
.param-card {
    background: #1E293B;
    border-radius: 14px; padding: 1.5rem; text-align: center;
    border: 1px solid #334155;
}
.param-val {
    font-size: 1.8rem; font-weight: 800;
    color: #C084FC;
}
.param-lbl { color: #94A3B8; font-size: 0.8rem; text-transform: uppercase; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stButton > button {
    background: #9333EA !important;
    color: white !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="page-header">🧬 LLM Insights</h1>', unsafe_allow_html=True)
st.markdown("Explore the underlying architecture of modern Large Language Models and efficient adaptation techniques.")
st.markdown("---")

# ==================== CONCEPT EXPLANATION ====================
info = get_lora_explanation()

st.markdown(f"### 🧠 Advanced Model Adaptation")
st.markdown(f"""
<div class="concept-card">
<p style="color:#E2E8F0; font-size:1rem;">{info['overview']}</p>
</div>
""", unsafe_allow_html=True)

# How it works
with st.expander("⚙️ Technical Mechanics"):
    for step in info["how_it_works"]:
        st.markdown(step)
    st.markdown(f"> **Analogy:** {info['analogy']}")

st.markdown("---")

# ==================== KEY PARAMETERS ====================
st.markdown("### 🎛️ Optimization Parameters")

config = get_lora_config_dict()
param_cols = st.columns(4)

param_display = [
    ("r (Rank)", str(config["r"]), "Low-rank bottleneck size"),
    ("Alpha", str(config["lora_alpha"]), "Weight scaling factor"),
    ("Target", ", ".join(config["target_modules"]), "Modified layers"),
    ("Dropout", str(config["lora_dropout"]), "Stability control"),
]

for col, (name, val, desc) in zip(param_cols, param_display):
    with col:
        st.markdown(f"""
        <div class="param-card">
            <div class="param-val">{val}</div>
            <div style="color:#E2E8F0; font-weight:600; margin:4px 0;">{name}</div>
            <div class="param-lbl">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ==================== COMPARISON TABLE ====================
st.markdown("### 📊 Efficiency Comparison")
comparison = get_comparison_table()
import pandas as pd
df = pd.DataFrame(comparison)
st.dataframe(df, use_container_width=True, hide_index=True)

st.markdown("---")

# ==================== LIVE DEMO ====================
st.markdown("### 🔬 Live Architecture Profile")
st.markdown("Visualize the parameter reduction achieved by modern efficient fine-tuning.")

if st.button("🚀 Profile Model Architecture", key="run_lora", use_container_width=True):
    with st.spinner("🔄 Profiling TinyLlama-1.1B..."):
        result = try_load_lora()

    if result["success"]:
        st.success("✅ Architecture profiled successfully.")

        p_cols = st.columns(4)
        with p_cols[0]:
            st.markdown(f"""<div class="param-card"><div class="param-val">{result['total_params']:,}</div><div class="param-lbl">Base Params</div></div>""", unsafe_allow_html=True)
        with p_cols[1]:
            st.markdown(f"""<div class="param-card"><div class="param-val">{result['trainable_params']:,}</div><div class="param-lbl">Trainable (Delta)</div></div>""", unsafe_allow_html=True)
        with p_cols[2]:
            st.markdown(f"""<div class="param-card"><div class="param-val">{result['trainable_percentage']}%</div><div class="param-lbl">Trainable Ratio</div></div>""", unsafe_allow_html=True)
        with p_cols[3]:
            st.markdown(f"""<div class="param-card"><div class="param-val">{result['reduction_factor']}x</div><div class="param-lbl">Efficiency Gain</div></div>""", unsafe_allow_html=True)

        st.markdown("#### 📈 Resource Distribution")
        st.progress(result["trainable_percentage"] / 100, text=f"Only {result['trainable_percentage']}% of the model needs training.")
    else:
        st.warning(f"⚠️ Live profiling requires high RAM. Displaying simulated blueprint instead.")
        st.info("The concept cards above represent the architecture accurately.")
