import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="PaperMind — AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CLEAN MODERN CSS ====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

.stApp {
    font-family: 'Outfit', sans-serif;
    background: #0F1117;
}

.main-header {
    background: linear-gradient(135deg, #A5B4FC 0%, #818CF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3.5rem;
    font-weight: 800;
    text-align: center;
    margin-bottom: 0.5rem;
}

.sub-header {
    text-align: center;
    color: #94A3B8;
    font-size: 1.25rem;
    margin-bottom: 3rem;
}

.feature-card {
    background: #1E293B;
    border-radius: 20px;
    padding: 2rem;
    border: 1px solid #334155;
    transition: all 0.3s ease;
    height: 100%;
}

.feature-card:hover {
    border-color: #6366F1;
    transform: translateY(-5px);
}

.hero-section {
    padding: 4rem 1rem;
    background: radial-gradient(circle at top center, rgba(99, 102, 241, 0.15) 0%, transparent 70%);
}

.stButton > button {
    background: #6366F1 !important;
    color: white !important;
    border-radius: 12px !important;
    border: none !important;
    padding: 0.75rem 2.5rem !important;
    font-weight: 600 !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("<h2 style='text-align: center;'>📚 PaperMind</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    if os.getenv("GROQ_API_KEY") and os.getenv("GROQ_API_KEY") != "your_groq_api_key_here":
        st.success("✨ AI Engine Ready", icon="✅")
    else:
        st.warning("🔑 API Key Required", icon="⚠️")

    st.markdown("---")
    st.markdown("### 🗺️ Study Path")
    st.page_link("pages/1_File_Center.py", label="File Center", icon="📂")
    st.page_link("pages/2_Virtual_Tutor.py", label="Virtual Tutor", icon="🤖")
    st.page_link("pages/3_Deep_Chat.py", label="Deep Chat", icon="💬")
    st.page_link("pages/4_Web_Research.py", label="Web Research", icon="🕵️")
    st.page_link("pages/5_Smart_Analyzer.py", label="Smart Analyzer", icon="⚡")
    st.page_link("pages/6_LLM_Insights.py", label="LLM Insights", icon="🧬")
    st.page_link("pages/7_Performance.py", label="Performance", icon="📊")

# ==================== MAIN CONTENT ====================
st.markdown('<div class="hero-section">', unsafe_allow_html=True)
st.markdown('<h1 class="main-header">Simplify Your Research</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">A premium AI assistant designed to help engineering students decode academic complexity.</p>', unsafe_allow_html=True)

if st.button("🚀 Start Your Research Session", use_container_width=True):
    st.switch_page("pages/1_File_Center.py")

st.markdown('</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3>📄 Instant Decoding</h3>
        <p>Convert dense technical PDFs into structured, understandable insights with zero-shot and few-shot prompting techniques.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3>🧠 Agentic Search</h3>
        <p>Deploy autonomous research agents that use Web Search and Wikipedia to validate findings and explore background material.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h3>📊 Smart Analysis</h3>
        <p>Utilize multi-agent LangGraph workflows that classify, retrieve, and quality-check information automatically.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

st.markdown("### 🚀 Quick Start Guide")
st.write("1. 📤 **Initialize**: Upload your paper in the **File Center** to build your local knowledge base.")
st.write("2. 💡 **Understand**: Visit the **Virtual Tutor** to get a TL;DR or break down complex technical jargon.")
st.write("3. 💬 **Interact**: Use **Deep Chat** or **Smart Analyzer** for a rigorous, cross-referenced study session.")

if not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "your_groq_api_key_here":
    st.error("🚨 **Configuration Missing**: Please add your `GROQ_API_KEY` to the `.env` file. Get one for free at [console.groq.com](https://console.groq.com)")
else:
    st.info("💡 **Pro Tip**: Use the **Smart Analyzer** for the most comprehensive breakdown—it uses multiple AI agents to ensure perfection.")
