"""
Page 2: Upload Paper — E03 (PDF Ingestion & Text Chunking)
"""

import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

from utils.ingestion import load_pdf, chunk_documents, get_full_text, get_chunk_stats, preview_chunks
from utils.vector_store import create_vector_store, get_store_info, clear_vector_store

st.set_page_config(page_title="PaperMind — File Center", page_icon="📂", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Outfit', sans-serif; }
.page-header {
    background: linear-gradient(135deg, #F9A8D4 0%, #D946EF 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 800;
}
.metric-box {
    background: #1E293B;
    border-radius: 14px; padding: 1.2rem; text-align: center;
    border: 1px solid #334155;
}
.metric-val {
    font-size: 2rem; font-weight: 800;
    color: #F9A8D4;
}
.metric-lbl { color: #94A3B8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.5px; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
.stButton > button {
    background: #D946EF !important;
    color: white !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="page-header">📂 File Center</h1>', unsafe_allow_html=True)
st.markdown("Upload your research papers to prepare them for AI-powered analysis.")
st.markdown("---")

# ==================== CURRENT STORE STATUS ====================
store_info = get_store_info()
if store_info["status"] == "loaded":
    col_status, col_clear = st.columns([4, 1])
    with col_status:
        st.success(f"📦 Active Database: **{store_info['document_count']} segments** ready for analysis.")
    with col_clear:
        if st.button("🗑️ Reset DB", key="clear_vs", use_container_width=True):
            clear_vector_store()
            st.rerun()

# ==================== FILE UPLOAD ====================
uploaded_file = st.file_uploader(
    "📎 Select Research Paper (PDF)",
    type=["pdf"],
    help="Upload any research paper in PDF format"
)

if uploaded_file is None:
    st.info("👆 Please upload a PDF file to begin the ingestion process.")
    st.stop()

# ==================== DATA PROCESSING (CACHED) ====================
@st.cache_data(show_spinner=False)
def get_pdf_docs(file_content, filename):
    # We pass file_content as bytes to make it hashable for cache
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_content)
        tmp_path = tmp.name
    try:
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(tmp_path)
        return loader.load()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@st.cache_data(show_spinner=False)
def get_chunked_docs(docs, size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_documents(docs)

# ==================== PROCESS PDF ====================
if uploaded_file:
    file_bytes = uploaded_file.read()
    with st.spinner("📖 Extracting text..."):
        documents = get_pdf_docs(file_bytes, uploaded_file.name)

    full_text = get_full_text(documents)
    st.session_state["paper_text"] = full_text
    st.session_state["paper_name"] = uploaded_file.name

    # Document Info
    st.markdown("### 📋 Extraction Summary")
    info_cols = st.columns(3)
    with info_cols[0]:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{len(documents)}</div><div class="metric-lbl">Total Pages</div></div>""", unsafe_allow_html=True)
    with info_cols[1]:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{len(full_text):,}</div><div class="metric-lbl">Characters</div></div>""", unsafe_allow_html=True)
    with info_cols[2]:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{len(full_text.split()):,}</div><div class="metric-lbl">Word Count</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ==================== CHUNKING CONFIGURATION ====================
    st.markdown("### ✂️ Optimization Settings")
    st.caption("Control how the document is segmented for the AI's internal search.")

    config_col1, config_col2 = st.columns(2)
    with config_col1:
        chunk_size = st.slider("Segment Size", 200, 2000, 1000, 50, key="c_size")
    with config_col2:
        chunk_overlap = st.slider("Context Overlap", 0, 500, 200, 25, key="c_ovr")

    # Perform chunking (Cached)
    chunks = get_chunked_docs(documents, chunk_size, chunk_overlap)
    stats = get_chunk_stats(chunks)

    st.markdown("### 📊 Segmentation Stats")
    stat_cols = st.columns(4)
    with stat_cols[0]:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{stats['total_chunks']}</div><div class="metric-lbl">Segments</div></div>""", unsafe_allow_html=True)
    with stat_cols[1]:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{stats['avg_chunk_size']}</div><div class="metric-lbl">Avg Size</div></div>""", unsafe_allow_html=True)
    with stat_cols[2]:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{stats['min_chunk_size']}</div><div class="metric-lbl">Min Size</div></div>""", unsafe_allow_html=True)
    with stat_cols[3]:
        st.markdown(f"""<div class="metric-box"><div class="metric-val">{stats['max_chunk_size']}</div><div class="metric-lbl">Max Size</div></div>""", unsafe_allow_html=True)

    # Preview chunks
    with st.expander("👁️ Preview Extracted Segments"):
        previews = preview_chunks(chunks, n=5)
        for preview in previews:
            st.markdown(f"**Segment {preview['index']} (Page {preview['metadata'].get('page', 'N/A')}):**")
            st.text(preview["preview"])
            st.markdown("---")

    # ==================== STORE TO VECTOR DB ====================
    st.markdown("---")
    st.markdown("### 💾 Finalize Database")
    st.write("Convert the extracted segments into a searchable knowledge base.")

    if st.button("🚀 Index Documents", key="store_btn", use_container_width=True):
        with st.spinner("💾 Building index..."):
            try:
                vector_store = create_vector_store(chunks)
                st.session_state["vector_store_ready"] = True
                st.success(f"✅ Successfully indexed **{len(chunks)} segments**!")
                st.balloons()
            except Exception as e:
                st.error(f"❌ Indexing failed: {e}")

    if st.session_state.get("vector_store_ready"):
        if st.button("📖 Start Reading: Go to Virtual Tutor", use_container_width=True):
            st.switch_page("pages/2_Virtual_Tutor.py")
else:
    st.info("👆 Please upload a PDF file to begin the ingestion process.")
