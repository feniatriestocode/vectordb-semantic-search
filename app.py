import os
import time
from pathlib import Path
import torch
import streamlit as st
from PIL import Image
from src.db import get_connection
from src.embedder import BiomedClipEmbedder

# Prevent PyTorch from hogging all CPU cores and freezing the OS
torch.set_num_threads(2)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

st.set_page_config(layout="wide", page_title="Radiology Vector Search")

# Flat colors: Black, Grey, White, Teal Blue, Neon Green
st.markdown("""
    <style>
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] {
        background-color: #141414;
        border-right: 1px solid #008080;
    }
    h1, h2, h3, h4, p, label, .stMarkdown {
        color: #FFFFFF !important;
    }
    .status_box {
        background-color: #141414;
        border: 1px solid #008080;
        padding: 14px;
        margin-bottom: 20px;
    }
    .neon_value {
        color: #39FF14;
        font-family: monospace;
        font-weight: bold;
    }
    .teal_label {
        color: #00CED1;
        font-weight: bold;
    }
    .result_card {
        background-color: #141414;
        border: 1px solid #333333;
        padding: 12px;
        margin-top: 8px;
    }
    .stButton > button {
        background-color: #008080;
        color: #FFFFFF;
        border: 1px solid #39FF14;
        border-radius: 0px;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #000000;
        color: #39FF14;
        border: 1px solid #39FF14;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading BiomedCLIP model into memory...")
def get_model():
    return BiomedClipEmbedder()

embedder = get_model()
ROOT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = ROOT_DIR / "data" / "archive" / "Training"

st.title("Biomedical Image Retrieval System")
st.write("Multimodal Vector Similarity Search with PostgreSQL and pgvector")

# Sidebar Configuration
st.sidebar.header("Database Index Settings")
selected_method = st.sidebar.selectbox(
    "Select Access Method",
    ["HNSW Index", "IVFFlat Index", "Sequential Scan"]
)

param_info = "Default"
if selected_method == "HNSW Index":
    ef_val = st.sidebar.slider("Parameter ef_search", 10, 200, 40)
    param_info = f"ef_search = {ef_val}"
elif selected_method == "IVFFlat Index":
    probes_val = st.sidebar.slider("Parameter probes", 1, 50, 10)
    param_info = f"probes = {probes_val}"

# Main Search Controls
input_mode = st.radio("Select Input Modality", ["Text Query", "Image Upload"], horizontal=True)

query_vec = None
left_col, right_col = st.columns([1, 2])

with left_col:
    st.subheader("Query Input")
    if input_mode == "Text Query":
        user_text = st.text_input("Enter medical description", "brain MRI showing glioma tumor")
        if st.button("Run Search"):
            query_vec = embedder.embed_text(user_text)
    else:
        uploaded_file = st.file_uploader("Upload scan file", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            input_img = Image.open(uploaded_file).convert("RGB")
            st.image(input_img, caption="Uploaded Scan", use_container_width=True)
            if st.button("Run Search"):
                temp_file = ROOT_DIR / "temp_query_scan.jpg"
                input_img.save(temp_file)
                query_vec = embedder.embed_image(str(temp_file))
                if temp_file.exists():
                    temp_file.unlink()

if query_vec is not None:
    conn = get_connection()
    cursor = conn.cursor()

    if selected_method == "Sequential Scan":
        cursor.execute("SET enable_indexscan = off")
        cursor.execute("SET enable_bitmapscan = off")
    else:
        cursor.execute("SET enable_indexscan = on")
        cursor.execute("SET enable_bitmapscan = on")
        if selected_method == "HNSW Index":
            cursor.execute(f"SET hnsw.ef_search = {ef_val}")
        elif selected_method == "IVFFlat Index":
            cursor.execute(f"SET ivfflat.probes = {probes_val}")

    cursor.execute(
        "EXPLAIN SELECT id FROM image_items ORDER BY embedding <=> %s::vector ASC LIMIT 3",
        (query_vec,)
    )
    plan_rows = cursor.fetchall()
    plan_line = plan_rows[0][0].replace("-", " ") if plan_rows else "Unknown Plan"

    t_start = time.time()
    cursor.execute(
        "SELECT image_name, category, (embedding <=> %s::vector) AS distance FROM image_items ORDER BY distance ASC LIMIT 3",
        (query_vec,)
    )
    records = cursor.fetchall()
    latency_ms = (time.time() - t_start) * 1000.0

    cursor.close()
    conn.close()

    with right_col:
        st.subheader("Retrieval Output")
        st.markdown(f"""
            <div class="status_box">
                <div><span class="teal_label">Configured Access Method:</span> <span class="neon_value">{selected_method} ({param_info})</span></div>
                <div><span class="teal_label">Database Execution Plan:</span> <span class="neon_value">{plan_line}</span></div>
                <div><span class="teal_label">Query Execution Time:</span> <span class="neon_value">{latency_ms:.2f} ms</span></div>
            </div>
        """, unsafe_allow_html=True)

        result_cols = st.columns(3)
        for idx, (img_name, label, dist) in enumerate(records):
            # Direct O(1) path lookup without rglob scanning
            direct_path = TRAIN_DIR / label / img_name
            with result_cols[idx]:
                if direct_path.exists():
                    st.image(Image.open(direct_path), use_container_width=True)
                st.markdown(f"""
                    <div class="result_card">
                        <div><span class="teal_label">Rank:</span> <span class="neon_value">#{idx + 1}</span></div>
                        <div><span class="teal_label">Label:</span> <span class="neon_value">{label}</span></div>
                        <div><span class="teal_label">Distance:</span> <span class="neon_value">{dist:.4f}</span></div>
                        <div><span class="teal_label">File:</span> {img_name}</div>
                    </div>
                """, unsafe_allow_html=True)