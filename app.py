import os
import time

import streamlit as st
import torch
from PIL import Image

from src.config import DATASETS, get_config
from src.datasets import resolve_image_path
from src.db import get_connection
from src.embedder import ClipEmbedder
from src.search import image_names, knn_query, METRICS

# Prevent PyTorch from hogging all CPU cores and freezing the OS
torch.set_num_threads(2)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

st.set_page_config(layout="wide", page_title="Vector Search")

# Flat colors: Black, Grey, White, Teal Blue, Neon Green
st.markdown("""
    <style>
    .stApp { background-color: #000000; color: #FFFFFF; }
    section[data-testid="stSidebar"] { background-color: #141414; border-right: 1px solid #008080; }
    h1, h2, h3, h4, p, label, .stMarkdown { color: #FFFFFF !important; }
    .status_box { background-color: #141414; border: 1px solid #008080; padding: 14px; margin-bottom: 20px; }
    .neon_value { color: #39FF14; font-family: monospace; font-weight: bold; }
    .teal_label { color: #00CED1; font-weight: bold; }
    .result_card { background-color: #141414; border: 1px solid #333333; padding: 12px; margin-top: 8px; }
    .stButton > button { background-color: #008080; color: #FFFFFF; border: 1px solid #39FF14; border-radius: 0px; font-weight: bold; }
    .stButton > button:hover { background-color: #000000; color: #39FF14; border: 1px solid #39FF14; }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the embedding model into memory...")
def get_model(dataset_name: str):
    return ClipEmbedder(get_config(dataset_name))


# ---- Sidebar: dataset and index settings
names = list(DATASETS)
default_name = get_config().name                    # $DATASET, or 'mri'
dataset_name = st.sidebar.selectbox("Dataset", names, index=names.index(default_name))
cfg = get_config(dataset_name)
embedder = get_model(dataset_name)

st.title(cfg.title)
st.write("Multimodal Vector Similarity Search with PostgreSQL and pgvector")

st.sidebar.header("Database Index Settings")
selected_method = st.sidebar.selectbox("Select Access Method", ["HNSW Index", "IVFFlat Index", "Sequential Scan"])
metric = st.sidebar.selectbox("Distance metric", list(METRICS), help="An index only serves the metric it was built for (cosine by default).")
top_k = st.sidebar.slider("Results", 3, 12, 3, step=3)

param_info = "Default"
if selected_method == "HNSW Index":
    ef_val = st.sidebar.slider("Parameter ef_search", 10, 200, 40)
    param_info = f"ef_search = {ef_val}"
elif selected_method == "IVFFlat Index":
    probes_val = st.sidebar.slider("Parameter probes", 1, 50, 10)
    param_info = f"probes = {probes_val}"

# Hybrid search: vector similarity + a structured filter on the label columns
filters = {}
with st.sidebar.expander("Filter by label (hybrid search)"):
    for lab in cfg.labels:
        if lab.kind == "flag":
            choice = st.selectbox(lab.column, ["any", "yes", "no"], key=f"{dataset_name}_{lab.column}")
            filters[lab.column] = None if choice == "any" else choice == "yes"
        else:
            conn_f = get_connection()
            cur_f = conn_f.cursor()
            cur_f.execute("SELECT to_regclass(%s)", (cfg.table,))
            values = []
            if cur_f.fetchone()[0]:
                cur_f.execute(f"SELECT DISTINCT {lab.column} FROM {cfg.table} ORDER BY 1")
                values = [r[0] for r in cur_f.fetchall()]
            conn_f.close()
            choice = st.selectbox(lab.column, ["any", *values], key=f"{dataset_name}_{lab.column}")
            filters[lab.column] = None if choice == "any" else choice

# ---- Make sure the dataset has been ingested
conn = get_connection()
cursor = conn.cursor()
cursor.execute("SELECT to_regclass(%s)", (cfg.table,))
n_rows = 0
if cursor.fetchone()[0]:
    cursor.execute(f"SELECT count(*) FROM {cfg.table}")
    n_rows = cursor.fetchone()[0]
if n_rows == 0:
    st.error(f"Table '{cfg.table}' is empty or missing. Load the data first: "
             f"`python -m src.ingest --dataset {cfg.name}`")
    st.stop()
st.sidebar.caption(f"{n_rows:,} images indexed in `{cfg.table}`")

# ---- Main search controls
input_mode = st.radio("Select Input Modality", ["Text Query", "Image Upload"], horizontal=True)

query_vec = None
left_col, right_col = st.columns([1, 2])

with left_col:
    st.subheader("Query Input")
    if input_mode == "Text Query":
        user_text = st.text_input("Enter a description", cfg.default_text_query, key=f"text_{dataset_name}")
        if st.button("Run Search"):
            query_vec = embedder.embed_text(user_text)
    else:
        uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            input_img = Image.open(uploaded_file).convert("RGB")
            st.image(input_img, caption="Uploaded image")
            if st.button("Run Search"):
                query_vec = embedder.embed_pil(input_img)

if query_vec is not None:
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

    sql, params = knn_query(cfg, query_vec, top_k, metric, filters)

    cursor.execute("EXPLAIN " + sql, params)
    plan_rows = cursor.fetchall()
    plan_line = plan_rows[0][0].replace("-", " ") if plan_rows else "Unknown Plan"

    t_start = time.time()
    cursor.execute(sql, params)
    records = cursor.fetchall()
    latency_ms = (time.time() - t_start) * 1000.0

    names_by_id = image_names(cursor, cfg, [r[0] for r in records])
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
        if not records:
            st.warning("No results. With an approximate index the filter is applied AFTER the index search; "
                       "raise ef_search / probes, loosen the filter, or use Sequential Scan.")

        n_cols = 3
        for row_start in range(0, len(records), n_cols):
            result_cols = st.columns(n_cols)
            for offset, rec in enumerate(records[row_start: row_start + n_cols]):
                rank = row_start + offset + 1
                row_id, dist, *label_values = rec
                labels = dict(zip(cfg.label_columns, label_values))
                img_name = names_by_id[row_id]
                direct_path = resolve_image_path(cfg, img_name, labels)
                with result_cols[offset]:
                    if direct_path.exists():
                        st.image(Image.open(direct_path))
                    st.markdown(f"""
                        <div class="result_card">
                            <div><span class="teal_label">Rank:</span> <span class="neon_value">#{rank}</span></div>
                            <div><span class="teal_label">Label:</span> <span class="neon_value">{cfg.describe_labels(labels)}</span></div>
                            <div><span class="teal_label">Distance:</span> <span class="neon_value">{dist:.4f}</span></div>
                            <div><span class="teal_label">File:</span> {img_name}</div>
                        </div>
                    """, unsafe_allow_html=True)