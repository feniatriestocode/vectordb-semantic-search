# This is where all the tests are conducted. Both for speed as well as for the general usage of the dataset.
# It creates the ANN index and runs the queries on it. It also runs the exact search queries to compare the results with the ANN search results.

import time
import re
from pathlib import Path
import numpy as np
import pandas as pd

from src.db import get_connection # This is how python can see the database
from src.embedder import BiomedClipEmbedder # You use the single-image and single-text embedder to generate the embeddings for the queries.

TEST_DATA_DIR = Path("data/test")
K_NEIGHBORS = 5 
NUM_TEST_QUERIES = 20  # How many test queries to do for the benchmark?

def parse_explain_buffers(explain_output: list[str]) -> tuple[float, int, int]:
    """
    It analyzes the output of EXPLAIN (ANALYZE, BUFFERS) and extracts:
    - Execution Time (ms)
    - Shared Hit Blocks (Cache)
    - Shared Read Blocks (Disk I/O)
    """
    text = " ".join([line[0] for line in explain_output])
    
    # Exec time
    exec_time_match = re.search(r"Execution Time:\s+([\d\.]+)\s+ms", text)
    exec_time = float(exec_time_match.group(1)) if exec_time_match else 0.0

    # Extract Buffer I/O: shared hit=X read=Y
    hit_match = re.search(r"shared hit=(\d+)", text)
    read_match = re.search(r"shared read=(\d+)", text)
    
    shared_hit = int(hit_match.group(1)) if hit_match else 0
    shared_read = int(read_match.group(1)) if read_match else 0

    return exec_time, shared_hit, shared_read

def run_query(cursor, query_vector, k=K_NEIGHBORS):
    """Runs the similarity query and returns the top-k IDs, the execution time, and the I/O buffers."""
    ## See create_index.sql for the query structure. 
    sql = """
        EXPLAIN (ANALYZE, BUFFERS)
        SELECT id, image_name, (embedding <=> %s::vector) AS distance
        FROM image_items
        ORDER BY distance ASC
        LIMIT %s;
    """
    cursor.execute(sql, (query_vector, k))
    explain_output = cursor.fetchall()
    exec_time, hits, reads = parse_explain_buffers(explain_output)

    # Analysis of results: Fetch the actual IDs of the top-k results
    fetch_sql = """
        SELECT id FROM image_items
        ORDER BY (embedding <=> %s::vector) ASC
        LIMIT %s;
    """
    cursor.execute(fetch_sql, (query_vector, k))
    result_ids = [row[0] for row in cursor.fetchall()]

    return result_ids, exec_time, hits, reads

def compute_recall(ground_truth_ids: list[int], ann_ids: list[int]) -> float:
    """Υπολογίζει το Recall@K: |Intersection| / K"""
    intersection = set(ground_truth_ids).intersection(set(ann_ids))
    return len(intersection) / len(ground_truth_ids)

def run_benchmarks():
    # 1. Προετοιμασία Query Embeddings από το data/test/
    print("--- 1. Φόρτωση Test Data & Παραγωγή Query Vectors ---")
    valid_exts = {".jpg", ".jpeg", ".png"}
    test_paths = [p for p in TEST_DATA_DIR.rglob("*") if p.suffix.lower() in valid_exts]
    
    if not test_paths:
        print(f"Σφάλμα: Δεν βρέθηκαν εικόνες στο {TEST_DATA_DIR}")
        return

    test_paths = test_paths[:NUM_TEST_QUERIES]
    embedder = BiomedClipEmbedder()
    print(f"Παραγωγή διανυσμάτων για {len(test_paths)} test εικόνες...")
    query_vectors = [embedder.embed_image(str(p)) for p in test_paths]

    conn = get_connection()
    conn.autocommit = True  # Απαραίτητο για άμεση εφαρμογή CREATE/DROP INDEX
    cursor = conn.cursor()

    # Καθαρισμός προϋπαρχόντων ευρετηρίων για απόλυτα ελεγχόμενες μετρήσεις
    cursor.execute("DROP INDEX IF EXISTS idx_image_items_ivfflat;")
    cursor.execute("DROP INDEX IF EXISTS idx_image_items_hnsw;")

    results = []

    # 2. Φάση 1: Exact Search (ENN / Sequential Scan - Ground Truth)
    print("\n--- 2. Εκτέλεση Exact Search (Sequential Scan - Ground Truth) ---")
    cursor.execute("SET enable_indexscan = off;")
    
    ground_truth = []
    exact_latencies = []
    exact_reads = []
    
    for vec in query_vectors:
        ids, exec_time, hits, reads = run_query(cursor, vec)
        ground_truth.append(ids)
        exact_latencies.append(exec_time)
        exact_reads.append(hits + reads)

    results.append({
        "Index": "None (Exact Seq Scan)",
        "Parameter": "enable_indexscan=off",
        "Latency (ms)": np.mean(exact_latencies),
        "Recall@K": 1.0,
        "Total Buffer Blocks": np.mean(exact_reads)
    })

    # Επανενεργοποίηση των Index Scans για τα ANN στάδια
    cursor.execute("SET enable_indexscan = on;")

    # 3. Φάση 2: IVFFlat Benchmark (Clustering / Inverted Lists)
    print("\n--- 3. Δημιουργία & Benchmark IVFFlat Index ---")
    t0 = time.time()
    cursor.execute("""
        CREATE INDEX idx_image_items_ivfflat 
        ON image_items 
        USING ivfflat (embedding vector_cosine_ops) 
        WITH (lists = 100);
    """)
    print(f"IVFFlat Build Time: {time.time() - t0:.2f} s")

    for probes in [1, 5, 10, 20]:
        cursor.execute(f"SET ivfflat.probes = {probes};")
        latencies, recalls, buffers = [], [], []

        for i, vec in enumerate(query_vectors):
            ann_ids, exec_time, hits, reads = run_query(cursor, vec)
            latencies.append(exec_time)
            recalls.append(compute_recall(ground_truth[i], ann_ids))
            buffers.append(hits + reads)

        results.append({
            "Index": "IVFFlat",
            "Parameter": f"probes={probes}",
            "Latency (ms)": np.mean(latencies),
            "Recall@K": np.mean(recalls),
            "Total Buffer Blocks": np.mean(buffers)
        })

    # Διαγραφή του IVFFlat ώστε να μην επηρεάζει το HNSW
    cursor.execute("DROP INDEX idx_image_items_ivfflat;")

    # 4. Φάση 3: HNSW Benchmark (Graph-based ANN)
    print("\n--- 4. Δημιουργία & Benchmark HNSW Index ---")
    t0 = time.time()
    cursor.execute("""
        CREATE INDEX idx_image_items_hnsw 
        ON image_items 
        USING hnsw (embedding vector_cosine_ops) 
        WITH (m = 16, ef_construction = 64);
    """)
    print(f"HNSW Build Time: {time.time() - t0:.2f} s")

    for ef_search in [10, 40, 100]:
        cursor.execute(f"SET hnsw.ef_search = {ef_search};")
        latencies, recalls, buffers = [], [], []

        for i, vec in enumerate(query_vectors):
            ann_ids, exec_time, hits, reads = run_query(cursor, vec)
            latencies.append(exec_time)
            recalls.append(compute_recall(ground_truth[i], ann_ids))
            buffers.append(hits + reads)

        results.append({
            "Index": "HNSW",
            "Parameter": f"ef_search={ef_search}",
            "Latency (ms)": np.mean(latencies),
            "Recall@K": np.mean(recalls),
            "Total Buffer Blocks": np.mean(buffers)
        })

    cursor.close()
    conn.close()

    # 5. Παρουσίαση Συγκεντρωτικού Πίνακα
    df = pd.DataFrame(results)
    print("\n================== ΤΕΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ BENCHMARK ==================")
    print(df.to_string(index=False))
    df.to_csv("benchmark_results.csv", index=False)
    print("\nΤα αποτελέσματα αποθηκεύτηκαν στο 'benchmark_results.csv'.")

if __name__ == "__main__":
    run_benchmarks() 