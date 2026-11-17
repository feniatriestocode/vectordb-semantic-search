# src/search.py
# Search helpers shared by the notebook and the app. Every function takes the dataset
# config, so the same code runs on any table (image_items, celeba_items, ...).
from __future__ import annotations

import time
from collections import namedtuple

from src.config import DatasetConfig

# pgvector operator and the operator class an index needs to serve it.
# An index is only used when the ORDER BY operator matches its operator class.
METRICS = {
    "cosine":        ("<=>", "vector_cosine_ops"),
    "l2":            ("<->", "vector_l2_ops"),
    "inner_product": ("<#>", "vector_ip_ops"),     # <#> returns the NEGATIVE inner product
}

Neighbour = namedtuple("Neighbour", "id distance labels")


# ----------------------------------------------------------------------------- indexes
def index_name(cfg: DatasetConfig, kind: str, metric: str = "cosine") -> str:
    # cosine keeps the short name used in sql/queries.sql: idx_<table>_<kind>
    return f"idx_{cfg.table}_{kind}" if metric == "cosine" else f"idx_{cfg.table}_{kind}_{metric}"


def suggest_lists(n_rows: int) -> int:
    """IVFFlat lists: rows / 1000 (pgvector's guideline), but never below 100."""
    return max(100, n_rows // 1000)


def drop_ann_indexes(cursor, cfg: DatasetConfig) -> None:
    """Drop every index of the table except the primary key."""
    cursor.execute(
        "SELECT indexname FROM pg_indexes WHERE tablename = %s AND indexname <> %s",
        (cfg.table, f"{cfg.table}_pkey"),
    )
    for (name,) in cursor.fetchall():
        cursor.execute(f"DROP INDEX IF EXISTS {name}")


def build_index(cursor, cfg: DatasetConfig, kind: str, metric: str = "cosine", lists: int | None = None):
    """Drop all indexes, build one. Returns (index_name, build_seconds, size_bytes)."""
    drop_ann_indexes(cursor, cfg)
    cursor.execute(f"SET maintenance_work_mem = '{cfg.maintenance_work_mem}'")
    name = index_name(cfg, kind, metric)
    if kind == "ivfflat":
        if lists is None:
            cursor.execute(f"SELECT count(*) FROM {cfg.table}")
            lists = suggest_lists(cursor.fetchone()[0])
        with_clause = f"lists = {lists}"
    else:
        with_clause = "m = 16, ef_construction = 64"
    t0 = time.time()
    cursor.execute(f"CREATE INDEX {name} ON {cfg.table} USING {kind} (embedding {METRICS[metric][1]}) WITH ({with_clause})")
    seconds = time.time() - t0
    cursor.execute("SELECT pg_relation_size(%s::regclass)", (name,))
    return name, seconds, cursor.fetchone()[0]


def set_search_params(cursor, kind: str, value=None) -> None:
    """kind: 'exact' | 'ivfflat' (value = probes) | 'hnsw' (value = ef_search)."""
    if kind == "exact":
        cursor.execute("SET enable_indexscan = off")
        return
    cursor.execute("SET enable_indexscan = on")
    cursor.execute(f"SET ivfflat.probes = {int(value)}" if kind == "ivfflat" else f"SET hnsw.ef_search = {int(value)}")


# ----------------------------------------------------------------------------- queries
def build_filter(cfg: DatasetConfig, selections: dict) -> tuple[str, tuple]:
    """Turn {column: value or None} into ('WHERE a = %s AND b = %s', params). None = no filter.
    Only columns declared in the config are accepted, so no user text reaches the SQL."""
    clauses, params = [], []
    for column, value in selections.items():
        if value is None:
            continue
        cfg.label(column)                       # raises KeyError for unknown columns
        clauses.append(f"{column} = %s")
        params.append(value)
    return ("WHERE " + " AND ".join(clauses) if clauses else ""), tuple(params)


def knn_query(cfg: DatasetConfig, vec, k: int = 5, metric: str = "cosine", filters: dict | None = None):
    """The SQL text and parameters of a top-k query (also used to EXPLAIN it)."""
    op = METRICS[metric][0]
    where, fparams = build_filter(cfg, filters or {})
    cols = ", ".join(cfg.label_columns)
    sql = f"SELECT id, embedding {op} %s::vector AS d, {cols} FROM {cfg.table} {where} ORDER BY d ASC LIMIT %s"
    return sql, (vec, *fparams, k)


def knn(cursor, cfg: DatasetConfig, vec, k: int = 5, metric: str = "cosine", filters: dict | None = None):
    """Top-k neighbours as Neighbour(id, distance, labels). `filters` = hybrid search (see build_filter)."""
    sql, params = knn_query(cfg, vec, k, metric, filters)
    cursor.execute(sql, params)
    names = cfg.label_columns
    return [Neighbour(r[0], r[1], dict(zip(names, r[2:]))) for r in cursor.fetchall()]


def image_names(cursor, cfg: DatasetConfig, ids) -> dict:
    """{id: image_name}, to display results of knn()."""
    cursor.execute(f"SELECT id, image_name FROM {cfg.table} WHERE id = ANY(%s)", (list(ids),))
    return dict(cursor.fetchall())


# ----------------------------------------------------------------------------- label quality
def label_prevalence(cursor, cfg: DatasetConfig) -> dict:
    """{column: {value: share of rows}}: the precision a random retriever would get."""
    out = {}
    for col in cfg.label_columns:
        cursor.execute(f"SELECT {col}, count(*) FROM {cfg.table} GROUP BY {col}")
        rows = cursor.fetchall()
        total = sum(n for _, n in rows)
        out[col] = {v: n / total for v, n in rows}
    return out


def label_agreement(cfg: DatasetConfig, neighbours, query_labels: dict, prevalence: dict) -> dict:
    """{column: (precision, baseline)} for one query.

    class label: share of neighbours with the query's class.
    flag label:  only evaluated when the query HAS the attribute; share of neighbours that have it too.
    baseline:    how common that value is in the whole table (what random retrieval would score).
    """
    out = {}
    for lab in cfg.labels:
        qv = query_labels[lab.column]
        if lab.kind == "flag" and not qv:
            continue
        hits = sum(n.labels[lab.column] == qv for n in neighbours)
        out[lab.column] = (hits / len(neighbours), prevalence[lab.column].get(qv, 0.0))
    return out


def mean_precision(cfg: DatasetConfig, neighbours, query_labels: dict, prevalence: dict) -> float:
    """Average precision over the labels that apply to this query."""
    vals = [p for p, _ in label_agreement(cfg, neighbours, query_labels, prevalence).values()]
    return sum(vals) / len(vals) if vals else float("nan")
    