# src/ingest.py
# Embeds the images of a dataset and loads them into its table.
#
#   python -m src.ingest                         default dataset ($DATASET or 'mri')
#   python -m src.ingest --dataset celeba        CelebA, first 50,000 train images (config default)
#   python -m src.ingest --dataset celeba --limit 0          all train images
#   python -m src.ingest --dataset celeba --resume           continue an interrupted run
#   python -m src.ingest --dataset mri --reset               drop and refill the table
from __future__ import annotations

import argparse

from psycopg2.extras import execute_values
from tqdm import tqdm

from src.config import DATASETS, create_table_sql, get_config
from src.datasets import collect_items
from src.db import get_connection

BATCH_SIZE = 32


def _table_state(cursor, table: str):
    """(exists, number_of_rows)"""
    cursor.execute("SELECT to_regclass(%s)", (table,))
    if cursor.fetchone()[0] is None:
        return False, 0
    cursor.execute(f"SELECT count(*) FROM {table}")
    return True, cursor.fetchone()[0]


def run_ingestion(cfg, limit=None, batch_size=BATCH_SIZE, reset=False, resume=False):
    conn = get_connection()
    cursor = conn.cursor()

    exists, n_rows = _table_state(cursor, cfg.table)
    if reset or not exists:
        cursor.execute(create_table_sql(cfg))
        n_rows = 0
    elif n_rows and not resume:
        print(f"Table '{cfg.table}' already holds {n_rows} rows. Use --resume to add the missing images "
              f"or --reset to start over (nothing was changed).")
        conn.close()
        return

    # 1. Image collection
    limit = cfg.default_limit if limit is None else (limit or None)     # --limit 0 = no limit
    items = collect_items(cfg, split="train", limit=limit)
    if resume and n_rows:
        cursor.execute(f"SELECT image_name FROM {cfg.table}")
        done = {r[0] for r in cursor.fetchall()}
        items = [it for it in items if it.image_name not in done]
        print(f"Resuming: {len(done)} images already stored, {len(items)} to go.")
    print(f"{len(items)} images to ingest for dataset '{cfg.name}' -> table '{cfg.table}'.")
    if not items:
        conn.close()
        return

    # 2. Model
    from src.embedder import ClipEmbedder          # imported late: loading torch/open_clip is slow
    print(f"Loading {cfg.model_name} ...")
    embedder = ClipEmbedder(cfg)

    columns = ", ".join(["image_name", *cfg.label_columns, "embedding"])
    template = "(" + ", ".join(["%s"] * (1 + len(cfg.labels))) + ", %s::vector)"
    insert_sql = f"INSERT INTO {cfg.table} ({columns}) VALUES %s"

    # 3. Embed and bulk-insert in batches (each batch is committed, so --resume loses little)
    for i in tqdm(range(0, len(items), batch_size), desc="Ingesting"):
        batch = items[i: i + batch_size]
        embeddings = embedder.embed_batch([str(it.path) for it in batch])
        records = [
            (it.image_name, *(it.labels[c] for c in cfg.label_columns), emb)
            for it, emb in zip(batch, embeddings)
        ]
        execute_values(cursor, insert_sql, records, template=template)
        conn.commit()

    cursor.execute(f"ANALYZE {cfg.table}")        # fresh statistics for the query planner
    cursor.close()
    conn.close()
    print("Ingestion done!")


def main():
    p = argparse.ArgumentParser(description="Embed a dataset and load it into PostgreSQL.")
    p.add_argument("--dataset", choices=sorted(DATASETS), help="default: $DATASET or 'mri'")
    p.add_argument("--limit", type=int, default=None, help="max images (random sample); 0 = all; default from the config")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--reset", action="store_true", help="drop and recreate the table first")
    p.add_argument("--resume", action="store_true", help="skip images that are already in the table")
    a = p.parse_args()
    run_ingestion(get_config(a.dataset), a.limit, a.batch_size, a.reset, a.resume)


if __name__ == "__main__":
    main()