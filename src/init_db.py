# src/init_db.py
# Creates (or recreates) the table of a dataset.
#   python -m src.init_db --dataset celeba          create/reset celeba_items
#   python -m src.init_db --dataset mri --print     only print the SQL
from __future__ import annotations

import argparse

from src.config import DATASETS, create_table_sql, get_config


def init_table(cfg) -> None:
    from src.db import get_connection          # imported here so --print works without a database
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(create_table_sql(cfg))
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the table of a dataset (DROPS the existing table).")
    parser.add_argument("--dataset", choices=sorted(DATASETS), help="default: $DATASET or 'mri'")
    parser.add_argument("--print", action="store_true", dest="only_print", help="print the SQL instead of running it")
    args = parser.parse_args()
    cfg = get_config(args.dataset)
    if args.only_print:
        print(create_table_sql(cfg))
        return
    init_table(cfg)
    print(f"Table '{cfg.table}' (dataset '{cfg.name}') created.")


if __name__ == "__main__":
    main()