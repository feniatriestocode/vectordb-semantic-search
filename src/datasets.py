# src/datasets.py
# Reads the image files and labels of a dataset, as described by its DatasetConfig.
#
#   class_folders  data/archive/Training/<class>/<image>   (the MRI dataset)
#   celeba         img_align_celeba/*.jpg + list_attr_celeba + list_eval_partition
#                  (works with the Kaggle .csv files and with the official .txt files)
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

from src.config import DatasetConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CELEBA_SPLITS = {"train": 0, "val": 1, "test": 2}
# Official CelebA split by image number, used if list_eval_partition is missing.
CELEBA_LAST_TRAIN, CELEBA_LAST_VAL = 162_770, 182_637


@dataclass(frozen=True)
class Item:
    path: Path
    image_name: str
    labels: dict          # {column: value}, in the config's label columns


# ----------------------------------------------------------------------------- public API
def collect_items(cfg: DatasetConfig, split: str = "train", limit: int | None = None, seed: int = 0) -> list[Item]:
    """All images of a split. With `limit`, a reproducible random sample of that size."""
    if cfg.layout == "class_folders":
        items = _class_folder_items(cfg, split)
    elif cfg.layout == "celeba":
        items = _celeba_items(cfg, split)
    else:
        raise ValueError(f"Unknown layout {cfg.layout!r}")
    if limit and limit < len(items):
        items = random.Random(seed).sample(items, limit)
    return items


def sample_queries(cfg: DatasetConfig, n: int | None = None, seed: int = 42) -> list[Item]:
    """Test images used as queries. They are never part of the indexed table.

    class_folders: a stratified sample from the test folder (same number per class).
    celeba:        a random sample of the official test partition.
    """
    n = n or cfg.n_queries
    rng = random.Random(seed)
    items = collect_items(cfg, split="test")
    if cfg.layout == "class_folders":
        by_class: dict = {}
        for it in items:
            by_class.setdefault(tuple(it.labels.values()), []).append(it)
        per_class = math.ceil(n / len(by_class))
        picked = []
        for key in sorted(by_class):
            group = by_class[key]
            picked.extend(rng.sample(group, min(per_class, len(group))))
        return picked[:n] if len(picked) > n else picked
    return rng.sample(items, min(n, len(items)))


def resolve_image_path(cfg: DatasetConfig, image_name: str, labels: dict) -> Path:
    """Where the file of an indexed image lives on disk (for displaying results)."""
    if cfg.layout == "class_folders":
        cls = labels[cfg.labels[0].column]
        return cfg.data_root / cfg.train_subdir / cls / image_name
    return _celeba_image_dir(cfg) / image_name


# ----------------------------------------------------------------------------- class_folders
def _class_folder_items(cfg: DatasetConfig, split: str) -> list[Item]:
    sub = cfg.train_subdir if split == "train" else cfg.test_subdir
    root = cfg.data_root / sub
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}\nSee the 'Datasets' section of the README.")
    column = cfg.labels[0].column
    items = [
        Item(p, p.name, {column: p.parent.name})
        for p in sorted(root.glob("*/*.*"))
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return items


# ----------------------------------------------------------------------------- celeba
def _find(root: Path, filename: str) -> Path | None:
    if not root.is_dir():
        return None
    return next(iter(sorted(root.rglob(filename))), None)


def _celeba_image_dir(cfg: DatasetConfig) -> Path:
    first = _find(cfg.data_root, "000001.jpg")
    if first is None:
        raise FileNotFoundError(
            f"CelebA images not found under {cfg.data_root} (looked for 000001.jpg).\n"
            "Download CelebA and unpack it there, see the 'Datasets' section of the README."
        )
    return first.parent


def read_celeba_attributes(root: Path) -> dict[str, dict[str, int]]:
    """{image_name: {attribute_name: -1 or 1}} from list_attr_celeba.csv (Kaggle) or .txt (official)."""
    csv_path = _find(root, "list_attr_celeba.csv")
    if csv_path:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            key = reader.fieldnames[0]                      # 'image_id'
            return {row[key]: {k: int(v) for k, v in row.items() if k != key} for row in reader}
    txt_path = _find(root, "list_attr_celeba.txt")
    if txt_path:
        lines = txt_path.read_text().splitlines()
        names = lines[1].split()                            # line 0 is the image count
        out = {}
        for line in lines[2:]:
            parts = line.split()
            if parts:
                out[parts[0]] = dict(zip(names, map(int, parts[1:])))
        return out
    raise FileNotFoundError(f"list_attr_celeba.csv / .txt not found under {root}")


def read_celeba_partition(root: Path, names) -> dict[str, int]:
    """{image_name: 0 train | 1 val | 2 test}. Falls back to the official split by image number."""
    csv_path = _find(root, "list_eval_partition.csv")
    if csv_path:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            key, val = reader.fieldnames[0], reader.fieldnames[1]
            return {row[key]: int(row[val]) for row in reader}
    txt_path = _find(root, "list_eval_partition.txt")
    if txt_path:
        return {p[0]: int(p[1]) for p in (l.split() for l in txt_path.read_text().splitlines()) if len(p) == 2}
    out = {}
    for name in names:
        num = int(Path(name).stem)
        out[name] = 0 if num <= CELEBA_LAST_TRAIN else 1 if num <= CELEBA_LAST_VAL else 2
    return out


def _celeba_items(cfg: DatasetConfig, split: str) -> list[Item]:
    img_dir = _celeba_image_dir(cfg)
    attrs = read_celeba_attributes(cfg.data_root)
    part = read_celeba_partition(cfg.data_root, attrs)
    wanted = CELEBA_SPLITS[split]
    items = []
    for name in sorted(attrs):
        if part.get(name) != wanted:
            continue
        labels = {lab.column: attrs[name][lab.source or lab.column] == 1 for lab in cfg.labels}
        items.append(Item(img_dir / name, name, labels))
    return items