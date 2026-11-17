# src/config.py
# One place that describes every dataset the project can run on.
#
# Pick a dataset with the DATASET environment variable (default: "mri"), with the
# --dataset flag of the command-line tools, or with get_config("celeba") in Python.
#
#   mri     small demo   ~5.7k brain-MRI images, 1 label (tumour class), BiomedCLIP
#   celeba  large demo   ~200k face images, 6 yes/no attributes, general CLIP
#
# Each dataset has its OWN table (image_items / celeba_items) in the same database,
# so both can live side by side and you can switch between them freely.
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = "mri"


@dataclass(frozen=True)
class Label:
    """One label column stored next to every embedding."""
    column: str                 # SQL column name
    kind: str                   # "class": one value out of several | "flag": yes/no attribute
    sql_type: str               # SQL type incl. constraints
    comment: str = ""           # shown in the generated schema
    source: str | None = None   # name of the attribute in the original dataset files, if different


@dataclass(frozen=True)
class TextProbe:
    """A text query used to test text-to-image search: 'prompt' should retrieve images where column == value."""
    prompt: str
    column: str
    value: object


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    title: str                          # headline of the demo app
    table: str                          # PostgreSQL table
    layout: str                         # how files are organised: "class_folders" | "celeba"
    data_root: Path
    embed_dim: int
    model_name: str                     # open_clip model id (or hf-hub:... id)
    pretrained: str | None              # open_clip pretrained tag; None for hf-hub models
    labels: tuple[Label, ...]
    text_probes: tuple[TextProbe, ...]
    default_text_query: str
    example_filter: str                 # SQL WHERE example for hybrid search (used in the docs)
    n_queries: int = 100                # test queries used by the benchmark
    default_limit: int | None = None    # max images ingested when --limit is not given
    probes_sweep: tuple[int, ...] = (1, 5, 10, 20)
    ef_sweep: tuple[int, ...] = (10, 40, 100)
    maintenance_work_mem: str = "512MB"  # session setting used while building indexes
    train_subdir: str = ""              # class_folders layout only
    test_subdir: str = ""               # class_folders layout only

    @property
    def label_columns(self) -> list[str]:
        return [lab.column for lab in self.labels]

    def label(self, column: str) -> Label:
        for lab in self.labels:
            if lab.column == column:
                return lab
        raise KeyError(f"{column!r} is not a label of dataset {self.name!r}")

    def describe_labels(self, values: dict) -> str:
        """Human readable label text, e.g. 'glioma' or 'male, smiling'."""
        parts = []
        for lab in self.labels:
            v = values.get(lab.column)
            if lab.kind == "class":
                parts.append(str(v))
            elif v:
                parts.append(lab.column)
        return ", ".join(parts) if parts else "(no attribute set)"


MRI = DatasetConfig(
    name="mri",
    title="Biomedical Image Retrieval System",
    table="image_items",            # unchanged: existing databases keep working
    layout="class_folders",
    data_root=ROOT_DIR / "data" / "archive",
    train_subdir="Training",
    test_subdir="Testing",
    embed_dim=512,
    model_name="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    pretrained=None,
    labels=(
        Label("category", "class", "VARCHAR(100) NOT NULL", "class of the image (parent folder name)"),
    ),
    text_probes=(
        TextProbe("MRI of the brain showing a glioma tumor", "category", "glioma"),
        TextProbe("MRI of the brain showing a meningioma tumor", "category", "meningioma"),
        TextProbe("MRI of the brain showing a pituitary tumor", "category", "pituitary"),
        TextProbe("MRI of a healthy brain with no tumor", "category", "notumor"),
    ),
    default_text_query="brain MRI showing glioma tumor",
    example_filter="category = 'glioma'",
    n_queries=100,
    probes_sweep=(1, 5, 10, 20),
    ef_sweep=(10, 40, 100),
    maintenance_work_mem="512MB",
)

CELEBA = DatasetConfig(
    name="celeba",
    title="Face Image Retrieval System (CelebA)",
    table="celeba_items",
    layout="celeba",
    data_root=ROOT_DIR / "data" / "list_eval_partition.csv",
    embed_dim=512,
    model_name="ViT-B-32",
    pretrained="openai",
    labels=(
        Label("male",        "flag", "BOOLEAN NOT NULL", "CelebA attribute Male",        "Male"),
        Label("young",       "flag", "BOOLEAN NOT NULL", "CelebA attribute Young",       "Young"),
        Label("smiling",     "flag", "BOOLEAN NOT NULL", "CelebA attribute Smiling",     "Smiling"),
        Label("eyeglasses",  "flag", "BOOLEAN NOT NULL", "CelebA attribute Eyeglasses",  "Eyeglasses"),
        Label("blond_hair",  "flag", "BOOLEAN NOT NULL", "CelebA attribute Blond_Hair",  "Blond_Hair"),
        Label("wearing_hat", "flag", "BOOLEAN NOT NULL", "CelebA attribute Wearing_Hat", "Wearing_Hat"),
    ),
    text_probes=(
        TextProbe("a photo of a person wearing eyeglasses", "eyeglasses", True),
        TextProbe("a photo of a smiling person", "smiling", True),
        TextProbe("a photo of a person with blond hair", "blond_hair", True),
        TextProbe("a photo of a person wearing a hat", "wearing_hat", True),
        TextProbe("a photo of a man", "male", True),
    ),
    default_text_query="a photo of a smiling person wearing eyeglasses",
    example_filter="smiling AND eyeglasses",
    n_queries=100,
    default_limit=50_000,            # start with 50k then raise with --limit (or --limit 0 for all ~163k train images)
    probes_sweep=(1, 5, 10, 20, 50),
    ef_sweep=(10, 40, 100, 200),
    maintenance_work_mem="1GB",
)

DATASETS: dict[str, DatasetConfig] = {MRI.name: MRI, CELEBA.name: CELEBA}


def get_config(name: str | None = None) -> DatasetConfig:
    """Resolve a dataset config: explicit name > $DATASET > default ('mri')."""
    name = (name or os.environ.get("DATASET") or DEFAULT_DATASET).strip().lower()
    try:
        return DATASETS[name]
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}. Available: {', '.join(DATASETS)}") from None


def create_table_sql(cfg: DatasetConfig) -> str:
    """The CREATE TABLE script for a dataset (this is what sql/init*.sql contain)."""
    label_lines = "".join(
        f"    {lab.column} {lab.sql_type}, -- {lab.comment or lab.column}\n" for lab in cfg.labels
    )
    return (
        f"-- Schema for dataset '{cfg.name}'. Generated by: python -m src.init_db --dataset {cfg.name} --print\n"
        "CREATE EXTENSION IF NOT EXISTS vector; -- adds the vector data type for the image embeddings\n"
        "\n"
        f"DROP TABLE IF EXISTS {cfg.table} CASCADE; -- start from a clean table\n"
        "\n"
        f"CREATE TABLE {cfg.table} (\n"
        "    id SERIAL PRIMARY KEY, -- unique identifier for each image\n"
        "    image_name VARCHAR(255) NOT NULL, -- filename of the image\n"
        f"{label_lines}"
        f"    embedding vector({cfg.embed_dim}) NOT NULL, -- {cfg.embed_dim}-dimensional, L2-normalised image embedding\n"
        "    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP -- when the row was added\n"
        ");\n"
    )

if __name__ == "__main__":
    get_config()