# Vector Search with PostgreSQL and pgvector: MRI (small) and CelebA (large) demos

Semantic search over images using CLIP-style embeddings stored in **PostgreSQL + [pgvector](https://github.com/pgvector/pgvector)**. One code base, two dataset configurations:

| | `mri` (default) | `celeba` |
|---|---|---|
| Purpose | small, domain-specific demo | large-scale, easy-to-read demo |
| Images | brain MRI, 5.7k (training set) | face photos, 163k train images, 50k loaded by default |
| Labels | 1 class: glioma / meningioma / pituitary / notumor | 6 yes/no attributes: male, young, smiling, eyeglasses, blond_hair, wearing_hat |
| Model | [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) | OpenAI CLIP ViT-B/32 (via open_clip) |
| Table | `image_items` | `celeba_items` |

Both models give 512-dimensional, L2-normalised vectors, and both tables live in the same database, so anyone trying the code can easily switch between datasets at any time. The models embed images and text into the same space so every dataset supports image-to-image and text-to-image search.

> This project is created for the scope of the Advanced Databases class (E-CE_U_177), in the Electrical and Computer Engineering department at the University of Thessaly. Fall semester 2026

## How does it work?

```
 images ──► CLIP image encoder ──► 512-d, L2-normalised vector ──► PostgreSQL + pgvector (table per dataset)
                                                                          ▲
 query image / text ──► same model ──► query vector ──── cosine distance ─┘  (exact scan, IVFFlat or HNSW)
```

Everything that differs between datasets (table, model, labels, folders, test queries, parameter sweeps) is described in a configuration file ( **`src/config.py`**). The user can pick a dataset with the `DATASET` environment variable, the `--dataset` flag of the command-line tools, or the `DATASET` variable in the notebook. The default is `mri`.

## Repository structure

```
.
├── app.py                 # Streamlit demo (dataset switch, index settings, hybrid filters)
├── docker-compose.yml     # pgvector/pgvector:pg16 database
├── pyproject.toml
├── notebooks/
│   └── benchmark.ipynb    # exact vs IVFFlat vs HNSW, quality, footprint, metrics, scaling
├── sql/
│   ├── init.sql           # schema of the MRI table   (generated from src/config.py)
│   ├── init_celeba.sql    # schema of the CelebA table (generated from src/config.py)
│   ├── create_index.sql   # the two ANN indexes
│   └── queries.sql        # reference queries. works for both datasets (psql variables)
└── src/
    ├── config.py          # DatasetConfig: one entry per dataset (add yours here)
    ├── datasets.py        # reads image files and labels, samples test queries
    ├── embedder.py        # ClipEmbedder(cfg): images and text -> embeddings
    ├── ingest.py          # embeds a dataset and loads it into its table
    ├── init_db.py         # creates / resets the table of a dataset
    ├── search.py          # index building, k-NN queries, label-quality metrics
    └── db.py              # psycopg2 connection with pgvector registered
```

## Database schema

The schema is generated from the config, so it never drifts from the code. `python -m src.init_db --dataset <name> --print` prints it.

```sql
-- mri                                   -- celeba
CREATE TABLE image_items (               CREATE TABLE celeba_items (
    id SERIAL PRIMARY KEY,                   id SERIAL PRIMARY KEY,
    image_name VARCHAR(255) NOT NULL,        image_name VARCHAR(255) NOT NULL,
    category VARCHAR(100) NOT NULL,          male BOOLEAN NOT NULL,
    embedding vector(512) NOT NULL,          young BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()     smiling BOOLEAN NOT NULL,
)                                           eyeglasses BOOLEAN NOT NULL,
                                             blond_hair BOOLEAN NOT NULL,
                                             wearing_hat BOOLEAN NOT NULL,
                                             embedding vector(512) NOT NULL,
                                             created_at TIMESTAMPTZ DEFAULT now()
                                         )
```
![Entity Relationship diagram][https://github.com/feniatriestocode/vectordb-semantic-search/blob/master/report/erd.png]


## Getting started

### Prerequisites
To run the code, the user should have Python 3.10+, Docker and Docker Compose installed. A GPU is optional but **strongly recommended** for CelebA (embedding tens of thousands of images on a CPU takes hours!).

### 1. Install
```bash
git clone https://github.com/feniatriestocode/vectordb-semantic-search.git
cd mri-semantic-search
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                 # add ".[dev]" for JupyterLab
```

### 2. Start the database
```bash
docker compose up -d
```
This starts PostgreSQL 16 with pgvector on `localhost:5432` (database `vectordb`) and, on first start only, creates the MRI table from `sql/init.sql`. To reset the database completely: `docker compose down -v`.

### 3. Get a dataset
The `data/` directory is git-ignored.

**MRI** (`DATASET=mri`): a brain-tumour MRI dataset with one folder per class, for example the Kaggle "Brain Tumor MRI Dataset": [kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
```
data/archive/Training/<class>/<image>.jpg      # indexed in the database
data/archive/Testing/<class>/<image>.jpg       # used as benchmark queries
```

**CelebA** (`DATASET=celeba`): download CelebA from the [official page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and unpack it under `data/celeba/`:
```
data/celeba/img_align_celeba/000001.jpg ...
data/celeba/list_attr_celeba.csv            (or .txt)
data/celeba/list_eval_partition.csv         (or .txt. If missing, the official split by image number is used)
```
Training images (partition 0) are embedded and stored. test images (partition 2) are used as benchmark queries and **never** enter the table.

### 4. Embed and load
```bash
python -m src.ingest                                  # MRI (all training images)
python -m src.ingest --dataset celeba                 # CelebA, random 50,000 train images
python -m src.ingest --dataset celeba --limit 0       # CelebA, all ~163k train images
python -m src.ingest --dataset celeba --resume        # continue an interrupted run
python -m src.ingest --dataset celeba --reset         # drop the table and start over
```
Ingestion refuses to run on a non-empty table unless `--resume` or `--reset` ARE PASSED, so images **cannot be inserted twice by accident**. The first run downloads the model weights from the Hugging Face Hub / OpenAI. If the user only needs the empty table: `python -m src.init_db --dataset celeba`.

### 5. Explore
```bash
streamlit run app.py                    # demo app. Pick the dataset in the sidebar (or: DATASET=celeba streamlit run app.py)
jupyter lab notebooks/benchmark.ipynb   # set DATASET = "mri" or "celeba" in Step 0b
```

The project lets anyone choose the access method (HNSW, IVFFlat, sequential scan), its parameter, the distance metric, the number of results, and filter by label (hybrid search: vector similarity plus a structured `WHERE`). Build an index in the notebook first, or with `sql/create_index.sql`, to see index plans. without one the database simply performs a plain sequential scan.

For the SQL reference queries:
```bash
docker exec -i pgvector_db psql -U postgres -d vectordb < sql/queries.sql              # MRI
docker exec -i pgvector_db psql -U postgres -d vectordb -v tbl=celeba_items \
    -v filter="smiling AND eyeglasses" -v labelcol=smiling < sql/queries.sql           # CelebA
```

## What the benchmark notebook measures (core part of the assignment and "results" section in report):

- **Part 1:** exact search vs IVFFlat (`probes`) vs HNSW (`ef_search`): latency, recall@5 against exact search, buffers.
- **Part 2:** label precision@5 against a random baseline, ties vs real misses in recall, storage footprint of the table and each index (and why *Buffers* is not a memory footprint), cosine vs Euclidean vs inner product, text-to-image precision, and scaling of latency and recall with the number of rows.

## Using the code
```python
from src.config import get_config
from src.embedder import ClipEmbedder
from src.db import get_connection
from src import search

cfg = get_config("celeba")                     # or "mri"
embedder = ClipEmbedder(cfg)
vec = embedder.embed_text("a photo of a smiling person wearing eyeglasses")   # or embed_image("photo.jpg")

cursor = get_connection().cursor()
for n in search.knn(cursor, cfg, vec, k=5, filters={"smiling": True}):          # hybrid search
    print(n.id, round(n.distance, 4), n.labels)
```
The project is meant to be assessed through the demo (app.py) and the notebook (benchnmark.ipynb). The results in the report and powerpoint that follow this repository are based on the output in these two pieces of code. 

## Adding another dataset
Add a `DatasetConfig` to `src/config.py` (table name, model, label columns, text probes) and register it in `DATASETS`. For a "one folder per class" dataset the existing `class_folders` layout works as is. For anything else add a loader to `src/datasets.py`. The schema, ingestion, app and notebook then follow from the config.

## Database settings
Defined in `src/db.py` and matching `docker-compose.yml`: host `localhost`, port `5432`, database `vectordb`, user `postgres`, password `password`. These are local-development defaults!!

## Tech stack
[open_clip](https://github.com/mlfoundations/open_clip) (BiomedCLIP, OpenAI CLIP), PyTorch, PostgreSQL 16 + pgvector, psycopg2, Streamlit, NumPy, pandas, Pillow, tqdm, matplotlib.

## About the models
- Microsoft Research for [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
- OpenAI CLIP and the open_clip project
- The CelebA dataset (Liu et al., ICCV 2015) and the [pgvector](https://github.com/pgvector/pgvector) projectIt
