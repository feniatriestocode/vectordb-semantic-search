-- =============================================================================
-- queries.sql  --  reference queries for the vector-search benchmark
-- =============================================================================
-- Works for either dataset. The defaults are the MRI dataset (table image_items):
--     docker exec -i pgvector_db psql -U postgres -d vectordb < sql/queries.sql
-- For the CelebA dataset pass its table, a hybrid-search filter and a label column:
--     docker exec -i pgvector_db psql -U postgres -d vectordb \
--         -v tbl=celeba_items -v filter="smiling AND eyeglasses" -v labelcol=smiling < sql/queries.sql
--
-- The Python code (notebook / app.py) sends the same statements with the query
-- embedding as a parameter. Here the query vector is simply an image that is
-- already stored in the table (id = 1), so every statement runs as-is.
--
-- pgvector distance operators and the operator class an index needs to serve them:
--     <=>  cosine distance        vector_cosine_ops
--     <->  Euclidean (L2)         vector_l2_ops
--     <#>  NEGATIVE inner product vector_ip_ops    (negated so ASC = most similar)
-- An index is only used when the ORDER BY operator matches its operator class.
-- =============================================================================

-- Settings (psql variables). -v on the command line overrides these defaults.
\if :{?tbl} \else \set tbl image_items \endif
\if :{?filter} \else \set filter 'category = \'glioma\'' \endif
\if :{?labelcol} \else \set labelcol category \endif
\set idx_ivfflat 'idx_' :tbl '_ivfflat'
\set idx_hnsw 'idx_' :tbl '_hnsw'


-- -----------------------------------------------------------------------------
-- 0. Sanity checks
-- -----------------------------------------------------------------------------
SELECT count(*) AS n_images FROM :tbl;

-- Rows per value of the chosen label column
SELECT :labelcol, count(*) AS n FROM :tbl GROUP BY :labelcol ORDER BY :labelcol;

-- The embeddings are L2-normalised, so every norm should be ~1.
SELECT min(vector_norm(embedding)) AS min_norm,
       max(vector_norm(embedding)) AS max_norm
FROM :tbl;


-- -----------------------------------------------------------------------------
-- 1. EXACT search (ground truth) -- no ANN index exists at this point
-- -----------------------------------------------------------------------------
-- Make sure no ANN index is left over from a previous run (see create_index.sql).
DROP INDEX IF EXISTS :idx_ivfflat;
DROP INDEX IF EXISTS :idx_hnsw;

-- Cosine top-5
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, image_name,
       embedding <=> (SELECT embedding FROM :tbl WHERE id = 1) AS distance
FROM :tbl
ORDER BY distance
LIMIT 5;

-- Euclidean top-5
SELECT id, image_name,
       embedding <-> (SELECT embedding FROM :tbl WHERE id = 1) AS distance
FROM :tbl
ORDER BY distance
LIMIT 5;

-- Inner-product top-5. <#> returns the NEGATIVE inner product,
-- so multiply by -1 to display the real dot product.
SELECT id, image_name,
       (embedding <#> (SELECT embedding FROM :tbl WHERE id = 1)) * -1 AS dot_product
FROM :tbl
ORDER BY embedding <#> (SELECT embedding FROM :tbl WHERE id = 1)
LIMIT 5;


-- -----------------------------------------------------------------------------
-- 2. IVFFlat (cluster-based ANN)
-- -----------------------------------------------------------------------------
-- Build AFTER the table is loaded: k-means needs the data to place the centroids.
CREATE INDEX :idx_ivfflat
ON :tbl USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

SET ivfflat.probes = 10;           -- lists to scan per query: higher = better recall, slower

EXPLAIN (ANALYZE, BUFFERS)
SELECT id, image_name,
       embedding <=> (SELECT embedding FROM :tbl WHERE id = 1) AS distance
FROM :tbl
ORDER BY distance
LIMIT 5;

RESET ivfflat.probes;
DROP INDEX :idx_ivfflat;


-- -----------------------------------------------------------------------------
-- 3. HNSW (graph-based ANN)
-- -----------------------------------------------------------------------------
CREATE INDEX :idx_hnsw
ON :tbl USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);   -- m = links per node, ef_construction = build-time candidate list

SET hnsw.ef_search = 40;            -- candidate list size per query: higher = better recall, slower

EXPLAIN (ANALYZE, BUFFERS)
SELECT id, image_name,
       embedding <=> (SELECT embedding FROM :tbl WHERE id = 1) AS distance
FROM :tbl
ORDER BY distance
LIMIT 5;

-- The operator must match the index: this L2 query cannot use the cosine HNSW index,
-- so the plan falls back to a sequential scan.
EXPLAIN
SELECT id FROM :tbl
ORDER BY embedding <-> (SELECT embedding FROM :tbl WHERE id = 1)
LIMIT 5;

RESET hnsw.ef_search;


-- -----------------------------------------------------------------------------
-- 4. Hybrid search: vector similarity + a structured filter (the :filter variable)
-- -----------------------------------------------------------------------------
-- The HNSW index returns its ef_search nearest candidates first and the WHERE clause
-- filters them afterwards, so a selective filter can return fewer than LIMIT rows.
-- Raise hnsw.ef_search (or use hnsw.iterative_scan on pgvector >= 0.8) if that happens.
SELECT id, image_name,
       embedding <=> (SELECT embedding FROM :tbl WHERE id = 1) AS distance
FROM :tbl
WHERE :filter
ORDER BY distance
LIMIT 5;

DROP INDEX IF EXISTS :idx_hnsw;


-- -----------------------------------------------------------------------------
-- 5. Storage footprint (static size on disk -- NOT the same as the BUFFERS numbers)
-- -----------------------------------------------------------------------------
-- Heap + TOAST: pgvector columns are TOASTed (storage = EXTERNAL), so most of the
-- table lives in the TOAST relation, not in the main heap file.
SELECT pg_size_pretty(pg_relation_size(:'tbl'))       AS heap_only,
       pg_size_pretty(pg_table_size(:'tbl'))          AS heap_plus_toast,
       pg_size_pretty(pg_indexes_size(:'tbl'))        AS all_indexes,
       pg_size_pretty(pg_total_relation_size(:'tbl')) AS total;

-- Size of each existing index (run while the index exists):
SELECT indexrelid::regclass AS index_name,
       pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_index
WHERE indrelid = :'tbl'::regclass;