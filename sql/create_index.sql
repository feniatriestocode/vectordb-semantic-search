-- =============================================================================
-- create_index.sql  --  the two ANN indexes available in pgvector
-- =============================================================================
-- Reference file: the notebook creates and drops these same indexes from Python.
-- Defaults to the MRI table; for CelebA run it with  -v tbl=celeba_items :
--     docker exec -i pgvector_db psql -U postgres -d vectordb -v tbl=celeba_items < sql/create_index.sql
-- Index names match the notebook and queries.sql (idx_<table>_ivfflat / idx_<table>_hnsw).
-- Create ONE index at a time so the planner has no choice about which one to use;
-- drop it before building the next.
--
-- Both use cosine distance (the metric the models are trained with). To serve other
-- metrics, change the operator class:
--     vector_cosine_ops  <=>   cosine distance
--     vector_l2_ops      <->   Euclidean (L2) distance
--     vector_ip_ops      <#>   negative inner product
-- =============================================================================

\if :{?tbl} \else \set tbl image_items \endif
\set idx_ivfflat 'idx_' :tbl '_ivfflat'
\set idx_hnsw 'idx_' :tbl '_hnsw'

-- IVFFlat: k-means clustering into `lists` cells; search scans `ivfflat.probes` cells.
-- Rule of thumb: lists = rows / 1000 (at least ~100). Build AFTER the table is loaded.
CREATE INDEX :idx_ivfflat
ON :tbl USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Drop it before testing HNSW:
-- DROP INDEX IF EXISTS :idx_ivfflat;

-- HNSW: multi-layer proximity graph. m = links per node, ef_construction = build-time
-- candidate list size; search breadth is set per session with hnsw.ef_search.
-- For large tables raise maintenance_work_mem first, e.g.  SET maintenance_work_mem = '1GB';
CREATE INDEX :idx_hnsw
ON :tbl USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Drop it when finished:
-- DROP INDEX IF EXISTS :idx_hnsw;