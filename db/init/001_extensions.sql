-- Runs once, the first time the Postgres volume is created.
-- pgvector adds the `vector` column type and distance operators (<=> cosine, <-> L2, <#> inner product).
CREATE EXTENSION IF NOT EXISTS vector;
