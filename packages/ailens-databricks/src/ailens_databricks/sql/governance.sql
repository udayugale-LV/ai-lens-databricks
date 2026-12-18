-- AI Lens governance for app "{app}" - REVIEW BEFORE RUNNING: this changes access.
-- Run in the SQL editor as the catalog owner (or a metastore admin), once per environment.
-- Replace the remaining <...> placeholders with GROUPS or service principals, never single users.
-- Trace tables for this app (Databricks creates them when `ailens init-experiment` binds the experiment):
--   {spans_table}  {logs_table}  {annotations_table}  {metrics_table}
-- NOTE: ALL PRIVILEGES is NOT enough for MLflow's Unity Catalog trace tables; MODIFY and SELECT
-- must be granted explicitly (Databricks docs).

-- 1. Schema that holds this app's traces and human review results (must exist BEFORE init-experiment)
CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}
  COMMENT 'AI Lens: MLflow traces, check scores and human review verdicts';

-- 2. The AI app (writes traces): its service principal, or the people who run it locally.
GRANT USE CATALOG ON CATALOG {catalog} TO `<app-principal-or-group>`;
GRANT USE SCHEMA ON SCHEMA {catalog}.{schema} TO `<app-principal-or-group>`;
GRANT MODIFY, SELECT ON TABLE {spans_table}       TO `<app-principal-or-group>`;
GRANT MODIFY, SELECT ON TABLE {logs_table}        TO `<app-principal-or-group>`;
GRANT MODIFY, SELECT ON TABLE {annotations_table} TO `<app-principal-or-group>`;
GRANT MODIFY, SELECT ON TABLE {metrics_table}     TO `<app-principal-or-group>`;

-- 3. AI Lens runners (backfill, monitoring, review queue, harvest): read traces, write scores,
--    create and write the review table.
GRANT USE CATALOG ON CATALOG {catalog} TO `<ai-lens-group>`;
GRANT USE SCHEMA, CREATE TABLE ON SCHEMA {catalog}.{schema} TO `<ai-lens-group>`;
GRANT MODIFY, SELECT ON TABLE {spans_table}       TO `<ai-lens-group>`;
GRANT MODIFY, SELECT ON TABLE {logs_table}        TO `<ai-lens-group>`;
GRANT MODIFY, SELECT ON TABLE {annotations_table} TO `<ai-lens-group>`;
GRANT MODIFY, SELECT ON TABLE {metrics_table}     TO `<ai-lens-group>`;

-- 4. Reviewers / analysts: review results and dashboards only. Raw traces hold user questions,
--    SQL and data summaries, so give trace access only to people who need it. Viewing traces in
--    the MLflow UI also needs CAN USE on the SQL warehouse (Compute > SQL Warehouses > Permissions).
--    The review table exists after the first `ailens review-harvest --write-uc`.
GRANT USE CATALOG ON CATALOG {catalog} TO `<reviewers-group>`;
GRANT USE SCHEMA ON SCHEMA {catalog}.{schema} TO `<reviewers-group>`;
GRANT SELECT ON TABLE {review_table} TO `<reviewers-group>`;

-- 5. Labels for discovery and retention policy
ALTER SCHEMA {catalog}.{schema} SET TAGS ('app' = '{app}', 'contains_pii' = 'possible', 'owner' = '<owner-group>');

-- 6. Check what was granted
SHOW GRANTS ON SCHEMA {catalog}.{schema};
SHOW GRANTS ON TABLE {spans_table};
