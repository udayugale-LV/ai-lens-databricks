# Databricks notebook source
# MAGIC %md
# MAGIC # AI Lens: copy an experiment's traces into its Unity Catalog experiment
# MAGIC
# MAGIC Copies traces, spans, scores (assessments), tags and metadata from the OLD experiment
# MAGIC (experiment storage) into the NEW experiment bound to Unity Catalog, using Databricks'
# MAGIC own migration tool. The old experiment is not changed and stays as a backup.
# MAGIC Not copied (Databricks docs): review (labeling) sessions, evaluation runs, datasets,
# MAGIC deleted traces. Human verdicts written by AI Lens are TAGS, so the golden set comes along.
# MAGIC
# MAGIC **Before running:** create the new experiment with `ailens init-experiment` (laptop),
# MAGIC point the app at it (MLFLOW_EXPERIMENT_NAME), and stop writing to the old one.
# MAGIC **Compute:** a cluster with Databricks Runtime 15.3 or above. Safe to re-run: it
# MAGIC resumes where it left off.

# COMMAND ----------

# MAGIC %pip install "databricks-agents>=1.10.1" "mlflow[databricks]>=3.18.1"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("source_experiment_id", "", "Old experiment ID")
dbutils.widgets.text("target_experiment_id", "", "New (Unity Catalog) experiment ID")
dbutils.widgets.text("start_time_ms", "", "Only traces after (epoch ms, empty = all)")

source = dbutils.widgets.get("source_experiment_id").strip()
target = dbutils.widgets.get("target_experiment_id").strip()
start = dbutils.widgets.get("start_time_ms").strip()
assert source and target and source != target, "fill in both experiment IDs (they must differ)"

# COMMAND ----------

# Show what will happen before copying anything.
import mlflow

mlflow.set_tracking_uri("databricks")
src, dst = mlflow.get_experiment(source), mlflow.get_experiment(target)
print(f"FROM  {src.name}  (id {source})")
print(f"TO    {dst.name}  (id {target})")
location = getattr(dst, "trace_location", None)
assert location is not None, "the target experiment is not bound to Unity Catalog - create it with ailens init-experiment"
print(f"      Unity Catalog: {location!r}")

# COMMAND ----------

from databricks.migrations.migrate_traces_to_uc import run

run(
    source_experiment_id=source,
    target_experiment_id=target,
    start_time_ms=int(start) if start else None,
)

# COMMAND ----------

# MAGIC %md
# MAGIC **Check:** open the new experiment's **Traces** tab (pick a SQL warehouse in the drop-down)
# MAGIC and compare with the old one. If the schema now has a `_migration_skipped` table, some
# MAGIC traces were skipped: query it to see which and why.
