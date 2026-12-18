# Databricks notebook source
# MAGIC %md
# MAGIC # Prism - daily human review (AI Lens)
# MAGIC
# MAGIC Runs one step of the human-review loop for Prism. The daily job runs it twice, in order:
# MAGIC
# MAGIC | step | command it runs | what it does |
# MAGIC |---|---|---|
# MAGIC | `queue` | `ailens review-queue ailens.yaml --apply` | saves reviewers' answers as golden data, decides repeat cases from it, sends new low scores to the Review App |
# MAGIC | `harvest` | `ailens review-harvest ailens.yaml --write-uc` | collects every verdict, reports the false-alarm rate per check, saves the verdicts to the review table |
# MAGIC
# MAGIC **Cost:** only this notebook's serverless compute. Neither step calls a judge model.
# MAGIC
# MAGIC **Run by hand:** set the boxes at the top, then **Run all**. The job passes the same values as
# MAGIC task parameters (see `human_review_job.json`).

# COMMAND ----------

dbutils.widgets.dropdown("step", "queue", ["queue", "harvest"], "Step")
dbutils.widgets.text("sql_warehouse_id", "", "SQL warehouse ID")
dbutils.widgets.text("review_table", "", "Review table (catalog.schema.table)")
dbutils.widgets.text("uc_catalog", "", "UC trace catalog (empty = experiment storage)")
dbutils.widgets.text("experiment", "", "Experiment path (empty = default in ailens.yaml)")
dbutils.widgets.text("environment", "dev", "Environment")

# COMMAND ----------

# Install the ailens tool from this same repo (packages/ailens-databricks), found from this
# notebook's own path: <repo>/examples/prism/jobs/human_review
import subprocess
import sys
from pathlib import PurePosixPath

nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
repo = PurePosixPath("/Workspace" + nb_path if not nb_path.startswith("/Workspace") else nb_path).parents[3]
pkg = repo / "packages" / "ailens-databricks"
print(f"repo: {repo}\ninstalling: {pkg}")
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", str(pkg)])

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
from pathlib import PurePosixPath

STEP = dbutils.widgets.get("step").strip()
nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
repo = PurePosixPath("/Workspace" + nb_path if not nb_path.startswith("/Workspace") else nb_path).parents[3]
CONFIG = str(repo / "examples" / "prism" / "ailens.yaml")

# ailens.yaml reads these from the environment (${NAME:-default}). Only set the ones given, so an
# empty box keeps the default written in ailens.yaml. No token is needed: inside Databricks the
# job's own identity is used (databricks.profile stays empty).
settings = {
    "AILENS_SQL_WAREHOUSE_ID": dbutils.widgets.get("sql_warehouse_id").strip(),
    "AILENS_REVIEW_TABLE": dbutils.widgets.get("review_table").strip(),
    "AILENS_UC_CATALOG": dbutils.widgets.get("uc_catalog").strip(),
    "MLFLOW_EXPERIMENT_NAME": dbutils.widgets.get("experiment").strip(),
    "AILENS_ENV": dbutils.widgets.get("environment").strip(),
}
for key, value in settings.items():
    if value:
        os.environ[key] = value
os.environ.pop("AILENS_DATABRICKS_PROFILE", None)
os.environ["MLFLOW_TRACKING_URI"] = "databricks"

print(f"step: {STEP}\nconfig: {CONFIG}")
for key, value in settings.items():
    print(f"  {key} = {value or '(ailens.yaml default)'}")

# COMMAND ----------

from ailens_databricks.cli import main

if STEP == "queue":
    args = ["review-queue", CONFIG, "--apply"]
elif STEP == "harvest":
    # Saving verdicts needs a warehouse and a table (or a UC catalog, which gives
    # <catalog>.<schema>.ailens_reviews). Without them, report the rates and save nothing.
    can_write = settings["AILENS_SQL_WAREHOUSE_ID"] and (settings["AILENS_REVIEW_TABLE"] or settings["AILENS_UC_CATALOG"])
    args = ["review-harvest", CONFIG] + (["--write-uc"] if can_write else [])
    if not can_write:
        print("NOTE: sql_warehouse_id and review_table (or uc_catalog) are not both set - "
              "reporting only, no verdicts saved to Unity Catalog.")
else:
    raise ValueError(f"unknown step {STEP!r}: use 'queue' or 'harvest'")

print("running: ailens " + " ".join(args) + "\n")
# --debug (a top-level option, so it goes before the command) lets any error reach the job as a
# failed run with the full traceback.
main(["--debug"] + args)
