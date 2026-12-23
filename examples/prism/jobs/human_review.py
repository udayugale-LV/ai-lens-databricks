# Databricks notebook source
# MAGIC %md
# MAGIC # Prism - daily judging and human review (AI Lens)
# MAGIC
# MAGIC Runs one step of Prism's daily loop. The daily job runs the three steps in order:
# MAGIC
# MAGIC | step | command it runs | what it does |
# MAGIC |---|---|---|
# MAGIC | `score` | `ailens backfill ailens.yaml --sample --yes --max <max_traces>` | judges the newest traces not scored yet: code checks on every request, judges on their `sample_rate` share (0.3 = 3 in 10, always the same requests) |
# MAGIC | `queue` | `ailens review-queue ailens.yaml --apply` | saves reviewers' answers as golden data, decides repeat cases from it, sends new low scores to the Review App |
# MAGIC | `harvest` | `ailens review-harvest ailens.yaml --write-uc`, then `ailens golden-dataset ailens.yaml --apply` | collects every verdict, reports the false-alarm rate per check, saves the verdicts to the review table, and copies the golden set to the experiment's Datasets |
# MAGIC
# MAGIC **Cost:** `score` makes the judge model calls (billed per judged request); `queue` and
# MAGIC `harvest` call no judge model, only this notebook's serverless compute.
# MAGIC
# MAGIC **Run by hand:** set the boxes at the top, then **Run all**. The job passes the same values as
# MAGIC task parameters (see `human_review_job.json`).
# MAGIC
# MAGIC **Demo:** Jobs & Pipelines > the job > Run now with different parameters: `all_judges` = `true`,
# MAGIC `max_traces` = `1`. Every judge scores the newest question, then low scores go to review.

# COMMAND ----------

dbutils.widgets.dropdown("step", "queue", ["score", "queue", "harvest"], "Step")
dbutils.widgets.text("max_traces", "500", "Newest traces to look at (score step)")
dbutils.widgets.dropdown("all_judges", "false", ["false", "true"], "Run every judge (score step; demos)")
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

if STEP == "score":
    # --sample: judges run on their sample_rate share of the traces (set in ailens.yaml; do not set
    # AILENS_JUDGE_SAMPLE_RATE here, generated_scorers.py is compiled with the yaml's value).
    # Traces already scored are skipped, so a rerun or retry makes no second model call.
    # all_judges=true (a demo, a one-off check): every judge runs on the selected traces, not only
    # their sample_rate share. Use it with a small max_traces (e.g. 1 = the newest question), or it
    # judges every unscored trace among the newest max_traces. The compiled file is unchanged.
    max_traces = dbutils.widgets.get("max_traces").strip() or "500"
    all_judges = dbutils.widgets.get("all_judges").strip().lower() == "true"
    args = ["backfill", CONFIG, "--yes", "--max", max_traces] + ([] if all_judges else ["--sample"])
    if all_judges:
        print(f"all_judges=true: every judge runs on the newest {max_traces} unscored trace(s)")
elif STEP == "queue":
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
    raise ValueError(f"unknown step {STEP!r}: use 'score', 'queue' or 'harvest'")

print("running: ailens " + " ".join(args) + "\n")
# --debug (a top-level option, so it goes before the command) lets any error reach the job as a
# failed run with the full traceback.
main(["--debug"] + args)

if STEP == "harvest":
    # Copy the golden set (human verdicts on the traces) into the evaluation dataset shown under
    # the experiment's Datasets: <catalog>.<schema>.prism_golden_set, next to the review table.
    print("\nrunning: ailens golden-dataset " + CONFIG + " --apply\n")
    main(["--debug", "golden-dataset", CONFIG, "--apply"])
