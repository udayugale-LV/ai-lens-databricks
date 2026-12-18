# Databricks notebook source
# MAGIC %md
# MAGIC # AI Lens control
# MAGIC
# MAGIC Every AI system that uses AI Lens announces itself on its experiment when its app starts,
# MAGIC and turns on its automatic judging the first time. This notebook lists those AI systems and
# MAGIC switches their judging off or on.
# MAGIC
# MAGIC | action | what it does |
# MAGIC |---|---|
# MAGIC | `status` | lists every AI system: switch, checks running, AI Lens version, last start |
# MAGIC | `stop` | stops every check of one AI system (no more judge calls). Its app does **not** start them again when it restarts. |
# MAGIC | `start` | starts them again, at the sample rates from the AI system's `ailens.yaml` |
# MAGIC
# MAGIC **How:** choose **action** and type the **app** (the name in its `ailens.yaml`, or its
# MAGIC experiment path) in the boxes at the top, then **Run all**. Leave **app** empty for `status`.
# MAGIC
# MAGIC **Who:** anyone who can edit that AI system's experiment. **Cost:** only this notebook's compute
# MAGIC while it runs (serverless is fine). `stop` and `start` make no model calls; after `start`,
# MAGIC judge checks are billed per call on the sampled traffic again.

# COMMAND ----------

# MAGIC %pip install --quiet "mlflow[databricks]>=3.18.1"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.dropdown("action", "status", ["status", "stop", "start"], "Action")
dbutils.widgets.text("app", "", "App name or experiment path")
ACTION = dbutils.widgets.get("action").strip()
APP = dbutils.widgets.get("app").strip()

# COMMAND ----------

import json

import mlflow
from mlflow import MlflowClient
from mlflow.genai.scorers import ScorerSamplingConfig, list_scorers

mlflow.set_tracking_uri("databricks")
client = MlflowClient()

SWITCH, APP_TAG, CHECKS_TAG = "ailens.scoring", "ailens.app", "ailens.checks"


def ailens_experiments():
    """Every experiment an AI Lens app has announced itself on."""
    found = []
    try:
        found = mlflow.search_experiments(filter_string=f"tags.`{APP_TAG}` LIKE '%'")
    except Exception:
        pass
    if not found:   # the filter is not supported everywhere: look through all experiments instead
        found = [e for e in mlflow.search_experiments() if APP_TAG in (e.tags or {})]
    return sorted(found, key=lambda e: ((e.tags or {}).get(APP_TAG, ""), e.name))


def registered(exp_id):
    """{check name: sample rate} of the checks registered for automatic judging (0 = stopped)."""
    return {s.name: float(getattr(s, "sample_rate", None) or 0) for s in list_scorers(experiment_id=exp_id)}


def status_rows():
    rows = []
    for e in ailens_experiments():
        tags = e.tags or {}
        try:
            checks = registered(e.experiment_id)
            running = f"{sum(1 for r in checks.values() if r > 0)} of {len(checks)}"
        except Exception as exc:
            running = f"cannot read: {type(exc).__name__}"
        rows.append({
            "app": tags.get(APP_TAG, ""),
            "environment": tags.get("ailens.environment", ""),
            "switch": tags.get(SWITCH, "not set"),
            "checks running": running,
            "AI Lens version": tags.get("ailens.version", ""),
            "last start": tags.get("ailens.last_start", ""),
            "experiment": e.name,
            "experiment id": e.experiment_id,
        })
    return rows


def pick(app):
    """The one experiment `app` names (app name, experiment path or id)."""
    exps = ailens_experiments()
    hits = [e for e in exps if app in ((e.tags or {}).get(APP_TAG), e.name, e.experiment_id)]
    if not hits:
        known = sorted({(e.tags or {}).get(APP_TAG, "") for e in exps})
        raise ValueError(f"no AI system called {app!r}. Known: {', '.join(known) or 'none yet'} "
                         "(an AI system appears here after its app has started once with AI Lens 0.1.13+)")
    if len(hits) > 1:
        paths = "\n  ".join(f"{e.name}  ({(e.tags or {}).get('ailens.environment', '')})" for e in hits)
        raise ValueError(f"{app!r} has more than one experiment - type the experiment path instead:\n  {paths}")
    return hits[0]


def stop(exp):
    """Switch off first (an app starting now then leaves judging off), then stop every check."""
    client.set_experiment_tag(exp.experiment_id, SWITCH, "off")
    stopped = []
    for s in list_scorers(experiment_id=exp.experiment_id):
        if float(getattr(s, "sample_rate", None) or 0) > 0:
            s.stop(name=s.name, experiment_id=exp.experiment_id)
            stopped.append(s.name)
    return stopped


def start(exp):
    """Switch on, then start each check at the sample rate the app recorded from its ailens.yaml."""
    client.set_experiment_tag(exp.experiment_id, SWITCH, "on")
    wanted = json.loads((exp.tags or {}).get(CHECKS_TAG) or "{}")
    have = {s.name: s for s in list_scorers(experiment_id=exp.experiment_id)}
    started, waiting = [], []
    for name, (rate, flt) in wanted.items():
        if name not in have:
            waiting.append(name)
        elif rate:
            have[name].start(name=name, experiment_id=exp.experiment_id,
                             sampling_config=ScorerSamplingConfig(sample_rate=float(rate), filter_string=flt))
            started.append(f"{name} ({float(rate):g})")
    return started, waiting

# COMMAND ----------

if ACTION == "status" or not APP:
    rows = status_rows()
    if rows:
        import pandas as pd
        display(pd.DataFrame(rows))
    else:
        print("No AI system has announced itself yet: start an app with AI Lens 0.1.13+ once.")
    if ACTION != "status":
        print(f"\nType an app in the 'app' box to {ACTION} it.")
elif ACTION == "stop":
    exp = pick(APP)
    names = stop(exp)
    print(f"{APP}: switched OFF. Stopped {len(names)} checks: {', '.join(names) or '(none were running)'}")
    print("Its app will not start them again when it restarts. Run this notebook with action 'start' to turn them back on.")
elif ACTION == "start":
    exp = pick(APP)
    started, waiting = start(exp)
    print(f"{APP}: switched ON. Started {len(started)} checks: {', '.join(started) or '(none)'}")
    if waiting:
        print(f"Not registered yet, they start the next time the app starts: {', '.join(waiting)}")
    print("Judge checks are billed per call on the sampled traffic; scores appear within about 15-20 minutes.")
