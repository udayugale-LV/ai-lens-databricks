"""Sync an app's metrics into Databricks production monitoring (registered scorers).

`plan()` compares what ailens.yaml wants with what is registered on the experiment and returns
the actions; `apply()` performs them. The CLI shows the plan by default and changes nothing
until `--apply` is given, because a running scorer samples live traffic and every judge call is
billed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from ailens_databricks.config import AilensConfig


MAX_SCORERS = 20     # Databricks: at most 20 scorers per experiment for continuous monitoring


@dataclass
class Action:
    kind: str            # register | update-sampling | replace-code | stop | unchanged
    metric: str
    detail: str = ""


def _experiment_id(cfg: AilensConfig) -> str:
    import mlflow
    mlflow.set_tracking_uri(cfg.databricks.tracking_uri)
    exp = mlflow.get_experiment_by_name(cfg.databricks.experiment)
    if exp is None:
        raise RuntimeError(f"experiment {cfg.databricks.experiment} does not exist yet - run the app once "
                           "with tracing.init() (or `ailens init-experiment`) first")
    return exp.experiment_id


def _sampling(cfg: AilensConfig, name: str):
    from mlflow.genai.scorers import ScorerSamplingConfig
    m = cfg.metric(name)
    return ScorerSamplingConfig(sample_rate=m.sample_rate, filter_string=m.filter or cfg.monitoring_filter)


def plan(cfg: AilensConfig, generated, *, prune: bool = False) -> List[Action]:
    from mlflow.genai.scorers import list_scorers
    exp_id = _experiment_id(cfg)
    existing: Dict[str, object] = {s.name: s for s in list_scorers(experiment_id=exp_id)}
    wanted = {s.name: s for s in generated.SCORERS}
    actions: List[Action] = []
    for name, sc in wanted.items():
        cur = existing.get(name)
        sampling = _sampling(cfg, name)
        if cur is None:
            actions.append(Action("register", name, f"sample_rate={sampling.sample_rate} filter={sampling.filter_string!r}"))
            continue
        cur_src = (getattr(cur, "_cached_dump", None) or {}).get("call_source") or _safe_source(cur)
        new_src = sc.model_dump().get("call_source")
        if cur_src is not None and cur_src != new_src:
            actions.append(Action("replace-code", name, "metric logic, prompt or judge model changed"))
            continue
        cur_rate = getattr(cur, "sample_rate", None)
        cur_filter = getattr(cur, "filter_string", None)
        if cur_rate != sampling.sample_rate or (cur_filter or None) != (sampling.filter_string or None):
            actions.append(Action("update-sampling", name, f"{cur_rate}/{cur_filter!r} -> {sampling.sample_rate}/{sampling.filter_string!r}"))
        else:
            actions.append(Action("unchanged", name))
    total = len(set(existing) | set(wanted))
    if total > MAX_SCORERS:
        actions.append(Action("warning", "-", f"{total} checks would be registered; Databricks runs at most "
                                              f"{MAX_SCORERS} per experiment - set enabled: false on some"))
    disabled = {m.name for m in cfg.metrics if not m.enabled}
    for name, cur in existing.items():
        if name in wanted:
            continue
        running = (getattr(cur, "sample_rate", None) or 0) > 0
        if name in disabled:
            # `enabled: false` is an explicit request to stop: a running scorer keeps billing.
            actions.append(Action("stop" if running else "unchanged", name,
                                  "enabled: false in ailens.yaml" + ("" if running else " (already stopped)")))
        elif prune and running:
            actions.append(Action("stop", name, "not in ailens.yaml"))
        else:
            actions.append(Action("unchanged", name, "not in ailens.yaml" + (
                " (left running; use --prune to stop)" if running else " (stopped)")))
    return actions


def _safe_source(scorer) -> Optional[str]:
    try:
        return scorer.model_dump().get("call_source")
    except Exception:
        return None


def apply(cfg: AilensConfig, generated, actions: List[Action]) -> List[str]:
    import mlflow
    from mlflow.genai.scorers import get_scorer
    exp_id = _experiment_id(cfg)
    if cfg.databricks.trace_location and cfg.databricks.sql_warehouse_id:
        # Monitoring jobs read UC-stored traces through this warehouse.
        mlflow.tracing.set_databricks_monitoring_sql_warehouse_id(cfg.databricks.sql_warehouse_id, experiment_id=exp_id)
    by_name = {s.name: s for s in generated.SCORERS}
    done: List[str] = []
    for a in actions:
        if a.kind in ("register", "replace-code"):
            # On Databricks, register() of an existing name upserts: it stores the new code as a
            # new scorer version and keeps the old versions (audit trail of which prompt scored
            # what). start() then applies the sampling from ailens.yaml.
            by_name[a.metric].register(name=a.metric, experiment_id=exp_id).start(
                name=a.metric, experiment_id=exp_id, sampling_config=_sampling(cfg, a.metric))
        elif a.kind == "update-sampling":
            get_scorer(name=a.metric, experiment_id=exp_id).update(
                name=a.metric, experiment_id=exp_id, sampling_config=_sampling(cfg, a.metric))
        elif a.kind == "stop":
            get_scorer(name=a.metric, experiment_id=exp_id).stop(name=a.metric, experiment_id=exp_id)
        else:
            continue
        done.append(f"{a.kind}: {a.metric}")
    return done


def stop_all(cfg: AilensConfig) -> List[str]:
    """Emergency off switch: stop every scorer on the experiment (they stay registered)."""
    from mlflow.genai.scorers import list_scorers
    exp_id = _experiment_id(cfg)
    stopped = []
    for s in list_scorers(experiment_id=exp_id):
        s.stop(name=s.name, experiment_id=exp_id)
        stopped.append(s.name)
    return stopped
