"""Score traces that already exist (offline evaluation, CI gates, re-scoring after a prompt change).

Runs the SAME generated scorers that production monitoring runs, through mlflow.genai.evaluate,
so offline, CI and live numbers are comparable. Results are attached to each trace and summarised
in an MLflow evaluation run.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

from ailens_databricks.config import AilensConfig


REVIEW_COPY_TAG = "ailens.source_trace_id"


def activate(cfg: AilensConfig):
    """Point MLflow at the app's experiment and make it the ACTIVE one: labeling sessions,
    search by run and evaluation runs all use the active experiment."""
    import os
    import mlflow
    mlflow.set_tracking_uri(cfg.databricks.tracking_uri)
    if cfg.databricks.sql_warehouse_id:
        # Reading Unity Catalog traces goes through a SQL warehouse (env var replaces the
        # deprecated search_traces(sql_warehouse_id=...) argument).
        os.environ.setdefault("MLFLOW_TRACING_SQL_WAREHOUSE_ID", cfg.databricks.sql_warehouse_id)
    exp = mlflow.get_experiment_by_name(cfg.databricks.experiment)
    if exp is None:
        raise RuntimeError(f"experiment {cfg.databricks.experiment} not found")
    mlflow.set_experiment(experiment_id=exp.experiment_id)
    return exp


def find_traces(cfg: AilensConfig, *, filter_string: Optional[str] = None, max_results: int = 100,
                include_spans: bool = True):
    """Recent traces of the app, newest first. Copies made for human review (Databricks clones
    Unity Catalog traces into the experiment when they are added to a labeling session) are left
    out, so they are never scored or queued twice."""
    import mlflow
    exp = activate(cfg)
    traces = mlflow.search_traces(
        locations=[exp.experiment_id], filter_string=filter_string or cfg.monitoring_filter,
        max_results=max_results, order_by=["timestamp_ms DESC"], return_type="list",
        include_spans=include_spans,
    )
    return [t for t in traces
            if (t.info.tags or {}).get(REVIEW_COPY_TAG, t.info.trace_id) == t.info.trace_id]


def select_scorers(generated, metrics: Optional[List[str]] = None):
    scorers = list(generated.SCORERS)
    if metrics:
        wanted = set(metrics)
        unknown = wanted - {s.name for s in scorers}
        if unknown:
            raise ValueError(f"unknown metric(s): {sorted(unknown)}")
        scorers = [s for s in scorers if s.name in wanted]
    return scorers


VERSION_KEY = "ailens.check_version"
SESSION_KEY = "mlflow.trace.session"
TURNS_KEY = "ailens.session_turns"


def _version(generated, name: str) -> Optional[str]:
    return (getattr(generated, "METRICS", {}).get(name) or {}).get("version")


def is_session_scorer(scorer) -> bool:
    return bool(getattr(scorer, "is_session_level_scorer", False))


def _scores(trace, name: str):
    """AI Lens's own valid, error-free scores for check `name` on the trace (not people's labels)."""
    out = []
    for a in (getattr(trace.info, "assessments", None) or []):
        if a.name != name or getattr(a, "feedback", None) is None or getattr(a, "valid", True) is False:
            continue
        if getattr(a, "error", None) is not None:
            continue
        if str(getattr(getattr(a, "source", None), "source_type", "")).upper() == "HUMAN":
            continue
        out.append(a)
    return out


def already_scored(trace, name: str, version: Optional[str], turns: Optional[int] = None) -> bool:
    """True when this exact version of the check already scored the trace (for a conversation
    check: the conversation's first trace, with the same number of messages). Scores made before
    versions were recorded count as done when they came from AI Lens (they carry metric_type)."""
    for a in _scores(trace, name):
        meta = getattr(a, "metadata", None) or {}
        v = meta.get(VERSION_KEY)
        if v is None and "metric_type" not in meta:
            continue
        if v is not None and version is not None and v != version:
            continue
        if turns is not None and meta.get(TURNS_KEY) not in (None, str(turns)):
            continue      # the conversation has grown since it was scored
        return True
    return False


def sample_rate(generated, name: str) -> float:
    return float((getattr(generated, "METRICS", {}).get(name) or {}).get("sample_rate", 1.0))


def in_sample(key: str, rate: float) -> bool:
    """True for about `rate` of all keys (trace or conversation ids), and always the SAME ones:
    a daily backfill sees yesterday's traces again, so a random draw would give a trace left out
    today a new chance tomorrow and the real share would creep above the rate. Checks with the same
    rate pick the same traces, so a sampled trace gets every judge."""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16) / float(16 ** 16) < rate


def plan_traces(traces, generated, scorers, *, rescore: bool = False, sample: bool = False):
    """Which request checks each trace still needs: {check names: [traces]} and how many traces
    were skipped because every check already scored them (or, with `sample`, left them out)."""
    groups: Dict[tuple, list] = {}
    skipped = 0
    for t in traces:
        need = tuple(s.name for s in scorers
                     if (not sample or in_sample(t.info.trace_id, sample_rate(generated, s.name)))
                     and (rescore or not already_scored(t, s.name, _version(generated, s.name))))
        if need:
            groups.setdefault(need, []).append(t)
        else:
            skipped += 1
    return groups, skipped


def session_of(trace) -> Optional[str]:
    return (getattr(trace.info, "trace_metadata", None) or {}).get(SESSION_KEY)


def complete_sessions(cfg: AilensConfig, traces, max_sessions: int = 200) -> Dict[str, list]:
    """Every trace of each conversation that one of `traces` belongs to (a conversation check
    must see the whole chat, not only the messages that happened to be picked)."""
    import mlflow
    exp = activate(cfg)
    out: Dict[str, list] = {}
    for sid in list(dict.fromkeys(s for s in (session_of(t) for t in traces) if s))[:max_sessions]:
        if "'" in sid:
            continue
        found = mlflow.search_traces(
            locations=[exp.experiment_id], filter_string=f"metadata.`{SESSION_KEY}` = '{sid}'",
            max_results=500, return_type="list", include_spans=True)
        found = [t for t in found if (t.info.tags or {}).get(REVIEW_COPY_TAG, t.info.trace_id) == t.info.trace_id]
        if found:
            out[sid] = sorted(found, key=lambda t: getattr(t.info, "timestamp_ms", 0) or 0)
    return out


def plan_sessions(sessions: Dict[str, list], generated, scorers, *, rescore: bool = False,
                  sample: bool = False):
    """Which conversations each conversation check still needs: {check names: [session ids]}."""
    groups: Dict[tuple, list] = {}
    skipped = 0
    for sid, turns in sessions.items():
        long_enough = [s for s in scorers if len(turns) >= _min_turns(generated, s.name)]
        if not long_enough:
            continue      # too short for every conversation check (e.g. a one-message chat)
        need = tuple(s.name for s in long_enough
                     if (not sample or in_sample(sid, sample_rate(generated, s.name)))
                     and (rescore or not already_scored(turns[0], s.name, _version(generated, s.name), len(turns))))
        if need:
            groups.setdefault(need, []).append(sid)
        else:
            skipped += 1
    return groups, skipped


def _min_turns(generated, name: str) -> int:
    return int((getattr(generated, "METRICS", {}).get(name) or {}).get("min_turns") or 1)


def plan(cfg: AilensConfig, generated, traces, metrics: Optional[List[str]] = None, *, rescore: bool = False,
         sample: bool = False):
    """The scoring work for `traces`, without running anything: what is new and what is skipped.
    `sample`: each check runs only on its sample_rate share of the traces (as monitoring does)."""
    scorers = select_scorers(generated, metrics)
    per_request = [s for s in scorers if not is_session_scorer(s)]
    per_chat = [s for s in scorers if is_session_scorer(s)]
    trace_groups, skipped = (plan_traces(traces, generated, per_request, rescore=rescore, sample=sample)
                             if per_request else ({}, 0))
    sessions = complete_sessions(cfg, traces) if per_chat else {}
    session_groups, chats_skipped = (plan_sessions(sessions, generated, per_chat, rescore=rescore, sample=sample)
                                     if per_chat else ({}, 0))
    short = sum(1 for turns in sessions.values()
                if per_chat and all(len(turns) < _min_turns(generated, s.name) for s in per_chat))
    sampled = [s for s in per_request if sample and sample_rate(generated, s.name) < 1.0]
    out_of_sample = sum(1 for t in traces
                        if any(not in_sample(t.info.trace_id, sample_rate(generated, s.name)) for s in sampled))
    return {"trace_groups": trace_groups, "skipped": skipped, "sessions": sessions,
            "session_groups": session_groups, "sessions_skipped": chats_skipped, "sessions_short": short,
            "no_session": sum(1 for t in traces if not session_of(t)) if per_chat else 0,
            "out_of_sample": out_of_sample}


def run(cfg: AilensConfig, generated, *, filter_string: Optional[str] = None, max_results: int = 100,
        metrics: Optional[List[str]] = None, traces=None, rescore: bool = False,
        work: Optional[dict] = None, sample: bool = False) -> Dict[str, float]:
    """Score `traces` with every selected check that has not scored them yet (`rescore` scores
    again). Request checks run on the traces; conversation checks run on whole conversations."""
    import mlflow
    traces = traces if traces is not None else find_traces(cfg, filter_string=filter_string, max_results=max_results)
    LAST.clear()
    LAST.update(run_id=None, run_ids=[], saved=0, traces=0, errors=[], skipped=0, sessions=0, sessions_skipped=0)
    if not traces:
        return {}
    work = work or plan(cfg, generated, traces, metrics, rescore=rescore, sample=sample)
    LAST.update(skipped=work["skipped"], sessions_skipped=work["sessions_skipped"])
    by_name = {s.name: s for s in select_scorers(generated, metrics)}
    jobs = [(names, group) for names, group in work["trace_groups"].items()]
    jobs += [(names, [t for sid in sids for t in work["sessions"][sid]])
             for names, sids in work["session_groups"].items()]
    activate(cfg)
    totals: Dict[str, List[tuple]] = {}
    scored_traces: Dict[str, object] = {}
    for names, data in jobs:
        result = mlflow.genai.evaluate(data=data, scorers=[by_name[n] for n in names])
        run_id = getattr(result, "run_id", None)
        # MLflow only WARNS when it cannot save the scores on the traces (e.g. a refused login) and
        # still reports success. Check what actually landed, so a failed save is never taken for
        # done, and collect each check's error message so a failure says why.
        saved, errors = check_saved(data, run_id)
        LAST["run_ids"].append(run_id)
        LAST["run_id"] = run_id
        LAST["saved"] += saved
        LAST["errors"] += errors
        for t in data:
            scored_traces[t.info.trace_id] = t
        for k, v in (result.metrics or {}).items():
            if isinstance(v, (int, float)):
                totals.setdefault(k, []).append((float(v), len(data)))
    LAST["traces"] = len(scored_traces)
    LAST["sessions"] = sum(len(sids) for sids in work["session_groups"].values())
    # One run per group of traces that needs the same checks; averages are combined by trace count.
    out = {k: sum(v * n for v, n in vals) / sum(n for _, n in vals) for k, vals in totals.items()}
    if out and LAST["saved"] == 0:
        raise ScoresNotSaved(out, LAST["run_id"], LAST["traces"])
    return out


# What the last run() did: run_id(s), saved (traces with at least one new score), traces scored,
# errors [(trace_id, check, message)], skipped (traces every check had already scored),
# sessions / sessions_skipped (conversations) - read by the command line to report honestly.
LAST: Dict[str, object] = {}


class ScoresNotSaved(RuntimeError):
    """The checks ran but none of their scores reached the traces."""

    def __init__(self, metrics: Dict[str, float], run_id: Optional[str], n_traces: int):
        self.metrics, self.run_id = metrics, run_id
        super().__init__(
            f"the checks ran (averages are in run {run_id}) but their scores were NOT saved on any of the "
            f"{n_traces} traces - Databricks refused the save (see the warning above, usually 401). "
            "Fix the login (databricks auth login --profile <name>; if the token refresh keeps failing, "
            "use a personal-access-token profile) and run backfill again.")


def saved_on(traces, run_id: Optional[str]) -> int:
    """How many of `traces` now carry at least one score from evaluation run `run_id`."""
    return check_saved(traces, run_id)[0]


def check_saved(traces, run_id: Optional[str]):
    """(traces carrying at least one score from run `run_id`, [(trace_id, check, error message)])."""
    import mlflow
    if not run_id:
        return len(traces), []      # nothing to check against; do not invent a failure
    n, errors = 0, []
    for t in traces:
        fresh = mlflow.get_trace(t.info.trace_id)
        mine = [a for a in ((getattr(fresh.info, "assessments", None) or []) if fresh is not None else [])
                if (getattr(a, "metadata", None) or {}).get("mlflow.assessment.sourceRunId") == run_id]
        if mine:
            n += 1
        for a in mine:
            err = getattr(a, "error", None)
            if err is not None:
                msg = getattr(err, "error_message", None) or getattr(err, "error_code", None) or str(err)
                errors.append((t.info.trace_id, a.name, str(msg)))
    return n, errors


def gate(metrics: Dict[str, float], thresholds: Dict[str, float]) -> List[str]:
    """CI gate: returns the failures, e.g. {'sql_safety/mean': 1.0} -> ['sql_safety/mean=0.98 < 1.0']."""
    failures = []
    for key, minimum in thresholds.items():
        k = key if "/" in key else f"{key}/mean"
        value = metrics.get(k)
        if value is None:
            failures.append(f"{k} missing (no applicable traces?)")
        elif value < minimum:
            failures.append(f"{k}={value:.3f} < {minimum}")
    return failures
