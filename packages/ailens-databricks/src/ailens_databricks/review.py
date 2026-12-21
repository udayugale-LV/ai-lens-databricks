"""Human-in-the-loop false-positive review (AI Lens "Tier 3 - Judge Disagreement Review").

queue   - find traces where a judge scored a metric below the review threshold and add them to
          one Databricks labeling session per metric (the reviewer works in the Review App).
harvest - read the reviewers' verdicts back, pair each with the judge score it reviewed, store
          them in a Unity Catalog table (`ailens_reviews`) and report the false-alarm rate per
          metric. Those rows are the calibration set for improving the judges (AI Lens Tier 5).

Reviewer question per metric (one label schema per metric so verdicts never mix):
  "The judge scored this <metric> = <score>. Is the judge right?"
     Real issue  |  False alarm  |  Unsure      + free-text comment
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from ailens_databricks.config import AilensConfig

REAL, FALSE_ALARM, UNSURE = "Real issue (judge is right)", "False alarm (judge is wrong)", "Unsure"
OPTIONS = [REAL, FALSE_ALARM, UNSURE]


def schema_name(metric: str) -> str:
    return "ailens_verdict_" + re.sub(r"[^0-9a-zA-Z_]", "_", metric).lower()


def session_name(cfg: AilensConfig, metric: str) -> str:
    return f"ailens-review-{cfg.app}-{metric}"


@dataclass
class Candidate:
    trace_id: str
    metric: str
    score: float
    rationale: str
    item: str
    judge_model: str
    prompt_sha: str
    span_id: str = ""      # the judged step occurrence (from the judge's metadata)


# Tags written on every trace sent to review. Databricks CLONES a trace that is not stored in
# this experiment (the Unity Catalog case) when it is added to a labeling session: the copy gets a
# new ID and keeps user tags but NOT assessments. These tags carry the original ID and the judge's
# verdict onto the copy, so the reviewer sees why it was flagged and harvest can link back.
TAG_SOURCE = "ailens.source_trace_id"      # same key backfill.find_traces uses to skip copies
TAG_METRIC = "ailens.review.metric"
TAG_SCORE = "ailens.review.judge_score"
TAG_RATIONALE = "ailens.review.judge_rationale"
TAG_ITEM = "ailens.review.item"
TAG_MODEL = "ailens.review.judge_model"
TAG_PROMPT = "ailens.review.prompt_sha"


def _assessments(trace) -> list:
    return list(getattr(trace.info, "assessments", None) or [])


def _source_type(a) -> str:
    src = getattr(a, "source", None)
    return str(getattr(src, "source_type", "") or "").upper()


def _is_valid(a) -> bool:
    # An assessment a human has overridden in the UI is kept but marked valid=False.
    return getattr(a, "valid", True) is not False


def low_scores(cfg: AilensConfig, traces, metric: str) -> List[Candidate]:
    """Lowest-first judge scores below the threshold for one metric (human labels and overridden
    judge scores excluded)."""
    out: List[Candidate] = []
    for t in traces:
        for a in _assessments(t):
            if a.name != metric or _source_type(a) == "HUMAN" or not _is_valid(a):
                continue
            value = getattr(a, "value", None)
            if value is None and getattr(a, "feedback", None) is not None:
                value = a.feedback.value
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value >= cfg.review.threshold:
                continue
            meta = getattr(a, "metadata", None) or {}
            out.append(Candidate(t.info.trace_id, metric, float(value), getattr(a, "rationale", "") or "",
                                 str(meta.get("item", "")), str(meta.get("judge_model", "")),
                                 str(meta.get("prompt_sha", "")), str(meta.get("span_id", ""))))
    out.sort(key=lambda c: c.score)
    return out


def _ensure_schema(metric: str, experiment_id: str):
    """The reviewer question for one metric: the existing one when it is there, else a new one.

    Never overwritten: replacing a question that a review session uses is refused by Databricks
    (400 Bad Request, seen 15 Dec 2026) and would disturb answers already given.
    MLflow takes different arguments per backend (checked in MLflow 3.18.1):
      * Databricks (Review App): identified by name in the ACTIVE experiment; `title` is
        required and `experiment_id` is rejected.
      * any other tracking server: scoped by `experiment_id`; `title` and `overwrite` are rejected.
    """
    import mlflow
    from mlflow.exceptions import MlflowException
    from mlflow.genai.label_schemas import InputCategorical, create_label_schema, get_label_schema
    from mlflow.utils.uri import is_databricks_uri

    on_databricks = is_databricks_uri(mlflow.get_tracking_uri())
    try:
        if on_databricks:
            return get_label_schema(schema_name(metric))
        return get_label_schema(schema_name(metric), experiment_id=experiment_id)
    except MlflowException:
        pass    # not there yet: create it below

    common = dict(
        name=schema_name(metric), type="feedback", input=InputCategorical(options=OPTIONS),
        instruction=(f"An automatic judge gave this trace a low '{metric}' score. The score and the "
                     "judge's reason are on the trace (assessments, or the ailens.review.* tags). Read "
                     "the evaluated step, then say whether the problem is real. Choose 'False alarm' "
                     "if the output was actually fine. Add a short comment."),
        enable_comment=True,
    )
    if on_databricks:
        return create_label_schema(**common, title=f"Is the '{metric}' judge right?", overwrite=False)
    return create_label_schema(**common, experiment_id=experiment_id)


def _is_throttled(exc: Exception) -> bool:
    """Databricks' "slow down" answer (HTTP 429 / RESOURCE_EXHAUSTED), however it is wrapped."""
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) == 429:
        return True
    text = str(exc)
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "Too Many Requests" in text


def _retry(fn, *args, attempts: int = 6, first_wait: float = 2.0, **kwargs):
    """Call `fn`, waiting and trying again when Databricks throttles the Review App API.

    The labeling-session API answers 429 to bursts of calls (seen on the daily job, 18 Dec 2026).
    Waits 2, 4, 8, 16, 32 s (plus a little jitter), about a minute in all, then gives up and raises.
    Any other error is raised at once."""
    import random
    import time
    for attempt in range(attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised unless it is throttling
            if attempt == attempts - 1 or not _is_throttled(exc):
                raise
            time.sleep(first_wait * (2 ** attempt) + random.uniform(0, 1))


# Labeling sessions of the active experiment, listed ONCE per queue() / collect() run. Listing
# them again for every metric fired a burst of calls that Databricks refused with 429.
_sessions: Optional[list] = None


def _reset_sessions() -> None:
    global _sessions
    _sessions = None


def _get_session(cfg: AilensConfig, metric: str, create: bool):
    """The metric's labeling session in the ACTIVE experiment (callers activate the app's)."""
    global _sessions
    from mlflow.genai.labeling import create_labeling_session, get_labeling_sessions
    if _sessions is None:
        _sessions = list(_retry(get_labeling_sessions))
    name = session_name(cfg, metric)
    for s in _sessions:
        if s.name == name:
            return s
    if not create:
        return None
    sess = _retry(create_labeling_session, name=name, assigned_users=cfg.review.reviewers,
                  label_schemas=[schema_name(metric)])
    _sessions.append(sess)
    return sess


def _session_traces(sess) -> list:
    import mlflow
    return _retry(mlflow.search_traces, run_id=sess.mlflow_run_id, return_type="list")


def _source_id(trace) -> str:
    return (trace.info.tags or {}).get(TAG_SOURCE) or trace.info.trace_id


def _for_review(trace, c: Candidate):
    """A copy of the trace carrying the review tags (the caller's object is not modified)."""
    from mlflow.entities import Trace
    t = Trace.from_dict(trace.to_dict())
    t.info.tags.update({
        TAG_SOURCE: c.trace_id, TAG_METRIC: c.metric, TAG_SCORE: str(c.score),
        TAG_RATIONALE: c.rationale[:1000], TAG_ITEM: c.item[:200],
        TAG_MODEL: c.judge_model, TAG_PROMPT: c.prompt_sha,
    })
    return t


def queue(cfg: AilensConfig, traces, *, apply: bool = False,
          links: Optional[Dict[str, str]] = None, golden=None,
          decided: Optional[Dict[str, list]] = None, notes: Optional[List[str]] = None
          ) -> Dict[str, List[Candidate]]:
    """Plan (default) or perform adding low-scored traces to per-metric review sessions.
    `traces` may come without spans; full traces are fetched only when needed.
    When `links` is given, it receives {metric: review session link} for every session used.
    When `golden` (feedback.load_golden) is given, a low score that matches an earlier human
    verdict on a similar question is decided automatically (feedback.py) instead of being sent
    to a person; `decided` receives {metric: [Decision]} and `notes` why a match was not used.
    Traces already decided (by a person or automatically) for a metric are not queued again."""
    import mlflow
    from ailens_databricks import feedback
    from ailens_databricks.backfill import activate
    exp = activate(cfg) if apply else None
    _reset_sessions()
    plan: Dict[str, List[Candidate]] = {}
    tags_of = {t.info.trace_id: (t.info.tags or {}) for t in traces}
    reviewed = {(g.trace_id, g.metric) for g in (golden or [])}   # incl. verdicts not written yet (plan)
    full: Dict[str, object] = {}

    def get_full(tid: str):
        if tid not in full:
            full[tid] = mlflow.get_trace(tid)
        return full[tid]

    for m in cfg.review_metrics():
        by_trace: Dict[str, List[Candidate]] = {}
        for c in low_scores(cfg, traces, m.name):          # lowest first, so insertion order is too
            by_trace.setdefault(c.trace_id, []).append(c)
        picked, auto = [], []
        for tid, cands in by_trace.items():
            tags = tags_of.get(tid, {})
            if tags.get(feedback.AUTO + m.name) or tags.get(feedback.VERDICT + m.name) or (tid, m.name) in reviewed:
                continue                                    # already decided for this metric
            decision = None
            if golden:
                decision, note = feedback.decide_trace(cfg, m, get_full(tid), cands, golden)
                if note and notes is not None:
                    notes.append(note)
            if decision is not None:
                auto.append(decision)
            else:
                picked.append(cands[0])
        picked = picked[: cfg.review.max_per_metric]
        if apply:
            for d in auto:
                feedback.record(d)
        if decided is not None and auto:
            decided[m.name] = auto
        if apply and picked:
            _ensure_schema(m.name, exp.experiment_id)
            sess = _get_session(cfg, m.name, create=True)
            already = {_source_id(t) for t in _session_traces(sess)}
            picked = [c for c in picked if c.trace_id not in already]
            if picked:
                _retry(sess.add_traces, [_for_review(get_full(c.trace_id), c) for c in picked])
            if links is not None:
                url = getattr(sess, "url", None)
                if url:
                    links[m.name] = url
        plan[m.name] = picked
    return plan


@dataclass
class Verdict:
    trace_id: str
    metric: str
    item: str
    judge_score: Optional[float]
    judge_rationale: str
    judge_model: str
    prompt_sha: str
    verdict: str
    reviewer: str
    comment: str
    reviewed_at_ms: int


def collect(cfg: AilensConfig) -> List[Verdict]:
    """Reviewer verdicts, each linked to the ORIGINAL trace and the judge score it reviewed."""
    from ailens_databricks.backfill import activate
    activate(cfg)
    _reset_sessions()
    rows: List[Verdict] = []
    for m in cfg.review_metrics():
        sess = _get_session(cfg, m.name, create=False)
        if sess is None:
            continue
        for t in _session_traces(sess):
            tags = t.info.tags or {}
            judged = [a for a in _assessments(t)
                      if a.name == m.name and _source_type(a) != "HUMAN" and _is_valid(a)]
            if judged:   # trace was linked, not cloned: the judge's assessment is on it
                j = min(judged, key=lambda a: getattr(a, "value", 1.0) or 0.0)
                meta = getattr(j, "metadata", None) or {}
                score, rationale = getattr(j, "value", None), getattr(j, "rationale", "") or ""
                item, model, sha = str(meta.get("item", "")), str(meta.get("judge_model", "")), str(meta.get("prompt_sha", ""))
            else:        # cloned copy: the judge's verdict travelled as tags
                raw = tags.get(TAG_SCORE)
                score = float(raw) if raw not in (None, "") else None
                rationale, item = tags.get(TAG_RATIONALE, ""), tags.get(TAG_ITEM, "")
                model, sha = tags.get(TAG_MODEL, ""), tags.get(TAG_PROMPT, "")
            for h in _assessments(t):
                if h.name != schema_name(m.name) or _source_type(h) != "HUMAN" or not _is_valid(h):
                    continue
                rows.append(Verdict(
                    trace_id=_source_id(t), metric=m.name, item=item, judge_score=score,
                    judge_rationale=rationale, judge_model=model, prompt_sha=sha,
                    verdict=str(getattr(h, "value", "")), reviewer=str(getattr(h.source, "source_id", "")),
                    comment=getattr(h, "rationale", "") or "",
                    reviewed_at_ms=int(getattr(h, "last_update_time_ms", 0) or getattr(h, "create_time_ms", 0) or 0),
                ))
    return rows


def false_alarm_rates(rows: List[Verdict]) -> Dict[str, Dict[str, float]]:
    """Counts per metric. An answer that is not one of OPTIONS (e.g. the options were edited in
    the Review App) is counted as `other`, never silently as Unsure; the CLI warns about it."""
    out: Dict[str, Dict[str, float]] = {}
    bucket = {REAL: "real", FALSE_ALARM: "false_alarm", UNSURE: "unsure"}
    for r in rows:
        d = out.setdefault(r.metric, {"reviewed": 0, "real": 0, "false_alarm": 0, "unsure": 0, "other": 0})
        d["reviewed"] += 1
        d[bucket.get(r.verdict, "other")] += 1
    for d in out.values():
        decided = d["real"] + d["false_alarm"]
        d["false_alarm_rate"] = round(d["false_alarm"] / decided, 3) if decided else 0.0
    return out


def unrecognised(rows: List[Verdict]) -> List[Verdict]:
    return [r for r in rows if r.verdict not in OPTIONS]


REVIEW_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS {table} (
  app STRING, environment STRING, trace_id STRING, metric STRING, item STRING,
  judge_score DOUBLE, judge_rationale STRING, judge_model STRING, prompt_sha STRING,
  verdict STRING, reviewer STRING, comment STRING, reviewed_at TIMESTAMP, harvested_at TIMESTAMP
) COMMENT 'AI Lens human verdicts on low judge scores (false-positive review)'
"""

_MERGE = """
MERGE INTO {table} t
USING (SELECT :app app, :environment environment, :trace_id trace_id, :metric metric, :item item,
              CAST(:judge_score AS DOUBLE) judge_score, :judge_rationale judge_rationale,
              :judge_model judge_model, :prompt_sha prompt_sha, :verdict verdict, :reviewer reviewer,
              :comment comment, timestamp_millis(CAST(:reviewed_at_ms AS BIGINT)) reviewed_at) s
ON t.app = s.app AND t.trace_id = s.trace_id AND t.metric = s.metric AND t.reviewer = s.reviewer
WHEN MATCHED THEN UPDATE SET t.verdict = s.verdict, t.comment = s.comment, t.reviewed_at = s.reviewed_at,
                             t.harvested_at = current_timestamp()
WHEN NOT MATCHED THEN INSERT (app, environment, trace_id, metric, item, judge_score, judge_rationale,
  judge_model, prompt_sha, verdict, reviewer, comment, reviewed_at, harvested_at)
  VALUES (s.app, s.environment, s.trace_id, s.metric, s.item, s.judge_score, s.judge_rationale,
  s.judge_model, s.prompt_sha, s.verdict, s.reviewer, s.comment, s.reviewed_at, current_timestamp())
"""

_TABLE_RE = re.compile(r"^[A-Za-z0-9_`]+\.[A-Za-z0-9_`]+\.[A-Za-z0-9_`]+$")


def write_to_uc(cfg: AilensConfig, rows: List[Verdict]) -> int:
    """Upsert verdicts into the UC review table. Values are bound as parameters, never formatted
    into SQL; only the table name (validated) is."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.sql import StatementParameterListItem as P

    table = cfg.databricks.resolved_review_table()
    if not table or not _TABLE_RE.match(table):
        raise ValueError("set databricks.review_table (catalog.schema.table) or databricks.trace_location")
    if not cfg.databricks.sql_warehouse_id:
        raise ValueError("databricks.sql_warehouse_id is required to write review results")
    w = WorkspaceClient(profile=cfg.databricks.profile) if cfg.databricks.profile else WorkspaceClient()

    def run(sql: str, params=None):
        import time
        res = w.statement_execution.execute_statement(
            statement=sql, warehouse_id=cfg.databricks.sql_warehouse_id, parameters=params, wait_timeout="50s")
        state = res.status.state.value if res.status and res.status.state else "UNKNOWN"
        deadline = time.time() + 600   # a stopped (non-serverless) warehouse can take minutes to start
        while state in ("PENDING", "RUNNING") and time.time() < deadline:
            time.sleep(5)
            res = w.statement_execution.get_statement(res.statement_id)
            state = res.status.state.value if res.status and res.status.state else "UNKNOWN"
        if state != "SUCCEEDED":
            raise RuntimeError(f"SQL {state}: {getattr(res.status.error, 'message', '')}")

    run(REVIEW_TABLE_DDL.format(table=table))
    for r in rows:
        run(_MERGE.format(table=table), [
            P(name="app", value=cfg.app), P(name="environment", value=cfg.environment),
            P(name="trace_id", value=r.trace_id), P(name="metric", value=r.metric), P(name="item", value=r.item),
            P(name="judge_score", value=None if r.judge_score is None else str(r.judge_score)),
            P(name="judge_rationale", value=r.judge_rationale[:4000]), P(name="judge_model", value=r.judge_model),
            P(name="prompt_sha", value=r.prompt_sha), P(name="verdict", value=r.verdict),
            P(name="reviewer", value=r.reviewer), P(name="comment", value=r.comment[:4000]),
            P(name="reviewed_at_ms", value=str(r.reviewed_at_ms)),
        ])
    return len(rows)
