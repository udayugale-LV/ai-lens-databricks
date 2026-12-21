"""The golden set as an MLflow evaluation dataset (experiment > Datasets).

The golden set itself lives on the traces (tag ``ailens.golden`` and ``ailens.verdict.<metric>``,
see feedback.py). This copies it into an evaluation dataset linked to the app's experiment, so it
can be browsed under Datasets and used with ``mlflow.genai.evaluate``:

  one record per golden question
    inputs:        {"question": "..."}
    expectations:  {"human_verdict:<metric>": "real_issue" | "false_alarm", ...}   one per metric
                   + expected_facts / expected_response when the golden answer key gave the trace one
                   + golden_source_traces: the trace IDs the verdicts came from

Records are merged by their inputs, so running it again updates a question's record (a new
verdict, a changed one) instead of adding a second copy. On Databricks the dataset is a Unity
Catalog table, by default ``<catalog>.<schema>.<app>_golden_set`` next to the review table.
Nothing is deleted from the dataset: a verdict removed from a trace stays until edited there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ailens_databricks.config import AilensConfig

EXPECTED = ("expected_facts", "expected_response")    # golden answer key (golden_answers.py)


@dataclass
class Record:
    question: str
    verdicts: Dict[str, str] = field(default_factory=dict)     # metric -> real_issue | false_alarm
    expected: Dict[str, object] = field(default_factory=dict)  # expected_facts / expected_response
    traces: List[str] = field(default_factory=list)

    def as_mlflow(self) -> dict:
        exp: Dict[str, object] = {f"human_verdict:{m}": v for m, v in sorted(self.verdicts.items())}
        exp.update(self.expected)
        exp["golden_source_traces"] = sorted(set(self.traces))
        return {"inputs": {"question": self.question}, "expectations": exp}


def dataset_name(cfg: AilensConfig, override: Optional[str] = None) -> str:
    """UC table name on Databricks: next to the review table; plain name elsewhere."""
    if override:
        return override
    table = cfg.databricks.resolved_review_table()
    if table and table.count(".") == 2:
        catalog, schema, _ = table.split(".")
        return f"{catalog}.{schema}.{cfg.app}_golden_set"
    return f"{cfg.app}_golden_set"


def _expected_on(trace) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for a in list(getattr(trace.info, "assessments", None) or []):
        if a.name in EXPECTED and getattr(a, "valid", True) is not False:
            value = getattr(getattr(a, "expectation", None), "value", None)
            out[a.name] = value if value is not None else getattr(a, "value", None)
    return out


def build(cfg: AilensConfig, golden=None, get_trace=None) -> List[Record]:
    """One record per golden question. `golden` defaults to feedback.load_golden(cfg); a golden
    trace whose question could not be read is left out (it has nothing to key the record on)."""
    from ailens_databricks import feedback
    if golden is None:
        golden = feedback.load_golden(cfg)
    if get_trace is None:
        import mlflow
        get_trace = mlflow.get_trace
    records: Dict[str, Record] = {}
    seen_traces: Dict[str, Dict[str, object]] = {}
    for g in sorted(golden, key=lambda g: (g.reviewed_at, g.trace_id)):   # later verdicts win
        q = (g.question or "").strip()
        if not q:
            continue
        r = records.setdefault(q, Record(question=q))
        r.verdicts[g.metric] = g.verdict
        r.traces.append(g.trace_id)
        if g.trace_id not in seen_traces:
            try:
                seen_traces[g.trace_id] = _expected_on(get_trace(g.trace_id))
            except Exception:                                # expected answers are optional
                seen_traces[g.trace_id] = {}
        for k, v in seen_traces[g.trace_id].items():
            r.expected.setdefault(k, v)
    return list(records.values())


def _open_or_create(name: str, experiment_id: str):
    from mlflow.genai.datasets import create_dataset, get_dataset
    try:
        return get_dataset(name=name), False
    except Exception:                                        # not there yet
        return create_dataset(name=name, experiment_id=experiment_id), True


def sync(cfg: AilensConfig, *, apply: bool = False, name: Optional[str] = None, golden=None):
    """Plan (default) or write the golden set into the evaluation dataset.
    Returns (dataset name, records, created: bool | None when only planned)."""
    from ailens_databricks.backfill import activate
    from ailens_databricks.review import _retry
    exp = activate(cfg)
    target = dataset_name(cfg, name)
    records = build(cfg, golden)
    if not apply or not records:
        return target, records, None
    ds, created = _retry(_open_or_create, target, exp.experiment_id)
    _retry(ds.merge_records, [r.as_mlflow() for r in records])
    return target, records, created
