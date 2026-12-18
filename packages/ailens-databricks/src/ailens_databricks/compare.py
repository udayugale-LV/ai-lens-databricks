"""Compare judge models (e.g. Claude vs Gemini vs Databricks-hosted) on the same traces.

For each judge metric and each candidate model, re-run the judge on the same spans and report:
  mean score, error rate, average latency, agreement with the default judge and - when human
  verdicts exist from `ailens review harvest` - agreement with the humans, which is the number
  that matters: a good judge says "problem" when reviewers confirmed a real issue and "fine" when
  they marked a false alarm.

Nothing is written to traces; results go to a CSV. Every row is a paid model call, so the CLI
prints the call count and asks for --yes before running.
"""
from __future__ import annotations

import csv
import time
from typing import Dict, Iterable, List, Optional

from ailens_databricks.compiler import metric_params
from ailens_databricks.config import AilensConfig
from ailens_databricks.scorer_bodies import span_prompt_judge


def count_calls(cfg: AilensConfig, traces, models: List[str], metrics: Optional[List[str]] = None) -> int:
    n = 0
    for m in cfg.judge_metrics():
        if metrics and m.name not in metrics:
            continue
        for t in traces:
            n += sum(1 for s in t.data.spans if s.name == m.params["span"])
    return n * len(models)


def run(cfg: AilensConfig, traces, models: List[str], *, metrics: Optional[List[str]] = None,
        human: Optional[Dict[tuple, str]] = None, out_csv: Optional[str] = None) -> List[dict]:
    """`human` maps (trace_id, metric) -> verdict string from review.collect()."""
    from ailens_databricks.review import FALSE_ALARM, REAL
    rows: List[dict] = []
    for m in cfg.judge_metrics():
        if metrics and m.name not in metrics:
            continue
        base = metric_params(cfg, m)
        base["emit_pass_flag"] = False
        for model in models:
            params = {**base, "model": model}
            for t in traces:
                start = time.time()
                fbs = span_prompt_judge(t, params)
                elapsed = (time.time() - start) / max(len(fbs), 1)
                for fb in fbs:
                    rows.append({
                        "metric": m.name, "model": model, "trace_id": t.info.trace_id,
                        "occurrence": (fb.metadata or {}).get("occurrence", ""),
                        "item": (fb.metadata or {}).get("item", ""),
                        "score": None if fb.error else fb.value,
                        "error": str(fb.error.error_message if hasattr(fb.error, "error_message") else fb.error) if fb.error else "",
                        "latency_s": round(elapsed, 2), "rationale": fb.rationale or "",
                        "human": (human or {}).get((t.info.trace_id, m.name), ""),
                    })
    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["metric"])
            w.writeheader()
            w.writerows(rows)
    return rows


def summarize(rows: Iterable[dict], default_model: str, threshold: float = 1.0) -> List[dict]:
    from ailens_databricks.review import FALSE_ALARM, REAL
    rows = list(rows)
    ref = {(r["metric"], r["trace_id"], r["occurrence"]): r["score"] for r in rows if r["model"] == default_model}
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        groups.setdefault((r["metric"], r["model"]), []).append(r)
    out = []
    for (metric, model), rs in sorted(groups.items()):
        scored = [r for r in rs if r["score"] is not None]
        agree_ref = [r for r in scored if ref.get((metric, r["trace_id"], r["occurrence"])) is not None]
        humans = [r for r in scored if r["human"] in (REAL, FALSE_ALARM)]
        out.append({
            "metric": metric, "model": model, "n": len(rs),
            "mean_score": round(sum(r["score"] for r in scored) / len(scored), 3) if scored else None,
            "error_rate": round(1 - len(scored) / len(rs), 3) if rs else None,
            "avg_latency_s": round(sum(r["latency_s"] for r in rs) / len(rs), 2) if rs else None,
            "agree_with_default": round(sum(1 for r in agree_ref if r["score"] == ref[(metric, r["trace_id"], r["occurrence"])]) / len(agree_ref), 3) if agree_ref else None,
            "agree_with_humans": round(sum(
                1 for r in humans
                if (r["human"] == REAL and r["score"] < threshold) or (r["human"] == FALSE_ALARM and r["score"] >= threshold)
            ) / len(humans), 3) if humans else None,
            "human_labelled": len(humans),
        })
    return out
