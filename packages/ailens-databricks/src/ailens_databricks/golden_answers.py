"""Golden answer key: correct answers a person writes ONCE, from the data source itself (never
copied from the app's own answer), for a set of important questions.

`ailens golden-answers` finds traces whose question matches one in the key and attaches the
expected answer to the trace as an MLflow expectation (``expected_facts`` / ``expected_response``).
A ready-made ``Correctness`` check then compares the app's answer with it. That is scoring WITH
golden data; the other judges score the same trace WITHOUT it, so the two can be compared.

Matching is strict, like the human-verdict memory (``feedback.py``): the questions share most
words (``review.reuse.question_min``) and have the same numbers, dates, quoted values and
meaning-changing words. A question that matches two different answers gets none. An expected
answer already on a trace is never changed: if the key was edited since, the trace is listed so
a person decides.

The key file (``golden_answers:`` in ailens.yaml)::

    answers:
      - question: Show total sales by product
        expected_facts:             # and/or expected_response: "..."
          - 6 rows, one per product
          - total sales are summed for each product
        written_by: someone@company.com
        checked_on: 2026-12-16
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import yaml

from ailens_databricks import feedback
from ailens_databricks.config import AilensConfig, ConfigError

SOURCE_ID = "ailens-golden-answers"
NAMES = ("expected_facts", "expected_response")
_PLACEHOLDER = re.compile(r"<[^<>]+>")


@dataclass(frozen=True)
class Answer:
    question: str
    expected_facts: Tuple[str, ...]
    expected_response: str
    written_by: str
    checked_on: str
    q_words: FrozenSet[str]
    q_keys: FrozenSet[str]

    def values(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.expected_facts:
            out["expected_facts"] = list(self.expected_facts)
        if self.expected_response:
            out["expected_response"] = self.expected_response
        return out


@dataclass
class Planned:
    trace_id: str
    question: str            # the trace's question
    answer: Answer
    question_match: float
    status: str              # "add" | "already" | "changed"


def load(path: Path) -> List[Answer]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    items = raw.get("answers") if isinstance(raw, dict) else None
    if items is None:
        raise ConfigError(f"{path}: expected 'answers:' with a list of questions and their expected answers")
    if not isinstance(items, list):
        raise ConfigError(f"{path}: 'answers' must be a list")
    out: List[Answer] = []
    seen: Dict[Tuple[FrozenSet[str], FrozenSet[str]], str] = {}
    for i, item in enumerate(items, 1):
        where = f"{Path(path).name}: answer {i}"
        if not isinstance(item, dict):
            raise ConfigError(f"{where} must be a mapping with question and expected_facts / expected_response")
        q = str(item.get("question") or "").strip()
        if not q:
            raise ConfigError(f"{where} has no question")
        facts = item.get("expected_facts") or []
        if isinstance(facts, str):
            facts = [facts]
        if not isinstance(facts, list):
            raise ConfigError(f"{where}: expected_facts must be a list of short facts")
        facts = tuple(str(f).strip() for f in facts if str(f).strip())
        response = str(item.get("expected_response") or "").strip()
        if not facts and not response:
            raise ConfigError(f"{where} ({q!r}) needs expected_facts or expected_response")
        for text in (q, response, *facts, str(item.get("written_by") or "")):
            if _PLACEHOLDER.search(text):
                raise ConfigError(f"{where} ({q!r}) still has a placeholder {_PLACEHOLDER.search(text).group(0)}: "
                                  "write the real value you checked in the data")
        words, keys = feedback.question_words(q), feedback.question_keys(q)
        if (words, keys) in seen:
            raise ConfigError(f"{where} ({q!r}) is the same question as {seen[(words, keys)]!r}: keep one")
        seen[(words, keys)] = q
        out.append(Answer(q, facts, response, str(item.get("written_by") or "").strip(),
                          str(item.get("checked_on") or "").strip(), words, keys))
    return out


def _existing(trace) -> Dict[str, Any]:
    """Expected answers this key already put on the trace (name -> value)."""
    found: Dict[str, Any] = {}
    for a in list(getattr(trace.info, "assessments", None) or []):
        exp = getattr(a, "expectation", None)
        if exp is None or a.name not in NAMES or getattr(a, "valid", True) is False:
            continue
        if (getattr(a, "metadata", None) or {}).get("added_by") == SOURCE_ID:
            found[a.name] = getattr(exp, "value", None)
    return found


def plan(cfg: AilensConfig, traces, answers: List[Answer]) -> Tuple[List[Planned], List[str]]:
    """Which traces get which expected answer. Returns (planned, notes)."""
    rules = cfg.review.reuse
    planned: List[Planned] = []
    notes: List[str] = []
    for t in traces:
        q = feedback.question_of(t, rules.question_field, rules.question_from)
        if not q.strip():
            continue
        qw, qk = feedback.question_words(q), feedback.question_keys(q)
        hits = [(feedback.overlap(qw, a.q_words), a) for a in answers
                if a.q_keys == qk and feedback.overlap(qw, a.q_words) >= rules.question_min]
        if not hits:
            continue
        if len(hits) > 1:
            notes.append(f"{t.info.trace_id}: question {q[:80]!r} matches {len(hits)} answers in the key "
                         f"({'; '.join(a.question for _, a in hits)}) - none added; make the questions more distinct")
            continue
        score, a = hits[0]
        have = _existing(t)
        status = "add" if not have else ("already" if have == a.values() else "changed")
        planned.append(Planned(t.info.trace_id, q, a, score, status))
    return planned, notes


def apply(planned: List[Planned]) -> List[str]:
    """Attach the expected answers marked "add". Returns warnings."""
    import mlflow
    from mlflow.entities import AssessmentSource
    warnings: List[str] = []
    for p in planned:
        if p.status != "add":
            continue
        for name, value in p.answer.values().items():
            try:
                mlflow.log_expectation(
                    trace_id=p.trace_id, name=name, value=value,
                    source=AssessmentSource(source_type="HUMAN", source_id=p.answer.written_by or SOURCE_ID),
                    metadata={"added_by": SOURCE_ID, "golden_question": p.answer.question[:500],
                              "question_match": f"{p.question_match:.0%}", "checked_on": p.answer.checked_on})
            except Exception as exc:
                warnings.append(f"{p.trace_id}: {name} not added ({type(exc).__name__}: {str(exc)[:200]})")
    return warnings
