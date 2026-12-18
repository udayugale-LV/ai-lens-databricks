"""Human-verdict memory: reuse earlier human review decisions on similar questions.

After a person reviews a low judge score in the Review App ("Real issue" or "False alarm"), the
verdict is written onto the ORIGINAL trace in Databricks as tags (plus an MLflow expectation).
Those traces are the app's golden set. Later, when a judge gives a low score on a similar
question, AI Lens applies the earlier verdict: a false alarm counts as a pass, a real issue as a
fail. The decision and its evidence are recorded on the new trace (`final:<metric>`), and the
trace is not sent to a person again.

An earlier verdict is reused only when ALL of these hold. Each rule closes a way in which a
human answer about one trace could be wrong for another:

1. Same check (metric) and same rubric version (prompt_sha): the person judged THIS judge.
2. The questions share most of their words (``review.reuse.question_min``, default 0.8),
   after filler words ("show me", "chart", ...) are dropped and plurals folded.
3. The questions have the same numbers, dates, quoted values and meaning-changing words
   (total/average, top/bottom, last/next, monthly/weekly, not/without, month names, ...).
4. The agent produced much the same work: the fields the rubric shows the judge
   (``{{output.*}}``) share most of their words (``review.reuse.content_min``, default 0.7)
   and have the same numbers and quoted values (so '2023' vs '2024' or 30 vs 365 never match).
5. The judge complains no more strongly than in the reviewed case: a false alarm is reused
   only if the new score is not lower; a real issue only if the new score is not higher.
6. The matching earlier verdicts agree. If they disagree, a person decides.

Anything that does not pass every rule goes to a person, exactly as before.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from ailens_databricks.config import AilensConfig, MetricSpec

# ---- tags --------------------------------------------------------------------------------------
GOLDEN = "ailens.golden"                    # "true" on every trace with a human verdict
VERDICT = "ailens.verdict."                 # + metric -> real_issue | false_alarm
VERDICT_BY = "ailens.verdict_by."           # + metric -> reviewer
VERDICT_AT = "ailens.verdict_at."           # + metric -> YYYY-MM-DD
VERDICT_SCORE = "ailens.verdict_score."     # + metric -> the judge score the person reviewed
VERDICT_SPAN = "ailens.verdict_span."       # + metric -> the judged step occurrence
VERDICT_PROMPT = "ailens.verdict_prompt."   # + metric -> rubric version (prompt_sha)
AUTO = "ailens.auto."                       # + metric -> verdict applied automatically
AUTO_FROM = "ailens.auto_from."             # + metric -> the golden trace it came from

REAL_ISSUE, FALSE_ALARM = "real_issue", "false_alarm"
FINAL_PREFIX = "final:"                     # assessment name on auto-decided traces
SOURCE_ID = "ailens-review-memory"


def verdict_code(answer: str) -> Optional[str]:
    """Review App answer -> stored code; Unsure and unknown answers are not reusable."""
    from ailens_databricks import review
    return {review.REAL: REAL_ISSUE, review.FALSE_ALARM: FALSE_ALARM}.get(answer)


# ---- text --------------------------------------------------------------------------------------
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
# A quote opens only at the start or after a space/=/(/, and closes before a space, bracket or
# punctuation, so apostrophes ("product's", "don't") are not read as quoted values.
_SINGLE = re.compile(r"(?:^|(?<=[\s=(,]))'([^'\n]{1,100})'(?=$|[\s),;.?!])")
_DOUBLE = re.compile(r"(?:^|(?<=[\s=(,]))\"([^\"\n]{1,100})\"(?=$|[\s),;.?!])")


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _norm(words: Iterable[str]) -> FrozenSet[str]:
    return frozenset(_stem(w) for w in words)


FILLER = _norm("""a an the of for by per in on at to and or with from as into using use show me
give please display list what which how is are was were be can could would you i we our my your
get find tell about want need see view chart charts graph plot plots visual visualize visualise
visualization create make build generate draw provide do does it its that there their them each
every across""".split())

KEY_WORDS = _norm("""total sum average avg mean median count number min minimum max maximum
percent percentage share ratio rate growth change distinct unique top bottom highest lowest best
worst most least largest smallest first last rank today yesterday tomorrow day daily week weekly
month monthly quarter quarterly year yearly annual annually hour hourly ytd mtd qtd past previous
prior next current this recent latest since before after between not no without exclude excluding
except only vs versus compare ascending descending asc desc january february march april june july
august september october november december jan feb mar apr jun jul aug sep sept oct nov dec""".split())


def _tokens(text: str) -> List[str]:
    return [_stem(w) for w in _TOKEN.findall((text or "").lower())]


def question_words(text: str) -> FrozenSet[str]:
    return frozenset(w for w in _tokens(text) if w not in FILLER)


def question_keys(text: str) -> FrozenSet[str]:
    """Terms that must be identical: numbers, quoted values, meaning-changing words."""
    text = text or ""
    quoted = {"q:" + m.group(1).strip().lower() for rx in (_SINGLE, _DOUBLE) for m in rx.finditer(text)}
    return frozenset(quoted | {w for w in _tokens(text) if _NUMBER.match(w) or w in KEY_WORDS})


def content_words(text: str) -> FrozenSet[str]:
    return frozenset(_tokens(text))


def content_keys(text: str) -> FrozenSet[str]:
    """Numbers and single-quoted values (SQL literals) in the judged work. Double quotes are not
    used: the work is JSON, where every string is double-quoted."""
    text = text or ""
    quoted = {"q:" + m.group(1).strip().lower() for m in _SINGLE.finditer(text)}
    return frozenset(quoted | {w for w in _tokens(text) if _NUMBER.match(w)})


def overlap(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    """Share of words both have (Jaccard). Nothing to compare = no evidence = 0."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---- reading a trace ---------------------------------------------------------------------------
_OUTPUT_VAR = re.compile(r"\{\{\s*output\.([A-Za-z0-9_.\[\]-]+)\s*\}\}")
_QUESTION_KEYS = ("question", "user_query", "query", "input", "prompt", "message")
_fields_cache: Dict[str, List[str]] = {}


def rubric_output_fields(metric: MetricSpec) -> List[str]:
    """The output fields the rubric shows the judge, e.g. ['sql_query', 'tables_used']."""
    pf = metric.params.get("prompt_file")
    if not pf:
        return []
    if pf not in _fields_cache:
        text = Path(pf).read_text(encoding="utf-8")
        _fields_cache[pf] = sorted(set(_OUTPUT_VAR.findall(text)))
    return _fields_cache[pf]


def _spans(trace) -> list:
    data = getattr(trace, "data", None)
    return list(getattr(data, "spans", None) or [])


def _unpack(value):
    """Traces stored in Unity Catalog hand a step's data back as JSON text. Turn that text back
    into fields; fields and plain text are returned as they are (same rule as the checks)."""
    if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _step(trace, name: Optional[str]):
    """The request's root step (name None), else the first step with that name."""
    spans = _spans(trace)
    if name is None:
        return next((s for s in spans if getattr(s, "parent_id", None) is None), None)
    named = [s for s in spans if getattr(s, "name", None) == name]
    return min(named, key=lambda s: getattr(s, "start_time_ns", 0) or 0) if named else None


def question_of(trace, field: Optional[str] = None, sources=None) -> str:
    """The user's question. With ``sources`` (``review.reuse.question_from``): the first listed
    place that holds text, e.g. the root step's inputs.user_query, else the planning step's (a
    resumed request may not carry the question on its root step); "" when none does. Otherwise a
    key of the root step's inputs (``review.reuse.question_field``, else the first of
    question/user_query/query/input/prompt/message), else the request preview."""
    if sources:
        for name, path in sources:
            node = _step(trace, name)
            if node is None:
                continue
            top, _, rest = path.partition(".")
            try:
                v = _lookup(_unpack(getattr(node, top, None)), rest) if rest else _unpack(getattr(node, top, None))
            except KeyError:
                continue
            if isinstance(v, str) and v.strip():
                return v
        return ""
    root = next((s for s in _spans(trace) if getattr(s, "parent_id", None) is None), None)
    inputs = _unpack(getattr(root, "inputs", None)) if root is not None else None
    if isinstance(inputs, dict):
        for k in ([field] if field else list(_QUESTION_KEYS)):
            v = inputs.get(k)
            if isinstance(v, str) and v.strip():
                return v
        msgs = inputs.get("messages")
        if isinstance(msgs, list):
            for msg in reversed(msgs):
                if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    return msg["content"]
        if field:
            return ""
    elif isinstance(inputs, str) and not field:
        return inputs
    return "" if field else str(getattr(trace.info, "request_preview", "") or "")


def _lookup(root, dotted: str):
    cur = root
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(dotted)
    return cur


def judged_work(trace, metric: MetricSpec, span_id: str = "") -> str:
    """The fields of the judged step that the rubric shows the judge, as text. Uses the step
    occurrence the judge scored when known, else the first one. For a ready-made check it is the
    answer the check read (its `outputs` path on the root step, else the whole root output)."""
    if metric.type == "builtin_judge":
        root = next((s for s in _spans(trace) if getattr(s, "parent_id", None) is None), None)
        if root is None:
            return ""
        path = metric.params.get("outputs") or "outputs"
        try:
            v = _lookup({"outputs": _unpack(root.outputs)}, path)
        except KeyError:
            return ""
        return v if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)
    name = metric.params.get("span")
    spans = [s for s in _spans(trace) if s.name == name] if name else []
    if not spans:
        return ""
    span = next((s for s in spans if span_id and str(s.span_id) == span_id), spans[0])
    out = _unpack(span.outputs)
    fields = rubric_output_fields(metric)
    if not fields:
        return json.dumps(out, sort_keys=True, ensure_ascii=False, default=str) if out is not None else ""
    parts = []
    for f in fields:
        try:
            v = _lookup(out or {}, f)
        except KeyError:
            continue
        parts.append(f"{f}: " + (v if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)))
    return "\n".join(parts)


def _judge_assessment(trace, metric: str):
    """The lowest valid judge score for the metric on the trace (the one review would pick)."""
    from ailens_databricks import review
    best = None
    for a in review._assessments(trace):
        if a.name != metric or review._source_type(a) == "HUMAN" or not review._is_valid(a):
            continue
        v = getattr(a, "value", None)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if best is None or v < best.value:
            best = a
    return best


# ---- the golden set ----------------------------------------------------------------------------
@dataclass
class Golden:
    trace_id: str
    metric: str
    verdict: str              # real_issue | false_alarm
    reviewer: str
    reviewed_at: str          # YYYY-MM-DD
    judge_score: Optional[float]
    prompt_sha: str
    question: str
    work: str
    q_words: FrozenSet[str]
    q_keys: FrozenSet[str]
    w_words: FrozenSet[str]
    w_keys: FrozenSet[str]


def _golden(cfg: AilensConfig, trace, metric: MetricSpec, *, verdict: str, reviewer: str, reviewed_at: str,
            judge_score: Optional[float], span_id: str, prompt_sha: str) -> Golden:
    q = question_of(trace, cfg.review.reuse.question_field, cfg.review.reuse.question_from)
    w = judged_work(trace, metric, span_id)
    return Golden(trace.info.trace_id, metric.name, verdict, reviewer, reviewed_at, judge_score, prompt_sha,
                  q, w, question_words(q), question_keys(q), content_words(w), content_keys(w))


def _float(text) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def load_golden(cfg: AilensConfig, extra: Iterable[Golden] = ()) -> List[Golden]:
    """Every trace in the experiment that carries a human verdict, plus `extra` (verdicts found
    in this run that are not written yet: the plan shows what --apply would do)."""
    import mlflow
    from ailens_databricks.backfill import activate
    exp = activate(cfg)
    try:
        traces = mlflow.search_traces(
            locations=[exp.experiment_id], filter_string=f"tags.`{GOLDEN}` = 'true'",
            max_results=1000, return_type="list", include_spans=True,
        )
    except Exception:
        # A backend that refuses the tag filter: read recent traces and pick the golden ones here.
        recent = mlflow.search_traces(locations=[exp.experiment_id], max_results=2000, return_type="list",
                                      include_spans=False, order_by=["timestamp_ms DESC"])
        traces = [mlflow.get_trace(t.info.trace_id) for t in recent
                  if (t.info.tags or {}).get(GOLDEN) == "true"]
    out: Dict[Tuple[str, str], Golden] = {}
    for t in traces:
        tags = t.info.tags or {}
        for m in cfg.review_metrics():
            v = tags.get(VERDICT + m.name)
            if v not in (REAL_ISSUE, FALSE_ALARM):
                continue
            out[(t.info.trace_id, m.name)] = _golden(
                cfg, t, m, verdict=v, reviewer=tags.get(VERDICT_BY + m.name, ""),
                reviewed_at=tags.get(VERDICT_AT + m.name, ""), judge_score=_float(tags.get(VERDICT_SCORE + m.name)),
                span_id=tags.get(VERDICT_SPAN + m.name, ""), prompt_sha=tags.get(VERDICT_PROMPT + m.name, ""))
    for g in extra:
        out[(g.trace_id, g.metric)] = g
    return list(out.values())


@dataclass
class Promotion:
    golden: Golden
    previous: Optional[str]     # verdict already on the trace (None = new)
    comment: str


def plan_promotions(cfg: AilensConfig, rows) -> Tuple[List, List[str]]:
    """Reviewed verdicts -> one per (trace, metric). Each reviewer's latest answer counts; Unsure
    answers are skipped; reviewers who disagree on the same trace are reported, not promoted."""
    latest: Dict[Tuple[str, str, str], object] = {}
    for r in rows:   # every answer counts here, so a later "Unsure" withdraws an earlier verdict
        key = (r.trace_id, r.metric, r.reviewer)
        if key not in latest or r.reviewed_at_ms >= latest[key].reviewed_at_ms:
            latest[key] = r
    grouped: Dict[Tuple[str, str], List] = {}
    for (tid, metric, _), r in latest.items():
        if verdict_code(r.verdict) is not None:
            grouped.setdefault((tid, metric), []).append(r)
    picked, conflicts = [], []
    for (tid, metric), rs in grouped.items():
        if len({verdict_code(r.verdict) for r in rs}) > 1:
            conflicts.append(f"{metric} {tid}: reviewers disagree ({', '.join(f'{r.reviewer}={verdict_code(r.verdict)}' for r in rs)})")
            continue
        picked.append(max(rs, key=lambda r: r.reviewed_at_ms))
    return picked, conflicts


def promote(cfg: AilensConfig, rows, *, apply: bool = False) -> Tuple[List[Promotion], List[str], List[str]]:
    """Write reviewed verdicts onto the original traces (the golden set). Returns
    (promotions made or planned, reviewer conflicts, warnings). Verdicts already on the trace are
    left alone; a changed answer replaces the old one."""
    import mlflow
    from mlflow.entities import AssessmentSource

    picked, conflicts = plan_promotions(cfg, rows)
    names = {m.name: m for m in cfg.review_metrics()}
    out: List[Promotion] = []
    warnings: List[str] = []
    client = mlflow.MlflowClient() if apply else None
    for r in picked:
        m = names.get(r.metric)
        if m is None:
            continue
        code = verdict_code(r.verdict)
        trace = mlflow.get_trace(r.trace_id)
        if trace is None:
            warnings.append(f"{r.metric} {r.trace_id}: original trace not found, verdict not added")
            continue
        tags = trace.info.tags or {}
        previous = tags.get(VERDICT + m.name)
        if previous == code:
            continue
        judged = _judge_assessment(trace, m.name)
        meta = (getattr(judged, "metadata", None) or {}) if judged is not None else {}
        score = r.judge_score if r.judge_score is not None else (judged.value if judged is not None else None)
        when = datetime.fromtimestamp((r.reviewed_at_ms or 0) / 1000, tz=timezone.utc).strftime("%Y-%m-%d") \
            if r.reviewed_at_ms else ""
        g = _golden(cfg, trace, m, verdict=code, reviewer=r.reviewer, reviewed_at=when, judge_score=score,
                    span_id=str(meta.get("span_id", "")), prompt_sha=r.prompt_sha or str(meta.get("prompt_sha", "")))
        if apply:
            for key, value in ((GOLDEN, "true"), (VERDICT + m.name, code), (VERDICT_BY + m.name, r.reviewer),
                               (VERDICT_AT + m.name, when),
                               (VERDICT_SCORE + m.name, "" if score is None else str(score)),
                               (VERDICT_SPAN + m.name, str(meta.get("span_id", ""))),
                               (VERDICT_PROMPT + m.name, g.prompt_sha)):
                client.set_trace_tag(r.trace_id, key, value)
            try:   # shown in the trace's Assessments panel as the human-confirmed expectation
                mlflow.log_expectation(
                    trace_id=r.trace_id, name=f"human_verdict:{m.name}", value=code,
                    source=AssessmentSource(source_type="HUMAN", source_id=r.reviewer or "reviewer"),
                    metadata={"comment": (r.comment or "")[:500], "judge_score": "" if score is None else str(score),
                              "added_by": SOURCE_ID})
            except Exception as exc:   # the tags above are what matching uses; this is display only
                warnings.append(f"{m.name} {r.trace_id}: verdict saved as tags, expectation not added ({type(exc).__name__})")
        out.append(Promotion(g, previous, r.comment or ""))
    return out, conflicts, warnings


# ---- deciding ----------------------------------------------------------------------------------
@dataclass
class Decision:
    trace_id: str
    metric: str
    score: float
    verdict: str
    source: Golden
    question_match: float
    work_match: float

    @property
    def final(self) -> float:
        return 1.0 if self.verdict == FALSE_ALARM else 0.0

    @property
    def outcome(self) -> str:
        return "pass" if self.verdict == FALSE_ALARM else "fail"

    def reason(self) -> str:
        g = self.source
        what = "a false alarm" if self.verdict == FALSE_ALARM else "a real issue"
        return (f"{self.outcome.capitalize()}: a person ({g.reviewer or 'reviewer'}, {g.reviewed_at or 'earlier'}) "
                f"reviewed a similar question and marked this judge's complaint as {what}. "
                f"Earlier question: \"{g.question[:150]}\" (trace {g.trace_id}). "
                f"Match: question {self.question_match:.0%}, judged work {self.work_match:.0%}, "
                f"same numbers and key words; judge score now {self.score}, then {g.judge_score}. "
                "Not sent to human review.")


def match(cfg: AilensConfig, metric: MetricSpec, trace, score: float, prompt_sha: str, span_id: str,
          golden: List[Golden]) -> Tuple[Optional[Decision], Optional[str]]:
    """Apply rules 1-6 (module docstring) to one low score. Returns (decision, note); note says
    why matching verdicts were not used (they disagree)."""
    rules = cfg.review.reuse
    q = question_of(trace, rules.question_field, rules.question_from)
    qw, qk = question_words(q), question_keys(q)
    w = judged_work(trace, metric, span_id)
    ww, wk = content_words(w), content_keys(w)
    hits = []
    for g in golden:
        if g.metric != metric.name or g.trace_id == trace.info.trace_id:
            continue
        if g.prompt_sha and prompt_sha and g.prompt_sha != prompt_sha:                      # rule 1
            continue
        qm = overlap(qw, g.q_words)
        if qm < rules.question_min or qk != g.q_keys:                                        # rules 2, 3
            continue
        # Judged work missing on both sides counts as no evidence, unless the work check is
        # switched off (content_min: 0, for judges whose input is not one step's output).
        wm = overlap(ww, g.w_words) if (ww or g.w_words) else (1.0 if rules.content_min == 0 else 0.0)
        if wm < rules.content_min or wk != g.w_keys:                                         # rule 4
            continue
        if g.judge_score is not None:                                                        # rule 5
            if g.verdict == FALSE_ALARM and score < g.judge_score:
                continue
            if g.verdict == REAL_ISSUE and score > g.judge_score:
                continue
        hits.append((g, qm, wm))
    if not hits:
        return None, None
    if len({g.verdict for g, _, _ in hits}) > 1:                                              # rule 6
        return None, (f"{metric.name} {trace.info.trace_id}: earlier verdicts on similar questions disagree "
                      f"({', '.join(sorted(g.trace_id for g, _, _ in hits))}) - sent to a person")
    g, qm, wm = max(hits, key=lambda h: (h[1] + h[2], h[0].reviewed_at))
    return Decision(trace.info.trace_id, metric.name, score, g.verdict, g, qm, wm), None


def decide_trace(cfg: AilensConfig, metric: MetricSpec, trace, candidates, golden: List[Golden]
                 ) -> Tuple[Optional[Decision], Optional[str]]:
    """One decision for the trace when EVERY low score of the metric on it (one per judged step
    occurrence) matches an earlier verdict, and they all agree; otherwise a person reviews it.
    Conversation checks are never decided automatically: two chats that start with the same
    question can go very differently, so a person always reviews them."""
    from ailens_databricks.config import BUILTIN_JUDGES
    if metric.type == "builtin_judge" and BUILTIN_JUDGES.get(metric.params.get("judge")) == "session":
        return None, None
    decisions = []
    for c in candidates:
        d, note = match(cfg, metric, trace, c.score, c.prompt_sha, c.span_id, golden)
        if d is None:
            return None, note
        decisions.append(d)
    if not decisions or len({d.verdict for d in decisions}) > 1:
        return None, None
    return min(decisions, key=lambda d: d.score), None


def record(decision: Decision) -> None:
    """Write the automatic decision on the trace: a `final:<metric>` score (1 pass / 0 fail) with
    the evidence as its reason, and tags so it is never decided or queued twice."""
    import mlflow
    from mlflow.entities import AssessmentSource
    g = decision.source
    mlflow.log_feedback(
        trace_id=decision.trace_id, name=FINAL_PREFIX + decision.metric, value=decision.final,
        rationale=decision.reason(), source=AssessmentSource(source_type="CODE", source_id=SOURCE_ID),
        metadata={"verdict": decision.verdict, "from_trace": g.trace_id, "reviewer": g.reviewer,
                  "judge_score": str(decision.score), "question_match": f"{decision.question_match:.2f}",
                  "work_match": f"{decision.work_match:.2f}"},
    )
    client = mlflow.MlflowClient()
    client.set_trace_tag(decision.trace_id, AUTO + decision.metric, decision.verdict)
    client.set_trace_tag(decision.trace_id, AUTO_FROM + decision.metric, g.trace_id)
