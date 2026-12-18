"""Human-verdict memory (feedback.py): an earlier human review decides similar low scores.

Local sqlite MLflow store and a fake judge, as in test_regressions.py. Labeling sessions are
Databricks-only, so they are replaced by a small fake; everything feedback.py writes (trace tags,
expectations, feedback) goes through the real MLflow APIs.
Run this file on its own (the tracing set-up is once per process).
"""
import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"
METRIC = "sql-schema-grounding"
BASE_SQL = "SELECT product, SUM(amount) AS total FROM sales GROUP BY product"


# ---- the matching rules on their own -------------------------------------------------------------

def test_same_question_in_other_words_matches():
    from ailens_databricks import feedback as f
    a, b = "Show me total sales by product", "total sales per product chart"
    assert f.overlap(f.question_words(a), f.question_words(b)) == 1.0
    assert f.question_keys(a) == f.question_keys(b) == frozenset({"total"})


@pytest.mark.parametrize("a,b", [
    ("total sales by product in 2023", "total sales by product in 2024"),     # different year
    ("monthly sales by product", "weekly sales by product"),                  # different period
    ("top 5 products by sales", "bottom 5 products by sales"),                # opposite ranking
    ("total sales by product", "average sales by product"),                   # other aggregate
    ("sales by product", "sales by product without returns"),                # a filter added
    ("sales where region = 'North'", "sales where region = 'South'"),         # other quoted value
])
def test_meaning_changing_differences_never_match(a, b):
    from ailens_databricks import feedback as f
    assert f.question_keys(a) != f.question_keys(b)


def test_apostrophes_are_not_quoted_values():
    from ailens_databricks import feedback as f
    keys = f.question_keys("What's the product's total sales? Don't include returns")
    assert not [k for k in keys if k.startswith("q:")]


def test_sql_literals_must_be_identical():
    from ailens_databricks import feedback as f
    a = "SELECT * FROM s WHERE d >= '2024-01-01' AND d < current_date() - 365"
    assert f.content_keys(a) != f.content_keys(a.replace("2024", "2023"))
    assert f.content_keys(a) != f.content_keys(a.replace("365", "30"))
    assert f.content_keys(a) == f.content_keys(a.replace("SELECT *", "select  *"))


def test_nothing_to_compare_is_no_evidence():
    from ailens_databricks import feedback as f
    assert f.overlap(frozenset(), frozenset()) == 0.0


# ---- end to end on a local MLflow store ----------------------------------------------------------

@pytest.fixture(scope="module")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="ailens-fb-"))
    os.environ["AILENS_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    app = tmp / "app"
    shutil.copytree(FIX, app)
    old = os.getcwd()
    os.chdir(tmp)
    yield app
    os.chdir(old)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def cfg(env):
    from ailens_databricks.config import load_config
    return load_config(env / "ailens.yaml")


@pytest.fixture(scope="module")
def generated(cfg, env):
    from ailens_databricks.compiler import compile_config, load_generated
    compile_config(cfg, str(env / "ailens.yaml"))
    return load_generated(cfg)


@pytest.fixture()
def judge(monkeypatch):
    """The fake judge returns whatever score the test sets."""
    import mlflow.genai.judges.utils as ju
    from mlflow.entities import Feedback
    box = {"score": 0.5}
    monkeypatch.setattr(ju, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: Feedback(
                            name=assessment_name, value=box["score"], rationale="judge says the grouping looks wrong"))
    return box


@pytest.fixture()
def sessions(monkeypatch):
    """Fake Review App sessions: records which traces were sent to people."""
    from ailens_databricks import review
    sent = []

    class FakeSession:
        name = "s"; mlflow_run_id = "run-1"; url = "https://example.invalid/review"

        def add_traces(self, traces):
            sent.extend(t.info.trace_id for t in traces)
            return self

    monkeypatch.setattr(review, "_ensure_schema", lambda metric, exp_id: None)
    monkeypatch.setattr(review, "_get_session", lambda cfg_, metric, create: FakeSession())
    monkeypatch.setattr(review, "_session_traces", lambda sess: [])
    return sent


def _trace(cfg, generated, judge, question, sql, score):
    """One Prism-like request: root step with the question, the SQL step, then judged."""
    import mlflow
    from ailens_databricks import backfill, tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("prism_chat", user_id="u", session_id="s", inputs={"user_query": question}) as root:
        with tracing.eval_span("eval.sql_generation", {"schema_context": "sales(product, amount, year)",
                                                       "dialect_hint": "sparksql"}) as ev:
            ev["output"] = {"sql_query": sql, "tables_used": ["sales"]}
        tracing.set_outputs(root, {"charts": []})
    mlflow.flush_trace_async_logging()
    tid = mlflow.get_last_active_trace_id()
    judge["score"] = score
    backfill.run(cfg, generated, traces=[mlflow.get_trace(tid)], metrics=[METRIC])
    return tid


def _human(trace_id, answer, judge_score=0.5, reviewer="reviewer@latentview.com"):
    from ailens_databricks import review
    import mlflow
    meta = {}
    for a in mlflow.get_trace(trace_id).info.assessments:
        if a.name == METRIC:
            meta = a.metadata or {}
    return review.Verdict(trace_id=trace_id, metric=METRIC, item="", judge_score=judge_score,
                          judge_rationale="", judge_model="databricks", prompt_sha=str(meta.get("prompt_sha", "")),
                          verdict=answer, reviewer=reviewer, comment="grouping by product is what was asked",
                          reviewed_at_ms=int(time.time() * 1000))


def _final(trace_id):
    import mlflow
    from ailens_databricks import feedback
    return [a for a in mlflow.get_trace(trace_id).info.assessments if a.name == feedback.FINAL_PREFIX + METRIC]


def _queue(cfg, apply=True):
    from ailens_databricks import backfill, feedback, review
    decided, notes = {}, []
    golden = feedback.load_golden(cfg)
    traces = backfill.find_traces(cfg, max_results=200, include_spans=False)
    plan = review.queue(cfg, traces, apply=apply, golden=golden, decided=decided, notes=notes)
    return plan, decided, notes


def test_false_alarm_is_reused_for_a_similar_question(cfg, generated, judge, sessions):
    import mlflow
    from ailens_databricks import feedback, review

    a = _trace(cfg, generated, judge, "Show total sales by product", BASE_SQL, 0.5)
    promos, conflicts, warnings = feedback.promote(cfg, [_human(a, review.FALSE_ALARM)], apply=True)
    assert [p.golden.trace_id for p in promos] == [a] and not conflicts and not warnings
    tags = mlflow.get_trace(a).info.tags
    assert tags[feedback.GOLDEN] == "true" and tags[feedback.VERDICT + METRIC] == feedback.FALSE_ALARM
    expectation = [x for x in mlflow.get_trace(a).info.assessments if x.name == f"human_verdict:{METRIC}"]
    assert expectation and expectation[0].value == feedback.FALSE_ALARM          # shown in the trace
    # promoting the same answer again changes nothing
    assert feedback.promote(cfg, [_human(a, review.FALSE_ALARM)], apply=True)[0] == []

    golden = feedback.load_golden(cfg)
    assert [(g.trace_id, g.verdict, g.question) for g in golden] == [(a, feedback.FALSE_ALARM, "Show total sales by product")]

    # same question in other words, same SQL written differently -> decided, not sent to people
    b = _trace(cfg, generated, judge, "total sales per product", BASE_SQL.lower().replace(" as ", "  AS  "), 0.5)
    plan, decided, notes = _queue(cfg, apply=False)
    assert [d.trace_id for d in decided[METRIC]] == [b] and not _final(b)        # plan writes nothing
    plan, decided, notes = _queue(cfg)
    assert [d.trace_id for d in decided[METRIC]] == [b]
    assert b not in sessions and b not in [c.trace_id for c in plan[METRIC]]
    final = _final(b)
    assert len(final) == 1 and final[0].value == 1.0
    assert "false alarm" in final[0].rationale and a in final[0].rationale
    assert mlflow.get_trace(b).info.tags[feedback.AUTO + METRIC] == feedback.FALSE_ALARM

    # running again decides nothing twice and sends nothing
    sessions.clear()
    plan, decided, _ = _queue(cfg)
    assert not decided.get(METRIC) and not plan[METRIC] and not sessions
    assert len(_final(b)) == 1


@pytest.mark.parametrize("question,sql,score,why", [
    ("Show total sales by product in 2024", BASE_SQL, 0.5, "question has a year the reviewed one lacks"),
    ("Show total sales by product", BASE_SQL.replace("GROUP BY", "WHERE year = 2024 GROUP BY"), 0.5, "different SQL filter"),
    ("Show total sales by product", BASE_SQL, 0.0, "judge complains more than in the reviewed case"),
    ("Show average order value by store", "SELECT store, AVG(v) FROM orders GROUP BY store", 0.5, "different question"),
])
def test_anything_not_clearly_the_same_goes_to_a_person(cfg, generated, judge, sessions, question, sql, score, why):
    t = _trace(cfg, generated, judge, question, sql, score)
    plan, decided, _ = _queue(cfg)
    assert t not in [d.trace_id for d in decided.get(METRIC, [])], why
    assert t in sessions, why
    assert not _final(t)


def test_real_issue_is_reused_as_fail(cfg, generated, judge, sessions):
    from ailens_databricks import feedback, review
    sql = "SELECT region, COUNT(*) FROM customers GROUP BY region"
    r = _trace(cfg, generated, judge, "number of customers by region", sql, 0.5)
    feedback.promote(cfg, [_human(r, review.REAL)], apply=True)
    s = _trace(cfg, generated, judge, "show the number of customers per region", sql, 0.0)   # worse: still a fail
    plan, decided, _ = _queue(cfg)
    d = [d for d in decided[METRIC] if d.trace_id == s]
    assert d and d[0].outcome == "fail" and _final(s)[0].value == 0.0
    assert s not in sessions


def test_disagreeing_verdicts_are_left_to_a_person(cfg, generated, judge, sessions):
    from ailens_databricks import feedback, review
    sql = "SELECT city, SUM(amount) FROM sales GROUP BY city"
    x = _trace(cfg, generated, judge, "revenue by city", sql, 0.5)
    y = _trace(cfg, generated, judge, "show revenue by city", sql, 0.5)
    feedback.promote(cfg, [_human(x, review.FALSE_ALARM), _human(y, review.REAL, reviewer="second@latentview.com")], apply=True)
    z = _trace(cfg, generated, judge, "revenue per city", sql, 0.5)
    plan, decided, notes = _queue(cfg)
    assert z in sessions and any("disagree" in n for n in notes)


def test_reviewers_disagreeing_on_one_trace_is_not_promoted(cfg):
    from ailens_databricks import feedback, review
    rows = [_human_row("t-1", review.REAL, "a@x"), _human_row("t-1", review.FALSE_ALARM, "b@x"),
            _human_row("t-2", review.UNSURE, "a@x")]
    picked, conflicts = feedback.plan_promotions(cfg, rows)
    assert picked == [] and len(conflicts) == 1
    # a reviewer who changes "False alarm" to "Unsure" withdraws the verdict
    first, then = _human_row("t-3", review.FALSE_ALARM, "a@x"), _human_row("t-3", review.UNSURE, "a@x")
    then.reviewed_at_ms = first.reviewed_at_ms + 1000
    assert feedback.plan_promotions(cfg, [first, then]) == ([], [])


def test_a_changed_answer_replaces_the_old_one(cfg, generated, judge, sessions):
    import mlflow
    from ailens_databricks import feedback, review
    t = _trace(cfg, generated, judge, "units sold by category", "SELECT category, SUM(units) FROM s GROUP BY category", 0.5)
    feedback.promote(cfg, [_human(t, review.FALSE_ALARM)], apply=True)
    later = _human(t, review.REAL)
    later.reviewed_at_ms += 1000
    promos, _, _ = feedback.promote(cfg, [later], apply=True)
    assert promos[0].previous == feedback.FALSE_ALARM
    assert mlflow.get_trace(t).info.tags[feedback.VERDICT + METRIC] == feedback.REAL_ISSUE


def test_reuse_can_be_switched_off(cfg, generated, judge, sessions):
    from ailens_databricks import backfill, review
    t = _trace(cfg, generated, judge, "Show total sales by product", BASE_SQL, 0.5)
    decided = {}
    review.queue(cfg, backfill.find_traces(cfg, max_results=200, include_spans=False), apply=True,
                 golden=None, decided=decided)
    assert not decided and t in sessions


def test_cli_review_queue_end_to_end(cfg, generated, judge, sessions, env, monkeypatch, capsys):
    """review-queue --apply: reviewers' answers -> golden set -> automatic decision -> the rest queued."""
    from ailens_databricks import cli, review
    q = "gross margin by brand"
    sql = "SELECT brand, SUM(margin) FROM sales GROUP BY brand"
    first = _trace(cfg, generated, judge, q, sql, 0.5)
    monkeypatch.setattr(review, "collect", lambda cfg_: [_human(first, review.FALSE_ALARM)])
    second = _trace(cfg, generated, judge, "show gross margin per brand", sql, 0.5)
    cli.main(["review-queue", str(env / "ailens.yaml"), "--apply"])
    out = capsys.readouterr().out
    assert "Human verdicts added to the golden set: 1" in out
    assert second in out and "pass" in out
    assert second not in sessions and _final(second)
    cli.main(["golden-list", str(env / "ailens.yaml")])
    assert first in capsys.readouterr().out


def test_golden_set_found_when_the_backend_refuses_the_tag_filter(cfg, monkeypatch):
    import mlflow
    from ailens_databricks import feedback
    expected = {(g.trace_id, g.metric) for g in feedback.load_golden(cfg)}
    real = mlflow.search_traces

    def picky(*args, **kw):
        if kw.get("filter_string"):
            raise RuntimeError("INVALID_PARAMETER_VALUE: unsupported filter")
        return real(*args, **kw)

    monkeypatch.setattr(mlflow, "search_traces", picky)
    assert expected and {(g.trace_id, g.metric) for g in feedback.load_golden(cfg)} == expected


def test_reuse_settings_are_checked(env, tmp_path):
    import yaml
    from ailens_databricks.config import ConfigError, load_config
    raw = yaml.safe_load((env / "ailens.yaml").read_text())
    for bad in ({"question_min": 0}, {"content_min": 1.5}, {"enabled": "maybe"}):
        raw["review"] = {"reuse": bad}
        p = env / "bad.yaml"
        p.write_text(yaml.safe_dump(raw))
        with pytest.raises(ConfigError):
            load_config(p)
    raw["review"] = {"reuse": {"enabled": "false", "content_min": 0}}
    p.write_text(yaml.safe_dump(raw))
    c = load_config(p)
    assert c.review.reuse.enabled is False and c.review.reuse.content_min == 0


def _human_row(tid, answer, reviewer):
    from ailens_databricks import review
    return review.Verdict(trace_id=tid, metric=METRIC, item="", judge_score=0.5, judge_rationale="",
                          judge_model="", prompt_sha="", verdict=answer, reviewer=reviewer, comment="",
                          reviewed_at_ms=int(time.time() * 1000))


# ---- traces stored in Unity Catalog ---------------------------------------------------------------

def _as_unity_catalog(trace):
    """The trace as Databricks hands it back from Unity Catalog: each step's data is JSON text."""
    import json
    from mlflow.entities import Trace, TraceData
    from mlflow.entities.span import Span
    spans = []
    for s in trace.data.spans:
        proto = s.to_otel_proto()
        for attr in proto.attributes:
            if attr.key in ("mlflow.spanInputs", "mlflow.spanOutputs"):
                value = s.inputs if attr.key == "mlflow.spanInputs" else s.outputs
                attr.value.Clear()
                attr.value.string_value = json.dumps(value, separators=(",", ":"))
        spans.append(Span.from_otel_proto(proto, "dev.ai_lens.prism"))
    return Trace(info=trace.info, data=TraceData(spans=spans))


def test_unpack_only_turns_json_text_into_fields():
    from ailens_databricks.feedback import _unpack
    assert _unpack('{"user_query": "sales"}') == {"user_query": "sales"}
    assert _unpack(' [1, 2]') == [1, 2]
    assert _unpack({"a": 1}) == {"a": 1}
    assert _unpack(None) is None
    assert _unpack("Product A sells the most.") == "Product A sells the most."
    assert _unpack("[draft] Product A sells the most.") == "[draft] Product A sells the most."


def test_review_memory_reads_unity_catalog_traces(cfg):
    import mlflow
    from ailens_databricks import feedback, tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("prism_chat", user_id="u", session_id="s",
                              inputs={"user_query": "total sales by product"}) as root:
        with tracing.eval_span("eval.sql_generation", {"schema_context": "sales(product, amount)",
                                                       "dialect_hint": "sparksql"}) as ev:
            ev["output"] = {"sql_query": BASE_SQL, "tables_used": ["sales"]}
        tracing.set_outputs(root, {"charts": []})
    mlflow.flush_trace_async_logging()
    plain = mlflow.get_trace(mlflow.get_last_active_trace_id())
    uc = _as_unity_catalog(plain)
    assert isinstance(next(s for s in uc.data.spans if s.parent_id is None).inputs, str)
    metric = cfg.metric(METRIC)
    assert feedback.question_of(uc, "user_query") == feedback.question_of(plain, "user_query") == "total sales by product"
    work = feedback.judged_work(uc, metric)
    assert work == feedback.judged_work(plain, metric) and BASE_SQL in work


def test_resumed_request_is_matched_by_its_planning_step_question(cfg, generated, judge, sessions):
    """A resumed request carries {"resume": ...} on its root step; with review.reuse.question_from
    the memory reads the question from the planning step and reuses the earlier verdict."""
    import dataclasses
    import mlflow
    from ailens_databricks import backfill, feedback, review, tracing
    reuse = dataclasses.replace(cfg.review.reuse, question_from=[[None, "inputs.user_query"],
                                                                 ["plan_step", "inputs.user_query"]])
    cfg2 = dataclasses.replace(cfg, review=dataclasses.replace(cfg.review, reuse=reuse))
    sql = "SELECT store, COUNT(*) AS n FROM orders GROUP BY store"
    a = _trace(cfg2, generated, judge, "Count of orders by store", sql, 0.5)
    promos, conflicts, _ = feedback.promote(cfg2, [_human(a, review.FALSE_ALARM)], apply=True)
    assert [p.golden.trace_id for p in promos] == [a] and not conflicts

    tracing.init(cfg2, bind_unity_catalog=False)
    with tracing.request_span("prism_chat", user_id="u", session_id="s",
                              inputs={"resume": {"action": "approve"}}) as root:
        with tracing.eval_span("plan_step", {"user_query": "orders count per store"}) as ev:
            ev["output"] = {"charts": [{"title": "Orders by store"}]}
        with tracing.eval_span("eval.sql_generation", {"schema_context": "orders(store, id)",
                                                       "dialect_hint": "sparksql"}) as ev:
            ev["output"] = {"sql_query": sql, "tables_used": ["orders"]}
        tracing.set_outputs(root, {"charts": []})
    mlflow.flush_trace_async_logging()
    b = mlflow.get_last_active_trace_id()
    judge["score"] = 0.5
    backfill.run(cfg2, generated, traces=[mlflow.get_trace(b)], metrics=[METRIC])

    assert feedback.question_of(mlflow.get_trace(b), None, reuse.question_from) == "orders count per store"
    plan, decided, _ = _queue(cfg2)
    assert b in [d.trace_id for d in decided[METRIC]] and b not in sessions
    assert _final(b) and _final(b)[0].value == 1.0
