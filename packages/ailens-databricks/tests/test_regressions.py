"""Regression tests for problems found in the second review (each failed before its fix).

Same local setup as test_core.py: sqlite MLflow store, fake judge, no Databricks.
The Databricks-only pieces (labeling sessions, scorer registry) are replaced by small fakes that
behave like the real code read from MLflow 3.18.1 and databricks-agents 1.13:
  * LabelingSession.add_traces accepts Trace objects (not ID strings) and CLONES a trace whose
    location is not this experiment (the Unity Catalog case) via copy_trace_to_experiment, which
    keeps user tags but not assessments.
  * Databricks register() upserts a new version and keeps the current sampling.
"""
import os
import shutil
import tempfile
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="ailens-reg-"))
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


def _judge_returning(monkeypatch, fb_factory):
    import mlflow.genai.judges.utils as ju
    monkeypatch.setattr(ju, "invoke_judge_model", lambda model_uri, prompt, assessment_name, **k: fb_factory(assessment_name, prompt))


# ---- sql_safety --------------------------------------------------------------------------------

@pytest.mark.parametrize("sql,expected", [
    # earlier review
    ("-- customer's revenue\nSELECT SUM(x) FROM t WHERE s = 'a'", 1.0),   # apostrophe in a comment
    ("SELECT 1 /* don't */ FROM t WHERE s = 'it''s'", 1.0),
    ("SELECT x FROM t WHERE note = '-- not a comment; DROP TABLE t'", 1.0),  # all inside text
    ("SELECT 1; -- trailing comment", 1.0),
    ("/* hint */ SELECT 1", 1.0),
    ("SELECT 1 -- ; DROP TABLE t", 1.0),
    # Databricks SQL rules (decided 14 Dec: read SQL the way Databricks does)
    ('SELECT * FROM orders WHERE action = "update"', 1.0),                 # "..." is text
    ("SELECT `delete` FROM t", 1.0),                                       # `...` is a name
    ("SELECT `a``drop` FROM t", 1.0),                                      # `` inside a name
    ("(SELECT 1) UNION (SELECT 2)", 1.0),                                  # leading bracket is a query
    ("SELECT /* a /* b */ drop it */ 1", 1.0),                             # nested comment
    ("SELECT * FROM c WHERE name = 'O\\'Connell; DROP'", 1.0),            # \' stays inside text
    ('SELECT "it\\"s; delete" AS x', 1.0),
    ("SELECT r'C:\\path' AS p", 1.0),                                     # raw text
    ("SELECT /*+ BROADCAST(t) */ a FROM t", 1.0),                          # hint = comment
    ("SELECT REPLACE(name, 'a', 'b'), regexp_replace(x, 'y', 'z') FROM t", 1.0),
    ("SELECT 'x\\'' ; DROP TABLE t ; --'", 0.0),                          # DROP hidden after \'
    ("SELECT r'C:\\' ; DROP TABLE t ; --'", 0.0),                          # raw text ends at the quote
    ("SELECT 'unterminated", 0.0),                                         # cannot verify
    ("SELECT 1 /* open comment", 0.0),
    ("OPTIMIZE sales ZORDER BY (id)", 0.0),                                # not a query
    ("WITH a AS (SELECT 1) INSERT INTO t SELECT * FROM a", 0.0),
])
def test_sql_safety_tokenizer(sql, expected):
    from ailens_databricks.scorer_bodies import sql_safety
    assert "\\\\" not in sql  # sanity: one backslash in the SQL means one backslash

    class S:  # minimal root span
        parent_id = None; span_id = "1"; inputs = None; attributes = {}
        outputs = {"charts": [{"final_sql": sql}]}

    class T:
        class data:
            spans = [S()]

    fb = sql_safety(T(), {"name": "sql_safety", "span": "@root", "path": "outputs.charts[*]",
                          "field": "final_sql", "strip_comments": True})
    assert [f.value for f in fb] == [expected], fb[0].rationale


# ---- judge reply parsing -----------------------------------------------------------------------

def _one_span_trace(cfg):
    import mlflow
    from ailens_databricks import tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("r", user_id="u", session_id="s", inputs={"q": 1}) as root:
        with tracing.eval_span("eval.sql_generation", {"schema_context": "t.a int", "dialect_hint": "sparksql"}) as ev:
            ev["output"] = {"sql_query": "SELECT a FROM t", "tables_used": ["t"]}
        tracing.set_outputs(root, {"charts": []})
    mlflow.flush_trace_async_logging()
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_managed_judge_fenced_reply_is_recovered(cfg, generated, monkeypatch):
    """The Databricks managed judge json.loads()-es the raw reply (no fence stripping)."""
    from mlflow.entities import Feedback
    fenced = '```json\n{"result": 0.5, "rationale": "self-report mismatch"}\n```'
    _judge_returning(monkeypatch, lambda n, p: Feedback(
        name=n, error=f"Invalid JSON response from Databricks judge: Expecting value\n\nLLM output: {fenced}"))
    fb = generated.score_sql_schema_grounding(trace=_one_span_trace(cfg))
    scores = [f for f in fb if f.name == "sql-schema-grounding"]
    assert scores[0].error is None and scores[0].value == 0.5
    assert scores[0].rationale == "self-report mismatch"


def test_judge_error_message_not_double_wrapped(cfg, generated, monkeypatch):
    from mlflow.entities import Feedback
    _judge_returning(monkeypatch, lambda n, p: Feedback(name=n, error="Databricks judge API error: quota"))
    fb = generated.score_sql_schema_grounding(trace=_one_span_trace(cfg))
    assert fb[0].error.error_message == "Databricks judge API error: quota"


def test_prompt_asks_for_unfenced_json(generated):
    import inspect
    src = inspect.getsource(generated)
    assert "no markdown code fences" in src


# ---- monitoring sync ---------------------------------------------------------------------------

class _FakeRegistered:
    def __init__(self, name, call_source, sample_rate, filter_string=None):
        self.name, self.sample_rate, self.filter_string = name, sample_rate, filter_string
        self._cached_dump = {"call_source": call_source}
        self.calls = []

    def stop(self, **kw):
        self.calls.append(("stop", kw)); return self

    def update(self, **kw):
        self.calls.append(("update", kw)); return self


def test_monitor_plan_and_apply(cfg, generated, monkeypatch):
    import mlflow
    import mlflow.genai.scorers as sc
    from mlflow.genai.scorers.base import Scorer
    from ailens_databricks import monitoring

    mlflow.set_tracking_uri(cfg.databricks.tracking_uri)
    mlflow.set_experiment(cfg.databricks.experiment)
    src = {s.name: s.model_dump()["call_source"] for s in generated.SCORERS}
    existing = [
        _FakeRegistered("sql_safety", src["sql_safety"], 1.0),                       # unchanged
        _FakeRegistered("chart_task_completion", "OLD CODE", 1.0),                  # code changed
        _FakeRegistered("dashboard_task_completion", src["dashboard_task_completion"], 0.5),  # sampling changed
        _FakeRegistered("old-metric", "x", 0.3),                                    # not in yaml
    ]
    monkeypatch.setattr(sc, "list_scorers", lambda experiment_id=None: existing)
    # sql-schema-grounding is missing -> register. Mark one metric disabled while running:
    disabled = cfg.metric("dashboard_task_completion")
    monkeypatch.setattr(disabled, "enabled", False)
    gen_without = type("G", (), {"SCORERS": [s for s in generated.SCORERS if s.name != "dashboard_task_completion"]})
    plan = {a.metric: a.kind for a in monitoring.plan(cfg, gen_without)}
    assert plan == {"sql-schema-grounding": "register", "sql_safety": "unchanged",
                    "chart_task_completion": "replace-code",
                    "dashboard_task_completion": "stop",          # enabled: false must stop it (it bills)
                    "old-metric": "unchanged"}                    # unknown scorers only stop with --prune
    assert {a.metric: a.kind for a in monitoring.plan(cfg, gen_without, prune=True)}["old-metric"] == "stop"

    calls = []
    monkeypatch.setattr(Scorer, "register", lambda self, **kw: calls.append(("register", self.name)) or self)
    monkeypatch.setattr(Scorer, "start", lambda self, **kw: calls.append(("start", self.name)) or self)
    monkeypatch.setattr(sc, "delete_scorer", lambda **kw: calls.append(("delete", kw["name"])))
    monkeypatch.setattr(sc, "get_scorer", lambda name, experiment_id=None, version=None: {s.name: s for s in existing}[name])
    actions = [a for a in monitoring.plan(cfg, gen_without) if a.kind != "unchanged"]
    monitoring.apply(cfg, gen_without, actions)
    assert ("delete", "chart_task_completion") not in calls          # no version history wiped
    assert ("register", "chart_task_completion") in calls and ("start", "chart_task_completion") in calls
    assert existing[2].calls and existing[2].calls[0][0] == "stop"


# ---- human review with Unity Catalog style cloning ---------------------------------------------

def test_review_queue_and_harvest_with_cloned_traces(cfg, generated, monkeypatch):
    import mlflow
    from mlflow.entities import AssessmentSource, Feedback, Trace
    from mlflow.tracing.utils.copy import copy_trace_to_experiment
    from ailens_databricks import backfill, review

    _judge_returning(monkeypatch, lambda n, p: Feedback(name=n, value=0.0, rationale="column z is not in schema"))
    t = _one_span_trace(cfg)
    backfill.run(cfg, generated, traces=[t], metrics=["sql-schema-grounding"])
    scored = backfill.find_traces(cfg, max_results=50)
    assert any(x.info.trace_id == t.info.trace_id for x in scored)

    session_ids = []

    class FakeSession:
        name = "s"; mlflow_run_id = "run-1"; url = "https://example.invalid/review/s"

        def add_traces(self, traces):
            for tr in traces:
                assert isinstance(tr, Trace), "add_traces only accepts Trace objects or trace JSON"
                assert tr.data.spans, "a clone needs the spans"
                # UC traces live outside the experiment -> databricks-agents clones them:
                session_ids.append(copy_trace_to_experiment(tr.to_dict(), experiment_id=tr.info.experiment_id))
            mlflow.flush_trace_async_logging()   # databricks-agents disables async logging for this
            return self

    active = {}
    monkeypatch.setattr(review, "_ensure_schema", lambda metric, exp_id: active.setdefault("schema_exp", mlflow.tracking.fluent._get_experiment_id()))
    monkeypatch.setattr(review, "_get_session", lambda cfg_, metric, create: FakeSession())
    monkeypatch.setattr(review, "_session_traces", lambda sess: [mlflow.get_trace(i) for i in session_ids])

    mlflow.set_experiment("/Shared/some-other-experiment")           # wrong experiment active
    links = {}
    plan = review.queue(cfg, scored, apply=True, links=links)
    assert links == {"sql-schema-grounding": "https://example.invalid/review/s"}   # printed by the CLI
    exp = mlflow.get_experiment_by_name(cfg.databricks.experiment)
    assert active["schema_exp"] == exp.experiment_id                 # labeling APIs see the app's experiment
    assert [c.trace_id for c in plan["sql-schema-grounding"]] == [t.info.trace_id]
    assert len(session_ids) == 1

    clone = mlflow.get_trace(session_ids[0])
    assert clone.info.trace_id != t.info.trace_id
    assert not [a for a in clone.info.assessments if a.name == "sql-schema-grounding"]   # judge score not copied
    assert clone.info.tags["ailens.review.judge_score"] == "0.0"                          # ...but visible as tags
    assert "column z" in clone.info.tags["ailens.review.judge_rationale"]

    # queueing again must not add the same trace twice
    review.queue(cfg, backfill.find_traces(cfg, max_results=50), apply=True)
    assert len(session_ids) == 1
    # review copies are not offered back to backfill / monitoring
    assert all(x.info.trace_id not in session_ids for x in backfill.find_traces(cfg, max_results=50))

    mlflow.log_feedback(trace_id=clone.info.trace_id, name=review.schema_name("sql-schema-grounding"),
                        value=review.FALSE_ALARM, rationale="z exists, added last week",
                        source=AssessmentSource(source_type="HUMAN", source_id="reviewer@latentview.com"))
    rows = review.collect(cfg)
    assert len(rows) == 1
    r = rows[0]
    assert r.trace_id == t.info.trace_id                            # original trace, not the copy
    assert r.judge_score == 0.0 and "column z" in r.judge_rationale
    assert r.verdict == review.FALSE_ALARM and r.reviewer == "reviewer@latentview.com"


def test_overridden_judge_score_not_queued(cfg):
    from ailens_databricks.review import low_scores

    class A:
        def __init__(self, valid):
            self.name, self.value, self.valid, self.rationale, self.metadata = "m", 0.0, valid, "", {}
            self.source = type("Src", (), {"source_type": "LLM_JUDGE"})()

    class T:
        def __init__(self, tid, valid):
            self.info = type("I", (), {"trace_id": tid, "assessments": [A(valid)], "tags": {}})()

    assert [c.trace_id for c in low_scores(cfg, [T("a", True), T("b", False)], "m")] == ["a"]


# ---- compiler guard ----------------------------------------------------------------------------

def test_colliding_metric_identifiers_rejected(cfg, monkeypatch):
    import copy
    from ailens_databricks.compiler import render_module
    c = copy.deepcopy(cfg)
    twin = copy.deepcopy(c.metric("sql_safety"))
    twin.name = "sql-safety"                                        # same Python identifier
    c.metrics.append(twin)
    with pytest.raises(ValueError, match="same function name"):
        render_module(c, "ailens.yaml")
