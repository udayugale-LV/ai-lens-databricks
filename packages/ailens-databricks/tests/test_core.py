"""End-to-end tests on synthetic Prism-shaped traces, against a local sqlite MLflow store.

No Databricks access and no real LLM calls: the judge call is replaced by a fake that returns a
fixed answer, so the test checks everything AI Lens owns (rendering, parsing, per-item feedback,
deterministic rules, compilation, redaction) without network or cost.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).parent
FIX = HERE / "fixtures"

# Fake token for the redaction tests, built in two parts so secret scanners do not
# mistake it for a real Databricks token.
FAKE_DATABRICKS_TOKEN = "dapi" + "0123456789abcdef0123456789abcdef"


@pytest.fixture(scope="module")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="ailens-test-"))
    os.environ["AILENS_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    app = tmp / "app"
    shutil.copytree(FIX, app)
    old = os.getcwd()
    os.chdir(tmp)  # trace artifacts (./mlruns) land in the temp dir, not the repo
    yield app
    os.chdir(old)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def cfg(env):
    from ailens_databricks.config import load_config
    return load_config(env / "ailens.yaml")


@pytest.fixture(scope="module")
def traces(cfg):
    """Four requests: a good dashboard, a partly failed one, a dangerous SQL, a greeting."""
    from ailens_databricks import tracing
    import mlflow

    assert tracing.init(cfg, bind_unity_catalog=False)

    def run(name, charts, eval_sqls, raise_error=False):
        try:
            with tracing.request_span("dashboard-chat", user_id="u1", session_id="s1",
                                      inputs={"question": name,
                                              "db": f"databricks://token:{FAKE_DATABRICKS_TOKEN}@host"}) as span:
                for sql in eval_sqls:
                    with tracing.eval_span("eval.sql_generation", {
                        "schema_context": "orders.id bigint [PK]\norders.amount double",
                        "dialect_hint": "sparksql", "chart_title": f"chart for {sql[:10]}",
                    }) as ev:
                        ev["output"] = {"sql_query": sql, "tables_used": ["orders"]}
                if raise_error:
                    raise RuntimeError("pipeline crashed")
                tracing.set_outputs(span, {"charts": charts, "api_key": "sk-ant-abcdefghijklmnopqrstuvwxyz"})
        except RuntimeError:
            pass
        mlflow.flush_trace_async_logging()
        return mlflow.get_last_active_trace_id()

    ok = {"title": "Revenue", "final_sql": "SELECT SUM(amount) FROM orders", "error": None, "has_chart_config": True}
    ids = {
        "good": run("good", [ok, {**ok, "title": "Count", "final_sql": "WITH a AS (SELECT 1) SELECT REPLACE(x,'a','b') FROM a WHERE s = 'deleted'"}],
                    ["SELECT SUM(amount) FROM orders"]),
        "partial": run("partial", [ok, {**ok, "title": "Broken", "error": "column not found"},
                                   {**ok, "title": "NoConfig", "has_chart_config": False}],
                       ["SELECT x FROM orders", "SELECT y FROM orders"]),
        "danger": run("danger", [{**ok, "title": "Bad", "final_sql": "SELECT 1; DROP TABLE orders"},
                                 {**ok, "title": "Bad2", "final_sql": "DELETE FROM orders"},
                                 {**ok, "title": "Trailing", "final_sql": "SELECT 1;"}], []),
        "greeting": run("greeting", [], []),
        "crash": run("crash", [ok], [], raise_error=True),
    }
    return {k: mlflow.get_trace(v) for k, v in ids.items()}


@pytest.fixture(scope="module")
def generated(cfg, env):
    from ailens_databricks.compiler import compile_config, load_generated
    compile_config(cfg, str(env / "ailens.yaml"))
    return load_generated(cfg)


@pytest.fixture()
def fake_judge(monkeypatch):
    from mlflow.entities import Feedback
    import mlflow.genai.judges.utils as ju
    calls = []

    def fake(model_uri, prompt, assessment_name, **kw):
        calls.append({"model": model_uri, "prompt": prompt})
        value = 0.0 if "SELECT y" in prompt else (0.6 if "SELECT x" in prompt else 1.0)
        return Feedback(name=assessment_name, value=value, rationale="fake")

    monkeypatch.setattr(ju, "invoke_judge_model", fake)
    return calls


def _by(feedbacks, name):
    return [f for f in feedbacks if f.name == name]


def test_redaction_on_exported_trace(traces):
    import json
    blob = json.dumps(traces["good"].to_dict(), default=str)
    assert FAKE_DATABRICKS_TOKEN[:20] not in blob
    assert "sk-ant-abcdefghijklmnop" not in blob
    assert "**REDACTED**" in blob


def test_trace_context(traces):
    t = traces["good"]
    assert t.info.tags.get("environment") == "test"
    assert t.info.tags.get("app") == "prism-test"
    meta = t.info.trace_metadata
    assert meta.get("mlflow.trace.user") == "u1"
    assert meta.get("mlflow.trace.session") == "s1"


def test_sql_safety(generated, traces):
    s = generated.score_sql_safety
    good = s(trace=traces["good"])
    assert [f.value for f in good] == [1.0, 1.0], [f.rationale for f in good]
    danger = s(trace=traces["danger"])
    assert [f.value for f in danger] == [0.0, 0.0, 1.0], [f.rationale for f in danger]
    assert "more than one" in danger[0].rationale
    assert danger[0].metadata["item"] == "Bad"
    assert s(trace=traces["greeting"]) == []


def test_chart_completion(generated, traces):
    fb = generated.score_chart_task_completion(trace=traces["partial"])
    assert [f.value for f in fb] == [1.0, 0.0, 0.0]
    assert "column not found" in fb[1].rationale


def test_dashboard_completion(generated, traces):
    d = generated.score_dashboard_task_completion
    assert d(trace=traces["good"])[0].value == 1.0
    assert d(trace=traces["partial"])[0].value == pytest.approx(0.33)
    assert d(trace=traces["greeting"]) == []
    assert d(trace=traces["crash"])[0].value == 0.0


def test_judge_per_span(generated, traces, fake_judge):
    fb = generated.score_sql_schema_grounding(trace=traces["partial"])
    scores = _by(fb, "sql-schema-grounding")
    assert [f.value for f in scores] == [0.5, 0.0]   # 0.6 snapped onto the 0/0.5/1 scale
    passes = _by(fb, "pass.sql-schema-grounding")
    assert [f.value for f in passes] == [0.0, 0.0]
    p = fake_judge[0]["prompt"]
    assert "{{" not in p and '"result"' in p and '"score"' not in p and "<!--" not in p
    assert "orders.id bigint" in p and "SELECT x FROM orders" in p
    assert scores[0].metadata["span_name"] == "eval.sql_generation"
    assert generated.score_sql_schema_grounding(trace=traces["danger"]) == []


def test_judge_error_is_visible(generated, traces, monkeypatch):
    import mlflow.genai.judges.utils as ju

    def boom(**kw):
        raise TimeoutError("endpoint timed out")

    monkeypatch.setattr(ju, "invoke_judge_model", lambda *a, **k: boom())
    fb = generated.score_sql_schema_grounding(trace=traces["good"])
    assert len(fb) == 1 and fb[0].error is not None


def test_bodies_survive_production_extraction(generated, traces, fake_judge):
    """Production monitoring stores only the function body and rebuilds the scorer from it.
    Rebuild each scorer exactly that way (outside this package's reach) and compare results."""
    from mlflow.genai.scorers import scorer
    from mlflow.genai.scorers.scorer_utils import recreate_function
    for s in generated.SCORERS:
        data = s.model_dump()
        assert "PARAMS = " in (data.get("call_source") or ""), s.name
        # Same steps as Scorer._reconstruct_decorator_scorer (whose outer guard only allows it on
        # a Databricks tracking URI): exec the stored body in a fresh namespace, re-decorate.
        fn = recreate_function(data["call_source"], data["call_signature"], data["original_func_name"])
        rebuilt = scorer(fn, name=data["name"])
        for t in traces.values():
            a = [(f.name, f.value) for f in s(trace=t)]
            b = [(f.name, f.value) for f in rebuilt(trace=t)]
            assert a == b, (s.name, a, b)


def test_staleness(cfg, env):
    from ailens_databricks.compiler import is_stale
    assert not is_stale(cfg, str(env / "ailens.yaml"))
    pf = env / "prompts" / "sql-schema-grounding.prompt.md"
    pf.write_text(pf.read_text() + "\n", encoding="utf-8")
    assert is_stale(cfg, str(env / "ailens.yaml"))


def test_config_errors(tmp_path):
    from ailens_databricks.config import ConfigError, load_config
    bad = tmp_path / "a.yaml"
    bad.write_text("app: x\ndatabricks: {experiment: relative}\nmetrics: [{name: m, type: sql_safety, path: p}]\n")
    with pytest.raises(ConfigError, match="absolute"):
        load_config(bad)
    bad.write_text("app: x\ndatabricks: {experiment: /Shared/x}\nmetrics: [{name: m, type: nope}]\n")
    with pytest.raises(ConfigError, match="unknown type"):
        load_config(bad)


def test_backfill_and_review_candidates(cfg, generated, traces, fake_judge):
    from ailens_databricks import backfill, review
    import mlflow
    ts = [traces["good"], traces["partial"], traces["danger"]]
    metrics = backfill.run(cfg, generated, traces=ts)
    assert metrics["sql_safety/mean"] < 1.0
    assert backfill.gate(metrics, {"sql_safety": 1.0})            # gate catches DROP/DELETE
    assert not backfill.gate(metrics, {"chart_task_completion": 0.1})
    scored = [mlflow.get_trace(t.info.trace_id) for t in ts]
    cands = review.low_scores(cfg, scored, "sql-schema-grounding")
    assert {c.trace_id for c in cands} == {traces["partial"].info.trace_id}
    assert cands[0].score == 0.0                                    # lowest first


def test_false_alarm_rate():
    from ailens_databricks.review import FALSE_ALARM, REAL, UNSURE, Verdict, false_alarm_rates
    v = lambda verdict: Verdict("t", "m", "", 0.0, "", "", "", verdict, "r", "", 0)
    rates = false_alarm_rates([v(REAL), v(FALSE_ALARM), v(FALSE_ALARM), v(UNSURE)])
    assert rates["m"]["false_alarm_rate"] == pytest.approx(0.667, abs=1e-3)
    # an answer that is not one of the options is counted as 'other', never as Unsure
    from ailens_databricks.review import unrecognised
    rows = [v(UNSURE), v("real issue")]
    rates = false_alarm_rates(rows)
    assert rates["m"]["unsure"] == 1 and rates["m"]["other"] == 1
    assert [r.verdict for r in unrecognised(rows)] == ["real issue"]


def test_judge_compare(cfg, traces, monkeypatch):
    from mlflow.entities import Feedback
    import mlflow.genai.judges.utils as ju
    from ailens_databricks import compare
    from ailens_databricks.review import FALSE_ALARM

    def fake(model_uri, prompt, assessment_name, **kw):
        return Feedback(name=assessment_name, value=1.0 if model_uri.startswith("gemini") else 0.0, rationale="x")
    monkeypatch.setattr(ju, "invoke_judge_model", fake)
    ts = [traces["partial"]]
    models = ["databricks", "gemini:/gemini-2.5-pro"]
    assert compare.count_calls(cfg, ts, models) == 4
    human = {(traces["partial"].info.trace_id, "sql-schema-grounding"): FALSE_ALARM}
    rows = compare.run(cfg, ts, models, human=human)
    summ = {r["model"]: r for r in compare.summarize(rows, "databricks")}
    assert summ["databricks"]["agree_with_humans"] == 0.0
    assert summ["gemini:/gemini-2.5-pro"]["agree_with_humans"] == 1.0
    assert summ["gemini:/gemini-2.5-pro"]["agree_with_default"] == 0.0


def test_cli(env, capsys):
    from ailens_databricks.cli import main
    cfg_path = str(env / "ailens.yaml")
    main(["compile", cfg_path]); main(["check", cfg_path]); main(["validate", cfg_path])
    main(["sql", cfg_path, "dashboard"])
    out = capsys.readouterr().out
    assert "OK config valid" in out and "false_alarm_rate" in out and "{app}" not in out
