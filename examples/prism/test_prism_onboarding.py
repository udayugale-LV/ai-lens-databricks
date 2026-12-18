"""Prism onboarding test: real ailens.yaml + the 10 AI Lens rubrics on Prism-shaped synthetic traces.

Run (no Databricks, no model cost - the judge is faked):
    AILENS_TRACKING_URI=sqlite:///tmp/ailens.db pytest -q test_prism_onboarding.py
"""
import os
import re
import shutil
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).parent

PLAN_IN = {"user_query": "Revenue by product and churn trend", "conversation_context": "",
           "domain": "bakery", "already_built_titles": ["Monthly Revenue"], "is_redo": False,
           "revision_note": "", "schema_summary": "sales_transactions: totalPrice double, product string"}
QPLAN_IN = {"user_query": "Revenue by product", "chart_title": "Revenue by Product",
            "metric_focus": "sum of totalPrice by product", "chart_type_hint": "bar",
            "schema_context": "sales_transactions: totalPrice double, product string"}
SQL_IN = {"query_plan": {"plan_summary": "sum by product", "steps": ["group by product"]},
          "schema_context": "sales_transactions.product string [samples: Golden Gate Ginger]",
          "retry_feedback": "", "dialect_hint": "sparksql"}
SQL_OUT = {"sql_query": "SELECT product, SUM(totalPrice) FROM sales_transactions GROUP BY product",
           "tables_used": ["sales_transactions"], "columns_selected": ["product", "totalPrice"],
           "uses_cte": False, "uses_subquery": False, "uses_window_function": False}


@pytest.fixture(scope="module")
def setup():
    tmp = Path(tempfile.mkdtemp())
    os.environ["AILENS_TRACKING_URI"] = f"sqlite:///{tmp}/m.db"
    app = tmp / "prism"
    shutil.copytree(HERE, app, ignore=shutil.ignore_patterns("generated_scorers.py", "__pycache__"))
    from ailens_databricks.compiler import compile_config, load_generated
    from ailens_databricks.config import load_config
    # A served judge model (not the managed "databricks" judge), so every judge call goes through
    # invoke_judge_model, where the tests fake it.
    os.environ["AILENS_JUDGE_MODEL"] = "databricks:/databricks-claude-sonnet-4-6"
    cfg = load_config(app / "ailens.yaml")
    compile_config(cfg, str(app / "ailens.yaml"))
    old = os.getcwd()
    os.chdir(tmp)  # trace artifacts (./mlruns) land in the temp dir, not the repo
    yield cfg, load_generated(cfg)
    os.chdir(old)
    os.environ.pop("AILENS_JUDGE_MODEL", None)
    shutil.rmtree(tmp, ignore_errors=True)


def _prism_trace(cfg, n_charts=2, fail_second=True):
    import mlflow
    from ailens_databricks import tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("dashboard-chat", user_id="u", session_id="s",
                              inputs={"user_query": PLAN_IN["user_query"], "solution": None}) as root:
        with tracing.eval_span("eval.dashboard_planning", PLAN_IN) as ev:
            ev["output"] = {"charts": [{"title": "Revenue by Product"}, {"title": "Churn"}]}
        charts = []
        for i in range(n_charts):
            with tracing.eval_span("eval.query_planning", QPLAN_IN) as ev:
                ev["output"] = {"plan_summary": "sum", "steps": ["s1"], "primary_table": "sales_transactions",
                                "tables_needed": ["sales_transactions"], "columns_needed": ["product"]}
            with tracing.eval_span("eval.sql_generation", SQL_IN) as ev:
                ev["output"] = SQL_OUT
            err = "column not found" if (fail_second and i == 1) else None
            charts.append({"chart_id": str(i), "title": f"c{i}", "final_sql": SQL_OUT["sql_query"],
                           "error": err, "chart_type": "bar", "has_chart_config": not err, "row_count": 6})
        tracing.set_outputs(root, {"response": "Product A leads revenue; churn is flat.", "charts": charts})
    mlflow.flush_trace_async_logging()
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_eighteen_metrics(setup):
    cfg, gen = setup
    assert len(gen.SCORERS) == 18
    assert sum(1 for m in gen.METRICS.values() if m["is_judge"]) == 14      # 10 rubric + 4 ready-made
    assert sum(1 for m in gen.METRICS.values() if m["type"] == "builtin_judge") == 4
    assert cfg.golden_answers is not None and cfg.golden_answers.name == "golden_answers.yaml"


def test_every_prompt_variable_is_in_the_payload(setup):
    cfg, _ = setup
    payloads = {"eval.dashboard_planning": (PLAN_IN, {"charts"}),
                "eval.query_planning": (QPLAN_IN, {"plan_summary", "steps", "primary_table", "tables_needed", "columns_needed"}),
                "eval.sql_generation": (SQL_IN, set(SQL_OUT))}
    for m in [m for m in cfg.judge_metrics() if m.type == "span_prompt_judge"]:
        text = Path(m.params["prompt_file"]).read_text(encoding="utf-8")
        inputs, outputs = payloads[m.params["span"]]
        for side, key in re.findall(r"\{\{\s*(input|output)\.(\w+)", text):
            assert key in (inputs if side == "input" else outputs), (m.name, side, key)


def test_full_trace(setup, monkeypatch):
    from mlflow.entities import Feedback
    import mlflow.genai.judges.builtin as builtin
    import mlflow.genai.judges.utils as ju
    cfg, gen = setup
    prompts, ready_made = [], []
    monkeypatch.setattr(ju, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: (prompts.append(prompt),
                                                                          Feedback(name=assessment_name, value=1.0, rationale="ok"))[1])
    monkeypatch.setattr(builtin, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: (ready_made.append(str(prompt)),
                                                                          Feedback(name=assessment_name, value="yes", rationale="ok"))[1])
    t = _prism_trace(cfg)
    results = {s.name: s(trace=t) for s in gen.SCORERS}
    assert len(results["plan-coverage"]) == 1                    # once per request
    assert len(results["qplan-intent-alignment"]) == 2            # once per chart
    assert len(results["sql-schema-grounding"]) == 2
    assert all(f.error is None for fs in results.values() for f in fs)
    assert [f.value for f in results["sql_safety"]] == [1.0, 1.0]
    assert [f.value for f in results["chart_task_completion"]] == [1.0, 0.0]
    assert [f.value for f in results["chart_has_data"]] == [1.0]      # errored chart not scored here
    assert results["dashboard_task_completion"][0].value == 0.5
    assert len(prompts) == 4 + 3 * 2 + 3 * 2
    assert all("{{" not in p for p in prompts)
    # ready-made checks: once per request, on the question and the written answer
    assert [f.value for n in ("answer_safety", "answer_relevance", "answer_guidelines") for f in results[n]] == [1.0] * 3
    assert len(ready_made) == 3
    assert any(PLAN_IN["user_query"] in p and "Product A leads revenue" in p for p in ready_made)


def _ended_trace(cfg, root_outputs, planned):
    """A request that planned `planned` charts and ended with `root_outputs` (no charts built)."""
    import mlflow
    from ailens_databricks import tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("dashboard-chat", user_id="u", session_id="s", inputs={"message": "q"}) as root:
        if planned is not None:
            with tracing.eval_span("eval.dashboard_planning", PLAN_IN) as ev:
                ev["output"] = {"charts": [{"title": t} for t in planned]}
        tracing.set_outputs(root, root_outputs)
    mlflow.flush_trace_async_logging()
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_no_chart_requests(setup):
    cfg, gen = setup
    score = gen.score_dashboard_task_completion
    planned_none_back = _ended_trace(cfg, {"response": "", "charts": []}, ["Revenue", "Churn"])
    assert [f.value for f in score(trace=planned_none_back)] == [0.0]
    greeting = _ended_trace(cfg, {"response": "Hi!", "charts": []}, None)
    assert score(trace=greeting) == []
    paused = _ended_trace(cfg, {"status": "paused_for_review", "hitl_type": "plan"}, ["Revenue"])
    assert score(trace=paused) == []
    assert gen.score_chart_has_data(trace=paused) == []


def _as_unity_catalog(trace):
    """The same trace as Databricks hands it back from Unity Catalog storage: each step's data
    comes back as one block of JSON text instead of fields (seen on dev.ai_lens.prism, 16 Dec)."""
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


def test_unity_catalog_traces_score_the_same(setup, monkeypatch):
    """Every check gives the same scores, from the same judge prompts, whether a step's data comes
    back as fields (experiment storage) or as JSON text (Unity Catalog storage)."""
    from mlflow.entities import Feedback
    import mlflow.genai.judges.builtin as builtin
    import mlflow.genai.judges.utils as ju
    cfg, gen = setup
    prompts = []
    monkeypatch.setattr(ju, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: (prompts.append(prompt),
                                                                          Feedback(name=assessment_name, value=1.0, rationale="ok"))[1])
    monkeypatch.setattr(builtin, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: (prompts.append(str(prompt)),
                                                                          Feedback(name=assessment_name, value="yes", rationale="ok"))[1])
    plain = _prism_trace(cfg)
    uc = _as_unity_catalog(plain)
    root = next(s for s in uc.data.spans if s.parent_id is None)
    assert isinstance(root.inputs, str) and isinstance(root.outputs, str)   # the problem is reproduced

    def run(trace):
        prompts.clear()
        res = {s.name: [(f.value, f.error) for f in s(trace=trace)] for s in gen.SCORERS}
        return res, list(prompts)

    plain_scores, plain_prompts = run(plain)
    uc_scores, uc_prompts = run(uc)
    assert uc_scores == plain_scores
    assert uc_prompts == plain_prompts
    assert all(err is None for fs in uc_scores.values() for _, err in fs)
    # no check quietly skipped; answer_correctness scores only traces with a golden answer
    assert len(uc_scores) == 18 and not uc_scores.pop("answer_correctness") and all(uc_scores.values())
    assert [v for v, _ in uc_scores["chart_task_completion"]] == [1.0, 0.0]
    assert uc_scores["dashboard_task_completion"][0][0] == 0.5


def _resumed_trace(cfg, with_plan=True):
    """A resumed request: the user approved / rebuilt a plan, so the root step carries
    {"resume": ...} and the question is only on the planning step (seen on Databricks, 16 Dec)."""
    import mlflow
    from ailens_databricks import tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("dashboard-chat", user_id="u", session_id="s",
                              inputs={"resume": {"action": "rebuild", "feedback": ""}}) as root:
        if with_plan:
            with tracing.eval_span("eval.dashboard_planning", PLAN_IN) as ev:
                ev["output"] = {"charts": [{"title": "Revenue by Product"}]}
        with tracing.eval_span("eval.query_planning", QPLAN_IN) as ev:
            ev["output"] = {"plan_summary": "sum", "steps": ["s1"], "primary_table": "sales_transactions",
                            "tables_needed": ["sales_transactions"], "columns_needed": ["product"]}
        with tracing.eval_span("eval.sql_generation", SQL_IN) as ev:
            ev["output"] = SQL_OUT
        tracing.set_outputs(root, {"response": "Product A leads revenue.",
                                   "charts": [{"chart_id": "0", "title": "c0", "final_sql": SQL_OUT["sql_query"],
                                               "error": None, "chart_type": "bar", "has_chart_config": True,
                                               "row_count": 6}]})
    mlflow.flush_trace_async_logging()
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_resumed_request_takes_the_question_from_the_planning_step(setup, monkeypatch):
    from mlflow.entities import Feedback
    import mlflow.genai.judges.builtin as builtin
    import mlflow.genai.judges.utils as ju
    cfg, gen = setup
    ready_made = []
    monkeypatch.setattr(ju, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: Feedback(name=assessment_name, value=1.0, rationale="ok"))
    monkeypatch.setattr(builtin, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: (ready_made.append(str(prompt)),
                                                                          Feedback(name=assessment_name, value="yes", rationale="ok"))[1])
    plain = _resumed_trace(cfg)
    for t in (plain, _as_unity_catalog(plain)):
        ready_made.clear()
        res = {s.name: s(trace=t) for s in gen.SCORERS}
        assert all(f.error is None for fs in res.values() for f in fs), {n: [f.error for f in fs] for n, fs in res.items()}
        assert len(res) == 18 and not res.pop("answer_correctness") and all(res.values())
        for n in ("answer_relevance", "answer_guidelines"):
            assert res[n][0].value == 1.0
            assert res[n][0].metadata["question_from"] == "eval.dashboard_planning: inputs.user_query"
        assert sum(PLAN_IN["user_query"] in p for p in ready_made) == 2     # relevance + guidelines saw it

    # neither place has the question: still an error, never a judgement without the question
    res = {s.name: s(trace=_resumed_trace(cfg, with_plan=False)) for s in gen.SCORERS}
    err = str(res["answer_relevance"][0].error)
    assert "no value at any of: inputs.user_query; eval.dashboard_planning: inputs.user_query" in err


def test_review_memory_finds_the_question_of_a_resumed_request(setup):
    from ailens_databricks import feedback
    cfg, _ = setup
    t = _resumed_trace(cfg)
    src = cfg.review.reuse.question_from
    assert feedback.question_of(t, cfg.review.reuse.question_field, src) == PLAN_IN["user_query"]
    assert feedback.question_of(_as_unity_catalog(t), None, src) == PLAN_IN["user_query"]
    assert feedback.question_of(_resumed_trace(cfg, with_plan=False), None, src) == ""


def test_answer_correctness_scores_against_the_golden_answer_key(setup, monkeypatch):
    """With an expected answer on the trace (ailens golden-answers), answer_correctness compares
    everything Prism returns - written answer and each chart's title, SQL and row count - with it."""
    import mlflow
    from mlflow.entities import Feedback
    import mlflow.genai.judges.builtin as builtin
    import mlflow.genai.judges.utils as ju
    cfg, gen = setup
    prompts = []
    monkeypatch.setattr(ju, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: Feedback(name=assessment_name, value=1.0, rationale="ok"))
    monkeypatch.setattr(builtin, "invoke_judge_model",
                        lambda model_uri, prompt, assessment_name, **k: (prompts.append(str(prompt)),
                                                                          Feedback(name=assessment_name, value="yes", rationale="ok"))[1])
    t = _prism_trace(cfg)
    scorer = next(s for s in gen.SCORERS if s.name == "answer_correctness")
    assert scorer(trace=t) == []                                    # no golden answer: no score
    mlflow.log_expectation(trace_id=t.info.trace_id, name="expected_facts", value=["6 rows, one per product"])
    t = mlflow.get_trace(t.info.trace_id)
    for trace in (t, _as_unity_catalog(t)):
        prompts.clear()
        fb = scorer(trace=trace)
        assert [f.value for f in fb] == [1.0] and fb[0].error is None
        assert "6 rows, one per product" in prompts[-1]             # the expected fact
        assert "row_count" in prompts[-1] and "SELECT" in prompts[-1]    # the charts Prism returned
