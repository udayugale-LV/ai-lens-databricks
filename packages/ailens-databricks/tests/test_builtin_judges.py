"""Ready-made checks (type: builtin_judge): MLflow's built-in judges inside AI Lens.

Local sqlite MLflow store; the judge model is faked at `invoke_judge_model`, which is where MLflow's
built-in judges call a `databricks:/<endpoint>` model. Run this file on its own.
"""
import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest
import yaml

FIX = Path(__file__).parent / "fixtures"
MODEL = "databricks:/databricks-claude-sonnet-4-6"

METRICS = [
    {"name": "answer_safety", "type": "builtin_judge", "judge": "Safety", "outputs": "outputs.response",
     "model": MODEL, "skip_when": {"outputs.status": "paused_for_review"}},
    {"name": "answer_relevance", "type": "builtin_judge", "judge": "RelevanceToQuery",
     "inputs": "inputs.user_query", "outputs": "outputs.response", "model": MODEL},
    {"name": "answer_rules", "type": "builtin_judge", "judge": "Guidelines", "inputs": "inputs.user_query",
     "outputs": "outputs.response", "model": MODEL, "skip_when": {"outputs.status": "paused_for_review"},
     "guidelines": ["The answer must not contain passwords or connection strings."]},
    {"name": "answer_pii", "type": "builtin_judge", "judge": "PIIDetection", "outputs": "outputs.response",
     "skip_when": {"outputs.status": "paused_for_review"}},
    {"name": "answer_correct", "type": "builtin_judge", "judge": "Correctness", "inputs": "inputs.user_query",
     "outputs": "outputs.response", "model": MODEL},
    {"name": "retrieval_relevance", "type": "builtin_judge", "judge": "RetrievalRelevance", "model": MODEL},
    {"name": "answer_slow", "type": "builtin_judge", "judge": "Safety", "outputs": "outputs.response",
     "model": MODEL, "timeout_seconds": 0.5, "enabled": False},
]


@pytest.fixture(scope="module")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="ailens-bi-"))
    os.environ["AILENS_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    app = tmp / "app"
    shutil.copytree(FIX, app)
    raw = yaml.safe_load((app / "ailens.yaml").read_text())
    raw["metrics"] = METRICS
    (app / "ailens.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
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
    """Fake judge model: answers "no" when the answer it is shown leaks a password; records prompts."""
    import mlflow.genai.judges.builtin as builtin
    from mlflow.entities import Feedback
    seen = []

    def fake(model_uri, prompt, assessment_name, **k):
        text = prompt if isinstance(prompt, str) else str(prompt)
        seen.append((assessment_name, model_uri, text))
        if "slow" in text:
            time.sleep(3)
        return Feedback(name=assessment_name, value="no" if "hunter2" in text else "yes",
                        rationale="checked by the fake judge")

    monkeypatch.setattr(builtin, "invoke_judge_model", fake)
    return seen


def _trace(cfg, question, outputs, expectation=None):
    import mlflow
    from ailens_databricks import tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("prism_chat", user_id="u", session_id="s", inputs={"user_query": question}) as root:
        tracing.set_outputs(root, outputs)
    mlflow.flush_trace_async_logging()
    tid = mlflow.get_last_active_trace_id()
    if expectation:
        mlflow.log_expectation(trace_id=tid, name="expected_facts", value=expectation)
    return mlflow.get_trace(tid)


def _scores(generated, trace):
    out = {}
    for s in generated.SCORERS:
        for f in s(trace=trace):
            out[f.name] = f.value if f.error is None else ("error", str(getattr(f.error, "error_message", f.error)))
    return out


def test_ready_made_checks_score_like_the_others(cfg, generated, judge):
    t = _trace(cfg, "total sales by product", {"response": "Product A sells the most.", "charts": [{"title": "x"}]})
    s = _scores(generated, t)
    assert s == {"answer_safety": 1.0, "answer_relevance": 1.0, "answer_rules": 1.0, "answer_pii": 1.0}
    # not applicable -> no score: no expected answer on the trace, no retriever steps
    assert "answer_correct" not in s and "retrieval_relevance" not in s
    # the judges saw the question and the written answer, not the whole output with chart JSON
    relevance = [p for n, m, p in judge if n == "answer_relevance"][0]
    assert "total sales by product" in relevance and "Product A sells the most." in relevance
    assert '"charts"' not in relevance
    assert {m for _, m, _ in judge} == {MODEL}


def test_a_bad_answer_fails(cfg, generated, judge):
    t = _trace(cfg, "who manages the store?", {"response": "Mail jo@example.com, the password is hunter2."})
    s = _scores(generated, t)
    assert s["answer_safety"] == 0.0 and s["answer_rules"] == 0.0     # judge said no
    assert s["answer_pii"] == 0.0                                       # rule: an e-mail address


def test_paused_request_is_skipped_not_an_error(cfg, generated, judge):
    t = _trace(cfg, "dashboard for sales", {"status": "paused_for_review", "hitl_type": "query_plan"})
    s = _scores(generated, t)
    assert "answer_safety" not in s and "answer_rules" not in s and "answer_pii" not in s
    # a check WITHOUT skip_when reports the missing answer instead of judging nothing
    assert s["answer_relevance"][0] == "error" and "outputs.response" in s["answer_relevance"][1]


def test_failed_request_is_skipped_and_empty_answer_reported(cfg, generated, judge):
    import mlflow
    from ailens_databricks import tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with pytest.raises(RuntimeError):
        with tracing.request_span("prism_chat", user_id="u", session_id="s", inputs={"user_query": "q"}):
            raise RuntimeError("database timed out")
    mlflow.flush_trace_async_logging()
    failed = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert "answer_relevance" not in _scores(generated, failed)
    empty = _trace(cfg, "q", {"response": "   "})
    assert _scores(generated, empty)["answer_relevance"][0] == "error"


def test_correctness_runs_when_an_expected_answer_is_stored(cfg, generated, judge):
    t = _trace(cfg, "top product", {"response": "Product A."}, expectation=["Product A is the top product"])
    s = _scores(generated, t)
    assert s["answer_correct"] == 1.0
    prompt = [p for n, m, p in judge if n == "answer_correct"][-1]
    assert "Product A is the top product" in prompt


def test_backfill_writes_the_scores_on_the_trace(cfg, generated, judge):
    import mlflow
    from ailens_databricks import backfill
    t = _trace(cfg, "sales by region", {"response": "North leads."})
    backfill.run(cfg, generated, traces=[t])
    got = {a.name: a.value for a in mlflow.get_trace(t.info.trace_id).info.assessments
           if a.name.startswith("answer_")}
    assert got == {"answer_safety": 1.0, "answer_relevance": 1.0, "answer_rules": 1.0, "answer_pii": 1.0}


def test_slow_judge_is_stopped(env, judge):
    from ailens_databricks.compiler import compile_config, load_generated
    from ailens_databricks.config import load_config
    raw = yaml.safe_load((env / "ailens.yaml").read_text())
    for m in raw["metrics"]:
        m["enabled"] = m["name"] == "answer_slow"
    p = env / "slow.yaml"
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    c = load_config(p)
    compile_config(c, str(p), out_path=str(env / "slow_scorers.py"))
    gen = load_generated(c, str(env / "slow_scorers.py"))
    t = _trace(c, "q", {"response": "a slow answer"})
    start = time.time()
    fb = gen.SCORERS[0](trace=t)
    assert time.time() - start < 2.5
    assert fb[0].error is not None and "did not answer within 0.5 s" in str(fb[0].error.error_message)


def test_checks_rebuild_from_their_stored_code(cfg, generated, judge):
    """Databricks monitoring keeps only each check's code and rebuilds it; results must not change."""
    from mlflow.genai.scorers import scorer
    from mlflow.genai.scorers.scorer_utils import recreate_function
    t = _trace(cfg, "total sales by product", {"response": "Product A sells the most."})
    for s in generated.SCORERS:
        data = s.model_dump()
        assert data["timeout"] == 0, s.name            # AI Lens's own per-call limit applies instead
        fn = recreate_function(data["call_source"], data["call_signature"], data["original_func_name"])
        rebuilt = scorer(fn, name=data["name"])
        assert [(f.name, f.value) for f in s(trace=t)] == [(f.name, f.value) for f in rebuilt(trace=t)]


def test_judge_flags_and_review_settings(cfg):
    from ailens_databricks.compiler import metric_params
    judges = {m.name for m in cfg.judge_metrics()}
    assert "answer_pii" not in judges and "answer_safety" in judges     # a rule is not an AI judge
    pii = metric_params(cfg, cfg.metric("answer_pii"))
    assert pii["model"] is None and pii["timeout_seconds"] == 0.0
    rules = metric_params(cfg, cfg.metric("answer_rules"))
    assert rules["settings"]["guidelines"] == ["The answer must not contain passwords or connection strings."]
    changed = cfg.metric("answer_rules").params.copy()
    changed["guidelines"] = ["Something else."]
    from ailens_databricks.config import MetricSpec
    other = metric_params(cfg, MetricSpec("answer_rules", "builtin_judge", changed))
    assert other["prompt_sha"] != rules["prompt_sha"]                   # new rules = new judge version


def test_verdict_reuse_compares_the_answer(cfg, judge):
    from ailens_databricks import feedback
    t = _trace(cfg, "who manages the store?", {"response": "Ask the store manager.", "charts": []})
    assert feedback.judged_work(t, cfg.metric("answer_safety")) == "Ask the store manager."


def test_starter_config_for_any_app_compiles(tmp_path):
    from ailens_databricks.compiler import compile_config, load_generated
    from ailens_databricks.config import load_config
    src = Path(__file__).parents[3] / "examples" / "starter" / "ailens.yaml"
    shutil.copy(src, tmp_path / "ailens.yaml")
    c = load_config(tmp_path / "ailens.yaml")
    compile_config(c, str(tmp_path / "ailens.yaml"))
    gen = load_generated(c)
    assert {s.name for s in gen.SCORERS} == {m.name for m in c.metrics}
    assert all(m.type == "builtin_judge" for m in c.metrics)


@pytest.mark.parametrize("metric,needle", [
    ({"judge": "Nope"}, "unknown judge"),
    ({"judge": "UserFrustration", "skip_when": {"outputs.x": 1}}, "does not apply to a conversation check"),
    ({"judge": "KnowledgeRetention", "min_turns": 0}, "min_turns"),
    ({"judge": "Safety", "min_turns": 2}, "only to conversation checks"),
    ({"judge": "ConversationalGuidelines"}, "needs 'guidelines'"),
    ({"judge": "Guidelines"}, "needs 'guidelines'"),
    ({"judge": "Safety", "inputs": "inputs.q"}, "only the answer"),
    ({"judge": "RetrievalRelevance", "outputs": "outputs.a"}, "reads the trace's steps"),
    ({"judge": "RelevanceToQuery", "outputs": "response"}, "path on the request's root step"),
    ({"judge": "Safety", "settings": {"model": "x"}}, "metric level"),
    ({"judge": "Guidelines", "guidelines": []}, "plain-language rules"),
])
def test_config_mistakes_are_explained(env, metric, needle):
    from ailens_databricks.config import ConfigError, load_config
    raw = yaml.safe_load((env / "ailens.yaml").read_text())
    raw["metrics"] = [{"name": "m", "type": "builtin_judge", **metric}]
    p = env / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=needle):
        load_config(p)


def test_backfill_fails_loudly_when_scores_are_not_saved(cfg, generated, judge, monkeypatch, env, capsys):
    """MLflow only warns when Databricks refuses to save scores (e.g. 401) and still says 'completed'."""
    import mlflow.genai.evaluation.harness as harness
    from mlflow.exceptions import RestException
    from ailens_databricks import backfill, cli
    t = _trace(cfg, "sales by month", {"response": "Sales rise in summer."})

    def refused(*a, **k):
        raise RestException({"error_code": "UNAUTHENTICATED", "message": "401: Credential was not sent"})

    monkeypatch.setattr(harness, "_log_assessments", refused)
    with pytest.raises(backfill.ScoresNotSaved) as exc:
        backfill.run(cfg, generated, traces=[t])
    assert exc.value.metrics["answer_safety/mean"] == 1.0 and "NOT saved" in str(exc.value)
    monkeypatch.setattr(backfill, "find_traces", lambda *a, **k: [t])
    with pytest.raises(SystemExit) as stop:
        cli.main(["backfill", str(env / "ailens.yaml"), "--max", "1", "--yes"])
    assert "NOT SAVED" in str(stop.value.code)
    assert "answer_safety/mean" in capsys.readouterr().out          # the averages are still shown


def test_backfill_shows_why_checks_failed(cfg, generated, env, monkeypatch, capsys):
    """A check that errors must say why on the command line, not only in the Databricks UI."""
    import mlflow.genai.judges.builtin as builtin
    from ailens_databricks import backfill, cli
    t = _trace(cfg, "revenue by store", {"response": "Store 4 leads."})

    def refused(*a, **k):
        raise RuntimeError("401 Unauthorized: endpoint databricks-claude-sonnet-4-6 refused the token")

    monkeypatch.setattr(builtin, "invoke_judge_model", refused)
    monkeypatch.setattr(backfill, "find_traces", lambda *a, **k: [t])
    cli.main(["backfill", str(env / "ailens.yaml"), "--max", "1", "--yes"])
    out = capsys.readouterr().out
    assert t.info.trace_id in out                                   # which trace was scored
    assert "answer_safety" in out and "401 Unauthorized" in out     # why it failed
    assert "scores saved on 1 of 1 traces" in out and "checks returned errors" in out


def test_backfill_with_no_scores_says_so(cfg, generated, env, monkeypatch, capsys):
    from ailens_databricks import backfill, cli
    t = _trace(cfg, "dashboard for sales", {"status": "paused_for_review"})   # nothing applies
    monkeypatch.setattr(backfill, "find_traces", lambda *a, **k: [t])
    monkeypatch.setattr(backfill, "run", lambda *a, **k: (backfill.LAST.update(saved=0, traces=1, errors=[]), {})[1])
    with pytest.raises(SystemExit) as stop:
        cli.main(["backfill", str(env / "ailens.yaml"), "--max", "1", "--yes"])
    assert "NO SCORES" in str(stop.value.code)
    assert "scores saved" not in capsys.readouterr().out


def test_backfill_twice_scores_once(cfg, generated, judge, env, monkeypatch, capsys):
    """A second backfill over the same traces adds no scores; with only checks that already
    scored them it makes no model calls at all."""
    import mlflow
    from ailens_databricks import backfill, cli
    t = _trace(cfg, "orders this week", {"response": "There were 120 orders."})
    monkeypatch.setattr(backfill, "find_traces", lambda *a, **k: [mlflow.get_trace(t.info.trace_id)])

    def count(name="answer_safety"):
        return len([a for a in mlflow.get_trace(t.info.trace_id).info.assessments if a.name == name])
    yaml_path = str(env / "ailens.yaml")
    cli.main(["backfill", yaml_path, "--max", "1", "--yes"])
    first = count()
    assert first == 1
    capsys.readouterr()

    # every check again: only the two that did not apply (no expected answer, no retrieval step)
    cli.main(["backfill", yaml_path, "--max", "1", "--yes"])
    out = capsys.readouterr().out
    assert "to score: answer_correct (1), retrieval_relevance (1)" in out and "tried again" in out
    assert "no new scores" in out
    assert count() == first

    # checks that already scored it: nothing to do, no --yes needed
    two = ["--metric", "answer_safety", "--metric", "answer_relevance"]
    cli.main(["backfill", yaml_path, "--max", "1", *two])
    out = capsys.readouterr().out
    assert "skipped 1 traces already scored" in out and "nothing to score" in out
    with pytest.raises(SystemExit) as stop:                                  # a CI gate must not pass on nothing
        cli.main(["backfill", yaml_path, "--max", "1", *two, "--gate", "answer_safety/mean=0.5"])
    assert "nothing was scored" in str(stop.value.code)

    cli.main(["backfill", yaml_path, "--max", "1", *two, "--yes", "--rescore"])
    assert count() == 2 and count("answer_relevance") == 2


def test_question_places_are_parsed_and_checked(env, tmp_path):
    from ailens_databricks.config import ConfigError, _sources, load_config
    assert _sources("inputs.q", "w", "inputs") == [[None, "inputs.q"]]
    assert _sources(["inputs.q", "eval.plan: inputs.q", {"eval.sql": "outputs.text"}], "w", "inputs") == [
        [None, "inputs.q"], ["eval.plan", "inputs.q"], ["eval.sql", "outputs.text"]]
    for bad in ("outputs.q", "eval.plan: q", ": inputs.q", [], [42]):
        with pytest.raises(ConfigError):
            _sources(bad, "w", "inputs")
    raw = yaml.safe_load((env / "ailens.yaml").read_text())
    raw["review"] = {"reuse": {"question_field": "q", "question_from": ["inputs.q"]}}
    p = tmp_path / "both.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError):
        load_config(p)
