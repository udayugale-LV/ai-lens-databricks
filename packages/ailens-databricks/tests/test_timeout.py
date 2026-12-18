"""Judge time limit (added 14 Dec 2026 after a judge call hung for 38 minutes).

* each judge call is stopped after judge.timeout_seconds and recorded as an error for that step
  only; the other steps of the same trace keep their scores
* 0 means no limit; negative or non-numeric values are rejected
* generated judge checks switch off MLflow's whole-check limit (it would discard every answer
  for the trace when one call is slow); code checks keep MLflow's default

No Databricks and no real model: the judge call is replaced by a fake that can be made slow.
"""
import time

import pytest

from ailens_databricks.scorer_bodies import span_prompt_judge


class Span:
    def __init__(self, sid, sql):
        self.name, self.span_id, self.parent_id = "eval.sql_generation", sid, "root"
        self.inputs = {"schema_context": "t.a int", "dialect_hint": "sparksql", "chart_title": f"chart {sid}"}
        self.outputs = {"sql_query": sql, "tables_used": ["t"]}
        self.attributes = {}


class Trace:
    def __init__(self, *spans):
        self.data = type("D", (), {"spans": list(spans)})()


PARAMS = {"name": "sql-schema-grounding", "span": "eval.sql_generation", "model": "databricks",
          "prompt": "SQL: {{output.sql_query}}\nRespond with JSON.", "scale": [0, 0.5, 1],
          "timeout_seconds": 1.0}


@pytest.fixture()
def slow_for_select_y(monkeypatch):
    from mlflow.entities import Feedback
    import mlflow.genai.judges.utils as ju

    def fake(model_uri, prompt, assessment_name, **kw):
        if "SELECT y" in prompt:
            time.sleep(5)                      # stuck judge
        return Feedback(name=assessment_name, value=1.0, rationale="ok")

    monkeypatch.setattr(ju, "invoke_judge_model", fake)


def test_stuck_call_becomes_error_and_others_keep_scores(slow_for_select_y):
    t = Trace(Span("a", "SELECT x FROM t"), Span("b", "SELECT y FROM t"), Span("c", "SELECT z FROM t"))
    start = time.time()
    fb = span_prompt_judge(t, PARAMS)
    elapsed = time.time() - start
    assert [f.value for f in fb] == [1.0, None, 1.0]
    assert "did not answer within 1 s" in fb[1].error.error_message
    assert fb[1].metadata["item"] == "chart b"
    assert elapsed < 3.5, elapsed               # waited ~1 s for the stuck call, not 5 s


def test_zero_means_no_limit(slow_for_select_y):
    t = Trace(Span("b", "SELECT y FROM t"))
    start = time.time()
    fb = span_prompt_judge(t, {**PARAMS, "timeout_seconds": 0})
    assert fb[0].value == 1.0 and time.time() - start >= 4.5


def test_config_time_limit(tmp_path):
    from ailens_databricks.config import ConfigError, load_config
    (tmp_path / "p.md").write_text("{{output.sql_query}}")
    base = "app: x\ndatabricks: {experiment: /Shared/x}\n"
    metric = "metrics: [{name: m, type: span_prompt_judge, span: s, prompt_file: p.md%s}]\n"
    f = tmp_path / "a.yaml"
    f.write_text(base + "judge: {timeout_seconds: 0}\n" + metric % "")
    assert load_config(f).judge.timeout_seconds == 0.0
    f.write_text(base + metric % "")
    assert load_config(f).judge.timeout_seconds == 120.0
    f.write_text(base + metric % ", timeout_seconds: 30")
    assert load_config(f).metric("m").params["timeout_seconds"] == 30.0
    f.write_text(base + "judge: {timeout_seconds: -5}\n" + metric % "")
    with pytest.raises(ConfigError, match="0 or more"):
        load_config(f)
    f.write_text(base + metric % ", timeout_seconds: soon")
    with pytest.raises(ConfigError, match="number of seconds"):
        load_config(f)


def test_generated_checks_carry_the_limits(tmp_path):
    import shutil
    from pathlib import Path
    from ailens_databricks.compiler import compile_config, load_generated
    from ailens_databricks.config import load_config
    app = tmp_path / "app"
    shutil.copytree(Path(__file__).parent / "fixtures", app)
    cfg = load_config(app / "ailens.yaml")
    compile_config(cfg, str(app / "ailens.yaml"))
    gen = load_generated(cfg)
    dumps = {s.name: s.model_dump() for s in gen.SCORERS}
    assert dumps["sql-schema-grounding"]["timeout"] == 0          # judge: own per-call limit
    assert "'timeout_seconds': 120.0" in dumps["sql-schema-grounding"]["call_source"]
    assert dumps["sql_safety"]["timeout"] is None                  # code check: MLflow default
