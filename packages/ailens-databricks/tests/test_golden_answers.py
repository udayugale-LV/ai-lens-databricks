"""Golden answer key: expected answers written by a person, attached to traces whose question
matches, so the Correctness check can score WITH golden data."""

import os
import shutil
import tempfile
from pathlib import Path

import pytest
import yaml

FIX = Path(__file__).parent / "fixtures"

KEY = {"answers": [
    {"question": "Show total sales by product", "expected_facts": ["6 rows, one per product", "sales are summed per product"],
     "written_by": "analyst@latentview.com", "checked_on": "2026-12-16"},
    {"question": "Average order value by store", "expected_response": "Store 3 has the highest average order value."},
]}


def _write(path: Path, data) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# ---- the key file ---------------------------------------------------------------------------------

def test_key_file_is_checked(tmp_path):
    from ailens_databricks.config import ConfigError
    from ailens_databricks.golden_answers import load
    answers = load(_write(tmp_path / "k.yaml", KEY))
    assert [a.question for a in answers] == ["Show total sales by product", "Average order value by store"]
    assert answers[0].values() == {"expected_facts": ["6 rows, one per product", "sales are summed per product"]}
    assert answers[1].values() == {"expected_response": "Store 3 has the highest average order value."}
    bad = [
        {"questions": []},                                                              # no answers:
        {"answers": [{"expected_facts": ["x"]}]},                                       # no question
        {"answers": [{"question": "sales by product"}]},                                # no expected answer
        {"answers": [{"question": "sales by product", "expected_facts": ["<number> rows"]}]},   # placeholder
        {"answers": [{"question": "sales by product", "expected_facts": ["x"], "written_by": "<your email>"}]},
        {"answers": [{"question": "Show total sales by product", "expected_facts": ["x"]},
                     {"question": "total sales per product", "expected_facts": ["y"]}]},  # same question twice
    ]
    for i, data in enumerate(bad):
        with pytest.raises(ConfigError):
            load(_write(tmp_path / f"bad{i}.yaml", data))


def test_prism_key_refuses_to_run_until_the_placeholders_are_filled():
    from ailens_databricks.config import ConfigError
    from ailens_databricks.golden_answers import load
    prism = Path(__file__).resolve().parents[3] / "examples" / "prism" / "golden_answers.yaml"
    if not prism.is_file():
        pytest.skip("Prism example not next to the package")
    with pytest.raises(ConfigError, match="placeholder"):
        load(prism)


# ---- end to end on a local MLflow store -----------------------------------------------------------

@pytest.fixture(scope="module")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="ailens-ga-"))
    os.environ["AILENS_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    app = tmp / "app"
    shutil.copytree(FIX, app)
    _write(app / "golden_answers.yaml", KEY)
    raw = yaml.safe_load((app / "ailens.yaml").read_text(encoding="utf-8"))
    raw["golden_answers"] = "golden_answers.yaml"
    _write(app / "ailens.yaml", raw)
    old = os.getcwd()
    os.chdir(tmp)
    yield app
    os.chdir(old)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def cfg(env):
    from ailens_databricks.config import load_config
    return load_config(env / "ailens.yaml")


def _trace(cfg, question):
    import mlflow
    from ailens_databricks import tracing
    tracing.init(cfg, bind_unity_catalog=False)
    with tracing.request_span("chat", user_id="u", session_id="s", inputs={"user_query": question}) as root:
        tracing.set_outputs(root, {"response": "ok"})
    mlflow.flush_trace_async_logging()
    return mlflow.get_last_active_trace_id()


def _expected(tid):
    import mlflow
    from ailens_databricks.golden_answers import NAMES
    return [a for a in mlflow.get_trace(tid).info.assessments if a.name in NAMES]


def _plan(cfg, key=None):
    import mlflow
    from ailens_databricks import golden_answers
    answers = golden_answers.load(key or cfg.golden_answers)
    traces = [mlflow.get_trace(t) for t in _plan.ids]
    return golden_answers.plan(cfg, traces, answers)


def test_expected_answers_go_only_to_matching_questions(cfg, env, tmp_path):
    from ailens_databricks import golden_answers
    same = _trace(cfg, "total sales per product")                     # other words, same question
    year = _trace(cfg, "Show total sales by product in 2024")         # a year the key lacks
    top = _trace(cfg, "Top 5 products by sales")                      # different question
    _plan.ids = [same, year, top]
    planned, notes = _plan(cfg)
    assert [(p.trace_id, p.status) for p in planned] == [(same, "add")] and not notes
    assert golden_answers.apply(planned) == []

    exp = _expected(same)
    assert [(e.name, e.value) for e in exp] == [("expected_facts", ["6 rows, one per product", "sales are summed per product"])]
    assert exp[0].metadata["added_by"] == golden_answers.SOURCE_ID
    assert exp[0].metadata["golden_question"] == "Show total sales by product"
    assert exp[0].source.source_type == "HUMAN" and exp[0].source.source_id == "analyst@latentview.com"
    assert not _expected(year) and not _expected(top)

    # running again adds nothing
    planned, _ = _plan(cfg)
    assert [p.status for p in planned] == ["already"]

    # the key was edited afterwards: the trace keeps its expected answer, a person decides
    edited = {"answers": [dict(KEY["answers"][0], expected_facts=["7 rows, one per product"]), KEY["answers"][1]]}
    planned, _ = _plan(cfg, _write(tmp_path / "edited.yaml", edited))
    assert [p.status for p in planned] == ["changed"]
    assert golden_answers.apply(planned) == [] and len(_expected(same)) == 1


def test_a_question_matching_two_answers_gets_none(cfg, tmp_path):
    key = {"answers": [{"question": "sales revenue profit margin product", "expected_facts": ["a"]},
                       {"question": "sales revenue profit margin store", "expected_facts": ["b"]}]}
    t = _trace(cfg, "sales revenue profit margin product store")
    _plan.ids = [t]
    planned, notes = _plan(cfg, _write(tmp_path / "two.yaml", key))
    assert not planned and len(notes) == 1 and "matches 2 answers" in notes[0]


def test_command_plans_then_applies(cfg, env, capsys):
    from ailens_databricks.cli import main
    t = _trace(cfg, "average order value per store")
    main(["golden-answers", str(env / "ailens.yaml")])
    out = capsys.readouterr().out
    assert "Expected answers to add: 1" in out and "plan only" in out and not _expected(t)
    main(["golden-answers", str(env / "ailens.yaml"), "--apply"])
    out = capsys.readouterr().out
    assert "Expected answers added: 1" in out
    assert [(e.name, e.value) for e in _expected(t)] == [
        ("expected_response", "Store 3 has the highest average order value.")]
