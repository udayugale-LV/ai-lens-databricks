"""The golden set is copied into an evaluation dataset (experiment > Datasets), one record per
golden question, and syncing again updates records instead of adding copies."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def cfg():
    from ailens_databricks.config import load_config
    return load_config(FIX / "ailens.yaml")


def g(trace_id, metric, verdict, question, day="2026-12-18"):
    return SimpleNamespace(trace_id=trace_id, metric=metric, verdict=verdict, question=question, reviewed_at=day)


def fake_trace(*expectations):
    return SimpleNamespace(info=SimpleNamespace(assessments=[
        SimpleNamespace(name=n, valid=True, expectation=SimpleNamespace(value=v)) for n, v in expectations]))


TRACES = {
    "tr-1": fake_trace(("expected_facts", ["revenue was 10"]), ("other", "x")),
    "tr-2": fake_trace(),
    "tr-3": fake_trace(),
}


def test_one_record_per_question_with_every_verdict(cfg):
    from ailens_databricks import golden_dataset
    golden = [
        g("tr-1", "sql-schema-grounding", "false_alarm", "Total revenue by month"),
        g("tr-2", "answer_guidelines", "real_issue", "Total revenue by month"),
        g("tr-3", "sql-schema-grounding", "real_issue", "Top 5 products"),
        g("tr-9", "answer_guidelines", "false_alarm", "   "),          # no question: left out
    ]
    recs = {r.question: r.as_mlflow() for r in golden_dataset.build(cfg, golden, get_trace=TRACES.get)}
    assert set(recs) == {"Total revenue by month", "Top 5 products"}
    rev = recs["Total revenue by month"]
    assert rev["inputs"] == {"question": "Total revenue by month"}
    assert rev["expectations"] == {
        "human_verdict:answer_guidelines": "real_issue",
        "human_verdict:sql-schema-grounding": "false_alarm",
        "expected_facts": ["revenue was 10"],
        "golden_source_traces": ["tr-1", "tr-2"],
    }


def test_later_verdict_wins(cfg):
    from ailens_databricks import golden_dataset
    golden = [g("tr-2", "m", "real_issue", "Q", day="2026-12-19"), g("tr-1", "m", "false_alarm", "Q", day="2026-12-10")]
    (rec,) = golden_dataset.build(cfg, golden, get_trace=TRACES.get)
    assert rec.verdicts == {"m": "real_issue"}


def test_dataset_name_sits_next_to_the_review_table(cfg):
    from dataclasses import replace
    from ailens_databricks import golden_dataset
    db = replace(cfg.databricks, review_table="dev.ai_lens.ailens_reviews")
    assert golden_dataset.dataset_name(replace(cfg, databricks=db)) == f"dev.ai_lens.{cfg.app}_golden_set"
    assert golden_dataset.dataset_name(cfg, "x.y.z") == "x.y.z"


def test_real_mlflow_dataset_merges_instead_of_duplicating(cfg):
    import mlflow
    from ailens_databricks import golden_dataset
    tmp = tempfile.mkdtemp(prefix="ailens-golden-ds-")
    mlflow.set_tracking_uri(f"sqlite:///{tmp}/m.db")
    try:
        exp = mlflow.set_experiment("/Shared/golden-ds-test")
        golden = [g("tr-1", "m1", "false_alarm", "Q1"), g("tr-3", "m1", "real_issue", "Q2")]
        ds, created = golden_dataset._open_or_create("prism_golden_set", exp.experiment_id)
        assert created
        ds.merge_records([r.as_mlflow() for r in golden_dataset.build(cfg, golden, get_trace=TRACES.get)])

        # next day: Q1's verdict for m1 changed and a second metric was reviewed
        golden += [g("tr-2", "m1", "real_issue", "Q1", day="2026-12-19"), g("tr-2", "m2", "false_alarm", "Q1", day="2026-12-19")]
        ds2, created2 = golden_dataset._open_or_create("prism_golden_set", exp.experiment_id)
        assert not created2
        ds2.merge_records([r.as_mlflow() for r in golden_dataset.build(cfg, golden, get_trace=TRACES.get)])

        df = ds2.to_df()
        assert len(df) == 2                                           # Q1 updated, not copied
        q1 = df[df["inputs"].apply(lambda i: i["question"] == "Q1")].iloc[0]["expectations"]
        assert q1["human_verdict:m1"] == "real_issue" and q1["human_verdict:m2"] == "false_alarm"
        assert exp.experiment_id in (ds2.experiment_ids or [])         # shown under the experiment
    finally:
        mlflow.set_tracking_uri(None)
