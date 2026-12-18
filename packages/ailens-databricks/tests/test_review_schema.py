"""The reviewer question (label schema) is created once, with the arguments each backend accepts.

Found on real Databricks on 14 Dec 2026: passing `experiment_id` made `review-queue --apply` fail
("`experiment_id` is only supported on a non-Databricks tracking URI"). The earlier tests replaced
this function with a stand-in, so they could not see it. These tests run MLflow's REAL
create_label_schema with its own argument checks; only the final call into the Databricks Review
App is replaced by a recorder.
"""
import os
import tempfile

import pytest


@pytest.fixture()
def local_store():
    import mlflow
    tmp = tempfile.mkdtemp(prefix="ailens-schema-")
    mlflow.set_tracking_uri(f"sqlite:///{tmp}/m.db")
    exp = mlflow.set_experiment("/Shared/schema-test")
    yield exp
    mlflow.set_tracking_uri(None)


def test_databricks_backend_gets_title_and_no_experiment_id(local_store, monkeypatch):
    import mlflow.genai.label_schemas as ls
    import mlflow.genai.labeling.stores as stores
    import mlflow.utils.uri as uri
    from ailens_databricks import review

    calls, existing = [], {}

    class RecordingReviewApp:
        def get_label_schema(self, name):
            from mlflow.exceptions import MlflowException
            if name not in existing:
                raise MlflowException(f"Label schema with name `{name}` not found")
            return existing[name]

        def create_label_schema(self, **kw):
            calls.append(kw)
            existing[kw["name"]] = kw
            return kw

    # Pretend the tracking URI is Databricks, for MLflow's check and ours.
    monkeypatch.setattr(uri, "is_databricks_uri", lambda u: True)
    monkeypatch.setattr(ls, "is_databricks_uri", lambda u: True)
    monkeypatch.setattr(stores, "_get_labeling_store", lambda *a, **k: RecordingReviewApp())

    review._ensure_schema("qplan-complexity-fit", local_store.experiment_id)   # raised before the fix
    assert len(calls) == 1
    kw = calls[0]
    assert kw["name"] == "ailens_verdict_qplan_complexity_fit"
    assert kw["title"] == "Is the 'qplan-complexity-fit' judge right?"
    assert kw["overwrite"] is False and "experiment_id" not in kw
    assert kw["enable_comment"] is True
    # Found on real Databricks on 15 Dec 2026: overwriting a question that a review session uses
    # fails with 400 Bad Request. The second run must reuse it and change nothing.
    again = review._ensure_schema("qplan-complexity-fit", local_store.experiment_id)
    assert len(calls) == 1 and again["name"] == "ailens_verdict_qplan_complexity_fit"


def test_other_backends_get_experiment_id_and_no_title(local_store, monkeypatch):
    """On a non-Databricks server MLflow rejects `title`/`overwrite`; check our call passes its
    argument checks and reaches the tracking store with the experiment id."""
    import mlflow.tracing.client as tc
    from ailens_databricks import review

    seen = {}
    monkeypatch.setattr(tc.TracingClient, "_create_label_schema",
                        lambda self, **kw: seen.update(kw) or kw, raising=False)
    review._ensure_schema("sql-schema-grounding", local_store.experiment_id)
    assert seen["experiment_id"] == local_store.experiment_id
    assert seen["name"] == "ailens_verdict_sql_schema_grounding"
