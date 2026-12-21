"""The daily review job must not trip Databricks' rate limit on the Review App API.

Found on the Prism daily job on 18 Dec 2026: `review-queue --apply` listed every labeling session
once PER METRIC; the burst was refused with "429 Too Many Requests / RESOURCE_EXHAUSTED" and the
job failed. Now the sessions are listed once per run, and a throttled call waits and tries again.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

FIX = Path(__file__).parent / "fixtures"


class Throttled(Exception):
    """Shaped like the requests.HTTPError the Databricks client raises."""
    def __init__(self):
        super().__init__('429 Client Error: Too Many Requests {"error_code":"RESOURCE_EXHAUSTED"}')
        self.response = SimpleNamespace(status_code=429)


@pytest.fixture()
def cfg():
    from ailens_databricks.config import load_config
    return load_config(FIX / "ailens.yaml")


@pytest.fixture()
def no_sleep(monkeypatch):
    import time
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    return waits


def test_sessions_listed_once_per_run_and_created_once(cfg, monkeypatch, no_sleep):
    import mlflow.genai.labeling as labeling
    from ailens_databricks import review

    calls = {"list": 0, "create": []}
    existing = [SimpleNamespace(name=review.session_name(cfg, "other-metric"))]

    def fake_list():
        calls["list"] += 1
        return list(existing)

    def fake_create(name, assigned_users, label_schemas):
        calls["create"].append(name)
        return SimpleNamespace(name=name)

    monkeypatch.setattr(labeling, "get_labeling_sessions", fake_list)
    monkeypatch.setattr(labeling, "create_labeling_session", fake_create)

    review._reset_sessions()
    for metric in ["m1", "m2", "m3", "m1"]:
        review._get_session(cfg, metric, create=True)
    assert review._get_session(cfg, "other-metric", create=False) is existing[0]
    assert review._get_session(cfg, "never-made", create=False) is None

    assert calls["list"] == 1                                   # not once per metric
    assert calls["create"] == [review.session_name(cfg, m) for m in ["m1", "m2", "m3"]]

    review._reset_sessions()                                    # a new run lists again
    review._get_session(cfg, "m1", create=False)
    assert calls["list"] == 2


def test_throttled_listing_is_retried(cfg, monkeypatch, no_sleep):
    import mlflow.genai.labeling as labeling
    from ailens_databricks import review

    answers = [Throttled(), Throttled(), [SimpleNamespace(name=review.session_name(cfg, "m1"))]]

    def fake_list():
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(labeling, "get_labeling_sessions", fake_list)
    review._reset_sessions()
    assert review._get_session(cfg, "m1", create=False).name == review.session_name(cfg, "m1")
    assert len(no_sleep) == 2 and no_sleep[0] < no_sleep[1]    # waited, longer the second time


def test_throttling_that_never_stops_still_fails(monkeypatch, no_sleep):
    from ailens_databricks import review

    def always():
        raise Throttled()

    with pytest.raises(Throttled):
        review._retry(always, attempts=3)
    assert len(no_sleep) == 2


def test_other_errors_are_not_retried(no_sleep):
    from ailens_databricks import review

    def broken():
        raise PermissionError("403 PERMISSION_DENIED")

    with pytest.raises(PermissionError):
        review._retry(broken)
    assert no_sleep == []
