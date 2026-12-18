"""Tests for the scoring decisions of 14 Dec 2026 (our own rules, chosen for accuracy):

* chart_has_data: a chart that built without error but returned 0 rows scores 0; charts that
  errored or have no row count are not scored by it.
* dashboard completion when no charts came back:
    planning ran and planned charts -> 0 (a real failure, no longer hidden)
    planning never ran (greeting, clarification, blocked) -> not scored
    request paused for human approval -> not scored
    whole request failed -> 0

Pure unit tests on small stand-in traces: no MLflow store, no Databricks.
"""
import pytest

from ailens_databricks.scorer_bodies import completion_ratio, item_completion


class Span:
    def __init__(self, name, outputs=None, parent_id="root", status="OK"):
        self.name, self.outputs, self.parent_id = name, outputs, parent_id
        self.inputs, self.attributes, self.span_id = None, {}, name
        self.status = type("St", (), {"status_code": status})()


class Trace:
    def __init__(self, root_outputs, planned=None, state="OK"):
        spans = [Span("dashboard-chat", root_outputs, parent_id=None, status=state)]
        if planned is not None:
            spans.append(Span("eval.dashboard_planning", {"charts": [{"title": t} for t in planned]}))
        self.data = type("D", (), {"spans": spans})()
        self.info = type("I", (), {"state": state})()


HAS_DATA = {"name": "chart_has_data", "span": "@root", "path": "outputs.charts[*]", "label_key": "title",
            "skip_if_truthy": ["error"], "require_positive": ["row_count"]}
DASH = {"name": "dashboard_task_completion", "span": "@root", "path": "outputs.charts[*]",
        "fail_if_truthy": ["error"], "require_truthy": ["has_chart_config"], "zero_if_trace_error": True,
        "planned_span": "eval.dashboard_planning", "planned_path": "outputs.charts[*]",
        "skip_when": {"outputs.status": "paused_for_review"}}


def chart(title, rows=5, error=None, config=True):
    return {"title": title, "row_count": rows, "error": error, "has_chart_config": config}


def test_chart_has_data():
    t = Trace({"charts": [chart("Revenue", rows=12), chart("Empty", rows=0),
                          chart("Broken", rows=None, error="column not found"), chart("NoCount", rows=None)]})
    fb = item_completion(t, HAS_DATA)
    assert [(f.metadata["item"], f.value) for f in fb] == [("Revenue", 1.0), ("Empty", 0.0)]
    assert fb[1].rationale == "row_count is 0"


@pytest.mark.parametrize("trace,expected,why", [
    (Trace({"response": "Hi! What would you like to see?", "charts": []}), None, "greeting: planning never ran"),
    (Trace({"response": "", "charts": []}, planned=[]), None, "planner planned nothing (judged by plan-coverage)"),
    (Trace({"response": "", "charts": []}, planned=["Revenue", "Churn"]), 0.0, "planned 2, none came back"),
    (Trace({"status": "paused_for_review", "hitl_type": "plan"}, planned=["Revenue"]), None, "paused for approval"),
    (Trace({"charts": []}, planned=["Revenue"], state="ERROR"), 0.0, "whole request failed"),
    (Trace({"charts": [chart("A"), chart("B", error="x")]}, planned=["A", "B"]), 0.5, "normal ratio unchanged"),
])
def test_dashboard_completion_rules(trace, expected, why):
    fb = completion_ratio(trace, DASH)
    if expected is None:
        assert fb == [], why
    else:
        assert len(fb) == 1 and fb[0].value == expected, (why, fb[0].rationale)


def test_planned_but_none_reason():
    fb = completion_ratio(Trace({"charts": []}, planned=["Revenue", "Churn"]), DASH)
    assert fb[0].rationale == "2 planned, none came back"


def test_config_rejects_wrong_shapes(tmp_path):
    from ailens_databricks.config import ConfigError, load_config
    p = tmp_path / "a.yaml"
    p.write_text("app: x\ndatabricks: {experiment: /Shared/x}\n"
                 "metrics: [{name: m, type: completion_ratio, path: p, skip_when: paused}]\n")
    with pytest.raises(ConfigError, match="skip_when must be a mapping"):
        load_config(p)
    p.write_text("app: x\ndatabricks: {experiment: /Shared/x}\n"
                 "metrics: [{name: m, type: item_completion, path: p, require_positive: row_count}]\n")
    with pytest.raises(ConfigError, match="require_positive must be a list"):
        load_config(p)
