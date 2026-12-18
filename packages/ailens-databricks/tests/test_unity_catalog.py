"""Unity Catalog settings, table names and the governance SQL (no Databricks needed)."""
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def app(tmp_path, monkeypatch):
    for k in ("AILENS_UC_CATALOG", "AILENS_SQL_WAREHOUSE_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AILENS_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    shutil.copytree(FIX, tmp_path / "app")
    return tmp_path / "app"


def _write(app, **db):
    raw = yaml.safe_load((app / "ailens.yaml").read_text())
    raw["databricks"].update(db)
    p = app / "uc.yaml"
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    return p


def test_empty_catalog_means_experiment_storage(app):
    from ailens_databricks.config import load_config
    p = _write(app, trace_location={"catalog": "", "schema": "ai_lens", "table_prefix": "prism"})
    assert load_config(p).databricks.trace_location is None


def test_switched_on_from_the_terminal(app, monkeypatch):
    from ailens_databricks.config import ConfigError, load_config
    p = _write(app, sql_warehouse_id="${AILENS_SQL_WAREHOUSE_ID:-}",
               trace_location={"catalog": "${AILENS_UC_CATALOG:-}", "schema": "ai_lens", "table_prefix": "prism"})
    assert load_config(p).databricks.trace_location is None
    monkeypatch.setenv("AILENS_UC_CATALOG", "lv_ai")
    with pytest.raises(ConfigError, match="sql_warehouse_id is required"):
        load_config(p)
    monkeypatch.setenv("AILENS_SQL_WAREHOUSE_ID", "wh1")
    c = load_config(p)
    assert c.databricks.trace_tables() == {
        "spans": "lv_ai.ai_lens.prism_otel_spans", "logs": "lv_ai.ai_lens.prism_otel_logs",
        "annotations": "lv_ai.ai_lens.prism_otel_annotations", "metrics": "lv_ai.ai_lens.prism_otel_metrics"}
    assert c.databricks.resolved_review_table() == "lv_ai.ai_lens.ailens_reviews"


def test_tables_are_named_after_the_app_by_default(app):
    """One shared schema holds every AI app: each gets <app>_otel_* tables unless told otherwise."""
    from ailens_databricks.config import ConfigError, load_config
    p = _write(app, sql_warehouse_id="wh1", trace_location={"catalog": "c", "schema": "s"})
    c = load_config(p)
    prefix = c.app.lower().replace("-", "_")
    assert c.databricks.trace_location.table_prefix == prefix
    assert c.databricks.trace_tables()["spans"] == f"c.s.{prefix}_otel_spans"
    p = _write(app, sql_warehouse_id="wh1", trace_location={"catalog": "c", "schema": "s", "table_prefix": "pr ism"})
    with pytest.raises(ConfigError, match="table_prefix"):
        load_config(p)


@pytest.mark.parametrize("given,expected", [
    ("07def55129bf5da4", "07def55129bf5da4"),
    ("/sql/1.0/warehouses/07def55129bf5da4", "07def55129bf5da4"),       # pasted HTTP path (15 Dec 2026)
    (" /sql/1.0/warehouses/07def55129bf5da4/ ", "07def55129bf5da4"),
    ("", None),
])
def test_warehouse_id_from_id_or_http_path(app, given, expected):
    from ailens_databricks.config import load_config
    assert load_config(_write(app, sql_warehouse_id=given)).databricks.sql_warehouse_id == expected


def test_warehouse_id_that_is_neither_is_refused(app):
    from ailens_databricks.config import ConfigError, load_config
    with pytest.raises(ConfigError, match="warehouse ID"):
        load_config(_write(app, sql_warehouse_id="https://adb-1.azuredatabricks.net/sql/warehouses"))


def test_real_table_names_from_databricks_win(app):
    from ailens_databricks.cli import _trace_table_names
    from ailens_databricks.config import load_config
    c = load_config(_write(app, sql_warehouse_id="wh1",
                           trace_location={"catalog": "c", "schema": "s", "table_prefix": "prism"}))
    loc = SimpleNamespace(full_otel_spans_table_name="c.s.prism_otel_spans_v2", full_otel_logs_table_name=None,
                          full_annotations_table_name="c.s.prism_otel_annotations")
    names = _trace_table_names(c, SimpleNamespace(experiment_id="9", trace_location=loc))
    assert names["spans"] == "c.s.prism_otel_spans_v2"            # reported by Databricks
    assert names["logs"] == "c.s.prism_otel_logs"                 # not reported: from the prefix
    assert names["metrics"] == "c.s.prism_otel_metrics"


def test_governance_sql_has_all_four_tables(app, capsys):
    from ailens_databricks import cli
    p = _write(app, sql_warehouse_id="wh1", trace_location={"catalog": "lv_ai", "schema": "ai_lens", "table_prefix": "prism"})
    cli.main(["sql", str(p), "governance"])
    out = capsys.readouterr().out
    for kind in ("spans", "logs", "annotations", "metrics"):
        assert f"GRANT MODIFY, SELECT ON TABLE lv_ai.ai_lens.prism_otel_{kind}" in out
    assert "<spans_table>" not in out and "CREATE SCHEMA IF NOT EXISTS lv_ai.ai_lens" in out
    assert "lv_ai.ai_lens.ailens_reviews" in out


def test_governance_sql_without_uc_keeps_placeholders(app, capsys):
    from ailens_databricks import cli
    cli.main(["sql", str(app / "ailens.yaml"), "governance"])
    out = capsys.readouterr().out
    assert "<spans_table>" in out and "<metrics_table>" in out


def test_migration_notebook_is_a_databricks_notebook():
    nb = Path(__file__).parents[1] / "notebooks" / "migrate_traces_to_uc.py"
    text = nb.read_text(encoding="utf-8")
    assert text.startswith("# Databricks notebook source")
    assert "from databricks.migrations.migrate_traces_to_uc import run" in text
    assert "databricks-agents>=1.10.1" in text
