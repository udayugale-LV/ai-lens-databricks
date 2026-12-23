"""AI Lens sets itself up when the app starts, and the on/off switch in Databricks.

Local sqlite MLflow store. Databricks automatic monitoring (the scorer registry) is replaced by
a small in-memory fake that behaves like MLflow 3.18.1: register() + start() turn a check on,
stop() sets its sample rate to 0, start() on a stopped check turns it on again.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"
NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "ailens_control.py"


@pytest.fixture(scope="module")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="ailens-auto-"))
    os.environ["AILENS_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    app = tmp / "app"
    shutil.copytree(FIX, app)
    old = os.getcwd()
    os.chdir(tmp)
    yield app
    os.chdir(old)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def cfg(env):
    import mlflow
    from ailens_databricks.config import load_config
    c = load_config(env / "ailens.yaml")
    mlflow.set_tracking_uri(c.databricks.tracking_uri)
    exp = mlflow.get_experiment_by_name(c.databricks.experiment)
    if exp is not None:                       # every test starts from a fresh experiment
        mlflow.MlflowClient().rename_experiment(exp.experiment_id, f"old-{exp.experiment_id}")
        mlflow.MlflowClient().delete_experiment(exp.experiment_id)
    mlflow.set_experiment(c.databricks.experiment)
    return c


class _Registered:
    def __init__(self, name, call_source):
        self.name, self.sample_rate, self.filter_string = name, None, None
        self._cached_dump = {"call_source": call_source}

    def start(self, *, name=None, experiment_id=None, sampling_config=None):
        self.sample_rate, self.filter_string = sampling_config.sample_rate, sampling_config.filter_string
        return self

    def update(self, *, name=None, experiment_id=None, sampling_config=None):
        return self.start(sampling_config=sampling_config)

    def stop(self, *, name=None, experiment_id=None):
        self.sample_rate = 0.0
        return self


@pytest.fixture
def registry(monkeypatch):
    """The fake Databricks scorer registry: {check name: _Registered}; calls lists every change."""
    import mlflow.genai.scorers as sc
    from mlflow.genai.scorers.base import Scorer
    reg, calls = {}, []

    def register(self, *, name=None, experiment_id=None):
        calls.append(("register", self.name))
        reg[self.name] = _Registered(self.name, self.model_dump()["call_source"])
        return reg[self.name]
    monkeypatch.setattr(Scorer, "register", register)
    monkeypatch.setattr(sc, "list_scorers", lambda experiment_id=None: list(reg.values()))
    monkeypatch.setattr(sc, "get_scorer", lambda name, experiment_id=None, version=None: reg[name])
    reg_calls = type("R", (dict,), {})(reg)
    reg_calls.calls = calls
    reg_calls.store = reg
    return reg_calls


def _tags(cfg):
    import mlflow
    return mlflow.get_experiment_by_name(cfg.databricks.experiment).tags


def test_auto_start_setting(env, tmp_path):
    import yaml
    from ailens_databricks.config import ConfigError, load_config
    assert load_config(env / "ailens.yaml").auto_start is True                 # on by default
    raw = yaml.safe_load((env / "ailens.yaml").read_text())
    for value, want in (("false", False), ("no", False), (True, True), ("off", False)):
        raw["monitoring"] = {"auto_start": value}
        p = env / "auto.yaml"
        p.write_text(yaml.safe_dump(raw))
        assert load_config(p).auto_start is want
    raw["monitoring"] = {"auto_start": "maybe"}
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="auto_start"):
        load_config(p)


def test_first_start_announces_the_app_and_turns_judging_on(cfg, env, registry):
    from ailens_databricks import __version__, autostart
    out = autostart.sync(cfg, str(env / "ailens.yaml"))
    tags = _tags(cfg)
    assert tags[autostart.SWITCH] == "on" and out["note"] == "first start: judging switched on"
    assert tags["ailens.app"] == "prism-test" and tags["ailens.environment"] == "test"
    assert tags["ailens.version"] == __version__ and tags["ailens.last_start"].endswith("UTC")
    checks = json.loads(tags["ailens.checks"])
    assert set(checks) == {m.name for m in cfg.enabled_metrics}
    assert checks["sql_safety"] == [cfg.metric("sql_safety").sample_rate, None]
    assert {n for k, n in registry.calls if k == "register"} == set(checks)        # every check registered
    assert all(r.sample_rate == cfg.metric(n).sample_rate for n, r in registry.store.items())

    registry.calls.clear()                                                          # app restarts
    out = autostart.sync(cfg, str(env / "ailens.yaml"))
    assert registry.calls == [] and out["done"] == [] and out["unchanged"] == len(checks)


def test_switched_off_in_databricks_the_app_does_not_start_judging(cfg, env, registry):
    from ailens_databricks import autostart
    autostart.set_switch(cfg, autostart.OFF)
    out = autostart.sync(cfg, str(env / "ailens.yaml"))
    assert out["switch"] == "off" and registry.calls == [] and not registry.store
    assert _tags(cfg)["ailens.app"] == "prism-test"                                 # still listed in the notebook
    autostart.set_switch(cfg, autostart.ON)
    autostart.sync(cfg, str(env / "ailens.yaml"))
    assert len(registry.store) == len(cfg.enabled_metrics)


def test_switch_pressed_while_the_app_was_starting(cfg, env, registry, monkeypatch):
    from ailens_databricks import autostart, monitoring
    real_plan = monitoring.plan

    def plan_then_someone_stops(*a, **k):
        actions = real_plan(*a, **k)
        autostart.set_switch(cfg, autostart.OFF)
        return actions
    monkeypatch.setattr(monitoring, "plan", plan_then_someone_stops)
    out = autostart.sync(cfg, str(env / "ailens.yaml"))
    assert out["switch"] == "off" and not registry.store


def test_auto_start_false_waits_for_the_switch(cfg, env, registry, monkeypatch):
    from ailens_databricks import autostart
    monkeypatch.setattr(cfg, "auto_start", False)
    out = autostart.sync(cfg, str(env / "ailens.yaml"))
    assert _tags(cfg)[autostart.SWITCH] == "off" and not registry.store
    assert "auto_start is false" in out["note"]


def test_a_changed_check_is_replaced_and_a_disabled_one_stopped(cfg, env, registry, monkeypatch):
    from ailens_databricks import autostart
    autostart.sync(cfg, str(env / "ailens.yaml"))
    registry.store["sql_safety"]._cached_dump["call_source"] = "OLD CODE"      # ailens.yaml was edited
    monkeypatch.setattr(cfg.metric("chart_task_completion"), "enabled", False)
    registry.calls.clear()
    out = autostart.sync(cfg, None)          # config given as an object: checks built from it
    assert "replace-code: sql_safety" in out["done"] and "stop: chart_task_completion" in out["done"]
    assert registry.store["chart_task_completion"].sample_rate == 0.0


def test_checks_come_from_the_yaml_when_the_generated_file_is_old(cfg, env):
    from ailens_databricks import autostart
    from ailens_databricks.compiler import GENERATED_FILE, compile_config
    compile_config(cfg, str(env / "ailens.yaml"))
    fresh = autostart.checks_module(cfg, str(env / "ailens.yaml"))
    # resolve(): on Windows the temp folder may come back as a short 8.3 name (UDAYBH~1.LV)
    assert Path(fresh.__file__).resolve() == (env / GENERATED_FILE).resolve()
    (env / GENERATED_FILE).write_text("SCORERS = []\nMETRICS = {}\n")          # forgot `ailens compile`
    built = autostart.checks_module(cfg, str(env / "ailens.yaml"))
    assert Path(built.__file__).parent.resolve() == Path(tempfile.gettempdir()).resolve()
    assert {s.name for s in built.SCORERS} == {m.name for m in cfg.enabled_metrics}


def test_tracing_init_starts_it_only_on_databricks(env, monkeypatch):
    from ailens_databricks import autostart, tracing
    from ailens_databricks.config import load_config
    cfg = load_config(env / "ailens.yaml")
    assert autostart.start_in_background(cfg) is None                       # local MLflow: nothing to do
    seen = []
    monkeypatch.setattr(autostart, "start_in_background", lambda c, p=None: seen.append(p))
    monkeypatch.setattr(tracing, "_ready", False)
    assert tracing.init(str(env / "ailens.yaml"), bind_unity_catalog=False)
    assert seen == [str(env / "ailens.yaml")]
    monkeypatch.setattr(tracing, "_ready", False)
    assert tracing.init(cfg, bind_unity_catalog=False, auto_start=False)
    assert seen == [str(env / "ailens.yaml")]                               # not called again


def test_a_failure_never_reaches_the_app(cfg, monkeypatch, caplog):
    from ailens_databricks import autostart
    monkeypatch.setattr(autostart, "on_databricks", lambda c: True)

    def broken(*a, **k):
        raise PermissionError("PERMISSION_DENIED: cannot register scorers")
    monkeypatch.setattr(autostart, "sync", broken)
    autostart.start_in_background(cfg).join(10)
    assert "could not set up automatic judging" in caplog.text and "PERMISSION_DENIED" in caplog.text


def test_command_line_stop_and_apply_flip_the_switch(cfg, env, registry, capsys):
    from ailens_databricks import autostart, cli
    from ailens_databricks.compiler import compile_config
    compile_config(cfg, str(env / "ailens.yaml"))
    path = str(env / "ailens.yaml")
    cli.main(["monitor", path])
    assert "switch in Databricks (ailens.scoring): not set yet" in capsys.readouterr().out
    cli.main(["monitor", path, "--apply"])
    assert _tags(cfg)[autostart.SWITCH] == "on"
    cli.main(["monitor-stop", path, "--yes"])
    assert _tags(cfg)[autostart.SWITCH] == "off" and "will not start them again" in capsys.readouterr().out
    assert all(r.sample_rate == 0.0 for r in registry.store.values())


# ---- the AI Lens control notebook --------------------------------------------------------------

class _Widgets:
    def __init__(self, values):
        self.values = values

    def dropdown(self, name, default, choices, label):
        self.values.setdefault(name, default)

    def text(self, name, default, label):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]


def _run_notebook(monkeypatch, action, app=""):
    """Run the notebook's Python cells as Databricks would, with its widgets filled in."""
    import mlflow
    code = []
    for line in NOTEBOOK.read_text().splitlines():
        if line.startswith("# MAGIC") or "restartPython" in line:
            continue
        code.append(line)
    shown = []
    monkeypatch.setattr(mlflow, "set_tracking_uri",
                        lambda uri, _real=mlflow.set_tracking_uri: None if uri == "databricks" else _real(uri))
    ns = {"dbutils": type("D", (), {"widgets": _Widgets({"action": action, "app": app})})(),
          "display": shown.append}
    exec(compile("\n".join(code), str(NOTEBOOK), "exec"), ns)
    return ns, shown


def test_notebook_lists_stops_and_starts_an_ai_system(cfg, env, registry, monkeypatch, capsys):
    from ailens_databricks import autostart
    autostart.sync(cfg, str(env / "ailens.yaml"))
    n = len(cfg.enabled_metrics)

    _, shown = _run_notebook(monkeypatch, "status")
    row = shown[0].to_dict("records")[0]
    assert row["app"] == "prism-test" and row["switch"] == "on" and row["checks running"] == f"{n} of {n}"

    _run_notebook(monkeypatch, "stop", "prism-test")
    assert "switched OFF. Stopped 4 checks" in capsys.readouterr().out
    assert _tags(cfg)[autostart.SWITCH] == "off" and all(r.sample_rate == 0.0 for r in registry.store.values())
    assert autostart.sync(cfg, str(env / "ailens.yaml"))["switch"] == "off"      # app restart: stays off

    del registry.store["sql_safety"]                       # e.g. a check added to ailens.yaml since
    _run_notebook(monkeypatch, "start", cfg.databricks.experiment)
    out = capsys.readouterr().out
    assert "switched ON. Started 3 checks" in out and "next time the app starts: sql_safety" in out
    assert all(r.sample_rate == cfg.metric(k).sample_rate for k, r in registry.store.items())
    assert autostart.sync(cfg, str(env / "ailens.yaml"))["done"] == ["register: sql_safety"]


def test_notebook_explains_a_wrong_app_name(cfg, env, registry, monkeypatch):
    from ailens_databricks import autostart
    autostart.sync(cfg, str(env / "ailens.yaml"))
    with pytest.raises(ValueError, match="no AI system called 'shopease'. Known: prism-test"):
        _run_notebook(monkeypatch, "stop", "shopease")
