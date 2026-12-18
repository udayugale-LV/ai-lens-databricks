"""AI Lens sets itself up when the app starts (`tracing.init` calls this on Databricks).

In a background thread, so it never slows or stops the app:

1. **Announces the app** on its experiment with `ailens.*` tags: app, environment, AI Lens
   version, its checks with their sample rates, last start. The AI Lens control notebook in
   Databricks (notebooks/ailens_control.py) lists every experiment carrying these tags.
2. **Reads the on/off switch**: the experiment tag `ailens.scoring`, set by that notebook
   (`stop` / `start`) or by `ailens monitor-stop` / `ailens monitor --apply`.
3. **Starts or updates automatic judging** when the switch is on, or on the first start when
   `monitoring.auto_start` is true (the default): registers new checks, replaces changed ones,
   updates sample rates, stops checks set to `enabled: false` - only what changed, the same
   actions as `ailens monitor --apply`. When the switch is off, nothing is started.

Judge checks are billed per call on the sampled traffic; code checks are free.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional

from ailens_databricks.config import AilensConfig

log = logging.getLogger("ailens.autostart")

SWITCH = "ailens.scoring"          # experiment tag: "on" | "off" (missing = never started)
ON, OFF = "on", "off"
APP_TAG = "ailens.app"
CHECKS_TAG = "ailens.checks"       # {check: [sample_rate, filter]} - the notebook's `start` reads it
MAX_TAG = 4900                     # experiment tag values are limited to about 5000 characters

# What the last sync did - read by tests and printed by nothing else.
LAST: Dict[str, object] = {}


def on_databricks(cfg: AilensConfig) -> bool:
    return cfg.databricks.tracking_uri.startswith("databricks")


def _experiment(cfg: AilensConfig):
    import mlflow
    mlflow.set_tracking_uri(cfg.databricks.tracking_uri)
    return mlflow.get_experiment_by_name(cfg.databricks.experiment)


def switch_state(cfg: AilensConfig) -> Optional[str]:
    """The switch on the experiment: "on", "off", or None when it was never set."""
    exp = _experiment(cfg)
    return (exp.tags or {}).get(SWITCH) if exp is not None else None


def set_switch(cfg: AilensConfig, value: str) -> None:
    """Turn the switch on or off (the command line does this on `monitor --apply` / `monitor-stop`)."""
    from mlflow import MlflowClient
    assert value in (ON, OFF)
    exp = _experiment(cfg)
    if exp is None:
        raise RuntimeError(f"experiment {cfg.databricks.experiment} does not exist yet")
    MlflowClient(tracking_uri=cfg.databricks.tracking_uri).set_experiment_tag(exp.experiment_id, SWITCH, value)


def checks_module(cfg: AilensConfig, config_path: Optional[str]):
    """The generated checks for this config. The committed generated_scorers.py when it matches
    ailens.yaml; otherwise built from ailens.yaml into a temporary file (registration needs the
    checks' source code in a file, so they are never built only in memory)."""
    from ailens_databricks.compiler import is_stale, load_generated, render_module
    if config_path and not is_stale(cfg, config_path):
        return load_generated(cfg)
    module, _ = render_module(cfg, Path(config_path).name if config_path else "ailens.yaml")
    import hashlib
    digest = hashlib.sha256(module.encode("utf-8")).hexdigest()[:12]
    out = Path(tempfile.gettempdir()) / f"ailens_{cfg.app}_{cfg.environment}_{digest}.py"
    if not out.is_file():
        out.write_text(module, encoding="utf-8")
    return load_generated(cfg, str(out))


def announcement(cfg: AilensConfig, generated) -> Dict[str, str]:
    """The `ailens.*` tags that describe the app on its experiment."""
    from ailens_databricks import __version__
    checks = {s.name: [cfg.metric(s.name).sample_rate, cfg.metric(s.name).filter or cfg.monitoring_filter]
              for s in generated.SCORERS}
    text = json.dumps(checks, separators=(",", ":"))
    if len(text) > MAX_TAG:      # many checks with long filters: keep the sample rates
        text = json.dumps({k: [v[0], None] for k, v in checks.items()}, separators=(",", ":"))
    return {
        APP_TAG: cfg.app,
        "ailens.environment": cfg.environment,
        "ailens.version": __version__,
        CHECKS_TAG: text[:MAX_TAG],
        "ailens.last_start": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


def sync(cfg: AilensConfig, config_path: Optional[str] = None) -> Dict[str, object]:
    """Announce the app, read the switch and start / update its automatic judging.
    Returns what it did; raises on failure (start_in_background logs and swallows)."""
    from mlflow import MlflowClient
    from ailens_databricks import monitoring
    LAST.clear()
    exp = _experiment(cfg)
    if exp is None:
        raise RuntimeError(f"experiment {cfg.databricks.experiment} does not exist")
    client = MlflowClient(tracking_uri=cfg.databricks.tracking_uri)
    generated = checks_module(cfg, config_path)
    for key, value in announcement(cfg, generated).items():
        client.set_experiment_tag(exp.experiment_id, key, value)

    state = (exp.tags or {}).get(SWITCH)
    if state == OFF:
        LAST.update(switch=OFF, done=[], note="switched off in Databricks - judging not started")
        return dict(LAST)
    if state is None and not cfg.auto_start:
        client.set_experiment_tag(exp.experiment_id, SWITCH, OFF)
        LAST.update(switch=OFF, done=[], note="monitoring.auto_start is false - switch it on in Databricks")
        return dict(LAST)

    actions = monitoring.plan(cfg, generated)
    for a in actions:
        if a.kind == "warning":
            log.warning("[ailens] %s", a.detail)
    todo = [a for a in actions if a.kind in ("register", "replace-code", "update-sampling", "stop")]
    # Someone may have pressed stop while the plan was made: check again just before acting.
    if switch_state(cfg) == OFF:
        LAST.update(switch=OFF, done=[], note="switched off in Databricks - judging not started")
        return dict(LAST)
    done: List[str] = monitoring.apply(cfg, generated, todo) if todo else []
    if state is None:
        client.set_experiment_tag(exp.experiment_id, SWITCH, ON)
    LAST.update(switch=ON, done=done, unchanged=sum(1 for a in actions if a.kind == "unchanged"),
                note="first start: judging switched on" if state is None else "")
    return dict(LAST)


def start_in_background(cfg: AilensConfig, config_path: Optional[str] = None) -> Optional[threading.Thread]:
    """Run sync() in a background thread; failures are logged, never raised into the app."""
    if not on_databricks(cfg):
        return None        # local MLflow (tests, offline dev): there is no automatic judging

    def work():
        try:
            out = sync(cfg, config_path)
            if out.get("switch") == OFF:
                log.info("[ailens] %s: %s", cfg.app, out.get("note"))
            else:
                log.info("[ailens] %s: automatic judging on (%s changed, %s unchanged)%s", cfg.app,
                         len(out.get("done") or []), out.get("unchanged", 0),
                         f" - {out['note']}" if out.get("note") else "")
        except Exception as exc:     # never break the app
            log.warning("[ailens] could not set up automatic judging for %s: %s: %s "
                        "(the app keeps running; traces are still recorded)", cfg.app, type(exc).__name__, exc)

    t = threading.Thread(target=work, name="ailens-autostart", daemon=True)
    t.start()
    return t
