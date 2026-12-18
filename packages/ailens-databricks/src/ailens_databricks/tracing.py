"""Telemetry for any LLM / agent app: MLflow Tracing on Databricks, redacted, fail-open.

Usage in an application (once, at process start, before the first LLM call):

    from ailens_databricks import tracing
    tracing.init("ailens.yaml")                     # or tracing.init(config_object)

    with tracing.request_span("chat", user_id=u, session_id=s, inputs={"question": q}) as span:
        answer = run_agent(q)                       # autologged framework calls nest here
        tracing.set_outputs(span, {"answer": answer})

    with tracing.eval_span("eval.sql_generation", payload) as ev:   # judge-facing contract
        sql = generate_sql(...)
        ev["output"] = {"sql_query": sql}

Rules this module enforces:
  * Redaction is registered BEFORE autolog, so no span is exported unmasked.
  * Any tracing failure is logged and swallowed: the app keeps serving without traces.
  * One trace per request, with user, session and environment attached, so scorers, review
    queues and dashboards can filter by them.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Dict, Optional, Union

from ailens_databricks.config import AilensConfig, load_config
from ailens_databricks.redaction import Redactor

log = logging.getLogger("ailens.tracing")

_ready = False
_config: Optional[AilensConfig] = None
_autostart = None        # the background thread that sets up automatic judging (autostart.py)

_AUTOLOG = {
    "langchain": "mlflow.langchain",   # LangChain + LangGraph
    "openai": "mlflow.openai",
    "anthropic": "mlflow.anthropic",
    "gemini": "mlflow.gemini",
    "dspy": "mlflow.dspy",
    "llama_index": "mlflow.llama_index",
    "bedrock": "mlflow.bedrock",
    "litellm": "mlflow.litellm",
}


def is_ready() -> bool:
    return _ready


def init(config: Union[str, os.PathLike, AilensConfig], *, bind_unity_catalog: bool = True,
         auto_start: bool = True) -> bool:
    """Point MLflow at the app's experiment (created on first start; optionally Unity Catalog
    storage), register redaction, enable framework autolog, then - in the background - announce
    the app and start its automatic judging (autostart.py; `auto_start=False` skips that step).
    Idempotent; returns False instead of raising."""
    global _ready, _config, _autostart
    if _ready:
        return True
    try:
        cfg = config if isinstance(config, AilensConfig) else load_config(config)
        _config = cfg
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        import mlflow

        mlflow.set_tracking_uri(cfg.databricks.tracking_uri)
        tl = cfg.databricks.trace_location
        if tl and bind_unity_catalog:
            from mlflow.entities.trace_location import UnityCatalog
            os.environ.setdefault("MLFLOW_TRACING_SQL_WAREHOUSE_ID", cfg.databricks.sql_warehouse_id or "")
            mlflow.set_experiment(
                experiment_name=cfg.databricks.experiment,
                trace_location=UnityCatalog(catalog_name=tl.catalog, schema_name=tl.schema,
                                            table_prefix=tl.table_prefix),
            )
        else:
            mlflow.set_experiment(experiment_name=cfg.databricks.experiment)

        redactor = Redactor(cfg.redaction.secret_keys, cfg.redaction.mask_emails, cfg.redaction.mask_phones)
        mlflow.tracing.configure(span_processors=[redactor.span_processor()])

        import importlib
        for name in cfg.autolog:
            module = _AUTOLOG.get(name.lower())
            if not module:
                log.warning("[ailens] unknown autolog integration '%s' (known: %s)", name, sorted(_AUTOLOG))
                continue
            kwargs = {"silent": True}
            if name.lower() == "langchain":
                # Keeps manual eval spans nested inside autologged LangGraph spans in async runs.
                kwargs["run_tracer_inline"] = True
            importlib.import_module(module).autolog(**kwargs)

        _ready = True
        log.info("[ailens] tracing enabled -> %s experiment=%s%s", cfg.databricks.tracking_uri,
                 cfg.databricks.experiment, f" (UC {tl.catalog}.{tl.schema})" if tl else "")
    except Exception as exc:  # fail open
        log.warning("[ailens] tracing init failed, continuing without tracing: %s", exc)
        _ready = False
    if _ready and auto_start:
        try:
            from ailens_databricks import autostart
            path = None if isinstance(config, AilensConfig) else str(config)
            _autostart = autostart.start_in_background(cfg, path)
        except Exception as exc:  # fail open
            log.warning("[ailens] automatic judging setup failed to start: %s", exc)
    return _ready


@contextmanager
def request_span(name: str, *, user_id: Optional[str], session_id: Optional[str],
                 inputs: Optional[Dict[str, Any]] = None, tags: Optional[Dict[str, str]] = None,
                 client_request_id: Optional[str] = None):
    """Root span for one request. Yields the span, or None when tracing is off. Exceptions in the
    body propagate (the span records them); tracing setup failures never do."""
    if not _ready:
        yield None
        return
    try:
        import mlflow
        cm = mlflow.start_span(name=name, span_type="AGENT")
    except Exception as exc:
        log.warning("[ailens] request span setup failed: %s", exc)
        yield None
        return
    with cm as span:
        try:
            if inputs is not None:
                span.set_inputs(inputs)
            base_tags = {"environment": _config.environment if _config else "dev",
                         "app": _config.app if _config else "unknown"}
            kwargs: Dict[str, Any] = {"tags": {**base_tags, **(tags or {})}}
            if user_id:
                kwargs["user"] = user_id
            if session_id:
                kwargs["session_id"] = session_id
            if client_request_id:
                kwargs["client_request_id"] = client_request_id
            mlflow.update_current_trace(**kwargs)
        except Exception as exc:
            log.warning("[ailens] trace context failed: %s", exc)
        yield span


def set_outputs(span: Any, outputs: Any) -> None:
    if span is None:
        return
    try:
        span.set_outputs(outputs)
    except Exception as exc:
        log.warning("[ailens] span output failed: %s", exc)


def _attr_safe(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in (meta or {}).items()}


class _EvalSpan:
    """Shared body of the sync and async eval_span context managers."""

    def __init__(self, name: str, payload: Any, metadata: Optional[Dict[str, Any]]):
        self.name, self.payload, self.metadata = name, payload, dict(metadata or {})
        self.ev: Dict[str, Any] = {"output": None, "metadata": {}}
        self._cm = None
        self._span = None

    def enter(self) -> Dict[str, Any]:
        if not _ready:
            return self.ev
        try:
            import mlflow
            payload = self.payload() if callable(self.payload) else self.payload
            self._cm = mlflow.start_span(name=self.name, span_type="CHAIN", attributes=_attr_safe(self.metadata))
            self._span = self._cm.__enter__()
            self._span.set_inputs(payload)
        except Exception as exc:
            log.warning("[ailens] eval span '%s' setup failed: %s", self.name, exc)
            self._cm = self._span = None
        return self.ev

    def exit(self, exc_info) -> None:
        if self._span is not None:
            try:
                self._span.set_outputs(self.ev["output"])
                self._span.set_attributes(_attr_safe({**self.metadata, **(self.ev["metadata"] or {})}))
            except Exception as exc:
                log.warning("[ailens] eval span '%s' update failed: %s", self.name, exc)
        if self._cm is not None:
            self._cm.__exit__(*exc_info)


@contextmanager
def eval_span(name: str, payload: Any, metadata: Optional[Dict[str, Any]] = None):
    """A stably named span whose inputs/outputs ARE the judge contract (what a span_prompt_judge
    metric reads). `payload` may be a dict or a zero-arg callable (computed only when tracing is on).
    Assign `ev["output"]` inside the block."""
    s = _EvalSpan(name, payload, metadata)
    ev = s.enter()
    import sys
    try:
        yield ev
    except BaseException:
        s.exit(sys.exc_info())
        raise
    s.exit((None, None, None))


@asynccontextmanager
async def aeval_span(name: str, payload: Any, metadata: Optional[Dict[str, Any]] = None):
    """Async form of eval_span for async agent nodes."""
    s = _EvalSpan(name, payload, metadata)
    ev = s.enter()
    import sys
    try:
        yield ev
    except BaseException:
        s.exit(sys.exc_info())
        raise
    s.exit((None, None, None))


def flush() -> None:
    """Flush async export at shutdown so no trace is lost."""
    if not _ready:
        return
    try:
        import mlflow
        mlflow.flush_trace_async_logging()
    except Exception:
        pass
