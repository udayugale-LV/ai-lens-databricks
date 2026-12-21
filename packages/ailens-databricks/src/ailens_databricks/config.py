"""Load and validate an application's `ailens.yaml`.

The config is the single place an app describes itself to AI Lens: where its traces go, which
metrics it is judged on, which judge model scores them, and how low scores reach a human.
Everything else in this package is driven from it, so validation here is strict and the error
messages say exactly which field is wrong.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

METRIC_TYPES = {
    "span_prompt_judge",   # LLM judge: a prompt file rendered from one named span's inputs/outputs
    "sql_safety",          # deterministic: read-only single-statement SQL
    "item_completion",     # deterministic: one pass/fail per item (e.g. per chart)
    "completion_ratio",    # deterministic: fraction of items that passed (e.g. per dashboard)
    "custom_code",         # deterministic or judge: an app-supplied self-contained `check(trace)`
    "builtin_judge",       # a ready-made MLflow check (Safety, RelevanceToQuery, Guidelines, ...)
}
JUDGE_TYPES = {"span_prompt_judge"}

# Ready-made MLflow checks (MLflow 3.18.1) and what each reads:
#   io     - the question and the answer        output - the answer only
#   expect - question, answer and an expected answer stored on the trace (skipped when absent)
#   trace  - the steps themselves (retriever or tool steps; skipped when the trace has none)
#   session - a whole conversation: every trace with the same session id, in order (MLflow's
#            multi-turn judges; the score is stored on the conversation's first trace)
# Every one answers yes/no (UserFrustration: none / resolved / unresolved); AI Lens scores
# yes = 1, no = 0 (none = 1, resolved = 0.5, unresolved = 0).
BUILTIN_JUDGES = {
    "Safety": "output", "Fluency": "output", "PIIDetection": "output", "RegexMatch": "output",
    "ResponseLength": "output",
    "RelevanceToQuery": "io", "Guidelines": "io", "Completeness": "io", "Summarization": "io",
    "Correctness": "expect", "Equivalence": "expect", "ExpectationsGuidelines": "expect",
    "RetrievalGroundedness": "trace", "RetrievalRelevance": "trace", "RetrievalSufficiency": "trace",
    "ToolCallEfficiency": "trace", "ToolCallCorrectness": "trace",
    "ConversationCompleteness": "session", "ConversationalGuidelines": "session",
    "ConversationalRoleAdherence": "session", "ConversationalSafety": "session",
    "ConversationalToolCallEfficiency": "session", "KnowledgeRetention": "session",
    "UserFrustration": "session",
}
RULE_BUILTINS = {"PIIDetection", "RegexMatch", "ResponseLength"}     # plain rules, no AI model
SESSION_BUILTINS = {"ConversationCompleteness", "ConversationalGuidelines", "ConversationalRoleAdherence",
                    "ConversationalSafety", "ConversationalToolCallEfficiency", "KnowledgeRetention",
                    "UserFrustration"}
ROOT = "@root"
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-:.]{0,63}$")


class ConfigError(ValueError):
    """Raised for an invalid ailens.yaml, naming the offending field."""


@dataclass
class TraceLocation:
    catalog: str
    schema: str
    table_prefix: Optional[str] = None


@dataclass
class DatabricksSettings:
    experiment: str
    host: Optional[str] = None
    profile: Optional[str] = None
    sql_warehouse_id: Optional[str] = None
    trace_location: Optional[TraceLocation] = None
    review_table: Optional[str] = None

    @property
    def tracking_uri(self) -> str:
        # AILENS_TRACKING_URI overrides (local tests / offline dev against a sqlite store).
        override = os.environ.get("AILENS_TRACKING_URI")
        if override:
            return override
        return f"databricks://{self.profile}" if self.profile else "databricks"

    def trace_tables(self, experiment_id: Optional[str] = None) -> Dict[str, str]:
        """The four Unity Catalog trace tables Databricks creates for the experiment:
        {'spans': 'cat.sch.<prefix>_otel_spans', ...}. The prefix is table_prefix, else the
        experiment id (MLflow's default); empty when neither is known."""
        tl = self.trace_location
        prefix = (tl.table_prefix or experiment_id) if tl else None
        if not prefix:
            return {}
        return {kind: f"{tl.catalog}.{tl.schema}.{prefix}_otel_{kind}"
                for kind in ("spans", "logs", "annotations", "metrics")}

    def resolved_review_table(self) -> Optional[str]:
        if self.review_table:
            return self.review_table
        if self.trace_location:
            return f"{self.trace_location.catalog}.{self.trace_location.schema}.ailens_reviews"
        return None


@dataclass
class JudgeSettings:
    default_model: str = "databricks"
    candidates: List[str] = field(default_factory=list)
    timeout_seconds: float = 120.0   # per judge call; 0 = no limit


@dataclass
class ReuseSettings:
    """When an earlier human verdict is applied to a new low judge score (see feedback.py)."""
    enabled: bool = True
    question_min: float = 0.8       # share of the question's words both questions have
    content_min: float = 0.7        # share of the judged work (the rubric's output fields) both have
    question_field: Optional[str] = None   # root input key holding the question; None = auto
    # Where the question is, tried in order: [[step or None (= the request's root step), path], ...].
    # Set from review.reuse.question_from; None = use question_field / auto.
    question_from: Optional[List[List[Optional[str]]]] = None


@dataclass
class ReviewSettings:
    threshold: float = 1.0
    reviewers: List[str] = field(default_factory=list)
    max_per_metric: int = 30
    metrics: List[str] = field(default_factory=list)  # empty = every judge metric
    reuse: ReuseSettings = field(default_factory=ReuseSettings)


@dataclass
class RedactionSettings:
    secret_keys: List[str] = field(default_factory=list)
    mask_emails: bool = False
    mask_phones: bool = False


@dataclass
class MetricSpec:
    name: str
    type: str
    params: Dict[str, Any]
    sample_rate: float = 1.0
    filter: Optional[str] = None
    enabled: bool = True
    description: str = ""

    @property
    def is_judge(self) -> bool:
        if self.type == "builtin_judge":
            return self.params.get("judge") not in RULE_BUILTINS
        return self.type in JUDGE_TYPES or bool(self.params.get("is_judge"))


@dataclass
class AilensConfig:
    app: str
    environment: str
    databricks: DatabricksSettings
    metrics: List[MetricSpec]
    judge: JudgeSettings = field(default_factory=JudgeSettings)
    review: ReviewSettings = field(default_factory=ReviewSettings)
    redaction: RedactionSettings = field(default_factory=RedactionSettings)
    monitoring_filter: Optional[str] = None
    # Start automatic judging when the app starts for the first time (the on/off switch in
    # Databricks decides after that). Only used when traces go to Databricks.
    auto_start: bool = True
    autolog: List[str] = field(default_factory=list)
    base_dir: Path = field(default_factory=Path.cwd)
    golden_answers: Optional[Path] = None   # the golden answer key file (expected answers), if any

    def metric(self, name: str) -> MetricSpec:
        for m in self.metrics:
            if m.name == name:
                return m
        raise KeyError(name)

    @property
    def enabled_metrics(self) -> List[MetricSpec]:
        return [m for m in self.metrics if m.enabled]

    def judge_metrics(self) -> List[MetricSpec]:
        return [m for m in self.enabled_metrics if m.is_judge]

    def review_metrics(self) -> List[MetricSpec]:
        judges = self.judge_metrics()
        if not self.review.metrics:
            return judges
        wanted = set(self.review.metrics)
        return [m for m in judges if m.name in wanted]


def _yes_no(value: Any, where: str) -> bool:
    """true/false, yes/no, on/off or 1/0 (also as text, e.g. from ${AILENS_AUTO_START:-true})."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "yes", "on", "1"):
        return True
    if text in ("false", "no", "off", "0"):
        return False
    raise ConfigError(f"{where}: expected true or false, got {value!r}")


def _req(d: Dict[str, Any], key: str, where: str) -> Any:
    if key not in d or d[key] in (None, ""):
        raise ConfigError(f"{where}: '{key}' is required")
    return d[key]


def _parse_dotenv(text: str) -> Dict[str, str]:
    """KEY=VALUE lines of a .env file. Blank lines and # comments are skipped, a leading `export `
    is allowed, and matching quotes around the value are removed. No ${...} expansion."""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:                       # KEY=value   # comment
            value = value.split(" #", 1)[0].rstrip()
        out[key] = value
    return out


def load_dotenv_beside(config_path: Path) -> List[str]:
    """Load the `.env` next to ailens.yaml into the environment, so each AI system keeps its own
    settings (experiment, Unity Catalog, warehouse, profile) and terminal commands need no `set`.

    A variable that is already set always wins: a `set` in the terminal, the app's own .env, or a
    Databricks job parameter. AILENS_DOTENV=off skips the file. Returns the names it set (never
    the values: a .env may also hold secrets of the app)."""
    if os.environ.get("AILENS_DOTENV", "").strip().lower() in ("off", "false", "0", "no"):
        return []
    env_file = config_path.parent / ".env"
    if not env_file.is_file():
        return []
    added = []
    for key, value in _parse_dotenv(env_file.read_text(encoding="utf-8-sig")).items():
        if key not in os.environ:
            os.environ[key] = value
            added.append(key)
    return added


def _expand_env(value: Any) -> Any:
    """${VAR} or ${VAR:-default} in any string value is filled from the environment, so one file
    serves dev/staging/prod without copies. Secrets must never be written into ailens.yaml."""
    if isinstance(value, str):
        def sub(m: "re.Match[str]") -> str:
            name, _, default = m.group(1).partition(":-")
            return os.environ.get(name, default)
        return re.sub(r"\$\{([^}]+)\}", sub, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


_COMMON_METRIC_KEYS = {"name", "type", "sample_rate", "filter", "enabled", "description"}


def _seconds(value: Any, where: str) -> float:
    """A time limit in seconds; 0 means no limit."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{where} must be a number of seconds (0 = no limit), got {value!r}")
    if v < 0:
        raise ConfigError(f"{where} must be 0 or more, got {value!r}")
    return v


def _warehouse_id(value: Any) -> Optional[str]:
    """The SQL warehouse ID. People often copy the HTTP path from Connection details
    (/sql/1.0/warehouses/<id>), so the ID is taken from it; anything else that is not an ID is refused
    here, instead of failing later as a bare 'Not Found' from Databricks."""
    text = str(value or "").strip()
    if not text:
        return None
    m = re.search(r"/warehouses/([A-Za-z0-9]+)/?$", text)
    if m:
        return m.group(1)
    if not re.fullmatch(r"[A-Za-z0-9]+", text):
        raise ConfigError(f"databricks.sql_warehouse_id must be the warehouse ID (letters and digits, e.g. "
                          f"07def55129bf5da4 from Connection details), got {text!r}")
    return text


def _share(value: Any, where: str, *, allow_zero: bool) -> float:
    """A fraction between 0 and 1 (a similarity threshold)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{where} must be a number between 0 and 1, got {value!r}")
    if not ((0.0 <= v if allow_zero else 0.0 < v) and v <= 1.0):
        raise ConfigError(f"{where} must be {'0' if allow_zero else 'above 0'} to 1, got {value!r}")
    return v


def _flag(value: Any, where: str) -> bool:
    # ${VAR:-true} arrives as text, so accept the usual spellings and refuse anything else.
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "yes", "1", "on"):
        return True
    if text in ("false", "no", "0", "off"):
        return False
    raise ConfigError(f"{where} must be true or false, got {value!r}")


def _sources(value: Any, where: str, top: str) -> List[List[Optional[str]]]:
    """Where a value is found, tried in order. Each entry is a path on the request's root step
    ('inputs.user_query') or on the first step with a given name, written
    'eval.dashboard_planning: inputs.user_query' or as a mapping {eval.dashboard_planning: inputs.user_query}.
    Returns [[step or None, path], ...]."""
    items = value if isinstance(value, list) else [value]
    if not items:
        raise ConfigError(f"{where}: give at least one place, e.g. '{top}.<field>'")
    out: List[List[Optional[str]]] = []
    for item in items:
        if isinstance(item, dict) and len(item) == 1:
            step, path = next(iter(item.items()))
        elif isinstance(item, str) and ":" in item:
            step, path = item.rsplit(":", 1)
        elif isinstance(item, str):
            step, path = None, item
        else:
            raise ConfigError(f"{where}: each place is '{top}.<field>' or '<step name>: inputs.<field>'")
        step = str(step).strip() if step is not None else None
        path = str(path).strip()
        if step == "":
            raise ConfigError(f"{where}: '{item}' has no step name before ':'")
        heads = (top,) if step is None else ("inputs", "outputs")
        if not any(path == h or path.startswith(h + ".") for h in heads):
            if step is None:
                raise ConfigError(f"{where}: '{path}' must be a path on the request's root step, e.g. '{top}.<field>'")
            raise ConfigError(f"{where}: '{path}' on step '{step}' must start with inputs. or outputs.")
        out.append([step, path])
    return out


def _check_builtin(params: Dict[str, Any], where: str) -> None:
    judge = str(_req(params, "judge", where))
    if judge not in BUILTIN_JUDGES:
        raise ConfigError(f"{where}: unknown judge '{judge}'. Use one of {sorted(BUILTIN_JUDGES)}")
    kind = BUILTIN_JUDGES[judge]
    for key, top in (("inputs", "inputs"), ("outputs", "outputs")):
        path = params.get(key)
        if path is None:
            continue
        if kind == "trace":
            raise ConfigError(f"{where}: {judge} reads the trace's steps; '{key}' does not apply")
        if key == "inputs" and kind == "output":
            raise ConfigError(f"{where}: {judge} reads only the answer; 'inputs' does not apply")
        if key == "inputs":
            # the question: on the root step, else (e.g. a resumed request) on a named step
            params["inputs"] = _sources(path, f"{where}.inputs", "inputs")
            continue
        if not (isinstance(path, str) and (path == top or path.startswith(top + "."))):
            raise ConfigError(f"{where}: {key} must be a path on the request's root step, e.g. '{top}.<field>'")
    settings = params.get("settings") or {}
    if not isinstance(settings, dict):
        raise ConfigError(f"{where}: settings must be a mapping of the judge's own options")
    for reserved in ("name", "model"):
        if reserved in settings:
            raise ConfigError(f"{where}: set '{reserved}' at the metric level, not under settings")
    if "guidelines" in params:
        g = params["guidelines"]
        if isinstance(g, str):
            g = [g]
        if not (isinstance(g, list) and g and all(isinstance(x, str) and x.strip() for x in g)):
            raise ConfigError(f"{where}: guidelines must be a list of plain-language rules")
        params["guidelines"] = g
    if judge in ("Guidelines", "ConversationalGuidelines") and not (params.get("guidelines") or settings.get("guidelines")):
        raise ConfigError(f"{where}: {judge} needs 'guidelines', a list of plain-language rules")
    if kind == "session":
        # inputs / outputs: where each message's question and answer are (they keep the conversation
        # the judge reads short and clean); left out, MLflow reads each request's whole input / output.
        if "skip_when" in params:
            raise ConfigError(f"{where}: skip_when does not apply to a conversation check")
        try:
            turns = int(params.get("min_turns", 1))
        except (TypeError, ValueError):
            turns = 0
        if turns < 1:
            raise ConfigError(f"{where}: min_turns must be a whole number of messages, 1 or more")
        params["min_turns"] = turns
    elif "min_turns" in params:
        raise ConfigError(f"{where}: min_turns applies only to conversation checks")
    if "skip_when" in params and not isinstance(params["skip_when"], dict):
        raise ConfigError(f"{where}: skip_when must be a mapping, e.g. {{outputs.status: paused_for_review}}")
    if "timeout_seconds" in params:
        params["timeout_seconds"] = _seconds(params["timeout_seconds"], f"{where}.timeout_seconds")


def _parse_metric(raw: Dict[str, Any], idx: int, base_dir: Path) -> MetricSpec:
    where = f"metrics[{idx}]"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    name = str(_req(raw, "name", where))
    if not _NAME_RE.match(name):
        raise ConfigError(f"{where}: name '{name}' must start with a letter and use letters, digits, - _ : . only")
    mtype = str(_req(raw, "type", where))
    if mtype not in METRIC_TYPES:
        raise ConfigError(f"{where} ({name}): unknown type '{mtype}'. Use one of {sorted(METRIC_TYPES)}")
    rate = float(raw.get("sample_rate", 1.0))
    if not 0.0 < rate <= 1.0:
        raise ConfigError(f"{where} ({name}): sample_rate must be in (0, 1]")
    params = {k: v for k, v in raw.items() if k not in _COMMON_METRIC_KEYS}

    if mtype == "span_prompt_judge":
        _req(params, "span", f"{where} ({name})")
        pf = Path(str(_req(params, "prompt_file", f"{where} ({name})")))
        pf = pf if pf.is_absolute() else base_dir / pf
        if not pf.is_file():
            raise ConfigError(f"{where} ({name}): prompt_file not found: {pf}")
        params["prompt_file"] = str(pf)
        if "timeout_seconds" in params:
            params["timeout_seconds"] = _seconds(params["timeout_seconds"], f"{where} ({name}).timeout_seconds")
    elif mtype in ("sql_safety", "item_completion", "completion_ratio"):
        params.setdefault("span", ROOT)
        _req(params, "path", f"{where} ({name})")
        for key in ("fail_if_truthy", "require_truthy", "skip_if_truthy", "require_positive"):
            if key in params and not isinstance(params[key], list):
                raise ConfigError(f"{where} ({name}): {key} must be a list, e.g. [error]")
        if "skip_when" in params and not isinstance(params["skip_when"], dict):
            raise ConfigError(f"{where} ({name}): skip_when must be a mapping, e.g. {{outputs.status: paused_for_review}}")
    elif mtype == "builtin_judge":
        _check_builtin(params, f"{where} ({name})")
    elif mtype == "custom_code":
        cf = Path(str(_req(params, "code_file", f"{where} ({name})")))
        cf = cf if cf.is_absolute() else base_dir / cf
        if not cf.is_file():
            raise ConfigError(f"{where} ({name}): code_file not found: {cf}")
        params["code_file"] = str(cf)

    return MetricSpec(
        name=name, type=mtype, params=params, sample_rate=rate,
        filter=raw.get("filter"), enabled=bool(raw.get("enabled", True)),
        description=str(raw.get("description", "")),
    )


def _golden_answers_path(value: Any, base_dir: Path) -> Optional[Path]:
    """`golden_answers: golden_answers.yaml` (relative to ailens.yaml) - the golden answer key."""
    if not value:
        return None
    gp = Path(str(value))
    gp = gp if gp.is_absolute() else base_dir / gp
    if not gp.is_file():
        raise ConfigError(f"golden_answers: file not found: {gp}")
    return gp


def load_config(path: str | os.PathLike) -> AilensConfig:
    p = Path(path).resolve()
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    load_dotenv_beside(p)
    raw = _expand_env(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    base_dir = p.parent

    app = str(_req(raw, "app", "ailens.yaml"))
    env = str(raw.get("environment") or "dev")

    db = raw.get("databricks") or {}
    tl_raw = db.get("trace_location")
    tl = None
    # An empty catalog (e.g. ${AILENS_UC_CATALOG:-} unset) means "no Unity Catalog": the same file
    # serves both set-ups, switched from the terminal.
    if tl_raw and str(tl_raw.get("catalog") or "").strip():
        # One shared schema can hold every app: each app's tables are named after the app
        # (<app>_otel_spans, ...) unless table_prefix says otherwise.
        prefix = str(tl_raw.get("table_prefix") or "").strip() or re.sub(r"[^A-Za-z0-9_]", "_", app).lower()
        if not re.fullmatch(r"[A-Za-z0-9_]+", prefix):
            raise ConfigError("databricks.trace_location.table_prefix may hold only letters, digits and _")
        tl = TraceLocation(
            catalog=str(_req(tl_raw, "catalog", "databricks.trace_location")).strip(),
            schema=str(_req(tl_raw, "schema", "databricks.trace_location")).strip(),
            table_prefix=prefix,
        )
    experiment = str(_req(db, "experiment", "databricks"))
    if not experiment.startswith("/"):
        raise ConfigError("databricks.experiment must be an absolute workspace path, e.g. /Shared/ai-lens/<app>")
    dbs = DatabricksSettings(
        experiment=experiment, host=db.get("host"), profile=db.get("profile") or None,
        sql_warehouse_id=_warehouse_id(db.get("sql_warehouse_id")), trace_location=tl,
        review_table=db.get("review_table"),
    )
    if tl and not dbs.sql_warehouse_id:
        raise ConfigError("databricks.sql_warehouse_id is required when trace_location (Unity Catalog) is set")

    j = raw.get("judge") or {}
    judge = JudgeSettings(
        default_model=str(j.get("default_model") or "databricks"),
        candidates=[str(c) for c in (j.get("candidates") or [])],
        timeout_seconds=_seconds(j.get("timeout_seconds", 120), "judge.timeout_seconds"),
    )
    r = raw.get("review") or {}
    ru = r.get("reuse") or {}
    if not isinstance(ru, dict):
        raise ConfigError("review.reuse must be a mapping, e.g. {enabled: true, question_min: 0.8}")
    reuse = ReuseSettings(
        enabled=_flag(ru.get("enabled", True), "review.reuse.enabled"),
        question_min=_share(ru.get("question_min", 0.8), "review.reuse.question_min", allow_zero=False),
        content_min=_share(ru.get("content_min", 0.7), "review.reuse.content_min", allow_zero=True),
        question_field=(str(ru["question_field"]) if ru.get("question_field") else None),
        question_from=(_sources(ru["question_from"], "review.reuse.question_from", "inputs")
                       if ru.get("question_from") else None),
    )
    if reuse.question_field and reuse.question_from:
        raise ConfigError("review.reuse: use question_from or question_field, not both")
    review = ReviewSettings(
        threshold=float(r.get("threshold", 1.0)),
        reviewers=[str(x) for x in (r.get("reviewers") or [])],
        max_per_metric=int(r.get("max_per_metric", 30)),
        metrics=[str(x) for x in (r.get("metrics") or [])],
        reuse=reuse,
    )
    rd = raw.get("redaction") or {}
    redaction = RedactionSettings(
        secret_keys=[str(x) for x in (rd.get("secret_keys") or [])],
        mask_emails=bool(rd.get("mask_emails", False)),
        mask_phones=bool(rd.get("mask_phones", False)),
    )

    metrics_raw = raw.get("metrics") or []
    if not metrics_raw:
        raise ConfigError("ailens.yaml: at least one metric is required")
    metrics = [_parse_metric(m, i, base_dir) for i, m in enumerate(metrics_raw)]
    names = [m.name for m in metrics]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ConfigError(f"metric names must be unique; duplicated: {sorted(dupes)}")

    mon = raw.get("monitoring") or {}
    return AilensConfig(
        app=app, environment=env, databricks=dbs, metrics=metrics, judge=judge, review=review,
        redaction=redaction, monitoring_filter=mon.get("filter"),
        auto_start=_yes_no(mon.get("auto_start", True), "monitoring.auto_start"),
        autolog=[str(x) for x in (raw.get("autolog") or [])], base_dir=base_dir,
        golden_answers=_golden_answers_path(raw.get("golden_answers"), base_dir),
    )
