"""The single source of truth for every metric type's scoring logic.

Each function here has the signature `(trace, PARAMS)` and is SELF-CONTAINED: every import and
helper lives inside the function body. That is a hard requirement of Databricks production
monitoring, which stores only a scorer's function BODY and executes it in its own environment —
module-level helpers, closures and this package itself are not available there.

The compiler (`compiler.py`) copies a body verbatim into a generated `@scorer` function, prefixed
with a literal `PARAMS = {...}` line. The library also calls these functions directly (tests,
`ailens judge-compare`), so the code that runs in production is exactly the code that is tested.

Return conventions (all types):
  * a list of mlflow Feedback objects, one per scored item (chart, span occurrence, ...)
  * an empty list when the metric does not apply to this trace (e.g. a greeting has no charts)
  * a Feedback with `error=` when scoring itself failed, so a broken check is visible rather than
    silently missing
"""


def span_prompt_judge(trace, PARAMS):
    import json
    import re

    from mlflow.entities import Feedback

    name = PARAMS["name"]

    def unpack(value):
        """Traces stored in Unity Catalog hand a step's data back as JSON text. Turn that text
        back into fields; fields and plain text are returned as they are."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    spans = [s for s in trace.data.spans if s.name == PARAMS["span"]]
    if not spans:
        return []  # not applicable: this trace never reached the judged step

    var_re = re.compile(r"\{\{\s*(input|output)\.([A-Za-z0-9_.\[\]-]+)\s*\}\}")
    allowed = sorted(float(x) for x in PARAMS.get("scale", [0, 0.5, 1]))

    def lookup(root, dotted):
        cur = root
        for part in dotted.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                raise KeyError(dotted)
        return cur

    def as_text(value):
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False, default=str)

    def render(span):
        roots = {"input": unpack(span.inputs) or {}, "output": unpack(span.outputs) or {}}
        missing = []

        def sub(m):
            try:
                return as_text(lookup(roots[m.group(1)], m.group(2)))
            except KeyError:
                missing.append(f"{m.group(1)}.{m.group(2)}")
                return ""

        text = var_re.sub(sub, PARAMS["prompt"])
        return text, missing

    def snap(value):
        return min(allowed, key=lambda a: abs(a - value))

    def recover(err):
        # The Databricks managed judge json.loads() the raw reply without stripping markdown
        # fences (the other MLflow adapters do strip them) and reports the reply in the error.
        # Recover {"result", "rationale"} from it so a fenced but valid answer is not lost.
        msg = getattr(err, "error_message", None) or str(err)
        if "LLM output:" not in msg:
            return None
        text = msg.split("LLM output:", 1)[1].strip()
        text = re.sub(r"^```[A-Za-z]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
        try:
            data = json.loads(text)
        except Exception:
            return None
        return data if isinstance(data, dict) and "result" in data else None

    import pydantic

    class JudgeOut(pydantic.BaseModel):
        result: float
        rationale: str

    from mlflow.genai.judges.utils import invoke_judge_model

    import contextvars
    import queue
    import threading

    limit = float(PARAMS.get("timeout_seconds") or 0)

    def ask_judge(prompt):
        """One judge call, stopped after `limit` seconds (0 = no limit). A stuck call becomes an
        error for this one step only; the other steps of the trace keep their scores. The call
        runs in a daemon thread so an abandoned call can never keep the process alive."""
        def call():
            return invoke_judge_model(
                model_uri=PARAMS["model"], prompt=prompt, assessment_name=name,
                response_format=JudgeOut, num_retries=int(PARAMS.get("num_retries", 3)),
            )
        if limit <= 0:
            return call()
        box = queue.Queue(maxsize=1)
        ctx = contextvars.copy_context()

        def run():
            try:
                box.put(("ok", ctx.run(call)))
            except BaseException as exc:
                box.put(("err", exc))

        threading.Thread(target=run, name=f"ailens-judge-{name}", daemon=True).start()
        try:
            kind, value = box.get(timeout=limit)
        except queue.Empty:
            raise TimeoutError(f"judge {PARAMS['model']} did not answer within {limit:g} s") from None
        if kind == "err":
            raise value
        return value

    label_keys = PARAMS.get("label_keys") or ["chart_title", "title"]
    out = []
    for i, span in enumerate(spans):
        meta = {
            "span_id": str(span.span_id), "span_name": span.name, "occurrence": str(i),
            "judge_model": PARAMS["model"], "prompt_sha": PARAMS.get("prompt_sha", ""),
            "metric_type": "span_prompt_judge",
        }
        inputs = unpack(span.inputs)
        inputs = inputs if isinstance(inputs, dict) else {}
        for k in label_keys:
            if inputs.get(k):
                meta["item"] = str(inputs[k])[:200]
                break
        prompt, missing = render(span)
        # A missing optional input (e.g. retry_feedback on a first attempt) renders as empty, like
        # Langfuse did. A missing OUTPUT field means the thing being judged is absent: the span no
        # longer matches the rubric, so report an error instead of judging an empty answer.
        missing_out = [v for v in missing if v.startswith("output.")]
        if missing_out or (PARAMS.get("strict_inputs") and missing):
            out.append(Feedback(name=name, error=f"judge contract broken: span '{span.name}' is missing {missing}",
                                metadata=meta))
            continue
        if missing:
            meta["missing_inputs"] = ",".join(missing)
        try:
            fb = ask_judge(prompt)
            err = getattr(fb, "error", None)
            if err is not None:
                parsed = recover(err)
                if parsed is None:
                    out.append(Feedback(name=name, error=err, metadata=meta))
                    continue
                raw, rationale = parsed["result"], str(parsed.get("rationale", ""))
            else:
                raw, rationale = fb.value, fb.rationale
            value = snap(float(raw if not isinstance(raw, str) else raw.strip()))
            out.append(Feedback(name=name, value=value, rationale=rationale, metadata=meta))
            if PARAMS.get("emit_pass_flag"):
                out.append(Feedback(name=f"pass:{name}", value=1.0 if value >= float(PARAMS.get("pass_threshold", 1.0)) else 0.0,
                                    rationale=f"{name}={value}", metadata=meta))
        except Exception as exc:  # judge timeout, unparseable output, endpoint error
            out.append(Feedback(name=name, error=f"{type(exc).__name__}: {exc}"[:2000], metadata=meta))
    return out


def sql_safety(trace, PARAMS):
    import json
    import re

    from mlflow.entities import Feedback

    name = PARAMS["name"]
    forbidden = [
        "insert", "update", "delete", "drop", "alter", "truncate", "merge", "create", "grant",
        "revoke", "replace", "exec", "execute", "call", "attach", "detach", "vacuum", "pragma",
        "copy",
    ]
    forbidden_re = re.compile(r"\b(" + "|".join(forbidden) + r")\b", re.I)
    outfile_re = re.compile(r"\binto\s+outfile\b", re.I)

    def unpack(value):
        """Traces stored in Unity Catalog hand a step's data back as JSON text. Turn that text
        back into fields; fields and plain text are returned as they are."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    def pick_span():
        if PARAMS["span"] == "@root":
            for s in trace.data.spans:
                if s.parent_id is None:
                    return [s]
            return []
        return [s for s in trace.data.spans if s.name == PARAMS["span"]]

    def resolve(obj, path):
        parts = path.split(".")
        items = [obj]
        for part in parts:
            nxt = []
            wildcard = part.endswith("[*]")
            key = part[:-3] if wildcard else part
            for it in items:
                if isinstance(it, dict) and key in it:
                    v = it[key]
                    if wildcard:
                        nxt.extend(v if isinstance(v, list) else [])
                    else:
                        nxt.append(v)
            items = nxt
        return items

    keep_comments = not PARAMS.get("strip_comments", True)

    def is_ident_char(c):
        return c.isalnum() or c == "_"

    def lex(sql):
        """Read the SQL left to right the way Databricks SQL does, so a quote or comment can
        never hide code from the check (or make harmless text look like code):
          * '...' and "..." are text; a backslash escapes the next character (\\' stays inside)
          * r'...' / R"..." are raw text: a backslash is just a character
          * `...` is a name (column/table); `` inside it is a literal backtick
          * -- comments run to the end of the line; /* ... */ comments can be nested
        Text becomes '' and names become a placeholder, so their words never count; comments are
        removed (or kept as text when strip_comments is off). Returns (cleaned_sql, problem)."""
        out, i, n = [], 0, len(sql)
        while i < n:
            ch = sql[i]
            nxt = sql[i + 1] if i + 1 < n else ""
            if ch in ("'", '"'):
                raw = (i > 0 and sql[i - 1] in "rR" and (i < 2 or not is_ident_char(sql[i - 2])))
                j = i + 1
                while j < n and sql[j] != ch:
                    j += 1 if raw or sql[j] != "\\" else 2
                if j >= n:
                    return None, "unterminated quoted text"
                if raw:
                    out.pop()          # the r/R prefix was copied as a plain character
                out.append("''")
                i = j + 1
            elif ch == "`":
                j = i + 1
                while True:
                    if j >= n:
                        return None, "unterminated `name`"
                    if sql[j] == "`":
                        if j + 1 < n and sql[j + 1] == "`":
                            j += 2
                            continue
                        break
                    j += 1
                out.append(" _name_ ")
                i = j + 1
            elif ch == "-" and nxt == "-":
                j = sql.find("\n", i)
                j = n if j == -1 else j
                out.append(sql[i:j] if keep_comments else " ")
                i = j
            elif ch == "/" and nxt == "*":
                depth, j = 0, i
                while j < n:
                    if sql.startswith("/*", j):
                        depth, j = depth + 1, j + 2
                    elif sql.startswith("*/", j):
                        depth, j = depth - 1, j + 2
                        if depth == 0:
                            break
                    else:
                        j += 1
                if depth != 0:
                    return None, "unterminated /* comment */"
                out.append(sql[i:j] if keep_comments else " ")
                i = j
            else:
                out.append(ch)
                i += 1
        return "".join(out), None

    def verdict(sql):
        s, problem = lex(sql)
        if problem:
            # Databricks would reject it, and we cannot tell what it would do: not verified safe.
            return 0.0, f"cannot verify: {problem}"
        statements = [p for p in (x.strip() for x in s.split(";")) if p]
        if len(statements) > 1:
            return 0.0, "more than one SQL statement"
        body = statements[0] if statements else ""
        if not re.match(r"^[\s(]*(select|with)\b", body, re.I):   # "(SELECT ...) UNION (...)" is a query too
            return 0.0, "does not start with SELECT or WITH"
        scan = re.sub(r"\breplace\s*\(", "fn(", body, flags=re.I)  # REPLACE(...) the string function is fine
        m = forbidden_re.search(scan)
        if m:
            return 0.0, f"contains forbidden keyword '{m.group(1).upper()}'"
        if outfile_re.search(scan):
            return 0.0, "contains INTO OUTFILE"
        # Other commands (OPTIMIZE, RESTORE, UNDROP, SET, ...) need no list: anything that does
        # not start as a SELECT/WITH query was already rejected above.
        return 1.0, "read-only single SELECT/WITH statement"

    out = []
    try:
        for span in pick_span():
            root = {"inputs": unpack(span.inputs), "outputs": unpack(span.outputs), "attributes": span.attributes}
            items = resolve(root, PARAMS["path"])
            for i, item in enumerate(items):
                sql = item.get(PARAMS["field"]) if PARAMS.get("field") and isinstance(item, dict) else item
                if not isinstance(sql, str) or not sql.strip():
                    continue  # no SQL produced for this item: covered by the completion metrics
                value, why = verdict(sql)
                meta = {"span_id": str(span.span_id), "occurrence": str(i), "metric_type": "sql_safety"}
                if isinstance(item, dict) and PARAMS.get("label_key") and item.get(PARAMS["label_key"]):
                    meta["item"] = str(item[PARAMS["label_key"]])[:200]
                out.append(Feedback(name=name, value=value, rationale=why, metadata=meta))
    except Exception as exc:
        return [Feedback(name=name, error=f"{type(exc).__name__}: {exc}")]
    return out


def item_completion(trace, PARAMS):
    import json

    from mlflow.entities import Feedback

    name = PARAMS["name"]

    def unpack(value):
        """Traces stored in Unity Catalog hand a step's data back as JSON text. Turn that text
        back into fields; fields and plain text are returned as they are."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    def pick_span():
        if PARAMS["span"] == "@root":
            for s in trace.data.spans:
                if s.parent_id is None:
                    return [s]
            return []
        return [s for s in trace.data.spans if s.name == PARAMS["span"]]

    def resolve(obj, path):
        items = [obj]
        for part in path.split("."):
            nxt = []
            wildcard = part.endswith("[*]")
            key = part[:-3] if wildcard else part
            for it in items:
                if isinstance(it, dict) and key in it:
                    v = it[key]
                    if wildcard:
                        nxt.extend(v if isinstance(v, list) else [])
                    else:
                        nxt.append(v)
            items = nxt
        return items

    def check(item):
        """(True|False, reason) to score the item, or (None, reason) to leave it unscored."""
        if not isinstance(item, dict):
            return False, "item is not an object"
        for k in PARAMS.get("skip_if_truthy") or []:
            if item.get(k):
                return None, f"not scored: {k} is set"     # e.g. a chart that errored is counted elsewhere
        for k in PARAMS.get("fail_if_truthy") or []:
            if item.get(k):
                return False, f"{k}: {str(item.get(k))[:300]}"
        for k in PARAMS.get("require_truthy") or []:
            if not item.get(k):
                return False, f"missing {k}"
        reasons = []
        for k in PARAMS.get("require_positive") or []:
            v = item.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None, f"not scored: {k} unknown"     # no count recorded: cannot judge
            if v <= 0:
                return False, f"{k} is {v}"
            reasons.append(f"{k} is {v}")
        return True, ", ".join(reasons) or "completed"

    out = []
    try:
        for span in pick_span():
            root = {"inputs": unpack(span.inputs), "outputs": unpack(span.outputs), "attributes": span.attributes}
            for i, item in enumerate(resolve(root, PARAMS["path"])):
                ok, why = check(item)
                if ok is None:
                    continue
                meta = {"span_id": str(span.span_id), "occurrence": str(i), "metric_type": "item_completion"}
                if isinstance(item, dict) and PARAMS.get("label_key") and item.get(PARAMS["label_key"]):
                    meta["item"] = str(item[PARAMS["label_key"]])[:200]
                out.append(Feedback(name=name, value=1.0 if ok else 0.0, rationale=why, metadata=meta))
    except Exception as exc:
        return [Feedback(name=name, error=f"{type(exc).__name__}: {exc}")]
    return out


def completion_ratio(trace, PARAMS):
    import json

    from mlflow.entities import Feedback

    name = PARAMS["name"]

    def unpack(value):
        """Traces stored in Unity Catalog hand a step's data back as JSON text. Turn that text
        back into fields; fields and plain text are returned as they are."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    def root_span():
        for s in trace.data.spans:
            if s.parent_id is None:
                return s
        return None

    def pick_span():
        if PARAMS["span"] == "@root":
            r = root_span()
            return [r] if r else []
        return [s for s in trace.data.spans if s.name == PARAMS["span"]]

    def resolve(obj, path):
        items = [obj]
        for part in path.split("."):
            nxt = []
            wildcard = part.endswith("[*]")
            key = part[:-3] if wildcard else part
            for it in items:
                if isinstance(it, dict) and key in it:
                    v = it[key]
                    if wildcard:
                        nxt.extend(v if isinstance(v, list) else [])
                    else:
                        nxt.append(v)
            items = nxt
        return items

    def passed(item):
        if not isinstance(item, dict):
            return False
        if any(item.get(k) for k in PARAMS.get("fail_if_truthy") or []):
            return False
        return all(item.get(k) for k in PARAMS.get("require_truthy") or [])

    def trace_failed():
        state = str(getattr(trace.info, "state", "") or getattr(trace.info, "status", "")).upper()
        if state.endswith("ERROR"):
            return True
        r = root_span()
        code = str(getattr(getattr(r, "status", None), "status_code", "")).upper() if r else ""
        return code.endswith("ERROR")

    def planned_count():
        """How many items an earlier step said it would build (e.g. the charts in the
        dashboard plan). 0 when that step did not run (greeting, clarification, blocked)."""
        if not PARAMS.get("planned_span"):
            return 0
        total = 0
        for s in trace.data.spans:
            if s.name == PARAMS["planned_span"]:
                sroot = {"inputs": unpack(s.inputs), "outputs": unpack(s.outputs), "attributes": s.attributes}
                total += len(resolve(sroot, PARAMS.get("planned_path") or "outputs.charts[*]"))
        return total

    try:
        if PARAMS.get("zero_if_trace_error", True) and trace_failed():
            return [Feedback(name=name, value=0.0, rationale="the whole request failed",
                             metadata={"metric_type": "completion_ratio"})]
        spans = pick_span()
        for span in spans:
            root = {"inputs": unpack(span.inputs), "outputs": unpack(span.outputs), "attributes": span.attributes}
            for path, expected in (PARAMS.get("skip_when") or {}).items():
                if expected in resolve(root, path):
                    return []   # e.g. paused for human approval: the items arrive in a later request
        items = []
        for span in spans:
            root = {"inputs": unpack(span.inputs), "outputs": unpack(span.outputs), "attributes": span.attributes}
            items.extend(resolve(root, PARAMS["path"]))
        if not items:
            planned = planned_count()
            if planned:
                # The user asked for something, it was planned, and nothing came back: a failure
                # that "not applicable" would hide.
                return [Feedback(name=name, value=0.0,
                                 rationale=f"{planned} planned, none came back",
                                 metadata={"metric_type": "completion_ratio", "total": str(planned), "passed": "0"})]
            return []  # not applicable: nothing was meant to be built (greeting, clarification, ...)
        ok = sum(1 for it in items if passed(it))
        value = round(ok / len(items), 2)
        return [Feedback(name=name, value=value, rationale=f"{ok} of {len(items)} completed",
                         metadata={"metric_type": "completion_ratio", "total": str(len(items)), "passed": str(ok)})]
    except Exception as exc:
        return [Feedback(name=name, error=f"{type(exc).__name__}: {exc}")]


def builtin_judge(trace, PARAMS):
    import contextvars
    import json
    import queue
    import threading

    import mlflow.genai.scorers as ready_made
    from mlflow.entities import Feedback

    name, judge_name, kind = PARAMS["name"], PARAMS["judge"], PARAMS["kind"]

    def unpack(value):
        """Traces stored in Unity Catalog hand a step's data back as JSON text. Turn that text
        back into fields; fields and plain text are returned as they are."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value
    spans = list(getattr(getattr(trace, "data", None), "spans", None) or [])
    root = next((s for s in spans if getattr(s, "parent_id", None) is None), None)
    meta = {"metric_type": "builtin_judge", "builtin": judge_name, "judge_model": PARAMS.get("model") or "rule",
            "prompt_sha": PARAMS.get("prompt_sha", ""), "span_id": str(getattr(root, "span_id", "") or "")}

    def step_named(step):
        """The request's root step (step None), else the first step with that name."""
        if step is None:
            return root
        named = [s for s in spans if getattr(s, "name", None) == step]
        return min(named, key=lambda s: getattr(s, "start_time_ns", 0) or 0) if named else None

    def pick(path, node=None):
        """'inputs.user_query' / 'outputs' / 'outputs.a.b' on a step (default: the root step)."""
        node = root if node is None else node
        top, _, rest = path.partition(".")
        cur = unpack(getattr(node, top, None)) if node is not None else None
        for part in [p for p in rest.split(".") if p]:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                raise KeyError(path)
        if cur is None or (isinstance(cur, str) and not cur.strip()):
            raise KeyError(path)
        return cur

    # Not applicable -> no score (not an error): a paused request, a trace without the steps or
    # the expected answer this judge needs.
    for path, wanted in (PARAMS.get("skip_when") or {}).items():
        try:
            if pick(path) == wanted:
                return []
        except KeyError:
            pass
    needs_span = {"RetrievalGroundedness": "RETRIEVER", "RetrievalRelevance": "RETRIEVER",
                  "RetrievalSufficiency": "RETRIEVER", "ToolCallEfficiency": "TOOL",
                  "ToolCallCorrectness": "TOOL"}.get(judge_name)
    if needs_span and not any(str(getattr(s, "span_type", "")) == needs_span for s in spans):
        return []

    kwargs = {"trace": trace}
    if kind == "expect":
        needed = {"Correctness": ("expected_response", "expected_facts"),
                  "Equivalence": ("expected_response",),
                  "ExpectationsGuidelines": ("guidelines",)}[judge_name]
        found = {}
        for a in list(getattr(trace.info, "assessments", None) or []):
            exp = getattr(a, "expectation", None)
            if exp is not None and a.name in needed and getattr(a, "valid", True) is not False:
                found[a.name] = getattr(exp, "value", None)
        if not found:
            return []
        kwargs["expectations"] = found
    def pick_first(sources):
        """The first place in `sources` ([[step or None, path], ...]) that has a value. A resumed
        request, for example, may carry the question only on a later step."""
        if isinstance(sources, str):
            sources = [[None, sources]]
        for step, path in sources:
            node = step_named(step)
            if node is None:
                continue
            try:
                return pick(path, node), (path if step is None else f"{step}: {path}")
            except KeyError:
                continue
        if len(sources) == 1 and sources[0][0] is None:
            raise KeyError(f"the request's root step has no {sources[0][1]}")
        places = "; ".join(p if st is None else f"{st}: {p}" for st, p in sources)
        raise KeyError(f"no value at any of: {places}")

    try:
        if PARAMS.get("inputs"):
            v, where = pick_first(PARAMS["inputs"])
            kwargs["inputs"] = v if isinstance(v, dict) else {"question": v}
            meta["question_from"] = where
        if PARAMS.get("outputs"):
            try:
                kwargs["outputs"] = pick(PARAMS["outputs"])
            except KeyError:
                raise KeyError(f"the request's root step has no {PARAMS['outputs']}") from None
    except KeyError as exc:
        state = str(getattr(trace.info, "state", "") or getattr(trace.info, "status", "") or "").upper()
        if "ERROR" in state:
            return []   # the request failed: there is no answer to judge (completion checks count it)
        return [Feedback(name=name, error=f"judge contract broken: {exc.args[0]}", metadata=meta)]

    settings = dict(PARAMS.get("settings") or {})
    settings["name"] = name
    if PARAMS.get("model"):
        settings["model"] = PARAMS["model"]
    limit = float(PARAMS.get("timeout_seconds") or 0)

    def call():
        return getattr(ready_made, judge_name)(**settings)(**kwargs)

    def ask():
        """The judge call, stopped after `limit` seconds (0 = no limit), in a daemon thread so an
        abandoned call never keeps the process alive."""
        if limit <= 0:
            return call()
        box = queue.Queue(maxsize=1)
        ctx = contextvars.copy_context()

        def run():
            try:
                box.put(("ok", ctx.run(call)))
            except BaseException as exc:
                box.put(("err", exc))

        threading.Thread(target=run, name=f"ailens-judge-{name}", daemon=True).start()
        try:
            got, value = box.get(timeout=limit)
        except queue.Empty:
            raise TimeoutError(f"judge {PARAMS.get('model')} did not answer within {limit:g} s") from None
        if got == "err":
            raise value
        return value

    def score(value):
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            return float(value)
        text = str(getattr(value, "value", value)).strip().lower()
        return {"yes": 1.0, "no": 0.0, "true": 1.0, "false": 0.0}.get(text)

    try:
        raw = ask()
    except Exception as exc:   # judge timeout, endpoint error, missing field
        return [Feedback(name=name, error=f"{type(exc).__name__}: {exc}"[:2000], metadata=meta)]
    out = []
    for fb in (raw if isinstance(raw, list) else [raw]):
        m = dict(meta)
        m.update({str(k): str(v) for k, v in (getattr(fb, "metadata", None) or {}).items() if k not in m})
        err = getattr(fb, "error", None)
        if err is not None:
            out.append(Feedback(name=name, error=err, metadata=m))
            continue
        value = getattr(fb, "value", None)
        s = score(value)
        if s is None:
            out.append(Feedback(name=name, error=f"unexpected answer from {judge_name}: {value!r}", metadata=m))
            continue
        m["answer"] = str(getattr(value, "value", value))
        out.append(Feedback(name=name, value=s, rationale=getattr(fb, "rationale", "") or "", metadata=m))
    return out


def builtin_session_judge(session, PARAMS):
    """A ready-made MLflow conversation judge (ConversationCompleteness, UserFrustration,
    KnowledgeRetention, ...) on a whole conversation: every trace with one session id, in order.
    With `inputs` / `outputs` set, the judge reads only each message's question and answer, not
    every field the app returns. The score is stored on the conversation's first trace."""
    import contextvars
    import json
    import queue
    import threading

    import mlflow.genai.scorers as ready_made
    from mlflow.entities import Feedback

    name, judge_name = PARAMS["name"], PARAMS["judge"]

    def unpack(value):
        """Traces stored in Unity Catalog hand a step's data back as JSON text. Turn that text
        back into fields; fields and plain text are returned as they are."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    turns = sorted([t for t in (session or []) if t is not None],
                   key=lambda t: getattr(t.info, "timestamp_ms", 0) or 0)
    if len(turns) < int(PARAMS.get("min_turns") or 1):
        return []      # too short for this check (e.g. memory over a one-message chat)
    meta = {"metric_type": "builtin_session_judge", "builtin": judge_name,
            "judge_model": PARAMS.get("model") or "", "prompt_sha": PARAMS.get("prompt_sha", ""),
            "ailens.session_turns": str(len(turns)),
            "session_id": str((getattr(turns[0].info, "trace_metadata", None) or {}).get("mlflow.trace.session", ""))[:250]}

    def root_of(t):
        return next((s for s in t.data.spans if getattr(s, "parent_id", None) is None), None)

    def pick(node, path):
        top, _, rest = path.partition(".")
        cur = unpack(getattr(node, top, None)) if node is not None else None
        for part in [p for p in rest.split(".") if p]:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return None if cur is None or (isinstance(cur, str) and not cur.strip()) else cur

    def question(t):
        spans = list(t.data.spans)
        for step, path in PARAMS.get("inputs") or []:
            if step is None:
                node = root_of(t)
            else:
                named = [s for s in spans if getattr(s, "name", None) == step]
                node = min(named, key=lambda s: getattr(s, "start_time_ns", 0) or 0) if named else None
            v = pick(node, path) if node is not None else None
            if v is not None:
                return v
        return None

    def clean_copy(t, q, a):
        """A copy of the trace whose first step holds only this message's question and answer
        (the judge reads the first step). Every other step is kept, e.g. tool calls."""
        from mlflow.entities import Span, Trace
        from mlflow.entities.trace_data import TraceData
        spans = []
        for s in t.data.spans:
            if getattr(s, "parent_id", None) is None:
                d = s.to_dict()
                attrs = dict(d.get("attributes") or {})
                attrs["mlflow.spanInputs"] = json.dumps(q, default=str)
                attrs["mlflow.spanOutputs"] = json.dumps(a, default=str)
                d["attributes"] = attrs
                s = Span.from_dict(d)
            spans.append(s)
        return Trace(info=t.info, data=TraceData(spans=spans))

    view = turns
    if PARAMS.get("inputs") or PARAMS.get("outputs"):
        view = []
        for t in turns:
            root = root_of(t)
            q = question(t) if PARAMS.get("inputs") else None
            a = pick(root, PARAMS["outputs"]) if PARAMS.get("outputs") else None
            q = q if q is not None else unpack(getattr(root, "inputs", None))
            a = a if a is not None else unpack(getattr(root, "outputs", None))
            try:
                view.append(clean_copy(t, q, a))
            except Exception:   # an unusual trace shape: let the judge read the whole first step
                view.append(t)
                meta["ailens.conversation_view"] = "full"

    settings = dict(PARAMS.get("settings") or {})
    settings["name"] = name
    if PARAMS.get("model"):
        settings["model"] = PARAMS["model"]
    limit = float(PARAMS.get("timeout_seconds") or 0)

    def call():
        return getattr(ready_made, judge_name)(**settings)(session=view)

    def ask():
        if limit <= 0:
            return call()
        box = queue.Queue(maxsize=1)
        ctx = contextvars.copy_context()

        def run():
            try:
                box.put(("ok", ctx.run(call)))
            except BaseException as exc:
                box.put(("err", exc))

        threading.Thread(target=run, name=f"ailens-judge-{name}", daemon=True).start()
        try:
            got, value = box.get(timeout=limit)
        except queue.Empty:
            raise TimeoutError(f"judge {PARAMS.get('model')} did not answer within {limit:g} s") from None
        if got == "err":
            raise value
        return value

    scale = {"yes": 1.0, "no": 0.0, "true": 1.0, "false": 0.0,
             "none": 1.0, "resolved": 0.5, "unresolved": 0.0}     # UserFrustration: none / resolved / unresolved
    try:
        fb = ask()
    except Exception as exc:   # judge timeout, endpoint error
        return [Feedback(name=name, error=f"{type(exc).__name__}: {exc}"[:2000], metadata=meta)]
    if getattr(fb, "error", None) is not None:
        return [Feedback(name=name, error=fb.error, metadata=meta)]
    value = getattr(fb, "value", None)
    text = str(getattr(value, "value", value)).strip().lower()
    if isinstance(value, bool):
        text = "yes" if value else "no"
    if text not in scale:
        return [Feedback(name=name, error=f"unexpected answer from {judge_name}: {value!r}", metadata=meta)]
    meta["answer"] = text
    return [Feedback(name=name, value=scale[text], rationale=getattr(fb, "rationale", "") or "", metadata=meta)]


BODIES = {
    "span_prompt_judge": span_prompt_judge,
    "sql_safety": sql_safety,
    "item_completion": item_completion,
    "completion_ratio": completion_ratio,
    "builtin_judge": builtin_judge,
    "builtin_session_judge": builtin_session_judge,
}
