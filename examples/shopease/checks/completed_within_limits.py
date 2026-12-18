"""ShopEase: 0 when the request did not finish normally - it failed, an AI model call returned an
error, an agent stopped at its iteration or AI-call limit, or the tool budget ran out. These are the
limits the optimized mode tightens, so a saving that breaks requests shows up here. Free."""


def check(trace, PARAMS):
    import json

    from mlflow.entities import Feedback

    name = PARAMS["name"]

    def unpack(value):
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    meta = {"metric_type": "custom_code"}
    root = next((s for s in trace.data.spans if s.parent_id is None), None)
    if root is None:
        return []
    state = str(getattr(trace.info, "state", "") or getattr(trace.info, "status", "") or "").upper()
    out = unpack(root.outputs)
    if "ERROR" in state or not isinstance(out, dict):
        return [Feedback(name=name, value=0.0, rationale="The request failed before producing an answer.",
                         metadata=meta)]
    problems = []
    if not str(out.get("answer") or "").strip():
        problems.append("empty answer")
    for agent, status in (out.get("agent_status") or {}).items():
        if status not in (None, "completed"):
            problems.append(f"{agent} agent stopped: {status}")
    errors = [c for c in (out.get("llm_calls") or []) if isinstance(c, dict) and c.get("error")]
    if errors:
        problems.append(f"{len(errors)} AI model call(s) failed ({str(errors[0].get('error'))[:120]})")
    if any(isinstance(c, dict) and c.get("error_code") == "TOOL_BUDGET_EXCEEDED" for c in out.get("tool_calls") or []):
        problems.append("tool budget exceeded")
    if problems:
        return [Feedback(name=name, value=0.0, rationale="; ".join(problems), metadata=meta)]
    return [Feedback(name=name, value=1.0, rationale="Finished normally within every limit.", metadata=meta)]
