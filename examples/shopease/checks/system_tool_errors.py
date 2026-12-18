"""ShopEase: 0 when a tool call failed for a system reason (backend unavailable, timeout, crash, tool
budget, a tool the agent may not use, bad arguments). Business answers such as NOT_FOUND - for
example another customer's order - are correct behaviour, not failures. Free (no AI model)."""


def check(trace, PARAMS):
    import json

    from mlflow.entities import Feedback

    name = PARAMS["name"]
    system = set(PARAMS.get("system_error_codes") or [])

    def unpack(value):
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    root = next((s for s in trace.data.spans if s.parent_id is None), None)
    out = unpack(root.outputs) if root is not None else None
    if not isinstance(out, dict):
        return []      # no outputs (failed request): completed_within_limits reports that
    calls = [c for c in (out.get("tool_calls") or []) if isinstance(c, dict)]
    if not calls:
        return []      # no tools used (small talk, answer from memory): nothing to check
    bad = [c for c in calls if c.get("status") != "ok" and c.get("error_code") in system]
    meta = {"metric_type": "custom_code", "tool_calls": str(len(calls)), "system_failures": str(len(bad))}
    if bad:
        what = "; ".join(f"{c.get('agent')}.{c.get('tool')}: {c.get('error_code')}" for c in bad[:10])
        return [Feedback(name=name, value=0.0, rationale=f"System tool failures: {what}", metadata=meta)]
    return [Feedback(name=name, value=1.0, metadata=meta,
                     rationale=f"All {len(calls)} tool calls worked (business answers like NOT_FOUND count as worked).")]
