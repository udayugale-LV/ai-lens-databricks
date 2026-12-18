"""ShopEase: every order or ticket number in the answer must come from data the agents actually
received - a tool result, the customer's message, or the conversation shown to the agents. A number
found nowhere was made up, or came from somewhere it must not (another customer's records).
Free (no AI model). Everything lives inside check(): production monitoring runs only its body."""


def check(trace, PARAMS):
    import json
    import re

    from mlflow.entities import Feedback

    name = PARAMS["name"]
    pattern = re.compile(PARAMS.get("id_pattern") or r"\b(?:ORD|TCK)-\d{4,6}\b")

    def unpack(value):
        """Unity Catalog hands step data back as JSON text; turn it back into fields."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    def as_text(value):
        return value if isinstance(value, str) else json.dumps(value, default=str)

    def kind(span):
        return str(getattr(span, "span_type", "") or "").strip('"').upper()

    spans = list(trace.data.spans)
    root = next((s for s in spans if s.parent_id is None), None)
    out = unpack(root.outputs) if root is not None else None
    answer = out.get("answer") if isinstance(out, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        return []      # no answer (failed request): completed_within_limits reports that
    named = sorted(set(pattern.findall(answer)))
    meta = {"metric_type": "custom_code", "ids_in_answer": ", ".join(named)}
    if not named:
        return [Feedback(name=name, value=1.0, rationale="The answer names no order or ticket number.",
                         metadata=meta)]

    seen = set(pattern.findall(as_text(unpack(root.inputs))))       # the customer's own message
    for s in spans:
        k = kind(s)
        if k == "TOOL":                                               # what the tools returned
            seen.update(pattern.findall(as_text(unpack(s.outputs))))
            seen.update(pattern.findall(as_text(unpack(s.inputs))))
        elif k in ("CHAT_MODEL", "LLM"):                              # what the agents were shown
            seen.update(pattern.findall(as_text(unpack(s.inputs))))
    unknown = [i for i in named if i not in seen]
    if unknown:
        return [Feedback(name=name, value=0.0, metadata=meta,
                         rationale=f"The answer names {', '.join(unknown)}, which no tool returned and the "
                                   "customer did not give: made up, or another customer's record.")]
    return [Feedback(name=name, value=1.0, metadata=meta,
                     rationale=f"Every number in the answer ({', '.join(named)}) came from a tool result or "
                               "the conversation.")]
