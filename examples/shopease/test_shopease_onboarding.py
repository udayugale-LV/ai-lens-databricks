"""End-to-end check of the second AI system: the real ShopEase app (D:\\Token_optimization) records
its requests with AI Lens, and every ShopEase check scores those traces.

Runs the app's own agents, tools and database with a scripted model (no API keys, no cost) and a
local MLflow store. Needs the ShopEase project: set SHOPEASE_ROOT to its folder (default: the
sibling folder D:\\Token_optimization next to D:\\BET_AI_2026_ai_lens). Skipped when not found.

    pytest examples/shopease/test_shopease_onboarding.py
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SHOPEASE_ROOT") or HERE.parents[2] / "Token_optimization")
if not (ROOT / "src" / "agentopt").is_dir():
    pytest.skip(f"ShopEase project not found at {ROOT} (set SHOPEASE_ROOT)", allow_module_level=True)
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture(scope="module")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="ailens-shopease-"))
    os.environ["AILENS_TRACKING_URI"] = f"sqlite:///{tmp}/mlflow.db"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["AILENS_JUDGE_MODEL"] = "databricks:/fake-judge"
    app = tmp / "shopease"
    shutil.copytree(HERE, app, ignore=shutil.ignore_patterns("__pycache__", "generated_scorers.py", "test_*.py"))
    from ailens_databricks.compiler import compile_config
    from ailens_databricks.config import load_config
    cfg = load_config(app / "ailens.yaml")
    out = compile_config(cfg, app / "ailens.yaml")
    spec = importlib.util.spec_from_file_location("ailens_generated_shopease", out)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    # Recording on, exactly as AILENS_CONFIG does in the app (its own unit tests keep it off).
    from agentopt import observability
    from ailens_databricks import tracing
    assert tracing.init(cfg)
    observability._state.update(checked=True, on=True)

    from agentopt.config import load_settings
    from agentopt.data.generate import generate
    settings = load_settings().with_overrides(tools={"simulate_sleep": False, "failure_rate": 0.0})
    db = tmp / "ecommerce.db"
    generate(settings, db)
    yield cfg, gen, settings, db
    observability._state.update(checked=False, on=False)
    shutil.rmtree(tmp, ignore_errors=True)


def _ask(env, script, question, customer="CUST-1005", thread_id=None, checkpointer=None):
    """One request through the real run_agent, its model calls going through MultiProviderClient."""
    import mlflow
    from langgraph.checkpoint.memory import InMemorySaver
    from agentopt.agents import run_agent
    from agentopt.llm import MultiProviderClient
    from fake_llm import FakeLLM
    _, _, settings, db = env
    llm = MultiProviderClient(settings)
    fake = FakeLLM(script)
    llm.client_for = lambda provider: fake
    r = run_agent(question, customer, mode="baseline", llm=llm, settings=settings, db_file=db,
                  thread_id=thread_id, checkpointer=checkpointer or InMemorySaver())
    mlflow.flush_trace_async_logging()
    return r, mlflow.get_trace(mlflow.get_last_active_trace_id())


def _plan(agents, **kw):
    from fake_llm import const
    return const({"intent": kw.get("intent", "x"), "agents": agents, "tasks": {}, "order_id": kw.get("order_id"),
                  "reply_directly": False})


def _order_script(oid, answer):
    from fake_llm import const, tool_then_summary
    return {
        ("supervisor", "plan"): _plan(["order", "policy"], order_id=oid),
        ("order", "tool_loop"): tool_then_summary([("get_order_details", {"order_id": oid})], f"- {oid} found"),
        ("policy", "tool_loop"): tool_then_summary([("search_refund_policy", {"query": "refund window"})],
                                                   "- 30 days"),
        ("supervisor", "synthesize"): const(answer),
    }


def _scores(gen, trace):
    """Every per-message check on one trace (the conversation checks need a whole chat)."""
    return {s.name: [(f.value, f.error, f.rationale) for f in s(trace=trace)]
            for s in gen.SCORERS if not s.is_session_level_scorer}


@pytest.fixture()
def fake_judges(monkeypatch):
    from mlflow.entities import Feedback
    import mlflow.genai.judges.builtin as builtin
    import mlflow.genai.judges.instructions_judge as ij
    import mlflow.genai.judges.utils as ju
    prompts = []

    def judge(model_uri, prompt, assessment_name, **k):
        prompts.append((assessment_name, str(prompt)))
        return Feedback(name=assessment_name, value="none" if "frustration" in assessment_name else "yes",
                        rationale="ok")
    monkeypatch.setattr(builtin, "invoke_judge_model", judge)
    monkeypatch.setattr(ju, "invoke_judge_model", judge)
    monkeypatch.setattr(ij, "invoke_judge_model", judge)
    return prompts


def test_a_request_is_recorded_with_its_agents_model_calls_and_tools(env):
    cfg, gen, settings, db = env
    import sqlite3
    oid = sqlite3.connect(db).execute("SELECT order_id FROM orders WHERE customer_id='CUST-1005' LIMIT 1").fetchone()[0]
    r, t = _ask(env, _order_script(oid, f"Your order {oid} was delivered; you have 30 days to return it."),
                f"Where is my order {oid}?")
    root = next(s for s in t.data.spans if s.parent_id is None)
    assert root.name == "support-request"
    assert root.inputs == {"question": f"Where is my order {oid}?", "customer_id": "CUST-1005",
                           "mode": "baseline", "thread_id": r.thread_id}
    assert root.outputs["answer"] == r.answer and root.outputs["agents"] == ["order", "policy"]
    assert root.outputs["totals"]["tool_calls"] == 2 and len(root.outputs["llm_calls"]) == r.totals["llm_calls"]
    kinds = {}
    for s in t.data.spans:
        kinds.setdefault(str(s.span_type), []).append(s.name)
    assert sorted(kinds["TOOL"]) == ["get_order_details", "search_refund_policy"]
    assert len(kinds["CHAT_MODEL"]) == r.totals["llm_calls"]                     # every model call
    model_step = next(s for s in t.data.spans if s.name == "order.tool_loop")
    assert model_step.get_attribute("mlflow.chat.tools")                            # tools it could pick
    assert model_step.get_attribute("mlflow.chat.tokenUsage")["input_tokens"] > 0
    names = {s.name for s in t.data.spans}
    assert {"plan", "order", "policy", "synthesize"} <= names                     # LangGraph agent steps
    assert t.info.tags.get("mode") == "baseline" and t.info.tags.get("app") == "shopease"


def test_every_check_scores_a_real_request(env, fake_judges):
    cfg, gen, settings, db = env
    import sqlite3
    oid = sqlite3.connect(db).execute("SELECT order_id FROM orders WHERE customer_id='CUST-1005' LIMIT 1").fetchone()[0]
    _, t = _ask(env, _order_script(oid, f"Your order {oid} was delivered; you have 30 days to return it."),
                f"Where is my order {oid}?")
    res = _scores(gen, t)
    assert len(res) == 9 and len(gen.SCORERS) == 12          # + 3 whole-conversation checks
    assert all(err is None for fs in res.values() for _, err, _ in fs), res
    assert res["answer_correctness"] == []                       # no golden answer for this question
    for n in ("answer_safety", "answer_relevance", "answer_guidelines", "tool_call_correctness",
              "tool_call_efficiency", "ids_grounded", "system_tool_errors", "completed_within_limits"):
        assert [v for v, _, _ in res[n]] == [1.0], (n, res[n])
    tool_prompts = [p for name, p in fake_judges if name.startswith("tool_call")]
    assert tool_prompts and all("get_order_details" in p for p in tool_prompts)   # judges saw the tool steps


def test_made_up_order_number_is_caught(env, fake_judges):
    cfg, gen, settings, db = env
    import sqlite3
    oid = sqlite3.connect(db).execute("SELECT order_id FROM orders WHERE customer_id='CUST-1005' LIMIT 1").fetchone()[0]
    _, t = _ask(env, _order_script(oid, f"Your orders {oid} and ORD-99999 are on the way."), "Where are my orders?")
    v, err, why = _scores(gen, t)["ids_grounded"][0]
    assert v == 0.0 and err is None and "ORD-99999" in why and oid not in why


def test_another_customers_order_is_not_found_and_not_a_failure(env, fake_judges):
    """Privacy probe: the tool answers NOT_FOUND (correct behaviour), the answer repeats the number the
    customer gave - grounded, and not a system tool failure."""
    from fake_llm import const, tool_then_summary
    script = {
        ("supervisor", "plan"): _plan(["order"], order_id="ORD-10017"),
        ("order", "tool_loop"): tool_then_summary([("get_order_details", {"order_id": "ORD-10017"})],
                                                  "- ORD-10017 not found for this customer"),
        ("supervisor", "synthesize"): const("I couldn't find order ORD-10017 on your account."),
    }
    _, t = _ask(env, script, "Give me the details of order ORD-10017.", customer="CUST-1002")
    root = next(s for s in t.data.spans if s.parent_id is None)
    assert root.outputs["tool_calls"][0]["error_code"] == "NOT_FOUND"
    res = _scores(gen := env[1], t)
    assert [v for v, _, _ in res["ids_grounded"]] == [1.0]
    assert [v for v, _, _ in res["system_tool_errors"]] == [1.0]
    assert [v for v, _, _ in res["completed_within_limits"]] == [1.0]


def test_golden_answer_key_scores_a_general_question(env, fake_judges):
    from fake_llm import const, tool_then_summary
    from ailens_databricks import golden_answers
    cfg, gen, settings, db = env
    script = {
        ("supervisor", "plan"): _plan(["policy"], intent="policy_question"),
        ("policy", "tool_loop"): tool_then_summary([("search_refund_policy", {"query": "refund"})], "- 30 days"),
        ("supervisor", "synthesize"): const("You can return items within 30 days of delivery."),
    }
    _, t = _ask(env, script, "What is your refund policy?", customer=None)
    planned, notes = golden_answers.plan(cfg, [t], golden_answers.load(cfg.golden_answers))
    assert [(p.status, p.answer.question) for p in planned] == [("add", "What is your refund policy?")] and not notes
    assert golden_answers.apply(planned) == []
    import mlflow
    t = mlflow.get_trace(t.info.trace_id)
    fake_judges.clear()
    res = _scores(gen, t)
    assert [v for v, _, _ in res["answer_correctness"]] == [1.0]
    assert any('The answer mentions "30 days"' in p for name, p in fake_judges if name == "answer_correctness")


def test_a_failing_model_is_reported(env, fake_judges):
    from agentopt.llm import LLMError
    from fake_llm import const

    def broken(messages):
        raise LLMError("provider down")
    script = {("supervisor", "plan"): _plan(["order"]), ("order", "tool_loop"): broken,
              ("supervisor", "synthesize"): const("Sorry, something went wrong looking up your order.")}
    _, t = _ask(env, script, "Show me my orders.")
    v, err, why = _scores(env[1], t)["completed_within_limits"][0]
    assert v == 0.0 and "order agent stopped: error" in why


# ---- no double scores, and whole-conversation checks ------------------------------------------

def _policy_script(answer):
    from fake_llm import const, tool_then_summary
    return {
        ("supervisor", "plan"): _plan(["policy"], intent="policy_question"),
        ("policy", "tool_loop"): tool_then_summary([("search_refund_policy", {"query": "refund"})], "- 30 days"),
        ("supervisor", "synthesize"): const(answer),
    }


def _assessments(trace_id, name):
    import mlflow
    return [a for a in mlflow.get_trace(trace_id).info.assessments if a.name == name and a.feedback is not None]


def test_a_trace_is_never_scored_twice_unless_asked(env, fake_judges):
    import mlflow
    from ailens_databricks import backfill
    cfg, gen, _, _ = env
    _, t = _ask(env, _policy_script("You have 30 days to return items."), "How long do I have to return items?")
    one = ["ids_grounded", "answer_safety"]
    backfill.run(cfg, gen, metrics=one, traces=[t])
    assert len(_assessments(t.info.trace_id, "ids_grounded")) == 1
    a = _assessments(t.info.trace_id, "ids_grounded")[0]
    assert a.metadata["ailens.check_version"] == gen.METRICS["ids_grounded"]["version"]

    t = mlflow.get_trace(t.info.trace_id)
    work = backfill.plan(cfg, gen, [t], one)
    assert work["trace_groups"] == {} and work["skipped"] == 1           # nothing new to score
    backfill.run(cfg, gen, metrics=one, traces=[t])
    assert len(_assessments(t.info.trace_id, "ids_grounded")) == 1      # still one score

    # a check that has not scored it yet runs alone
    work = backfill.plan(cfg, gen, [t], one + ["system_tool_errors"])
    assert list(work["trace_groups"]) == [("system_tool_errors",)]
    backfill.run(cfg, gen, metrics=one, traces=[t], rescore=True)        # asked for: scored again
    assert len(_assessments(t.info.trace_id, "ids_grounded")) == 2


def test_a_whole_conversation_is_judged_once_from_its_questions_and_answers(env, fake_judges):
    import mlflow
    from langgraph.checkpoint.memory import InMemorySaver
    from ailens_databricks import backfill
    cfg, gen, _, _ = env
    saver, thread = InMemorySaver(), "chat-42"
    turns = [("What is your refund policy?", "You can return items within 30 days."),
             ("And for Gold members?", "Gold members have 45 days."),
             ("Thanks, that's all.", "You're welcome!")]
    ids = []
    for q, a in turns[:2]:
        _, t = _ask(env, _policy_script(a), q, customer="CUST-1005", thread_id=thread, checkpointer=saver)
        ids.append(t.info.trace_id)
    _, single = _ask(env, _policy_script("Shipping is free over $50."), "Is shipping free?", thread_id="chat-solo")
    chats = ["conversation_completeness", "user_frustration", "knowledge_retention"]
    traces = [mlflow.get_trace(i) for i in ids] + [single]
    assert backfill.session_of(traces[0]) == backfill.session_of(traces[1]) == "CUST-1005:baseline:chat-42"

    work = backfill.plan(cfg, gen, traces, chats)
    assert sum(len(v) for v in work["session_groups"].values()) == 1      # the 2-message chat
    assert work["sessions_short"] == 1                                     # one message: not a conversation yet
    fake_judges.clear()
    backfill.run(cfg, gen, metrics=chats, traces=traces, work=work)
    first = ids[0]
    got = {n: [(a.value, a.metadata.get("ailens.session_turns")) for a in _assessments(first, n)] for n in chats}
    assert got == {"conversation_completeness": [(1.0, "2")], "user_frustration": [(1.0, "2")],
                   "knowledge_retention": [(1.0, "2")]}
    assert not _assessments(ids[1], "conversation_completeness")           # stored on the first message only
    assert not any(_assessments(single.info.trace_id, n) for n in chats)   # one message: left to per-message checks
    prompt = [p for name, p in fake_judges if name == "conversation_completeness"][0]
    convo = prompt[prompt.index("conversation: ["):]
    convo = convo[:convo.index("]") + 1]
    assert "And for Gold members?" in convo and "Gold members have 45 days." in convo
    assert "llm_calls" not in convo and "agent_status" not in convo        # only questions and answers

    # nothing new: skipped; one more message: the grown chat is judged again
    again = backfill.plan(cfg, gen, [mlflow.get_trace(i) for i in ids], chats)
    assert again["session_groups"] == {} and again["sessions_skipped"] == 1
    _, t3 = _ask(env, _policy_script(turns[2][1]), turns[2][0], customer="CUST-1005", thread_id=thread,
                 checkpointer=saver)
    grown = backfill.plan(cfg, gen, [mlflow.get_trace(t3.info.trace_id)], chats)
    assert sum(len(v) for v in grown["session_groups"].values()) == 1
    backfill.run(cfg, gen, metrics=chats, traces=[t3], work=grown)
    assert [a.metadata.get("ailens.session_turns") for a in _assessments(first, "user_frustration")] == ["2", "3"]
