# ShopEase Support AI on AI Lens for Databricks

The second AI system on AI Lens, to show it is not tied to Prism: a LangGraph customer-support
team (supervisor + order, policy, resolution and ticket agents, 11 tools) that answers every
message in a baseline and an optimized (token-saving) mode. Project folder: `D:\Token_optimization`.

* `ailens.yaml` - 12 checks, all existing AI Lens check types:
  * ready-made AI judges: `answer_safety`, `answer_relevance`, `answer_guidelines` (3 support rules),
    `tool_call_correctness`, `tool_call_efficiency` (read the TOOL steps)
  * `answer_correctness`: against the golden answer key (general questions only)
  * free code checks in `checks/`: `ids_grounded` (every order/ticket number in the answer came from a
    tool result or the customer: catches made-up numbers and another customer's data),
    `system_tool_errors` (backend down, timeout, crash, budget - NOT_FOUND is a correct answer, not a
    failure), `completed_within_limits` (failed request, model error, agent stopped at a limit)
  * whole-conversation judges (chats of 2+ messages, score on the chat's first message):
    `conversation_completeness` (every question answered by the end), `user_frustration`
    (1 never, 0.5 resolved, 0 still frustrated), `knowledge_retention` (later answers remember
    earlier messages). They read only each message's question and answer.
* `golden_answers.yaml` - 14 expected answers from the ShopEase team's own ground truth
  (`config/benchmark_queries.yaml`), general questions only.
* `test_shopease_onboarding.py` - runs the real app (scripted model, no cost) and checks that every
  request is recorded with its agent, model and tool steps, that all 9 per-message checks score it,
  that a second backfill adds no scores, and that a 2-message chat gets the 3 conversation scores
  (a one-message chat none; a third message gets it judged again).

## What the app records (src/agentopt/observability.py)

Off unless `AILENS_CONFIG` names this file. One trace per customer message:

| Step | What it holds |
|---|---|
| `support-request` (root) | in: question, customer_id, mode, thread_id; out: answer, intent, agents, agent_status, cache, tool_calls, llm_calls, totals (tokens, cost, time) |
| `plan`, `order`, `policy`, `resolution`, `ticket`, `synthesize` | LangGraph agent steps (MLflow autolog) |
| `<agent>.<purpose>` (CHAT_MODEL) | each AI model call: messages, tools it could use, answer, token usage |
| `<tool name>` (TOOL) | each tool call: arguments and the `{ok, data / error}` result |

Session = customer + mode + conversation, so follow-up messages group together.

## Run it

1. Install AI Lens into the ShopEase environment (brings MLflow):
   `D:\Token_optimization\.venv\Scripts\python -m pip install -e D:\BET_AI_2026_ai_lens\packages\ailens-databricks`
2. In `D:\Token_optimization\.env` add `AILENS_CONFIG=D:\BET_AI_2026_ai_lens\examples\shopease\ailens.yaml`
   and `AILENS_DATABRICKS_PROFILE=prism`.
3. Ask questions (web app, CLI, mock tasks or benchmark). Each one appears in the experiment
   `shopease-ai-lens-evals`.
4. Score them: `ailens compile`, `ailens golden-answers --apply`, `ailens backfill --max N --yes`;
   review: `ailens review-queue --apply`.
5. Automatic judging (AI Lens 0.1.13+): turned on by ShopEase itself the first time it starts
   with `AILENS_CONFIG` set, kept up to date on every start. `AILENS_AUTO_START=false` in `.env`
   keeps it off; stop / start from Databricks with the AI Lens control notebook.

Not covered yet: golden answers for customer-specific questions (the key matches by question only).

Tests: `SHOPEASE_ROOT=<ShopEase folder> pytest examples/shopease` in an environment with the
ShopEase requirements and AI Lens installed.
