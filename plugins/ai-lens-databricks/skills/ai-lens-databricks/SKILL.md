---
name: ai-lens-databricks
description: Sets up AI Lens for Databricks on any Python AI system (chatbot, agent, RAG app, multi-agent) - records every request as a trace in a Databricks MLflow experiment, asks what the app is for, writes new judges and code checks made for this system from its own code, and switches automatic judging on. Use when the user asks to add AI Lens, observability, tracing, evaluation, evals, judges or monitoring on Databricks to an AI app, or says "set up AI Lens" / "onboard my AI system to AI Lens".
---

# AI Lens for Databricks - set up an AI system

The user should only need three steps: (1) have a Databricks login, (2) run this skill in
their project, (3) start their app. You do everything in between. Most users know nothing about
Databricks: explain each step in plain, simple English, short sentences, no jargon.

**Every system gets its own checks.** You read this system's code, ask what it is for, and write
judges in its own words: its steps, its fields, its data, its rules. Never copy another system's
checks, and never stop at the ready-made list. Two different AI systems should end up with
clearly different checks.

## Rules that apply in every step

- **Never open or write secret files** (`.env`, `*.pem`, `*.key`, credential folders). When a value
  must go into `.env`, tell the user the exact line to add and let them add it. Never ask for,
  print or repeat a key, token or password.
- **Show the plan before changing code.** List the files you will change and what you will add.
  Wait for the user's OK. If the project is a git repository, work on a new branch; do not commit
  unless the user asks.
- **Show the check list before writing checks** (Step 4). The user approves the list first.
- **Ask before anything that costs money.** `ailens monitor ... --apply`, `ailens backfill ... --yes`
  and `ailens judge-compare` call AI judges, which are billed. Say what it will cost in judge calls,
  then wait for an OK.
- **Never break the app.** AI Lens tracing must never stop or slow a request; keep it switched off
  under the project's tests. Keep the files' existing line endings and style.
- **Do not guess.** If something you need is not in the code (where the answer is, which login to
  use, what the app is for), ask one short question.

## Step 1 - Find AI Lens and check the login

1. Find the AI Lens for Databricks folder: the one that contains `packages/ailens-databricks`
   (usually where this plugin was installed from, e.g. `D:\BET_AI_2026_ai_lens_databricks`).
   If you cannot find it, ask the user for its path. Call it `<AILENS_HOME>` below.
2. Ask how this computer logs in to Databricks, if you do not already know:
   - a Databricks CLI profile (`databricks auth login --profile <name>` was run once), or
   - a team login in the app's `.env` (`DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`,
     `DATABRICKS_CLIENT_SECRET`) - the user adds these lines themselves.
3. Ask where traces should be stored, with a default:
   - **Unity Catalog (default for production):** catalog `dev`, schema `ai_lens`, and the ID of a
     SQL warehouse the user can use (from the workspace admin).
   - **Experiment only (quick tests):** no catalog needed.

## Step 2 - Read the AI system

Read the code (do not guess) and note:

- **Entry point:** where one request (one user question) starts and ends - an API route, a chat
  handler, a CLI loop. One request = one trace. Note the name of the request's top step (for
  example `chat`): a judge on the whole request reads that step.
- **Question and answer:** the variable that holds the user's question and the one that holds the
  final answer.
- **Conversation id:** a chat / thread / session id, if the app keeps conversations.
- **Framework:** LangChain/LangGraph, OpenAI, Anthropic, Gemini, DSPy, LlamaIndex, Bedrock, LiteLLM
  (these record their own steps with `autolog`), or plain code.
- **Agents and steps:** the main steps (planning, retrieval, SQL, tools, hand-offs, writing the
  answer). For each step note what it receives, what it produces (the field names, for example
  its output model) and how the code already checks it (validators, retries, error statuses).
- **Tools and retrieval:** does it call tools? Does it retrieve documents?
- **Existing tracing:** does it already send traces with MLflow, Langfuse or OpenTelemetry?
  - Already uses MLflow tracing to Databricks -> **Path B** (keep it; see Step 6).
  - Otherwise -> **Path A** (add AI Lens tracing).
- **Its own rules:** what each system prompt says the AI must or must not do. These become judge
  rules.
- **Known failures:** error statuses, empty answers, limits, IDs that must come from data.
- **Real examples:** tests, sample questions, expected answers, logged failures. Real examples make
  better judges.
- **Version:** if the project uses git, the current commit (`git rev-parse --short HEAD`). It goes
  into each judge file, so you can see later which code a judge was written for.

Tell the user in 4-6 short lines what the system does and which path you will take.

## Step 3 - Ask what the app is for

The checks are chosen for this goal, so do not guess it. Ask one short question, and offer a draft
from the code so it is easy to answer:

> From the code, this app seems to <one line>. Is that right? What would a good answer look
> like, and is there anything it must never do?

If the user already said what the app is for, confirm it in one line instead. Write the goal down
in one or two sentences. Every check you choose must connect to it.

## Step 4 - Design the checks (show the list before writing anything)

Use `references/choosing-checks.md` (the menu of check types) and `references/writing-judges.md`
(how to write a judge for this system).

1. **List what can go wrong.** For each main step from Step 2: what must it get right for the
   goal, and how can it fail? Use evidence from the code: the step's prompt rules, its output
   fields, its validators and retries, its error statuses. Do the same for the final answer.
2. **Choose how to catch each failure:**
   - A rule can decide it (an error, an empty result, unsafe SQL, an ID that is not in the data,
     a wrong format, a limit reached) -> a **code check**. Free, runs on every request.
   - Someone must read it to decide (a plan that misses the question, an answer the data does not
     support, a wrong hand-off) -> a **judge written for this app**, on the step that holds the
     evidence: that step's own recording, or the whole request.
   - A ready-made judge measures exactly this (safety, relevance, tool use, retrieval, whole
     conversation) -> use it. Write its Guidelines rules from this app's own prompts.
3. **Keep only what serves the goal.** If you cannot say in one sentence how a check serves the
   goal, leave it out. Usually that means at least one judge of its own for each step the goal
   depends on, plus checks on the final answer. At most 20 checks run automatically.
4. **Show the list as a table and wait for the user's OK.** For example:

   | # | Check | What it catches | Kind | Reads | How often |
   |---|---|---|---|---|---|
   | 1 | plan-covers-question | the plan leaves out part of the question | judge written for this app | step `eval.planning` | 1 in 5 |
   | 2 | sql_read_only | SQL that could change data | code check (free) | the final SQL | every request |
   | 3 | answer_safety | harmful content in the answer | ready-made judge | the answer | 1 in 5 |

   Under the table, say what you left out and why (for example "no retrieval, so no retrieval
   checks"), and how many judge calls one request costs at these rates. Then ask: "Do you want to
   add, remove or change any check?" Change the list until the user says OK. Do not write any
   check before that.

## Step 5 - Install AI Lens

Show the commands and run them with the user's OK:

- Into the project's Python environment (the app imports it):
  `pip install <AILENS_HOME>/packages/ailens-databricks`
- The `ailens` command (once per computer):
  `uv tool install --with pip-system-certs <AILENS_HOME>/packages/ailens-databricks`
  (`pip-system-certs` avoids `CERTIFICATE_VERIFY_FAILED` on company networks).

## Step 6 - Record traces

**Path A (no tracing yet).** Add AI Lens tracing:

```python
# at app start, once, only when AILENS_CONFIG is set and not under tests
from ailens_databricks import tracing
tracing.init(os.environ["AILENS_CONFIG"])

# around each request
with tracing.request_span("chat", user_id=user_id, session_id=chat_id,
                          inputs={"question": question}) as span:
    answer = ...                                   # the existing code
    tracing.set_outputs(span, {"answer": answer})  # + fields a code check needs
```

- Put the question under `inputs.question` and the answer under `outputs.answer`.
- Pass `session_id` when the app has conversations.
- Add the framework to `autolog:` in `ailens.yaml` instead of wrapping its calls.
- For each judge of its own on a step (Step 4), wrap that step in
  `with tracing.eval_span("eval.<step>", payload) as ev:` (or `async with tracing.aeval_span(...)`)
  with exactly the fields that judge reads, and set `ev["output"]`
  (see `references/writing-judges.md`).
- Call `tracing.flush()` at shutdown if the app has a shutdown hook.

**Path B (already uses MLflow tracing).** Do not add a second tracer. Check that it sends to a
Databricks experiment (`MLFLOW_EXPERIMENT_NAME`) and that the question and answer are on the root
step. If a judge from Step 4 needs a step the app does not record yet, add an `eval.<step>` span
with the app's own MLflow tracing (show the change first). Judging is switched on with
`ailens monitor` (Step 9).

## Step 7 - Write the checks

Start from `assets/ailens.yaml` in this skill. Write real values directly (no `${...}` needed):
`app`, `environment`, `databricks.experiment` (default `/Shared/ai-lens/<app>`), the storage from
Step 1, and the `profile` if the user logs in with a CLI profile.

Write the `metrics:` list from the table the user approved, and nothing else:

- **Judges written for this app:** follow `references/writing-judges.md`. One file per judge in
  `prompts/<name>.prompt.md`, from `assets/rubric-prompt-template.md`.
- **Code checks:** a built-in rule type, or a `checks/<name>.py` file (`references/choosing-checks.md`).
- **Ready-made judges:** from `references/choosing-checks.md`.

Then:

```
ailens validate ailens.yaml
ailens compile ailens.yaml
```

Fix every error `validate` reports. Read each judge file once more against the checklist in
`references/writing-judges.md`. Commit `generated_scorers.py` with `ailens.yaml` only if the user
asks you to commit.

## Step 8 - Tell the user what to add to .env

Give the exact lines; the user adds them:

```
AILENS_CONFIG=<full path to ailens.yaml>
AILENS_DATABRICKS_PROFILE=<profile>      # only when using a CLI profile
```

For Path B, the app's own MLflow settings stay as they are.

## Step 9 - First run

1. The user starts the app and asks one question.
2. The trace appears in Databricks: Experiments > the experiment > Traces (with Unity Catalog,
   choose the SQL warehouse when asked; it can take a minute or two).
3. Automatic judging:
   - **Path A:** switched on by itself at the first start (`monitoring.auto_start`, default on).
   - **Path B:** with the user's OK (billed), run `ailens monitor ailens.yaml` (shows the plan),
     then `ailens monitor ailens.yaml --apply`.
   Scores appear 15-30 minutes after each question. To see scores now, with the user's OK:
   `ailens backfill ailens.yaml --max 1`, then the same with `--yes`.

## Step 10 - Hand over

Tell the user, briefly, in simple words:
- the goal you used, what you changed (files), and which checks they now have: judges written for
  this app, code checks, ready-made judges;
- that the judges written for this app are a first version: their scores become more trusted once
  people have reviewed some low scores, and those reviewed cases can then be added to the judges
  as examples;
- where to see traces and scores (Databricks > Experiments > the experiment > Traces > Assessments);
- how to stop or start judging: the AI Lens control notebook (`notebooks/ailens_control.py` in
  the package, imported into Databricks once), or `ailens monitor-stop ailens.yaml --yes`;
- how low scores reach people: `ailens review-queue ailens.yaml --apply`, then the Databricks
  Review App;
- what you left out and why (for example "no retrieval, so no retrieval checks");
- that when the app changes, they can run `/ai-lens-databricks` again to update the checks.

## Running the skill again on a system that already has AI Lens

Do not start over. Read the existing `ailens.yaml`, `prompts/` and `checks/`, then read the code
again (Step 2) and confirm the goal (Step 3). Compare: new or renamed steps and fields, a judge
whose `generated_against` commit is old, a check whose step no longer exists. Show the same table
as in Step 4 with one more column - keep / change / add / remove - and change nothing before the
user's OK. Never overwrite a judge file without saying so.

Full reference: `<AILENS_HOME>/packages/ailens-databricks/README.md`. Worked examples:
`<AILENS_HOME>/examples/shopease` (support bot with tools) and `<AILENS_HOME>/examples/prism`
(multi-agent dashboard builder with its own MLflow tracing - Path B).
