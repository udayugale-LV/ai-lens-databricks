# ailens-databricks

AI Lens on Databricks: the Langfuse-based AI Lens (tracing, LLM-judge and code evaluations,
human review of false alarms) rebuilt on **MLflow 3 + Unity Catalog**. Works for any LLM or
agent app; Prism AI is the first one onboarded (`examples/prism`).

## How it fits together

```
your app ──tracing.init()──► MLflow experiment ──(optional)──► Unity Catalog trace tables
   │  request_span / eval_span                        │
   │                                                  ├─ production monitoring runs the scorers on live traces
ailens.yaml ──ailens compile──► generated_scorers.py ─┤─ ailens backfill scores old traces / CI gate
 + prompts/                                           └─ ailens review-queue → Review App → review-harvest → UC table
```

* **ailens.yaml** describes the app: experiment, judge model, review rules and the metrics.
* **Metric types**
  | type | what it does | cost |
  |---|---|---|
  | `span_prompt_judge` | renders a rubric prompt from one named span's inputs/outputs and asks a judge model for 0 / 0.5 / 1, once per span (e.g. per chart) | 1 model call per span |
  | `sql_safety` | 1 only if the SQL at `path` is one read-only SELECT/WITH query. SQL is read the way Databricks reads it: `'...'`/`"..."` text (with `\'` escapes and `r'...'` raw text), `` `names` ``, `--` and nested `/* */` comments, so nothing can hide behind a quote. Unreadable SQL (unclosed quote/comment) scores 0 | free |
  | `item_completion` | pass/fail per item (e.g. per chart): fails if any `fail_if_truthy` field is set, a `require_truthy` field is empty, or a `require_positive` number is 0 or less. Items with a `skip_if_truthy` field set, or without the `require_positive` number, are not scored | free |
  | `completion_ratio` | share of items that passed; 0 if the whole request errored. With no items: 0 if `planned_span` shows items were planned, otherwise not scored. Not scored when `skip_when` matches (e.g. paused for approval) | free |
  | `custom_code` | your own `def check(trace, PARAMS)` file; everything inside the function | free (unless it calls a model) |
  | `builtin_judge` | a ready-made MLflow check (`judge: Safety`, `RelevanceToQuery`, `Guidelines`, `Correctness`, `RetrievalGroundedness`, `ToolCallEfficiency`, ...; list in `examples/starter/README.md`). Optional `inputs:` / `outputs:` paths on the root step pick the question and answer; `inputs:` can be a list of places tried in order, including a named step (`- eval.dashboard_planning: inputs.user_query`) for requests whose root step does not carry the question (e.g. a resumed request); `guidelines:` for Guidelines; `skip_when:` like above. yes/no is scored 1/0, so review, verdict reuse and dashboards treat it like any check. Not scored when the trace lacks what it needs (expected answer, retriever or tool steps) or the request failed | 1 model call per request (PIIDetection, RegexMatch, ResponseLength: free rules) |
* **Judge models** are switchable per app or per metric: `databricks` (Databricks-managed judge),
  or any model URI MLflow supports, e.g. `databricks:/<serving-endpoint>` for Claude or Gemini
  served on Databricks. `ailens judge-compare` runs the candidates on the same traces and shows
  which agrees with your human reviewers.
* **Why a compile step:** Databricks production monitoring stores only each scorer's function
  body, so every scorer must be self-contained. The compiler bakes the prompt text and settings
  into `generated_scorers.py`; the same file runs in monitoring, backfill and CI.

## Install

Inside Databricks (notebook or job): `%pip install /Workspace/<path>/ailens-databricks` (or a
wheel from your artifact store). On a laptop: `uv add ./packages/ailens-databricks` and log in
with `databricks auth login --profile <name>`. Requires Python >= 3.10, MLflow 3.18.1+ (the version every API was checked against).

**Settings per AI system (`.env`):** `ailens.yaml` reads its settings from the environment
(`${MLFLOW_EXPERIMENT_NAME:-...}`, `${AILENS_UC_CATALOG:-}`, ...). Put them in a `.env` next to
that system's `ailens.yaml` (start from its `.env.example`, e.g. `examples/prism/.env.example`):
every `ailens` command and `tracing.init` load it, so no `set` is needed in the terminal and each
system keeps its own experiment, catalog and warehouse. A variable already set (a terminal `set`,
the app's own `.env`, a Databricks job parameter) always wins; `AILENS_DOTENV=off` skips the file.
`.env` is git-ignored; never put tokens in it for AI Lens (the login stays in `databricks auth login`).

## Add AI Lens to an app

1. **Trace it** (once at start-up):
   ```python
   from ailens_databricks import tracing
   tracing.init("ailens.yaml")
   with tracing.request_span("chat", user_id=u, session_id=s, inputs={"question": q}) as span:
       ...
       with tracing.eval_span("eval.sql_generation", payload) as ev:   # what judges read
           ev["output"] = {"sql_query": sql}
       tracing.set_outputs(span, {"answer": a, "items": [...]})       # what code checks read
   tracing.flush()   # at shutdown
   ```
   Secrets (tokens, keys, passwords, credentials in connection strings) are masked before
   export. Tracing failures never break the app.
2. **Describe the checks** in `ailens.yaml`: start from `examples/starter/ailens.yaml` (ready-made
   checks only, works for any app), then add app-specific ones (see `examples/prism/ailens.yaml`).
3. `ailens validate ailens.yaml` and `ailens compile ailens.yaml`; commit `generated_scorers.py`.
4. **Start the app.** Nothing else to run: see the next section.

## What happens when the app starts (self-service)

`tracing.init` sets everything up on Databricks by itself. The extra work runs in the background,
so it never slows the app down, and any failure is only logged: the app keeps serving and its
traces are still recorded.

1. **Experiment:** created on the first start if it does not exist (bound to Unity Catalog when
   `trace_location` is set). The catalog and schema are not created: an admin creates them once
   for all teams (`ailens sql <config> governance`).
2. **Announcement:** `ailens.*` tags on the experiment: app, environment, AI Lens version, the
   checks with their sample rates, last start. The AI Lens control notebook lists every
   experiment carrying them.
3. **Automatic judging:** on the first start, with `monitoring.auto_start: true` (the default),
   the checks are registered with Databricks automatic monitoring and the switch is set to on.
   On every later start, only what changed is updated (new check, changed rules or code, sample
   rate, `enabled: false`), the same actions as `ailens monitor --apply`. Checks are built from
   `ailens.yaml` when `generated_scorers.py` is missing or out of date.

**The on/off switch** is the experiment tag `ailens.scoring`. When it is `off`, the app does not
start judging, also after a restart. To switch from Databricks, import
`notebooks/ailens_control.py` into the workspace once (Workspace > Import), choose the action and
the app at the top and Run all:

| action | what it does |
|---|---|
| `status` | every AI system using AI Lens: switch, checks running, version, last start |
| `stop` | switch off, stop every check of one AI system (no more judge calls) |
| `start` | switch on, start the checks again at the sample rates from its `ailens.yaml` |

From a laptop, `ailens monitor-stop --yes` also switches off, and `ailens monitor --apply`
switches on.

**Cost:** judge checks are billed per call on the sampled traffic (`sample_rate`) once judging is
on; code checks are free. A team that wants to decide first writes `auto_start: false` (or sets
`AILENS_AUTO_START=false` when the example files are used): the app then only announces itself
and waits for `start` in the notebook.

**Who runs the judging:** Databricks runs automatic monitoring as the person (or service
principal) that first registered the checks on the experiment, so the first start should be with
the login meant to own it. Databricks runs at most 20 checks automatically per experiment.

A short-lived script (a few seconds) can exit before the background set-up finishes; the next
start completes it.

## Commands

| command | changes Databricks? | billed model calls? |
|---|---|---|
| `ailens validate / compile / check / sql` | no | no |
| `ailens init-experiment` | creates the experiment (and UC binding) | no |
| `ailens backfill [--gate sql_safety=1.0] [--rescore]` | adds scores to traces not yet scored | judge metrics, needs `--yes` |
| `ailens monitor` | no - shows the plan | no |
| `ailens monitor --apply` | starts / updates / replaces scorers, switch on | yes, on sampled live traffic |
| `ailens monitor-stop --yes` | stops every scorer, switch off (the app does not restart them) | no |
| `ailens review-queue [--apply] [--no-reuse]` | `--apply` writes reviewers' verdicts to the golden set, records automatic decisions, adds the rest to review sessions | no |
| `ailens golden-list` | no - lists the human verdicts in the golden set | no |
| `ailens golden-dataset [--apply] [--name]` | `--apply` copies the golden set into an evaluation dataset (experiment > Datasets) | no |
| `ailens golden-answers [--apply]` | `--apply` attaches the golden answer key's expected answers to matching traces | no |
| `ailens review-harvest [--write-uc]` | `--write-uc` upserts verdicts into UC | no |
| `ailens judge-compare --yes` | no | yes |

Cost control: start monitoring with a low `sample_rate` on judge metrics (e.g. 0.1) and the code
checks at 1.0; code checks cost nothing but warehouse/job time.

## Each trace is scored once

Every score AI Lens writes carries `ailens.check_version`: a short fingerprint of that check's
settings and code. `backfill` skips a trace that already has a score from the same version of a
check, and runs only the checks still missing, so running it twice adds no second score and makes
no second model call. When a check is changed (its rules, prompt, judge or code), its version
changes and backfill scores the traces again with the new version. `--rescore` scores again
anyway (e.g. after changing the judge endpoint behind the same name). Scores written before 0.1.12
have no version and count as done.

A check that does not apply to a trace (no expected answer, no retrieval step) leaves no score,
so backfill lists it as "to score" again next time; it stops before calling a model, so this
costs nothing. With `--gate`, a run that finds nothing new to score fails on purpose (a CI gate
must not pass without checking anything): use `--rescore` in CI.

Automatic monitoring scores each new trace once by itself. After upgrading AI Lens,
`ailens monitor` shows every check as "replace" (the generated code changed): that is expected.

## Whole-conversation checks

Ready-made conversation judges read every message of one chat in order, not one request:

| `judge:` | answers |
|---|---|
| `ConversationCompleteness` | 1 if every question asked in the chat was answered by the end |
| `UserFrustration` | 1 never frustrated, 0.5 frustrated but resolved, 0 still frustrated |
| `KnowledgeRetention` | 1 if later answers remember what the user said earlier |
| `ConversationalSafety`, `ConversationalRoleAdherence`, `ConversationalToolCallEfficiency` | 1 yes / 0 no |
| `ConversationalGuidelines` (needs `guidelines:`) | 1 if the whole chat follows the rules |

A chat is the traces that share one session id: the app passes `session_id=` to
`tracing.request_span` (stored as the trace's `mlflow.trace.session`; ShopEase uses
`customer:mode:thread`). Set `inputs` / `outputs` to the question and answer fields so the judge
reads a clean conversation instead of every field the app returns, and `min_turns` (default 1)
to leave out chats that are too short (a one-message chat is judged by the per-message checks).

```yaml
  - name: user_frustration
    type: builtin_judge
    judge: UserFrustration
    inputs: inputs.question
    outputs: outputs.answer
    min_turns: 2
    sample_rate: 0.2
```

The score is stored on the chat's **first** trace with `ailens.session_turns` (how many messages
were judged). `backfill` fetches every message of each chat it touches, so the judge always sees
the whole chat; when the chat grows, it is judged again and the new score sits beside the old one.
Conversation scores are never decided automatically by reused verdicts: low ones always go to
people in `review-queue`. `skip_when` does not apply to conversation checks.

Databricks runs at most 20 checks automatically per experiment; `validate` and `monitor` warn when
more are switched on (`backfill` can still run them all).

## Human review (false alarms)

`review-queue` puts every trace where a judge scored a metric below `review.threshold` into a
per-metric labeling session. Reviewers open it in the Databricks Review App and answer
"Real issue / False alarm / Unsure" with a comment. `review-harvest` reports the false-alarm
rate per metric and stores verdicts in `<catalog>.<schema>.ailens_reviews`; `ailens sql
<config> dashboard` prints queries for a Databricks dashboard on that table.

With Unity Catalog trace storage, Databricks **copies** each trace into the experiment when it is
added to a review session (new trace ID; tags kept, judge scores not). AI Lens therefore writes
the judge's score, reason, item and original trace ID as `ailens.review.*` / `ailens.source_trace_id`
tags before adding it, so the reviewer sees why it was flagged and harvest links every verdict
back to the original trace. The copies live in the experiment, outside the UC tables, so limit
who can open the experiment too. `backfill` and `review-queue` skip these copies.

## Reusing human verdicts (golden set)

Each `review-queue --apply` first reads the reviewers' answers and writes every "Real issue" or
"False alarm" onto the ORIGINAL trace (`ailens.golden = true`, `ailens.verdict.<metric>` and a
`human_verdict:<metric>` expectation). Those traces are the golden set: in Databricks, filter the
Traces tab by the tag; on the command line, `ailens golden-list`.

A later low score is then decided from the golden set instead of being sent to a person, when ALL
of these hold (see `feedback.py`): same metric and rubric version; the questions share most words
(`review.reuse.question_min`, default 0.8) and have the same numbers, dates, quoted values and
meaning-changing words (total/average, top/bottom, monthly/weekly, not/without, ...); the judged
work (the rubric's `{{output.*}}` fields, e.g. the SQL) matches (`content_min`, default 0.7) with
the same numbers and literals; the judge complains no more strongly than in the reviewed case;
and matching verdicts agree. A false alarm becomes a pass, a real issue a fail, written on the
trace as `final:<metric>` (1 or 0) with the evidence as its reason and tags `ailens.auto.<metric>`
/ `ailens.auto_from.<metric>`. Anything else still goes to a person. `--no-reuse` (or
`review.reuse.enabled: false`) sends every low score to people.

The question is read from the root step's inputs (`review.reuse.question_field`, or the usual keys
such as `question` / `user_query`). When some requests carry it elsewhere, list the places in
order with `review.reuse.question_from` (same form as a ready-made check's `inputs:`), e.g.
`[inputs.user_query, "eval.dashboard_planning: inputs.user_query"]`. A trace whose question is in
none of them is never matched: it goes to a person.

### The golden set under Datasets

`ailens golden-dataset <config> --apply` copies the golden set into an MLflow evaluation dataset
linked to the experiment, so it can be browsed under the experiment's **Datasets** and used with
`mlflow.genai.evaluate`. One record per golden question: `inputs` = `{"question": ...}`,
`expectations` = `human_verdict:<metric>` (real_issue / false_alarm) for every metric a person
decided, `expected_facts` / `expected_response` when the golden answer key gave the trace one, and
`golden_source_traces`. Records are merged by question, so running it again updates them instead of
adding copies. On Databricks the dataset is the Unity Catalog table
`<catalog>.<schema>.<app>_golden_set`, next to the review table (`--name` to choose another). The
Prism daily job runs it after `review-harvest`. The traces stay the source: the dataset is a copy.

## Golden answer key (scoring with golden data)

The judges above score without knowing the right answer. For important questions, a person can
write the correct answer once, taken from the data itself (never copied from the app's answer),
in a file named by `golden_answers:` in ailens.yaml (format in `golden_answers.py`; Prism's is
`examples/prism/golden_answers.yaml`). Anything in `<angle brackets>` is a placeholder and stops
the command until it is filled in.

`ailens golden-answers <config>` (preview) / `--apply` attaches each expected answer to the traces
whose question matches it, as MLflow expectations `expected_facts` / `expected_response` (source:
the person in `written_by`). Matching uses the same rules as verdict reuse (`review.reuse`:
most words shared, same numbers, dates and meaning-changing words); a question matching two
answers gets none, and an expected answer already on a trace is never changed. A ready-made
`Correctness` check (`judge: Correctness`) then scores only those traces, so the same trace shows
scores with golden data (Correctness) and without it (the other judges).

## Automatic monitoring (one-time workspace setting)

The app registers its checks when it starts (see above), or `ailens monitor <config> --apply` does
it by hand; Databricks then scores new traces by itself (results in 15-20 minutes). A workspace admin must first switch on the Beta **Production
Monitoring for MLflow** (avatar > Previews). Without it, the monitoring job ("Trace Metrics
Computation Job" in Jobs & Pipelines) fails with `PERMISSION_DENIED: This feature has not been
enabled for this workspace` and no scores appear. Confirmed on Prism, 15 Dec 2026: registering
from a laptop works once the preview is on. Stop with `ailens monitor-stop <config> --yes`.

## Unity Catalog trace storage (governance)

Traces in Unity Catalog tables get table-level permissions, SQL and dashboards, and no
per-experiment trace limit. One schema (e.g. `dev.ai_lens`) serves every AI app: each app's
tables are named after it (`<app>_otel_*`, or `trace_location.table_prefix`), and the review table
has an `app` column. Order matters:

1. **Catalog and schema** exist (the catalog must not use Default Storage or Private Link-protected
   storage: Databricks cannot write traces there yet). `CREATE SCHEMA` is in `ailens sql <config> governance`.
2. **SQL warehouse** with CAN USE; its ID (or the HTTP path, the ID is taken from it) in `AILENS_SQL_WAREHOUSE_ID`.
3. **New experiment** (binding happens only at creation): set `AILENS_UC_CATALOG`,
   `MLFLOW_EXPERIMENT_NAME=<new path>`, then `ailens init-experiment <config>`. It prints the four
   tables (`<prefix>_otel_spans|logs|annotations|metrics`) and sets the monitoring warehouse on the
   experiment (Databricks reads it from there; set it before registering checks).
4. **Access**: `ailens sql <config> governance` prints the grants with the real table names.
   `ALL PRIVILEGES` is not enough for trace tables: MODIFY and SELECT are granted explicitly.
5. **Point the app** at the new experiment (`MLFLOW_EXPERIMENT_NAME`), stop writing to the old one.
6. **Optional, copy history**: run `notebooks/migrate_traces_to_uc.py` in Databricks (cluster on
   Runtime 15.3+). Traces, scores and tags (so the golden set) are copied; review sessions are not.
7. `ailens monitor <config> --apply` on the new experiment; viewing traces in the UI asks for a
   SQL warehouse in the Traces tab.

Read back from Unity Catalog, each step's inputs and outputs arrive as one block of JSON text
instead of fields. Every check and the verdict reuse turn that text back into fields before
reading it (0.1.9), so the same `ailens.yaml` scores traces the same way in either storage.
Two ready-made checks read the trace inside MLflow itself (`RetrievalGroundedness`,
`ToolCallEfficiency` and the other retrieval / tool-call judges): check them on Unity Catalog
traces before relying on them.

## Tests

`pytest packages/ailens-databricks/tests/<file>` (one file at a time), `pytest examples/prism`
and `pytest examples/shopease` (needs `SHOPEASE_ROOT` pointing at the ShopEase app) - run
separately, tracing is set up once per process. They use a local sqlite MLflow store and a fake judge: no Databricks,
no cost.

## Known limits

Not yet confirmed on a real workspace (first Databricks run should check):
* the Databricks-managed judge's real reply format on these rubrics (a fenced JSON reply is
  recovered; any other shape is reported as a scorer error, never silently dropped);
* whether production monitoring also picks up the review copies described above (backfill and
  review-queue already skip them; if monitoring scores them, add a `monitoring.filter`);
* Unity Catalog storage: init-experiment and traces landing in the tables are confirmed
  (15 Dec 2026); still to confirm are scores saved to `<prefix>_otel_annotations`, grants,
  the migration notebook, monitoring and verdict reuse on UC traces;
* self-service set-up (0.1.13, tested locally with a stand-in for the scorer registry): to
  confirm on the workspace are registering from an app at start, the notebook's `status` search
  for `ailens.*` tags, and `stop` / `start` by someone other than the person who registered the
  checks;
* conversation checks in automatic monitoring: Databricks supports them (scores land on the chat's
  first trace); backfill is tested locally (0.1.12), the monitoring job on this workspace is not yet.

* Production monitoring of custom scorers needs a Databricks-hosted experiment (OSS MLflow can
  register but not run them).
* Labeling sessions / Review App are Databricks-only.
* Dashboards on the UC trace tables are added once the tables exist and their columns are
  confirmed; review-table dashboards work now.
