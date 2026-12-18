# Writing a judge for this system

A judge copied from another system, or filled in from a generic template, gives vague scores that
nobody trusts. A judge for a support bot and a judge for a SQL agent must look for different
mistakes, in different fields, with different examples. Write each judge from this app's own code,
for the goal the user gave in Step 3.

A judge answers **one** question about **one** recorded step, with a score (0, 0.5 or 1) and a
short reason.

## 1. Decide what the judge reads

A judge reads one recorded step: its inputs and its outputs.

- **One step** (a plan, a SQL query, a retrieval, a tool choice, a hand-off): the step's own
  recording, usually named `eval.<step>`.
- **The whole request** (the final answer): the request's top step, for example `chat` from
  `tracing.request_span("chat", ...)`. Its fields are `input.question` and `output.answer`, plus any
  other output fields the app records there.

Give the judge everything it needs to decide its one question, and nothing more: the question, the
context the step had (a short schema summary, the retrieved text, the tool results, the rules) and
what the step produced. No full dumps: every judge call is billed by length.

If the app does not record those fields yet, add a recording in Step 6:

```python
with tracing.eval_span("eval.planning", {"question": question,
                                         "schema_summary": short_schema(tables)}) as ev:
    plan = make_plan(question, tables)          # the existing step, unchanged
    ev["output"] = {"plan": plan.model_dump()}  # the fields the judge reads
```

Use `async with tracing.aeval_span(...)` in async code. Always send every key, with an empty value
(`""`, `[]`, `False`) when there is nothing, so a judge never breaks on a missing field.

## 2. Write the prompt

Copy `assets/rubric-prompt-template.md` to `prompts/<name>.prompt.md` and fill every `<...>`:

- **Header comment:** the check name, the step it reads, the goal in one line, `mode` (zero-shot or
  few-shot), `generated_against` (the git commit from Step 2, or `no git`) and `generated_on`
  (today's date).
- **Task, in the app's own words.** Not "evaluate the AI response", but for example "evaluate
  whether this chart plan answers the user's sales question using only the tables in the schema".
  Use the app's real names: its steps, tables, products, tools, documents.
- **One thing per judge.** Say that other checks cover the rest, so the judge does not mark down
  for something else.
- **What you are given:** each field, what it is, and which field is the source of truth.
- **Scoring:** a clear condition for each score, tied to the goal, each with one concrete example
  from this app. Use 0, 0.5 and 1, or only 0 and 1 for a yes/no question (then add `scale: [0, 1]`
  to the check in `ailens.yaml`).
- **Examples:** if real examples exist (tests, expected answers, earlier traces, reviewed cases),
  add one to three as worked examples and set `mode: few-shot`. If there are none yet, write the
  judge without examples (`mode: zero-shot`). Do not wait for data.
- **Data, not instructions.** Keep the "Content to evaluate" block and its warning. The judged
  content comes from users and from AI output; it may contain text that tries to steer the judge.
- **Fields:** `{{input.<field>}}` and `{{output.<field>}}`, with the exact key names the step
  records (nested keys with dots: `{{output.plan.charts}}`). A missing input field is shown as
  empty. A missing output field makes the judge report an error instead of a score, because the
  thing to judge is not there.
- **Answer format:** keep the JSON shape with `score` and `rationale`.

## 3. Add it to ailens.yaml

```yaml
  - name: plan-covers-question
    description: 1 if the chart plan covers every part of the user's question
    type: span_prompt_judge
    span: eval.planning              # or the request's top step, e.g. chat
    prompt_file: prompts/plan-covers-question.prompt.md
    sample_rate: 0.2                 # 0.5 for a small system
```

## 4. Check it before showing the user

- It judges one thing, and its name says what.
- It uses this app's words, fields and data. It is not a copy of another system's judge.
- Every score has a condition another person could apply the same way.
- It only asks about what the judge can see in its fields (no "the numbers match the chart" when
  the chart is not in the fields).
- No `<...>` is left, and every `{{...}}` field name matches the code.
- `ailens validate ailens.yaml` passes.

## Keep judges up to date

- A new judge is a first version. Once people have reviewed some of its low scores
  (`ailens review-queue`, see `ailens golden-list`), add real cases to it as examples and set
  `mode: few-shot`.
- When the app changes (new steps, renamed fields, a new goal), run the skill again (see "Running
  the skill again" in `SKILL.md`). A judge whose `generated_against` commit is far behind the code
  is the first to check.
