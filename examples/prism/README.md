# Prism AI on AI Lens for Databricks

* `ailens.yaml` - Prism's 18 checks: 10 judges on eval.dashboard_planning / eval.query_planning /
  eval.sql_generation; 4 free code checks: sql_safety, chart_task_completion, chart_has_data and
  dashboard_task_completion; 3 ready-made MLflow judges on the question and written answer:
  answer_safety, answer_relevance, answer_guidelines; and answer_correctness, which scores only
  questions that have an expected answer in the golden answer key.
* `golden_answers.yaml` - the golden answer key: correct answers a person writes from the data.
  Fill in the `<...>` placeholders first; `ailens golden-answers ailens.yaml --apply` attaches them
  to matching traces, then `ailens backfill ailens.yaml --metric answer_correctness --yes`.
* `prompts/` - the AI Lens rubrics from the Langfuse setup, unchanged. The compiler only swaps the answer key
  `score` -> `result` for MLflow's judge interface.
* Prism already writes the spans these read (its patched `app/core/observability.py`).

Steps:
1. Copy this folder into the Prism repo (e.g. `ai_lens/`).
2. The experiment is `/Users/udaybhaskar.ugale@latentviewo365.onmicrosoft.com/prism-ai-lens-evals`
   (renamed from `prism-ai-lens-test` in the same folder on 15 Dec 2026). Prism's `.env` must use the same `MLFLOW_EXPERIMENT_NAME`, or Prism creates a new,
   empty experiment under the old name. Then `ailens validate ai_lens/ailens.yaml` (check the experiment line)
   and `ailens compile ai_lens/ailens.yaml`.
3. Run Prism with tracing on, ask a few questions, then
   `ailens backfill ai_lens/ailens.yaml --max 5 --yes` to score them once (about 16 judge calls
   per 2-chart question).
4. Automatic judging: switch it on once with `ailens monitor ai_lens/ailens.yaml --apply` (billed per
   judged request). Prism sends its traces with its own code (`app/core/observability.py`), not with
   AI Lens' `tracing.init`, so it does not switch judging on by itself at start-up.
