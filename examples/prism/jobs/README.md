# Prism daily job: judging and human review

One job, `ailens-prism-daily`, runs Prism's whole AI Lens loop every day at 07:00 IST on
serverless compute, so nobody has to type the commands in cmd:

| task | runs | what it does |
|---|---|---|
| `score` | `ailens backfill ailens.yaml --sample --yes --max <max_traces>` | judges the newest traces not scored yet: free code checks on every request, judges on their `sample_rate` share (0.3 = 3 in 10 requests) |
| `review_queue` (after `score`) | `ailens review-queue ailens.yaml --apply` | saves reviewers' answers as golden data, decides repeat cases from it, sends new low scores to the Review App |
| `review_harvest` (after `review_queue`) | `ailens review-harvest ailens.yaml --write-uc`, then `ailens golden-dataset ailens.yaml --apply` | collects every verdict, reports the false-alarm rate per check, saves the verdicts to the review table, copies the golden set into the dataset `<catalog>.<schema>.prism_golden_set` (experiment > Datasets) |

This job replaces Databricks automatic monitoring (the "Trace Metrics Computation Job") for
Prism. Do not run both: they would judge and bill the same traffic twice.

**Sampling.** `--sample` picks requests by a hash of the trace ID, so the same requests are
always the ones judged: a request left out today is not drawn again tomorrow. A judged request
gets every judge. To change the share, edit `sample_rate` in `ailens.yaml` (or the default of
`AILENS_JUDGE_SAMPLE_RATE`), run `ailens compile ailens.yaml`, and commit both files. Do not set
the variable in the job only: the job would stop with "generated_scorers.py is out of date".

**Cost.** Only `score` calls the judge model (billed per judged request). Traces already scored
are skipped, so a retry or a second run the same day costs nothing extra. `review_queue` and
`review_harvest` cost a few minutes of serverless compute.

**`max_traces`** (default 500): how many of the newest traces `score` looks at. Keep it above
Prism's requests per day, or the oldest requests of a busy day are never judged.

**`all_judges`** (default `false`): `true` runs every judge on the selected traces instead of their
`sample_rate` share, for a demo or a one-off check. Use it with a small `max_traces` (Run now with
different parameters: `all_judges` = `true`, `max_traces` = `1` judges just the newest question), or it
judges every unscored trace among the newest `max_traces`. Nothing to recompile.

If `score` fails, `review_queue` still runs (`run_if: ALL_DONE`), so earlier low scores still go
to review; the run is marked failed and the failure e-mail is sent.

## Files

* `human_review.py`: the Databricks notebook every task runs (`step` = `score`, `queue` or
  `harvest`). It installs `packages/ailens-databricks` from this same repo, then runs the command.
* `human_review_job.json`: the job definition, with `<...>` placeholders.

## Set up (once)

1. Put this repo in the Databricks workspace (a Git folder), and note its path, for example
   `/Workspace/Users/<you>/BET_AI_2026_ai_lens_databricks`. `examples/prism/generated_scorers.py`
   must be in it (run `ailens compile ailens.yaml` and commit the file).
2. In `human_review_job.json`, replace:
   * `<REPO_PATH>` (all three tasks) with that path;
   * `<SQL_WAREHOUSE_ID>` with the warehouse that reads Unity Catalog traces and writes the review table;
   * `<CATALOG.SCHEMA.ailens_reviews>` with the review table (or leave it empty and set
     `uc_catalog` when traces are stored in Unity Catalog).
   Leave `experiment` empty to use the experiment in `ailens.yaml`.
3. Switch off automatic monitoring for the experiment, from cmd in `examples\prism`:

   ```cmd
   ailens monitor-stop ailens.yaml --yes
   ```

   `monitoring.auto_start` is `false` in `ailens.yaml`, so nothing switches it back on.
4. Create the job (or, if `ailens-prism-human-review` already exists, update it: see below):

   ```cmd
   databricks jobs create --json @examples\prism\jobs\human_review_job.json
   ```

5. Test it once: Jobs & Pipelines -> `ailens-prism-daily` -> **Run now**.
6. The job is created with its schedule **paused**, so nothing runs (or costs) until you choose.
   To run it every day: the job -> Schedule -> **Resume**.

## Day to day

* Pause / resume: Jobs & Pipelines -> the job -> Schedule -> **Pause** / **Resume**.
* After changing `human_review_job.json`: `databricks jobs reset --job-id <id> --json @...`
  (the file holds the job settings only; `reset` needs them under `new_settings`). This also
  turns the old `ailens-prism-human-review` job into `ailens-prism-daily`, keeping its history.
  The file says `"pause_status": "PAUSED"`, so `reset` pauses the schedule: resume it again
  afterwards if the job should keep running daily.
* Failures e-mail the address in `email_notifications`.
