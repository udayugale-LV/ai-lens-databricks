# Prism daily human review job

Runs the AI Lens human-review loop for Prism every day at 07:00 IST, on serverless compute,
so nobody has to type the commands in cmd.

| task | runs | what it does |
|---|---|---|
| `review_queue` | `ailens review-queue ailens.yaml --apply` | saves reviewers' answers as golden data, decides repeat cases from it, sends new low scores to the Review App |
| `review_harvest` (after `review_queue`) | `ailens review-harvest ailens.yaml --write-uc` | collects every verdict, reports the false-alarm rate per check, saves the verdicts to the review table |

Neither task calls a judge model: the only cost is a few minutes of serverless compute a day.
If the judges are switched off, the job finds no new low scores and simply has nothing to do.

## Files

* `human_review.py` - the Databricks notebook both tasks run (`step` = `queue` or `harvest`). It
  installs `packages/ailens-databricks` from this same repo, then runs the command.
* `human_review_job.json` - the job definition.

## Set up (once)

1. Put this repo in the Databricks workspace (a Git folder), and note its path, for example
   `/Workspace/Users/<you>/BET_AI_2026_ai_lens_databricks`.
2. In `human_review_job.json`, replace:
   * `<REPO_PATH>` (both tasks) with that path;
   * `<SQL_WAREHOUSE_ID>` with the warehouse that writes the review table;
   * `<CATALOG.SCHEMA.ailens_reviews>` with the review table (or leave it empty and set
     `uc_catalog` when traces are stored in Unity Catalog).
   Leave `experiment` empty to use the experiment in `ailens.yaml`.
3. Create the job from cmd, in the repo folder:

   ```cmd
   databricks jobs create --json @examples\prism\jobs\human_review_job.json
   ```

4. Test it once: Jobs & Pipelines -> `ailens-prism-human-review` -> **Run now**.

## Day to day

* Pause / resume: Jobs & Pipelines -> the job -> Schedule -> **Pause** / **Resume**.
* After changing `human_review_job.json`: `databricks jobs reset --job-id <id> --json @...`
  (the file holds the job settings only; `reset` needs them under `new_settings`).
* Failures e-mail the address in `email_notifications`.
