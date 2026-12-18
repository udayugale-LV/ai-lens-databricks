# AI Lens for Databricks

Watch and judge any AI system on Databricks: every request is recorded as a trace, AI judges and
free code checks score it automatically, and low scores go to people for review. Their verdicts
are reused, so the same case is never reviewed twice.

This folder is the Databricks version only. The earlier Langfuse version is a separate project.

## Set up an AI system in 3 steps

1. **Install the plugin in Claude Code** (once per computer):
   ```
   /plugin marketplace add D:\BET_AI_2026_ai_lens_databricks
   /plugin install ai-lens-databricks@ai-lens-databricks
   ```
2. **Open your AI system's project in Claude Code and run** `/ai-lens-databricks`.
   Claude reads the code, asks what the app is for, and shows you the checks it plans: judges
   written for your app's own steps, free code checks, and ready-made judges that fit. After
   your OK it adds the tracing lines, writes and tests the checks, and tells you the two lines to
   add to `.env`.
3. **Start your app.** Traces appear in Databricks (Experiments), and the judges switch on by
   themselves. Scores arrive 15-30 minutes after each question.

You need a Databricks login on the computer (`databricks auth login --profile <name>`), and a
workspace admin must have done the one-time workspace setup (see the package README).

## What is in this folder

| Folder | What it is |
|---|---|
| `packages/ailens-databricks` | The AI Lens package and the `ailens` command. Full reference: its `README.md` |
| `packages/ailens-databricks/notebooks/ailens_control.py` | Databricks notebook: see every AI system, switch judging off or on |
| `plugins/ai-lens-databricks` | The Claude Code skill `/ai-lens-databricks` |
| `examples/starter` | Ready-made checks that work for any AI system |
| `examples/shopease` | A support bot with tools: 12 checks, including whole-conversation checks |
| `examples/prism` | A multi-agent dashboard builder: 18 checks, rubric judges on its steps |

## Daily use

- See traces and scores: Databricks > Experiments > your experiment > Traces.
- Send low scores to people: `ailens review-queue ailens.yaml --apply`, then the Databricks Review App.
- Switch judging off or on: the AI Lens control notebook, or `ailens monitor-stop` / `ailens monitor --apply`.
