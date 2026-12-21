"""`ailens` command line. Every command takes the app's ailens.yaml.

Read-only / free:     validate, compile, check, sql, monitor (plan), review-queue (plan), review-harvest,
                      golden-list, golden-dataset (plan)
Change Databricks:    init-experiment, monitor --apply, monitor-stop, review-queue --apply (writes
                      human verdicts to the golden set, records automatic decisions, queues the rest),
                      review-harvest --write-uc, golden-dataset --apply (golden set -> Datasets)
Billed model calls:   backfill (judge metrics), judge-compare   -> need --yes
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional


def _cfg(path: str):
    from ailens_databricks.config import load_config
    return load_config(path)


def _generated(cfg, path: str, *, allow_stale: bool = False):
    from ailens_databricks.compiler import GENERATED_FILE, is_stale, load_generated
    if is_stale(cfg, path):
        if not allow_stale:
            sys.exit(f"{cfg.base_dir / GENERATED_FILE} is missing or out of date - run: ailens compile {path}")
    return load_generated(cfg)


def _print_table(rows: List[dict]) -> None:
    if not rows:
        print("(none)")
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


def cmd_validate(a):
    cfg = _cfg(a.config)
    print(f"OK  app={cfg.app} env={cfg.environment} experiment={cfg.databricks.experiment}")
    tl = cfg.databricks.trace_location
    print(f"    traces -> {'Unity Catalog ' + tl.catalog + '.' + tl.schema if tl else 'experiment storage'}")
    from ailens_databricks.compiler import is_session_metric
    from ailens_databricks.monitoring import MAX_SCORERS
    for m in cfg.metrics:
        model = m.params.get("model") or (cfg.judge.default_model if m.is_judge else "-")
        chat = f"  whole conversation (from {m.params.get('min_turns') or 1} messages)" if is_session_metric(m) else ""
        print(f"    {'on ' if m.enabled else 'off'} {m.name:<28} {m.type:<18} judge={model:<28} sample={m.sample_rate}{chat}")
    if len(cfg.enabled_metrics) > MAX_SCORERS:
        print(f"    note: {len(cfg.enabled_metrics)} checks are on; Databricks runs at most {MAX_SCORERS} "
              f"automatically per experiment (backfill can still run them all)")


def cmd_compile(a):
    from ailens_databricks.compiler import compile_config
    cfg = _cfg(a.config)
    out = compile_config(cfg, a.config, a.out)
    print(f"wrote {out} ({len(cfg.enabled_metrics)} scorers)")


def cmd_check(a):
    from ailens_databricks.compiler import is_stale
    cfg = _cfg(a.config)
    if is_stale(cfg, a.config):
        sys.exit("FAIL generated_scorers.py is out of date with ailens.yaml / prompt files - run `ailens compile`")
    print("OK config valid and generated scorers up to date")


def _trace_table_names(cfg, exp) -> dict:
    """The experiment's Unity Catalog trace tables: the names Databricks reports for spans, logs and
    annotations, and the metrics table (not reported) from the same prefix."""
    names = cfg.databricks.trace_tables(getattr(exp, "experiment_id", None))
    loc = getattr(exp, "trace_location", None)
    for kind, attr in (("spans", "full_otel_spans_table_name"), ("logs", "full_otel_logs_table_name"),
                       ("annotations", "full_annotations_table_name")):
        real = getattr(loc, attr, None) if loc is not None else None
        if real:
            names[kind] = real
    return names


def cmd_init_experiment(a):
    from ailens_databricks import tracing
    cfg = _cfg(a.config)
    tl = cfg.databricks.trace_location
    if tl:
        # Done here directly (not through tracing.init, which never stops an app) so a failure
        # shows Databricks' real reason.
        import mlflow
        from mlflow.entities.trace_location import UnityCatalog
        os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.databricks.sql_warehouse_id or ""
        mlflow.set_tracking_uri(cfg.databricks.tracking_uri)
        try:
            mlflow.set_experiment(cfg.databricks.experiment, trace_location=UnityCatalog(
                catalog_name=tl.catalog, schema_name=tl.schema, table_prefix=tl.table_prefix))
        except Exception as exc:
            sys.exit(f"could not create the experiment in Unity Catalog {tl.catalog}.{tl.schema} "
                     f"(tables {tl.table_prefix}_otel_*): {type(exc).__name__}: {exc}\n"
                     f"  check: the schema exists (CREATE SCHEMA {tl.catalog}.{tl.schema}); warehouse "
                     f"{cfg.databricks.sql_warehouse_id} exists and you can use it; you can create tables in the "
                     "schema. Safe to rerun with the same experiment name.")
    if not tracing.init(cfg, auto_start=False):
        sys.exit("could not create/bind the experiment - see the warning above")
    print(f"experiment ready: {cfg.databricks.experiment}")
    if cfg.databricks.trace_location:
        import mlflow
        exp = mlflow.get_experiment_by_name(cfg.databricks.experiment)
        loc = getattr(exp, "trace_location", None)
        if loc is None:
            sys.exit("the experiment exists but is NOT bound to Unity Catalog. An experiment can only be bound "
                     "when it is created: use a new experiment name (MLFLOW_EXPERIMENT_NAME) and run this again.")
        print("traces are stored in Unity Catalog:")
        for kind, name in _trace_table_names(cfg, exp).items():
            print(f"  {kind:<12} {name}")
        # Monitoring jobs read Unity Catalog traces through this warehouse, and Databricks wants it
        # on the experiment BEFORE checks are registered.
        mlflow.tracing.set_databricks_monitoring_sql_warehouse_id(
            cfg.databricks.sql_warehouse_id, experiment_id=exp.experiment_id)
        print(f"monitoring SQL warehouse set on the experiment: {cfg.databricks.sql_warehouse_id}")
        print(f"next: ailens sql {a.config} governance   (access rules with these table names)")


def _print_check_errors(errors) -> None:
    """One line per failing check (its first error), so a failure says why."""
    if not errors:
        return
    print(f"\n{len(errors)} check results are errors:")
    seen = set()
    for tid, check, msg in errors:
        if check in seen:
            continue
        seen.add(check)
        print(f"  {check:<26} {msg.strip().splitlines()[0][:300] if msg.strip() else '(no message)'}")
    print()


def cmd_backfill(a):
    from ailens_databricks import backfill
    cfg = _cfg(a.config)
    gen = _generated(cfg, a.config)
    traces = backfill.find_traces(cfg, filter_string=a.filter, max_results=a.max)
    scorers = backfill.select_scorers(gen, a.metric)
    judges = {s.name for s in scorers if gen.METRICS[s.name]["is_judge"]}
    chats = [s.name for s in scorers if backfill.is_session_scorer(s)]
    print(f"{len(traces)} traces x {len(scorers)} metrics ({len(judges)} use a judge model"
          + (f"; {len(chats)} judge whole conversations" if chats else "") + ")")
    work = backfill.plan(cfg, gen, traces, a.metric, rescore=a.rescore, sample=a.sample)
    new = {t.info.trace_id: t for group in work["trace_groups"].values() for t in group}
    for t in list(new.values())[:10]:
        preview = str(getattr(t.info, "request_preview", "") or "").replace("\n", " ")[:90]
        print(f"  {t.info.trace_id}  {preview}")
    if work.get("out_of_sample"):
        print(f"sampling: {work['out_of_sample']} of {len(traces)} traces are outside the sample_rate of "
              "some checks and get only the other checks (always the same traces left out)")
    if work["skipped"]:
        print(f"skipped {work['skipped']} traces already scored by these checks (same version)"
              + (" or outside their sample" if a.sample else "") + " - use --rescore to score them again")
    per_check: dict = {}
    for names, group in work["trace_groups"].items():
        for n in names:
            per_check[n] = per_check.get(n, 0) + len(group)
    if per_check:
        print("to score: " + ", ".join(f"{n} ({c})" for n, c in per_check.items()))
    message_checks = len(scorers) - len(chats)
    partly_done = any(len(names) < message_checks for names in work["trace_groups"])
    if partly_done and not a.sample:
        print("note: a check that does not apply to a trace (e.g. no expected answer, no retrieval step) "
              "leaves no score, so it is tried again next time - it makes no model call then")
    if chats:
        print(f"conversations: {sum(len(v) for v in work['session_groups'].values())} to score, "
              f"{work['sessions_skipped']} already scored"
              + (f", {work['sessions_short']} too short" if work.get("sessions_short") else "")
              + (f"; {work['no_session']} traces have no conversation id" if work["no_session"] else ""))
    needs_judge = any(n in judges for names in list(work["trace_groups"]) + list(work["session_groups"]) for n in names)
    if not work["trace_groups"] and not work["session_groups"]:
        print("nothing to score: every selected check already scored these traces")
        if a.gate:
            sys.exit("GATE: nothing was scored, so nothing was checked - use --rescore in CI")
        return
    if needs_judge and not a.yes:
        sys.exit("judge metrics make billed model calls (about one per evaluated step per trace) - rerun with --yes")
    try:
        metrics = backfill.run(cfg, gen, metrics=a.metric, traces=traces, rescore=a.rescore, work=work,
                               sample=a.sample)
    except backfill.ScoresNotSaved as exc:
        print(json.dumps(exc.metrics, indent=2, sort_keys=True))
        _print_check_errors(backfill.LAST.get("errors") or [])
        sys.exit(f"NOT SAVED: {exc}")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    errors = backfill.LAST.get("errors") or []
    _print_check_errors(errors)
    if not metrics:
        if (partly_done or work["skipped"] or work["sessions_skipped"]) and not a.gate and not errors:
            print("no new scores: the checks still to run did not apply to these traces")
            return
        sys.exit("NO SCORES: every check either failed (errors above) or did not apply to these traces.")
    saved, total = backfill.LAST.get("saved", 0), backfill.LAST.get("traces", len(traces))
    print(f"scores saved on {saved} of {total} traces (check the Assessments panel in Databricks)"
          + (f"; {len({e[1] for e in errors})} checks returned errors - see above" if errors else ""))
    if a.gate:
        thresholds = {k: float(v) for k, v in (g.split("=", 1) for g in a.gate)}
        failures = backfill.gate(metrics, thresholds)
        if failures:
            sys.exit("GATE FAILED: " + "; ".join(failures))
        print("GATE PASSED")


def cmd_monitor(a):
    from ailens_databricks import monitoring
    cfg = _cfg(a.config)
    gen = _generated(cfg, a.config)
    from ailens_databricks import autostart
    actions = monitoring.plan(cfg, gen, prune=a.prune)
    _print_table([{"action": x.kind, "metric": x.metric, "detail": x.detail} for x in actions])
    state = autostart.switch_state(cfg)
    print(f"\nswitch in Databricks ({autostart.SWITCH}): {state or 'not set yet'}"
          + (" - the app does not start judging while it is off" if state == autostart.OFF else ""))
    if not a.apply:
        print("plan only - nothing changed. Running scorers sample live traffic and judge metrics are billed "
              "per call; rerun with --apply to make these changes.")
        return
    for line in monitoring.apply(cfg, gen, actions):
        print("done:", line)
    if state != autostart.ON:
        autostart.set_switch(cfg, autostart.ON)
        print("switch turned on: the app keeps these checks up to date when it starts")


def cmd_monitor_stop(a):
    from ailens_databricks import monitoring
    cfg = _cfg(a.config)
    if not a.yes:
        sys.exit("this stops ALL scorers on the experiment - rerun with --yes")
    from ailens_databricks import autostart
    print("stopped:", ", ".join(monitoring.stop_all(cfg)) or "(none running)")
    autostart.set_switch(cfg, autostart.OFF)
    print("switch turned off: the app will not start them again when it restarts. To start again: the "
          "AI Lens control notebook (action: start) or `ailens monitor --apply`.")


def cmd_review_queue(a):
    from ailens_databricks import backfill, feedback, review
    cfg = _cfg(a.config)
    traces = backfill.find_traces(cfg, filter_string=a.filter, max_results=a.max, include_spans=False)
    reuse = cfg.review.reuse.enabled and not a.no_reuse
    golden, notes, decided = None, [], {}
    if reuse:
        # 1. reviewers' answers so far -> the golden set (verdicts written on the original traces)
        promos, conflicts, warnings = feedback.promote(cfg, review.collect(cfg), apply=a.apply)
        if promos:
            print(f"Human verdicts {'added to' if a.apply else 'to add to'} the golden set: {len(promos)}")
            _print_table([{"metric": p.golden.metric, "trace_id": p.golden.trace_id, "verdict": p.golden.verdict,
                           "was": p.previous or "-", "reviewer": p.golden.reviewer,
                           "question": p.golden.question[:40]} for p in promos])
        for line in conflicts:
            print(f"NOTE: {line} - not added; a person needs to settle it")
        for line in warnings:
            print(f"WARNING: {line}")
        golden = feedback.load_golden(cfg, extra=[] if a.apply else [p.golden for p in promos])
    # 2. low scores: decided from earlier verdicts where every rule matches, else sent to people
    links: dict = {}
    plan = review.queue(cfg, traces, apply=a.apply, links=links, golden=golden, decided=decided, notes=notes)
    auto = [d for ds in decided.values() for d in ds]
    if reuse:
        print(f"\nDecided {'automatically' if a.apply else 'automatically on --apply'} from earlier human verdicts: {len(auto)}")
        if auto:
            _print_table([{"metric": d.metric, "trace_id": d.trace_id, "score": d.score, "result": d.outcome,
                           "because": d.verdict, "like_trace": d.source.trace_id,
                           "question_match": f"{d.question_match:.0%}", "work_match": f"{d.work_match:.0%}"}
                          for d in auto])
        for line in notes:
            print(f"NOTE: {line}")
        print(f"(golden set: {len(golden or [])} human verdicts)")
    rows = [{"metric": m, "trace_id": c.trace_id, "score": c.score, "item": c.item[:40]}
            for m, cs in plan.items() for c in cs]
    print(f"\nSent to people for review: {len(rows)}")
    _print_table(rows)
    if links:
        print("\nOpen these to review (each trace: Real issue / False alarm / Unsure + a comment):")
        for metric, url in sorted(links.items()):
            print(f"  {metric:<28} {url}")
    if not a.apply:
        print("\nplan only - rerun with --apply to write these decisions and add the rest to the review "
              f"sessions (reviewers: {', '.join(cfg.review.reviewers) or 'none configured'})")


def cmd_golden_list(a):
    from ailens_databricks import feedback
    cfg = _cfg(a.config)
    golden = feedback.load_golden(cfg)
    _print_table([{"metric": g.metric, "verdict": g.verdict, "reviewer": g.reviewer, "date": g.reviewed_at,
                   "judge_score": g.judge_score, "trace_id": g.trace_id, "question": g.question[:50]}
                  for g in sorted(golden, key=lambda g: (g.metric, g.reviewed_at))])
    print(f"\n{len(golden)} human verdicts in the golden set (Databricks: filter Traces by tag {feedback.GOLDEN} = true)")


def cmd_golden_dataset(a):
    from ailens_databricks import golden_dataset
    cfg = _cfg(a.config)
    target, records, created = golden_dataset.sync(cfg, apply=a.apply, name=a.name)
    _print_table([{"question": r.question[:50], "verdicts": ", ".join(f"{m}={v}" for m, v in sorted(r.verdicts.items())),
                   "expected": ",".join(sorted(r.expected)) or "-", "traces": len(set(r.traces))} for r in records])
    if not records:
        print(f"\nno golden questions yet: nothing to write to {target}")
    elif a.apply:
        print(f"\n{len(records)} golden questions {'written to new' if created else 'merged into'} dataset {target} "
              f"(experiment > Datasets)")
    else:
        print(f"\nplan only - {len(records)} golden questions for dataset {target}; rerun with --apply to write them")


def cmd_golden_answers(a):
    from ailens_databricks import backfill, golden_answers
    cfg = _cfg(a.config)
    if not cfg.golden_answers:
        sys.exit("no golden answer key: add 'golden_answers: golden_answers.yaml' to ailens.yaml "
                 "(see examples/prism/golden_answers.yaml)")
    answers = golden_answers.load(cfg.golden_answers)
    print(f"golden answer key: {len(answers)} questions ({cfg.golden_answers.name})")
    if not answers:
        print("the key is empty: add questions with the answers you checked in the data, then run this again")
        return
    traces = backfill.find_traces(cfg, filter_string=a.filter, max_results=a.max, include_spans=True)
    planned, notes = golden_answers.plan(cfg, traces, answers)
    add = [p for p in planned if p.status == "add"]
    changed = [p for p in planned if p.status == "changed"]
    already = [p for p in planned if p.status == "already"]

    def rows(ps):
        return [{"trace_id": p.trace_id, "question": p.question[:45], "answer_key_question": p.answer.question[:45],
                 "question_match": f"{p.question_match:.0%}"} for p in ps]

    print(f"\nExpected answers {'added' if a.apply else 'to add'}: {len(add)}")
    _print_table(rows(add))
    if changed:
        print(f"\nNot changed - the key was edited after this trace got its expected answer: {len(changed)}")
        _print_table(rows(changed))
        print("  (the expected answer on these traces is left as it was; a person decides)")
    print(f"\nAlready have their expected answer: {len(already)}  (of {len(traces)} traces looked at)")
    for n in notes:
        print(f"NOTE {n}")
    if not a.apply:
        print("\nplan only - rerun with --apply to attach these expected answers")
        return
    warnings = golden_answers.apply(planned)
    for w in warnings:
        print(f"WARNING {w}")
    if add:
        from ailens_databricks.config import BUILTIN_JUDGES
        correctness = [m.name for m in cfg.enabled_metrics
                       if m.type == "builtin_judge" and BUILTIN_JUDGES.get(m.params.get("judge")) == "expect"]
        if correctness:
            print(f"\nNext: score them against the key: ailens backfill {a.config} "
                  + " ".join(f"--metric {n}" for n in correctness) + " --yes")


def cmd_review_harvest(a):
    from ailens_databricks import review
    cfg = _cfg(a.config)
    rows = review.collect(cfg)
    rates = review.false_alarm_rates(rows)
    _print_table([{"metric": k, **v} for k, v in sorted(rates.items())])
    odd = review.unrecognised(rows)
    if odd:
        print(f"\nWARNING: {len(odd)} answer(s) are not one of the expected options and are counted as 'other':")
        for r in odd[:10]:
            print(f"  {r.metric}  {r.trace_id}  answer={r.verdict!r}")
    if a.csv:
        import csv
        from dataclasses import asdict
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else ["trace_id"])
            w.writeheader()
            w.writerows(asdict(r) for r in rows)
        print(f"wrote {a.csv}")
    if a.write_uc:
        n = review.write_to_uc(cfg, rows)
        print(f"upserted {n} verdicts into {cfg.databricks.resolved_review_table()}")


def cmd_judge_compare(a):
    from ailens_databricks import backfill, compare, review
    cfg = _cfg(a.config)
    models = [m.strip() for m in (a.models or ",".join(cfg.judge.candidates)).split(",") if m.strip()]
    if cfg.judge.default_model not in models:
        models.insert(0, cfg.judge.default_model)
    if len(models) < 2:
        sys.exit("give at least one other model: --models <uri>,<uri> or judge.candidates in ailens.yaml")
    traces = backfill.find_traces(cfg, filter_string=a.filter, max_results=a.max)
    calls = compare.count_calls(cfg, traces, models, a.metric)
    print(f"{len(traces)} traces, models {models}: {calls} billed judge calls")
    if not a.yes:
        sys.exit("rerun with --yes to make these calls")
    human = {}
    try:
        human = {(v.trace_id, v.metric): v.verdict for v in review.collect(cfg)}
    except Exception:
        pass
    rows = compare.run(cfg, traces, models, metrics=a.metric, human=human, out_csv=a.csv)
    _print_table(compare.summarize(rows, cfg.judge.default_model, cfg.review.threshold))
    print(f"\nper-call detail: {a.csv}")


def cmd_sql(a):
    from importlib.resources import files
    cfg = _cfg(a.config)
    tl = cfg.databricks.trace_location
    text = files("ailens_databricks").joinpath("sql", f"{a.which}.sql").read_text(encoding="utf-8")
    tables = cfg.databricks.trace_tables()
    if tl:
        # Use the names Databricks reports for the experiment when it exists (read-only lookup);
        # without a table_prefix, the prefix is the experiment id.
        try:
            import mlflow
            mlflow.set_tracking_uri(cfg.databricks.tracking_uri)
            exp = mlflow.get_experiment_by_name(cfg.databricks.experiment)
            if exp is not None:
                tables = _trace_table_names(cfg, exp)
        except Exception:
            pass
    subs = {
        "{catalog}": tl.catalog if tl else "<catalog>", "{schema}": tl.schema if tl else "<schema>",
        "{review_table}": cfg.databricks.resolved_review_table() or "<catalog>.<schema>.ailens_reviews",
        "{app}": cfg.app,
    }
    for kind in ("spans", "logs", "annotations", "metrics"):
        subs["{" + kind + "_table}"] = tables.get(kind) or f"<{kind}_table>"
    for k, v in subs.items():
        text = text.replace(k, v)
    print(text)


def code_fingerprint() -> str:
    """Short hash of the installed package's code, so `ailens --version` shows exactly which
    build is running (line endings ignored, so a Windows copy hashes like the original)."""
    import hashlib
    from importlib.resources import files
    root = files("ailens_databricks")
    h = hashlib.sha256()
    names = sorted([p.name for p in root.iterdir() if p.name.endswith(".py")]) + \
        sorted(["sql/" + p.name for p in root.joinpath("sql").iterdir() if p.name.endswith(".sql")])
    for name in names:
        h.update(name.encode())
        h.update(root.joinpath(name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def main(argv: Optional[List[str]] = None) -> None:
    import os
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from ailens_databricks import __version__
    p = argparse.ArgumentParser(prog="ailens", description="AI Lens for Databricks: tracing, evaluation and review")
    p.add_argument("--version", action="version", version=f"ailens-databricks {__version__} (code {code_fingerprint()})")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("config", help="path to the app's ailens.yaml")
        sp.set_defaults(fn=fn)
        return sp

    add("validate", cmd_validate, "check ailens.yaml and list the metrics")
    sp = add("compile", cmd_compile, "generate generated_scorers.py next to ailens.yaml")
    sp.add_argument("--out")
    add("check", cmd_check, "CI: fail if config is invalid or generated scorers are stale")
    add("init-experiment", cmd_init_experiment, "create the experiment (and bind UC trace storage)")

    sp = add("backfill", cmd_backfill, "score existing traces with the generated scorers")
    sp.add_argument("--filter"); sp.add_argument("--max", type=int, default=100)
    sp.add_argument("--metric", action="append"); sp.add_argument("--gate", action="append", metavar="METRIC=MIN")
    sp.add_argument("--yes", action="store_true")
    sp.add_argument("--rescore", action="store_true",
                    help="score again traces these checks already scored (adds a second score)")
    sp.add_argument("--sample", action="store_true",
                    help="run each check only on its sample_rate share of the traces, like monitoring "
                         "(always the same traces, so a daily run never samples a trace twice)")

    sp = add("monitor", cmd_monitor, "plan / apply production monitoring scorers")
    sp.add_argument("--apply", action="store_true"); sp.add_argument("--prune", action="store_true")
    sp = add("monitor-stop", cmd_monitor_stop, "stop every scorer on the experiment")
    sp.add_argument("--yes", action="store_true")

    sp = add("review-queue", cmd_review_queue,
             "apply earlier human verdicts to similar low scores; send the rest to human review")
    sp.add_argument("--filter"); sp.add_argument("--max", type=int, default=500); sp.add_argument("--apply", action="store_true")
    sp.add_argument("--no-reuse", action="store_true", help="send every low score to people (ignore earlier verdicts)")
    add("golden-list", cmd_golden_list, "list the human verdicts in the golden set")
    sp = add("golden-dataset", cmd_golden_dataset,
             "copy the golden set into an evaluation dataset (experiment > Datasets)")
    sp.add_argument("--apply", action="store_true")
    sp.add_argument("--name", help="dataset name (UC table on Databricks); default <catalog>.<schema>.<app>_golden_set")
    sp = add("golden-answers", cmd_golden_answers,
             "attach the golden answer key's expected answers to matching traces")
    sp.add_argument("--filter"); sp.add_argument("--max", type=int, default=200); sp.add_argument("--apply", action="store_true")
    sp = add("review-harvest", cmd_review_harvest, "collect verdicts, report false-alarm rates")
    sp.add_argument("--csv"); sp.add_argument("--write-uc", action="store_true")

    sp = add("judge-compare", cmd_judge_compare, "compare judge models on the same traces")
    sp.add_argument("--models", help="comma-separated judge model URIs")
    sp.add_argument("--filter"); sp.add_argument("--max", type=int, default=20)
    sp.add_argument("--metric", action="append"); sp.add_argument("--csv", default="judge_compare.csv")
    sp.add_argument("--yes", action="store_true")

    sp = add("sql", cmd_sql, "print governance or dashboard SQL for this app")
    sp.add_argument("which", choices=["governance", "dashboard"])

    p.add_argument("--debug", action="store_true", help="show full tracebacks")
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except SystemExit:
        raise
    except Exception as exc:
        if getattr(a, "debug", False):
            raise
        msg = str(exc).split("\n")[0]
        if "credential" in msg.lower() or "authentication" in msg.lower():
            msg += "\n  -> log in first: databricks auth login --profile <name>, and set databricks.profile"
        sys.exit(f"error: {type(exc).__name__}: {msg}")


if __name__ == "__main__":
    main()
