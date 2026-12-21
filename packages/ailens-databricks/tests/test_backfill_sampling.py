"""backfill --sample: each check runs on its sample_rate share of the traces, always the same ones.

Plain stand-ins for MLflow's traces and the generated module: only the fields the rule reads.
"""
from types import SimpleNamespace as NS

from ailens_databricks import backfill


def gen(**rates):
    return NS(METRICS={name: {"sample_rate": rate, "version": "v1"} for name, rate in rates.items()})


def scorer(name):
    return NS(name=name)


def traces(n):
    return [NS(info=NS(trace_id=f"tr-{i:05d}", assessments=[])) for i in range(n)]


def test_share_of_traces_is_close_to_the_rate():
    picked = sum(backfill.in_sample(t.info.trace_id, 0.3) for t in traces(10_000))
    assert 2_800 < picked < 3_200


def test_the_same_traces_are_picked_every_run():
    ids = [t.info.trace_id for t in traces(500)]
    assert [backfill.in_sample(i, 0.3) for i in ids] == [backfill.in_sample(i, 0.3) for i in ids]


def test_rate_one_takes_everything_and_zero_nothing():
    ids = [t.info.trace_id for t in traces(200)]
    assert all(backfill.in_sample(i, 1.0) for i in ids)
    assert not any(backfill.in_sample(i, 0.0) for i in ids)


def test_code_checks_run_on_every_trace_and_judges_on_the_same_sampled_ones():
    g = gen(sql_safety=1.0, judge_a=0.3, judge_b=0.3)
    ts = traces(400)
    groups, skipped = backfill.plan_traces(ts, g, [scorer("sql_safety"), scorer("judge_a"), scorer("judge_b")],
                                           sample=True)
    assert skipped == 0
    # A trace gets either both judges or neither: never one judge alone.
    assert set(groups) <= {("sql_safety",), ("sql_safety", "judge_a", "judge_b")}
    judged = groups.get(("sql_safety", "judge_a", "judge_b"), [])
    assert judged and len(judged) + len(groups.get(("sql_safety",), [])) == 400
    assert all(backfill.in_sample(t.info.trace_id, 0.3) for t in judged)


def test_without_sample_every_check_runs_on_every_trace():
    g = gen(sql_safety=1.0, judge_a=0.3)
    groups, _ = backfill.plan_traces(traces(50), g, [scorer("sql_safety"), scorer("judge_a")])
    assert list(groups) == [("sql_safety", "judge_a")]
