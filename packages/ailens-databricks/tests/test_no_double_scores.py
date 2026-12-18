"""When a trace (or a whole conversation) counts as already scored by a check.

Plain stand-ins for MLflow's trace and assessment objects: only the fields the rule reads.
The end-to-end version (real traces, real backfill) is in examples/shopease.
"""
from types import SimpleNamespace as NS

from ailens_databricks import backfill

V1, V2 = "aaaaaaaaaaaa", "bbbbbbbbbbbb"


def score(name="ids_grounded", *, version=V1, turns=None, metric_type="custom_code", human=False,
          error=None, valid=True, feedback=True):
    meta = {}
    if metric_type:
        meta["metric_type"] = metric_type
    if version:
        meta[backfill.VERSION_KEY] = version
    if turns is not None:
        meta[backfill.TURNS_KEY] = str(turns)
    return NS(name=name, metadata=meta, error=error, valid=valid,
              feedback=NS(value=1.0) if feedback else None,
              source=NS(source_type="HUMAN" if human else "LLM_JUDGE"))


def trace(*assessments):
    return NS(info=NS(assessments=list(assessments)))


def test_same_version_counts_as_done():
    assert backfill.already_scored(trace(score()), "ids_grounded", V1)


def test_a_changed_check_scores_again():
    assert not backfill.already_scored(trace(score(version=V1)), "ids_grounded", V2)


def test_scores_from_before_versions_count_as_done():
    assert backfill.already_scored(trace(score(version=None)), "ids_grounded", V2)


def test_other_checks_people_failures_and_expectations_do_not_count():
    t = trace(score(name="answer_safety"),                  # another check
              score(human=True),                             # a person's label
              score(error="judge timed out"),                # a failed run
              score(valid=False),                            # replaced by a newer score
              score(feedback=False),                         # an expectation, not a score
              score(version=None, metric_type=None))         # not made by AI Lens
    assert not backfill.already_scored(t, "ids_grounded", V1)


def test_a_conversation_that_grew_is_scored_again():
    t = trace(score("user_frustration", turns=2, metric_type="builtin_session_judge"))
    assert backfill.already_scored(t, "user_frustration", V1, turns=2)
    assert not backfill.already_scored(t, "user_frustration", V1, turns=3)


def test_one_good_score_is_enough_among_old_ones():
    t = trace(score(version=V1), score(version=V2))
    assert backfill.already_scored(t, "ids_grounded", V2)
