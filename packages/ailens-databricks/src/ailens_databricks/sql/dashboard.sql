-- AI Lens dashboard queries for app "{app}" (Databricks SQL / AI/BI dashboard datasets).
-- Judge-score trends live in the MLflow experiment's Quality / Monitoring tabs; these queries
-- cover the human review loop, which MLflow does not chart.

-- 1. False-alarm rate per metric (how often reviewers said the judge was wrong)
SELECT metric,
       COUNT(*)                                                        AS reviewed,
       SUM(CASE WHEN verdict LIKE 'Real issue%'  THEN 1 ELSE 0 END)    AS real_issues,
       SUM(CASE WHEN verdict LIKE 'False alarm%' THEN 1 ELSE 0 END)    AS false_alarms,
       ROUND(SUM(CASE WHEN verdict LIKE 'False alarm%' THEN 1 ELSE 0 END)
             / NULLIF(SUM(CASE WHEN verdict NOT LIKE 'Unsure%' THEN 1 ELSE 0 END), 0), 3) AS false_alarm_rate
FROM {review_table}
WHERE app = '{app}'
GROUP BY metric
ORDER BY false_alarm_rate DESC;

-- 2. Weekly trend - is a prompt change making a judge better or worse?
SELECT date_trunc('week', reviewed_at) AS week, metric, prompt_sha,
       ROUND(AVG(CASE WHEN verdict LIKE 'False alarm%' THEN 1.0 WHEN verdict LIKE 'Real issue%' THEN 0.0 END), 3) AS false_alarm_rate,
       COUNT(*) AS reviewed
FROM {review_table}
WHERE app = '{app}'
GROUP BY ALL
ORDER BY week, metric;

-- 3. By judge model (pair with `ailens judge-compare`)
SELECT judge_model, metric,
       ROUND(AVG(CASE WHEN verdict LIKE 'False alarm%' THEN 1.0 WHEN verdict LIKE 'Real issue%' THEN 0.0 END), 3) AS false_alarm_rate,
       COUNT(*) AS reviewed
FROM {review_table}
WHERE app = '{app}'
GROUP BY ALL;

-- 4. Confirmed real issues to fix in the app (newest first)
SELECT reviewed_at, metric, item, judge_score, judge_rationale, comment, trace_id
FROM {review_table}
WHERE app = '{app}' AND verdict LIKE 'Real issue%'
ORDER BY reviewed_at DESC
LIMIT 200;
