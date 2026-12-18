# Starter: AI Lens for any AI app

Ready-made checks only, so a new app is evaluated on day one without writing rubrics.

1. In the app, record traces: `from ailens_databricks import tracing`, then `tracing.init("ailens.yaml")`
   once at startup and `with tracing.request_span(...)` around each request (see the package README).
2. Copy `ailens.yaml` here into the app, set `app` and the experiment path.
3. `ailens validate ailens.yaml` and `ailens compile ailens.yaml`.
4. Run a few requests, then `ailens backfill ailens.yaml --max 5 --yes` (about 4 judge calls per
   request; PIIDetection is a free rule).
5. Low scores: `ailens review-queue ailens.yaml --apply` sends them to the Review App; earlier
   verdicts on similar questions are applied automatically.
6. Automatic judging starts by itself the first time the app starts (`monitoring.auto_start`);
   stop or start it from Databricks with the AI Lens control notebook (package README).
   Set `AILENS_AUTO_START=false` to decide first.

Add app-specific checks later: `span_prompt_judge` with your own rubric on a named step, or the
code checks (`sql_safety`, `item_completion`, `completion_ratio`, `custom_code`).

Ready-made checks available (`judge:`): Safety, Fluency, PIIDetection, RegexMatch,
ResponseLength (answer only); RelevanceToQuery, Guidelines, Completeness, Summarization (question
and answer); Correctness, Equivalence, ExpectationsGuidelines (need an expected answer on the
trace); RetrievalGroundedness, RetrievalRelevance, RetrievalSufficiency (retriever steps);
ToolCallEfficiency, ToolCallCorrectness (tool steps). Whole-conversation checks
(ConversationCompleteness, UserFrustration, KnowledgeRetention, ...): see the commented example at
the end of `ailens.yaml`.
