"""AI Lens for Databricks.

Production telemetry, custom evaluations and human review for LLM / agent applications on
MLflow 3 + Unity Catalog. App-agnostic: each application describes its metrics in an
`ailens.yaml` file; this package turns that into tracing, self-contained MLflow scorers,
production monitoring, a human review queue and governed review tables.
"""

__version__ = "0.1.13"

from ailens_databricks.config import AilensConfig, MetricSpec, load_config  # noqa: F401
