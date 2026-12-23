"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True, scope="module")
def _fresh_tracing():
    """`tracing.init` sets up once per process (an app starts tracing once). Each test module has
    its own temporary MLflow store, so start every module untraced: otherwise its traces would
    go to the store and experiment of whichever module ran first."""
    from ailens_databricks import tracing
    tracing._ready = False
    tracing._config = None
    yield
    tracing._ready = False
    tracing._config = None
