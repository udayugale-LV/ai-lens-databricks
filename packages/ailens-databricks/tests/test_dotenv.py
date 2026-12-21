"""Each AI system keeps its AI Lens settings in a .env next to its ailens.yaml; the `ailens`
commands read it, and anything already set in the environment wins."""
import shutil
import tempfile
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"
KEYS = ["AILENS_TEST_DOTENV_A", "AILENS_TEST_DOTENV_B", "AILENS_TEST_DOTENV_C", "AILENS_TEST_DOTENV_D",
        "AILENS_TEST_DOTENV_E", "AILENS_TEST_DOTENV_F", "AILENS_TEST_DOTENV_G", "MLFLOW_EXPERIMENT_NAME"]


@pytest.fixture()
def app_dir(monkeypatch):
    for k in KEYS + ["AILENS_DOTENV"]:
        monkeypatch.delenv(k, raising=False)
    d = Path(tempfile.mkdtemp(prefix="ailens-dotenv-"))
    text = (FIX / "ailens.yaml").read_text(encoding="utf-8")
    fixed = "experiment: /Shared/ai-lens/prism-test"
    assert fixed in text
    # the experiment from the environment, as in examples/prism/ailens.yaml
    (d / "ailens.yaml").write_text(
        text.replace(fixed, 'experiment: "${MLFLOW_EXPERIMENT_NAME:-/Shared/ai-lens/prism-test}"'), encoding="utf-8")
    shutil.copytree(FIX / "prompts", d / "prompts")
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_parse_dotenv_formats():
    from ailens_databricks.config import _parse_dotenv
    text = "\n".join([
        "# comment", "", "A=plain", "export B=exported", 'C="double quoted # not a comment"',
        "D='single'", "E=value   # trailing comment", "not a line", "1BAD=x", "F=", "G=a=b",
    ])
    assert _parse_dotenv(text) == {"A": "plain", "B": "exported", "C": "double quoted # not a comment",
                                   "D": "single", "E": "value", "F": "", "G": "a=b"}


def test_dotenv_beside_config_fills_settings_but_never_overrides(app_dir, monkeypatch):
    import os
    from ailens_databricks.config import load_config
    (app_dir / ".env").write_text(
        "﻿MLFLOW_EXPERIMENT_NAME=/Users/me/from-dotenv\n"      # BOM, as Windows editors write it
        "AILENS_TEST_DOTENV_A=from-file\nAILENS_TEST_DOTENV_B=from-file\n", encoding="utf-8")
    monkeypatch.setenv("AILENS_TEST_DOTENV_B", "from-terminal")

    cfg = load_config(app_dir / "ailens.yaml")
    assert cfg.databricks.experiment == "/Users/me/from-dotenv"    # ${MLFLOW_EXPERIMENT_NAME:-...}
    assert os.environ["AILENS_TEST_DOTENV_A"] == "from-file"
    assert os.environ["AILENS_TEST_DOTENV_B"] == "from-terminal"   # already set: kept


def test_no_dotenv_file_changes_nothing(app_dir):
    import os
    from ailens_databricks.config import load_config
    before = dict(os.environ)
    load_config(app_dir / "ailens.yaml")
    assert dict(os.environ) == before


def test_dotenv_can_be_switched_off(app_dir, monkeypatch):
    import os
    from ailens_databricks.config import load_config
    (app_dir / ".env").write_text("AILENS_TEST_DOTENV_C=x\n", encoding="utf-8")
    monkeypatch.setenv("AILENS_DOTENV", "off")
    load_config(app_dir / "ailens.yaml")
    assert "AILENS_TEST_DOTENV_C" not in os.environ
