"""`ailens --version` shows the package version and a fingerprint of the installed code, so an
update can be checked at a glance (an update once silently reinstalled an older build)."""
import re

import pytest


def test_version_shows_fingerprint(capsys):
    from ailens_databricks import __version__
    from ailens_databricks.cli import code_fingerprint, main
    with pytest.raises(SystemExit):
        main(["--version"])
    out = capsys.readouterr().out.strip()
    assert out == f"ailens-databricks {__version__} (code {code_fingerprint()})"
    assert re.fullmatch(r"[0-9a-f]{10}", code_fingerprint())
