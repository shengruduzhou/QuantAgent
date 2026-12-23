"""Governed QuantAgent CLI entry point.

Every command here is on the JobRunner allowlist, produces an input for one that
is, or is an operator command documented in AGENTS.md. Only the reproduction-only
do-T overlay requires ``QUANTAGENT_ENABLE_LEGACY_CLI``.
"""

from __future__ import annotations

import os

from quantagent.cli._utils import app

# Stable/governed command surfaces.
from quantagent.cli import fusion  # noqa: F401,E402
from quantagent.cli import fuyao  # noqa: F401,E402
from quantagent.cli import governance  # noqa: F401,E402
from quantagent.cli import nonlinear  # noqa: F401,E402
from quantagent.cli import paper  # noqa: F401,E402
from quantagent.cli import v7_data  # noqa: F401,E402
from quantagent.cli import v7_evidence  # noqa: F401,E402
from quantagent.cli import v7_readiness  # noqa: F401,E402
from quantagent.cli import v7_sector  # noqa: F401,E402
from quantagent.cli import v7_storage  # noqa: F401,E402
from quantagent.cli import v7_train  # noqa: F401,E402
from quantagent.cli import v8  # noqa: F401,E402
from quantagent.cli import v8_deep  # noqa: F401,E402


def _legacy_enabled() -> bool:
    return os.getenv("QUANTAGENT_ENABLE_LEGACY_CLI", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


LEGACY_CLI_ENABLED = _legacy_enabled()
if LEGACY_CLI_ENABLED:
    from quantagent.cli import v8_intraday  # noqa: F401,E402


__all__ = ["LEGACY_CLI_ENABLED", "app"]


if __name__ == "__main__":  # pragma: no cover
    app()
