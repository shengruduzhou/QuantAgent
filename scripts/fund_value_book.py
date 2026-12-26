"""One book of FUND_F33 through the canonical evaluator, in a process of its own that imports nothing else.

``scripts/fund_forward_value.py`` starts it, after its own checks, and refuses on whatever is found in ``error.json``.
Not a command: what the evaluator prints would be the value of the book, so nothing it prints leaves this process.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import signal
import sys
import traceback
from importlib.metadata import version
from pathlib import Path

import baseline_protocol
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
VARIANT, SLIPPAGE_BPS = "C_flags_eligible_delay1", 8.0
PR_SET_PDEATHSIG = 1                           # <linux/prctl.h>
MEMORY_GB = 30                                 # the benchmark book of ten years stays below


def blotted(text: str) -> str:
    """A message without its figures; stocks and days stay, because somebody has to repair them."""
    keep = r"\d{6}\.(SH|SZ|BJ)|\d{4}-\d{2}-\d{2}"
    return re.sub(rf"{keep}|[\w.,+\-%]*\d[\w.,+\-%]*", lambda m: m[0] if re.fullmatch(keep, m[0]) else "#", text)


def own_files(loaded, repo: Path, prefix: Path) -> list[str]:
    """Files of this repository among the loaded ones. The libraries are named by version, also where their folder lies inside the repository."""
    paths = {Path(f).resolve() for f in loaded if f}
    ours = {p for p in paths if not p.is_relative_to(prefix.resolve()) and not {"site-packages", "dist-packages"} & set(p.parts)}
    if [p for p in ours if "/quantagent/" in str(p) and not p.is_relative_to(repo)]:
        raise RuntimeError("modules from another checkout are loaded")
    return sorted(str(p.relative_to(repo)) for p in ours if p.is_relative_to(repo) and p.suffix == ".py")


def fingerprint() -> dict:
    """Every file of this repository that is loaded, and the libraries. Written after the simulation, when all are."""
    names = own_files([getattr(m, "__file__", None) for m in list(sys.modules.values())], REPO, Path(sys.prefix))
    return {"code": {n: hashlib.sha256((REPO / n).read_bytes()).hexdigest() for n in names},
            "versions": {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "pandas", "scipy", "pyarrow")}}}


def tied_to(parent: int) -> None:
    """The kernel ends this process when ``parent`` ends, however that ends."""
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL):
        raise OSError(ctypes.get_errno(), "prctl")
    if os.getppid() != parent:                 # it was gone before the kernel was asked
        os._exit(4)


def one_book(folder: str, which: str, cash: str, start: str, end: str, parent: str, reason: str = "") -> None:
    """One list through the canonical evaluator, variant C. What it prints, and its errors, reach nobody unblotted."""
    tied_to(int(parent))
    out = Path(folder).resolve() / which
    silence = os.open(os.devnull, os.O_WRONLY)
    for stream in (1, 2):
        os.dup2(silence, stream)
    os.environ["QUANTAGENT_HOME"] = str(out / "home")
    os.chdir(out)
    resource.setrlimit(resource.RLIMIT_DATA, (MEMORY_GB << 30, MEMORY_GB << 30))
    try:
        kept: dict = {}
        said = baseline_protocol.evaluate(
            str(out / "signals.parquet"), top_k=None, start=start, end=end, slippage_bps=SLIPPAGE_BPS, variants=[VARIANT],
            panel_path=str(out.parent / "panel/execution_panel.parquet"), initial_cash=float(cash), keep_results=kept, allow_quarantined=reason or None)
        if said["universe_restrictions"]["predictions_without_execution_row"]:
            raise ValueError("a listed name has no row on its signal day")
        done = kept[VARIANT]
        actions = done.corporate_action_audit
        done.trades.to_parquet(out / "trades.parquet")
        (actions if actions is not None else pd.DataFrame()).to_parquet(out / "actions.parquet")
        done.nav.rename("nav").to_frame().to_parquet(out / "nav.parquet")
        (out / "about.json").write_text(json.dumps({"trust_class": said.get("trust_class"), "quarantine_override": said.get("quarantine_override"),
                                       "amount_estimated_rows": said["universe_restrictions"].get("amount_estimated_rows"),
                                       "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, **fingerprint()}, default=str))
        code = 0
    except BaseException as error:  # noqa: BLE001 - said without figures; the parent refuses
        missing = [f"{e['symbol']} {e['execution_date']} {e['reason']}" for e in getattr(error, "execution_errors", ())]
        place = traceback.extract_tb(error.__traceback__)[-1]
        (out / "error.json").write_text(json.dumps({"problems": missing or [f"{type(error).__name__} in {Path(place.filename).name}:{place.name}: {blotted(str(error))}"]}, default=str))
        code = 3
    shutil.rmtree(out / "home", ignore_errors=True)
    os._exit(code)
