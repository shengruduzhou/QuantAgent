"""What the two cut-day proofs behind control 3 of ALPHA_C37 share: u0_library_cuts.py and u0_published_items.py.

A module of its own because a proof names the code that made it: it stays good for a study as long as those files stay the same.
"""
from __future__ import annotations

import json
import os
import resource
import shutil
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from quantagent.data.manifest import hash_file

DATA = Path("/home/shanhefu/QuantAgent/runtime/data")
CUTS = ("2016-08-31", "2019-04-26", "2021-10-29", "2024-04-30")
REBUILT, PROOF = "cut_days.parquet", "proof.json"
LIMIT = "This shows that the builders do not look ahead. It does not show that the rows of panel r33 were never revised."


def code_files() -> dict[str, str]:
    """sha256 of every file of this repository that is loaded. (Some modules of torch name a file that is none.)"""
    repo = Path(__file__).resolve().parents[1]
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    return {str(f.relative_to(repo)): hash_file(f) for f in sorted(files) if f.is_relative_to(repo) and f.suffix == ".py" and f.is_file()}


def unchanged(inputs: dict, again: Callable[[], dict], code: dict[str, str]) -> dict[str, str]:
    """At the end of a run: the inputs and the code are those of its start. The code now, with what was imported meanwhile."""
    now = code_files()
    if changed := [name for name, sha in code.items() if now.get(name) != sha]:
        raise SystemExit(f"the code changed during the run, nothing was written: {changed}")
    if inputs != again():
        raise SystemExit("an input changed during the run, nothing was written")
    return now


@contextmanager
def aside(folder: Path) -> Iterator[Path]:
    """A new hidden folder beside ``folder`` for what is not finished. It is gone afterwards; one that a killed run left behind goes first."""
    path = folder.with_name(f".{folder.name}.unfinished")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def usage(started: float) -> dict[str, float]:
    peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return {"seconds": round(perf_counter() - started, 1), "peak_gb_of_one_process": round(peak / 1e6, 2)}


def write_json(path: Path, content: object) -> None:
    unfinished = path.with_name(f".{path.name}.unfinished")
    unfinished.write_text(json.dumps(content, ensure_ascii=False, indent=1, default=lambda x: x.item()), encoding="utf-8")
    os.replace(unfinished, path)


def complete(cells: dict[str, int], planned: dict[str, int], days: list[str]) -> bool:
    """Every planned column was compared on every planned cell of the four days."""
    return bool(planned and all(planned.values()) and cells == planned and tuple(days) == CUTS)


def write_proof(folder: Path, identical: bool, cells: dict[str, int], planned: dict[str, int], days: list[str], inputs: dict[str, str], outputs: dict[str, str],
                code: dict[str, str]) -> bool:
    """``proof.json``, the one form in which control 3 of ALPHA_C37 reads a cut-day proof. ``cells``: how many were compared, by column; ``planned``: how
    many there were to compare, counted on the inputs before anything was compared.

    It passes when the comparison is ``complete`` and all cells are identical bit for bit. Ranks are not looked at. ``inputs`` and ``outputs`` are named by
    their path under runtime/data; ``outputs`` are the files by which a study knows what the values were compared with.
    """
    passed = bool(identical and complete(cells, planned, days) and inputs and outputs and code)
    write_json(folder / PROOF, {"passed": passed, "days": list(days), "columns": {name: {"cells": n} for name, n in cells.items()}, "inputs": inputs, "outputs": outputs,
                                "code": code, "values": {"file": REBUILT, "sha256": hash_file(folder / REBUILT)}})
    return passed
