"""LIST_C37: the evening lists that are only shown. Its document names the programs, the model and what nobody may do."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/research/preregistrations/LIST_C37_preregistration.md"


def test_the_programs_are_those_that_the_registration_names() -> None:
    """A changed program is written down with its new sha256 in the log of the document, in the same commit."""
    named = dict(re.findall(r"`([\w./-]+\.(?:py|tsx?|json))` `([0-9a-f]{64})`", DOC.read_text(encoding="utf-8")))  # the last mention counts
    assert len(named) >= 20
    assert {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in named} == named


def test_the_model_is_the_one_that_the_program_accepts() -> None:
    text = DOC.read_text(encoding="utf-8")
    kept = json.loads((ROOT / "configs/hybrid_evening_model.json").read_text(encoding="utf-8"))["sha256 of its manifest.json"]
    assert text.count("**状态：REGISTERED**") == 1 and re.search(r"它的 `manifest\.json` 的 sha256 为 `([0-9a-f]{64})`", text)[1] == kept
    by_the_rule = json.loads((ROOT / "configs/hybrid_evening_model.json").read_text(encoding="utf-8"))["sha256 of the manifest of its year by the rule"]
    assert re.search(r"那份 `manifest\.json` 的 sha256 为 `([0-9a-f]{64})`", text)[1] == by_the_rule


def test_nobody_ever_computes_a_value_of_these_lists() -> None:
    text = DOC.read_text(encoding="utf-8")
    assert "**永不计算价值。**" in text and "ALPHA_F37 登记以后也不补算" in text and "2027-12-31*" in text
