"""A FUND_C33 runner on the synthetic market with a scratch ledger. The children are stand-ins.

They write a NAV and shout a return on both streams; what they shout must never reach the console.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantagent.research import fund_c33 as R
from quantagent.research.trial_ledger import TrialLedger
from tests.research import fund_c33_data as data

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import fund_c33 as runner  # noqa: E402

SECRET = "ann +12.34%"
LISTS: dict[str, dict[str, bytes]] = {}
PLACEBO = "slow_fundamentals_placebo"
CHILD = '''
import os, sys, numpy as np, pandas as pd
names, out, cash, end, noise, crash = sys.argv[1:]
print("{secret}"); print("{secret}", file=sys.stderr); sys.stdout.flush()
which = os.path.basename(names).removeprefix("main_").split("_")[-1][0]
if crash == which: raise RuntimeError("{secret} nav 123456789")
first = pd.read_parquet(names)["trade_date"].min()
days = pd.bdate_range(first + pd.offsets.BDay(1), end)
g = np.random.default_rng(5); market = g.normal(0, .01, len(days)); extra = g.normal(0, float(noise), len(days)) if which == "s" else 0
nav = pd.Series(float(cash) * np.exp(np.cumsum(market + extra)), days, name="nav")
if crash == "dates" and which == "s": nav = nav.drop(days[7])
nav.to_frame().to_parquet(out + "/nav.parquet")
sys.stdout.flush(); os._exit(7 if crash == which + "late" else 0)
'''.replace("{secret}", SECRET)
TEXT = """**状态：{status}**（2026-12-30）
{rules}
## 11. 登记的输入与台账

| 输入 | sha256 |
|---|---|
{inputs}

| 台账 | 登记时 |
|---|---|
| path | {ledger} |
| entries | {entries} |
| last hash | {last} |

## 12. 修订记录

| 提交 | 停在哪里 | 改了什么 | 封存目录未被打开 | math-stat-auditor | code-security-auditor |
|---|---|---|---|---|---|
{fixes}
"""


class Bench:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.out, self.path = tmp_path, tmp_path / "out", tmp_path / "ledger.jsonl"
        self.noise, self.crash, self.dirty, self.placebo = 0.0004, "", "", 3
        self.calls: list[list[str]] = []
        self.script = tmp_path / "child.py"
        self.script.write_text(CHILD)
        self.text = {"status": "REGISTERED", "rules": "".join(f"\n## {n}. rule {n}\n\nas it is\n" for n in range(1, 11)), "fixes": "",
                     "ledger": self.path, "entries": 1}
        monkeypatch.setattr(R, "load_market", lambda root, sample=R.MAIN: data.market())
        monkeypatch.setattr(runner, "MONTHS", 11)
        monkeypatch.setattr(runner, "EARLY_MONTHS", 11)
        monkeypatch.setattr(runner.Runner, "inputs", lambda self: {"panel": self_script})
        self_script = self.script

        def command(work, folder, which):
            order = [r for r in work.ledger.read() if r["metrics"].get("folder") == str(folder)][-1]["metrics"]
            cash = runner.CASH[which]
            self.calls.append([Path(order["names"][which]).name, repr(cash), repr(order["slippage_bps"])])
            return [sys.executable, str(self.script), order["names"][which], str(folder / which), repr(cash), str(data.SAMPLE.read_to),
                    str(self.noise), self.crash]
        monkeypatch.setattr(runner.Runner, "book_command", command)

    @property
    def ledger(self):
        return TrialLedger(self.path)

    @property
    def family(self):
        return PLACEBO if self.placebo is not None else "slow_fundamentals"

    def argv(self, *command):
        mode = ["--placebo", str(self.placebo), "--ledger", str(self.path)] if self.placebo is not None else []
        return [*command, "--out", str(self.out), *mode]

    def __call__(self, *command, expect=0):
        try:
            code = runner.main(self.argv(*command))
        except SystemExit as stop:
            code = stop.code
        assert code == expect

    def work(self, command="gate", **other):
        """A Runner object, as the command would make it."""
        return runner.Runner(SimpleNamespace(**{"out": self.out, "placebo": self.placebo, "command": command, "answers": None, "second_sample": False,
                                                "ledger": self.path if self.placebo is not None else None, "continue_after_fix": None, **other}))

    def ready(self, gates=None, verdict="PASS", b=0.1):
        """Lists, and gate entries as if the gates had been passed with them."""
        work = self.work()
        if not (self.out / "lists").exists():                # built once for all tests that share inputs and mode
            key = runner.config_hash(work.built_from)
            if key not in LISTS:
                self("lists")
                LISTS[key] = {p.name: p.read_bytes() for p in (self.out / "lists").iterdir()}
            (self.out / "lists").mkdir(parents=True, exist_ok=True)
            for name, content in LISTS[key].items():
                (self.out / "lists" / name).write_bytes(content)
        for n in work.gates if gates is None else gates:
            work.log((f"gate{n}", {"b": b} if n == 4 else {}, verdict))
        return self

    def kinds(self, *only):
        found = [(r["trial_id"].split(":")[1].split("#")[0], r["verdict"], r["trials"]) for r in self.ledger.read(self.family)]
        return [k for k in found if not only or k[0] in only]

    def write_text(self, **change):
        """The pre-registration of the real mode, with the hash of the one input."""
        self.text |= change
        last = self.ledger.read()[int(self.text["entries"]) - 1]["record_hash"]
        inputs = self.text.get("inputs", f"| panel | {runner.hash_file(self.script)} |")
        runner.DOC.write_text(TEXT.format(**{"last": last, **self.text, "inputs": inputs}))


@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


@pytest.fixture
def real(bench, tmp_path, monkeypatch):
    """Real mode: a text and a ledger of its own, made-up scores in the place of the characteristics."""
    monkeypatch.delenv("QUANTAGENT_HOME")
    monkeypatch.setattr(runner, "DOC", tmp_path / "text.md")
    monkeypatch.setattr(runner.Runner, "items", lambda self, m, restated=False: R.placebo_items(m, 3 + restated))
    monkeypatch.setattr(runner.Runner, "loss_makers", lambda self: np.zeros(data.market().cap.shape, bool))
    monkeypatch.setattr(runner.Runner, "early_gap", lambda self: "not read")
    run = runner.subprocess.run
    monkeypatch.setattr(runner.subprocess, "run", lambda c, **k: SimpleNamespace(stdout=bench.dirty) if c[:2] == ["git", "status"] else run(c, **k))
    bench.ledger.record_trial("nonlinear_fusion", "older", "x", "x", "x", {})                   # what other tests left behind
    bench.placebo = None
    bench.write_text()
    return bench


__all__ = ["Bench", "PLACEBO", "SECRET", "bench", "real", "runner"]
