"""scripts/hybrid_tonight.py with the called programs themselves, whose vendors alone are stand-ins: what they end with, and where they read and write."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from hybrid_tonight_world import LIST_DAY, tonight, world  # noqa: F401

#: The two exchanges answer as vendor.json says, one answer for each question.
EXCHANGES = r'''
import pandas as pd
def _answers(exchange, rows):
    def ask(symbol):
        path = WORLD / "vendor.json"
        said = json.loads(path.read_text())
        answer = said[exchange].pop(0) if said[exchange] else "rows"
        said["asked"].append(exchange)
        path.write_text(json.dumps(said))
        below = requests.packages.urllib3.exceptions
        if answer == "cut":
            raise requests.exceptions.ConnectionError(below.ProtocolError("Connection aborted.", ConnectionResetError(104, "reset")))
        if answer == "closed":
            raise requests.exceptions.ConnectionError(below.MaxRetryError(None, "/", "refused"))
        if answer == "words":
            raise ValueError("Excel file format cannot be determined, you must specify an engine manually.")
        return pd.DataFrame(rows)
    return ask
sys.modules["akshare"] = types.SimpleNamespace(stock_info_sh_delist=_answers("sh", {"公司代码": ["600001"], "暂停上市日期": "2020-01-02"}), stock_info_sz_delist=_answers("sz", {"证券代码": ["000003"], "终止上市日期": "2020-01-02"}))
_now = lambda: china_hour().astimezone(_dt.timezone.utc).isoformat()
OUT = WORLD / "data/u0/pit"
'''


def asked(world) -> int:
    return json.loads((world.work / f"counts/{LIST_DAY}.json").read_text())["www.szse.cn"]


@pytest.mark.parametrize("sh, sz, hours, real, counted", [
    ([], [], ["16:31"], 1, 1),
    ([], ["cut", "cut", "cut"], ["16:31", "17:01"], 4, 4),
    ([], ["words"], ["16:31", "07:30"], 2, 2),
    (["closed"], [], ["16:31", "17:01"], 1, 2),                     # a program that stops at the first exchange has not asked the second one; that is counted all the same
    (["cut", "cut", "cut"], [], ["16:31", "17:01"], 1, 2)])
@pytest.mark.parametrize("stored", [False, True])
def test_what_the_register_program_itself_makes_of_an_exchange_that_gives_nothing(world, sh, sz, hours, real, counted, stored):
    """One that is stored already makes the difference whether it can say half of it. However it ends, the evening goes on, and no question is missing from the count."""
    world.real("u0_pit_intervals", EXCHANGES)
    world.write(world.at / "vendor.json", {"sh": [], "sz": [], "asked": []})
    world.write(world.work / "times.json", {step: {"2026-12-31": 60} for step in ("day", "inputs", "ask", "list", "again")})
    world.plan(minutes=[{"minutes": 0}], capture=[{"minutes": 1}])
    if stored:
        world.clock("2027-01-06T18:00:00+08:00")
        subprocess.run([sys.executable, str(world.at / "checkout/scripts/u0_pit_intervals.py"), "delistings", "--allow-network"], check=True, capture_output=True)
        world.clock("2027-01-07T16:30:00+08:00")
    world.write(world.at / "vendor.json", {"sh": sh, "sz": sz, "asked": []})
    assert world.run() == 0 and world.status["state"] == "listed"
    log = (world.work / f"{LIST_DAY}/logs/register.log").read_text()
    assert [line[14:19] for line in log.splitlines() if line.startswith("== ")] == hours
    questions = json.loads((world.at / "vendor.json").read_text())["asked"].count("sz")
    assert real <= questions <= counted == asked(world)
