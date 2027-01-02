"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: files of its own that are broken, a calendar that cannot be read, and everything else that it does not know. The closing capture comes first all the same."""
from __future__ import annotations

import json
import os

import pytest

from hybrid_tonight_world import english, LIST_DAY, QUIET, tonight, world  # noqa: F401

COUNTS, REFUSED, TIMES, RUNNING, STEP = f"counts/{LIST_DAY}.json", "refused.json", "times.json", "running/day_1.json", f"{LIST_DAY}/steps/ask_1.json"


def broken(world, name: str, text: str) -> None:
    (world.work / name).parent.mkdir(parents=True, exist_ok=True)
    (world.work / name).write_text(text, encoding="utf-8")


@pytest.mark.parametrize("text", ["", "{half", "[]", '{"a": {"b": "c"}}', "\0" * 64])
@pytest.mark.parametrize("name", [RUNNING, TIMES, STEP])
def test_a_broken_file_of_its_own_stops_nothing(world, name, text):
    """As a power cut may leave one. What it said is done or measured again."""
    if name == STEP and not text:
        world.run()                                        # also of an evening that is done: the ledger says the rest
        (world.at / "calls.jsonl").unlink()
    broken(world, name, text)
    seen = world.watch()
    code = world.run()
    assert code == 0 and world.status["state"] == "listed" and world.steps == ([] if name == STEP and not text else QUIET)
    if name != STEP or text:
        assert f"The file {name} of this command was broken and has been moved to aside" in english(world.status)
        assert [path.name.split("_", 1)[1] for path in (world.work / "aside").iterdir()] == [name.rsplit("/", 1)[-1]]
    if name == RUNNING:
        assert all("whether a program of an earlier start still lives can no longer be looked up" in english(one) for one in seen)


@pytest.mark.parametrize("text", ["", "{half", '{"www.szse.cn": {"step": "register"}}', "null"])
def test_nobody_knows_who_has_refused(world, text):
    """Then everybody has, until the morning; but the closing prices are taken."""
    broken(world, REFUSED, text)
    world.write(world.work / TIMES, {step: {"2026-12-31": much} for step, much in {"day": 900, "inputs": 1700, "ask": 60, "list": 300, "again": 300, "minutes": 3600}.items()})
    world.plan(minutes=[{"minutes": 5}])
    seen = world.watch()
    world.run()
    assert world.calls[0]["at"].startswith("2027-01-07T16:30") and {at for step in set(world.steps) - {"capture"} for at in world.at_hour(step)} and all(one["at"] >= "2027-01-08T07:30" for one in world.calls[1:])
    assert any("Nobody knows which sites have refused this computer, so none is asked before 07:30 on 01-08." in english(one) for one in seen)
    before = len(world.calls)
    world.run()
    assert [one for one in world.calls[before:] if one["at"] < "2027-01-08T07:30"] == []


@pytest.mark.parametrize("text", ["", "{half", '{"www.szse.cn": "three"}'])
def test_nobody_knows_how_often_somebody_was_asked(world, text):
    """Then as often as it may be; but the closing prices are taken."""
    broken(world, COUNTS, text)
    for _ in range(2):
        assert world.run() == 4 and world.steps == ["capture"] and "Nobody knows how often www.szse.cn was asked tonight, so it is not asked again." in english(world.status)


def test_an_empty_file_of_every_kind_at_once(world):
    for name in (COUNTS, REFUSED, TIMES, RUNNING):
        broken(world, name, "")
    world.run()
    assert world.steps[0] == "capture" and world.calls[0]["at"].startswith("2027-01-07T16:30") and len(list((world.work / "aside").iterdir())) >= 3


def test_a_file_is_on_the_disk_before_it_gets_its_name(tmp_path, monkeypatch):
    done, sync, replace = [], os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda handle: (done.append(f"sync {os.path.basename(os.readlink(f'/proc/self/fd/{handle}'))}"), sync(handle)))
    monkeypatch.setattr(os, "replace", lambda a, b: (done.append("name"), replace(a, b)))
    tonight.put(tmp_path / "some/refused.json", json.dumps({}))
    assert done == ["sync .refused.json.tmp", "name", "sync some"]
