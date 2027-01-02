"""The one door to cninfo (巨潮资讯网): one pace, one count a day, one answer to a refusal, for every process here.

From 2026-12-30 cninfo refused this machine (HTTP 555), most likely because of 120,000 questions and 38,000 documents
in two days. Each program had paced itself alone; two at once doubled the pace, and nobody counted. Now each request
goes through ``ask``:

* pace: at least ``SECONDS`` between two requests, whichever processes send them;
* the morning chain (``CNINFO_CALLER=morning``, set by scripts/u0_st_register_refresh.sh) has a count of its own, and
  while it is asking the others wait;
* a 403, 429 or 555 closes the door for everybody until the day (Tokyo) is over. The next day's first request finds
  out whether that is over; until it has an answer nobody else asks;
* a refusal also leaves ``fundamentals/_raw/HOST_REFUSED.json``. While that file is there the door stays closed for
  everything but the morning chain, whatever the day: a person looks at it and removes it.

    python -m quantagent.data.ashare.cninfo_door status | open
    python -m quantagent.data.ashare.cninfo_door close --reason "HTTP 555 since 2026-12-30"
    python -m quantagent.data.ashare.cninfo_door allow --requests 9000 --reason "the annual reports of April"

``allow`` raises today's limit for the others and writes the reason down; it does not open the door after a refusal.
The state is ``cninfo_door.json`` beside that folder, changed only under a file lock that ends with its process.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator

import requests

from quantagent.config.paths import DEFAULT_DATA_ROOT_ENV, DEFAULT_QUANT_HOME_ENV, quant_paths
from quantagent.data.ashare.fetch_window import JST, HostRefused, record_refusal, refusal

HOSTS = ("www.cninfo.com.cn", "static.cninfo.com.cn")
REFUSALS = (403, 429, 555)
SECONDS = 1.0
#: Requests a day. The morning chain sends some 260 to 280, at most some 400 when it has to begin again five times. The
#: month-end list needs up to 2,363 in an ordinary month; only April, August, October and the ``renew`` of
#: scripts/u0_quality_features.py need more (docs/DATA.md).
LIMITS = {"morning": 1000, "other": 2500}
MORNING_GOES_FIRST = 30.0        # the others wait until it has asked nothing for so many seconds
ANSWER_WITHIN = 300.0            # a request that asks whether a refusal is over and never comes back is forgotten then
CALLER = "CNINFO_CALLER"
#: one state for the whole machine: worktrees have a data root of their own
MACHINE = Path("/home/shanhefu/QuantAgent/runtime/data")


class Refused(HostRefused):
    """cninfo answered that it does not serve this machine."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class NotNow(Exception):
    """Nothing was asked. ``refused``: because of a refusal, not because of the day's limit."""

    def __init__(self, reason: str, *, refused: bool) -> None:
        super().__init__(reason)
        self.refused = refused


class Redirected(requests.HTTPError):
    """cninfo answered with another address. That is told and not followed: a further request would not be counted."""


def folder() -> Path:
    named = os.environ.get(DEFAULT_QUANT_HOME_ENV) or os.environ.get(DEFAULT_DATA_ROOT_ENV)
    return (quant_paths().data_root if named or not MACHINE.exists() else MACHINE) / "u0"


def marker() -> Path:
    return folder() / "fundamentals/_raw/HOST_REFUSED.json"


UNREADABLE = "the marker cannot be read and still keeps the door closed"


def _marked() -> dict[str, Any] | None:
    """What the marker says; None only when there is no file. An empty or broken one closes the door like any other."""
    try:
        said = refusal(marker())
    except ValueError:
        said = None
    return said if isinstance(said, dict) else {"at": None, "reason": UNREADABLE} if marker().exists() else None


def caller() -> str:
    return "morning" if os.environ.get(CALLER) == "morning" else "other"


def _when(moment: float) -> str:
    return datetime.fromtimestamp(moment, JST).isoformat(timespec="seconds")


@contextmanager
def _state() -> Iterator[dict[str, Any]]:
    """The state, for this process alone; written back whole if it was changed."""
    path = folder() / "cninfo_door.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = path.read_text() if path.exists() else None
        try:
            state = json.loads(text or "")
            if not isinstance(state, dict):
                raise ValueError("not a state")
        except ValueError:                       # never written, deleted, or half written in a power cut (kept aside)
            if text is not None:
                path.replace(path.with_suffix(f".unreadable-{time.time():.0f}"))
            state = {"begun_anew": _when(time.time())}
            print(f"cninfo_door: {path} {'could not be read' if text is not None else 'was not there'} and begins anew: what was counted today "
                  "and a refusal of today, if there was one, are not known", file=sys.stderr, flush=True)
        for name, empty in (("last", 0.0), ("morning", 0.0), ("refused", None), ("days", {})):
            state.setdefault(name, empty)
        yield state
        if (now := json.dumps(state, ensure_ascii=False, indent=1)) != text:
            part = path.with_suffix(".part")
            part.write_text(now)
            os.replace(part, path)


def _limit(state: dict, who: str, now: float) -> int:
    counted = state["days"].get(_when(now)[:10], {})
    return max(LIMITS[who], counted.get("allowed", {}).get("requests", 0) if who == "other" else 0)


def _today(state: dict, now: float) -> dict[str, Any]:
    return state["days"].setdefault(_when(now)[:10], {"morning": 0, "other": 0})


def _closed(state: dict, who: str, now: float) -> NotNow | None:
    day, tomorrow = _when(now)[:10], _when(now + timedelta(days=1).total_seconds())[:10]
    if held := state["refused"]:
        said = f"cninfo refused this machine at {held['at']}, HTTPError: {held['status']}"
        if held["at"][:10] >= day:               # a later day: the clock was set back since
            return NotNow(f"{said}; nobody asks again before {tomorrow}", refused=True)
        if 0 <= now - held.get("asking", 0) < ANSWER_WITHIN:
            return NotNow(f"a request of less than {ANSWER_WITHIN / 60:.0f} minutes ago is finding out whether the refusal of {held['at']} "
                          "is over; ask again after that", refused=False)
    if who == "other" and (known := _marked()):
        return NotNow(f"cninfo refused this machine at {known.get('at') or 'an unknown time'} ({known.get('reason')}); only the morning chain asks it until "
                      f"{marker()} has been looked at and removed by hand: python -m quantagent.data.ashare.cninfo_door open", refused=True)
    counted = state["days"].get(day, {"morning": 0, "other": 0})
    limit = _limit(state, who, now)
    if counted[who] >= limit:
        return NotNow(f"today's {limit} requests to cninfo are used up; it may go on on {tomorrow}" + (
            ", or today after: python -m quantagent.data.ashare.cninfo_door allow --requests <number> --reason <why>" if who == "other" else ""),
            refused=False)
    return None


def _take_turn(who: str) -> bool:
    """Wait for the turn and count it. True when this request finds out whether a refusal is over."""
    while True:
        with _state() as state:
            now = time.time()
            for name in ("last", "morning"):     # the clock was set back: as if it had been now, and not for ever
                state[name] = min(state[name], now)
            if state["refused"]:
                state["refused"]["at"] = min(state["refused"]["at"], _when(now))
            closed = _closed(state, who, now)
            wait = state["last"] + SECONDS - now
            if who == "other" and state["morning"]:
                wait = max(wait, state["morning"] + MORNING_GOES_FIRST - now)
            if not closed and wait <= 0:
                state["last"] = now
                if who == "morning":
                    state["morning"] = now
                _today(state, now)[who] += 1
                if state["refused"]:
                    state["refused"]["asking"] = now
                return bool(state["refused"])
        if closed:
            raise closed
        time.sleep(wait)


def _told(status: int | None, finding_out: bool) -> None:
    if status not in REFUSALS and not finding_out:
        return
    with _state() as state:
        now, held = time.time(), state["refused"]
        if status in REFUSALS:
            by = f"{Path(sys.argv[0]).name} ({caller()})"
            state["refused"] = {"since": held["since"] if held else _when(now), "at": _when(now), "status": status, "by": by}
            if not marker().exists():
                marker().parent.mkdir(parents=True, exist_ok=True)
                record_refusal(marker(), f"HTTP {status}, {by}")
        elif held and status == 200:
            state["refused"] = None
        elif held:                               # no answer, or one that is not what was asked for: still not known
            held.pop("asking", None)


def ask(send: Callable[..., Any], *args: Any, **how: Any) -> Any:
    """``send(*args, **how)``, one request to cninfo, when its turn has come.

    ``send`` may not follow redirects (``allow_redirects=False``): only this one request is counted and paced.
    Returns what ``send`` returns (anything with a ``status_code``). Raises ``Refused`` when that is a refusal: it is
    not to be asked again. Raises ``NotNow`` without having asked.
    """
    finding_out, status = _take_turn(caller()), None
    try:
        answer = send(*args, **how)
        status = answer.status_code
    finally:
        try:
            _told(status, finding_out)
        except OSError as error:                 # a full disk: the answer counts for this program all the same
            print(f"cninfo_door: the answer {status} could not be written down: {error}", file=sys.stderr, flush=True)
    if status in REFUSALS:
        raise Refused(status)
    return answer


def served(answer: Any) -> Any:
    """The answer when it is what was asked for; HTTPError otherwise. ``raise_for_status`` lets a redirect pass."""
    answer.raise_for_status()
    if 300 <= answer.status_code < 400:
        raise Redirected(f"HTTP {answer.status_code} to {answer.headers.get('Location')}, not followed", response=answer)
    return answer


def why_not() -> str | None:
    """Why a request of this program would not be sent now; None when it would. Asks nothing."""
    with _state() as state:
        closed = _closed(state, caller(), time.time())
    return str(closed) if closed else None


def too_few_for(number: int, purpose: str) -> str | None:
    """What a job says that has to be finished within one day when the day's rest is less than ``number`` requests."""
    with _state() as state:
        now, who = time.time(), caller()
        sent, limit = state["days"].get(_when(now)[:10], {}).get(who, 0), _limit(state, who, now)
    if limit - sent >= number:
        return None
    return (f"this needs up to {number} requests to cninfo today and only {max(0, limit - sent)} of {limit} are left; nothing was asked. First: "
            f"python -m quantagent.data.ashare.cninfo_door allow --requests {sent + number} --reason \"{purpose}\"")


def allow(number: int, reason: str) -> None:
    if not reason.strip():
        raise SystemExit("a larger number needs a reason")
    with _state() as state:
        now = time.time()
        _today(state, now).setdefault("allowed", {}).update(requests=number)
        _today(state, now)["allowed"].setdefault("reasons", []).append(f"{_when(now)} {number}: {reason.strip()}")


def close(reason: str) -> None:
    """Leave the marker by hand: only the morning chain asks until somebody runs ``open``."""
    if not reason.strip():
        raise SystemExit("closing needs a reason")
    if (known := _marked()) and known.get("reason") != UNREADABLE:
        print("it was closed already; the older marker stays", file=sys.stderr)
        return
    marker().parent.mkdir(parents=True, exist_ok=True)
    record_refusal(marker(), reason.strip())


def reopen() -> None:
    """Remove the marker; it is printed, and nothing is asked. A refusal of today stays in the state until tomorrow."""
    print(f"marker removed: {_marked()}" if marker().exists() else "there was no marker", file=sys.stderr)
    marker().unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="the marker, the state, today's counts and who may ask; asks nothing")
    sub.add_parser("close", help="by hand: only the morning chain may ask").add_argument("--reason", required=True)
    sub.add_parser("open", help="a person has looked: remove the marker; asks nothing")
    more = sub.add_parser("allow")
    more.add_argument("--requests", type=int, required=True, help="how many the others may send today in all")
    more.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if args.command == "allow":
        allow(args.requests, args.reason)
    elif args.command == "close":
        close(args.reason)
    elif args.command == "open":
        reopen()
    with _state() as state:
        now = time.time()
        print(json.dumps({"state": str(folder() / "cninfo_door.json"), "begun_anew": state.get("begun_anew"), "refused": state["refused"],
                          "marker": {"path": str(marker()), "says": _marked()}, "today": state["days"].get(_when(now)[:10]),
                          "limits": {who: _limit(state, who, now) for who in LIMITS},
                          "may_ask": {who: str(_closed(state, who, now) or "yes") for who in LIMITS}},
                         ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
