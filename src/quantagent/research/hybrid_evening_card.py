"""Opening the graphics card when the memory is full of file cache.

The card's driver needs memory in contiguous pieces when a program opens the card. After a step that has read many GB there may be none of 2 or 4 MB left (kernel log of 2027-01-02:
NV_ERR_NO_MEMORY, three times out of three); then the card cannot be opened, although nothing is wrong with it. Taking memory and giving it back in one go makes the file cache give way.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import numpy as np
import torch

from quantagent.research.hybrid_evening_tables import Incomplete

BUDDYINFO, MEMINFO = Path("/proc/buddyinfo"), Path("/proc/meminfo")
#: free blocks of 4 MB that are enough; the most that is taken in one go, and what is always left to the others, in bytes
ENOUGH, MOST, LEFT = 256, 24 * 10**9, 12 * 10**9
#: how often the card is asked for its name, and within how many seconds
TRIES, WITHIN, PAUSE = 5, 120.0, 3.0


class NoCard(Incomplete):
    """The card could not be opened just now: a later try may find it. ``pair`` is what is told of it."""

    def __init__(self, what: str):
        self.pair = {"zh": f"显卡现在打不开，没有用它计算，过一会儿可以再试。程序的原话：{what}", "en": f"The card could not be opened just now and nothing was computed on it; it may be tried again in a while. In the program's words: {what}"}
        super().__init__(f"the card could not be opened: {what}")


class NoVersions(Incomplete):
    """The machine does not say with which libraries it computes: without them nobody can say whether the same inputs give the same bits."""

    def __init__(self, what: str):
        self.pair = {"zh": f"问不到库的版本，当晚不打分，过一会儿可以再试。程序的原话：{what}", "en": f"The versions of the libraries could not be read, and without them nothing is scored; it may be tried again in a while. In the program's words: {what}"}
        super().__init__(f"the versions of the libraries could not be read: {what}")


class Stopped(Incomplete):
    """The card was open, and its driver or a library of it reported an error while it computed."""

    def __init__(self, what: str):
        self.pair = {"zh": f"显卡在计算中报错，这一次什么也没有留下，过一会儿可以再试。程序的原话：{what}", "en": f"The card reported an error while it computed; nothing of this run was kept, and it may be tried again in a while. In the program's words: {what}"}
        super().__init__(f"the card stopped while it computed, nothing was kept: {what}")


class InUse(Incomplete):
    """The card is open and has too little memory left: another program holds it. What is computed on the card comes before anything is written."""

    def __init__(self, what: str):
        self.pair = {"zh": "显卡正被另一个程序占用，剩下的显存不够；这一次什么也没有留下，过一会儿可以再试。", "en": "The card is in use by another program and has too little memory left; nothing of this run was kept, and it may be tried again in a while."}
        super().__init__(f"the card is in use by another program, nothing was kept: {what}")


def blocks() -> int | None:
    """Free blocks of 4 MB in the zone Normal; None where the system does not say."""
    try:
        return sum(int(line.split()[-1]) for line in BUDDYINFO.read_text().splitlines() if "Normal" in line)
    except OSError:
        return None


def available() -> int:
    return next(int(line.split()[1]) * 1024 for line in MEMINFO.read_text().splitlines() if line.startswith("MemAvailable"))


def room(always: bool = False) -> None:
    """Take and give back memory when fewer than ``ENOUGH`` blocks are free, or ``always``: after a try that failed."""
    was = blocks()
    if was is None or (was >= ENOUGH and not always) or (size := min(MOST, available() - LEFT)) <= 0:
        return
    started = time.monotonic()
    try:
        held = np.ones(size // 8)                # written to, else nothing is taken
        del held
    except MemoryError:                          # the card is asked all the same
        pass
    print(f"room for the card: {was} free blocks of 4 MB, {blocks()} after {size / 1e9:.0f} GB were taken and given back in {time.monotonic() - started:.0f} s", flush=True)


def named(device: str, ask: Callable[[str], dict]) -> dict:
    """``ask`` tells on what something is computed, by its versions, and asks the card in a process of its own; without the card's name it is asked again."""
    def answer() -> dict:
        try:
            found = ask(device)
        except PackageNotFoundError as why:
            raise NoVersions(f"no version of {why}") from None
        if not (versions := found.get("versions")) or (without := sorted(name for name, one in versions.items() if not one)):
            raise NoVersions(f"no version of {', '.join(without) if versions else 'any of them'}")
        return found

    if device != "cuda":
        return answer()
    end = time.monotonic() + WITHIN
    for n in range(1, TRIES + 1):
        room(always=n > 1)
        if (found := answer()).get("card"):
            return found
        if n == TRIES or time.monotonic() + PAUSE >= end:
            break
        time.sleep(PAUSE)
    raise NoCard(f"it did not give its name, asked {n} times")


def opened(device: str) -> None:
    """This process takes the card now, before it reads much, and keeps it open until it ends. A process in which that has failed does not try again: the next one does."""
    if device != "cuda":
        return
    room()
    try:
        torch.zeros(1, device=device)
    except torch.cuda.OutOfMemoryError as why:
        raise InUse(str(why).split("\n")[0]) from None
    except Exception as why:                     # whatever the driver says: this process has no card
        raise NoCard(_line(why)) from None


#: how the errors of the card's driver and libraries give themselves away, which are not all of one class
OF_THE_CARD = re.compile(r"cuda|cudnn|cublas|cusolver|cufft|nvidia|nvml|\bgpu\b|device-side assert", re.I)


def _line(why: BaseException) -> str:
    return next((line for line in str(why).strip().split("\n") if line), type(why).__name__)


@contextmanager
def used(device: str) -> Iterator[None]:
    """What is computed on the card while this lasts comes before the score is written, and every error of the card in it is a refusal for now. Another error stays what it is."""
    try:
        yield
    except torch.cuda.OutOfMemoryError as why:
        raise InUse(_line(why)) from None
    except RuntimeError as why:
        if device != "cuda" or not OF_THE_CARD.search(str(why)):
            raise
        raise Stopped(_line(why)) from None


__all__ = ["InUse", "NoCard", "NoVersions", "Stopped", "available", "blocks", "named", "opened", "room", "used"]
