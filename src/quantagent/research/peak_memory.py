"""How much memory the steps of a study take: what all child processes of this one hold together, looked at while they run."""
from __future__ import annotations

import os
import threading
from collections import defaultdict
from pathlib import Path


def descendants(root: int, proc: Path = Path("/proc")) -> list[int]:
    children: dict[int, list[int]] = defaultdict(list)
    for place in proc.glob("[0-9]*"):
        try:
            children[int((place / "stat").read_text().rpartition(")")[2].split()[1])].append(int(place.name))
        except (OSError, IndexError):            # it ended meanwhile
            continue
    out, left = [], [root]
    while left:
        left = [child for one in left for child in children[one]]
        out += left
    return out


def held(pids: list[int], proc: Path = Path("/proc")) -> int:
    """Bytes that cannot be taken back: a file that is only mapped into memory does not count, shared memory counts for everybody who has it."""
    total = 0
    for pid in pids:
        try:
            lines = (proc / str(pid) / "status").read_text().splitlines()
        except OSError:
            continue
        total += sum(int(line.split()[1]) * 1024 for line in lines if line.startswith(("RssAnon:", "RssShmem:")))
    return total


class Watch:
    """``with Watch() as seen: ...``; afterwards ``seen.most`` is the largest number of bytes the child processes held at one look."""

    def __init__(self, every: float = 1.0):
        self.every, self.most, self.over = every, 0, threading.Event()

    def look(self) -> None:
        self.most = max(self.most, held(descendants(os.getpid())))

    def _run(self) -> None:
        while not self.over.wait(self.every):
            self.look()

    def __enter__(self) -> Watch:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.over.set()
        self.thread.join()


__all__ = ["Watch", "descendants", "held"]
