"""The card is opened when the memory is full of file cache: room is made, it is asked again, and if it stays shut that is a refusal for now."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from quantagent.research import hybrid_evening_card as cards
from quantagent.research.hybrid_evening_tables import Incomplete

GB = 10**9


def _buddy(free: int) -> str:
    row = "".join(f"{n:7d}" for n in (5, 4, 3, 2, 1, 1, 1, 1, 0, 0))
    return "".join(f"Node 0, zone {zone:>8}{row}{n:7d}\n" for zone, n in (("DMA", 3), ("DMA32", 353), ("Normal", free)))


@pytest.fixture
def system(tmp_path, monkeypatch):
    """The two files below /proc, a clock that only waiting and taking memory move, and arrays that are counted instead of made."""
    s = SimpleNamespace(taken=[], slept=[], clock=0.0, gives=1492, asked=0)
    s.buddy, s.mem = tmp_path / "buddyinfo", tmp_path / "meminfo"
    s.free = lambda n: s.buddy.write_text(_buddy(n))
    s.ram = lambda available: s.mem.write_text(f"MemTotal: 999 kB\nMemFree: 1 kB\nMemAvailable: {available // 1024} kB\n")
    s.free(0)
    s.ram(50 * GB)
    monkeypatch.setattr(cards, "BUDDYINFO", s.buddy)
    monkeypatch.setattr(cards, "MEMINFO", s.mem)

    def ones(n):
        s.taken.append(n * 8)
        s.clock += 20
        s.free(s.gives)

    def sleep(seconds):
        s.slept.append(seconds)
        s.clock += seconds

    monkeypatch.setattr(cards, "np", SimpleNamespace(ones=ones))
    monkeypatch.setattr(cards, "time", SimpleNamespace(monotonic=lambda: s.clock, sleep=sleep))
    return s


@pytest.mark.parametrize(("free", "ram", "taken"), [(0, 50, 24), (255, 50, 24), (256, 50, None), (0, 20, 8), (0, 12, None), (0, 5, None)])
def test_room_is_made_when_too_few_blocks_are_free_and_twelve_gb_are_left(system, free, ram, taken):
    system.free(free)
    system.ram(ram * GB)
    cards.room()
    assert len(system.taken) == (taken is not None) and all(abs(x - taken * GB) < 2048 for x in system.taken) and cards.blocks() == (1492 if taken else free)


def test_where_the_system_does_not_say_or_gives_no_memory_the_card_is_asked_all_the_same(system, monkeypatch):
    monkeypatch.setattr(cards.np, "ones", lambda n: (_ for _ in ()).throw(MemoryError()))
    assert cards.named("cuda", lambda device: {"card": "one"}) == {"card": "one"}
    system.buddy.unlink()
    assert cards.blocks() is None and cards.named("cuda", lambda device: {"card": "one"}) == {"card": "one"}


def test_the_memory_is_really_written_to_and_given_back(system, monkeypatch):
    """With real arrays, 64 MB of them: untouched pages would make no room."""
    made = []
    monkeypatch.setattr(cards, "np", SimpleNamespace(ones=lambda n: made.append(np.ones(n).sum())))
    monkeypatch.setattr(cards, "MOST", 64 * 10**6)
    cards.room()
    assert made == [8 * 10**6]


def test_a_card_without_a_name_is_asked_again_after_room_was_made(system):
    answers = [{"card": None}, {"card": None}, {"card": "a card", "device": "cuda"}]
    assert cards.named("cuda", lambda device: answers.pop(0)) == {"card": "a card", "device": "cuda"}
    assert len(system.taken) == 3 and len(system.slept) == 2


@pytest.mark.parametrize(("slow", "asked"), [(0, 5), (30, 3)])
def test_after_five_tries_or_two_minutes_it_is_a_refusal_for_now(system, slow, asked):
    def ask(device):
        system.asked += 1
        system.clock += slow
        return {"card": None}

    with pytest.raises(cards.NoCard, match=f"could not be opened: it did not give its name, asked {asked} times") as why:
        cards.named("cuda", ask)
    assert system.asked == asked and system.clock <= cards.WITHIN + 20 + slow
    assert isinstance(why.value, Incomplete) and why.value.code == 4 and set(why.value.pair) == {"zh", "en"} and "显卡" in why.value.pair["zh"] and "another machine" not in str(why.value)


def test_the_processor_needs_no_room(system, monkeypatch):
    assert cards.named("cpu", lambda device: {"card": None}) == {"card": None}
    monkeypatch.setattr(cards, "torch", None)
    cards.opened("cpu")
    assert system.taken == []


def test_this_process_makes_room_before_it_opens_the_card(system, monkeypatch):
    seen, real = [], cards.torch.cuda
    monkeypatch.setattr(cards, "torch", SimpleNamespace(zeros=lambda n, device: seen.append((device, len(system.taken))), cuda=real))
    cards.opened("cuda")
    assert seen == [("cuda", 1)]

    shut_error = RuntimeError("CUDA driver initialization failed, you might not have a CUDA gpu.\nmore")

    def shut(n, device):
        raise shut_error

    monkeypatch.setattr(cards, "torch", SimpleNamespace(zeros=shut, cuda=real))
    with pytest.raises(cards.NoCard, match="could not be opened: CUDA driver initialization failed, you might not have a CUDA gpu.$") as why:
        cards.opened("cuda")
    assert why.value.code == 4
    shut_error = real.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB.")
    with pytest.raises(cards.InUse, match="in use by another program, nothing was kept: CUDA out of memory") as why:
        cards.opened("cuda")
    assert why.value.code == 4 and set(why.value.pair) == {"zh", "en"}
