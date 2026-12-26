"""Round 31 F3: a stale runtime index must not freeze requests.

A full rescan of the operator's runtime took 30-47 s under a global lock, and
both TTL expiry and every job completion (invalidate) made the next request
wait for it. With background refresh the stale index is served immediately
and rebuilt once in the background.
"""
from __future__ import annotations

from dataclasses import replace
import logging
import threading
import time

import pytest

from services.quant_api.runtime_indexer.indexer import RuntimeIndexer


@pytest.mark.parametrize(
    ("invalidate_mid_walk", "expected_walks"),
    [
        (False, 1),  # one background rebuild, not one per request
        # The running walk may already have passed what the job just wrote, so the
        # invalidation costs exactly one more walk, however many requests arrive.
        (True, 2),
    ],
)
def test_stale_index_is_served_while_a_single_refresh_runs(
    quant_ui_settings, monkeypatch, invalidate_mid_walk, expected_walks
) -> None:
    settings = replace(quant_ui_settings, index_background_refresh=True, index_ttl_seconds=0)
    indexer = RuntimeIndexer(settings)
    first = indexer.scan(force=True)
    assert first

    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    real_walk = indexer._walk

    def slow_walk():
        calls["n"] += 1
        started.set()
        release.wait(5)
        return real_walk()

    monkeypatch.setattr(indexer, "_walk", slow_walk)
    t0 = time.monotonic()
    served = indexer.scan()          # stale (ttl 0): must not block
    elapsed = time.monotonic() - t0
    # Without this wait the invalidation lands before or after the walk starts at
    # random, and the number of walks with it.
    assert started.wait(2)
    t0 = time.monotonic()
    if invalidate_mid_walk:
        indexer.invalidate()         # job completion: must not block either
    served_again = [indexer.scan() for _ in range(3)]
    elapsed += time.monotonic() - t0
    assert served == first and served_again == [first] * 3
    assert elapsed < 1.0
    release.set()
    _until_quiet(indexer)
    assert calls["n"] == expected_walks


def _until_quiet(indexer: RuntimeIndexer) -> None:
    for _ in range(50):
        if not indexer.refreshing:
            return
        time.sleep(0.05)
    raise AssertionError("the walk behind the requests did not end")


def test_after_a_walk_that_failed_no_other_starts_for_a_minute(quant_ui_settings, monkeypatch, caplog) -> None:
    """Each request started another one, and as long as one ran the pages asked again every two seconds: for ever."""
    indexer = RuntimeIndexer(replace(quant_ui_settings, index_background_refresh=True, index_ttl_seconds=0))
    first = indexer.scan(force=True)
    walks = []

    def broken():
        walks.append(time.monotonic())
        raise OSError("the disk does not answer")

    real_walk = indexer._walk
    monkeypatch.setattr(indexer, "_walk", broken)
    with caplog.at_level(logging.ERROR):
        assert indexer.scan() == first
        _until_quiet(indexer)
    assert "the disk does not answer" in caplog.text and "in 60 s" in caplog.text
    indexer.invalidate()  # a job ended: also this waits
    assert [indexer.scan() for _ in range(3)] == [first] * 3 and not indexer.refreshing and len(walks) == 1
    indexer._failed_at -= 50
    indexer.scan()
    assert not indexer.refreshing and len(walks) == 1
    indexer._failed_at -= 11  # and no longer than a minute
    indexer.scan()
    _until_quiet(indexer)
    assert len(walks) == 2
    indexer._failed_at -= 61
    monkeypatch.setattr(indexer, "_walk", real_walk)
    indexer.scan()
    _until_quiet(indexer)
    assert indexer._failed_at is None and indexer.indexed_at


def _add(settings) -> None:
    marker = settings.runtime_root / "reports" / "written_since.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")


def test_what_a_job_wrote_is_looked_for_as_soon_as_a_walk_may_start_again(quant_ui_settings) -> None:
    """A job ended within the minute after a failed walk: the list from before it counted as fresh for a quarter of an hour."""
    indexer = RuntimeIndexer(replace(quant_ui_settings, index_background_refresh=True, index_ttl_seconds=900))
    first = indexer.scan(force=True)
    indexer._failed_at = time.monotonic()
    _add(quant_ui_settings)
    indexer.invalidate()
    assert indexer.scan() == first and not indexer.refreshing
    indexer._failed_at -= 61
    indexer.scan()
    _until_quiet(indexer)
    assert len(indexer.scan()) == len(first) + 1


def test_a_saved_index_is_served_after_a_restart_and_never_taken_for_fresh(quant_ui_settings) -> None:
    settings = replace(quant_ui_settings, index_background_refresh=True, index_ttl_seconds=900)
    first = RuntimeIndexer(settings).scan(force=True)
    _add(settings)  # while no service ran
    restarted = RuntimeIndexer(settings)
    assert restarted.scan() == first
    _until_quiet(restarted)
    assert len(restarted.scan()) == len(first) + 1 and not restarted.refreshing  # one walk, then it is fresh


def test_synchronous_mode_still_reflects_invalidation(quant_ui_settings) -> None:
    indexer = RuntimeIndexer(quant_ui_settings)
    before = indexer.scan(force=True)
    marker = quant_ui_settings.runtime_root / "reports" / "round31_marker.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")
    indexer.invalidate()
    after = indexer.scan()
    assert len(after) == len(before) + 1
