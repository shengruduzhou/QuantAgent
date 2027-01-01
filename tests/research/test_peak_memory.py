"""What the child processes of a study hold together."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from quantagent.research import peak_memory as peak

pytestmark = pytest.mark.skipif(not os.path.exists("/proc/self/status"), reason="needs /proc")


def _process(proc, pid, parent, name="python (x) y", **kib):
    (proc / str(pid)).mkdir()
    (proc / str(pid) / "stat").write_text(f"{pid} ({name}) S {parent} 1 1 0")
    (proc / str(pid) / "status").write_text("Name:\tx\n" + "".join(f"{key}:\t{n} kB\n" for key, n in kib.items()))


def test_children_of_children_count_and_mapped_files_do_not(tmp_path):
    _process(tmp_path, 10, 1, RssAnon=1000)
    _process(tmp_path, 11, 10, RssAnon=100, RssFile=5000, RssShmem=20)
    _process(tmp_path, 12, 11, RssAnon=3)
    _process(tmp_path, 13, 1, RssAnon=7777)
    (tmp_path / "14").mkdir()                    # it ended while we looked
    assert sorted(peak.descendants(10, tmp_path)) == [11, 12] and peak.held([11, 12, 14, 99], tmp_path) == 123 * 1024


def test_the_most_that_was_held_at_once():
    code = "import subprocess, sys, time; x = bytearray(b'1') * 200_000_000; time.sleep(1.0); del x; time.sleep(0.2)"
    with peak.Watch(0.05) as seen:
        subprocess.run([sys.executable, "-c", f"import subprocess, sys; subprocess.run([sys.executable, '-c', {code!r}], check=True)"], check=True)
    assert 200_000_000 <= seen.most < 400_000_000 and not seen.thread.is_alive()
