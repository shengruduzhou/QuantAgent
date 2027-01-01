"""Beside the program: the rows a year's nets are handed, held against section 5 itself. Positions only. Returns what is wrong, or nothing."""
import numpy as np
def rows_wrong(year, rows, blocks):
    end = np.max(list(year.exits.values()), axis=0); start = year.days + 1; cut = year.window.cutoff; said = []
    late = np.any([x > start + h + 20 for h, x in year.exits.items()], axis=0)
    has = year.target.isfinite().cpu().numpy(); edge = np.linspace(0, 0, 1)
    parts = np.array_split(np.arange(len(year.days)), 10)
    for (fit, check), b in zip(rows.sets, blocks):
        f, c = ((rows.stock[x].cpu().numpy(), rows.signal[x].cpu().numpy()) for x in (fit, check))
        block, held = parts[b - 1], np.zeros(cut + 70000, bool)
        for lo, hi in set(zip(start[c[1]].tolist(), end[c].tolist())): held[lo:hi + 1] = True
        before = np.r_[0, np.cumsum(held)]
        if max(end[f].max(), end[c].max()) > cut: said.append(f"{b}: a label after the cutoff")
        if (before[end[f] + 1] > before[start[f[1]]]).any(): said.append(f"{b}: a fitted label shares a session with the block's")
        d = year.days[f[1]]
        if ((d > year.days[block[0]] - 60) & (d < year.days[block[-1]] + 60)).any(): said.append(f"{b}: nearer than 60 sessions")
        want = np.zeros_like(has); want[:, block] = (has & ~late)[:, block]; got = np.zeros_like(has); got[c] = True
        if not np.array_equal(want, got): said.append(f"{b}: not the block of section 5")
    return said
