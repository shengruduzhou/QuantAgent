"""Beside the program: from the stored scores and the universe alone (no label, no price), is every learner of every year alive, itself, and in the mean with a quarter?"""
import numpy as np
LEARNERS = ("ridge", "trees", "small", "gru")
def scores_wrong(own, there, least=0.5):
    said, r = [], {k: np.where(there, own[f"main_{k}"], np.nan) for k in LEARNERS}; n = there.sum(0)
    gap = np.abs(own["main"] - sum(own[f"main_{k}"] for k in LEARNERS) / 4).max()
    if gap > 1e-4: said.append(f"main is not the plain mean of four, by {gap:.2g}")
    for k, x in r.items():
        kinds = np.array([len(np.unique(c[~np.isnan(c)])) for c in x.T]) / n
        if (kinds < least).any(): said.append(f"{k} gives few different values on {(kinds < least).sum()} days, least share {kinds.min():.2f}")
    for a in range(4):
        for b in range(a):
            c = np.mean([np.corrcoef(own[f"main_{LEARNERS[a]}"][t, d], own[f"main_{LEARNERS[b]}"][t, d])[0, 1] for d, t in enumerate(there.T)]) if min(r[LEARNERS[a]][there].std(), r[LEARNERS[b]][there].std()) > 0 else 0
            if c > 0.98: said.append(f"{LEARNERS[a]} and {LEARNERS[b]} are the same")
    return said

if __name__ == "__main__":        # scores37.py FOLDER_WITH_YEAR.npz universe.npy sessions.parquet
    import sys; from pathlib import Path; import pandas as pd
    there, day = np.load(sys.argv[2], mmap_mode="r"), pd.DatetimeIndex(pd.read_parquet(sys.argv[3])["session"])
    for year in range(2019, 2026):
        with np.load(Path(sys.argv[1]) / f"{year}.npz") as z: own = {k: z[k] for k in ("main", *(f"main_{x}" for x in LEARNERS))}
        at = np.flatnonzero(day.year == year)[:own["main"].shape[1]]; print(year, own["main"].shape, scores_wrong(own, np.asarray(there[:, at])) or "nothing wrong", flush=True)
