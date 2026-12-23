from __future__ import annotations

import pandas as pd


def drawdown(nav: pd.Series) -> pd.Series:
    peak = nav.cummax()
    return nav / peak - 1.0
