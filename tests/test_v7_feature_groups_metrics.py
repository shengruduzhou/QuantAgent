"""Feature-group selection and extended metrics."""
from __future__ import annotations

import pandas as pd

from quantagent.data.v7_feature_groups import select_v7_feature_columns


def test_select_feature_columns_only_keeps_present_columns():
    frame = pd.DataFrame(
        {
            "momentum_5d": [0.1, 0.2],
            "valuation_history_zscore_120d": [-1.0, 0.5],
            "unused": [0.0, 0.0],
        }
    )
    selection = select_v7_feature_columns(frame, groups=("short_term", "valuation"))
    assert "momentum_5d" in selection.selected
    assert "valuation_history_zscore_120d" in selection.selected
    assert "unused" not in selection.selected
    assert selection.group_to_columns["short_term"] == ("momentum_5d",)
