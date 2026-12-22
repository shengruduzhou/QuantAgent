from __future__ import annotations

from quantagent.factors.core_policy import CORE_FEATURE_COLUMNS, core_feature_columns


def test_core_feature_policy_keeps_only_the_thirty_whitelisted_columns():
    assert len(CORE_FEATURE_COLUMNS) == len(set(CORE_FEATURE_COLUMNS)) == 30
    frame_columns = [*CORE_FEATURE_COLUMNS, "alpha001", "forward_return_5d"]
    assert core_feature_columns(frame_columns) == list(CORE_FEATURE_COLUMNS)
