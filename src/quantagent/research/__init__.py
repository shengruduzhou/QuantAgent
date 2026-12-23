"""Governed model comparison and statistical selection governance."""

from quantagent.research.governed_model_comparison import (
    GovernedModelComparison,
    run_governed_model_comparison,
)
from quantagent.research.nonlinear_promotion import (
    NonlinearPromotionConfig,
    NonlinearPromotionReport,
    evaluate_nonlinear_promotion,
)
from quantagent.research.selection_governance import (
    NestedSelectionConfig,
    OuterFoldSelection,
    SelectionGovernanceReport,
    TrialRecord,
    TrialRegistry,
    nested_purged_select,
)

__all__ = [
    "GovernedModelComparison",
    "NestedSelectionConfig",
    "NonlinearPromotionConfig",
    "NonlinearPromotionReport",
    "OuterFoldSelection",
    "SelectionGovernanceReport",
    "TrialRecord",
    "TrialRegistry",
    "evaluate_nonlinear_promotion",
    "nested_purged_select",
    "run_governed_model_comparison",
]
