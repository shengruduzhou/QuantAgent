"""A-share execution simulation and backtest reporting."""

from quantagent.backtest.ashare_execution_simulator import (
    AShareExecutionSimulationConfig,
    AShareExecutionSimulationResult,
    simulate_ashare_target_weights,
)


__all__ = [
    "AShareExecutionSimulationConfig",
    "AShareExecutionSimulationResult",
    "simulate_ashare_target_weights",
]
