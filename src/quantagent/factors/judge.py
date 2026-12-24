"""How well a formula orders the stocks of each signal day beyond known controls (ALPHA_C33 section 4)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from quantagent.factors.formula import Formula
from quantagent.factors.formula_engine import Engine, average_rank
from quantagent.factors.search import Verdict

MIN_LEFT = 0.01                                  # share of a formula's variance the controls must leave


class Judge:
    """``labels`` and ``controls`` are stocks x signal days. A stock without a value takes part as an average one."""

    def __init__(self, engine: Engine, labels: torch.Tensor, controls: Sequence[torch.Tensor] = ()):
        self.engine, universe = engine, engine._pick(engine.universe, False)
        self.scored = universe & labels.isfinite()
        self.count = self.scored.sum(0).clamp(min=1)
        code = engine._pick(engine.industry, False).long()
        parts = [self._centred(c)[0] for c in controls] + [self.scored.float()]
        parts += [(code == k).float() * self.scored for k in range(int(code.max()) + 1)]
        design = torch.stack(parts, -1).permute(1, 0, 2).double()                   # days x stocks x controls
        left, size, _ = torch.linalg.svd(design, full_matrices=False)               # industries may be empty on a day
        self.base = (left * (size > 1e-8 * size[:, :1])[:, None, :]).float()
        y = self._centred(labels)[0]
        self.y_size = y.square().sum(0)
        self.y = y - torch.einsum("dsk,dk->sd", self.base, torch.einsum("dsk,sd->dk", self.base, y))

    def _centred(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rank = average_rank(torch.where(self.scored, x, float("nan")))
        known = ~rank.isnan()
        middle = torch.where(known, rank, 0.0).sum(0) / known.sum(0).clamp(min=1)
        return torch.where(known, rank - middle, 0.0), known

    def ranks(self, formula: Formula) -> tuple[torch.Tensor, torch.Tensor]:
        """Centred ranks on the signal days, 0 where missing, and where they are known."""
        return self._centred(self.engine.signals(formula))

    def __call__(self, formula: Formula) -> Verdict:
        x, known = self.ranks(formula)
        whole = x.square().sum(0)
        left = whole - torch.einsum("dsk,sd->dk", self.base, x).square().sum(1)
        alive = left > MIN_LEFT * whole
        daily = torch.where(alive, (x * self.y).sum(0) / (left * self.y_size).clamp(min=1e-12).sqrt(), 0.0)
        size = whole.sqrt()
        near = (x[:, 1:] * x[:, :-1]).sum(0) / (size[1:] * size[:-1]).clamp(min=1e-12)
        return Verdict(daily.cpu().numpy().astype(np.float32), float(near.mean()), float((known.sum(0) / self.count).mean()))


__all__ = ["Judge"]
