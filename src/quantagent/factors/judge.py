"""How well a formula orders the stocks of each signal day beyond known controls (ALPHA_C33 section 4)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from quantagent.factors.formula import Formula
from quantagent.factors.formula_engine import Engine, average_rank
from quantagent.factors.search import Verdict

MIN_LEFT = 0.01                                  # share of a formula's variance the controls must leave


def centred_ranks(x: torch.Tensor, among: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ranks of the stocks of ``among`` that have a value, centred, 0 where missing, and where they are known."""
    rank = average_rank(torch.where(among, x, float("nan")))
    known = ~rank.isnan()
    middle = torch.where(known, rank, 0.0).sum(0) / known.sum(0).clamp(min=1)
    return torch.where(known, rank - middle, 0.0), known


class Judge:
    """``labels`` and ``controls`` are stocks x signal days. A stock without a value takes part as an average one.

    ``lists`` names, for a field that only the stocks of a list have, the field that says who is on it: a formula with
    such a field covers those stocks or fails to, not the whole universe.
    """

    def __init__(self, engine: Engine, labels: torch.Tensor, controls: Sequence[torch.Tensor] = (), lists: Mapping[str, str] | None = None):
        self.engine, self.lists = engine, lists or {}
        self.scored = engine.at_signals(engine.universe) & labels.isfinite()
        code = engine.at_signals(engine.industry).long()
        parts = [centred_ranks(c, self.scored)[0] for c in controls] + [self.scored.float()]
        parts += [(code == k).float() * self.scored for k in range(int(code.max()) + 1)]
        design = torch.stack(parts, -1).permute(1, 0, 2).double()                   # days x stocks x controls
        left, size, _ = torch.linalg.svd(design, full_matrices=False)               # industries may be empty on a day
        self.base = (left * (size > 1e-8 * size[:, :1])[:, None, :]).float()
        y = centred_ranks(labels, self.scored)[0]
        self.y_size = y.square().sum(0)
        self.y = y - torch.einsum("dsk,dk->sd", self.base, torch.einsum("dsk,sd->dk", self.base, y))

    def ranks(self, formula: Formula) -> tuple[torch.Tensor, torch.Tensor]:
        """Centred ranks on the signal days, 0 where missing, and where they are known."""
        return centred_ranks(self.engine.signals(formula), self.scored)

    def __call__(self, formula: Formula) -> Verdict:
        x, known = self.ranks(formula)
        whole = x.square().sum(0)
        left = whole - torch.einsum("dsk,sd->dk", self.base, x).square().sum(1)
        alive = left > MIN_LEFT * whole
        daily = torch.where(alive, (x * self.y).sum(0) / (left * self.y_size).clamp(min=1e-12).sqrt(), 0.0)
        size = whole.sqrt()
        near = (x[:, 1:] * x[:, :-1]).sum(0) / (size[1:] * size[:-1]).clamp(min=1e-12)
        could = self.scored
        for flag in {self.lists[node.op] for node in formula.nodes() if not node.args and node.op in self.lists}:
            could = could & (self.engine.signals(Formula(flag)) == 1)
        coverage = (known & could).sum(0) / could.sum(0).clamp(min=1)
        return Verdict(daily.cpu().numpy().astype(np.float32), float(near.mean()), float(coverage.mean()), int(known.sum(0).min()))


__all__ = ["Judge", "centred_ranks"]
