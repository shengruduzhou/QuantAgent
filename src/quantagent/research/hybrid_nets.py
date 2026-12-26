"""The two networks of ALPHA_C37 (section 5 of its pre-registration): a small feed-forward net on ranks and a GRU on raw daily bars.

Tensors only; no file is read here. A member of a net stops early on a block of its own inside the training window: ``members`` says which
rows it fits, which it validates on, and which it may not use at all because their labels touch that block.

The GRU follows examples/benchmarks/GRU/workflow_config_gru_Alpha360.yaml and qlib/contrib/model/pytorch_gru.py of Microsoft Qlib (MIT
licence) at commit 8a165037314818e6d6b93dc165841e5582063a74, written anew. As there: 60 sessions of close, open, high, low and average
price over the close of the signal day, and of volume over its volume; median and MAD x 1.4826 of each of the 360 columns, cut at 3, missing 0; the target times the root of 12;
2 layers of 64, no dropout, the last state to one number; Adam 0.001, batches of 800 shuffled rows, the last short one dropped in fitting and
in validation; gradients cut at 3; at most 200 epochs, stop after 20 without a better loss, best parameters back. What differs, all by the design:
the whole market in place of the CSI 300, three horizons in one target, every fifth session, blocks of the training window for validation in place of
later years, five members. Volume is in adjusted shares, as Qlib's own data has it.
"""
from __future__ import annotations

import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

SCALE = math.sqrt(12)                            # one rank has then a standard deviation of about 1
BLOCKS, APART, LATE = 10, 60, 20                 # sessions, but for the first
SMALL_BLOCKS, GRU_BLOCKS = tuple(range(1, 11)), (2, 4, 6, 8, 10)
HALVED = {SMALL_BLOCKS: (1, 3, 5, 7, 9), GRU_BLOCKS: (2, 6, 10)}
BARS = ("close", "open", "high", "low", "vwap", "volume")
LOOK_BACK = 60
EPS = 1e-12


# -- which rows a member may see ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Member:
    """Masks of stocks x signals. What is in neither, though it has a label, was cleared away for this member."""
    block: int
    fit: np.ndarray
    check: np.ndarray


def members(days: np.ndarray, exits: Mapping[int, np.ndarray], labelled: np.ndarray, blocks: Sequence[int]) -> list[Member]:
    """``days``: positions of the signals; ``exits``: horizon -> stocks x signals, position of the day on which the label ends;
    ``labelled``: the rows that have all of them.

    A label runs from the session after its signal to its exit. A row is fitted only if it shares no session with any label of the block and
    its signal is at least 60 sessions from the block's. A stock whose exit comes more than 20 sessions after the calendar's would clear
    away every later row: inside the block it is in neither set.
    """
    start, end = days + 1, np.max([exits[h] for h in exits], axis=0)
    late = np.any([exits[h] > days + 1 + h + LATE for h in exits], axis=0)
    parts, out = np.array_split(np.arange(len(days)), BLOCKS), []
    for block in blocks:
        inside = np.zeros(len(days), dtype=bool)
        inside[parts[block - 1]] = True
        check = labelled & inside & ~late
        if not check.any():
            raise ValueError(f"block {block} has no row to validate on")
        low, high = np.broadcast_to(start, check.shape)[check].min(), end[check].max()
        own = days[parts[block - 1]]
        away = (days <= own[0] - APART) | (days >= own[-1] + APART)
        fit = labelled & away & ((end < low) | (start > high))
        if not fit.any():
            raise ValueError(f"block {block} leaves no row to fit")
        out.append(Member(block, fit, check))
    return out


# -- the same twice -------------------------------------------------------------------------------------

@contextmanager
def repeatable() -> Iterator[None]:
    """Only operations that give the same bits again. On the card ``CUBLAS_WORKSPACE_CONFIG`` must be set before it is first used."""
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before[0])
        torch.backends.cudnn.benchmark = before[1]


def _drawn(seed: int, block: int) -> torch.Generator:
    """One stream of random numbers for each member, from the processor on every machine; the block names the member, so half the members are the same nets."""
    return torch.Generator().manual_seed(1000 * seed + block)


# -- the feed-forward net ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    """Learning rate, L1, batch and patience come from the made-up labels of section 9."""
    rate: float
    l1: float
    batch: int
    patience: int
    epochs: int = 100
    hidden: tuple[int, ...] = (32, 16, 8)


@dataclass
class Fitted:
    """What is kept of a fit: enough to score again, and how it went."""
    state: list[dict[str, torch.Tensor]]         # of each member
    story: list[dict] = field(default_factory=list)


class _Small:
    """Several nets side by side: every parameter has the member as its first dimension, and no number passes from one to another.

    A normalised layer has no constant of its own: the normalisation takes it away again, its slope is nothing but rounding, and Adam would
    make steps of full length out of that.
    """

    def __init__(self, width: int, hidden: Sequence[int], draws: Sequence[torch.Generator], device: str):
        sizes, self.p = [width, *hidden, 1], {}
        self.layers, self.running = len(sizes) - 1, {}
        for n, (a, b) in enumerate(zip(sizes, sizes[1:])):                          # torch's own start of a linear layer
            bound = 1 / math.sqrt(a)
            self.p[f"weight{n}"] = torch.stack([(torch.rand(a, b, generator=g) * 2 - 1) * bound for g in draws]).to(device)
            if n == self.layers - 1:
                self.p["constant"] = torch.stack([(torch.rand(1, b, generator=g) * 2 - 1) * bound for g in draws]).to(device)
            else:
                self.p[f"spread{n}"], self.p[f"middle{n}"] = (torch.full((len(draws), 1, b), v, device=device) for v in (1.0, 0.0))
                self.running[f"mean{n}"], self.running[f"var{n}"] = (torch.full((len(draws), 1, b), v, device=device) for v in (0.0, 1.0))

    def forward(self, x: torch.Tensor, new: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """Members x rows from members x rows x features. With ``new`` a layer is normalised by its batch and the running statistics
        go there; without it by those of training, so a row's score knows nothing of the rows beside it."""
        for n in range(self.layers):
            x = torch.bmm(x, self.p[f"weight{n}"])
            if n == self.layers - 1:
                return (x + self.p["constant"])[:, :, 0]
            if new is None:
                mean, var = self.running[f"mean{n}"], self.running[f"var{n}"]
            else:
                mean, var = x.mean(1, keepdim=True), x.var(1, keepdim=True, correction=0)
                rows = x.shape[1]
                new[f"mean{n}"] = 0.9 * self.running[f"mean{n}"] + 0.1 * mean.detach()
                new[f"var{n}"] = 0.9 * self.running[f"var{n}"] + 0.1 * var.detach() * rows / (rows - 1)
            x = torch.relu((x - mean) / (var + 1e-5).sqrt() * self.p[f"spread{n}"] + self.p[f"middle{n}"])
        raise AssertionError

    def of(self, member: int) -> dict[str, torch.Tensor]:
        return {name: x[member].detach().clone() for name, x in {**self.p, **self.running}.items()}

    def keep(self, which: torch.Tensor) -> None:
        self.p, self.running = ({name: x.detach()[which] for name, x in part.items()} for part in (self.p, self.running))

    @classmethod
    def again(cls, state: Sequence[Mapping[str, torch.Tensor]], device: str) -> _Small:
        out = cls.__new__(cls)
        every = {name: torch.stack([one[name] for one in state]).to(device) for name in state[0]}
        out.running = {name: x for name, x in every.items() if name.startswith(("mean", "var"))}
        out.p, out.layers = {name: x for name, x in every.items() if name not in out.running}, sum(name.startswith("weight") for name in every)
        return out


class _Adam:
    """Adam with a clock for each member: a member whose epoch has fewer batches stands still while the others finish theirs."""

    def __init__(self, p: Mapping[str, torch.Tensor], rate: float):
        self.rate = rate
        self.first, self.second = ({name: torch.zeros_like(x) for name, x in p.items()} for _ in range(2))
        self.clock = torch.zeros(len(next(iter(p.values()))), dtype=torch.float64)

    def step(self, p: dict[str, torch.Tensor], slope: Mapping[str, torch.Tensor], moves: torch.Tensor) -> None:
        self.clock += moves.cpu()
        t = self.clock.clamp(min=1)
        rate = (self.rate / (1 - 0.9 ** t)).float().to(moves.device)[:, None, None]
        root = (1 - 0.999 ** t).sqrt().float().to(moves.device)[:, None, None]
        there = moves[:, None, None]
        for name, g in slope.items():
            self.first[name] = torch.where(there, 0.9 * self.first[name] + 0.1 * g, self.first[name])
            self.second[name] = torch.where(there, 0.999 * self.second[name] + 0.001 * g * g, self.second[name])
            p[name] = torch.where(there, p[name].detach() - rate * self.first[name] / (self.second[name].sqrt() / root + 1e-8), p[name].detach())

    def keep(self, which: torch.Tensor) -> None:
        self.first, self.second = ({name: x[which] for name, x in part.items()} for part in (self.first, self.second))
        self.clock = self.clock[which.cpu()]


def _mean_error(net: _Small, member: int, x: torch.Tensor, y: torch.Tensor, rows: torch.Tensor, at_once: int = 1 << 17) -> float:
    one, total = _Small.again([net.of(member)], str(x.device)), 0.0
    with torch.no_grad():
        for part in rows.split(at_once):
            total += float((one.forward(x[part][None])[0] - y[part]).double().square().sum())
    return total / len(rows)


def fit_small(x: torch.Tensor, y: torch.Tensor, rows: Sequence[tuple[torch.Tensor, torch.Tensor]], blocks: Sequence[int], settings: Settings, seed: int = 1) -> Fitted:
    """``x``: rows x features, ``y``: the target of each row, or one line of them for each member; ``rows``: for each member the rows it fits and the rows it stops on.

    Each member draws batches of its own; the loss is the mean squared error and L1 on the weights, not on what shifts or stretches a layer.
    """
    device, y = str(x.device), (y if y.ndim == 2 else y.expand(len(blocks), -1)) * SCALE
    draws, state, story = [_drawn(seed, block) for block in blocks], [{} for _ in blocks], [{} for _ in blocks]
    best, since = [math.inf] * len(blocks), [0] * len(blocks)
    fitted, checked = [r[0].to(device) for r in rows], [r[1].to(device) for r in rows]
    batches = [len(r) // settings.batch for r in fitted]
    if not min(batches):
        raise ValueError(f"fewer rows than a batch of {settings.batch}")
    begun = time.monotonic()
    with repeatable():
        net, left = _Small(x.shape[1], settings.hidden, draws, device), list(range(len(blocks)))
        adam = _Adam(net.p, settings.rate)
        for epoch in range(1, settings.epochs + 1):
            order = [fitted[m][torch.randperm(len(fitted[m]), generator=draws[m]).to(device)][:batches[m] * settings.batch].view(batches[m], -1) for m in left]
            lengths = torch.tensor([batches[m] for m in left], device=device)
            own = torch.tensor(left, device=device)[:, None]
            for step in range(max(batches[m] for m in left)):
                moves = lengths > step
                take = torch.stack([part[min(step, len(part) - 1)] for part in order])
                leaves = {name: p.requires_grad_() for name, p in net.p.items()}
                new: dict[str, torch.Tensor] = {}
                loss = (net.forward(x[take], new) - y[own, take]).square().mean(1).sum()
                loss = loss + settings.l1 * sum(p.abs().sum() for name, p in leaves.items() if name.startswith("weight"))
                slope = dict(zip(leaves, torch.autograd.grad(loss, list(leaves.values()))))
                adam.step(net.p, slope, moves)
                net.running = {name: torch.where(moves[:, None, None], new[name], old) for name, old in net.running.items()}
            on = []
            for place, m in enumerate(left):
                error = _mean_error(net, place, x, y[m], checked[m])
                if error < best[m]:
                    best[m], since[m], state[m] = error, 0, net.of(place)
                    story[m] = {"block": blocks[m], "best epoch": epoch, "error": error}
                else:                            # also when it is no number
                    since[m] += 1
                story[m] |= {"epochs": epoch, "rows fitted": len(fitted[m]), "rows checked": len(checked[m]), "seconds": round(time.monotonic() - begun, 1)}
                if since[m] < settings.patience:
                    on.append(place)
            if len(on) < len(left):
                left = [left[place] for place in on]
                if not left:
                    break
                keep = torch.tensor(on, device=device)
                net.keep(keep)
                adam.keep(keep)
    if any(not one for one in state):
        raise ValueError("a member never had an error that is a number")
    return Fitted(state, story)


def score_small(fitted: Fitted, x: torch.Tensor) -> torch.Tensor:
    """Mean of the members' outputs for stocks x days; ``x`` is features x stocks x days. Day by day, so a day alone gives the same bits as in its year."""
    net = _Small.again(fitted.state, str(x.device))
    with torch.no_grad(), repeatable():
        return torch.stack([net.forward(x[:, :, t].T.contiguous().expand(len(fitted.state), -1, -1)).mean(0) for t in range(x.shape[2])], dim=1)


# -- the GRU ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GruSettings:
    layers: int = 2
    hidden: int = 64
    rate: float = 1e-3
    batch: int = 800
    epochs: int = 200
    patience: int = 20
    cut: float = 3.0


class Bars:
    """Raw daily bars, looked at 60 sessions at a time. ``fields``: stocks x sessions in adjusted prices and shares, in the order of ``BARS``.

    A halted day has the last price and no volume. What is not known (before the listing, a gap nobody explains) is missing here and 0, the
    middle, for the net. The signal day itself always has a trade: only stocks that traded are scored.
    """

    def __init__(self, fields: Mapping[str, np.ndarray], device: str):
        self.x = torch.stack([torch.as_tensor(np.array(fields[name]), dtype=torch.float32, device=device) for name in BARS])
        self.device = device

    def windows(self, stock: torch.Tensor, day: torch.Tensor) -> torch.Tensor:
        """Rows x fields x 60 sessions, the oldest first: prices over the close of the last, volume over its volume."""
        if len(day) and int(day.min()) < LOOK_BACK - 1:
            raise ValueError("a signal without 60 sessions before it")
        x = self.x.unfold(2, LOOK_BACK, 1)[:, stock, day - (LOOK_BACK - 1)].transpose(0, 1)
        close, volume = BARS.index("close"), BARS.index("volume")
        today = x[:, close:close + 1, -1:].repeat(1, len(BARS), 1)
        today[:, volume] = x[:, volume, -1:] + EPS
        return x / today


@dataclass(frozen=True)
class Scaling:
    """Median and spread of each field and lag over the rows a member fits, and over no others."""
    middle: torch.Tensor
    spread: torch.Tensor

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.middle) / self.spread).clamp(-3, 3).nan_to_num(0.0)


def _median(x: torch.Tensor) -> torch.Tensor:
    """Of each column, the missing left out, the mean of the middle two."""
    ordered, count = torch.where(x.isfinite(), x, torch.inf).sort(0).values, x.isfinite().sum(0)
    low, high = (count - 1).clamp(min=0) // 2, count // 2
    return torch.where(count > 0, (ordered.gather(0, low[None])[0] + ordered.gather(0, high.clamp(max=len(x) - 1)[None])[0]) / 2, torch.nan)


def scaling(bars: Bars, stock: torch.Tensor, day: torch.Tensor) -> Scaling:
    middle, spread = (torch.empty((len(BARS), LOOK_BACK), device=bars.device) for _ in range(2))
    for n, name in enumerate(BARS):
        for lag in range(LOOK_BACK):             # one column at a time: together they take 1.7 GB for a million rows, and twice that to sort
            then, now = bars.x[n, stock, day - (LOOK_BACK - 1) + lag], bars.x[n if name == "volume" else BARS.index("close"), stock, day]
            column = (then / (now + EPS if name == "volume" else now))[:, None]
            middle[n, lag] = _median(column)[0]
            spread[n, lag] = (_median((column - middle[n, lag]).abs())[0] + EPS) * 1.4826
    return Scaling(middle, spread)


class _Gru(nn.Module):
    def __init__(self, settings: GruSettings):
        super().__init__()
        self.rnn = nn.GRU(len(BARS), settings.hidden, settings.layers, batch_first=True)
        self.out = nn.Linear(settings.hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.rnn(x.transpose(1, 2))[0][:, -1])[:, 0]


def fit_gru(bars: Bars, stock: torch.Tensor, day: torch.Tensor, y: torch.Tensor, rows: tuple[torch.Tensor, torch.Tensor], block: int,
            settings: GruSettings = GruSettings(), seed: int = 1) -> tuple[dict[str, torch.Tensor], dict]:
    """One member. ``stock``, ``day`` and ``y`` describe every row of the training window, ``rows`` those it fits and those it stops on. Returns what is needed to score, and how it went."""
    device, draws, begun = bars.device, _drawn(seed, block), time.monotonic()
    fitted, checked = (r.to(device) for r in rows)
    if len(fitted) < settings.batch:
        raise ValueError(f"fewer rows than a batch of {settings.batch}")
    whole = len(checked) // settings.batch * settings.batch or len(checked)          # as in the example, which leaves out the last short batch here too
    checked, y, best, since, state, story = checked[:whole], y.to(device) * SCALE, math.inf, 0, {}, {}
    own = scaling(bars, stock[fitted], day[fitted])
    with torch.random.fork_rng(devices=[]), repeatable():
        torch.manual_seed(int(torch.randint(1 << 31, (1,), generator=draws)))
        net = _Gru(settings).to(device)
        adam = torch.optim.Adam(net.parameters(), lr=settings.rate)
        for epoch in range(1, settings.epochs + 1):
            net.train()
            order = fitted[torch.randperm(len(fitted), generator=draws).to(device)]
            for take in order[:len(order) // settings.batch * settings.batch].split(settings.batch):
                adam.zero_grad()
                (net(own(bars.windows(stock[take], day[take]))) - y[take]).square().mean().backward()
                nn.utils.clip_grad_value_(net.parameters(), settings.cut)
                adam.step()
            net.eval()
            with torch.no_grad():
                error = sum(float((net(own(bars.windows(stock[part], day[part]))) - y[part]).double().square().sum()) for part in checked.split(1 << 14)) / len(checked)
            if error < best:
                best, since, state = error, 0, {name: p.detach().clone() for name, p in net.state_dict().items()}
                story = {"block": block, "best epoch": epoch, "error": error}
            else:
                since += 1
            story |= {"epochs": epoch, "rows fitted": len(fitted), "rows checked": len(checked), "seconds": round(time.monotonic() - begun, 1)}
            if since >= settings.patience:
                break
    if not state:
        raise ValueError("a member never had an error that is a number")
    return {**state, "middle": own.middle, "spread": own.spread}, story


def score_gru(fitted: Fitted, bars: Bars, days: Sequence[int], settings: GruSettings = GruSettings()) -> torch.Tensor:
    """Mean of the members' outputs for every stock on ``days``, positions in the sessions of ``bars``; day by day, as above."""
    out, every = 0.0, torch.arange(bars.x.shape[1], device=bars.device)
    with torch.no_grad(), repeatable():
        for state in fitted.state:
            net, own = _Gru(settings).to(bars.device).eval(), Scaling(state["middle"], state["spread"])
            net.load_state_dict({name: p for name, p in state.items() if name not in ("middle", "spread")})
            out = out + torch.stack([net(own(bars.windows(every, torch.full_like(every, int(t))))) for t in days], dim=1)
    return out / len(fitted.state)


__all__ = ["BARS", "BLOCKS", "Bars", "Fitted", "GRU_BLOCKS", "GruSettings", "HALVED", "LOOK_BACK", "Member", "SCALE", "SMALL_BLOCKS", "Scaling", "Settings", "fit_gru", "fit_small", "members",
           "repeatable", "scaling", "score_gru", "score_small"]
