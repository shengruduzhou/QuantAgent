"""The two networks: which rows a member may see, that several members side by side are the nets one would fit alone, and that a score knows nothing of the rows beside it."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quantagent.research import hybrid_nets as nets  # noqa: E402

SMALL = nets.Settings(rate=0.003, l1=1e-5, batch=64, patience=3, epochs=8, hidden=(6, 4))
TINY = nets.GruSettings(layers=1, hidden=4, batch=32, epochs=3, patience=2)


# -- rows ---------------------------------------------------------------------------------------------

def _window(stocks=40, signals=130, seed=0, long_halts=True):
    draw, days = np.random.default_rng(seed), 1000 + 5 * np.arange(signals)
    exits = {h: np.broadcast_to(days + h + 1, (stocks, signals)) + (draw.random((stocks, signals)) < 0.1) * draw.integers(1, 20, (stocks, signals)) for h in (5, 20, 60)}
    if long_halts:
        exits[60][3, 60:70] += 200               # one stock halted for most of a year, in the fifth block
        exits[5][4, 30:34] += 25                 # late by its shortest label alone
    return days, exits, draw.random((stocks, signals)) < 0.9


def test_no_row_that_is_fitted_shares_a_day_with_a_label_of_the_block():
    days, exits, labelled = _window()
    end, parts = np.max(list(exits.values()), axis=0), np.array_split(np.arange(130), 10)
    for one in nets.members(days, exits, labelled, nets.SMALL_BLOCKS):
        held = np.zeros(3000, dtype=bool)
        for s, t in zip(*np.nonzero(one.check)):
            held[days[t] + 1:end[s, t] + 1] = True
        for s, t in zip(*np.nonzero(one.fit)):
            assert not held[days[t] + 1:end[s, t] + 1].any()
        inside = days[parts[one.block - 1]]
        used = days[one.fit.any(0)]
        assert not ((used > inside[0] - 60) & (used < inside[-1] + 60)).any()
        assert set(np.flatnonzero(one.check.any(0))) <= set(parts[one.block - 1]) and not (one.fit & one.check).any()
        near = np.ones((1, 130), dtype=int)
        tight = nets.members(days, {5: days + near}, np.ones((1, 130), bool), (one.block,))[0].fit[0]           # labels of one session: here only the 60 sessions hold rows back
        assert not tight[(days > inside[0] - 60) & (days < inside[-1] + 60)].any() and tight[(days <= inside[0] - 60) | (days >= inside[-1] + 60)].all()
        assert one.fit.sum() > 0.6 * labelled.sum()                                                    # nor is more cleared away than the text asks for
        assert not (one.fit | one.check)[~labelled].any()


def test_a_long_halt_does_not_clear_away_all_that_follows():
    days, exits, labelled = _window()
    labelled[3:5] = True
    fifth, third = nets.members(days, exits, labelled, (5, 3))
    assert not fifth.check[3, 60:65].any() and not fifth.fit[3, 52:65].any() and fifth.fit[:, 80:].sum() > 0.8 * labelled[:, 80:].sum()
    assert not third.check[4, 30:34].any() and not third.fit[4, 30:34].any()
    assert not nets.members(days, exits, labelled, (10,))[0].fit[3, 68:70].any() and fifth.fit[:, 79:].any()             # outside the block its real exit counts


def test_a_block_without_rows_is_refused():
    days, exits, labelled = _window()
    labelled[:, :13] = False
    with pytest.raises(ValueError, match="block 1 has no row"):
        nets.members(days, exits, labelled, (1,))


def test_half_the_members_are_some_of_the_same():
    assert all(set(half) < set(whole) for whole, half in nets.HALVED.items()) and [len(h) for h in nets.HALVED.values()] == [5, 3]


# -- the feed-forward net --------------------------------------------------------------------------------

def _rows(n=600, width=5, seed=0):
    draw = torch.Generator().manual_seed(seed)
    x = torch.rand(n, width, generator=draw) - 0.5
    return x, (0.5 * x[:, 0] + x[:, 1] * x[:, 2] + 0.05 * torch.randn(n, generator=draw))


def _sets(n=600):
    return [(torch.arange(0, 400), torch.arange(450, n)), (torch.arange(200, n), torch.arange(0, 150)), (torch.arange(100, n), torch.arange(0, 60))]


def _plain(x, y, fit, check, block, settings, seed=1):
    """One member in torch's own layers and optimiser."""
    g, sizes, layers = nets._drawn(seed, block), [x.shape[1], *settings.hidden, 1], []
    for a, b in zip(sizes, sizes[1:]):
        line = torch.nn.Linear(a, b, bias=b == 1)
        with torch.no_grad():
            line.weight.copy_(((torch.rand(a, b, generator=g) * 2 - 1) / a ** 0.5).T)
            if b == 1:
                line.bias.copy_((torch.rand(1, b, generator=g)[0] * 2 - 1) / a ** 0.5)
        layers += [line] if b == 1 else [line, torch.nn.BatchNorm1d(b), torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers)
    adam, best, since, kept = torch.optim.Adam(net.parameters(), lr=settings.rate), np.inf, 0, None
    for epoch in range(1, settings.epochs + 1):
        net.train()
        order = fit[torch.randperm(len(fit), generator=g)]
        for take in order[:len(order) // settings.batch * settings.batch].split(settings.batch):
            adam.zero_grad()
            loss = (net(x[take])[:, 0] - y[take] * nets.SCALE).square().mean() + settings.l1 * sum(m.weight.abs().sum() for m in net if isinstance(m, torch.nn.Linear))
            loss.backward()
            adam.step()
        net.eval()
        with torch.no_grad():
            error = float((net(x[check])[:, 0] - y[check] * nets.SCALE).square().mean())
            if error < best:
                best, since, kept, at = error, 0, net(x)[:, 0].clone(), epoch
            else:
                since += 1
        if since >= settings.patience:
            break
    return kept, best, at, epoch


@pytest.mark.parametrize("settings", [SMALL, nets.Settings(rate=0.03, l1=1e-3, batch=100, patience=1, epochs=30, hidden=(6, 4))])
def test_members_side_by_side_are_the_nets_torch_fits_alone(settings):
    x, y = _rows()
    blocks, sets = (1, 4, 9), _sets()
    got = nets.fit_small(x, y, sets, blocks, settings)
    for n, block in enumerate(blocks):
        want, error, best, last = _plain(x, y, *sets[n], block, settings)
        assert (got.story[n]["best epoch"], got.story[n]["epochs"]) == (best, last)
        np.testing.assert_allclose(got.story[n]["error"], error, rtol=1e-4)
        alone = nets.score_small(nets.Fitted([got.state[n]]), x.T[:, :, None])[:, 0]
        np.testing.assert_allclose(alone, want, atol=2e-4)
    if settings.patience == 1:
        assert len({s["epochs"] for s in got.story}) > 1, "the members are to stop at different times here"


def test_the_net_learns_a_product_that_no_line_can_have():
    x, y = _rows(4000)
    got = nets.fit_small(x[:3000], x[:3000, 1] * x[:3000, 2], [(torch.arange(2400), torch.arange(2400, 3000))], (1,), nets.Settings(0.01, 0.0, 128, 10, 60))
    score = nets.score_small(got, x[3000:].T[:, :, None])[:, 0]
    assert np.corrcoef(score, x[3000:, 1] * x[3000:, 2])[0, 1] > 0.9


def test_the_same_twice_to_the_bit():
    x, y = _rows()
    one, two = (nets.fit_small(x, y, _sets(), (1, 2, 3), SMALL) for _ in range(2))
    assert all(torch.equal(a[name], b[name]) for a, b in zip(one.state, two.state) for name in a)
    other = nets.fit_small(x, y, _sets(), (1, 2, 3), SMALL, seed=2)
    assert not torch.equal(one.state[0]["weight0"], other.state[0]["weight0"])


def test_a_score_does_not_depend_on_the_stocks_or_days_beside_it():
    """A net that normalised a layer by the batch would give a stock another score when the stocks around it change: the test year seen through its statistics."""
    x, y = _rows()
    fitted = nets.fit_small(x, y, _sets(), (1, 2, 3), SMALL)
    year = torch.rand(5, 50, 4, generator=torch.Generator().manual_seed(9)) - 0.5
    whole, other = nets.score_small(fitted, year), year.clone()
    other[:, 1:] = 7
    assert torch.allclose(nets.score_small(fitted, other)[0], whole[0], atol=1e-6)
    assert torch.equal(nets.score_small(fitted, year[:, :, 2:3])[:, 0], whole[:, 2])                   # the control on four days compares bits
    assert not torch.allclose(whole[0], whole[1])


def test_labels_a_member_may_not_use_leave_no_trace():
    x, y = _rows()
    sets, own = _sets(), y.expand(3, -1).clone()
    for m, (fit, check) in enumerate(sets):
        away = torch.ones(600, dtype=bool)
        away[fit], away[check] = False, False
        assert away.any()
        own[m, away] = 1e3 * torch.randn(int(away.sum()))
    one, two = nets.fit_small(x, y, sets, (1, 2, 3), SMALL), nets.fit_small(x, own, sets, (1, 2, 3), SMALL)
    assert all(torch.equal(a[name], b[name]) for a, b in zip(one.state, two.state) for name in a)
    own[1, sets[1][1][0]] += 1                   # but one of its own does
    assert nets.fit_small(x, own, sets, (1, 2, 3), SMALL).story[1]["error"] != one.story[1]["error"]


def test_too_few_rows_and_errors_that_are_no_numbers():
    x, y = _rows()
    with pytest.raises(ValueError, match="fewer rows"):
        nets.fit_small(x, y, [(torch.arange(10), torch.arange(20, 30))], (1,), SMALL)
    with pytest.raises(ValueError, match="never had an error"):
        nets.fit_small(x, torch.full_like(y, torch.nan), _sets()[:1], (1,), SMALL)


# -- the GRU ---------------------------------------------------------------------------------------------

def _bars(stocks=12, sessions=200, seed=0):
    draw = np.random.default_rng(seed)
    close = 10 * np.exp(np.cumsum(draw.normal(0, 0.02, (stocks, sessions)), 1))
    f = {"close": close, "volume": draw.lognormal(5, 1, (stocks, sessions)), **{n: close * draw.normal(1, 0.01, close.shape) for n in ("open", "high", "low", "vwap")}}
    f["volume"][2, 80:90] = 0                    # a halt: last price, no volume
    for name in ("open", "high", "low", "vwap"):
        f[name][2, 80:90] = close[2, 80:90]
    for x in f.values():
        x[3, :100] = np.nan                      # listed later
    return f


def _signals(stocks=12, first=60, last=190):
    stock, day = np.meshgrid(np.arange(stocks), np.arange(first, last, 5), indexing="ij")
    return torch.as_tensor(stock.ravel()), torch.as_tensor(day.ravel())


def test_the_windows_are_those_of_the_example():
    f, (stock, day) = _bars(), _signals()
    x = nets.Bars(f, "cpu").windows(stock, day)
    row = int(((stock == 2) & (day == 100)).nonzero()[0, 0])
    for n, name in enumerate(nets.BARS):         # section 5: every price over the close of the signal day
        np.testing.assert_allclose(x[row, n], f[name][2, 41:101] / f["volume" if name == "volume" else "close"][2, 100], rtol=1e-5)
        assert name in ("close", "volume") or x[row, n, -1] != 1
    assert (x[row, -1, 39:49] == 0).all() and (x[row, 0, -1] == 1) and np.allclose(x[row, -1, -1], 1)
    young = int(((stock == 3) & (day == 105)).nonzero()[0, 0])
    assert x[young, 0].isnan().sum() == 54
    with pytest.raises(ValueError, match="60 sessions"):
        nets.Bars(f, "cpu").windows(stock[:1], torch.tensor([58]))


def test_the_shape_of_the_signal_day_reaches_the_net():
    f, (stock, day) = _bars(), _signals()
    other = {name: x * (1.5 if name == "high" else 1) for name, x in f.items()}
    a, b = (nets.Bars(one, "cpu").windows(stock, day) for one in (f, other))
    high = nets.BARS.index("high")
    assert torch.allclose(b[:, high], 1.5 * a[:, high], equal_nan=True) and all(torch.equal(a[:, n].nan_to_num(), b[:, n].nan_to_num()) for n in range(6) if n != high)
    traded = torch.as_tensor(f["volume"][stock, day] > 0)
    own = nets.scaling(nets.Bars(f, "cpu"), stock[traded], day[traded])
    assert (own.spread[[n for n, name in enumerate(nets.BARS) if name in ("open", "high", "low", "vwap")], -1] > 1e-4).all()             # these differ from stock to stock on the day itself


def test_a_split_changes_nothing_in_adjusted_units():
    f, (stock, day) = _bars(), _signals()
    traded = torch.as_tensor(f["volume"][stock, day] > 0)
    stock, day = stock[traded], day[traded]
    after = {name: x * (0.5 if name != "volume" else 2.0) for name, x in f.items()}                     # another base of the adjustment
    assert torch.allclose(nets.Bars(f, "cpu").windows(stock, day), nets.Bars(after, "cpu").windows(stock, day), rtol=1e-5, equal_nan=True)


def test_the_scaling_is_the_robust_one_of_the_rows_given_and_of_no_others():
    f, (stock, day) = _bars(), _signals()
    bars, early = nets.Bars(f, "cpu"), (day < 120) & torch.as_tensor(f["volume"][stock, day] > 0)
    own = nets.scaling(bars, stock[early], day[early])
    x = bars.windows(stock[early], day[early]).numpy()
    middle = np.nanmedian(x, axis=0)
    np.testing.assert_allclose(own.middle, middle, rtol=1e-5)
    np.testing.assert_allclose(own.spread, (np.nanmedian(np.abs(x - middle), axis=0) + 1e-12) * 1.4826, rtol=1e-3, atol=1e-7)
    z = own(torch.as_tensor(x))
    assert z.abs().max() <= 3 and z.isfinite().all() and (z[:, 0, -1] == 0).all() and (z[:, -1, -1] == 0).all()
    later = {name: np.where(np.arange(200) >= 121, 9.0, v) for name, v in f.items()}
    again = nets.scaling(nets.Bars(later, "cpu"), stock[early], day[early])
    assert torch.equal(again.middle, own.middle) and torch.equal(again.spread, own.spread)


def _fit(f, y=None, seed=1, settings=TINY):
    stock, day = _signals()
    if y is None:
        y = torch.randn(len(stock), generator=torch.Generator().manual_seed(4))
    traded = torch.as_tensor(f["volume"][stock, day] > 0)
    rows = ((traded & (day < 120)).nonzero()[:, 0], (traded & (day >= 180)).nonzero()[:, 0])
    return nets.fit_gru(nets.Bars(f, "cpu"), stock, day, y, rows, 2, settings, seed), y, rows


def test_the_gru_is_fitted_from_its_own_rows_alone():
    f = _bars()
    (state, story), y, rows = _fit(f)
    assert story["rows fitted"] == len(rows[0]) and story["rows checked"] == len(rows[1])               # fewer than a batch: all of them
    other = y.clone()
    away = torch.ones(len(y), dtype=bool)
    away[rows[0]], away[rows[1]] = False, False
    other[away] = 1e3
    (again, _), _, _ = _fit(f, other)
    assert all(torch.equal(state[name], again[name]) for name in state)
    # a volume seen only by rows it stops on or may not use does not move the scaling
    late = {**f, "volume": np.where(np.arange(200) >= 125, 50 * f["volume"], f["volume"])}
    (again, _), _, _ = _fit(late)
    assert torch.equal(state["middle"], again["middle"]) and torch.equal(state["spread"], again["spread"])
    changed = {name: np.where((np.arange(200) > 190), 5 * x, x) for name, x in f.items()}               # nothing after the last signal is seen
    (again, _), _, _ = _fit(changed)
    assert all(torch.equal(state[name], again[name]) for name in state)


def test_the_gru_stops_on_the_rows_of_its_block():
    """The error that decides the best epoch is that of the block's rows: with other targets there it is another, with the parameters of the same epochs."""
    f = _bars()
    one = nets.GruSettings(layers=1, hidden=4, batch=32, epochs=1)
    (state, story), y, rows = _fit(f, settings=one)
    other = y.clone()
    other[rows[1]] += 3
    (again, moved), _, _ = _fit(f, other, settings=one)
    assert all(torch.equal(state[name], again[name]) for name in state) and moved["error"] > story["error"] + 50        # nothing is fitted on them
    stock, day = _signals()
    own = nets.Scaling(state["middle"], state["spread"])
    net = nets._Gru(one).eval()
    net.load_state_dict({name: p for name, p in state.items() if name not in ("middle", "spread")})
    with torch.no_grad():
        out = net(own(nets.Bars(f, "cpu").windows(stock[rows[1]], day[rows[1]])))
    assert story["error"] == pytest.approx(float((out - y[rows[1]] * nets.SCALE).double().square().mean()), rel=1e-6)


def test_scores_of_the_gru_day_by_day():
    f = _bars()
    (state, _), _, _ = _fit(f)
    (second, _), _, _ = _fit(f, seed=2)
    assert not torch.equal(state["rnn.weight_hh_l0"], second["rnn.weight_hh_l0"])
    both, bars = nets.Fitted([state, second]), nets.Bars(f, "cpu")
    whole = nets.score_gru(both, bars, range(150, 160), TINY)
    assert whole.shape == (12, 10) and torch.equal(nets.score_gru(both, bars, [155], TINY)[:, 0], whole[:, 5])
    torch.testing.assert_close(whole, sum(nets.score_gru(nets.Fitted([s]), bars, range(150, 160), TINY) for s in (state, second)) / 2)
    cut = nets.Bars({name: x[:, :156] for name, x in f.items()}, "cpu")
    assert torch.equal(nets.score_gru(both, cut, [155], TINY)[:, 0], whole[:, 5])


def test_the_error_is_that_of_the_target_times_the_root_of_12():
    (_, story), _, _ = _fit(_bars(), torch.full((312,), 2.0), settings=nets.GruSettings(layers=1, hidden=4, batch=32, epochs=1, rate=1e-9))
    assert 40 < story["error"] < 56              # (2 x 3.46) squared is 48, and a new net says something near 0


def test_a_signal_day_without_a_trade_is_no_error():
    f = _bars()
    x = nets.Bars(f, "cpu").windows(torch.tensor([2]), torch.tensor([85]))
    assert x.isfinite().all()


def test_the_gru_finds_a_return_in_the_bars():
    draw = np.random.default_rng(3)
    f = _bars(60, 160, 3)
    f = {name: np.nan_to_num(x, nan=10.0) for name, x in f.items()}
    stock, day = _signals(60, 60, 160)
    past = torch.as_tensor(f["close"][stock, day] / f["close"][stock, day - 20] - 1, dtype=torch.float32)
    y = past.argsort().argsort() / len(past) - 0.5 + torch.as_tensor(draw.normal(0, 0.1, len(past)), dtype=torch.float32)
    keep = torch.as_tensor(f["volume"][stock, day] > 0)
    rows = ((keep & (day < 130)).nonzero()[:, 0], (keep & (day >= 130) & (day < 145)).nonzero()[:, 0])
    settings = nets.GruSettings(layers=1, hidden=16, rate=0.01, batch=64, epochs=40, patience=8)
    state, _ = nets.fit_gru(nets.Bars(f, "cpu"), stock, day, y, rows, 2, settings)
    late = [145, 150, 155]
    score = nets.score_gru(nets.Fitted([state]), nets.Bars(f, "cpu"), late, settings)
    want = np.stack([f["close"][:, t] / f["close"][:, t - 20] - 1 for t in late], 1)
    assert np.corrcoef(score.numpy().ravel(), want.ravel())[0, 1] > 0.7
