"""Monte Carlo map simulator (src/sim.py): side switches and legal final scores, with a hand-made model."""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import sim


def test_overtime_sides():
    # A starts CT: regulation 2nd half on T, so OT1 opens on T, switches after 3; OT2 keeps OT1's last sides.
    a_ct = [sim.ot_a_ct(r, True) for r in range(25, 43)]
    assert a_ct == [False] * 3 + [True] * 6 + [False] * 6 + [True] * 3
    assert [sim.ot_a_ct(r, False) for r in range(25, 43)] == [not x for x in a_ct]


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    n, k = 400, 4 + len(sim.MAPS)
    X = rng.normal(size=(n, k))
    y = (X[:, 0] + X[:, 3] + rng.normal(size=n) > 0).astype(int)
    rm = LogisticRegression().fit(X, y)
    rm.coef_[:] = 0
    rm.coef_[0, 0], rm.coef_[0, 3] = 1.0, 1.0  # equipment ratio and pre-match strength only
    rm.intercept_[:] = 0
    res = np.linspace(0, 17000, 35)
    buy = {s: (res, np.clip(res * 0.8, 0, 6000)) for s in ("ct", "t")}
    trans = {}
    for s in ("ct", "t"):
        Z = rng.uniform(0, 6000, size=(200, 3))
        Z[:, 2] = rng.integers(0, 2, 200)
        trans[s] = LinearRegression().fit(Z, Z[:, 0] + 2400 + 900 * Z[:, 2])
    return {"round": rm, "buy": buy, "trans": trans, "sigma": 0.0}


def legal(score):
    a, b = (int(x) for x in score.split("-"))
    hi, lo = max(a, b), min(a, b)
    if hi == 13:
        return lo <= 11
    k = (hi - 16) // 3  # overtime number - 1
    return hi == 16 + 3 * k and 12 + 3 * k <= lo <= 14 + 3 * k


def test_simulated_scores_are_legal(model):
    out = sim.simulate(model, "Mirage", 0.0, n=3000, seed=1)
    assert out["scorelines"] and all(legal(s) for s in out["scorelines"])
    assert 0 <= out["p_win"] <= 1 and set(out["p_round"]) == set(range(1, 25))


def test_stronger_team_wins_more(model):
    lo = sim.simulate(model, "Mirage", -1.0, n=3000, seed=2)["p_win"]
    mid = sim.simulate(model, "Mirage", 0.0, n=3000, seed=2)["p_win"]
    hi = sim.simulate(model, "Mirage", 1.0, n=3000, seed=2)["p_win"]
    assert lo < mid < hi and abs(mid - 0.5) < 0.05


def test_long_overtimes_end_with_legal_scores(model):
    """Even teams with no economy edge go to overtime often; every simulated map must still finish legally."""
    flat = dict(model, buy={s: (np.array([0, 17000]), np.array([3000, 3000])) for s in ("ct", "t")})
    out = sim.simulate(flat, "Nuke", 0.0, n=5000, seed=3)
    assert all(legal(s) for s in out["scorelines"])
    assert (out["loser_rounds"] >= 12).mean() > 0.05
