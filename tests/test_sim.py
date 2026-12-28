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


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_invalid_batch_size(model, n):
    with pytest.raises(ValueError, match="positive integer"):
        sim.simulate(model, "Nuke", 0, n=n)


def test_invalid_starting_side(model):
    with pytest.raises(ValueError, match="boolean"):
        sim.simulate(model, "Nuke", 0, a_ct_first="B")
    with pytest.raises(ValueError, match="A or B"):
        sim.cli("Alpha", "Bravo", "Nuke", "2026-01-01", ct="Z")


def test_seventh_overtime_is_played(model, monkeypatch):
    # CT always wins through 30-30. A starts the seventh OT on T and wins four straight.
    probabilities = iter([1.] * 60 + [0., 0., 0., 1.])
    monkeypatch.setattr(sim, "round_probability", lambda *args: next(probabilities))
    out = sim.simulate(model, "Nuke", 0, n=1)
    assert out["scorelines"] == {"34-30": 1.}
    assert out["p_win"] == 1.


def test_nonterminating_overtime_is_reported(model, monkeypatch):
    monkeypatch.setattr(sim, "round_probability", lambda *args: 1.)
    with pytest.raises(RuntimeError, match="Unresolved"):
        sim.simulate(model, "Nuke", 0, n=1)


def test_fast_predictions_match_fitted_estimators(model):
    rng = np.random.default_rng(16)
    x = rng.normal(size=(300, 4 + len(sim.MAPS)))
    rm = LogisticRegression().fit(x, rng.integers(0, 2, size=len(x)))
    ct, t = rng.uniform(0, 6000, (2, 50))
    strength = rng.normal(size=len(ct))
    for m in [*sim.MAPS, "Unknown"]:
        for pistol, ot in [(True, False), (False, False), (False, True)]:
            features = sim.x_round(ct, t, pistol, ot, m, strength)
            actual = sim.round_probability(rm, ct, t, pistol, ot, m, strength)
            np.testing.assert_allclose(actual, rm.predict_proba(features)[:, 1], atol=1e-14, rtol=0)

    won = rng.random(len(ct)) < 0.5
    losses = np.full(len(ct), 2)  # neutral loss bonus
    res = ct + t
    for side in ("ct", "t"):
        expected = model["trans"][side].predict(np.column_stack([res - ct, ct * won, won]))
        actual = sim.next_res(model, side, res, ct, won, losses)
        np.testing.assert_allclose(actual, expected.clip(0, 22000), atol=1e-10, rtol=0)


def test_cli_only_resolves_teams_and_maps_before_prediction(maps, monkeypatch):
    maps.loc[maps.index[-1], ["team1", "map_name"]] = ["Latecomer", "FutureMap"]
    monkeypatch.setattr(sim.O, "v2_history", lambda: maps)
    monkeypatch.setattr(sim.P, "load_model", lambda *args: {})
    cutoff = maps.datetime.iloc[-1]
    with pytest.raises(SystemExit, match="Unknown team"):
        sim.cli("Latecomer", "Bravo", "Nuke", cutoff)
    with pytest.raises(SystemExit, match="Unknown map"):
        sim.cli("Alpha", "Bravo", "FutureMap", cutoff)
    with pytest.raises(SystemExit, match="different teams"):
        sim.cli("Alpha", "ALPHA", "Nuke", cutoff)
    with pytest.raises(SystemExit, match="training"):
        sim.cli("Alpha", "Bravo", "nUkE", cutoff)


def test_demo_strength_requires_a_unique_score_match(monkeypatch):
    import pandas as pd

    hist = pd.DataFrame(dict(team1=["A", "A"], team2=["B", "B"], map_name=["Nuke", "Nuke"],
                             score1_game=[13, 13], score2_game=[7, 8]))
    rounds = pd.DataFrame(dict(file="demo", ct_team="B", t_team="A", map="Nuke", winner=["A"]*13 + ["B"]*7))
    monkeypatch.setattr(sim.O, "v2_history", lambda: hist)
    monkeypatch.setattr(sim.O, "features", lambda d: d)
    monkeypatch.setattr(sim.P, "load_model", lambda *args: {"logreg": None})
    monkeypatch.setattr(sim.P, "sym_proba", lambda *args: [.8, .6])
    assert sim.prematch_strength(rounds)["demo"] == pytest.approx(np.log(.2 / .8))
    for scores in ([7, 7], [9, 8]):
        hist["score2_game"] = scores
        assert sim.prematch_strength(rounds) == {}
