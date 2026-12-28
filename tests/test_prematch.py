"""Pre-match model (src/prematch.py) on synthetic data: no look-ahead, symmetry, data loading, prediction."""
import pickle

import numpy as np
import pandas as pd
import pytest

import prematch as P
from conftest import synthetic_maps


def test_no_lookahead(maps):
    _, full = P.build(maps)
    half = maps[maps.match_id < maps.match_id.iloc[len(maps) // 2]]
    _, part = P.build(half)
    pd.testing.assert_frame_equal(full.loc[part.index], part)


def test_maps_of_one_match_share_prematch_state(maps):
    _, F = P.build(maps)
    assert (F.assign(m=maps.match_id).groupby("m").elo.nunique() == 1).all()
    assert F.elo.iloc[0] == 0  # nobody has played yet


def test_features_follow_the_rows_they_belong_to(maps):
    """Regression: build() used to label features by position, so a frame not sorted by match got shifted rows."""
    _, F = P.build(maps)
    rank = dict(zip(maps.match_id.unique(), np.random.default_rng(1).permutation(maps.match_id.nunique())))
    shuffled = maps.assign(r=maps.match_id.map(rank)).sort_values(["r", "game_id"]).drop(columns="r")
    assert not shuffled.index.equals(maps.index)
    _, G = P.build(shuffled)
    assert list(G.index) == list(shuffled.index)
    pd.testing.assert_frame_equal(G.sort_index(), F.sort_index())


def test_until_stops_before_the_date(maps):
    cut = maps.datetime.iloc[len(maps) // 2]
    st, F = P.build(maps, until=cut)
    assert len(F) == (maps.datetime < cut).sum()
    assert sum(st.n.values()) == 2 * len(F)


def test_player_stats_stay_in_their_slot():
    """Regression: a missing id in slot 2 shifted slot 3's stats onto the player in slot 2's place."""
    d = synthetic_maps(n_matches=1).head(1).copy()
    d.loc[0, "team1_player2_id"] = np.nan
    r = next(d.itertuples())
    st = P.State()
    st.update(r, *P.lineups(r))
    p3 = d.loc[0, "team1_player3_id"]
    assert list(st.player[p3][0]) == [d.loc[0, f"team1_player3_{x}"] for x in P.STATS]
    assert f"{d.loc[0, 'team1']}-p2" not in st.player and len(st.player) == 9


def test_elo_is_zero_sum(maps):
    st, _ = P.build(maps)
    assert np.isclose(sum(st.elo.values()), 1500 * len(st.elo))


def test_symmetric_probabilities(maps):
    _, F = P.build(maps)
    X = F.assign(tier=maps.tier, bestOf=maps.bestOf)[P.DIFF + P.CTX]
    Xs, ys = P.symmetrize(X, maps.y.values)
    m = P.LogisticRegression(max_iter=1000).fit(Xs.fillna(0), ys)
    p = P.sym_proba(m, X.fillna(0))
    flip = X.copy()
    flip[P.DIFF] = -flip[P.DIFF]
    assert np.allclose(p + P.sym_proba(m, flip.fillna(0)), 1)


def write_kaggle(raw, rows):
    raw.mkdir(parents=True)
    d = pd.DataFrame(rows)
    d.to_csv(raw / "cs2_all_tiers_games.csv", index=False)
    for t in (1, 2, 3):  # every map row is tier 1; tiers 2 and 3 only list the series total
        d.loc[d.is_total | (t == 1), ["game_id", "is_total"]].to_csv(raw / f"cs2_tier{t}_games.csv", index=False)


def test_load_takes_map_winner_from_score(tmp_path):
    base = {"match_id": 1, "datetime": "2025-01-01 10:00", "team1": "A", "team2": "B", "team1_win": 1}
    rows = [
        {**base, "game_id": 1, "is_total": False, "map_name": "Mirage", "score1_game": 7, "score2_game": 13},
        {**base, "game_id": 2, "is_total": False, "map_name": "Nuke", "score1_game": 13, "score2_game": 9},
        {**base, "game_id": 3, "is_total": False, "map_name": "Ancient", "score1_game": 10, "score2_game": 8},  # unfinished
        {**base, "game_id": 4, "is_total": True, "map_name": None, "score1_game": 2, "score2_game": 1},
    ]
    write_kaggle(tmp_path / "raw", rows)
    d = P.load(tmp_path / "raw")
    assert list(d.game_id) == [1, 2]
    assert list(d.y) == [0, 1]  # team1_win (series winner) is ignored
    assert list(d.tier) == [1, 1]


def test_resolve_team_names():
    names = pd.Series(["Team Vitality", "Team Spirit"])
    assert P.resolve(names, "team vitality") == "Team Vitality"
    with pytest.raises(SystemExit, match="Team Vitality"):
        P.resolve(names, "Team Vitalty")


def test_predict_with_a_baseline_as_best_model(maps, tmp_path, monkeypatch):
    """Regression: predict() crashed with KeyError when the saved 'best' model was an Elo baseline."""
    monkeypatch.setattr(P, "load", lambda: maps)
    monkeypatch.setattr(P, "MODEL", tmp_path / "prematch.pkl")
    with open(P.MODEL, "wb") as f:
        pickle.dump({"best": "elo only"}, f)
    out = P.predict("alpha", "Bravo", "Mirage", "2030-01-01")
    st, _ = P.build(maps)
    assert np.isclose(out["alpha"], P.elo_p(st.elo["Alpha"] - st.elo["Bravo"]))
    assert np.isclose(out["alpha"] + out["Bravo"], 1)


def test_predict_without_a_trained_model(maps, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "load", lambda: maps)
    monkeypatch.setattr(P, "MODEL", tmp_path / "missing.pkl")
    with pytest.raises(SystemExit, match="prematch.py train"):
        P.predict("Alpha", "Bravo", "Mirage", "2030-01-01")


def test_selection_uses_full_precision():
    # Both losses display as 0.6931, but only the second improves on a fair coin.
    y = np.array([0, 1])
    candidates = {"elo only": np.array([.5, .5]), "logreg": np.array([.49999, .50001])}
    assert P.select_model(y, candidates) == "logreg"
    assert P.select_model(y, {"coin flip": np.array([.5, .5]), "gbm": np.array([.6, .4])}) == "gbm"


def test_predict_uses_only_prior_shared_context(maps, monkeypatch):
    cut = pd.Timestamp("2026-02-01")
    maps.loc[len(maps) - 1, ["datetime", "team1", "team1_id", "team2", "team2_id", "tier"]] = [
        cut, "Alpha", "Alpha", "Future", "Future", 3]
    maps.loc[len(maps) - 2, "tier"] = 2
    a = maps.iloc[-2].team1
    b = next(t for t in maps.team1.unique() if t not in [a, maps.iloc[-2].team2, "Future"])
    monkeypatch.setattr(P, "load", lambda: maps)
    monkeypatch.setattr(P, "load_model", lambda *_: {"best": "gbm", "gbm": None})
    inputs = []

    def capture(model, X):
        inputs.append(X)
        return P.elo_p(X.map_elo.values)

    monkeypatch.setattr(P, "sym_proba", capture)
    first = P.predict(a, b, "  mIRage ", cut)
    second = P.predict(b, a, "Mirage", cut)
    assert first == pytest.approx(second)
    assert [x.tier.item() for x in inputs] == [2, 2]
    assert inputs[0].map_elo.item() != 0
    with pytest.raises(SystemExit, match="Unknown team"):
        P.predict("Future", a, "Mirage", cut)
    with pytest.raises(SystemExit, match="different teams"):
        P.predict(a, a.lower(), "Mirage", cut)
    with pytest.raises(SystemExit, match="Unknown map"):
        P.predict(a, b, "Miraeg", cut)
    with pytest.raises(SystemExit, match="overlaps"):
        P.predict(a, b, "Mirage", "2025-12-31")


def test_training_selects_only_on_fourth_quarter(tmp_path, monkeypatch):
    from threadpoolctl import threadpool_limits

    data = synthetic_maps(n_matches=210)
    monkeypatch.setattr(P, "load", lambda: data)
    monkeypatch.setattr(P, "MODEL", tmp_path / "trained.pkl")
    original = P.select_model
    seen = []

    def select(labels, candidates):
        seen.append(labels)
        return original(labels, candidates)

    monkeypatch.setattr(P, "select_model", select)
    with threadpool_limits(limits=1):
        P.train()
    expected = data.loc[(data.datetime >= "2025-10-01") & (data.datetime < "2026-01-01"), "y"]
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], expected)
    assert P.load_model(P.MODEL, "")["test_start"] == "2026-01-01"
