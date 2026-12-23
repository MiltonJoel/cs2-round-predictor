"""Series math and the veto simulation (src/v3.py, src/market_eval.py)."""
import itertools

import numpy as np
import pytest

import market_eval as M
import v3

POOL = {"Ancient": .7, "Anubis": .65, "Dust2": .55, "Inferno": .5, "Mirage": .45, "Nuke": .35, "Train": .3}


def brute_force_series(ps, bo):
    """P(win a best-of-bo): play out all bo maps; whoever wins the majority is the one who got there first."""
    total = 0.0
    for outcome in itertools.product((0, 1), repeat=bo):
        if sum(outcome) > bo // 2:
            total += np.prod([p if w else 1 - p for p, w in zip(ps, outcome)])
    return total


@pytest.mark.parametrize("bo", [1, 3, 5])
@pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 0.62, 1.0])
def test_series_p_matches_brute_force(bo, p):
    assert np.isclose(M.series_p(p, bo), brute_force_series([p] * bo, bo))
    assert np.isclose(v3._series_from_p(p, bo), M.series_p(p, bo))


@pytest.mark.parametrize("bo", [1, 3, 5])
def test_veto_plays_bo_distinct_maps(bo):
    s, played = v3.veto_series(POOL, bo)
    assert len(played) == bo and len(set(played)) == bo and set(played) <= set(POOL)
    assert np.isclose(s, brute_force_series([POOL[m] for m in played], bo))


def test_veto_bans_each_teams_worst_map():
    s, played = v3.veto_series(POOL, 3)
    assert "Train" not in played  # A's worst map, banned first by A
    assert "Ancient" not in played  # A's best map, banned by B
    assert played[:2] == ["Anubis", "Nuke"]  # A picks its best remaining, B picks A's worst remaining


def test_veto_is_symmetric():
    flipped = {m: 1 - p for m, p in POOL.items()}
    s, played = v3.veto_series(POOL, 3, first=0)
    s2, played2 = v3.veto_series(flipped, 3, first=1)
    assert played == played2 and np.isclose(s, 1 - s2)


def test_veto_rejects_unsupported_formats():
    with pytest.raises(ValueError, match="Bo2"):
        v3.veto_series(POOL, 2)
    with pytest.raises(ValueError, match="at least 3 maps"):
        v3.veto_series({"Mirage": .5, "Nuke": .5}, 3)
