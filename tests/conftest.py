"""Shared fixtures. Scripts in src/ import each other by bare name, so src/ goes on sys.path."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

TEAMS = ["Alpha", "Bravo", "Charlie", "Delta"]
MAPS = ["Mirage", "Inferno", "Nuke"]


def synthetic_maps(n_matches=60, seed=0):
    """Kaggle-shaped per-map rows (the columns prematch.State reads), already sorted like prematch.load()."""
    rng = np.random.default_rng(seed)
    strength = {t: s for t, s in zip(TEAMS, (1.0, 0.5, 0.0, -0.5))}
    rows, start = [], pd.Timestamp("2025-01-01")
    for mid in range(n_matches):
        a, b = rng.choice(TEAMS, 2, replace=False)
        when = start + pd.Timedelta(days=int(mid * 2))
        for k, m in enumerate(rng.choice(MAPS, 2, replace=False), 1):
            win = rng.random() < 1 / (1 + np.exp(-(strength[a] - strength[b])))
            loser = int(rng.integers(3, 12))
            r = {"match_id": 1000 + mid, "game_id": 10000 + 10 * mid + k, "datetime": when, "map_name": m,
                 "team1": a, "team2": b, "team1_id": a, "team2_id": b, "tier": 1, "bestOf": 3,
                 "score1_game": 13 if win else loser, "score2_game": loser if win else 13, "y": int(win)}
            for s, t in ((1, a), (2, b)):
                for i in range(1, 6):
                    r[f"team{s}_player{i}_id"] = f"{t}-p{i}"
                    r[f"team{s}_player{i}_kills"] = float(rng.integers(5, 30))
                    r[f"team{s}_player{i}_deaths"] = float(rng.integers(5, 30))
                    r[f"team{s}_player{i}_adr"] = float(rng.uniform(40, 110))
                    r[f"team{s}_player{i}_kast"] = float(rng.uniform(50, 90))
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["datetime", "match_id", "game_id"]).reset_index(drop=True)


@pytest.fixture
def maps():
    return synthetic_maps()
