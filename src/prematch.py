"""Pre-match map-winner model: P(team A wins map M) from strictly prior matches.

    python3 src/prematch.py train            # build features, fit, calibrate, report, save models/prematch.pkl
    python3 src/prematch.py predict "Team Vitality" "Team Spirit" Mirage 2026-07-01
"""
import math, pickle, sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW = Path(__file__).resolve().parent.parent / "data/raw"
MODEL = Path(__file__).resolve().parent.parent / "models/prematch.pkl"
VAL_START, SELECT_START, TEST_START = "2025-07-01", "2025-10-01", "2026-01-01"
BURN_IN_END = "2024-01-15"  # ponytail: per-map rows start 2023-10-25; drop ~3 months from training while Elo settles
K, K_MAP, FORM_N, PLAYER_N = 32, 32, 10, 20
STATS = ["kills", "deaths", "adr", "kast"]


def load(raw=RAW):
    tiers = pd.concat([pd.read_csv(raw / f"cs2_tier{t}_games.csv", usecols=["game_id", "is_total"]).assign(tier=t)
                       for t in (1, 2, 3)])
    tiers = tiers[~tiers.is_total].drop_duplicates("game_id")[["game_id", "tier"]]
    d = pd.read_csv(raw / "cs2_all_tiers_games.csv", low_memory=False)
    d = d[~d.is_total].dropna(subset=["map_name", "score1_game", "score2_game"])
    # team1_win is the SERIES winner repeated on every map row; the map winner comes from the score.
    d = d[(d[["score1_game", "score2_game"]].max(axis=1) >= 13) & (d.score1_game != d.score2_game)]
    d["y"] = (d.score1_game > d.score2_game).astype(int)
    d["datetime"] = pd.to_datetime(d.datetime)
    # team*_id is a per-match entry id (Vitality has 135 of them); the name is the stable team key.
    d["team1_id"], d["team2_id"] = d.team1, d.team2
    d = d.merge(tiers, on="game_id", how="left")
    return d.sort_values(["datetime", "match_id", "game_id"]).reset_index(drop=True)


def elo_p(diff):
    return 1 / (1 + 10 ** (-diff / 400))


class State:
    """Everything known about teams/players up to some point in time."""

    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.map_elo = defaultdict(lambda: 1500.0)  # (team, map)
        self.form = defaultdict(lambda: deque(maxlen=FORM_N))  # team -> (win, round_diff)
        self.player = defaultdict(lambda: deque(maxlen=PLAYER_N))  # player -> (k, d, adr, kast)
        self.lineup = {}  # team -> last lineup
        self.last = {}  # team -> last match datetime
        self.n = defaultdict(int)
        self.n_map = defaultdict(int)
        self.h2h = defaultdict(list)  # (a, b) sorted -> winners

    def side(self, t, m, lineup, when):
        f = list(self.form[t])
        ps = [np.array(self.player[p]) for p in lineup if p in self.player and self.player[p]]
        ps = np.concatenate(ps) if ps else None
        prev = self.lineup.get(t, [])
        return {
            "elo": self.elo[t], "map_elo": self.map_elo[(t, m)],
            "form": np.mean([w for w, _ in f]) if f else np.nan,
            "rdiff": np.mean([r for _, r in f]) if f else np.nan,
            "kd": ps[:, 0].sum() / max(ps[:, 1].sum(), 1) if ps is not None else np.nan,
            "adr": ps[:, 2].mean() if ps is not None else np.nan,
            "kast": ps[:, 3].mean() if ps is not None else np.nan,
            "rest": (when - self.last[t]).days if t in self.last else np.nan,
            "exp": math.log1p(self.n[t]), "map_exp": math.log1p(self.n_map[(t, m)]),
            "stable": len(set(lineup) & set(prev)) if prev else np.nan,
        }

    def features(self, a, b, m, when, la=None, lb=None):
        la = la or self.lineup.get(a, [])  # no lineup in the row (e.g. Liquipedia) -> last known one
        lb = lb or self.lineup.get(b, [])
        sa, sb = self.side(a, m, la, when), self.side(b, m, lb, when)
        f = {k: sa[k] - sb[k] for k in sa}
        h = self.h2h[tuple(sorted((a, b)))]
        f["h2h_n"] = math.log1p(len(h))
        f["h2h"] = (np.mean([w == a for w in h]) - 0.5) if h else 0.0
        return f

    def update(self, r, la, lb):
        a, b, m, y = r.team1_id, r.team2_id, r.map_name, r.y
        for key, store, k in (((a, b), self.elo, K), (((a, m), (b, m)), self.map_elo, K_MAP)):
            ka, kb = key
            delta = k * (y - elo_p(store[ka] - store[kb]))
            store[ka] += delta
            store[kb] -= delta
        rd = r.score1_game - r.score2_game
        self.form[a].append((y, rd))
        self.form[b].append((1 - y, -rd))
        self.h2h[tuple(sorted((a, b)))].append(a if y else b)
        for t in (a, b):
            self.n[t] += 1
            self.n_map[(t, m)] += 1
            self.last[t] = r.datetime
        for team in ("team1", "team2"):
            # Read stats by roster slot: a missing id in slot 2 must not shift slot 3's stats onto player 2.
            for p, s in slot_stats(r, team):
                self.player[p].append(s)
        if la:
            self.lineup[a] = la
        if lb:
            self.lineup[b] = lb


def lineups(r):
    get = lambda t: [p for p in (getattr(r, f"{t}_player{i}_id", None) for i in range(1, 6)) if not pd.isna(p)]
    return get("team1"), get("team2")


def slot_stats(r, team):
    """[(player id, [kills, deaths, adr, kast])] for the slots of `team` that have an id and complete stats."""
    out = []
    for i in range(1, 6):
        p = getattr(r, f"{team}_player{i}_id", None)
        if p is None or pd.isna(p):
            continue
        s = [getattr(r, f"{team}_player{i}_{x}", np.nan) for x in STATS]
        if not any(pd.isna(s)):
            out.append((p, s))
    return out


def resolve(names, team):
    """Exact team name used in the data for `team` (case-insensitive), or a clear error with close matches."""
    known = {str(t).lower(): t for t in pd.Series(list(names)).dropna()}
    if team.lower() in known:
        return known[team.lower()]
    import difflib
    close = difflib.get_close_matches(team.lower(), list(known), n=5, cutoff=0.6)
    hint = f" Did you mean: {', '.join(repr(known[c]) for c in close)}?" if close else ""
    raise SystemExit(f"Unknown team {team!r}: no map in the data has this exact name.{hint}")


def build(d, until=None, state=None):
    """Replay maps in time order. Features for every map in a match use only state from before that match."""
    st, rows, idx = state or State(), [], []
    for _, g in d.groupby(["datetime", "match_id"], sort=True, dropna=False):
        if until is not None and g.datetime.iloc[0] >= until:
            break
        rs = list(g.itertuples())
        for r in rs:
            la, lb = lineups(r)
            rows.append(st.features(r.team1_id, r.team2_id, r.map_name, r.datetime, la, lb))
        idx += list(g.index)
        for r in rs:
            st.update(r, *lineups(r))
    return st, aligned(rows, idx, d)


def aligned(rows, idx, d):
    """Feature rows labelled with the index of the map they belong to, in the order of `d` (callers mix
    label-based and positional masks, so the order must match `d` even if `d` was not sorted by match)."""
    F = pd.DataFrame(rows, index=pd.Index(idx, name=d.index.name))
    return F.reindex(d.index[d.index.isin(idx)])


DIFF = ["elo", "map_elo", "form", "rdiff", "kd", "adr", "kast", "rest", "exp", "map_exp", "stable", "h2h"]
CTX = ["h2h_n", "tier", "bestOf"]  # orientation-invariant


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(cal, p):
    return cal.predict_proba(logit(p)[:, None])[:, 1]


def symmetrize(X, y):
    flip = X.copy()
    flip[DIFF] = -flip[DIFF]
    return pd.concat([X, flip]), np.concatenate([y, 1 - y])


def sym_proba(model, X):
    flip = X.copy()
    flip[DIFF] = -flip[DIFF]
    return (model.predict_proba(X)[:, 1] + 1 - model.predict_proba(flip)[:, 1]) / 2


def report(name, y, p):
    return {"model": name, "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p), "acc": accuracy_score(y, p > 0.5), "n": len(y)}


def reliability(y, p, bins=10):
    b = pd.cut(p, np.linspace(0, 1, bins + 1), include_lowest=True)
    return pd.DataFrame({"p": p, "y": y}).groupby(b, observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"),
                                                                        win_rate=("y", "mean"))


def select_model(y, probabilities):
    """Select on unrounded validation loss. The coin flip is a reporting baseline only."""
    losses = {name: log_loss(y, p, labels=[0, 1])
              for name, p in probabilities.items() if name != "coin flip"}
    return min(losses, key=losses.get)


def train():
    d = load()
    _, F = build(d)
    X = F.assign(tier=d.tier, bestOf=d.bestOf)[DIFF + CTX]
    y = d.y.values
    tr = (d.datetime >= BURN_IN_END) & (d.datetime < VAL_START)
    ca = (d.datetime >= VAL_START) & (d.datetime < SELECT_START)
    va = (d.datetime >= SELECT_START) & (d.datetime < TEST_START)
    te = d.datetime >= TEST_START
    if not all(mask.any() for mask in (tr, ca, va, te)):
        raise ValueError("Expected data in each training, calibration, selection and test period")
    print(f"maps: {len(d)}  train {tr.sum()}  calibration {ca.sum()}  val {va.sum()}  test {te.sum()}  "
          f"({d.datetime.min():%Y-%m-%d} .. {d.datetime.max():%Y-%m-%d})")

    Xs, ys = symmetrize(X[tr], y[tr])
    logreg = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Xs.fillna(0), ys)
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50,
                                         l2_regularization=1.0, random_state=0).fit(Xs, ys)

    preds = {
        "coin flip": lambda Z: np.full(len(Z), 0.5),
        "elo only": lambda Z: elo_p(Z.elo.values),
        "elo+map elo": lambda Z: elo_p(Z.elo.values + Z.map_elo.values),
        "logreg": lambda Z: sym_proba(logreg, Z.fillna(0)),
        "gbm": lambda Z: sym_proba(gbm, Z),
    }
    # Platt-scale before selection: one slope on the logit, no intercept, so P(A)+P(B)=1 still holds.
    # (Isotonic overfit the 1.5k validation maps and raised test log loss.)
    cal = {}
    validation = {name: f(X[va]) for name, f in preds.items()}
    for name in ("logreg", "gbm"):
        lv = logit(preds[name](X[ca]))
        cal[name] = LogisticRegression(fit_intercept=False).fit(np.r_[lv, -lv][:, None], np.r_[y[ca], 1 - y[ca]])
        validation[name + " +platt"] = calibrate(cal[name], validation[name])
    best = select_model(y[va], validation)
    print(f"Selected on validation log loss: {best}")

    res, test_p = [], {}
    for name, f in preds.items():
        test_p[name] = f(X[te])
        res.append(report(name, y[te], test_p[name]))
        if name in cal:
            test_p[name + " +platt"] = calibrate(cal[name], test_p[name])
            res.append(report(name + " +platt", y[te], test_p[name + " +platt"]))
    res = pd.DataFrame(res).set_index("model").round(4)
    print("\nTest period", TEST_START, "onward:\n", res.to_string())
    print(f"\nReliability ({best}, test):\n", reliability(y[te], test_p[best]).round(3).to_string())
    print("\nSlot check: mean P(team1) on test =", round(test_p[best].mean(), 3), " actual team1 rate =",
          round(y[te].mean(), 3))

    MODEL.parent.mkdir(exist_ok=True)
    with open(MODEL, "wb") as f:
        pickle.dump({"logreg": logreg, "gbm": gbm, "cal": cal, "best": best, "test_start": TEST_START}, f)
    return res


def predict(team_a, team_b, map_name, date):
    """P(team_a wins map_name), using every map played before `date` and the teams' last known lineups."""
    date = pd.Timestamp(date)
    d = load()
    history = d[d.datetime < date]
    names = pd.concat([history.team1, history.team2])
    a, b = resolve(names, team_a), resolve(names, team_b)
    if a == b:
        raise SystemExit("Choose two different teams.")
    maps = {str(m).casefold(): m for m in history.map_name.unique()}
    key = map_name.strip().casefold()
    if key not in maps:
        raise SystemExit(f"Unknown map {map_name!r} before {date.date()}. Available: {', '.join(sorted(maps))}")
    m = load_model(MODEL, "python3 src/prematch.py train")
    if date < pd.Timestamp(m.get("test_start", TEST_START)):
        raise SystemExit("Prediction date overlaps model training or validation. Use a later date or an earlier model.")
    st, _ = build(history)
    # The upcoming event tier is unknown. Use the latest known tier involving either team,
    # so reversing the matchup keeps the event context unchanged.
    involved = history.team1_id.isin([a, b]) | history.team2_id.isin([a, b])
    tiers = history.loc[involved, "tier"].dropna()
    X = pd.DataFrame([st.features(a, b, maps[key], date)]).assign(
        tier=tiers.iloc[-1] if len(tiers) else 1, bestOf=3)[DIFF + CTX]
    name = m["best"].replace(" +platt", "")
    if name == "elo only":  # a baseline can win on validation on a small data refresh; it has no fitted model
        p = elo_p(X.elo.values)
    elif name == "elo+map elo":
        p = elo_p(X.elo.values + X.map_elo.values)
    else:
        p = sym_proba(m[name], X.fillna(0) if name == "logreg" else X)
    if m["best"].endswith("+platt"):
        p = calibrate(m["cal"][name], p)
    return {team_a: float(p[0]), team_b: float(1 - p[0])}


def load_model(path, how):
    """Unpickle a trained model, or stop with the command that creates it."""
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Train it first: {how}")
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    pm_flag = "--polymarket" in sys.argv  # also print the Polymarket price for this exact match
    if pm_flag:
        sys.argv.remove("--polymarket")
    if sys.argv[1:2] == ["train"]:
        train()
    elif sys.argv[1:2] == ["predict"] and len(sys.argv) == 6:
        print(predict(*sys.argv[2:6]))
        if pm_flag:
            import polymarket
            polymarket.show(sys.argv[2], sys.argv[3], sys.argv[5])
    else:
        raise SystemExit(__doc__)
