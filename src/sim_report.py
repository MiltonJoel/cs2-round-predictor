"""Re-score held-out map predictions without loading demos or model pickles."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXAMPLE = Path(__file__).resolve().parents[1] / "results/sim_cloud_229_2026-10-07/per_map.csv"


def series_interval(delta, series, draws=2000):
    """Paired percentile bootstrap. Keep maps together and weight each map equally."""
    groups, labels = pd.factorize(np.asarray(series), sort=True)
    if len(labels) < 2:
        return None
    totals = np.bincount(groups, weights=delta)
    counts = np.bincount(groups)
    rng = np.random.default_rng(0)
    samples = []
    for start in range(0, draws, 64):
        ids = rng.integers(len(labels), size=(min(64, draws - start), len(labels)))
        samples.extend(totals[ids].sum(axis=1) / counts[ids].sum(axis=1))
    return np.percentile(samples, [2.5, 97.5])


def report(maps):
    required = {"file", "series", "y", "known", "p_sim", "p_v1"}
    missing = required.difference(maps.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if maps.empty or maps.file.duplicated().any():
        raise ValueError("Expected one row per unique map file")
    for key in ("series", "file"):
        if maps[key].isna().any() or maps[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {key} identifier")
    if not maps.y.isin([0, 1]).all() or maps.known.dtype != bool:
        raise ValueError("Expected binary y and boolean known")
    for key in ("p_sim", "p_v1"):
        if not pd.api.types.is_numeric_dtype(maps[key]) or not maps[key].between(0, 1).all():
            raise ValueError(f"Invalid probability in {key}")

    lines = []
    for name, data in (("all maps", maps), ("maps with strength", maps[maps.known])):
        lines.append(f"{name} ({len(data)} maps, {data.series.nunique()} series)")
        if data.empty:
            continue
        losses = {}
        y = data.y.to_numpy(dtype=int)
        for col in ("p_sim", "p_v1"):
            p = data[col].to_numpy(dtype=float)
            losses[col] = -np.log(np.maximum(np.where(y, p, 1 - p), 1e-6))
            lines.append(f"  {col:6s} log loss {losses[col].mean():.4f}  Brier {np.mean((p-y)**2):.4f}  "
                         f"acc {((p > .5) == y).mean():.1%}")
        delta = losses["p_sim"] - losses["p_v1"]
        ci = series_interval(delta, data.series)
        interval = "unavailable" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
        lines.append(f"  sim minus v1 log loss: {delta.mean():+.4f}, 95% series bootstrap CI {interval}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=EXAMPLE)
    args = parser.parse_args()
    try:
        print(report(pd.read_csv(args.csv)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
