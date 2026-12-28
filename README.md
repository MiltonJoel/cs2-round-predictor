# CounterPredictor · CS2 match forecasting

[![CI](https://github.com/MiltonJoel/cs2-round-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/MiltonJoel/cs2-round-predictor/actions/workflows/ci.yml)

Pre-match win probabilities for professional Counter-Strike 2, built from past results, player stats and demo telemetry.

The pre-match model estimates the chance of winning a map. The Monte Carlo engine simulates individual rounds, purchases, side changes and overtime to estimate scorelines and pistol-round odds.

[Run a prediction](#usage) · [Inspect the experiments](docs/results.md) · [Benchmark the simulator](#simulator-performance)

## Reproduce a result in one minute

From the repository root, score the [saved predictions](results/sim_cloud_229_2026-10-07/per_map.csv) with Python 3.11 or 3.12. This path needs only NumPy and pandas.

```bash
python -m pip install "numpy>=1.26,<3" "pandas>=2.2,<4"
python src/sim_report.py
```

| Map winner on 229 maps from 102 series | Log loss ↓ | Brier score ↓ |
|---|---:|---:|
| Pre-match v1 | **0.6896** | **0.2470** |
| Round simulator | 0.6926 | 0.2480 |

The simulator adds scoreline estimates. Its map-winner log loss was 0.0031 higher than v1, with a paired 95% interval of **−0.0004 to +0.0077**. This sample does not establish a winner. The report resamples whole series so that maps played together stay together. Pass another run's `per_map.csv` as the first argument to compare it.

## Historical results

These separate experiments use different samples and targets. The original v1 training script used the first test period for model selection. The later frozen-model check is more informative about generalization. See [methods and limitations](docs/results.md).

| Check | Sample | Result |
|---|---|---|
| Map winner, v1 logistic regression | 1,861 maps, Jan–Jun 2026 | log loss 0.657 vs Elo-only 0.669, 60% accuracy |
| Map winner, frozen v1 on later data | Jul–Oct 2026 | log loss 0.658, 62% accuracy, still calibrated |
| Series winner vs Pinnacle closing odds | 184 series | Pinnacle 0.584, model 0.602 |
| Series winner vs Polymarket | 509 series | Polymarket 0.589, model 0.625 |
| Round model from demos | 229 maps | 64% round accuracy, log loss 0.598 |

## Simulator performance

A batch of **10,000 synthetic maps took 23.94 ms**, down from 73.17 ms on the same machine (3.06× speedup). The engine evaluates the fitted coefficients directly and removes finished maps from the active batch. All 33 seeded comparisons matched the previous outputs exactly. Ties after 60 rounds now continue into overtime instead of being scored as losses.

To repeat the benchmark after installing the development dependencies, run the following on Linux or macOS. The script loads the trusted baseline from this repository and reports median times over 11 runs per batch size. Timings depend on hardware.

```bash
git show d5394cf:src/sim.py > /tmp/baseline.py
OPENBLAS_NUM_THREADS=1 python benchmarks/simulator.py /tmp/baseline.py
```

## Project layout

```
src/            all code (run each script from the repository root)
tests/          pytest suite: leakage, symmetry, series math, simulator rules, parsers
docs/           results and experiment log, original plan, dataset notes
results/        saved simulator evaluation runs
data/           local data, not tracked by git (Kaggle, Liquipedia, demos, odds, prediction log)
models/         trained models, not tracked by git
```

| Area | Scripts |
|---|---|
| Pre-match models | `prematch.py` (v1), `oos_eval.py` (v2, out-of-sample checks), `v3.py`, `v4.py`, `recency.py` |
| Data sources | `update.py`, `liquipedia.py`, `rosters.py`, `lineup.py`, `hltv_import.py` |
| Demos and simulation | `demos.py`, `import_demos.py`, `round_model.py`, `sim.py` |
| Markets | `odds.py`, `polymarket.py`, `market_eval.py`, `market_compare.py` |

Scripts with subcommands (`prematch.py`, `oos_eval.py`, `v3.py`, `v4.py`, `recency.py`, `sim.py`, `odds.py`, `polymarket.py`) print their usage when the arguments are missing or wrong.

## Setup

Requirements: Python 3.10 to 3.13, and `bsdtar` (libarchive) if you use `import_demos.py` on `.rar`/`.zip` archives.

```
git clone https://github.com/MiltonJoel/cs2-round-predictor.git
cd cs2-round-predictor
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # add -r requirements-dev.txt for tests and lint
mkdir -p data models
```

`scikit-learn` is pinned to 1.7.2 because the models in `models/` are pickles; other versions may refuse to load them or give slightly different numbers. If you upgrade it, retrain every model you use.

### Data

Everything under `data/` and `models/` is local and ignored by git. What each script expects:

| Path | What it is | How to get it |
|---|---|---|
| `data/raw/` | Kaggle [`ektarr/counter-strike-pro-matches`](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches), the snapshot v1 was trained on | download and unzip it there |
| `data/kaggle_v5/` | the same dataset, newer version, used by v2 to v4 | `python3 src/update.py` |
| `data/liquipedia/maps_2026.csv` | Liquipedia map results through the official MediaWiki API (cached in `data/liquipedia/cache/`) | `python3 src/liquipedia.py`, then `src/update.py` keeps it fresh |
| `data/liquipedia/transfers.csv` | player transfers, for v4 | `python3 src/rosters.py` |
| `data/hltv_saved/` | HLTV pages and demos you saved by hand. Nothing here scrapes HLTV | your browser, then `src/import_demos.py` |
| `data/demos/` | parsed demos (`rounds.csv`, `players.csv`) | `python3 src/demos.py` |
| `data/odds/`, `data/polymarket/` | Pinnacle (OddsPapi) and Polymarket prices | `src/odds.py`, `src/polymarket.py` |
| `data/predictions.csv` | append-only log of v2 predictions | written by `oos_eval.py predict` |

### Configuration

| Setting | Used by | How |
|---|---|---|
| Kaggle credentials | `update.py` | only if Kaggle asks for a login: `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables, or `~/.kaggle/kaggle.json` (kagglehub's own lookup) |
| OddsPapi key | `odds.py` | `ODDSPAPI_KEY` environment variable, or the file `.oddspapi_key` in the repository root (ignored by git). Free plan: 250 requests a month, every response is cached |
| Other data folder | `sim.py` | `--data-dir DIR` reads `DIR/demos/`, `DIR/kaggle_v5/`, `DIR/liquipedia/` and `DIR/models/` instead of the defaults |

Liquipedia and Polymarket need no key. `liquipedia.py` follows the Liquipedia API terms (descriptive User-Agent, at least 2 s between requests).

## Usage

Train v1 before predicting. Retrain older pickles to use the revised selection protocol. The default split supports predictions from 2026-01-01 onward.

```
python3 src/prematch.py train                                                  # v1 -> models/prematch.pkl (~2 min)
python3 src/prematch.py predict "Team Vitality" "Team Spirit" Mirage 2026-10-07
python3 src/prematch.py predict "Team Vitality" "Team Spirit" Mirage 2026-10-07 --polymarket   # also show the market price
python3 src/oos_eval.py v2                                                      # v2 -> models/prematch_v2.pkl
python3 src/v3.py train && python3 src/v4.py train                              # v3 and v4 models
python3 src/v4.py predict "Team Vitality" "Team Spirit" 2026-10-07 Mirage      # v4: expected rosters from transfers
python3 src/sim.py eval                                                         # fit the simulator -> models/sim.pkl
python3 src/sim.py "Team Vitality" "Team Spirit" Mirage 2026-10-07 --ct A      # scorelines, pistols, per-round odds
python3 src/import_demos.py --downloads ~/Downloads                            # import newly downloaded demos
```

Team names must be written as they appear in the data (case does not matter). An unknown name stops with the closest matches, for example `Did you mean: 'Team Vitality'?`. Predicting with a model that hasn't been trained yet stops with the command that trains it.

Add `--update` to an `oos_eval.py`, `v3.py` or `v4.py` command to download fresh Kaggle and Liquipedia data first. The v2 command appends predictions to a local, editable `data/predictions.csv` log.

## Tests and lint

```
pip install -r requirements-dev.txt
pytest                  # tests on synthetic data: a few seconds, no data, models or network needed
ruff check src tests    # syntax errors, undefined names, unused imports
```

`tests/test_prematch_data.py` repeats the leakage and symmetry checks on the real Kaggle data and is skipped when `data/raw/` is missing. GitHub Actions runs lint and tests on every push to `main` and every pull request (`.github/workflows/ci.yml`).

## Which model to use

- **Map winner:** v1 (`prematch.py`) is the default. v4 is marginally better after roster changes.
- **Series without a known map:** v3's veto simulation.
- **Scorelines and round-level odds:** the simulator (`sim.py`). It does not pick winners better than v1.
- **Betting decisions:** the Polymarket or Pinnacle price is the stronger estimate; use the model as a second opinion.

## Data notes

- In the Kaggle data, `team1_win` is the series winner repeated on every map row. The map winner comes from the round score, the series winner from the `is_total` row.
- Kaggle team ids are per match, so teams are keyed by name. Player ids are stable.
- Maps within a series are sometimes missing or out of order in Kaggle; Liquipedia and demos fill the order where needed.

## License

The code is released under the [MIT License](LICENSE).
