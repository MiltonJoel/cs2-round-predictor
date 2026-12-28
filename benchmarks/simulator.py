"""Compare simulator output and latency against a trusted local copy of d5394cf.

Run from the repository root after installing requirements-dev.txt:
    git show d5394cf:src/sim.py > /tmp/baseline.py
    OPENBLAS_NUM_THREADS=1 python benchmarks/simulator.py /tmp/baseline.py
"""
import argparse
import importlib.util
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import sim
from test_sim import model as synthetic_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Trusted Python file containing the old simulator")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("baseline", args.baseline)
    if not spec or not args.baseline.is_file():
        parser.error("Provide the path to a local baseline .py file")
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)

    model = synthetic_model.__wrapped__()  # reuse the simulator tests' deterministic fixture
    model["sigma"] = 0.75
    print(" maps   baseline   current   speedup   (median of 11 runs, exact output checks)")
    for n in (400, 2000, 10000):
        times = {baseline: [], sim: []}
        for seed in range(11):
            results = []
            # Alternate execution order and starting side to limit timing bias.
            for module in (sim, baseline) if seed % 2 else (baseline, sim):
                start = perf_counter()
                result = module.simulate(model, "Nuke", 0.3, bool(seed % 2), n=n, seed=seed)
                times[module].append(perf_counter() - start)
                results.append(result)
            np.testing.assert_array_equal(results[0].pop("loser_rounds"), results[1].pop("loser_rounds"))
            if results[0] != results[1]:
                raise AssertionError(f"Simulation summaries differ for n={n}, seed={seed}")
        old, new = (1000 * median(times[module]) for module in (baseline, sim))
        print(f"{n:5d}   {old:6.2f} ms  {new:5.2f} ms   {old/new:.2f}x")


if __name__ == "__main__":
    main()
