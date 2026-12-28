import numpy as np
import pandas as pd
import pytest

from sim_report import EXAMPLE, report, series_interval


def test_grouped_resampling_preserves_maps_and_weights():
    # A draws two maps, B one. AB and BA must retain the 2:1 weighting.
    result = series_interval([0, 2, 4], ["A", "A", "B"], draws=2)
    # Seed 0 draws BB, then BA.
    np.testing.assert_allclose(result, np.percentile([4, 2], [2.5, 97.5]))


def test_saved_run():
    output = report(pd.read_csv(EXAMPLE))
    assert "229 maps, 102 series" in output
    assert "log loss 0.6926" in output and "log loss 0.6896" in output


def test_sparse_run():
    maps = pd.read_csv(EXAMPLE, nrows=1)
    maps["known"] = False
    assert "CI unavailable" in report(maps)
    assert "0 maps, 0 series" in report(maps)


@pytest.mark.parametrize("key,value", [("series", " "), ("p_v1", np.inf), ("p_sim", -1), ("y", 2)])
def test_invalid_inputs(key, value):
    maps = pd.read_csv(EXAMPLE, nrows=2)
    maps[key] = value
    with pytest.raises(ValueError):
        report(maps)
