import numpy as np
import pytest

from calibkit import (
    BetaCalibration,
    HistogramBinning,
    IsotonicCalibrator,
    PlattScaling,
    TemperatureScaling,
    expected_calibration_error,
    load_calibrator,
)


@pytest.fixture
def overconfident():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.3, 1.0, 20000)
    correct = rng.uniform(size=true_p.size) < true_p
    conf = true_p**0.3  # model says more than it knows
    return conf, correct.astype(int)


@pytest.mark.parametrize(
    "cls", [PlattScaling, BetaCalibration, IsotonicCalibrator, HistogramBinning]
)
def test_calibrators_reduce_ece(cls, overconfident, tmp_path):
    conf, correct = overconfident
    before = expected_calibration_error(conf, correct)
    cal = cls().fit(conf, correct)
    after = expected_calibration_error(cal.predict(conf), correct)
    assert after < before / 3
    cal.save(tmp_path / "c.json")
    np.testing.assert_allclose(
        load_calibrator(tmp_path / "c.json").predict(conf), cal.predict(conf), atol=1e-6
    )


def test_temperature_scaling_softens_overconfident_logits():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 5, 5000)
    logits = rng.normal(size=(5000, 5))
    logits[np.arange(5000), labels] += 1.0
    ts = TemperatureScaling().fit(logits * 4, labels)
    assert ts.temperature > 2
