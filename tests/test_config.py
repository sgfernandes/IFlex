"""
Tests for nifva.config
"""

import tempfile
from pathlib import Path

import pytest

from nifva.config import FOIWeights, NIFVAConfig, Scenario, SolverConfig


class TestFOIWeights:
    def test_default_weights_sum_to_one(self):
        w = FOIWeights()
        assert abs(w.alpha + w.beta + w.gamma + w.delta - 1.0) < 1e-6

    def test_validate_raises_on_bad_sum(self):
        w = FOIWeights(alpha=0.5, beta=0.5, gamma=0.5, delta=0.5)
        with pytest.raises(ValueError):
            w.validate()

    def test_as_array(self):
        w = FOIWeights(alpha=0.1, beta=0.2, gamma=0.3, delta=0.4)
        arr = w.as_array()
        assert len(arr) == 4
        assert abs(arr.sum() - 1.0) < 1e-6


class TestScenario:
    def test_label(self):
        s = Scenario(name="High RE", solar_addition_gw=15)
        assert s.label == "high_re"

    def test_defaults(self):
        s = Scenario(name="Base")
        assert s.solar_addition_gw == 0.0
        assert s.carbon_price_usd_per_tonne == 0.0


class TestNIFVAConfig:
    def test_default_scenarios(self):
        cfg = NIFVAConfig()
        assert len(cfg.scenarios) == 4

    def test_yaml_roundtrip(self):
        cfg = NIFVAConfig()
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            path = Path(f.name)

        cfg.to_yaml(path)
        cfg2 = NIFVAConfig.from_yaml(path)

        assert cfg2.iso_footprint == cfg.iso_footprint
        assert cfg2.base_year == cfg.base_year
        assert len(cfg2.scenarios) == len(cfg.scenarios)

        path.unlink()

    def test_validate(self):
        cfg = NIFVAConfig()
        cfg.validate()  # should not raise
