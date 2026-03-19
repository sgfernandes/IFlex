"""
Tests for nifva.facilities – Facility profiling.
"""

import numpy as np
import pandas as pd
import pytest

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityFlexProfile, FacilityRegistry


class TestFacilityFlexProfile:
    def test_total_flex(self):
        fac = FacilityFlexProfile(
            facility_id="F001", name="Test", bus="bus_0", naics_3="331",
            subsector="Primary Metals", peak_demand_mw=100,
            p_shed_mw=20, p_shift_mw=35, p_mod_mw=10,
        )
        assert fac.total_flex_mw == 65.0

    def test_to_dict(self):
        fac = FacilityFlexProfile(
            facility_id="F001", name="Test", bus="bus_0", naics_3="331",
            subsector="Primary Metals", peak_demand_mw=100,
        )
        d = fac.to_dict()
        assert "facility_id" in d
        assert "total_flex_mw" in d


class TestFacilityRegistry:
    def test_generate_synthetic(self):
        cfg = NIFVAConfig(seed=42)
        registry = FacilityRegistry(cfg)
        registry._generate_synthetic_facilities(n_facilities=412)

        assert registry.n_facilities == 412

    def test_facilities_at_bus(self):
        cfg = NIFVAConfig(seed=42)
        registry = FacilityRegistry(cfg)
        registry._generate_synthetic_facilities(n_facilities=100)

        # At least some bus should have facilities
        all_buses = set(f.bus for f in registry.facilities)
        for bus in all_buses:
            facs = registry.facilities_at_bus(bus)
            assert len(facs) > 0

    def test_to_dataframe(self):
        cfg = NIFVAConfig(seed=42)
        registry = FacilityRegistry(cfg)
        registry._generate_synthetic_facilities(n_facilities=50)

        df = registry.to_dataframe()
        assert len(df) == 50
        assert "peak_demand_mw" in df.columns

    def test_assign_flex_profile(self):
        cfg = NIFVAConfig()
        registry = FacilityRegistry(cfg)

        fac = FacilityFlexProfile(
            facility_id="F001", name="Test", bus="bus_0",
            naics_3="331", subsector="", peak_demand_mw=100,
        )
        fac = registry.assign_flex_profile(fac)

        assert fac.subsector == "Primary Metals"
        assert fac.p_shed_mw == 20.0  # 0.20 * 100
        assert fac.p_shift_mw == 35.0  # 0.35 * 100
        assert fac.response_min == 30
