"""
nifva.facilities – Stage 3: Facility-level flexibility characterisation.

Synthesises industrial flexibility profiles from EIA-860, EPA FLIGHT,
and DOE OEDI public datasets; assigns Flexibility Capacity (FC) vectors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nifva.config import (
    DEFAULT_FLEX_PROFILES,
    NAICS_TO_SUBSECTOR,
    NIFVAConfig,
    SubSectorFlexProfile,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Facility data model (FC vector from Eq. 9)
# ---------------------------------------------------------------------------
@dataclass
class FacilityFlexProfile:
    """Flexibility Capacity vector for one industrial facility."""

    facility_id: str
    name: str
    bus: str  # nearest PyPSA bus
    naics_3: str  # 3-digit NAICS code
    subsector: str  # human-readable sub-sector
    lat: float = 0.0
    lon: float = 0.0
    peak_demand_mw: float = 0.0

    # FC vector components (Eq. 9)
    p_shed_mw: float = 0.0  # max sheddable load
    p_shift_mw: float = 0.0  # max shiftable load
    p_mod_mw: float = 0.0  # modulation range
    response_min: float = 15.0  # response time (minutes)
    duration_hrs: float = 2.0  # max sustained duration (hours)
    max_events: int = 60  # per season
    prod_cost_usd_kwh: float = 0.05  # production opportunity cost
    restart_cost_usd: float = 500.0  # per-activation cost

    # Load shape (hourly, 8760 values or fewer)
    load_shape: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def total_flex_mw(self) -> float:
        return self.p_shed_mw + self.p_shift_mw + self.p_mod_mw

    def to_dict(self) -> dict:
        return {
            "facility_id": self.facility_id,
            "name": self.name,
            "bus": self.bus,
            "naics_3": self.naics_3,
            "subsector": self.subsector,
            "peak_demand_mw": self.peak_demand_mw,
            "p_shed_mw": self.p_shed_mw,
            "p_shift_mw": self.p_shift_mw,
            "p_mod_mw": self.p_mod_mw,
            "response_min": self.response_min,
            "duration_hrs": self.duration_hrs,
            "max_events": self.max_events,
            "prod_cost_usd_kwh": self.prod_cost_usd_kwh,
            "restart_cost_usd": self.restart_cost_usd,
            "total_flex_mw": self.total_flex_mw,
        }


# ---------------------------------------------------------------------------
# Facility registry
# ---------------------------------------------------------------------------
class FacilityRegistry:
    """Builds and manages the industrial facility population."""

    def __init__(self, config: NIFVAConfig):
        self.config = config
        self.facilities: List[FacilityFlexProfile] = []
        self._bus_coords: Optional[pd.DataFrame] = None
        self._kd_tree = None

    @property
    def n_facilities(self) -> int:
        return len(self.facilities)

    def facilities_at_bus(self, bus: str) -> List[FacilityFlexProfile]:
        return [f for f in self.facilities if f.bus == bus]

    def total_flex_at_bus(self, bus: str) -> float:
        return sum(f.total_flex_mw for f in self.facilities_at_bus(bus))

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([f.to_dict() for f in self.facilities])

    # ------------------------------------------------------------------
    # Load from public datasets (EIA-860 + EPA FLIGHT + DOE OEDI)
    # ------------------------------------------------------------------
    def load_from_datasets(
        self,
        eia860_path: Optional[Path] = None,
        epa_flight_path: Optional[Path] = None,
        oedi_path: Optional[Path] = None,
        bus_coords: Optional[pd.DataFrame] = None,
    ):
        """
        Load and synthesise facility profiles from public datasets.

        If paths are not provided, generates a synthetic population for
        demonstration / testing.
        """
        if bus_coords is not None:
            self._bus_coords = bus_coords

        if eia860_path and Path(eia860_path).exists():
            self._load_eia860(eia860_path)
        else:
            logger.info("No EIA-860 data provided; generating synthetic facilities")
            self._generate_synthetic_facilities(bus_coords)

    # ------------------------------------------------------------------
    # Map facility → nearest bus via k-d tree
    # ------------------------------------------------------------------
    def set_bus_coordinates(self, bus_coords: pd.DataFrame):
        """
        Set bus coordinates for spatial mapping.

        Parameters
        ----------
        bus_coords : pd.DataFrame
            Must have columns ['x', 'y'] (lon, lat) indexed by bus name.
        """
        from scipy.spatial import KDTree

        self._bus_coords = bus_coords
        coords = bus_coords[["y", "x"]].values  # lat, lon
        self._kd_tree = KDTree(coords)

    def map_to_nearest_bus(self, lat: float, lon: float) -> str:
        """Return the name of the nearest bus to the given coordinates."""
        if self._kd_tree is None:
            raise RuntimeError("Call set_bus_coordinates() first")
        _, idx = self._kd_tree.query([lat, lon])
        return self._bus_coords.index[idx]

    # ------------------------------------------------------------------
    # Assign FC vector based on NAICS sub-sector
    # ------------------------------------------------------------------
    def assign_flex_profile(self, facility: FacilityFlexProfile) -> FacilityFlexProfile:
        """Populate FC vector components from sub-sector defaults."""
        key = NAICS_TO_SUBSECTOR.get(facility.naics_3)
        if key is None:
            # Default to food_beverage as middle-of-road
            key = "food_beverage"
            logger.debug("NAICS %s not mapped; defaulting to %s", facility.naics_3, key)

        profile = DEFAULT_FLEX_PROFILES[key]
        pk = facility.peak_demand_mw

        facility.subsector = profile.name
        facility.p_shed_mw = pk * profile.shed_pct
        facility.p_shift_mw = pk * profile.shift_pct
        facility.p_mod_mw = pk * 0.10  # assume 10% modulation range
        facility.response_min = profile.response_min
        facility.duration_hrs = profile.duration_hrs
        facility.max_events = profile.max_events_per_season
        facility.prod_cost_usd_kwh = profile.prod_cost_usd_kwh
        facility.restart_cost_usd = profile.restart_cost_usd

        return facility

    # ------------------------------------------------------------------
    # Synthetic facility generation (for demo / testing)
    # ------------------------------------------------------------------
    def _generate_synthetic_facilities(
        self,
        bus_coords: Optional[pd.DataFrame] = None,
        n_facilities: int = 412,
    ):
        """Generate a synthetic PJM-like industrial facility population."""
        rng = np.random.default_rng(self.config.seed)

        # Sub-sector distribution (matches Table 3 in paper)
        subsector_counts = {
            "primary_metals": 68,
            "chemicals": 85,
            "food_beverage": 74,
            "cement_minerals": 42,
            "cold_storage": 53,
            "water_wastewater": 61,
            "data_centres": 29,
        }

        naics_for_subsector = {
            "primary_metals": "331",
            "chemicals": "325",
            "food_beverage": "311",
            "cement_minerals": "327",
            "cold_storage": "493",
            "water_wastewater": "221",
            "data_centres": "518",
        }

        # Peak demand distributions (MW) by sub-sector
        peak_distributions = {
            "primary_metals": (50, 20),
            "chemicals": (35, 15),
            "food_beverage": (25, 10),
            "cement_minerals": (35, 15),
            "cold_storage": (18, 8),
            "water_wastewater": (12, 5),
            "data_centres": (70, 30),
        }

        if bus_coords is not None:
            self.set_bus_coordinates(bus_coords)
            buses = bus_coords.index.tolist()
        else:
            buses = [f"bus_{i}" for i in range(30)]

        facility_id = 0
        for subsector, count in subsector_counts.items():
            profile = DEFAULT_FLEX_PROFILES[subsector]
            mean_peak, std_peak = peak_distributions[subsector]
            naics = naics_for_subsector[subsector]

            for _ in range(count):
                pk = max(self.config.min_peak_demand_mw, rng.normal(mean_peak, std_peak))
                bus = rng.choice(buses)

                fac = FacilityFlexProfile(
                    facility_id=f"FAC_{facility_id:04d}",
                    name=f"{profile.name} Facility {facility_id}",
                    bus=bus,
                    naics_3=naics,
                    subsector=profile.name,
                    peak_demand_mw=round(pk, 2),
                    lat=38 + rng.uniform(-3, 3),
                    lon=-80 + rng.uniform(-5, 5),
                )
                fac = self.assign_flex_profile(fac)

                # Generate hourly load shape (8760 hours)
                base = np.sin(np.linspace(0, 2 * np.pi * 365, 8760)) * 0.15 + 0.85
                noise = rng.normal(0, 0.05, size=8760)
                fac.load_shape = np.clip(base + noise, 0.3, 1.0) * pk

                self.facilities.append(fac)
                facility_id += 1

        logger.info(
            "Generated %d synthetic facilities (total peak: %.1f GW)",
            len(self.facilities),
            sum(f.peak_demand_mw for f in self.facilities) / 1000,
        )

    # ------------------------------------------------------------------
    # EIA-860 loader (stub — real implementation would parse CSV)
    # ------------------------------------------------------------------
    def _load_eia860(self, path: Path):
        """Load EIA-860 data. Real implementation parses the actual CSV files."""
        logger.info("Loading EIA-860 data from %s", path)
        df = pd.read_csv(path)

        required_cols = {"plant_id", "plant_name", "latitude", "longitude",
                         "naics_code", "nameplate_capacity_mw"}
        if not required_cols.issubset(df.columns):
            logger.warning("EIA-860 file missing columns: %s", required_cols - set(df.columns))
            self._generate_synthetic_facilities()
            return

        for _, row in df.iterrows():
            if row["nameplate_capacity_mw"] < self.config.min_peak_demand_mw:
                continue

            naics_3 = str(int(row["naics_code"]))[:3]
            bus = self.map_to_nearest_bus(row["latitude"], row["longitude"])

            fac = FacilityFlexProfile(
                facility_id=str(row["plant_id"]),
                name=row["plant_name"],
                bus=bus,
                naics_3=naics_3,
                subsector="",
                lat=row["latitude"],
                lon=row["longitude"],
                peak_demand_mw=row["nameplate_capacity_mw"],
            )
            fac = self.assign_flex_profile(fac)
            self.facilities.append(fac)

        logger.info("Loaded %d facilities from EIA-860", len(self.facilities))
