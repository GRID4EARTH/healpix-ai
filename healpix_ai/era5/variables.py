"""The ERA5 variables used, their ARCO-ERA5 names and their conversion.

The ocean state is the sea-surface temperature; the forcings are the
near-surface atmosphere and the surface heat fluxes.  For now the forcings
are taken from ERA5 during a forecast (the ocean answers a known
atmosphere); the same list lets every variable become a predicted state
later (``role`` is only a default, the training config chooses).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variable:
    name: str          # short name used in files and configs
    arco: str          # variable name in the ARCO-ERA5 store
    units: str         # units after conversion
    scale: float = 1.0  # multiply the ARCO value by this
    ocean: bool = False  # NaN over land in ERA5
    role: str = "forcing"  # default role: "state" or "forcing"


# ARCO-ERA5 fluxes are accumulations over the hour ending at the time stamp,
# in J m-2: divide by 3600 s to get a mean flux in W m-2 (positive downward,
# ECMWF convention).
VARIABLES: tuple[Variable, ...] = (
    Variable("sst", "sea_surface_temperature", "K", ocean=True, role="state"),
    Variable("t2m", "2m_temperature", "K"),
    Variable("u10", "10m_u_component_of_wind", "m s-1"),
    Variable("v10", "10m_v_component_of_wind", "m s-1"),
    Variable("msl", "mean_sea_level_pressure", "Pa"),
    Variable("sshf", "surface_sensible_heat_flux", "W m-2", scale=1 / 3600),
    Variable("slhf", "surface_latent_heat_flux", "W m-2", scale=1 / 3600),
    Variable("ssr", "surface_net_solar_radiation", "W m-2", scale=1 / 3600),
    Variable("str", "surface_net_thermal_radiation", "W m-2", scale=1 / 3600),
    Variable("siconc", "sea_ice_cover", "1", ocean=True),
)

OCEAN_VARIABLES = tuple(v.name for v in VARIABLES if v.ocean)
BY_NAME = {v.name: v for v in VARIABLES}
STATIC_ARCO = "land_sea_mask"
