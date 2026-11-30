from __future__ import annotations

import netCDF4
import numpy as np
import xarray as xr
from moda import DefaultNamelistModule, TimeModule, dales_simulation
from moda.Atmosphere import (
    AtmosphereModule,
    lin,
)
from moda.Atmosphere.Profile import (
    AtmosphericProfile,
    InterpolatedProfile,
    TimedAtmosphereProfile,
)
from moda.Configuration.output_modules import EasyOutputModule
from moda.Geometry.grids import GridDales
from moda.modular.time_dependent_scalars import TimeDependentScalar
from moda.Surface.surfacemodules import ConstantSurfaceTemperatureModule
from moda.vars import *


def timedep_atmosphere_case(machine_conf: dict) -> dales_simulation:
    """#TODO
    - Purpose: Construct a simulation with time-dependent atmosphere forcing entries
    - document inputs `machine_conf`; result `sim`
    [Previous docstring:
    Construct a simulation with time-dependent atmosphere forcing entries.
    ]
    """
    sim = dales_simulation("timedep_atmosphere", machine_conf)

    sim.add(DefaultNamelistModule())
    domain_info = GridDales(
        itot=16,
        jtot=16,
        kmax=60,
        xsize=160.0,
        ysize=160.0,
        kmax_soil=4,
        xlat=52.25,
        xlon=5.45,
        x0=0,
        y0=0,
        alpha=1.0,
        dz0=8.0,
    )
    sim.add(domain_info)

    atmo = AtmosphereModule()
    atmo.add(AtmosphericProfile(variable=ua, shape=lin(surf_val=1.0, ddz=1e-3)))
    atmo.add(AtmosphericProfile(variable=wa, shape=lin(surf_val=0, ddz=0)))
    atmo.add(AtmosphericProfile(variable=va, shape=lin(surf_val=0, ddz=0)))
    atmo.add(AtmosphericProfile(variable=thetal, shape=lin(surf_val=293.15, ddz=1e-2)))
    atmo.add(AtmosphericProfile(variable=qt, shape=lin(surf_val=0.01, ddz=0)))
    atmo.add(
        InterpolatedProfile(
            variable=tke,
            z=[0, 4000, 5000],
            points=[1, 1e-8, 1e-8],
        )
    )
    atmo.add(
        [
            TimedAtmosphereProfile(
                time=0.0,
                profile=AtmosphericProfile(
                    variable=dpdx, shape=lin(surf_val=1.0, ddz=1e-3)
                ),
            ),
            TimedAtmosphereProfile(
                time=30.0,
                profile=AtmosphericProfile(
                    variable=dpdx, shape=lin(surf_val=2.0, ddz=1e-3)
                ),
            ),
            TimedAtmosphereProfile(
                time=60.0,
                profile=AtmosphericProfile(
                    variable=dpdx, shape=lin(surf_val=3, ddz=1e-3)
                ),
            ),
        ]
    )

    sim.add(
        ConstantSurfaceTemperatureModule(
            thls=TimeDependentScalar(
                times=[0.0, 30.0, 60.0], values=[293.15, 294.15, 295.15]
            ),
            z0mav=0.0001,
            z0hav=0.0001,
            ps=100000,
            albedoav=0.22,
        )
    )
    sim.add(atmo)
    sim.add(TimeModule(xtime=0.0, xday=1, xyear=2025, runtime=60))

    sim.add(EasyOutputModule(output_interval=10))
    return sim


def assert_timedep_atmosphere_files_written(machine_conf) -> None:
    """#TODO
    - Purpose: Test that atmosphere time-dependent file is written correctly
    - document inputs `machine_conf`
    [Previous docstring:
    Test that atmosphere time-dependent file is written correctly.
    ]
    """

    sim = timedep_atmosphere_case(machine_conf("timedep_atmosphere_files"))
    sim.sim_preprocessing_pipeline()

    timedep_files = list(sim.output_path.glob("input/forcings.*.nc"))
    assert len(timedep_files) == 1, (
        f"Expected 1 timedep atmosphere file, found {len(timedep_files)}"
    )
    with xr.open_dataset(timedep_files[0]) as ds:
        assert "zh" in ds.dims
        assert "time" in ds.dims
        np.testing.assert_array_equal(ds["time"], [0.0, 30.0, 60.0])
        np.testing.assert_allclose(ds["thlsurf_timedep"], [293.15, 294.15, 295.15])
    with netCDF4.Dataset(timedep_files[0], "r") as ds:
        assert "zh" in ds.dimensions
        assert "time" in ds.dimensions
        assert len(ds.dimensions["time"]) == 3
        assert "time" in ds.variables
        assert "dpdx_ls_timedep" in ds.variables
        assert "thlsurf_timedep" in ds.variables
        assert ds.variables["dpdx_ls_timedep"].dimensions == ("zh", "time")
        assert ds.variables["thlsurf_timedep"].dimensions == ("time",)
    assert sim.nml["PHYSICS"]["ntimedep"] == 3


def test_timedep_atmosphere_files_written(machine_conf) -> None:
    """#TODO
    - Purpose: Preprocessing writes one time-dependent forcing NetCDF with expected dimensions and variables
    - document inputs `machine_conf`
    [Previous docstring:
    Preprocessing writes one time-dependent forcing NetCDF with expected dimensions and variables.
    ]
    """
    assert_timedep_atmosphere_files_written(machine_conf)
