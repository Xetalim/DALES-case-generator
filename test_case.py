import numpy as np
import pytest
from moda.Surface import ConstantFluxesModule
import yaml
from pyproj import CRS, Transformer

from moda import (
    DefaultNamelistModule,
    TimeModule,
    dales_simulation,
    TimeDependentScalar,
)
from moda.Atmosphere import (
    AtmosphereModule,
    AtmosphericProfile,
    InterpolatedProfile,
    lin,
)
from moda.Configuration.output_modules import (
    TimestatModule,
    StatsModule,
    FielddumpModule,
)
from moda.Geometry.grids import GridDales
from moda.Radiation import RRTMGRadiationModule
from moda.Atmosphere import (
    lin,
    AtmosphericProfile,
    InterpolatedProfile,
    TimedAtmosphereProfile,
)
import moda.vars

with open("machine_conf.yaml") as f:
    machine_conf = yaml.safe_load(f)
sim = dales_simulation("arctic_yunpei", machine_conf)

sim.add(DefaultNamelistModule())
domain_info = GridDales(
    itot=16,
    jtot=16,
    kmax=96,
    xsize=160.0,
    ysize=160.0,
    kmax_soil=4,
    xlat=52.25,
    xlon=5.45,
    x0=0,
    y0=0,
    alpha=1.0,
    dz0=20.0,
)
sim.add(domain_info)

atmo = AtmosphereModule()
atmo.add(AtmosphericProfile(variable=moda.vars.ua, shape=lin(surf_val=1.0, ddz=1e-3)))
atmo.add(AtmosphericProfile(variable=moda.vars.wa, shape=lin(surf_val=0, ddz=0)))
atmo.add(AtmosphericProfile(variable=moda.vars.va, shape=lin(surf_val=0, ddz=0)))
atmo.add(
    InterpolatedProfile(
        variable=moda.vars.thetal, z=[0, 500, 5000], points=[293.15, 293.15, 296.15]
    )
)
atmo.add(AtmosphericProfile(variable=moda.vars.qt, shape=lin(surf_val=0.01, ddz=0)))
atmo.add(
    InterpolatedProfile(
        variable=moda.vars.tke,
        z=[0, 4000, 5000],
        points=[1, 1e-8, 1e-8],
    )
)
atmo.add(
    [
        TimedAtmosphereProfile(
            time=0.0,
            profile=AtmosphericProfile(
                variable=moda.vars.dpdx, shape=lin(surf_val=1.0, ddz=1e-3)
            ),
        ),
        TimedAtmosphereProfile(
            time=30.0,
            profile=AtmosphericProfile(
                variable=moda.vars.dpdx, shape=lin(surf_val=2.0, ddz=1e-3)
            ),
        ),
        TimedAtmosphereProfile(
            time=60.0,
            profile=AtmosphericProfile(
                variable=moda.vars.dpdx, shape=lin(surf_val=3, ddz=1e-3)
            ),
        ),
    ]
)

sim.add(
    ConstantFluxesModule(
        wqsurf=0.01,
        wtsurf=0.1,
        z0mav=0.0001,
        z0hav=0.0001,
        ps=100000,
        albedoav=0.22,
    )
)
sim.add(atmo)

sim.add(RRTMGRadiationModule())
sim.add(TimeModule(xtime=0.0, xday=1, xyear=2025, runtime=3600))

sim.add(StatsModule(dtav=10, timeav=10, enabled=True))  # does modgenstat
sim.add(FielddumpModule(dtav=60))
sim.sim_preprocessing_pipeline()  # generates the case
