# Dales input case generator
This repository contains the `moda` Python package, which generates complete DALES input cases (except for the DALES binary) using a composable Python API.

<!-- Cases are defined in Python using the `dales_simulation` class and configuration modules (grid, atmosphere, surface/LSM, radiation, timing, etc.).
Start with the [documentation guide](docs/index.rst). Build the HTML site with
`sphinx-build -E -b html docs docs/_build/html`. -->

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repository root:

```shell
uv sync --locked
uv run --locked python sample_case.py
uv run --locked pytest
```

uv downloads the Python version pinned in `.python-version` and creates an isolated `.venv`; no Conda environment is needed. Select `.venv/bin/python` as the interpreter in VS Code. The lockfile records exact direct and transitive Python dependencies; commit `pyproject.toml`, `.python-version`, and `uv.lock` together. Native operating-system libraries, external datasets, credentials, and the DALES executable are not managed by the lockfile.

Use `uv add PACKAGE` or `uv add --dev PACKAGE` to add dependencies, `uv remove PACKAGE` to remove them, and `uv lock --upgrade` to update versions within the declared constraints. Run `uv sync --locked` after pulling changes. To produce a pip-compatible requirements file when needed, run `uv export --locked --no-dev --no-emit-project -o requirements.txt`.

Tests marked `run_dales`, including the DALES nesting doctest, build or reuse a double-precision executable through `dales-build-helpers`. The default revision is `self/docker_with_imex` from `https://github.com/Xetalim/dales.git`. Git, CMake, Make, an MPI Fortran toolchain, and DALES build dependencies are required. Use `uv run --locked pytest -m run_dales --dales-revision origin/dev` to select another revision; `--dales-self-repo` and `--dales-build-cache` override the `self` remote and test build cache. Individual tests can use `@pytest.mark.dales_revision("origin/dev")`. Use `-m 'not run_dales'` for tests that do not execute DALES.

<!-- Case scripts can be run from any directory. Bundled job and input templates are read from the installed package, while logs are written under `logs/` in the current working directory. -->

## Usage
Use ``MachineConfig`` directly, or load a legacy YAML file:

```python
from moda import LoggingConfig, MachineConfig, setup_logging

machine_conf = MachineConfig(output_path="./generated_cases", dales_exec="/path/to/dales", numcores=4)
# Alternatively: machine_conf = MachineConfig.from_yaml("machine_conf.yaml")
setup_logging(LoggingConfig(level="INFO", log_file="logs/app.log"))  # optional
```

Importing `moda` does not configure logging. Use Python's `logging` module or the
typed helper above, which configures only the `moda` logger. To apply an existing
logging YAML file, call `setup_logging(config_path="logging.yaml")`; it may
configure application-wide logging. Legacy machine configuration dictionaries
are accepted, but unknown keys are rejected.

1. Edit `machine_conf.yaml` to point to your DALES source and DALES binary. The `case_conf.BASE_OUTPUT_PATH` entry controls where generated cases are written. Tildes (~) do not work in this path (at least on my device).
2. In Python, load `machine_conf.yaml`, construct a `dales_simulation`, add modules, and run the preprocessing pipeline, for example:

   ```python
   import numpy as np
   import pytest
   import yaml
   from pyproj import CRS, Transformer

   from moda import DefaultNamelistModule, TimeModule, dales_simulation
   from moda.Atmosphere import (
      AtmosphereModule,
      AtmosphericProfile,
      InterpolatedProfile,
      lin,
   )
   from moda.Configuration.output_modules import (
      ColumnStatisticsOutputModule,
      VirtualMeasurementOutputModule,
      TimestatModule,
      StatsModule,
      FielddumpModule,
   )
   from moda.Geometry.grids import GridDales
   from moda.Geometry.masks import AllMask, RectangleIdxMask
   from moda.IBM import FromAHN, FromGlobalDEM, IBMModifications, IBMPostProcessing
   from moda.IBM import ibm_data_sources as ibm_module
   from moda.IBM.ibm import IBMModification, IBMModule
   from moda.modular.serialize_deserialize import _deserialize_dataclass, asdict_user_set
   from moda.Radiation.radiation import RadiationModule
   from moda.Surface.LSM import LandUseSet
   from moda.Surface.LSM.lsm_module import LSMModule
   from moda.Surface.LSM.lsm_sources.lu_modifications import LandUseModification
   from moda.Surface.LSM.lsm_sources.modular_temps_moisture import (
      UniformSkinTemperature,
      UniformSoilMoisture,
      UniformSoilTemperature,
   )
   from moda.Surface.surfacemodules import ConstantSurfaceTemperatureModule
   from moda.vars import *

   with open("machine_conf.yaml") as f:
	   machine_conf = yaml.safe_load(f)

    center_x, center_y = 85270.024211, 446047.945184
    rd_crs = CRS.from_epsg(28992)
    longitude, latitude = Transformer.from_crs(
        rd_crs, "EPSG:4326", always_xy=True
    ).transform(center_x, center_y)

    sim = dales_simulation("IBM_delft", machine_conf)
    sim.add(DefaultNamelistModule())
    sim.add(
        GridDales(
            itot=128,
            jtot=128,
            kmax=64,
            xsize=160.0,
            ysize=160.0,
            kmax_soil=4,
            xlat=latitude,
            xlon=longitude,
            x0=center_x - 80.0,
            y0=center_y - 80.0,
            alpha=1.0,
            dz0=5.0,
            wkt=rd_crs.to_wkt(),
        )
    )

    atmo = AtmosphereModule()
    for variable, surface_value, gradient in [
        (ua, 0.5, 1e-3),
        (va, 0.0, 0.0),
        (thetal, 293.15, 1e-2),
        (qt, 0.0, 0.0),
        (wa, 0.0, 0.0),
    ]:
        atmo.add(
            AtmosphericProfile(
                variable=variable,
                shape=lin(surf_val=surface_value, ddz=gradient),
            )
        )
    atmo.add(
        InterpolatedProfile(
            variable=tke,
            z=[0, 4000, 5000],
            points=[1, 1e-8, 1e-8],
        )
    )
    sim.add(atmo)
    sim.add(TimeModule(xday=2, xtime=12.0, xyear=2023, runtime=60))
    sim.add(RadiationModule(iradiation=2))
    sim.add(
        ConstantSurfaceTemperatureModule(
            thls=293.15,
            ps=100000,
            z0mav=0.0001,
            z0hav=0.0001,
            albedoav=0.22,
        )
    )

    ibm = IBMModule(thlibm=293.15, thlroof=293.15)
    ibm.add(FromAHN(), priority=0)
    sim.add(ibm)
    # virtualmeasurement only works with lsm atm
    # sim.add(
    #     VirtualMeasurementOutputModule(
    #         x=center_x,
    #         y=center_y,
    #         dtav=10,
    #     )
    # )
    sim.add(StatsModule(dtav=10, timeav=10, enabled=True))
    sim.add(ColumnStatisticsOutputModule(x=center_x, y=center_y))
    sim.add(FielddumpModule(dtav=10))
    sim.sim_preprocessing_pipeline() # generates the case
   ```

This will create an output directory (based on the case name and machine configuration) containing a DALES namelist, `job.001`, and all required input files.


ARCTIC TEST CASE:
   ```python
   import numpy as np
   import pytest
   import yaml
   from pyproj import CRS, Transformer

   from moda import DefaultNamelistModule, TimeModule, dales_simulation
   from moda.Atmosphere import (
      AtmosphereModule,
      AtmosphericProfile,
      InterpolatedProfile,
      lin,
   )
   from moda.Configuration.output_modules import (
      ColumnStatisticsOutputModule,
      VirtualMeasurementOutputModule,
      TimestatModule,
      StatsModule,
      FielddumpModule,
   )
   from moda.Geometry.grids import GridDales
   from moda.Geometry.masks import AllMask, RectangleIdxMask
   from moda.IBM import FromAHN, FromGlobalDEM, IBMModifications, IBMPostProcessing
   from moda.IBM import ibm_data_sources as ibm_module
   from moda.IBM.ibm import IBMModification, IBMModule
   from moda.modular.serialize_deserialize import _deserialize_dataclass, asdict_user_set
   from moda.Radiation import RRTMGRadiationModule
   from moda.Atmosphere import lin, AtmosphericProfile, TimedAtmosphericProfile, InterpolatedProfile
   import moda.vars

   with open("machine_conf.yaml") as f:
	   machine_conf = yaml.safe_load(f)
    sim = dales_simulation("IBM_delft", machine_conf)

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
    atmo.add(AtmosphericProfile(variable=moda.vars.ua, shape=lin(surf_val=1.0, ddz=1e-3)))
    atmo.add(AtmosphericProfile(variable=moda.vars.wa, shape=lin(surf_val=0, ddz=0)))
    atmo.add(AtmosphericProfile(variable=moda.vars.va, shape=lin(surf_val=0, ddz=0)))
    atmo.add(AtmosphericProfile(variable=moda.vars.thetal, shape=lin(surf_val=293.15, ddz=1e-2)))
    atmo.add(AtmosphericProfile(variable=moda.vars.qt, shape=lin(surf_val=0.01, ddz=0)))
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

    sim.add(RRTMGRadiationModule())
    sim.add(TimeModule(xtime=0.0, xday=1, xyear=2025, runtime=60))

    sim.add(StatsModule(dtav=10, timeav=10, enabled=True)) # does modgenstat
    sim.add(ColumnStatisticsOutputModule(x=center_x, y=center_y))
    sim.add(FielddumpModule(dtav=10))
    sim.sim_preprocessing_pipeline() # generates the case
   ```
<!-- 
### Public API

Start with `import moda`. Core building blocks are available directly:
`moda.dales_simulation`, `moda.GridDales`, `moda.AtmosphereModule`,
`moda.OpenBoundaryModule`, `moda.DefaultNamelistModule`, `moda.TimeModule`,
`moda.RunModule`, `moda.SurfaceModule`, and `moda.RadiationModule`.

Specialist modules and helpers live in short domain namespaces:

| Namespace | Examples |
| --- | --- |
| `moda.Atmosphere` | `AtmosphericProfile`, `lin`, `LS2DAtmosphereModule` |
| `moda.Configuration` | `StatsModule`, `FielddumpModule`, `CheckSimulationModule` |
| `moda.Surface` | `ConstantFluxesModule`, `LSM` |
| `moda.Surface.LSM` | `LandUseModification`, `LandUseModifications`, `FromLCZ`, `LandUseSet`, `UniformSoilMoisture` |
| `moda.Geometry` | `AllMask`, `RectangleRealMask`, `ExplicitArrayMask` |
| `moda.LBC` | `NestingTopology`, `Nest_in_Dales`, `Nest_in_KNMI` |
| `moda.Radiation` | `RRTMGRadiationModule`, `BackradPressureProfile` |
| `moda.Emission` | `EmissionModule`, `EmissionTracer`, `EmissionPointSource` |
| `moda.IBM` | `IBMModule`, `FromAHN`, `IBMModification` |
| `moda.vars` | `ua`, `thetal`, `qt`, `tke` |

For example, configure surface modules without importing implementation files:

```python
import moda
from moda.Surface import LSM

lsm = LSM.LSMModule(
   land_use_set=LSM.LandUseSet.IFS,
   include_slurb=True,
   deep_soil_temperature=290.0,
   building_indoor_temperature=295.0,
)
lsm.add(
   LSM.LandUseModification(
      mask=moda.Geometry.AllMask(), type="grs"
   ),
   priority=0,
)
lsm.add(LSM.FromLCZ(), priority=100)
lsm.add(LSM.SlurbModification(varname="h_bld", value=12.0), priority=200)
```

`SlurbModification` and `SlurbModifications` belong in `LSMModule` sources,
using `lsm.add(source, priority=...)`. They are also
importable from `moda.Surface.LSM.lsm_sources`. Higher priorities apply later:
a modification above `FromLCZ` (or `FromNetCDF`) overrides its morphology in
the selected geometry; a lower-priority modification supplies values that the
dataset may overwrite. Equal priorities preserve insertion order.

SLURB is integrated into `LSMModule`; there is no separate `SlurbModule`.
Set `include_slurb=True` to enable SLURB dataset morphology and
`inslurb.<exp_id>.nc` output. The default is `False`, which leaves `NAMSLURB`
untouched and writes no SLURB file. SLURB modification sources and explicit
SLURB namelist settings require `include_slurb=True`.
All former SLURB settings are direct LSM constructor arguments, including
`urban_fraction`, `urban_roughness_length`, building and street-canyon settings,
`shf_external`, and `qsws_external`. When enabled, omitted
`deep_soil_temperature` and `building_indoor_temperature` use 283.15 K and
293.15 K, respectively. Regenerate existing YAML by moving SLURB settings onto
`LSMModule`, enabling `include_slurb`, and keeping modifications in its
prioritized sources.

Top10 overlays replace fractions only where the raster contains a class mapped
by the selected land-use catalogue. Missing, unknown and out-of-extent cells
retain fractions from earlier sources, including outside the Netherlands.
Top10-specific LCZ remapping is restricted to that overlay. The optional
`fill_north_sea` setting still explicitly fills its sea mask when enabled.
SLURB dataset fields are assigned directly with
`slbCreatorClass.apply_field(name, values)`, using `(y, x)` or
`(layer, y, x)` arrays; geometric modifications remain prioritized sources.

IBM uses the same explicit source priorities as LSM:

```python
from moda import IBM

ibm = IBM.IBMModule(thlibm=293.15, thlroof=293.15)
ibm.add(IBM.FromGlobalDEM("terrain.tif"), priority=0)
ibm.add(IBM.IBMPostProcessing(IBM.FromAHN()), priority=100)
ibm.add(IBM.IBMModification(height=2.0, mode="add"), priority=200)
```

Higher priorities apply later; equal priorities preserve insertion order.
Terrain sources overlay positive cells, retaining earlier heights in holes.
Terrain readers return heights relative to their minimum elevation, without
mode subtraction or edge buffering. Wrap a source in
`IBMPostProcessing(source, zeroes_buffer=5, subtract_dem_mode=True)` to apply
the previous filtering behavior. The same wrapper accepts a list of sources:

```python
terrain = IBM.IBMPostProcessing(
   [IBM.FromGlobalDEM("terrain.tif"), IBM.FromAHN()],
   zeroes_buffer=5,
   subtract_dem_mode=True,
)
ibm.add(terrain, priority=100)
```

Wrapped sources apply in insertion order to an isolated height field, which
is normalized, optionally mode-subtracted, and buffered once for the whole
group. Positive results overlay earlier layers; zeros preserve their heights.
Wrappers can be nested and can also contain geometric sources. Move existing
`zeroes_buffer` and `subtract_dem_mode` (or AHN's `subtract_ahn_mode`) options
from terrain sources to this wrapper when updating Python or YAML cases.
`IBMModification` and `IBMModifications` are sources too, supporting `replace`,
`add`, and `subtract`. Pass a list to `add` to give multiple sources one priority.
Use `add(source, priority=...)` instead of the former `from_ahn`,
`from_global_dem`, and `ibm_modifications` constructor fields or module addition
operators. Existing IBM YAML must likewise be regenerated with prioritized sources.

Both IBM and LSM sources implement the structural `Source[Context]` protocol
from `moda.modular.sources`: `apply_source(context) -> None`. Modules validate
and sort entries, then call that method without dispatching on source types.
IBM passes its `IBMCreatorClass`; LSM passes an `LSMSourceContext` containing
the module and writer. Custom source classes can implement the same method;
register serializable dataclasses with `register_module` for YAML round-trips.

Time-dependent forcings are collected automatically by `moda.dales_simulation`.
Each module supplies its own time points; preprocessing interpolates the series
onto their combined axis, including time zero and the end of the run, sets
`ltimedep` and `ntimedep`, and writes `forcings.<exp_id>.nc`. No separate
time-dependent module is needed. The common axis must contain at least three
points. To override it, use
`moda.dales_simulation("case", machine_conf, timesteps=[0, 30, 60])`.
Explicit timesteps are retained when saving and loading simulation YAML.

Modules are constructed as detached configuration objects, without a `sim=` argument.
Configure them first, then attach and register them with `sim += module`.
The read-only `module.sim` property returns the bound simulation and raises
`RuntimeError` while detached. Configuration methods that do not access the
simulation remain usable before attachment. A module cannot be moved to another
simulation; adding the same instance again does not repeat its attachment hook.


## Changelog:
 -Allowed RTE-RRTMGP runs to be done. Added machine_conf.yaml to prevent having to edit scripts to customise.
 -Added some SLURB model input files (not yet useful) -->