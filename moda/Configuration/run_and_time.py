import logging
from dataclasses import dataclass, field

from moda.Core.namelist import nml_field
from moda.modular.simulation_module import simulation_module
from moda.module_registry import register_module

logger = logging.getLogger(__name__)


@register_module
@dataclass
class RunModule(simulation_module):
    """#TODO
    - Purpose: Run configuration module for DALES simulation
    - Key detail: Handles all run-related namelist parameters in the RUN section
    [Previous docstring:
    Run configuration module for DALES simulation.

        Handles all run-related namelist parameters in the RUN section.

        Args:
            sim: Parent dales_simulation instance
            iexpnr: Experiment number
            runtime: Total simulation time in seconds
            ladaptive: Allow adaptive timestepping (highly recommended)
            dtmax: Maximum timestep

    ]

            >>> from tempfile import TemporaryDirectory
            >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
            >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
            >>> from moda.Configuration import RunModule
            >>> from moda.Surface import ConstantSurfaceTemperatureModule
            >>> with TemporaryDirectory() as output:
            ...     sim = dales_simulation("run", MachineConfig(output_path=output))
            ...     _ = sim.add(DefaultNamelistModule())
            ...     _ = sim.add(GridDales(itot=16, jtot=16, kmax=20, xsize=160, ysize=160,
            ...                          kmax_soil=4, xlat=52, xlon=5, dz0=5, alpha=1))
            ...     atmosphere = AtmosphereModule()
            ...     for variable, value in ((vars.ua, 3.0), (vars.va, 0.0), (vars.thetal, 293.15),
            ...                             (vars.qt, 0.0), (vars.wa, 0.0), (vars.tke, 0.1)):
            ...         atmosphere.add(AtmosphericProfile(variable=variable, shape=lin(surf_val=value, ddz=0)))
            ...     _ = sim.add(atmosphere)
            ...     _ = sim.add(ConstantSurfaceTemperatureModule(thls=293.15, ps=100000,
            ...                                                   z0mav=0.0001, z0hav=0.0001))
            ...     _ = sim.add(TimeModule(xyear=2025, xday=1, runtime=60))
            ...     _ = sim.add(RunModule(dtmax=1.0))
            ...     sim.sim_preprocessing_pipeline()
            ...     print(sim.nml["RUN"]["dtmax"])
            1.0
    """

    iexpnr: int | None = nml_field(default=None, section="RUN", key="iexpnr")
    runtime: float | None = nml_field(default=None, section="RUN", key="runtime")
    ladaptive: bool | None = nml_field(default=None, section="RUN", key="ladaptive")
    dtmax: float | None = nml_field(default=None, section="RUN", key="dtmax")

    module_name: str = field(
        default="RunModule", init=False, metadata={"serialize": False}
    )
