from dataclasses import dataclass, field

from moda.Core.namelist import nml_field
from moda.modular.simulation_module import simulation_module
from moda.module_registry import register_module


@register_module
@dataclass
class BulkMicrophysicsSettingsModule(simulation_module):
    """#TODO
    - Purpose: Configure bulk microphysics and required tracer count
    - document fields `imicro`, `l_sb`, `nsv`, `module_name`; base contract `simulation_module`
    [Previous docstring:
    Configure bulk microphysics and required tracer count.
    ]

    >>> from tempfile import TemporaryDirectory
    >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
    >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
    >>> from moda.Configuration import BulkMicrophysicsSettingsModule
    >>> from moda.Surface import ConstantSurfaceTemperatureModule
    >>> with TemporaryDirectory() as output:
    ...     sim = dales_simulation("microphysics", MachineConfig(output_path=output))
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
    ...     _ = sim.add(BulkMicrophysicsSettingsModule())
    ...     sim.sim_preprocessing_pipeline()
    ...     print(sim.nml["NAMMICROPHYSICS"]["imicro"])
    2
    """

    imicro: int = nml_field(
        default=2,
        section="NAMMICROPHYSICS",
        key="imicro",
        required=True,
    )
    l_sb: bool = nml_field(
        default=True,
        section="NAMMICROPHYSICS",
        key="l_sb",
        required=True,
    )
    nsv: int = nml_field(
        default=2,
        section="RUN",
        key="nsv",
        required=True,
    )

    module_name: str = field(
        default="BulkMicrophysicsSettingsModule",
        init=False,
        metadata={"serialize": False},
    )


@register_module
@dataclass
class TracerSettingsModule(simulation_module):
    """#TODO
    - Purpose: Configure passive/active tracer count in RUN
    - document fields `nsv`, `module_name`; base contract `simulation_module`
    [Previous docstring:
    Configure passive/active tracer count in RUN.
    ]

    >>> from tempfile import TemporaryDirectory
    >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
    >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
    >>> from moda.Configuration import TracerSettingsModule
    >>> from moda.Surface import ConstantSurfaceTemperatureModule
    >>> with TemporaryDirectory() as output:
    ...     sim = dales_simulation("tracers", MachineConfig(output_path=output))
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
    ...     _ = sim.add(TracerSettingsModule(nsv=3))
    ...     sim.sim_preprocessing_pipeline()
    ...     print(sim.nml["RUN"]["nsv"])
    3
    """

    nsv: int = nml_field(
        default=0,
        section="RUN",
        key="nsv",
        required=True,
    )

    module_name: str = field(
        default="TracerSettingsModule", init=False, metadata={"serialize": False}
    )
