import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Union

from moda.Core.namelist import nml_field
from moda.modular.dales_simulation import dales_simulation
from moda.modular.simulation_module import simulation_module
from moda.module_registry import register_module

if TYPE_CHECKING:
    from moda.modular.time_dependent_scalars import TimeDependentScalar

logger = logging.getLogger(__name__)


@register_module
class SurfaceModule(simulation_module):
    """#TODO
    - Purpose: Surface simulation module base class
    - document base contract `simulation_module`
    [Previous docstring:
    Surface simulation module base class.
    ]
    """

    def _initialize_from_sim(self, sim: dales_simulation) -> None:
        sim.has_surface_module = True


@register_module
@dataclass
class ConstantFluxesModule(SurfaceModule):
    """#TODO
    - Purpose: Constant heat and moisture fluxes without shear stress (isurf=4)
    - Key detail: When added to a simulation, automatically enables isurf=4 in the namelist
    [Previous docstring:
    Constant heat and moisture fluxes without shear stress (isurf=4).

        When added to a simulation, automatically enables isurf=4 in the namelist.
        Requires surface config to contain 'wtsurf', 'wqsurf', and 'ps' parameters.

        Args:
          sim: Parent simulation instance
          isurf: Surface scheme selector (4 for constant fluxes)
          wtsurf: Heat flux (K m/s)
          wqsurf: Moisture flux (kg/kg m/s)
          ps: Surface pressure (Pa)
          z0mav: Momentum roughness length (m)
          z0hav: Heat roughness length (m)
          albedoav: Surface albedo (dimensionless)

    ]

        >>> from tempfile import TemporaryDirectory
        >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
        >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
        >>> from moda.Surface import ConstantFluxesModule
        >>> with TemporaryDirectory() as output:
        ...     sim = dales_simulation("fluxes", MachineConfig(output_path=output))
        ...     _ = sim.add(DefaultNamelistModule())
        ...     _ = sim.add(GridDales(itot=16, jtot=16, kmax=20, xsize=160, ysize=160,
        ...                          kmax_soil=4, xlat=52, xlon=5, dz0=5, alpha=1))
        ...     atmosphere = AtmosphereModule()
        ...     for variable, value in ((vars.ua, 3.0), (vars.va, 0.0), (vars.thetal, 293.15),
        ...                             (vars.qt, 0.0), (vars.wa, 0.0), (vars.tke, 0.1)):
        ...         atmosphere.add(AtmosphericProfile(variable=variable, shape=lin(surf_val=value, ddz=0)))
        ...     _ = sim.add(atmosphere)
        ...     _ = sim.add(ConstantFluxesModule(wtsurf=0.01, wqsurf=0.0, ps=100000,
        ...                                      z0mav=0.0001, z0hav=0.0001))
        ...     _ = sim.add(TimeModule(xyear=2025, xday=1, runtime=60))
        ...     sim.sim_preprocessing_pipeline()
        ...     print((sim.nml["NAMSURFACE"]["isurf"], sim.nml["NAMSURFACE"]["wtsurf"]))
        (4, 0.01)
    """

    isurf: int = nml_field(default=4, init=False, section="NAMSURFACE", key="isurf")
    wtsurf: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="wtsurf",
        required=True,
        metadata={"serialize": True, "forcing_var": "wtsurf"},
    )
    wqsurf: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="wqsurf",
        required=True,
        metadata={"serialize": True, "forcing_var": "wqsurf"},
    )
    ps: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="ps",
        required=True,
        metadata={"serialize": True, "forcing_var": "psurf"},
    )
    z0mav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="z0mav",
        required=True,
        metadata={"serialize": True},
    )
    z0hav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="z0hav",
        required=True,
        metadata={"serialize": True},
    )
    albedoav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="albedoav",
        metadata={"serialize": True},
    )

    module_name: str = field(
        default="ConstantFluxesModule", init=False, metadata={"serialize": False}
    )


@register_module
@dataclass
class ConstantFluxesWithShearModule(SurfaceModule):
    """#TODO
    - Purpose: Constant heat and moisture fluxes with shear stress (isurf=3)
    - Key detail: When added to a simulation, automatically enables isurf=3 in the namelist
    [Previous docstring:
    Constant heat and moisture fluxes with shear stress (isurf=3).

        When added to a simulation, automatically enables isurf=3 in the namelist.
        Requires surface config to contain 'wtsurf', 'wqsurf', and 'ustin' parameters.
        Args:
          sim: Parent simulation instance
          isurf: Surface scheme selector (3 for constant fluxes with shear)
          wtsurf: Heat flux (K m/s)
          wqsurf: Moisture flux (kg/kg m/s)
          ustin: Friction velocity (m/s)
          ps: Surface pressure (Pa)
          z0mav: Momentum roughness length (m)
          z0hav: Heat roughness length (m)
          albedoav: Surface albedo (dimensionless)

    ]

        >>> from tempfile import TemporaryDirectory
        >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
        >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
        >>> from moda.Surface import ConstantFluxesWithShearModule
        >>> with TemporaryDirectory() as output:
        ...     sim = dales_simulation("shear", MachineConfig(output_path=output))
        ...     _ = sim.add(DefaultNamelistModule())
        ...     _ = sim.add(GridDales(itot=16, jtot=16, kmax=20, xsize=160, ysize=160,
        ...                          kmax_soil=4, xlat=52, xlon=5, dz0=5, alpha=1))
        ...     atmosphere = AtmosphereModule()
        ...     for variable, value in ((vars.ua, 3.0), (vars.va, 0.0), (vars.thetal, 293.15),
        ...                             (vars.qt, 0.0), (vars.wa, 0.0), (vars.tke, 0.1)):
        ...         atmosphere.add(AtmosphericProfile(variable=variable, shape=lin(surf_val=value, ddz=0)))
        ...     _ = sim.add(atmosphere)
        ...     _ = sim.add(ConstantFluxesWithShearModule(wtsurf=0.01, wqsurf=0.0, ustin=0.2,
        ...                                               ps=100000, z0mav=0.0001, z0hav=0.0001))
        ...     _ = sim.add(TimeModule(xyear=2025, xday=1, runtime=60))
        ...     sim.sim_preprocessing_pipeline()
        ...     print((sim.nml["NAMSURFACE"]["isurf"], sim.nml["NAMSURFACE"]["ustin"]))
        (3, 0.2)
    """

    isurf: int = nml_field(default=3, init=False, section="NAMSURFACE", key="isurf")
    wtsurf: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="wtsurf",
        required=True,
        metadata={"serialize": True, "forcing_var": "wtsurf"},
    )
    wqsurf: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="wqsurf",
        required=True,
        metadata={"serialize": True, "forcing_var": "wqsurf"},
    )
    ustin: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="ustin",
        required=True,
        metadata={"serialize": True},
    )
    ps: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="ps",
        required=True,
        metadata={"serialize": True, "forcing_var": "psurf"},
    )
    z0mav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="z0mav",
        required=True,
        metadata={"serialize": True},
    )
    z0hav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="z0hav",
        required=True,
        metadata={"serialize": True},
    )
    albedoav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="albedoav",
        metadata={"serialize": True},
    )

    module_name: str = field(
        default="ConstantFluxesWithShearModule",
        init=False,
        metadata={"serialize": False},
    )


@register_module
@dataclass
class ConstantSurfaceTemperatureModule(SurfaceModule):
    """#TODO
    - Purpose: Constant surface temperature boundary condition (isurf=2)
    - Key detail: When added to a simulation, automatically enables isurf=2 in the namelist
    [Previous docstring:
    Constant surface temperature boundary condition (isurf=2).

        When added to a simulation, automatically enables isurf=2 in the namelist.
        Expects surface config to contain 'thls' parameter.

        Args:
          sim: Parent simulation instance
          isurf: Surface scheme selector (2 for constant surface temperature)
          thls: Surface liquid water potential temperature [K]
          z0mav: Aerodynamic roughness length for momentum [m]
          z0hav: Aerodynamic roughness length for heat and moisture [m]
          ps: Surface pressure (Pa)
          albedoav: Surface albedo (dimensionless)

    ]

        >>> from tempfile import TemporaryDirectory
        >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
        >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
        >>> from moda.Surface import ConstantSurfaceTemperatureModule
        >>> with TemporaryDirectory() as output:
        ...     sim = dales_simulation("temperature", MachineConfig(output_path=output))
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
        ...     sim.sim_preprocessing_pipeline()
        ...     print((sim.nml["NAMSURFACE"]["isurf"], sim.nml["NAMSURFACE"]["thls"]))
        (2, 293.15)
    """

    isurf: int = nml_field(default=2, init=False, section="NAMSURFACE", key="isurf")
    thls: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="thls",
        required=True,
        metadata={"serialize": True, "forcing_var": "thls"},
    )
    z0mav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="z0mav",
        required=True,
        metadata={"serialize": True},
    )
    z0hav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="z0hav",
        required=True,
        metadata={"serialize": True},
    )
    ps: Union[float, "TimeDependentScalar"] | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="ps",
        required=True,
        metadata={"serialize": True, "forcing_var": "psurf"},
    )
    albedoav: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="albedoav",
        metadata={"serialize": True},
    )

    module_name: str = field(
        default="ConstantSurfaceTemperatureModule",
        init=False,
        metadata={"serialize": False},
    )
