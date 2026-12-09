import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional, Self

from moda.Core.namelist import nml_field
from moda.Geometry import GridDales, GridDalesOpenBC
from moda.LBC.nesting_idx import NestingIndices
from moda.LBC.openbc import OpenBoundaryModule
from moda.modular.simulation_module import simulation_module
from moda.module_registry import register_module

logger = logging.getLogger(__name__)


@register_module
@dataclass
class NestingTopology(simulation_module):
    """#TODO
    - Purpose: Nesting topology module to determine grid relationships for nested simulations
    - Key detail: sim: Parent simulation instance
    [Previous docstring:
    Nesting topology module to determine grid relationships for nested simulations.

        Args:
            sim: Parent simulation instance

    ]

    Configure a parent case to write cross sections for a nested grid:

    >>> from tempfile import TemporaryDirectory
    >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
    >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
    >>> from moda.LBC import NestingTopology
    >>> from moda.Surface import ConstantSurfaceTemperatureModule
    >>> with TemporaryDirectory() as output:
    ...     sim = dales_simulation("parent", MachineConfig(output_path=output))
    ...     _ = sim.add(DefaultNamelistModule())
    ...     parent = GridDales(itot=64, jtot=64, kmax=40, xsize=640, ysize=640,
    ...                        kmax_soil=4, xlat=52, xlon=5, x0=0, y0=0, dz0=10, alpha=1)
    ...     child = GridDales(itot=32, jtot=32, kmax=30, xsize=320, ysize=320,
    ...                       kmax_soil=4, xlat=52, xlon=5, x0=160, y0=160, dz0=10, alpha=1)
    ...     _ = sim.add(parent)
    ...     topology = NestingTopology(my_idx=0)
    ...     _ = topology.add(parent)
    ...     _ = topology.add(child)
    ...     _ = sim.add(topology)
    ...     atmosphere = AtmosphereModule()
    ...     for variable, value in ((vars.ua, 3.0), (vars.va, 0.0), (vars.thetal, 293.15),
    ...                             (vars.qt, 0.0), (vars.wa, 0.0), (vars.tke, 0.1)):
    ...         atmosphere.add(AtmosphericProfile(variable=variable, shape=lin(surf_val=value, ddz=0)))
    ...     _ = sim.add(atmosphere)
    ...     _ = sim.add(ConstantSurfaceTemperatureModule(thls=293.15, ps=100000,
    ...                                                   z0mav=0.0001, z0hav=0.0001))
    ...     _ = sim.add(TimeModule(xyear=2025, xday=1, runtime=60))
    ...     sim.sim_preprocessing_pipeline()
    ...     print(len(sim.nml["namcrosssection"]["crossortho"]))
    2
    """

    subnest_subgrid: Optional["GridDalesOpenBC"] = field(
        default=None, repr=False, metadata={"serialize": False}, init=False
    )
    subnest_supergrid: Optional["GridDalesOpenBC"] = field(
        default=None, repr=False, metadata={"serialize": False}, init=False
    )
    supernest_subgrid: Optional["GridDalesOpenBC"] = field(
        default=None, repr=False, metadata={"serialize": False}, init=False
    )
    supernest_supergrid: Optional["GridDales"] = field(
        default=None, repr=False, metadata={"serialize": False}, init=False
    )
    indices: dict[str, int] | None = field(
        default=None, repr=False, metadata={"serialize": False}, init=False
    )
    nestings: list["GridDales"] = field(
        default_factory=list, repr=False, metadata={"serialize": True}, init=True
    )
    my_idx: int | None = field(
        default=None, repr=False, metadata={"serialize": True}, init=True
    )
    openbc_module: Optional["OpenBoundaryModule"] = field(
        default=None, init=False, repr=False, metadata={"serialize": False}
    )
    lcross: bool | None = nml_field(
        default=True,
        section="namcrosssection",
        key="lcross",
        required=True,
        init=False,
    )
    lstat: bool | None = nml_field(
        default=True,
        section="namgenstat",
        key="lstat",
        required=True,
        init=False,
    )

    module_name: str = field(
        default="nesting_topology", init=False, metadata={"serialize": False}
    )

    def add(self, other: GridDales) -> Self:
        """#TODO
        - Purpose: Combine nesting topologies if needed
        - document inputs `other`; result `self`; errors `TypeError`
        [Previous docstring:
        Combine nesting topologies if needed.
        ]
        """
        if isinstance(other, GridDales):
            logger.info("Adding GridDales to nesting_topology: %s", other)
            self.nestings.append(other)
        else:
            raise TypeError("Can only add GridDales instances to nesting_topology")
        return self

    def __add__(self, other: GridDales) -> Self:
        return self.add(other)

    def __iadd__(self, other: GridDales) -> Self:
        """#TODO
        - Purpose: In-place addition for combining nesting topologies
        - document inputs `other`; result `self.add`
        [Previous docstring:
        In-place addition for combining nesting topologies.
        ]
        """
        warnings.warn(
            "Using '+=' to add grids to NestingTopology is deprecated; use add() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.add(other)

    def __repr__(self) -> str:
        parts = ""
        for idx, nesting in enumerate(self.nestings):
            parts += f"\n  Nesting {idx + 1}: itot={nesting.itot}, jtot={nesting.jtot}, kmax={nesting.kmax}, xsize={nesting.xsize}, ysize={nesting.ysize}, x0={nesting.x0}, y0={nesting.y0}"
            if idx == len(self.nestings) - 1:
                parts += " (bottom-level nest):"
            if idx == 0:
                parts += " (top-level nest):"
        if not parts:
            parts = "No nestings defined"
        return f"nesting_topology with {len(self.nestings)} nestings:{parts}"

    def prepare_calculation(self) -> None:
        """#TODO
        - Purpose: Return nesting info for a specific index if available
        - document errors `ValueError`
        [Previous docstring:
        Return nesting info for a specific index if available.
        ]
        """

        if self.my_idx is None or not 0 <= self.my_idx < len(self.nestings):
            raise ValueError("NestingTopology.my_idx must identify a grid in nestings")
        if len(self.nestings) > self.my_idx + 1:
            # another grid is nested inside us, we need to set up the indices for the cross sections in the namelist
            subnest_subgrid = self.nestings[self.my_idx + 1].as_openbc()
            subnest_supergrid = self.grid

            child_indices = NestingIndices.from_grids(
                subnest_supergrid, subnest_subgrid
            )

            existing_height = list(
                self.nml.get("namcrosssection", {}).get("crossheight", [])
            )
            existing_plane = list(
                self.nml.get("namcrosssection", {}).get("crossplane", [])
            )
            existing_ortho = list(
                self.nml.get("namcrosssection", {}).get("crossortho", [])
            )

            merged_height = list(
                dict.fromkeys(existing_height + [child_indices.iz_top + 1])
            )
            merged_plane = list(
                dict.fromkeys(
                    existing_plane
                    + [child_indices.iy_south + 1, child_indices.iy_north + 1]
                )
            )
            merged_ortho = list(
                dict.fromkeys(
                    existing_ortho
                    + [child_indices.ix_west + 1, child_indices.ix_east + 1]
                )
            )

            self.set_nml_section("namcrosssection", "crossheight", merged_height)
            self.set_nml_section("namcrosssection", "crossplane", merged_plane)
            self.set_nml_section("namcrosssection", "crossortho", merged_ortho)
        if self.my_idx > 0:
            # we are nested inside another grid, we need to set up the indices for the interpolation of the boundary conditions from the supergrid
            supernest_subgrid = self.grid.as_openbc()
            supernest_supergrid = self.nestings[self.my_idx - 1]

            if self.module_exists(OpenBoundaryModule):
                self.openbc_module = self.retrieve_module(OpenBoundaryModule)
            else:
                raise ValueError(
                    "nesting_topology requires a OpenBoundaryModule module to set indices for boundary condition interpolation."
                )
            self.openbc_module.indices = NestingIndices.from_grids(
                supernest_supergrid, supernest_subgrid
            )
