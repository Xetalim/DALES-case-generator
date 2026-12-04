import logging
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

from moda.Atmosphere.Profile import (
    AtmosphericProfile,
    InterpolatedProfile,
    TimedAtmosphereProfile,
    profiles_to_forcings,
)
from moda.IO_helpers import AtmosphereProfileWriter
from moda.modular.dales_simulation import dales_simulation
from moda.modular.forcing import (
    ForcingSet,
    collect_forcings,
    to_dataset,
    var_attrs,
)
from moda.modular.simulation_module import simulation_module
from moda.modular.time_dependent_scalars import (
    TIME_DIM,
    Z_DIM,
    resample_time,
    resolve_time_axis,
)
from moda.module_registry import register_module
from moda.vars import get_var_by_name

logger = logging.getLogger(__name__)
logger.debug("Entered module: %s", __name__)


@register_module
@dataclass
class AtmosphereModule(simulation_module):
    """#TODO
    - Purpose: Main atmosphere module to add to the dales_simulation
    - Key detail: Add physical profiles with an explicit destination:
    [Previous docstring:
    Main atmosphere module to add to the dales_simulation.

        Add physical profiles with an explicit destination.

        Configure nudging targets and timescales through ``NudgingModule``.

        User-configured profiles take precedence over profiles provided by other
        modules (e.g. :class:`LS2DAtmosphereModule`); missing variables are filled
        from those providers. Writes ``init.<exp_id>.nc``, including nudging
        targets interpolated to a common time axis.

        Args:
            sim: Parent simulation instance
            profiles: Regular profiles at specific simulation times.

    ]

            >>> from tempfile import TemporaryDirectory
            >>> import xarray as xr
            >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
            >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
            >>> from moda.Surface import ConstantSurfaceTemperatureModule
            >>> with TemporaryDirectory() as output:
            ...     sim = dales_simulation("atmosphere", MachineConfig(output_path=output))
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
            ...     with xr.open_dataset(sim.output_path / "input" / "init.001.nc") as initial:
            ...         print(float(initial["ua"].isel(zh=0)))
            3.0
    """

    profiles: list[TimedAtmosphereProfile] = field(default_factory=list)
    profile_writer: AtmosphereProfileWriter = field(
        default_factory=AtmosphereProfileWriter,
        init=False,
        repr=False,
        metadata={"serialize": False},
    )

    forcings: ForcingSet = field(
        default_factory=ForcingSet,
        init=False,
        repr=False,
        metadata={"serialize": False},
    )
    """Merged forcings of this module and all other providers (set in prepare_calculation)."""

    module_name: str = field(
        default="AtmosphereModule", init=False, metadata={"serialize": False}
    )

    def _initialize_from_sim(self, sim: "dales_simulation") -> None:
        sim.has_atmosphere_module = True

    def add(
        self,
        other: AtmosphericProfile
        | InterpolatedProfile
        | TimedAtmosphereProfile
        | list[AtmosphericProfile | InterpolatedProfile | TimedAtmosphereProfile],
    ) -> None:
        """Add atmospheric profiles. Configure nudging through NudgingModule."""
        configured = (
            other.profile if isinstance(other, TimedAtmosphereProfile) else other
        )
        if isinstance(configured, (AtmosphericProfile, InterpolatedProfile)):
            if configured.variable.init_time_height:
                raise ValueError(
                    "Configure nudging targets and timescales through NudgingModule"
                )
        if isinstance(other, (AtmosphericProfile, InterpolatedProfile)):
            self.profiles.extend(other.timed_forcing_series())
        elif isinstance(other, TimedAtmosphereProfile):
            self.profiles.append(other)
        elif isinstance(other, (list)):
            for item in other:
                if isinstance(
                    item,
                    (AtmosphericProfile, InterpolatedProfile, TimedAtmosphereProfile),
                ):
                    self.add(item)
                else:
                    raise TypeError(
                        f"Cannot add object of type {type(item)} to AtmosphereModule"
                    )
        else:
            raise TypeError(
                f"Cannot add object of type {type(other)} to AtmosphereModule"
            )

    def provide_forcings(self) -> ForcingSet:
        """#TODO
        - Purpose: Evaluate the user-configured profiles on the grid
        - document result `profiles_to_forcings`; errors `TypeError`
        [Previous docstring:
        Evaluate the user-configured profiles on the grid.
        ]
        """

        for entry in self.profiles:
            configured = (
                entry.profile if isinstance(entry, TimedAtmosphereProfile) else entry
            )
            if configured.variable.init_time_height:
                raise ValueError(
                    "Configure nudging targets and timescales through NudgingModule"
                )
        return profiles_to_forcings(
            np.asarray(self.grid.zt, dtype=float), self.profiles
        )

    def prepare_calculation(self) -> None:
        """#TODO
        - Purpose: Merge own profiles with those of other providers (e.g. LS2D)
        - State the relevant inputs, outputs, and behavior from this implementation
        [Previous docstring:
        Merge own profiles with those of other providers (e.g. LS2D).
        ]
        """

        if any(module is self for module in self.sim.modules):
            self.forcings = self.sim.forcings()
        else:
            # An AtmosphereModule outside the simulation (e.g. an open-boundary
            # source) combines its own profiles with the other providers.
            self.forcings = collect_forcings(
                [m for m in self.sim.modules if not isinstance(m, AtmosphereModule)]
                + [self]
            )
        logger.info("AtmosphereModule: Profiles prepared")

    def initial_profiles(self) -> xr.Dataset:
        """#TODO
        - Purpose: Initial profiles written to ``init.<exp_id>.nc`` (on ``zt``)
        - document result `to_dataset({name: values for name, values in self.forcings.initial.items() if
        [Previous docstring:
        Initial profiles written to ``init.<exp_id>.nc`` (on ``zt``).
        ]
        """
        vars_by_name = get_var_by_name()
        z = np.asarray(self.grid.zt, dtype=float)
        return to_dataset(
            {
                name: values
                for name, values in self.forcings.initial.items()
                if vars_by_name[name].is_initial_profile
            }
        ).assign_coords({Z_DIM: z})

    def init_dataset(self) -> xr.Dataset:
        """#TODO
        - Purpose: Contents of ``init.<exp_id>.nc``
        - Key detail: Initial profiles plus the ``init_time_height`` variables (nudging
        [Previous docstring:
        Contents of ``init.<exp_id>.nc``.

                Initial profiles plus the ``init_time_height`` variables (nudging
                targets and timescales) interpolated onto one common time axis.

        ]
        """
        vars_by_name = get_var_by_name()
        time_height = {
            name: series
            for name, series in self.forcings.series.items()
            if vars_by_name[name].init_time_height
        }
        for name, values in self.forcings.initial.items():
            if vars_by_name[name].init_time_height and name not in time_height:
                time_height[name] = values.expand_dims({TIME_DIM: [0.0]})

        dataset = self.initial_profiles()
        if time_height:
            times = resolve_time_axis(time_height.values())
            if times.size == 1:
                times = np.array([0.0, 1e30])
            dataset = dataset.merge(
                to_dataset(
                    {
                        vars_by_name[name].init_name: resample_time(
                            series, times
                        ).assign_attrs(var_attrs(vars_by_name[name]))
                        for name, series in time_height.items()
                    }
                ),
                join="exact",
            )
        return dataset

    def write_files(self) -> None:
        """#TODO
        - Purpose: Write ``init.<exp_id>.nc`` (incl. nudging) and generate plots
        - State the relevant inputs, outputs, and behavior from this implementation
        [Previous docstring:
        Write ``init.<exp_id>.nc`` (incl. nudging) and generate plots.
        ]
        """

        output_input_path = self.output_path / "input"
        self.profile_writer.write_init(
            self.init_dataset(), output_input_path, self.exp_id
        )

    def plot_files(self) -> None:
        output_input_path = self.output_path / "input"
        self.profile_writer.plot_profiles(
            self.initial_profiles(), output_input_path, self.exp_id
        )
