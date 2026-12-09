from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import xarray as xr

from moda.Atmosphere.shapes import ShapeFunction, ShapeSpec
from moda.modular.forcing import ForcingSet, var_attrs
from moda.modular.time_dependent_scalars import (
    Z_DIM,
    TimeDependentScalar,
    profile,
    stack_in_time,
)
from moda.module_registry import register_module
from moda.vars import ProfileVariable, VariableDefinition, get_all_vars


@register_module
@dataclass
class TimedAtmosphereProfile:
    """
    Add this object to a ``NudgingModule`` or an ``AtmosphereModule`` to specify the profile at a particular simulation time.

    This object can be added to either a ``NudgingModule`` or an ``AtmosphereModule``, together with a time and a profile (the profile must
    specify a variable (``ProfileVariable``).) When adding multiple ``TimedAtmosphereProfiles``, each entry should have a unique time value,
    and at the end, the collection of ``TimedAtmosphereProfiles`` which is added to a module is made into a time-ordered series of profiles.
    The timesteps that are given to DALES correspond to the union of all of the different time values that are added to all time dependent modules. (except for open boundaries)
    When a timestep is not explicitly specified by any ``TimedAtmosphereProfile``, it will be linearly interpolated from the nearest available profiles.

    Attributes
    ----------
    time : float
        Simulation time at which the profile is specified.
    profile : AtmosphericProfile | InterpolatedProfile
        The atmospheric profile at the specified time.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> import xarray as xr
    >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
    >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, TimedAtmosphereProfile, lin
    >>> from moda.Surface import ConstantSurfaceTemperatureModule
    >>> with TemporaryDirectory() as output:
    ...     sim = dales_simulation("timed_profile", MachineConfig(output_path=output))
    ...     _ = sim.add(DefaultNamelistModule())
    ...     _ = sim.add(GridDales(itot=16, jtot=16, kmax=20, xsize=160, ysize=160,
    ...                          kmax_soil=4, xlat=52, xlon=5, dz0=5, alpha=1))
    ...     atmosphere = AtmosphereModule()
    ...     wind = AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=3.0, ddz=0.0))
    ...     atmosphere.add(TimedAtmosphereProfile(time=0.0, profile=wind))
    ...     for variable, value in ((vars.va, 0.0), (vars.thetal, 293.15), (vars.qt, 0.0),
    ...                             (vars.wa, 0.0), (vars.tke, 0.1)):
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

    time: float
    profile: "AtmosphericProfile | InterpolatedProfile"

    def __post_init__(self) -> None:
        if isinstance(self.profile, InterpolatedProfile):
            for point in self.profile.points:
                if isinstance(point, TimeDependentScalar):
                    raise TypeError(
                        "TimedAtmosphereProfile cannot contain time-dependent values."
                    )
        if isinstance(self.profile, AtmosphericProfile):
            for var in self.profile.shape.__dict__.values():
                if isinstance(var, TimeDependentScalar):
                    raise TypeError(
                        "TimedAtmosphereProfile cannot contain time-dependent values."
                    )


@dataclass
class Profile:
    """#TODO
    - Purpose: Base class for atmospheric profiles
    - document fields `variable`
    [Previous docstring:
    Base class for atmospheric profiles.
    ]

    >>> from moda.Atmosphere.Profile import Profile
    >>> from moda.vars import ua
    >>> Profile(variable=ua).variable == ua
    True
    """

    variable: ProfileVariable
    """Variable definition (see moda.Atmosphere.vars)."""

    def __post_init__(self) -> None:
        if not isinstance(self.variable, ProfileVariable):
            raise TypeError(
                f"variable must be an instance of ProfileVariable, got {type(self.variable).__name__}"
            )

    def evaluate(self, z: np.ndarray | list[float]) -> xr.DataArray:
        raise NotImplementedError("Subclasses must implement the evaluate method.")

    def profile_at(self, time_value: float = 0.0) -> "TimedAtmosphereProfile":
        raise NotImplementedError("Subclasses must implement the profile_at method.")

    def times(self) -> list[float]:
        raise NotImplementedError("Subclasses must implement the times method.")

    def timed_forcing_series(self) -> list["TimedAtmosphereProfile"]:
        times = self.times()
        if not times:
            times = [0.0]
        return [self.profile_at(t) for t in times]


def _union_of_times(values: Iterable[float | TimeDependentScalar]) -> list[float]:
    return sorted(
        {
            float(t)
            for value in values
            if isinstance(value, TimeDependentScalar)
            for t in value.times
        }
    )


@register_module
@dataclass
class AtmosphericProfile(Profile):
    """#TODO
    - Purpose: Single atmospheric profile configuration
    - Key detail: Provide a variable name (VariableDefinition) and a shape function (ShapeFunction) to define the...
    [Previous docstring:
    Single atmospheric profile configuration.
        Provide a variable name (VariableDefinition) and a shape function (ShapeFunction) to define the atmospheric profile.
        Parameters for the shape function may be ``TimeDependentScalar`` objects.

        Parameters may be ``TimeDependentScalar`` objects, each with its own time
        points; the profile is then evaluated on the union of those times, with
        every parameter linearly interpolated in time.

    ]

    >>> from moda.Atmosphere import AtmosphericProfile, lin
    >>> from moda.vars import ua
    >>> wind = AtmosphericProfile(variable=ua, shape=lin(surf_val=2.0, ddz=0.5))
    >>> wind.evaluate([0.0, 10.0]).values.tolist()
    [2.0, 7.0]
    """

    shape: ShapeSpec
    """Shape type (lin, exp, linmlsurf, expsinw, etc.)"""

    def _evaluate(
        self, z: np.ndarray | list[float], time_value: float = 0.0
    ) -> xr.DataArray:
        if not isinstance(self.shape, ShapeFunction):
            raise TypeError(
                f"Shape must be an instance of ShapeFunction for variable '{self.variable.name}'"
            )
        params = self.shape.params_at(time_value)

        z_arr = np.asarray(z, dtype=float)
        return profile(
            self.shape.evaluate(z=z_arr, **params),
            z_arr,
            name=self.variable.name,
            attrs=var_attrs(self.variable),
        )

    def evaluate(self, z: np.ndarray | list[float]) -> xr.DataArray:
        z_arr = np.asarray(z, dtype=float)
        return profile(
            self.shape.evaluate(z=z_arr, **self.shape.params),
            z_arr,
            name=self.variable.name,
            attrs=var_attrs(self.variable),
        )

    def times(self) -> list[float]:
        return _union_of_times(self.shape.__dict__.values())

    def profile_at(self, time_value: float = 0.0) -> "TimedAtmosphereProfile":
        """#TODO
        - Purpose: Return the profile at a specific time as a TimedAtmosphereProfile
        - document inputs `time_value`; result `TimedAtmosphereProfile`
        [Previous docstring:
        Return the profile at a specific time as a TimedAtmosphereProfile.
        ]

        >>> from moda import TimeDependentScalar
        >>> from moda.Atmosphere import AtmosphericProfile, lin
        >>> from moda.vars import ua
        >>> shape = lin(surf_val=TimeDependentScalar(times=[0, 10], values=[1, 3]), ddz=0)
        >>> wind = AtmosphericProfile(variable=ua, shape=shape)
        >>> wind.profile_at(5).profile.evaluate([0]).values.tolist()
        [2.0]
        """
        prof = AtmosphericProfile(
            variable=self.variable, shape=self.shape.at_time(time_value)
        )
        return TimedAtmosphereProfile(time=time_value, profile=prof)


def _value_at(value: float | TimeDependentScalar, time_value: float) -> float:
    if isinstance(value, TimeDependentScalar):
        return value.at(time_value)
    return value


@register_module
@dataclass
class InterpolatedProfile(Profile):
    """#TODO
    - Purpose: Profile interpolated between points; points --but not z-- may be ``TimeDependentScalar``
    - Key detail: Values are interpolated to the used DALES grid automatically
    [Previous docstring:
    Profile interpolated between points; points --but not z-- may be ``TimeDependentScalar``.
        Values are interpolated to the used DALES grid automatically.
    ]

    >>> from moda.Atmosphere import InterpolatedProfile
    >>> from moda.vars import ua
    >>> wind = InterpolatedProfile(variable=ua, z=[0, 10], points=[2.0, 4.0])
    >>> wind.evaluate([5]).values.tolist()
    [3.0]
    """

    z: list[float]
    """list of z coordinates for interpolation"""
    points: list[float | TimeDependentScalar]
    """Values at the specified z coordinates"""
    fill_value: float | str = "extrapolate"
    """Value to use for beyond the provided z range, or 'extrapolate' to extrapolate."""

    def _evaluate(
        self, z: np.ndarray | list[float], time_value: float = 0.0
    ) -> xr.DataArray:
        points = xr.DataArray(
            [_value_at(point, time_value) for point in self.points],
            dims=(Z_DIM,),
            coords={Z_DIM: np.asarray(self.z, dtype=float)},
            name=self.variable.name,
            attrs=var_attrs(self.variable),
        )
        return points.interp(
            {Z_DIM: np.asarray(z, dtype=float)},
            kwargs={"fill_value": self.fill_value},
        )

    def evaluate(self, z: np.ndarray | list[float]) -> xr.DataArray:
        points = xr.DataArray(
            self.points,
            dims=(Z_DIM,),
            coords={Z_DIM: np.asarray(self.z, dtype=float)},
            name=self.variable.name,
            attrs=var_attrs(self.variable),
        )
        return points.interp(
            {Z_DIM: np.asarray(z, dtype=float)},
            kwargs={"fill_value": self.fill_value},
        )

    def times(self) -> list[float]:
        return _union_of_times(self.points)

    def profile_at(self, time_value: float = 0) -> "TimedAtmosphereProfile":
        prof = InterpolatedProfile(
            z=self.z,
            points=[_value_at(point, time_value) for point in self.points],
            fill_value=self.fill_value,
            variable=self.variable,
        )
        return TimedAtmosphereProfile(time=time_value, profile=prof)


def _validate_profile_variable(
    configured: AtmosphericProfile | InterpolatedProfile,
) -> None:
    variable = configured.variable
    if variable not in get_all_vars() or not variable.is_profile:
        raise ValueError(f"Unknown atmospheric variable '{variable.name}'")


def _require_time_dependent(var_definition: VariableDefinition) -> None:
    if not var_definition.can_be_time_dependent:
        raise ValueError(f"Variable '{var_definition.name}' cannot be time-dependent")


def profiles_to_forcings(
    z: np.ndarray | list[float], profiles: list[TimedAtmosphereProfile]
) -> ForcingSet:
    """#TODO
    - Purpose: Evaluate the user-configured profiles on the grid
    - document inputs `z`, `profiles`; result `forcings`; errors `ValueError`
    [Previous docstring:
    Evaluate the user-configured profiles on the grid.
    ]

    >>> from moda.Atmosphere import AtmosphericProfile, TimedAtmosphereProfile, lin
    >>> from moda.Atmosphere.Profile import profiles_to_forcings
    >>> from moda.vars import ua
    >>> wind = AtmosphericProfile(variable=ua, shape=lin(surf_val=2.0, ddz=0))
    >>> forcings = profiles_to_forcings([0, 10], [TimedAtmosphereProfile(0, wind)])
    >>> forcings.initial[ua.name].values.tolist()
    [2.0, 2.0]
    """

    z = np.asarray(z, dtype=float)
    forcings = ForcingSet()

    timed_by_var: dict[VariableDefinition, dict[float, xr.DataArray]] = {}
    for timed_profile in profiles:
        configured = timed_profile.profile
        _validate_profile_variable(configured)
        time_value = float(timed_profile.time)
        timed_by_var.setdefault(configured.variable, {})[time_value] = (
            configured.evaluate(z)
        )

    for var_definition, values_by_time in timed_by_var.items():
        times = sorted(values_by_time)
        if (
            len(times) == 1
            and times[0] == 0.0
            and not var_definition.must_only_be_time_dependent
        ):
            # Only one time point at t=0, treat as initial profile
            forcings.initial[var_definition.name] = values_by_time[times[0]]
            continue
        if len(times) == 1 and times[0] != 0.0:
            raise ValueError(
                f"'{var_definition.name}' has no time=0 entry but is required to have one. Did you mean to only add a time at {times[0]}?"
            )
        _require_time_dependent(var_definition)
        forcings.series[var_definition.name] = stack_in_time(
            times, [values_by_time[t] for t in times]
        )

    return forcings
