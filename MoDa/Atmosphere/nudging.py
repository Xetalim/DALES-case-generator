"""Explicit nudging targets and relaxation timescales, independent of initial state."""

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import xarray as xr

from moda.Atmosphere.Profile import (
    AtmosphericProfile,
    InterpolatedProfile,
    TimedAtmosphereProfile,
    profiles_to_forcings,
)
from moda.Atmosphere.external_forcing import ExternalForcingModule
from moda.Core.namelist import nml_field
from moda.modular.forcing import ForcingSet, collect_forcings, named
from moda.modular.simulation_module import simulation_module
from moda.modular.time_dependent_scalars import TIME_DIM, Z_DIM
from moda.module_registry import register_module
from moda.vars import (
    ProfileVariable,
    ensure_var,
    nudging_timescale,
    qt,
    thetal,
    ua,
    va,
    w,
)


@register_module
@dataclass
class NudgingModule(simulation_module):
    """Provide nudging targets and timescales in seconds for the initialization file.

    Add physical state profiles with ``add``. Targets remain independent of
    atmospheric initial profiles. ``timescales`` overrides ``timescale`` by
    physical variable name (``wa`` for vertical velocity). By default, external
    providers supply missing targets, with zero vertical velocity as before.
    Set ``use_external_forcing=False`` to use only explicit targets.

    >>> from tempfile import TemporaryDirectory
    >>> import xarray as xr
    >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
    >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, NudgingModule, lin
    >>> from moda.Surface import ConstantSurfaceTemperatureModule
    >>> with TemporaryDirectory() as output:
    ...     sim = dales_simulation("nudging", MachineConfig(output_path=output))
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
    ...     nudging = NudgingModule(timescale=3600)
    ...     nudging.add(AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=5.0, ddz=0)))
    ...     _ = sim.add(nudging)
    ...     sim.sim_preprocessing_pipeline()
    ...     with xr.open_dataset(sim.output_path / "input" / "init.001.nc") as initial:
    ...         print(float(initial["ua_nud"].isel(zh=0).mean()))
    5.0
    """

    do_nudging: bool = nml_field(
        default=True,
        section="NAMNUDGE",
        key="lnudge",
        metadata={"serialize": True},
    )
    tnudgefac: float = nml_field(default=1.0, section="NAMNUDGE")
    ltthlnudge: bool = nml_field(default=False, section="NAMNUDGE")
    timescale: float = 10800.0
    timescales: dict[str, float] = field(default_factory=dict)
    use_external_forcing: bool = True
    nudging_tracers: list[dict[str, Any]] = field(default_factory=list)
    profiles: list[TimedAtmosphereProfile] = field(default_factory=list)
    module_name: str = field(
        default="NudgingModule", init=False, metadata={"serialize": False}
    )

    def apply_namelist_from_fields(self) -> None:
        """Enable only variables with resolved nudging targets."""
        if not np.isfinite(self.tnudgefac) or self.tnudgefac <= 0:
            raise ValueError("tnudgefac must be finite and > 0")
        forcings = self.provided_forcings()
        super().apply_namelist_from_fields()
        flags = {
            "lunudge": ua,
            "lvnudge": va,
            "lwnudge": w,
            "lthlnudge": thetal,
            "lqtnudge": qt,
        }
        for key, variable in flags.items():
            self.set_nml_section(
                "NAMNUDGE", key, variable.nudger.name in forcings.series
            )
        standard_targets = {variable.nudger.name for variable in flags.values()}
        self.set_nml_section(
            "NAMNUDGE",
            "lsvnudge",
            any(
                name.endswith("_nudge") and name not in standard_targets
                for name in forcings.series
            ),
        )

    def add(
        self,
        other: AtmosphericProfile
        | InterpolatedProfile
        | TimedAtmosphereProfile
        | list[AtmosphericProfile | InterpolatedProfile | TimedAtmosphereProfile],
    ) -> None:
        """Add explicit physical profiles as nudging targets, not initial state."""
        if isinstance(other, list):
            for entry in other:
                self.add(entry)
            return
        if not isinstance(
            other, (AtmosphericProfile, InterpolatedProfile, TimedAtmosphereProfile)
        ):
            raise TypeError(f"Cannot add object of type {type(other)} to NudgingModule")
        configured = (
            other.profile if isinstance(other, TimedAtmosphereProfile) else other
        )
        if not configured.variable.is_initial_profile:
            raise TypeError(
                "NudgingModule requires a physical atmospheric state profile"
            )
        self.profiles.extend(
            [other]
            if isinstance(other, TimedAtmosphereProfile)
            else other.timed_forcing_series()
        )

    def provide_forcings(self) -> ForcingSet:
        if not self.do_nudging:
            return ForcingSet()
        external = [
            module
            for module in self.sim.modules
            if self.use_external_forcing and isinstance(module, ExternalForcingModule)
        ]
        source = collect_forcings(external)
        values_by_variable: dict[ProfileVariable, xr.DataArray] = {
            variable: source.series[variable.name]
            for variable in (ua, va, thetal, qt)
            if variable.name in source.series
        }
        if ua in values_by_variable:
            values_by_variable[w] = xr.zeros_like(values_by_variable[ua])
        tracer_timescales: dict[str, float] = {}
        for config in self.nudging_tracers:
            if not isinstance(config, dict):
                raise TypeError("nudging_tracers entries must be dictionaries")
            if not config.get("enabled", True):
                continue
            tracer_name = str(config.get("name", "")).strip()
            if not tracer_name:
                raise ValueError("nudging_tracers requires a non-empty 'name'")
            source_name = str(config.get("source", tracer_name)).strip()
            candidates = []
            for provider in external:
                if provider.les_input is not None and source_name in provider.les_input:
                    candidates.append(
                        provider._les_field(provider.les_input, source_name)
                    )
            if len(candidates) != 1:
                raise ValueError(
                    f"Nudging tracer '{source_name}' requires exactly one external source"
                )
            tracer = candidates[0]
            if tracer is None or Z_DIM not in tracer.dims:
                raise ValueError(f"Nudging tracer '{source_name}' must be a profile")
            variable = ensure_var(
                ProfileVariable(
                    tracer_name,
                    str(config.get("long_name", f"Tracer {tracer_name}")),
                    str(
                        config.get("units")
                        or tracer.attrs.get("units")
                        or tracer.attrs.get("unit")
                        or "1"
                    ),
                )
            )
            if (
                not isinstance(variable, ProfileVariable)
                or not variable.is_initial_profile
            ):
                raise TypeError(
                    f"Nudging tracer '{tracer_name}' must be a physical state profile"
                )
            values_by_variable[variable] = tracer
            if "timescale" in config:
                tracer_timescales[tracer_name] = config["timescale"]
        targets = []
        variables = {}
        for entry in self.profiles:
            entries = (
                [entry]
                if isinstance(entry, TimedAtmosphereProfile)
                else entry.timed_forcing_series()
            )
            for timed in entries:
                variable = timed.profile.variable
                if not variable.is_initial_profile:
                    raise TypeError(
                        "NudgingModule requires a physical atmospheric state profile"
                    )
                variables[variable.nudger.name] = variable
                targets.append(
                    replace(
                        timed,
                        profile=replace(timed.profile, variable=variable.nudger),
                    )
                )
        provided = profiles_to_forcings(np.asarray(self.grid.zt, dtype=float), targets)
        for name, variable in variables.items():
            values = provided.series.get(name)
            if values is None:
                values = provided.initial[name].expand_dims({TIME_DIM: [0.0]})
            values_by_variable[variable] = values
        forcings = ForcingSet()
        if not values_by_variable:
            raise ValueError(
                "NudgingModule requires explicit targets or an external forcing provider"
            )
        for variable, values in values_by_variable.items():
            target_name = "wa" if variable == w else variable.name
            timescale = float(
                self.timescales.get(
                    target_name, tracer_timescales.get(target_name, self.timescale)
                )
            )
            if not np.isfinite(timescale) or timescale <= 0:
                raise ValueError(
                    f"Nudging timescale for '{target_name}' must be finite and > 0"
                )
            timescale_variable = ensure_var(nudging_timescale(target_name))
            forcings.series[variable.nudger.name] = named(values, variable.nudger)
            forcings.series[timescale_variable.name] = named(
                xr.full_like(values, timescale), timescale_variable
            )
        return forcings
