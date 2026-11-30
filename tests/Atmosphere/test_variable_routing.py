from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from moda import vars
from moda.Atmosphere import (
    AtmosphereModule,
    NudgingModule,
    lin,
)
from moda.Atmosphere.Profile import (
    AtmosphericProfile,
    InterpolatedProfile,
    TimedAtmosphereProfile,
)
from moda.Atmosphere.external_forcing import ExternalForcingModule
from moda.modular.dales_simulation import dales_simulation
from moda.modular.serialize_deserialize import _deserialize_dataclass, asdict_user_set
from moda.modular.time_dependent_scalars import TimeDependentScalar


@pytest.mark.parametrize(
    "group, names",
    [
        (vars.UVariable, ("ua", "ug")),
        (vars.VVariable, ("va", "vg")),
        (vars.WVariable, ("w", "wa")),
        (vars.SoilVariable, ("t_soil", "theta_soil", "type_soil")),
        (vars.SurfaceVariable, ("thls", "z0m", "z0h")),
    ],
)
def test_variable_groups(group, names):
    """#TODO
    - Purpose: Built-in atmospheric and surface variables use their expected variable subclasses
    - document inputs `group`, `names`
    [Previous docstring:
    Built-in atmospheric and surface variables use their expected variable subclasses.
    ]
    """
    assert all(type(getattr(vars, name)) is group for name in names)


@pytest.mark.parametrize(
    "nudging, target, file_name, boundary_name",
    [
        (vars.ua_nudge, vars.ua, "ua_nud", "u"),
        (vars.va_nudge, vars.va, "va_nud", "v"),
        (vars.wa_nudge, vars.w, "wa_nud", "w"),
        (vars.thl_nudge, vars.thetal, "thetal_nud", "thl"),
        (vars.qt_nudge, vars.qt, "qt_nud", "qt"),
    ],
)
def test_nudging_derives_routing_from_target(nudging, target, file_name, boundary_name):
    """#TODO
    - Purpose: Each nudging variable inherits routing metadata from its physical target variable
    - document inputs `nudging`, `target`, `file_name`, `boundary_name`
    [Previous docstring:
    Each nudging variable inherits routing metadata from its physical target variable.
    ]
    """
    assert isinstance(nudging, vars.NudgingVariable)
    assert nudging.physical_variable is target
    assert not hasattr(nudging, "fallback")
    assert nudging.unit == target.unit
    assert nudging.init_name == file_name
    assert nudging.boundary_name == target.boundary_name == boundary_name
    assert nudging.init_time_height
    assert nudging.can_be_time_dependent
    assert not nudging.is_initial_profile
    assert target.is_initial_profile
    assert vars.get_var_by_name()[nudging.name] is nudging
    assert target.nudger is nudging
    assert nudging.nudger is nudging


def test_custom_nudging_variable():
    """#TODO
    - Purpose: A custom state variable creates a correctly named, hashable nudging variable
    - State the relevant inputs, outputs, and behavior from this implementation
    [Previous docstring:
    A custom state variable creates a correctly named, hashable nudging variable.
    ]
    """
    target = vars.UVariable("custom_u", "Custom eastward wind", "m/s")
    nudging = vars.NudgingVariable(target)
    assert nudging.name == "custom_u_nudge"
    assert nudging.init_name == "custom_u_nud"
    assert nudging.boundary_name == "u"
    assert not hasattr(nudging, "fallback")
    assert hash(nudging)


def test_custom_variable_nudger_is_registered_once():
    """#TODO
    - Purpose: Accessing a custom variable's nudger registers one stable instance
    - State the relevant inputs, outputs, and behavior from this implementation
    [Previous docstring:
    Accessing a custom variable's nudger registers one stable instance.
    ]
    """
    target = vars.UVariable("routing_test_u", "Test wind", "m/s")
    previous = list(vars.ALL_VARIABLES)
    try:
        nudger = target.nudger
        assert target.nudger is nudger
        assert nudger.target is target
        assert vars.get_var_by_name()[nudger.name] is nudger
    finally:
        vars.ALL_VARIABLES[:] = previous
        vars.ATMO_VARS_BY_NAME.clear()
        vars.ATMO_VARS_BY_NAME.update(
            {variable.name: variable for variable in previous}
        )


@pytest.mark.parametrize("variable", [vars.dudt_ls, vars.nudging_constant_ua])
def test_non_state_profiles_have_no_nudger(variable):
    """#TODO
    - Purpose: Variables that are not state profiles reject nudger creation with TypeError
    - document inputs `variable`
    [Previous docstring:
    Variables that are not state profiles reject nudger creation with TypeError.
    ]
    """
    with pytest.raises(TypeError, match="state profile"):
        _ = variable.nudger


@pytest.mark.parametrize("variable", [vars.ua, vars.va, vars.w, vars.thetal, vars.qt])
def test_add_routes_physical_profiles_by_destination(variable):
    """#TODO
    - Purpose: Timed profiles route to nudging series while untimed profiles populate initial fields
    - document inputs `variable`
    [Previous docstring:
    Timed profiles route to nudging series while untimed profiles populate initial fields.
    ]
    """
    atmo = AtmosphereModule()
    sim = dales_simulation("routing", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    sim.add(atmo)
    state = AtmosphericProfile(variable=variable, shape=lin(surf_val=2.0, ddz=0.0))
    target = AtmosphericProfile(variable=variable, shape=lin(surf_val=4.0, ddz=0.0))
    nudging = NudgingModule()
    sim.add(nudging)
    nudging.add(
        [TimedAtmosphereProfile(0.0, target), TimedAtmosphereProfile(60.0, target)],
    )
    forcings = nudging.provide_forcings()
    assert variable.name not in forcings.initial
    np.testing.assert_allclose(forcings.series[variable.nudger.name], 4.0)
    timescale_name = vars.nudging_timescale(
        variable.nudger.init_name.removesuffix("_nud")
    ).name
    np.testing.assert_allclose(forcings.series[timescale_name], 10800.0)
    assert target.variable is variable
    atmo.add(state)
    forcings = sim.forcings()
    np.testing.assert_allclose(forcings.initial[variable.name], 2.0)
    atmo.forcings = forcings
    dataset = atmo.init_dataset()
    np.testing.assert_allclose(dataset[variable.nudger.init_name], 4.0)
    np.testing.assert_allclose(dataset[variable.name], 2.0)


def test_atmosphere_rejects_nudging_configuration():
    atmo = AtmosphereModule()
    state = AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=2.0, ddz=0.0))
    with pytest.raises(TypeError):
        atmo.add(state, nudging=True)
    for variable in (vars.ua_nudge, vars.nudging_constant_ua):
        with pytest.raises(ValueError, match="NudgingModule"):
            atmo.add(
                AtmosphericProfile(variable=variable, shape=lin(surf_val=2.0, ddz=0.0))
            )


def test_nudging_external_targets_and_manual_override():
    class ExternalSource(ExternalForcingModule):
        def load_les_input(self):
            return xr.Dataset(
                {
                    name: (("time", "z"), np.full((2, 2), value))
                    for name, value in (
                        ("u", 2.0),
                        ("v", 3.0),
                        ("thl", 290.0),
                        ("qt", 0.005),
                    )
                },
                coords={"time_sec": ("time", [0.0, 60.0]), "z": self.zt},
            )

    sim = dales_simulation("external_nudging", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    source = ExternalSource()
    sim.add(source)
    assert not any(
        name.endswith("_nudge") for name in source.provided_forcings().series
    )
    nudging = NudgingModule(timescales={"ua": 3600.0})
    nudging.add(AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=8.0, ddz=0.0)))
    sim.add(nudging)
    nudging.apply_namelist_from_fields()
    assert sim.nml["NAMNUDGE"]["lnudge"] is True
    forcings = nudging.provide_forcings()
    for variable, expected in (
        (vars.ua, 8.0),
        (vars.va, 3.0),
        (vars.w, 0.0),
        (vars.thetal, 290.0),
        (vars.qt, 0.005),
    ):
        np.testing.assert_allclose(forcings.series[variable.nudger.name], expected)
    np.testing.assert_allclose(forcings.series[vars.nudging_constant_ua.name], 3600.0)
    np.testing.assert_allclose(source.forcings.initial[vars.ua.name], 2.0)


@pytest.mark.parametrize("timescale", [0.0, -1.0, float("nan"), float("inf")])
def test_nudging_rejects_invalid_timescales(timescale):
    sim = dales_simulation("invalid_nudging", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    nudging = NudgingModule(timescale=timescale)
    nudging.add(AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=2.0, ddz=0.0)))
    sim.add(nudging)
    with pytest.raises(ValueError, match="finite and > 0"):
        nudging.provide_forcings()


@pytest.mark.parametrize(
    "variable, flag",
    [
        (vars.ua, "lunudge"),
        (vars.va, "lvnudge"),
        (vars.w, "lwnudge"),
        (vars.thetal, "lthlnudge"),
        (vars.qt, "lqtnudge"),
        (vars.ProfileVariable("test_flag_tracer", "Test tracer", "1"), "lsvnudge"),
    ],
)
def test_nudging_namelist_enables_only_configured_targets(variable, flag):
    sim = dales_simulation("nudging_flags", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    nudging = NudgingModule(use_external_forcing=False)
    nudging.add(AtmosphericProfile(variable=variable, shape=lin(surf_val=2.0, ddz=0.0)))
    sim.add(nudging)
    nudging.apply_namelist_from_fields()
    section = sim.nml["NAMNUDGE"]
    assert section["lnudge"] is True
    for key in ("lunudge", "lvnudge", "lwnudge", "lthlnudge", "lqtnudge", "lsvnudge"):
        assert section[key] is (key == flag)
    assert section["tnudgefac"] == 1.0
    assert section["ltthlnudge"] is False


@pytest.mark.parametrize("factor", [0.0, -1.0, float("nan"), float("inf")])
def test_nudging_rejects_invalid_namelist_factor(factor):
    sim = dales_simulation("invalid_nudging_factor", {})
    nudging = NudgingModule(tnudgefac=factor, do_nudging=False)
    sim.add(nudging)
    with pytest.raises(ValueError, match="tnudgefac must be finite and > 0"):
        nudging.apply_namelist_from_fields()


def test_nudging_disabled_produces_no_fields():
    sim = dales_simulation("disabled_nudging", {})
    nudging = NudgingModule(do_nudging=False)
    sim.add(nudging)
    nudging.apply_namelist_from_fields()
    assert sim.nml["NAMNUDGE"]["lnudge"] is False
    for key in ("lunudge", "lvnudge", "lwnudge", "lthlnudge", "lqtnudge", "lsvnudge"):
        assert sim.nml["NAMNUDGE"][key] is False
    assert nudging.provide_forcings().is_empty()


def test_nudging_does_not_fall_back_to_initial_profiles():
    sim = dales_simulation("no_target", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    atmo = AtmosphereModule()
    atmo.add(AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=2.0, ddz=0.0)))
    sim.add(atmo)
    nudging = NudgingModule()
    sim.add(nudging)
    with pytest.raises(ValueError, match="requires explicit targets"):
        nudging.provide_forcings()


@pytest.mark.parametrize(
    "variable", [vars.ua_nudge, vars.nudging_constant_ua, vars.dudt_ls]
)
def test_nudging_requires_physical_state_profiles(variable):
    configured = AtmosphericProfile(variable=variable, shape=lin(surf_val=2.0, ddz=0.0))
    with pytest.raises(TypeError, match="physical atmospheric state"):
        NudgingModule().add(configured)


def test_atmosphere_constructor_cannot_bypass_nudging_module():
    sim = dales_simulation("invalid_atmosphere", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    configured = AtmosphericProfile(
        variable=vars.ua_nudge, shape=lin(surf_val=2.0, ddz=0.0)
    )
    atmo = AtmosphereModule(profiles=[TimedAtmosphereProfile(0.0, configured)])
    sim.add(atmo)
    with pytest.raises(ValueError, match="NudgingModule"):
        atmo.provide_forcings()


def test_nudging_configuration_roundtrips():
    original = NudgingModule(
        timescale=7200.0,
        timescales={"ua": 3600.0},
        use_external_forcing=False,
        tnudgefac=2.0,
        ltthlnudge=True,
    )
    original.add(
        InterpolatedProfile(variable=vars.ua, z=[0.0, 20.0], points=[2.0, 6.0])
    )
    restored = _deserialize_dataclass(NudgingModule, asdict_user_set(original))
    assert restored.timescale == original.timescale
    assert restored.timescales == original.timescales
    assert restored.use_external_forcing is False
    assert restored.tnudgefac == 2.0
    assert restored.ltthlnudge is True
    assert restored.profiles == original.profiles


def test_nudging_tracer_uses_external_source():
    class TracerSource(ExternalForcingModule):
        def load_les_input(self):
            return xr.Dataset(
                {
                    name: (("time", "z"), np.full((2, 2), 2.0))
                    for name in ("u", "v", "thl", "qt", "test_nudging_tracer")
                },
                coords={"time_sec": ("time", [0.0, 60.0]), "z": self.zt},
            )

    sim = dales_simulation("tracer_nudging", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    sim.add(TracerSource())
    nudging = NudgingModule(
        nudging_tracers=[{"name": "test_nudging_tracer", "timescale": 120.0}]
    )
    sim.add(nudging)
    forcings = nudging.provide_forcings()
    np.testing.assert_allclose(forcings.series["test_nudging_tracer_nudge"], 2.0)
    np.testing.assert_allclose(
        forcings.series["nudging_constant_test_nudging_tracer"], 120.0
    )


@pytest.mark.parametrize("time_dependent", [False, True])
def test_nudging_targets_and_timescales_written_to_netcdf(tmp_path, time_dependent):
    sim = dales_simulation("written_nudging", {})
    sim.grid = SimpleNamespace(zt=np.array([5.0, 15.0]))
    atmo = AtmosphereModule()
    atmo.add(AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=1.0, ddz=0.0)))
    sim.add(atmo)
    nudging = NudgingModule(timescales={"ua": 3600.0})
    for variable, times, values in (
        (vars.ua, [0.0, 60.0], [2.0, 4.0]),
        (vars.va, [0.0, 30.0, 60.0], [3.0, 6.0, 9.0]),
    ):
        nudging.add(
            AtmosphericProfile(
                variable=variable,
                shape=lin(
                    surf_val=(
                        TimeDependentScalar(times=times, values=values)
                        if time_dependent
                        else values[0]
                    ),
                    ddz=0.0,
                ),
            )
        )
    nudging.add(
        AtmosphericProfile(variable=vars.qt, shape=lin(surf_val=0.005, ddz=0.0))
    )
    sim.add(nudging)
    atmo.prepare_calculation()
    atmo.profile_writer.write_init(atmo.init_dataset(), tmp_path, 1)
    with xr.open_dataset(tmp_path / "init.001.nc", decode_times=False) as dataset:
        expected_times = [0.0, 30.0, 60.0] if time_dependent else [0.0, 1e30]
        np.testing.assert_allclose(dataset["time"], expected_times)
        assert dataset.sizes["time"] == len(expected_times)
        assert dataset["time"].dims == ("time",)
        assert dataset["time"].attrs["units"] == "s"
        np.testing.assert_allclose(dataset["ua"], 1.0)
        expected_ua = (
            [[2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]
            if time_dependent
            else [[2.0, 2.0], [2.0, 2.0]]
        )
        np.testing.assert_allclose(dataset["ua_nud"], expected_ua)
        np.testing.assert_allclose(dataset["qt_nud"], 0.005)
        np.testing.assert_allclose(dataset["nudging_constant_ua"], 3600.0)
        np.testing.assert_allclose(dataset["nudging_constant_va"], 10800.0)
        for name in (
            "ua_nud",
            "va_nud",
            "qt_nud",
            "nudging_constant_ua",
            "nudging_constant_va",
            "nudging_constant_qt",
        ):
            assert dataset[name].dims == ("time", "zh")
            np.testing.assert_array_equal(dataset[name]["time"], dataset["time"])
        assert dataset["nudging_constant_ua"].attrs["units"] == "s"


def test_profile_addition_operators_are_removed():
    """#TODO
    - Purpose: Atmosphere profiles must be added through the module API, not arithmetic operators
    - State the relevant inputs, outputs, and behavior from this implementation
    [Previous docstring:
    Atmosphere profiles must be added through the module API, not arithmetic operators.
    ]
    """
    atmo = AtmosphereModule()
    configured = AtmosphericProfile(variable=vars.ua, shape=lin(surf_val=2.0, ddz=0.0))
    with pytest.raises(TypeError):
        atmo + configured
    with pytest.raises(TypeError):
        atmo += configured


def test_nudging_requires_a_state_profile():
    """#TODO
    - Purpose: Nudging variables reject surface variables and other nudging variables as targets
    - State the relevant inputs, outputs, and behavior from this implementation
    [Previous docstring:
    Nudging variables reject surface variables and other nudging variables as targets.
    ]
    """
    with pytest.raises(TypeError, match="non-nudging profile"):
        vars.NudgingVariable(vars.thls)
    with pytest.raises(TypeError, match="non-nudging profile"):
        vars.NudgingVariable(vars.ua_nudge)
