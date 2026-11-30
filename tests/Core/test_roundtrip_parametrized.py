from __future__ import annotations

from collections.abc import Callable

import pytest

from moda.modular import dales_simulation

from tests.generic_testers import (
    assert_roundtrip_simulation_outputs_identical,
    run_simulation_and_check_job,
)
from tests.sim_builders.test_basic import _build_basic_sim
from tests.Emission.test_emission import emission_case
from tests.IBM.test_ibm import (
    IBM_case,
    IBM_delft_case,
    assert_ibm_files_written,
)
from tests.Atmosphere.test_knmi_download_workflow import knmi_download_workflow_case
from tests.Surface.test_lsm import simple_LSM_case
from tests.Surface.test_lsm_harmonie_soil import (
    LSM_with_HARM_soil,
)
from tests.LBC.test_openbc_atmosphere_profiles import (
    assert_openbc_atmosphere_profiles_files_written,
    assert_openbc_atmosphere_profiles_timedep_files_written,
    openbc_atmosphere_profiles_case,
    openbc_atmosphere_profiles_timedep_case,
)
from tests.LBC.test_openbc_harmonie_cached import (
    openbc_harmonie_cached_case,
    openbc_harmonie_cached_case_timedep,
)
from tests.LBC.test_openbc_triple_nesting import (
    assert_openbc_triple_nesting_scaled64_plots,
    openbc_triple_nesting_case,
    openbc_triple_nesting_case_noparallel,
    openbc_triple_nesting_scaled64_case,
)
from tests.sim_builders.test_runtime_special_cases import (
    assert_sprayed_salt_in_fielddump,
    lsm_homogeneous_runtime_case,
    radiation_backrad_interpolated_case,
    radiation_backrad_profile_case,
    radiation_type_4_case,
    radiation_type_5_case,
    spraying_runtime_case,
)
from tests.sim_builders.test_sim2 import sim_2_case
from tests.Surface.test_slurb import (
    assert_slurb_files_written,
    simple_SLURB_case,
)
from tests.Surface.test_slurb_depac import (
    SLURB_DEPAC_case,
    assert_slurb_depac_files_written,
)
from tests.Surface.test_slurb_lcz import (
    SLURB_LCZ_case,
    assert_slurb_lcz_files_written,
)
from tests.Atmosphere.test_timedep_atmosphere import (
    assert_timedep_atmosphere_files_written,
    timedep_atmosphere_case,
)
from tests.Atmosphere.test_timedep_atmosphere_params import (
    assert_timedep_atmosphere_with_params_files_written,
    timedep_atmosphere_with_params_case,
)


@pytest.fixture(
    params=[
        pytest.param(_build_basic_sim, id="_build_basic_sim"),
        pytest.param(timedep_atmosphere_case, id="timedep_atmosphere_case"),
        pytest.param(
            timedep_atmosphere_with_params_case,
            id="timedep_atmosphere_with_params_case",
        ),
        pytest.param(sim_2_case, id="sim_2_case"),
        pytest.param(IBM_case, id="IBM_case"),
        pytest.param(IBM_delft_case, id="IBM_delft_case"),
        pytest.param(simple_LSM_case, id="simple_LSM_case"),
        pytest.param(LSM_with_HARM_soil, id="LSM_with_HARM_soil"),
        pytest.param(SLURB_LCZ_case, id="SLURB_LCZ_case"),
        pytest.param(SLURB_DEPAC_case, id="SLURB_DEPAC_case"),
        pytest.param(simple_SLURB_case, id="simple_SLURB_case"),
        pytest.param(emission_case, id="emission_case"),
        pytest.param(
            openbc_atmosphere_profiles_case,
            id="openbc_atmosphere_profiles_case",
        ),
        pytest.param(
            openbc_atmosphere_profiles_timedep_case,
            id="openbc_atmosphere_profiles_timedep_case",
        ),
    ]
)
def sim_builder(request) -> Callable[[dict], dales_simulation]:
    return request.param


@pytest.fixture(
    params=[
        pytest.param(_build_basic_sim, id="_build_basic_sim"),
        pytest.param(timedep_atmosphere_case, id="timedep_atmosphere_case"),
        pytest.param(
            timedep_atmosphere_with_params_case,
            id="timedep_atmosphere_with_params_case",
        ),
        pytest.param(sim_2_case, id="sim_2_case"),
        pytest.param(IBM_case, id="IBM_case"),
        pytest.param(IBM_delft_case, id="IBM_delft_case"),
        pytest.param(simple_LSM_case, id="simple_LSM_case"),
        pytest.param(LSM_with_HARM_soil, id="LSM_with_HARM_soil"),
        pytest.param(SLURB_LCZ_case, id="SLURB_LCZ_case"),
        pytest.param(SLURB_DEPAC_case, id="SLURB_DEPAC_case"),
        pytest.param(simple_SLURB_case, id="simple_SLURB_case"),
        pytest.param(emission_case, id="emission_case"),
        pytest.param(
            openbc_atmosphere_profiles_case,
            id="openbc_atmosphere_profiles_case",
        ),
        pytest.param(
            openbc_atmosphere_profiles_timedep_case,
            id="openbc_atmosphere_profiles_timedep_case",
        ),
        pytest.param(
            openbc_triple_nesting_case,
            id="openbc_triple_nesting_case",
        ),
        pytest.param(
            openbc_triple_nesting_case_noparallel,
            id="openbc_triple_nesting_case_noparallel",
        ),
        pytest.param(
            (
                openbc_triple_nesting_scaled64_case,
                assert_openbc_triple_nesting_scaled64_plots,
            ),
            id="openbc_triple_nesting_scaled64_case",
        ),
        pytest.param(radiation_type_4_case, id="radiation_type_4_case"),
        pytest.param(radiation_type_5_case, id="radiation_type_5_case"),
        pytest.param(
            radiation_backrad_profile_case,
            id="radiation_backrad_profile_case",
        ),
        pytest.param(
            radiation_backrad_interpolated_case,
            id="radiation_backrad_interpolated_case",
        ),
        pytest.param(
            lsm_homogeneous_runtime_case,
            id="lsm_homogeneous_runtime_case",
        ),
        pytest.param(
            (spraying_runtime_case, assert_sprayed_salt_in_fielddump),
            id="spraying_runtime_case",
        ),
        pytest.param(
            knmi_download_workflow_case,
            id="knmi_download_workflow_case",
            marks=[pytest.mark.slow, pytest.mark.serial],
        ),
        pytest.param(
            openbc_harmonie_cached_case,
            id="openbc_harmonie_cached_case",
            marks=pytest.mark.serial,
        ),
        pytest.param(
            openbc_harmonie_cached_case_timedep,
            id="openbc_harmonie_cached_case_timedep",
            marks=pytest.mark.serial,
        ),
    ]
)
def sim_builder_to_run(request):
    return request.param


def assert_sim_2_files_written(machine_conf) -> None:
    sim = sim_2_case(machine_conf("sim_2_files"))
    sim.sim_preprocessing_pipeline()
    assert (sim.output_path / "input" / "namoptions.001").is_file()
    assert (sim.output_path / "input" / "init.001.nc").is_file()


@pytest.fixture(
    params=[
        pytest.param(
            assert_timedep_atmosphere_files_written,
            id="timedep_atmosphere_case",
        ),
        pytest.param(
            assert_timedep_atmosphere_with_params_files_written,
            id="timedep_atmosphere_with_params_case",
        ),
        pytest.param(assert_sim_2_files_written, id="sim_2_case"),
        pytest.param(assert_ibm_files_written, id="IBM_case"),
        pytest.param(assert_slurb_lcz_files_written, id="SLURB_LCZ_case"),
        pytest.param(assert_slurb_depac_files_written, id="SLURB_DEPAC_case"),
        pytest.param(assert_slurb_files_written, id="SLURB_case"),
        pytest.param(
            assert_openbc_atmosphere_profiles_files_written,
            id="openbc_atmosphere_profiles_case",
        ),
        pytest.param(
            assert_openbc_atmosphere_profiles_timedep_files_written,
            id="openbc_atmosphere_profiles_timedep_case",
        ),
    ]
)
def sim_builder_for_write_test(request) -> Callable[[dict], dales_simulation]:
    return request.param


def test_roundtrip_simulation_outputs_identical(
    machine_conf, sim_builder: Callable[[dict], dales_simulation], simulation_report
) -> None:
    """#TODO
    - Purpose: End-to-end roundtrip test, parametrized over all simulation builders
    - document inputs `machine_conf`, `sim_builder`, `simulation_report`
    [Previous docstring:
    End-to-end roundtrip test, parametrized over all simulation builders.
    ]
    """

    assert_roundtrip_simulation_outputs_identical(
        sim_builder, machine_conf, add_report=simulation_report
    )


@pytest.mark.run_dales
def test_simulation_runs(
    machine_conf,
    sim_builder_to_run: Callable[[dict], dales_simulation],
    simulation_report,
) -> None:
    """#TODO
    - Purpose: Simulation run + job.001 test, parametrized over all simulation builders
    - document inputs `machine_conf`, `sim_builder_to_run`, `simulation_report`
    [Previous docstring:
    Simulation run + job.001 test, parametrized over all simulation builders.
    ]
    """

    run_simulation_and_check_job(
        sim_builder_to_run, machine_conf, add_report=simulation_report
    )


def test_files_written(
    machine_conf, sim_builder_for_write_test: Callable[[dict], dales_simulation]
) -> None:
    """#TODO
    - Purpose: Tests that the expected files are written, parametrized over all simulation builders
    - document inputs `machine_conf`, `sim_builder_for_write_test`
    [Previous docstring:
    Tests that the expected files are written, parametrized over all simulation builders.
    ]
    """

    sim_builder_for_write_test(machine_conf)


def test_case_generates(
    machine_conf, sim_builder: Callable[[dict], dales_simulation]
) -> None:
    """#TODO
    - Purpose: Tests that case is generated, parametrized over all simulation builders
    - document inputs `machine_conf`, `sim_builder`
    [Previous docstring:
    Tests that case is generated, parametrized over all simulation builders.
    ]
    """

    sim_builder(machine_conf("case_generates")).sim_preprocessing_pipeline()
