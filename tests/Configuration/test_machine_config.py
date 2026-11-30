from pathlib import Path

import pytest
import yaml

from moda.IO_helpers.external_data_cache import cache_root
from moda.machine_config import MachineConfig
from moda.modular.dales_simulation import check_core_amounts, dales_simulation


def test_machine_config_works_with_simulation(tmp_path: Path) -> None:
    config = MachineConfig(
        output_path=tmp_path,
        dales_exec="/path/to/dales",
        numcores=4,
    )
    sim = dales_simulation("case", config)
    sim.init_output_folder()
    assert sim.output_path == tmp_path / "case"
    assert sim.machine_conf is config
    assert sim.machine_conf.numcores == 4


def test_machine_config_yaml_and_dict_use_typed_settings(tmp_path: Path) -> None:
    original = {
        "job_conf": {"numcores": 2, "dales_exec": "/bin/dales", "queue": "short"},
        "case_conf": {"BASE_OUTPUT_PATH": str(tmp_path)},
        "COG_CACHE": "cache",
        "ls2d_conf": {"era5_path": "era5", "arco_path": "arco"},
    }
    path = tmp_path / "machine_conf.yaml"
    path.write_text(yaml.safe_dump(original), encoding="utf-8")
    config = MachineConfig.from_yaml(path)
    assert config.output_path == str(tmp_path)
    assert config.numcores == 2
    assert config.cache_root == "cache"
    assert config.queue == "short"
    assert config.ls2d_era5_path == "era5"
    assert config.ls2d_arco_path == "arco"
    assert dales_simulation("case", config).machine_conf is config
    assert dales_simulation("case", original).machine_conf == config


def test_machine_config_rejects_unknown_settings() -> None:
    with pytest.raises(ValueError, match="unknown"):
        MachineConfig.from_dict({"job_conf": {"typo": 4}})


@pytest.mark.parametrize(
    "key",
    [
        "external_data_cache_root",
        "external_data_cache_dir",
        "cache_root",
        "cache_dir",
        "COG_CACHE",
        "cog_cache",
    ],
)
def test_legacy_cache_keys_are_explicit(key: str) -> None:
    assert MachineConfig.from_dict({key: "cache"}).cache_root == "cache"
    assert MachineConfig.from_dict({"case_conf": {key: "cache"}}).cache_root == "cache"


def test_typed_config_controls_cache_cores_and_job(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.write_text(
        "{{dales_exec}} {{numcores}} {{partition}} {{queue}}", encoding="utf-8"
    )
    config = MachineConfig(
        output_path=tmp_path,
        cache_root=tmp_path / "cache",
        dales_exec="/bin/dales",
        numcores=8,
        partition="compute",
        queue="short",
        job_template=template,
    )
    sim = dales_simulation("case", config)
    sim.init_output_folder()
    assert cache_root("data", sim) == tmp_path / "cache" / "data"
    assert check_core_amounts(config, {"DOMAIN": {"itot": 8, "jtot": 8}})[0] == 4
    sim.apply_job_configuration()
    assert (
        sim.output_path / "job.001"
    ).read_text() == '"/bin/dales" "8" "compute" "short"'


def test_machine_config_yaml_requires_mapping(tmp_path: Path) -> None:
    path = tmp_path / "machine_conf.yaml"
    path.write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a mapping"):
        MachineConfig.from_yaml(path)
