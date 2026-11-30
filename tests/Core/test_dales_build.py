import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.dales_build import _build_test_dales


def test_build_helper_receives_revision_and_remote(tmp_path: Path, monkeypatch) -> None:
    executable = tmp_path / "dales"
    executable.touch()
    configure = Mock()
    build = Mock(return_value=executable)
    module = SimpleNamespace(
        BuildConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        BuildSpec=lambda **kwargs: SimpleNamespace(**kwargs),
        configure=configure,
        build_dales=build,
    )
    monkeypatch.setitem(sys.modules, "dales_build_helpers", module)

    result = _build_test_dales(
        "self/example", "https://example.test/dales.git", tmp_path
    )

    assert result == executable
    assert (
        configure.call_args.args[0].repo_urls["self"]
        == "https://example.test/dales.git"
    )
    assert configure.call_args.args[0].cache_dir == tmp_path
    assert build.call_args.args[0].revision == "self/example"
    assert build.call_args.args[0].precision == "DP"
    assert build.call_args.args[0].source_dir is None


@pytest.mark.run_dales
@pytest.mark.dales_revision("self/example")
def test_run_dales_machine_config_uses_selected_build(
    tmp_path: Path, monkeypatch, request
) -> None:
    executable = tmp_path / "dales"
    executable.touch()
    build = Mock(return_value=executable)
    monkeypatch.setattr("tests.dales_build._build_test_dales", build)
    cache = request.getfixturevalue("_dales_executable_cache")
    monkeypatch.delitem(cache, "self/example", raising=False)
    config = request.getfixturevalue("machine_conf")("case")
    assert config["job_conf"]["dales_exec"] == str(executable)
    assert build.call_args.args[0] == "self/example"
    cache.pop("self/example", None)


def test_dales_executable_uses_command_line_revision(
    tmp_path: Path, monkeypatch, request
) -> None:
    executable = tmp_path / "dales"
    executable.touch()
    build = Mock(return_value=executable)
    monkeypatch.setattr("tests.dales_build._build_test_dales", build)
    cache = request.getfixturevalue("_dales_executable_cache")
    revision = request.config.getoption("--dales-revision")
    monkeypatch.delitem(cache, revision, raising=False)
    assert request.getfixturevalue("dales_executable") == executable
    assert build.call_args.args[0] == revision
    cache.pop(revision, None)


def test_machine_config_without_local_yaml(monkeypatch, request) -> None:
    monkeypatch.setattr(
        "tests.conftest.load_machine_conf", Mock(side_effect=FileNotFoundError)
    )
    config = request.getfixturevalue("machine_conf")("case")
    assert config["job_conf"]["numcores"] == 1
    assert config["case_conf"]["BASE_OUTPUT_PATH"]
