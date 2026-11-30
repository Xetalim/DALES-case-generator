from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

DEFAULT_DALES_REVISION = "self/docker_with_imex"
DEFAULT_DALES_SELF_REPO = "https://github.com/Xetalim/dales.git"
NESTING_DOCTEST = "moda/LBC/openbc.py::moda.LBC.openbc.Nest_in_Dales"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("dales")
    group.addoption(
        "--dales-revision",
        default=os.environ.get("DALES_REVISION", DEFAULT_DALES_REVISION),
        help="DALES revision to build (default: self/docker_with_imex)",
    )
    group.addoption(
        "--dales-self-repo",
        default=os.environ.get("DALES_SELF_REPO", DEFAULT_DALES_SELF_REPO),
        help="Repository URL or path for the self remote",
    )
    group.addoption(
        "--dales-build-cache",
        default=os.environ.get("DALES_BUILD_CACHE"),
        help="Directory for isolated DALES test builds",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.nodeid == NESTING_DOCTEST:
            item.add_marker(pytest.mark.run_dales)


def _build_test_dales(revision: str, self_repo: str, cache_dir: Path) -> Path:
    from dales_build_helpers import BuildConfig, BuildSpec, build_dales, configure

    configure(
        BuildConfig(
            cache_dir=cache_dir,
            repo_urls={
                "origin": "https://github.com/dalesteam/dales.git",
                "self": self_repo,
            },
            jobs=min(os.cpu_count() or 1, 8),
        )
    )
    spec = BuildSpec(revision=revision, precision="DP", source_dir=None)
    try:
        with patch.dict(os.environ, {"GIT_TERMINAL_PROMPT": "0"}):
            executable = Path(build_dales(spec))
    except FileNotFoundError as exc:
        if "Required build tool" in str(exc) or "CMake was not found" in str(exc):
            pytest.skip(f"DALES build prerequisites unavailable: {exc}")
        raise
    if not executable.is_file():
        raise FileNotFoundError(
            f"DALES build did not produce an executable: {executable}"
        )
    return executable


@pytest.fixture(scope="session")
def _dales_executable_cache() -> dict[str, Path]:
    return {}


@pytest.fixture
def dales_executable(
    request: pytest.FixtureRequest, _dales_executable_cache: dict[str, Path]
) -> Path:
    marker = request.node.get_closest_marker("dales_revision")
    revision = (
        marker.args[0]
        if marker is not None
        else request.config.getoption("--dales-revision")
    )
    if not isinstance(revision, str) or not revision:
        raise ValueError("dales_revision must be a non-empty revision string")
    if revision not in _dales_executable_cache:
        configured_cache = request.config.getoption("--dales-build-cache")
        cache_dir = (
            Path(configured_cache).expanduser()
            if configured_cache
            else (
                Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                / "dales-generator-test-builds"
            )
        )
        _dales_executable_cache[revision] = _build_test_dales(
            revision, request.config.getoption("--dales-self-repo"), cache_dir
        )
    return _dales_executable_cache[revision]


@pytest.fixture(autouse=True)
def _nesting_doctest_executable(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.nodeid == NESTING_DOCTEST:
        monkeypatch.setenv(
            "DALES_EXECUTABLE", str(request.getfixturevalue("dales_executable"))
        )
