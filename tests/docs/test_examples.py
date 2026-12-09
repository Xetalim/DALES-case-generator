import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import xarray as xr

import docs.examples.first_case as first_case
from docs.examples.first_case import build_first_case
from docs.examples.time_dependent_case import build_time_dependent_case
from moda import DefaultNamelistModule

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
CASE_BUILDERS = (build_first_case, build_time_dependent_case)


@pytest.mark.parametrize(
    "build_case",
    CASE_BUILDERS,
    ids=["first-case", "time-dependent-case"],
)
def test_documented_case_generates_expected_files(
    tmp_path: Path, build_case, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sim = build_case(tmp_path / "generated")
    assert (sim.output_path / "job.001").is_file()
    assert (sim.output_path / "input/namoptions.001").is_file()
    assert (sim.output_path / "input/docs_namoptions.001.md").is_file()
    assert (sim.output_path / "input/simulation_config.001.yaml").is_file()
    assert (sim.output_path / "input/init.001.nc").is_file()
    if build_case is build_time_dependent_case:
        forcing_path = sim.output_path / "input/forcings.001.nc"
        assert forcing_path.is_file()
        with xr.open_dataset(forcing_path) as forcing:
            assert forcing["time"].values.tolist() == [0.0, 30.0, 60.0]


def test_nondefault_experiment_job_prepares_matching_inputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        first_case, "DefaultNamelistModule", lambda: DefaultNamelistModule(iexpnr=2)
    )
    sim = build_first_case(tmp_path / "generated")

    subprocess.run(["./job.002", "NORUN"], cwd=sim.output_path, check=True)
    assert (sim.output_path / "input/namoptions.002").is_file()
    assert (sim.output_path / "run_002/namoptions.002").is_file()
    assert (sim.output_path / "run_002/init.002.nc").is_file()


def test_all_documented_case_scripts_are_tested() -> None:
    scripts = {path.stem for path in (DOCS / "examples").glob("*.py")}
    tested = {builder.__module__.rsplit(".", 1)[-1] for builder in CASE_BUILDERS}
    assert scripts == tested


@pytest.mark.parametrize(
    "build_case", CASE_BUILDERS, ids=lambda case: case.__module__.rsplit(".", 1)[-1]
)
def test_documented_case_command(tmp_path: Path, build_case) -> None:
    script = DOCS / "examples" / f"{build_case.__module__.rsplit('.', 1)[-1]}.py"
    result = subprocess.run(
        [sys.executable, str(script), "--output-root", str(tmp_path)],
        cwd=tmp_path,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    case_dirs = list(tmp_path.iterdir())
    assert len(case_dirs) == 1
    assert (case_dirs[0] / "input" / "namoptions.001").is_file()
    assert (case_dirs[0] / "input" / "init.001.nc").is_file()


def test_sphinx_html_build(tmp_path: Path) -> None:
    code = """
import sys
from pathlib import Path
from sphinx.application import Sphinx

docs = Path(sys.argv[1])
output = Path(sys.argv[2])
app = Sphinx(
    srcdir=docs,
    confdir=docs,
    outdir=output / 'html',
    doctreedir=output / 'doctrees',
    buildername='html',
    confoverrides={'intersphinx_mapping': {}},
    status=sys.stdout,
    warning=sys.stderr,
    freshenv=True,
)
app.build()
sys.exit(app.statuscode)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(DOCS), str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "html" / "index.html").is_file()
    assert (tmp_path / "html" / "quickstart.html").is_file()
    gallery = (tmp_path / "html" / "gallery" / "index.html").read_text(encoding="utf-8")
    for example in (
        "moda.Emission.emission.EmissionModule",
        "moda.IBM.ibm_data_sources.FromAHN",
        "moda.LBC.openbc.Nest_in_Dales",
        "moda.Atmosphere.ls2d_atmosphere.LS2DAtmosphereModule",
        "moda.modular.time_dependent_scalars.TimeDependentScalar",
    ):
        assert example in gallery
    collection = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "moda"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert collection.returncode == 0, collection.stdout + collection.stderr
    collected = {
        line.split("::", 1)[1]
        for line in collection.stdout.splitlines()
        if line.startswith("moda/") and "::" in line
    }
    assert collected
    assert not {name for name in collected if name not in gallery}
    if result.stderr:
        warnings.warn(
            "Sphinx emitted documentation warnings or errors; run `uv run sphinx-build -E -b html docs docs/_build/html` to inspect them.\n"
            + "\n".join(result.stderr.splitlines()[:3]),
            pytest.PytestWarning,
            stacklevel=2,
        )
