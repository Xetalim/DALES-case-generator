# DALES case generator docs

#TODO
- List the Sphinx build command and required documentation tooling.
- Explain where the documentation sources and generated HTML are located.

This folder contains Sphinx configuration for generating HTML documentation
for the DALES case generator, based on Python docstrings.

## Building the docs

From the project root, install the development dependencies and build with:

```bash
uv sync --locked
uv run --locked sphinx-build -E -b html docs docs/_build/html
```

The normal test suite runs doctests from Python docstrings, reStructuredText and
Markdown documentation, builds the HTML in a temporary directory, and runs the
scripts in `docs/examples/`:

```bash
uv run --locked pytest
```

For a focused documentation check, run `uv run --locked pytest moda docs tests/docs`.
The `Nest_in_Dales` doctest runs a DALES parent case using the executable built
by `dales-build-helpers`. It requires the DALES build toolchain. Pass
`--dales-revision origin/dev` to select another revision, or add
`-m 'not run_dales'` to omit DALES-running tests and doctests.

The test disables online intersphinx inventories so it can build offline. The
current documentation has existing Sphinx warnings; these are reported by pytest
but do not yet fail the build.