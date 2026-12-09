Build your first case
=====================

#TODO
- Cover installation, machine configuration, required modules, and preprocessing.
- Document the example command, generated case path, and DALES execution boundary.

This tutorial builds a small valid case, runs preprocessing, and inspects the
generated inputs. Preprocessing generates DALES files; it does not compile or
run the DALES model.

Install Python 3.13 or newer, then install the package:

.. code-block:: console

   python -m pip install dales-generator

To run the example from a source checkout, install `uv <https://docs.astral.sh/uv/>`_,
then run ``uv sync --locked`` from the repository root. This installs the pinned
Python version and locked dependencies into the project's virtual environment.

Machine configuration
---------------------

The simulation needs a ``MachineConfig``. The example creates one with a local
output directory and one core, so input generation is portable and
does not require DALES. The executable path is a placeholder until you are
ready to run the generated job. Create a configuration directly:

.. code-block:: python

   from moda import MachineConfig

   machine_conf = MachineConfig(
      output_path="./generated_cases", dales_exec="/absolute/path/to/dales",
      numcores=1, debugger="lldb",
   )

Alternatively, a YAML configuration for a real run typically has this shape:

.. code-block:: yaml

   job_conf:
     dales_exec: /absolute/path/to/dales
     debugger: lldb
     numcores: 1
   case_conf:
     BASE_OUTPUT_PATH: ./generated_cases

``BASE_OUTPUT_PATH`` is where generated case directories are created.
``job_conf.numcores`` is used to select a valid MPI decomposition;
``job_conf.dales_exec`` is used by ``job.001``. Keep these paths specific to
the machine where you generate or run the case. Modules that read external
datasets may require additional paths.

Load it with ``MachineConfig.from_yaml("machine_conf.yaml")``. Legacy
dictionaries are also accepted and converted to ``MachineConfig`` when the
simulation is created. Unknown YAML keys are rejected; supported optional fields
include ``job_template``, ``partition``, ``queue``, ``source_path``,
``cache_root``, ``ls2d_era5_path``, and ``ls2d_arco_path``.

The job script is named for the experiment number, padded to at least three
digits: ``DefaultNamelistModule(iexpnr=2)`` produces ``job.002``. Custom job
templates can use ``{{expnr}}`` for the same formatted number; the existing
``expnr=001`` assignment is also updated automatically.

Logging uses Python's standard ``logging`` module and is opt-in. Configure it
yourself, for example with ``logging.basicConfig(level=logging.INFO)``, or call
``setup_logging(LoggingConfig(level="INFO", log_file="logs/app.log"))`` after
importing these names from ``moda``. The typed helper configures only the
``moda`` logger and stops its messages propagating to the root logger. Existing
logging configuration files can be applied explicitly with
``setup_logging(config_path="logging.yaml")``; as with Python's
``logging.config.dictConfig``, these files may configure application-wide
logging. Each case's ``app.log`` contains ``moda`` records allowed by the
effective logger level. Importing ``moda`` does not configure the root logger
or create global log files.

Required modules
----------------

Before preprocessing, a simulation must contain all four of these:

* ``DefaultNamelistModule`` supplies required default run settings.
* ``GridDales`` defines the horizontal and vertical domain.
* ``AtmosphereModule`` provides the initial atmospheric profiles.
* A ``SurfaceModule`` subclass supplies surface boundary conditions; this
  tutorial uses ``ConstantSurfaceTemperatureModule``.

The tutorial also adds ``TimeModule`` to set the start date and run duration.
Radiation, LSM, IBM, emissions, and open boundaries are optional and depend on
the experiment.

Build and preprocess
--------------------

The complete script, including all imports, is
`examples/first_case.py <examples/first_case.py>`_. It uses a 16 by 16
horizontal grid, 20 vertical levels, constant atmospheric profiles, a
constant-temperature surface, and a 60-second run configuration. It requires
no local raster, forecast, credentials, or DALES installation to generate the
input files.

.. literalinclude:: examples/first_case.py
   :language: python

Run it from the repository root:

.. code-block:: console

   uv run --locked python docs/examples/first_case.py --output-root generated_cases

The script calls ``sim.sim_preprocessing_pipeline()`` and creates
``generated_cases/first_case``.

Inspect the generated case
--------------------------

The generated files are:

.. code-block:: text

   first_case/
   |-- job.001
   |-- app.log
   |-- input/
   |   |-- docs_namoptions.001.md
   |   |-- init.001.nc
   |   |-- namoptions.001
   |   `-- simulation_config.001.yaml
   `-- profiles/
       |-- profile_qt.png
       |-- profile_thetal.png
       |-- profile_tke.png
       |-- profile_ua.png
       |-- profile_va.png
       `-- profile_wa.png

Open ``input/namoptions.001`` to inspect the DALES namelist and
``input/docs_namoptions.001.md`` to see which modules supplied its values.
``input/init.001.nc`` contains the initial atmospheric profiles;
``input/simulation_config.001.yaml`` is the serialized case; the PNG files
plot the initial profiles. Review ``job.001`` for the executable and machine
settings before submitting it.

Run DALES
---------

To run the model, replace the example's ``/path/to/dales`` with your DALES
executable, ensure the executable and MPI runtime are available, then execute
``job.001`` from the generated case directory. You can generate and inspect
inputs without DALES.

Next, use the :doc:`How-To Guides <how_to/index>` to add data sources or
radiation, or read :doc:`Concepts <concepts/index>` to understand module
ownership, preprocessing, source priorities, and forcing time axes.
