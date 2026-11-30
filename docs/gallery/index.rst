Gallery
=======

#TODO
- Focus: Each example is a complete, runnable simulation intended for adaptation. Both
- cover Build your first case, Time-dependent surface temperature
The examples below come directly from package docstrings and are exercised by
pytest doctests. Some full simulations require external data or a DALES binary;
their examples state any prerequisites.

.. toctree::
   :maxdepth: 1
   :caption: Case collections

   basic_and_atmosphere
   surface_and_sources
   radiation_and_runtime
   boundaries_and_nesting

Build your first case
---------------------

Follow the :doc:`end-to-end tutorial <../quickstart>` for installation,
configuration, preprocessing, generated files, and inspection steps.

Time-dependent surface temperature
----------------------------------

This variation supplies surface temperature at 0, 30, and 60 seconds. It
generates a forcing NetCDF file during preprocessing.

The full script, including imports and output configuration, is
`examples/time_dependent_case.py <../examples/time_dependent_case.py>`_. Run it
from the repository root:

.. code-block:: console

   python docs/examples/time_dependent_case.py --output-root generated_cases

For advanced scenarios and test-specific data requirements, see the
:doc:`developer test catalog <../developer/test_catalog>`.

Docstring examples
------------------

.. docstring-gallery::