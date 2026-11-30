Atmosphere
==========

#TODO
- Focus: Public atmospheric profiles, forcing helpers, and simulation modules exported
- public API for `moda.Atmosphere`; explain AtmosphereModule, AtmosphericProfile, InterpolatedProfile
Public atmospheric profiles, forcing helpers, and simulation modules exported
by ``moda.Atmosphere``. The :doc:`first-case tutorial <../quickstart>` shows
the required ``AtmosphereModule`` setup; the
:doc:`forcing-time concept <../concepts/forcing_time_axis>` explains timed
inputs.

``AtmosphereModule`` writes ``input/init.<exp_id>.nc`` from its configured
initial profiles and may write ``forcings.<exp_id>.nc`` when values vary in
time. Add ``AtmosphericProfile(variable, shape)`` objects with
``AtmosphereModule.add``. ``variable`` is a registered DALES profile variable;
its units follow that variable's definition. ``shape`` is a supported shape
function such as ``lin(surf_val, ddz)``. ``ddz`` uses the variable's units per
metre, and all profile heights are in metres on the grid's vertical levels.

User profiles take precedence over values supplied by other atmospheric
providers; missing variables may be filled from those providers. Configure
nudging only through ``NudgingModule``; ``AtmosphereModule.add`` no longer
accepts ``nudging=True`` or nudging target/timescale variables.
LS2D and HARMONIE providers require their respective external forcing
data and additional setup; see the exported provider descriptions below.

Nudging
-------

Add a ``NudgingModule`` alongside ``AtmosphereModule`` to enable
``NAMNUDGE.lnudge`` and write targets and timescales to ``init.<exp_id>.nc``.
Timescales are in seconds, default to 10800, and must be finite and positive.
Use ``timescales`` for per-variable overrides (``wa`` for vertical velocity).

All targets and timescales share the initialization file's ``time`` dimension
and coordinate, in seconds since simulation start. On disk these fields have
dimensions ``(time, zh)``. Constant targets are broadcast onto the shared time
axis; when all targets are constant, the file contains times ``[0.0, 1e30]``
with identical profiles, providing the two endpoints DALES needs to interpolate.

The ``lunudge``, ``lvnudge``, ``lwnudge``, ``lthlnudge``, ``lqtnudge``, and
``lsvnudge`` switches are derived from the resolved targets. Disabled nudging
sets all these switches to false. ``tnudgefac`` and ``ltthlnudge`` are explicit
module settings, defaulting to ``1.0`` and ``False``, respectively.

.. code-block:: python

   from moda.Atmosphere import AtmosphericProfile, NudgingModule, lin
   from moda.vars import ua

   nudging = NudgingModule(timescale=10800.0, timescales={"ua": 3600.0})
   nudging.add(
       AtmosphericProfile(variable=ua, shape=lin(surf_val=5.0, ddz=0.0))
   )
   sim.add(nudging)

Targets may use ``InterpolatedProfile``, ``TimedAtmosphereProfile``, or
time-dependent shape parameters, just like ordinary atmospheric profiles.
They never change the initial state or implicitly fall back to initial profiles.

With an LS2D or HARMONIE provider attached, ``NudgingModule()`` uses its state
series as targets for wind, temperature, and moisture, with zero vertical wind.
Explicit targets override these defaults. Set ``use_external_forcing=False``
for manual targets only, or ``do_nudging=False`` to disable nudging and its fields.
External tracer sources can be selected with ``nudging_tracers`` dictionaries
containing ``name``, optional ``source``, ``units``, ``timescale``, and ``enabled``.

Migration: remove ``do_nudging``, ``write_nudging_netcdf``,
``nudging_timescale_*``, and ``nudging_tracers`` from external-provider
configuration. Add ``NudgingModule`` and put timescale overrides in its
``timescales`` dictionary and tracer configuration in ``nudging_tracers``.
External providers no longer enable or generate nudging on their own.

.. automodule:: moda.Atmosphere
   :members: AtmosphereModule, NudgingModule, AtmosphericProfile, InterpolatedProfile, TimedAtmosphereProfile, HarmonieAtmosphereModule, LS2DAtmosphereModule, FromLS2D, exp, expsinw, lin, linmlsurf, SHAPE_FUNCTIONS
   :imported-members: