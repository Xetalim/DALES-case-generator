import logging
from abc import ABC
from dataclasses import Field, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from moda.Core.namelist import (
    Namelist,
    NamelistDoc,
    get_namelist_spec,
)
from moda.modular.forcing import (
    USER_FORCING_PRIORITY,
    ForcingSet,
    var_attrs,
)
from moda.modular.time_dependent_scalars import (
    Z_DIM,
    TimeDependentScalar,
    value_at,
)
from moda.vars import get_var_by_name

logger = logging.getLogger(__name__)
if TYPE_CHECKING:
    from moda.Geometry.grids import GridDales
    from moda.modular.dales_simulation import (
        dales_simulation,
    )


def set_nml_section(
    nml: Namelist,
    nml_docs: NamelistDoc,
    nml_module_setter: str,
    section: str,
    key: str,
    value: Any,
    raise_conflict: bool = False,
) -> None:
    """#TODO
    - Purpose: Set multiple key-value pairs in a namelist section
    - document inputs `nml`, `nml_docs`, `nml_module_setter`, `section`, `key`; errors `ValueError`
    [Previous docstring:
    Set multiple key-value pairs in a namelist section.
    ]
    """
    if section not in nml:
        nml[section] = {}
    if section not in nml_docs:
        nml_docs[section] = {}
    if raise_conflict and key in nml[section] and nml[section][key] != value:
        raise ValueError(
            f"Conflict detected in module '{nml_module_setter}': {key} already exists in section {section} with value {nml[section][key]}, cannot set to {value}! (use manual override)"
        )
    nml[section][key] = value
    nml_docs[section][key] = f"{value} (Set by {nml_module_setter} module)"


@dataclass
class simulation_module(ABC):
    """#TODO
    - Purpose: Detached configuration bound explicitly to a simulation via ``sim.add()``
    - document fields `_sim`, `module_name`, `do_config_done`, `prepare_calculation_done`, `_prepare_in_progress`
    [Previous docstring:
    Detached configuration bound explicitly to a simulation via ``sim.add()``.
    ]
    """

    _sim: "dales_simulation | None" = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
        metadata={"serialize": False},
    )
    module_name: str | None = field(
        default=None, init=False, metadata={"serialize": False}
    )
    do_config_done: bool = field(
        default=False, init=False, metadata={"serialize": False}
    )
    prepare_calculation_done: bool = field(
        default=False, init=False, metadata={"serialize": False}
    )
    _prepare_in_progress: bool = field(
        default=False,
        init=False,
        repr=False,
        compare=False,
        metadata={"serialize": False},
    )
    _provided_forcings: ForcingSet | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
        metadata={"serialize": False},
    )
    check_settings_done: bool = field(
        default=False, init=False, metadata={"serialize": False}
    )
    write_files_done: bool = field(
        default=False, init=False, metadata={"serialize": False}
    )
    _attachment_initialized: bool = field(
        default=False,
        init=False,
        repr=False,
        compare=False,
        metadata={"serialize": False},
    )

    forcing_priority: ClassVar[int] = USER_FORCING_PRIORITY
    """Priority of this module's forcings when several modules provide the same variable."""

    @property
    def sim(self) -> "dales_simulation":
        """#TODO
        - Purpose: Return the bound simulation, raising for detached configurations
        - document errors `RuntimeError`
        [Previous docstring:
        Return the bound simulation, raising for detached configurations.
        ]
        """
        if self._sim is None:
            raise RuntimeError(
                "Module is detached; attach it with sim.add(module) first"
            )
        return self._sim

    def _attach_to_sim(self, sim: "dales_simulation") -> None:
        """#TODO
        - Purpose: Bind before invoking subclass attachment hooks
        - document inputs `sim`; errors `TypeError`, `ValueError`
        [Previous docstring:
        Bind before invoking subclass attachment hooks.
        ]
        """
        from moda.modular.dales_simulation import dales_simulation

        if not isinstance(sim, dales_simulation):
            raise TypeError("sim must be a dales_simulation instance")
        if self._sim is not None and self._sim is not sim:
            raise ValueError("Module belongs to a different simulation")
        if self._attachment_initialized:
            return
        self._sim = sim
        self._initialize_from_sim(sim)
        self._attachment_initialized = True

    def apply_namelist_from_fields(self) -> None:
        """#TODO
        - Purpose: Apply dataclass field values to the namelist using field metadata
        - Key detail: Namelist bindings are declared with ``nml_field`` / ``NamelistSpec``
        [Previous docstring:
        Apply dataclass field values to the namelist using field metadata.

                Namelist bindings are declared with ``nml_field`` / ``NamelistSpec``.
                        Other field metadata keys include:

                        * ``forcing_var``: Variable whose t=0 value (from another module's time
                            series, such as LS2D) replaces a plain value of this field.

        ]
        """

        for dataclass_field in fields(self):
            spec = get_namelist_spec(dataclass_field)
            if spec is None:
                continue
            value = getattr(self, dataclass_field.name)
            if dataclass_field.metadata:
                forcing_var = dataclass_field.metadata.get("forcing_var")
            else:
                forcing_var = None
            if forcing_var is not None and not isinstance(value, TimeDependentScalar):
                external_value = self._external_forcing_start_value(forcing_var)
                if external_value is not None:
                    logger.info(
                        "%s: '%s' taken from provided time series at t=0 (%s)",
                        self.module_name,
                        dataclass_field.name,
                        external_value,
                    )
                    value = external_value
            if isinstance(value, TimeDependentScalar):
                value = value.value_at_start()
            if value is None:
                if spec.required:
                    raise ValueError(
                        f"Module '{self.module_name}' requires '{dataclass_field.name}'"
                    )
                continue
            targets = spec.targets(dataclass_field.name)
            multiple = isinstance(spec.section, tuple) or isinstance(spec.key, tuple)
            if multiple and isinstance(value, dict):
                for target, item in value.items():
                    section, key = target.split(":", 1)
                    self.set_nml_section(
                        section, key, item, raise_conflict=spec.raise_conflict
                    )
                continue
            values = (
                value
                if multiple and isinstance(value, list)
                else [value] * len(targets)
            )
            for (section, key), item in zip(targets, values, strict=True):
                self.set_nml_section(
                    section, key, item, raise_conflict=spec.raise_conflict
                )

    def set_nml_section(
        self,
        section: str,
        key: str,
        value: Any,
        raise_conflict: bool = False,
    ) -> None:
        """#TODO
        - Purpose: Helper to set a single namelist section/key from within module methods
        - document inputs `section`, `key`, `value`, `raise_conflict`
        [Previous docstring:
        Helper to set a single namelist section/key from within module methods.
        ]
        """
        set_nml_section(
            self.nml,
            self.nml_docs,
            self.module_name or type(self).__name__,
            section,
            key,
            value,
            raise_conflict=raise_conflict,
        )

    @property
    def grid(self) -> "GridDales":
        """#TODO
        - Purpose: Access grid from parent simulation
        - document errors `ValueError`
        [Previous docstring:
        Access grid from parent simulation.
        ]
        """
        if self.sim.grid is None:
            raise ValueError("Grid is not initialized in the parent simulation.")
        return self.sim.grid

    @property
    def output_path(self) -> Path:
        """#TODO
        - Purpose: Access output_path from parent simulation
        - State the relevant inputs, outputs, and behavior from this implementation
        [Previous docstring:
        Access output_path from parent simulation.
        ]
        """
        return self.sim.output_path

    @property
    def nml(self) -> Namelist:
        """#TODO
        - Purpose: Access namelist from parent simulation
        - State the relevant inputs, outputs, and behavior from this implementation
        [Previous docstring:
        Access namelist from parent simulation.
        ]
        """
        return self.sim.nml

    @property
    def nml_docs(self) -> NamelistDoc:
        """#TODO
        - Purpose: Access namelist documentation from parent simulation
        - State the relevant inputs, outputs, and behavior from this implementation
        [Previous docstring:
        Access namelist documentation from parent simulation.
        ]
        """
        return self.sim.nml_docs

    @property
    def exp_id(self) -> int:
        """#TODO
        - Purpose: Access experiment ID from parent simulation
        - document result `exp_id`; errors `RuntimeError`
        [Previous docstring:
        Access experiment ID from parent simulation.
        ]
        """
        exp_id = self.sim.exp_id
        if exp_id is None:
            raise RuntimeError("Experiment ID is not initialized")
        return exp_id

    @property
    def required_folder_list(self) -> list[str]:
        """#TODO
        - Purpose: Access required_folder_list from parent simulation
        - Key detail: This is used by modules that need to register additional
        [Previous docstring:
        Access required_folder_list from parent simulation.

                This is used by modules that need to register additional
                folders whose contents must be linked or copied to the
                runtime directory (e.g. emissions, radiation tables).

        ]
        """

        return self.sim.required_folder_list

    def retrieve_module[T: simulation_module](self, module_name: type[T]) -> T:
        """#TODO
        - Purpose: Helper to retrieve another module from the parent simulation by name
        - document inputs `module_name`; result `self.sim.retrieve_module`; errors `KeyError`
        [Previous docstring:
        Helper to retrieve another module from the parent simulation by name.
        ]
        """
        try:
            return self.sim.retrieve_module(module_name)
        except KeyError:
            raise KeyError(
                f"Module with name '{module_name}' not found in simulation for retrieval by module '{self.module_name}'"
            )

    def module_exists(self, module_name: type["simulation_module"]) -> bool:
        """#TODO
        - Purpose: Check if a module with the given name exists in the parent simulation
        - document inputs `module_name`; result `self.sim.module_exists`
        [Previous docstring:
        Check if a module with the given name exists in the parent simulation.
        ]
        """
        return self.sim.module_exists(module_name)

    def _initialize_from_sim(self, sim: "dales_simulation") -> None:
        """#TODO
        - Purpose: Optional hook for simulation-specific attachment side effects
        - document inputs `sim`
        [Previous docstring:
        Optional hook for simulation-specific attachment side effects.
        ]
        """
        # TODO add sim here?

    def do_config(self) -> None:
        """#TODO
        - Purpose: Configure namelist and settings for this module
        - Key detail: This is called before prepare_calculation() and should be used by
        [Previous docstring:
        Configure namelist and settings for this module.

                This is called before prepare_calculation() and should be used by
                configuration modules (like DomainConfigModule, RunConfigModule, etc.)
                to set up namelist parameters.

                Default implementation does nothing. Override in subclasses as needed.

        ]
        """

    def check_settings(self) -> None:
        """#TODO
        - Purpose: Check and validate settings for this module
        - Key detail: This is called after all do_config() methods have completed, allowing
        [Previous docstring:
        Check and validate settings for this module.

                This is called after all do_config() methods have completed, allowing
                modules to check for conflicts and validate that the full configuration
                is valid.

                Default implementation does nothing. Override in subclasses as needed.

        ]
        """

    def prepare_calculation(self) -> None:
        """#TODO
        - Purpose: Prepare data and setup for calculations
        - State the relevant inputs, outputs, and behavior from this implementation
        [Previous docstring:
        Prepare data and setup for calculations.
        ]
        """

    def write_files(self) -> None:
        """#TODO
        - Purpose: Write output files for this module
        - State the relevant inputs, outputs, and behavior from this implementation
        [Previous docstring:
        Write output files for this module.
        ]
        """

    def plot_files(self) -> None:
        """Plot module outputs after all shared simulation files are written."""

    def ensure_prepared(self) -> None:
        """#TODO
        - Purpose: Run ``prepare_calculation`` once; safe to call from dependent modules
        - document errors `RuntimeError`
        [Previous docstring:
        Run ``prepare_calculation`` once; safe to call from dependent modules.
        ]
        """

        if self.prepare_calculation_done:
            return
        if getattr(self, "_prepare_in_progress", False):
            raise RuntimeError(
                f"Circular prepare dependency involving module '{self.module_name}'"
            )
        self._prepare_in_progress = True
        try:
            self.prepare_calculation()
        finally:
            self._prepare_in_progress = False
        self.prepare_calculation_done = True

    @staticmethod
    def _forcing_var_name(dataclass_field: Field[Any]) -> str | None:
        meta: Any = dataclass_field.metadata or {}
        if "forcing_var" in meta:
            forcing_var = meta["forcing_var"]
            return forcing_var if isinstance(forcing_var, str) else None
        if dataclass_field.name in get_var_by_name():
            return dataclass_field.name
        return None

    def provided_forcings(self) -> ForcingSet:
        """#TODO
        - Purpose: ``provide_forcings()``, evaluated only once
        - document errors `RuntimeError`
        [Previous docstring:
        ``provide_forcings()``, evaluated only once.
        ]
        """
        if getattr(self, "_provided_forcings", None) is None:
            self._provided_forcings = self.provide_forcings()
        if self._provided_forcings is None:
            raise RuntimeError("Forcing provider returned no ForcingSet")
        return self._provided_forcings

    def provide_forcings(self) -> ForcingSet:
        """#TODO
        - Purpose: Forcings provided by this module
        - Key detail: The default exposes dataclass fields holding a ``TimeDependentScalar``
        [Previous docstring:
        Forcings provided by this module.

                The default exposes dataclass fields holding a ``TimeDependentScalar``
                as time series of the variable named by ``metadata["forcing_var"]``
                (or by the field name). Override for richer providers.

        ]
        """

        forcings = ForcingSet()
        if not is_dataclass(self):
            return forcings
        for dataclass_field in fields(self):
            value = getattr(self, dataclass_field.name, None)
            if not isinstance(value, TimeDependentScalar):
                continue
            var_name = self._forcing_var_name(dataclass_field)
            if var_name is None:
                raise ValueError(
                    f"Module '{self.module_name}' field '{dataclass_field.name}' holds a TimeDependentScalar "
                    "but maps to no known variable; set metadata['forcing_var']"
                )
            forcings.series[var_name] = value.as_series(var_name).assign_attrs(
                var_attrs(get_var_by_name()[var_name])
            )
        return forcings

    def _external_forcing_start_value(self, var_name: str) -> float | None:
        """#TODO
        - Purpose: t=0 value of a series for ``var_name`` provided by another module, if any
        - document inputs `var_name`; result `float`
        [Previous docstring:
        t=0 value of a series for ``var_name`` provided by another module, if any.
        ]
        """

        if not self.check_settings_done:
            return None
        series = self.sim.forcings().series.get(var_name)
        if series is None or Z_DIM in series.dims:
            return None
        return float(value_at(series, 0.0))
