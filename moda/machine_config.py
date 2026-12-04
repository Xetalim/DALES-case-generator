from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class MachineConfig:
    """Machine-specific paths and job settings for a simulation.

    >>> from moda import MachineConfig
    >>> config = MachineConfig(output_path="./cases", numcores=4)
    >>> config.numcores
    4
    """

    output_path: str | Path | None = None
    dales_exec: str | Path | None = None
    numcores: int = 1
    debugger: str | None = None
    job_template: str | Path | None = None
    partition: str | None = None
    queue: str | None = None
    source_path: str | Path | None = None
    cache_root: str | Path | None = None
    ls2d_era5_path: str | Path | None = None
    ls2d_arco_path: str | Path | None = None

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> MachineConfig:
        """Convert a legacy machine configuration mapping.

        >>> from moda import MachineConfig
        >>> config = MachineConfig.from_dict({"job_conf": {"numcores": 2}})
        >>> config.numcores
        2
        """
        root = dict(config)
        job_value = root.pop("job_conf", {})
        case_value = root.pop("case_conf", {})
        ls2d_value = root.pop("ls2d_conf", {})
        if not all(
            isinstance(value, Mapping) for value in (job_value, case_value, ls2d_value)
        ):
            raise ValueError("job_conf, case_conf and ls2d_conf must be mappings")
        job = dict(job_value)
        case = dict(case_value)
        ls2d = dict(ls2d_value)
        cache_keys = (
            "external_data_cache_root",
            "external_data_cache_dir",
            "cache_root",
            "cache_dir",
            "COG_CACHE",
            "cog_cache",
        )
        cache_root = next(
            (
                section[key]
                for keys in (cache_keys[:4], cache_keys[4:])
                for section in (root, case)
                for key in keys
                if key in section and section[key] not in (None, "")
            ),
            None,
        )
        for key in cache_keys:
            root.pop(key, None)
            case.pop(key, None)
        output_path = case.pop("BASE_OUTPUT_PATH", None)
        dales_exec = job.pop("dales_exec", None)
        numcores = job.pop("numcores", 1)
        debugger = job.pop("debugger", None)
        job_template = job.pop("job_template", None)
        partition = job.pop("partition", None)
        queue = job.pop("queue", None)
        source_path = case.pop("SOURCE_PATH", None)
        ls2d_era5_path = ls2d.pop("era5_path", None)
        ls2d_arco_path = ls2d.pop("arco_path", None)
        for name, remaining in (
            ("root", root),
            ("job_conf", job),
            ("case_conf", case),
            ("ls2d_conf", ls2d),
        ):
            if remaining:
                raise ValueError(
                    f"unknown {name} settings: {', '.join(sorted(remaining))}"
                )
        return cls(
            output_path=output_path,
            dales_exec=dales_exec,
            numcores=numcores,
            debugger=debugger,
            job_template=job_template,
            partition=partition,
            queue=queue,
            source_path=source_path,
            cache_root=cache_root,
            ls2d_era5_path=ls2d_era5_path,
            ls2d_arco_path=ls2d_arco_path,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> MachineConfig:
        """Load a legacy machine configuration from YAML.

        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> from moda import MachineConfig
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "machine.yaml"
        ...     _ = path.write_text("job_conf:\\n  numcores: 2\\n", encoding="utf-8")
        ...     config = MachineConfig.from_yaml(path)
        >>> config.numcores
        2
        """
        with Path(path).expanduser().open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, Mapping):
            raise ValueError("Machine configuration YAML must contain a mapping")
        return cls.from_dict(config)
