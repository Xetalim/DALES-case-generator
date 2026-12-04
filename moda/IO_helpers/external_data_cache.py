"""#TODO
- Purpose: Generic helpers for caching generated and downloaded data
- identify public entry points `cache_root`
[Previous docstring:
Generic helpers for caching generated and downloaded data.
]
"""

from __future__ import annotations

import logging
import pathlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from moda.modular.dales_simulation import dales_simulation

logger = logging.getLogger(__name__)

CASE_ATTRIBUTION_DIRNAME = "external_data_attribution"


def cache_root(cache_name: str, sim: dales_simulation | None = None) -> pathlib.Path:
    """#TODO
    - Purpose: Return the cache directory for a named helper cache
    - document inputs `cache_name`, `sim`; result `root`
    [Previous docstring:
    Return the cache directory for a named helper cache.
    ]
    """
    machine_root = sim.machine_conf.cache_root if sim is not None else None
    if machine_root not in (None, ""):
        root = Path(machine_root).expanduser()
    else:
        root = pathlib.Path.cwd() / "COG_CACHE"
    root = root / cache_name
    root.mkdir(parents=True, exist_ok=True)
    return root
