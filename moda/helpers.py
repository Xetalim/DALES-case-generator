"""#TODO
- Purpose: Shared helpers for moda
- identify public entry points `package_resource_path`
[Previous docstring:
Shared helpers for moda.
]
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources
from pathlib import Path


@contextmanager
def package_resource_path(*parts: str) -> Iterator[Path]:
    """#TODO
    - Purpose: Yield a filesystem path for a resource bundled with moda
    - document inputs `*parts`
    [Previous docstring:
    Yield a filesystem path for a resource bundled with moda.
    ]
    """
    resource = resources.files("moda").joinpath("resources", *parts)
    with resources.as_file(resource) as path:
        yield path
