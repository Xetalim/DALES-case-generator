"""#TODO
- Purpose: Common application contract for composable simulation sources
- identify public entry points `Source`
[Previous docstring:
Common application contract for composable simulation sources.
]
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class Source[Context](Protocol):
    """#TODO
    - Purpose: Apply a source to the context supplied by its owning module
    - document base contract `Protocol`
    [Previous docstring:
    Apply a source to the context supplied by its owning module.
    ]
    """

    def apply_source(self, context: Context) -> None: ...
