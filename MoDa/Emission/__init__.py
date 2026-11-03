"""#TODO
- Purpose: Public API for emission modules
- State the relevant inputs, outputs, and behavior from this implementation
[Previous docstring:
Public API for emission modules.
]
"""

from .emission import (
    EmissionModule,
    EmissionPointSource,
    EmissionTracer,
)

__all__ = [
    "EmissionModule",
    "EmissionPointSource",
    "EmissionTracer",
]
