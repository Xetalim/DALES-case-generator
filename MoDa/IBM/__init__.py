"""#TODO
- Purpose: Public API for immersed boundary (IBM) modules
- State the relevant inputs, outputs, and behavior from this implementation
[Previous docstring:
Public API for immersed boundary (IBM) modules.
]
"""

from .ibm import IBMModule
from .ibm_data_sources import (
    FromAHN,
    FromGlobalDEM,
    IBMModification,
    IBMModifications,
    IBMPostProcessing,
    IBMSourceSpec,
)

__all__ = [
    "FromAHN",
    "FromGlobalDEM",
    "IBMModification",
    "IBMModifications",
    "IBMPostProcessing",
    "IBMModule",
    "IBMSourceSpec",
]
