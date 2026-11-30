import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from moda.module_registry import register_module

logger = logging.getLogger(__name__)
logger.debug("Entered module: %s", __name__)


class GeometryModifier(Protocol):
    """#TODO
    - Purpose: Horizontal meshes required to evaluate geometry masks
    - document fields `meshx`, `meshy`, `idxmesh`, `idymesh`; base contract `Protocol`
    [Previous docstring:
    Horizontal meshes required to evaluate geometry masks.
    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import AllMask
    >>> grid = SimpleNamespace(meshx=np.zeros((1, 1)))
    >>> AllMask().to_mask(grid).tolist()
    [[True]]
    """

    meshx: npt.NDArray[np.floating[Any]]
    meshy: npt.NDArray[np.floating[Any]]
    idxmesh: npt.NDArray[np.integer[Any]]
    idymesh: npt.NDArray[np.integer[Any]]


@register_module
@dataclass
class AllMask:
    """#TODO
    - Purpose: Select the full 2D horizontal domain
    - State the relevant inputs, outputs, and behavior from this implementation
    [Previous docstring:
    Select the full 2D horizontal domain.
    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import AllMask
    >>> grid = SimpleNamespace(meshx=np.zeros((1, 2)))
    >>> AllMask().to_mask(grid).tolist()
    [[True, True]]
    """

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        return np.ones_like(modifier.meshx, dtype=bool)


@register_module
@dataclass
class CircleRealMask:
    """#TODO
    - Purpose: Circular mask in real-space coordinates (meters)
    - document fields `x0`, `y0`, `size`
    [Previous docstring:
    Circular mask in real-space coordinates (meters).
    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import CircleRealMask
    >>> grid = SimpleNamespace(meshx=np.array([[0, 2]]), meshy=np.array([[0, 0]]))
    >>> CircleRealMask(x0=0, y0=0, size=1).to_mask(grid).tolist()
    [[True, False]]
    """

    x0: float
    y0: float
    size: float

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        mask = (modifier.meshx - self.x0) ** 2 + (
            modifier.meshy - self.y0
        ) ** 2 <= self.size**2
        return mask


@register_module
@dataclass
class RectangleRealMask:
    """#TODO
    - Purpose: Rectangular mask in real-space coordinates (meters)
    - document fields `minx`, `maxx`, `miny`, `maxy`
    [Previous docstring:
    Rectangular mask in real-space coordinates (meters).
    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import RectangleRealMask
    >>> grid = SimpleNamespace(meshx=np.array([[0, 2]]), meshy=np.array([[0, 0]]))
    >>> RectangleRealMask(minx=-1, maxx=1, miny=-1, maxy=1).to_mask(grid).tolist()
    [[True, False]]
    """

    minx: float
    maxx: float
    miny: float
    maxy: float

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        return (
            (modifier.meshx >= self.minx)
            & (modifier.meshx <= self.maxx)
            & (modifier.meshy >= self.miny)
            & (modifier.meshy <= self.maxy)
        )


@register_module
@dataclass
class RectangleIdxMask:
    """#TODO
    - Purpose: Rectangular mask in index-space coordinates
    - document fields `minx`, `maxx`, `miny`, `maxy`
    [Previous docstring:
    Rectangular mask in index-space coordinates.
    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import RectangleIdxMask
    >>> grid = SimpleNamespace(idxmesh=np.array([[0, 1]]), idymesh=np.array([[0, 0]]))
    >>> RectangleIdxMask(minx=0, maxx=0, miny=0, maxy=0).to_mask(grid).tolist()
    [[True, False]]
    """

    minx: int
    maxx: int
    miny: int
    maxy: int

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        return (
            (modifier.idxmesh >= self.minx)
            & (modifier.idxmesh <= self.maxx)
            & (modifier.idymesh >= self.miny)
            & (modifier.idymesh <= self.maxy)
        )


@register_module
@dataclass
class CircleIdxMask:
    """#TODO
    - Purpose: Circular mask in index-space coordinates
    - document fields `idx0`, `idy0`, `size`
    [Previous docstring:
    Circular mask in index-space coordinates.
    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import CircleIdxMask
    >>> grid = SimpleNamespace(idxmesh=np.array([[0, 2]]), idymesh=np.array([[0, 0]]))
    >>> CircleIdxMask(idx0=0, idy0=0, size=1).to_mask(grid).tolist()
    [[True, False]]
    """

    idx0: int
    idy0: int
    size: float

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        return (modifier.idxmesh - self.idx0) ** 2 + (
            modifier.idymesh - self.idy0
        ) ** 2 <= self.size**2


@register_module
@dataclass
class ExplicitArrayMask:
    """#TODO
    - Purpose: Explicit boolean mask geometry
    - Key detail: The provided mask must have shape ``(jtot, itot)`` after conversion to a
    [Previous docstring:
    Explicit boolean mask geometry.

        The provided mask must have shape ``(jtot, itot)`` after conversion to a
        numpy array and will be interpreted as a boolean selection.

    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import ExplicitArrayMask
    >>> grid = SimpleNamespace(meshx=np.zeros((1, 2)))
    >>> ExplicitArrayMask([[1, 0]]).to_mask(grid).tolist()
    [[True, False]]
    """

    mask: Any

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        mask_arr = np.asarray(self.mask)
        if mask_arr.shape != modifier.meshx.shape:
            raise ValueError(
                "ExplicitArrayMask shape mismatch: "
                f"expected {modifier.meshx.shape}, got {mask_arr.shape}"
            )
        return mask_arr.astype(bool)


@register_module
@dataclass
class FuncMask:
    """#TODO
    - Purpose: Explicit boolean function geometry
    - Key detail: The provided function must return a boolean array with shape ``(jtot, itot)``
    [Previous docstring:
    Explicit boolean function geometry.

        The provided function must return a boolean array with shape ``(jtot, itot)``
        after conversion to a numpy array and will be interpreted as a boolean selection.

    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import FuncMask
    >>> grid = SimpleNamespace(meshx=np.array([[0.0, 1.0]]))
    >>> FuncMask(lambda mesh: mesh.meshx > 0).to_mask(grid).tolist()
    [[False, True]]
    """

    func: Callable[[GeometryModifier], np.ndarray]

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        mask_arr = np.asarray(self.func(modifier))
        if mask_arr.shape != modifier.meshx.shape:
            raise ValueError(
                "FuncMask shape mismatch: "
                f"expected {modifier.meshx.shape}, got {mask_arr.shape}"
            )
        return mask_arr.astype(bool)


@register_module
@dataclass
class CheckerboardIdxMask:
    """#TODO
    - Purpose: Checkerboard mask in index-space coordinates
    - Key detail: Cells are grouped in square blocks of size ``block`` (in grid cells)
    [Previous docstring:
    Checkerboard mask in index-space coordinates.

        Cells are grouped in square blocks of size ``block`` (in grid cells).
        ``phase_x`` and ``phase_y`` shift the checkerboard pattern in index space.

    ]

    >>> from types import SimpleNamespace
    >>> import numpy as np
    >>> from moda.Geometry.masks import CheckerboardIdxMask
    >>> grid = SimpleNamespace(idxmesh=np.array([[0, 1]]), idymesh=np.array([[0, 0]]))
    >>> CheckerboardIdxMask().to_mask(grid).tolist()
    [[True, False]]
    """

    block: int = 1
    phase_x: int = 0
    phase_y: int = 0
    select_even: bool = True

    def to_mask(self, modifier: GeometryModifier) -> npt.NDArray[np.bool_]:
        if self.block <= 0:
            raise ValueError(f"CheckerboardIdxMask.block must be > 0, got {self.block}")

        parity: npt.NDArray[np.bool_] = (
            ((modifier.idxmesh - self.phase_x) // self.block)
            + ((modifier.idymesh - self.phase_y) // self.block)
        ) % 2 == 0
        if self.select_even:
            return parity
        return ~parity


MaskSpec = (
    AllMask
    | CircleRealMask
    | RectangleRealMask
    | RectangleIdxMask
    | CircleIdxMask
    | ExplicitArrayMask
    | FuncMask
    | CheckerboardIdxMask
)
