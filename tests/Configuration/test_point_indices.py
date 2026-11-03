import pytest

from moda.Configuration.output_modules import prepare_point_indices


@pytest.mark.parametrize("allow_idx_list", [True, False])
@pytest.mark.parametrize("z_idx", [None, [5, 6]])
def test_point_indices_preserve_list_mode_and_optional_z(allow_idx_list, z_idx):
    """#TODO
    - Purpose: List mode keeps all requested indices; scalar mode selects the first and optional z
    - document inputs `allow_idx_list`, `z_idx`
    [Previous docstring:
    List mode keeps all requested indices; scalar mode selects the first and optional z.
    ]
    """
    """List mode retains all indices, while scalar mode selects the first and optional z value."""
    result = prepare_point_indices(
        "test",
        None,
        allow_idx_list=allow_idx_list,
        x_idx=[1, 2],
        y_idx=[3, 4],
        z_idx=z_idx,
    )
    if allow_idx_list:
        assert result == ([1, 2], [3, 4], z_idx)
    else:
        assert result == (1, 3, 5 if z_idx is not None else None)


@pytest.mark.parametrize("allow_idx_list", [True, False])
def test_point_indices_validate_vertical_lengths(allow_idx_list):
    """#TODO
    - Purpose: A z-index list with a different length from x/y raises ValueError
    - document inputs `allow_idx_list`
    [Previous docstring:
    A z-index list with a different length from x/y raises ValueError.
    ]
    """
    """A vertical index list with a mismatched length raises ValueError."""
    with pytest.raises(ValueError, match="matching lengths"):
        prepare_point_indices(
            "test",
            None,
            allow_idx_list=allow_idx_list,
            x_idx=[1, 2],
            y_idx=[3, 4],
            z_idx=[5],
        )


def test_point_indices_require_grid_for_coordinates():
    """#TODO
    - Purpose: Coordinate-based selection without an attached grid raises RuntimeError
    - State the relevant inputs, outputs, and behavior from this implementation
    [Previous docstring:
    Coordinate-based selection without an attached grid raises RuntimeError.
    ]
    """
    """Coordinate-based indices require an attached grid and otherwise raise RuntimeError."""
    with pytest.raises(RuntimeError, match="attached GridDales"):
        prepare_point_indices("test", None, x=1.0, y=2.0)
