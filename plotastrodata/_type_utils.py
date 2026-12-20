"""Annotated numeric types and output-boundary precision helpers.

Pydantic field coercion and preservation of computed output types are separate
from the noncoercing input checks in _validation_utils. A 0D array is not
implicitly a scalar: _normalize_float unwraps one only when the caller
explicitly requests scalar output.
"""

from dataclasses import field
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from plotastrodata._input_types import (
    FloatInput,
    IntegerScalar,
    PathInput,
    RealScalar,
)

if TYPE_CHECKING:
    from plotastrodata._validated_types import (
        ValidatedBeams,
        ValidatedBeamTriple,
        ValidatedFloat,
    )

__all__ = [
    'BeamInput', 'FloatInput', 'FloatScalar', 'GaussianShape', 'IntegerScalar',
    'PathInput', 'Position', 'PositionPair', 'Positions', 'RealScalar',
    'RealSequence', 'ValidatedBeamTriple', 'ValidatedBeams', 'ValidatedFloat',
]


# Computed floating scalars preserve extended precision.
FloatScalar = float | np.longdouble

# Major/minor FWHM and position angle in degrees, in the relevant data frame.
GaussianShape = tuple[FloatScalar, FloatScalar, FloatScalar]

# Shared input types; validated settings are separate from uncoerced inputs.
RealSequence = list[RealScalar] | tuple[RealScalar, ...] | np.ndarray
PositionPair = tuple[RealScalar, RealScalar] | list[RealScalar] | np.ndarray
Position = str | PositionPair
Positions = Position | list[Position] | tuple[Position, ...]

# Raw analysis inputs retain their containers and scalar types.
BeamInput = np.ndarray | list[RealScalar | None] | tuple[RealScalar | None,
                                                         RealScalar | None,
                                                         RealScalar | None]

_FloatNormalizationInput = RealScalar | np.ndarray
_FloatNormalizationResult = IntegerScalar | FloatScalar | np.ndarray


@overload
def _normalize_float(value: _FloatNormalizationInput, *,
                     force_float: bool = False,
                     array_output: Literal[True]
                     ) -> np.ndarray: ...


@overload
def _normalize_float(value: np.ndarray, *,
                     force_float: bool = False,
                     array_output: None = None
                     ) -> np.ndarray: ...


@overload
def _normalize_float(value: FloatInput, *,
                     force_float: bool = False,
                     array_output: Literal[False] | None = None
                     ) -> FloatScalar: ...


@overload
def _normalize_float(value: _FloatNormalizationInput, *,
                     force_float: bool = False,
                     array_output: bool | None = None
                     ) -> _FloatNormalizationResult: ...


def _normalize_float(value: _FloatNormalizationInput, *,
                     force_float: bool = False,
                     array_output: bool | None = None
                     ) -> _FloatNormalizationResult:
    """Normalize a real numerical result at its public output boundary.

    By default, convert ordinary NumPy floating scalars to Python floats,
    leaving integers and arrays unchanged. Extended-precision floating
    scalars retain their precision.

    force_float converts scalar integers to Python floats as well.
    array_output=True preserves or restores array form via np.asarray;
    False unwraps a zero-dimensional temporary before scalar normalization;
    None preserves the result's existing scalar/array form. Arrays with
    dimensions greater than zero always remain arrays. Array dtypes are
    never changed by force_float, including for zero-dimensional arrays
    retained with array_output=True or None.
    """
    if array_output is True:
        return np.asarray(value)
    if isinstance(value, np.ndarray):
        if array_output is not False or value.ndim != 0:
            return value
        value = value[()]
    if isinstance(value, np.longdouble):
        return value
    if force_float or isinstance(value, np.floating):
        return float(value)
    return value


def _internal_field() -> Any:
    """Create a fresh field for internal state populated after initialization."""
    return field(init=False, default=None, repr=False, compare=False)


def __getattr__(name: str) -> Any:
    """Keep validated aliases available here without loading Pydantic eagerly."""
    if name in ('ValidatedFloat', 'ValidatedBeamTriple', 'ValidatedBeams'):
        from plotastrodata import _validated_types

        return getattr(_validated_types, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
