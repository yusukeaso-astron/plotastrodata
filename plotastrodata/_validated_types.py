"""Pydantic field types for analysis and plotting configurations."""
from collections.abc import Callable
from typing import Annotated, Any

import numpy as np
from pydantic import WrapValidator

from plotastrodata._type_utils import FloatScalar


def _validate_float(value: Any, handler: Callable) -> FloatScalar:
    """Preserve extended precision before Pydantic coerces other values."""
    return value if isinstance(value, np.longdouble) else handler(value)


ValidatedFloat = Annotated[FloatScalar, WrapValidator(_validate_float)]

# Plotting converts inputs to lists and validates shape/completeness separately.
ValidatedBeamTriple = list[ValidatedFloat | None]
ValidatedBeams = ValidatedBeamTriple | list[ValidatedBeamTriple]
