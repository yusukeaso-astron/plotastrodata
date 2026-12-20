"""Path and numeric input aliases shared by modules without Pydantic models."""
from os import PathLike

import numpy as np

IntegerScalar = int | np.integer
FloatInput = float | np.floating
PathInput = str | PathLike[str]
RealScalar = IntegerScalar | FloatInput
