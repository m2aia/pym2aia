"""Tolerances that carry their unit.

A tolerance is a half-width around a position ``x`` on the spectral axis: the
window is ``[x - t.half_width(x), x + t.half_width(x)]``.

Example usage::

    import m2aia as m2

    I = m2.ImzMLReader("path/to/file.imzML")
    I.GetArray(760.585, m2.ppm(5))    # +/- 5 ppm
    I.GetArray(760.585, m2.Da(0.01))  # +/- 0.01 Da
    I.GetArray(760.585, 0.01)         # a plain number is Da

    m2.ppm(5).half_width(760.585)     # 0.0038029... Da
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from numbers import Real
from typing import Optional, Tuple, Union

import numpy as np

__all__ = ["Tolerance", "ToleranceLike", "ppm", "Da", "as_tolerance", "TOLERANCE_UNITS"]

TOLERANCE_UNITS = ("da", "ppm")

# Unit ids shared with the C API (m2::ToleranceUnit)
_UNIT_IDS = {"da": 0, "ppm": 1}

_UNIT_ALIASES = {"da": "da", "dalton": "da", "ppm": "ppm"}


def _normalize_unit(unit: str) -> str:
    try:
        return _UNIT_ALIASES[str(unit).strip().lower()]
    except KeyError:
        raise ValueError(f"Unknown tolerance unit {unit!r}; use 'ppm' or 'Da'.") from None


@dataclass(frozen=True)
class Tolerance:
    """A non-negative tolerance ``value`` in ``unit`` (``"ppm"`` or ``"da"``).

    Prefer the constructors :func:`ppm` and :func:`Da`.
    """

    value: float
    unit: str

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, Real):
            raise TypeError(f"A tolerance value must be a number, got {type(self.value).__name__}.")
        if not math.isfinite(self.value) or self.value < 0:
            raise ValueError(f"A tolerance must be a finite, non-negative number, got {self.value}.")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "unit", _normalize_unit(self.unit))

    @property
    def is_ppm(self) -> bool:
        return self.unit == "ppm"

    def half_width(self, x):
        """Absolute half-width in Da around ``x`` (a number or a numpy array)."""
        if self.is_ppm:
            return self.value * 1e-6 * np.abs(x)
        if np.ndim(x):
            return np.full(np.shape(x), self.value)
        return self.value

    def window(self, x: float) -> Tuple[float, float]:
        """The closed window ``(x - half_width, x + half_width)``."""
        half = self.half_width(x)
        return x - half, x + half

    def __repr__(self) -> str:
        return f"ppm({self.value:g})" if self.is_ppm else f"Da({self.value:g})"

    def __str__(self) -> str:
        return f"{self.value:g} ppm" if self.is_ppm else f"{self.value:g} Da"


ToleranceLike = Union[Tolerance, float]


def ppm(value: float) -> Tolerance:
    """Tolerance in parts per million, relative to the position on the x axis."""
    return Tolerance(value, "ppm")


def Da(value: float) -> Tolerance:
    """Absolute tolerance in Dalton (units of the x axis)."""
    return Tolerance(value, "da")


def as_tolerance(tolerance: ToleranceLike) -> Tolerance:
    """Return ``tolerance`` as :class:`Tolerance`; a plain number is interpreted as Da."""
    if isinstance(tolerance, Tolerance):
        return tolerance
    if isinstance(tolerance, bool) or not isinstance(tolerance, (Real, np.number)):
        raise TypeError(
            f"Expected a tolerance such as m2aia.ppm(5) or m2aia.Da(0.01), got {tolerance!r}.")
    return Da(float(tolerance))


def _resolve_legacy_tolerance(tolerance: Optional[ToleranceLike], unit: Optional[str], *,
                              default_unit: str, unit_parameter: str) -> Optional[Tolerance]:
    """Resolve a tolerance from APIs that took a plain number plus a separate unit parameter.

    A :class:`Tolerance` is used as is. A plain number keeps its old meaning (``unit``, else
    ``default_unit``) and emits a DeprecationWarning, since there a plain number is not Da.
    """
    if tolerance is None:
        return None
    if isinstance(tolerance, Tolerance):
        if unit is not None:
            raise TypeError(f"Pass either a Tolerance or {unit_parameter}, not both.")
        return tolerance
    unit = default_unit if unit is None else _normalize_unit(unit)
    constructor = "ppm" if unit == "ppm" else "Da"
    warnings.warn(f"A plain tolerance number with {unit_parameter} is deprecated; "
                  f"pass m2aia.{constructor}({tolerance}) instead.", DeprecationWarning, stacklevel=3)
    return Tolerance(tolerance, unit)
