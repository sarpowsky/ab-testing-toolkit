"""Shared helpers for result objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


class ResultMixin:
    """Mixin adding dictionary conversion to result dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain, JSON-serialisable dictionary.

        NumPy scalars and arrays are converted to Python built-ins.
        """
        raw = asdict(self)  # type: ignore[call-overload]
        return {key: _to_builtin(value) for key, value in raw.items()}


def _to_builtin(value: Any) -> Any:
    """Recursively convert NumPy/array-like objects to built-in Python types."""
    if isinstance(value, dict):
        return {k: _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


@dataclass
class BaseResult(ResultMixin):
    """Base dataclass for public results."""

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_builtin(getattr(self, f.name)) for f in fields(self)}
