"""Shared helpers for result objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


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


def dataclass_to_dict(obj: Any) -> dict[str, Any]:
    """Recursively convert a (possibly nested) result dataclass to built-ins."""
    return {k: _to_builtin(v) for k, v in asdict(obj).items()}


class ResultMixin:
    """Mixin adding dictionary conversion to result dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain, JSON-serialisable dictionary."""
        return dataclass_to_dict(self)


@dataclass
class BaseResult(ResultMixin):
    """Base dataclass for public results."""
