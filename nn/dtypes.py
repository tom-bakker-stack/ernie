import mlx.core as mx
from typing import Any, Callable
from dataclasses import dataclass, fields
from abc import ABC

# Activation type
Activation = Callable[[mx.array], mx.array]

@dataclass
class Config:
    """Base class for layer configs; subclasses are dataclasses.

    Supports ``**config`` unpacking into keyword arguments, without copying.
    """

    def keys(self) -> list[str]:
        """Return the field names."""
        return [f.name for f in fields(self)]

    def __getitem__(self, key: str) -> Any:
        """Return the value of field ``key``."""
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        """Return the fields as a shallow dict; values are not copied."""
        return {k: self[k] for k in self.keys()}
