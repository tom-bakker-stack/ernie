import mlx.core as mx
from typing import Any, Callable, ClassVar, cast, dataclass_transform

# Activation type
Activation = Callable[[mx.array], mx.array]

# Type for generating weights of a model
Generator = Callable[[int, int, mx.Dtype, int], mx.array]

@dataclass_transform(kw_only_default=True)
class Params(dict):
    """Base of parameter trees: a ``dict`` with typed attribute access.

    Subclasses declare fields like a dataclass. Instances are plain dicts
    underneath, so ``mx.grad``, ``tree_flatten`` and ``**`` unpacking work as
    usual; ``p.W`` is the same as ``p["W"]``. A field set to ``None`` is left
    out of the dict, so the tree holds arrays only.

    MLX returns plain dicts from ``mx.grad`` and ``tree_map``.

    Examples
    --------
    >>> class P(Params):
    ...     W: mx.array
    ...     b: mx.array | None = None
    >>> p = P(W=mx.ones((2,)))
    >>> sorted(p), p.W.shape, p.b
    (['W'], (2,), None)
    """
    # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author

    _defaults: ClassVar[dict[str, Any]] = {}

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        # Collect defaults (inherited first) and remove them from the class,
        # so attribute lookup falls through to the dict via __getattr__
        defaults: dict[str, Any] = {}
        for base in reversed(cls.__mro__[1:]):
            defaults.update(getattr(base, "_defaults", {}))
        for k in getattr(cls, "__annotations__", {}):
            if k in cls.__dict__:
                defaults[k] = cls.__dict__[k]
                delattr(cls, k)
        cls._defaults = defaults

    def __init__(self, **kw: Any) -> None:
        super().__init__({k: v for k, v in kw.items() if v is not None})

    def __getattr__(self, k: str) -> Any:
        if k in self:
            return self[k]
        if k in self._defaults:
            return self._defaults[k]
        raise AttributeError(k)

    def __setattr__(self, k: str, v: Any) -> None:
        # None removes the key, as in __init__
        if v is None:
            self.pop(k, None)
        else:
            self[k] = v

    def __str__(self) -> str:
        """Table of the parameters: path, shape, dtype and size; ``print(p)`` shows it.

        Works for any tree. Each element of a list (e.g. the layers of a model)
        is a group: divided from its neighbours and closed by a subtotal row.

        Examples
        --------
        >>> class P(Params):
        ...     W: mx.array
        ...     b: mx.array | None = None
        >>> print(P(W=mx.ones((2, 3)), b=mx.zeros((3,))))
        +-------+--------+---------+--------+
        | name  | shape  | dtype   | params |
        +-------+--------+---------+--------+
        | W     | (2, 3) | float32 |      6 |
        | b     | (3,)   | float32 |      3 |
        +-------+--------+---------+--------+
        | total |        |         |      9 |
        +-------+--------+---------+--------+
        """
        # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
        from mlx.utils import tree_flatten
        from prettytable import PrettyTable

        # Path up to the first list index, e.g. "layers.3"; None outside lists
        def group(path: str) -> str | None:
            parts = path.split(".")
            i = next((i for i, s in enumerate(parts) if s.isdigit()), None)
            return None if i is None else ".".join(parts[:i + 1])

        t = PrettyTable(["name", "shape", "dtype", "params"], align="l")
        t.align["params"] = "r"
        # tree_flatten is typed list | dict; without a destination it returns a list
        leaves = cast(list[tuple[str, Any]], tree_flatten(self))
        total = sub = 0
        for n, (k, v) in enumerate(leaves):
            g = group(k)
            nxt = group(leaves[n + 1][0]) if n + 1 < len(leaves) else None
            # Divider after an ungrouped row when a group or the total follows
            div = g is None and (nxt is not None or n + 1 == len(leaves))
            if isinstance(v, mx.array):
                total, sub = total + v.size, sub + v.size
                t.add_row([k, str(v.shape), str(v.dtype).split(".")[-1], f"{v.size:,}"], divider=div)
            else:
                t.add_row([k, repr(v), "", ""], divider=div)
            # Group ends: subtotal and divider
            if g is not None and nxt != g:
                t.add_row([f"{g} total", "", "", f"{sub:,}"], divider=True)
            if g != nxt:
                sub = 0
        t.add_row(["total", "", "", f"{total:,}"])
        return t.get_string()
