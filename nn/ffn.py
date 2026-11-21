import mlx.core as mx

from typing import Any, overload
from dataclasses import dataclass
from .dtypes import Activation, Config

@dataclass
class LinearConfig(Config):
    """Parameters of a linear layer, passed as ``Linear.f(X, config)`` or ``**config``.

    Attributes
    ----------
    W : mx.array
        Weights of shape ``(n_in, n_out)``.
    b : mx.array or float, optional
        Bias, broadcast to ``(..., n_out)``.
    act : Activation, optional
        Activation applied to the output.
    """

    W: mx.array
    b: mx.array | float | None = None
    act: Activation | None = None


class Linear:

    @overload
    @staticmethod
    def f(X: mx.array, W: LinearConfig) -> mx.array: ...

    @overload
    @staticmethod
    def f(X: mx.array, W: dict[str, Any]) -> mx.array: ...

    @overload
    @staticmethod
    def f(X: mx.array, W: mx.array) -> mx.array: ...

    @overload
    @staticmethod
    def f(X: mx.array, W: mx.array, b: mx.array | float) -> mx.array: ...

    @overload
    @staticmethod
    def f(X: mx.array, W: mx.array, *, act: Activation) -> mx.array: ...

    @overload
    @staticmethod
    def f(X: mx.array, W: mx.array, b: mx.array | float, act: Activation) -> mx.array: ...

    @staticmethod
    def f(
        X: mx.array,
        W: mx.array | LinearConfig | dict[str, Any],
        b: mx.array | float | None = None,
        act: Activation | None = None,
    ) -> mx.array:
        """Linear layer ``act(X @ W + b)``; ``b`` and ``act`` are optional.

        Parameters
        ----------
        X : mx.array
            Input of shape ``(..., n_in)``.
        W : mx.array, LinearConfig or dict
            Weights of shape ``(n_in, n_out)``, or a config or dict that holds
            ``W`` and optionally ``b`` and ``act``. With a config or dict, the
            ``b`` and ``act`` arguments are ignored.
        b : mx.array or float, optional
            Bias, broadcast to ``(..., n_out)``.
        act : Activation, optional
            Activation applied to the output.

        Returns
        -------
        mx.array
            Output of shape ``(..., n_out)``.

        Examples
        --------
        >>> X, W = mx.ones((3,)), mx.ones((3, 2))
        >>> Linear.f(X, W, 1.0).tolist()
        [4.0, 4.0]
        >>> Linear.f(X, W, act=mx.sigmoid).tolist() == mx.sigmoid(mx.array([3.0, 3.0])).tolist()
        True
        >>> Linear.f(X, LinearConfig(W=W, b=1.0)).tolist()
        [4.0, 4.0]
        >>> Linear.f(X, {"W": W, "b": 1.0}).tolist()
        [4.0, 4.0]
        """
        # Forward a config or dict as keyword arguments
        if isinstance(W, (Config, dict)):
            return Linear.f(X, **W)
        # Linear projection
        y = X @ W
        # Add bias if present
        if b is not None: y = y + b
        # Activation if present
        return y if act is None else act(y)
