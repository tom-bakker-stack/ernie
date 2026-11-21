import mlx.core as mx
from util.decorators import config_parse
from dataclasses import dataclass
from nn.dtypes import Config


@dataclass
class LayerNormConfig(Config):
    """Parameters of a layer normalisation, passed as ``LayerNorm.f(X, **config)``.

    Attributes
    ----------
    gamma : mx.array
        Scale of shape ``(d,)``, one per feature; usually initialised to ones.
    beta : mx.array
        Shift of shape ``(d,)``, one per feature; usually initialised to zeros.
    """

    gamma: mx.array
    beta: mx.array

class LayerNorm:

    @staticmethod
    @config_parse
    def f(
        X       : mx.array,
        gamma   : mx.array,
        beta    : mx.array,
        eps     : float = 1e-5
    ) -> mx.array:
        """Layer normalisation over the last axis.

        ``LayerNorm(x) = gamma * (x - mean(x)) / sqrt(var(x) + eps) + beta``,
        with ``mean`` and ``var`` taken per row over the ``d`` features.

        Parameters
        ----------
        X : mx.array
            Input of shape ``(..., d)``.
        gamma : mx.array
            Scale of shape ``(d,)``.
        beta : mx.array
            Shift of shape ``(d,)``.
        eps : float, default 1e-5
            Added to the variance to avoid division by zero.

        Returns
        -------
        mx.array
            Output of the same shape as ``X``; before ``gamma`` and ``beta``,
            each row has mean 0 and variance 1.

        Examples
        --------
        >>> X = mx.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        >>> Y = LayerNorm.f(X, mx.ones((3,)), mx.zeros((3,)))
        >>> [[round(v, 4) for v in row] for row in Y.tolist()]
        [[-1.2247, 0.0, 1.2247], [-1.2247, 0.0, 1.2247]]
        """
        # Computing mean and variance per token
        mu, var = X.mean(axis=-1, keepdims=True), X.var(axis=-1, keepdims=True)
        # Layer normalisation
        return (X - mu) / mx.sqrt(var + eps) * gamma + beta