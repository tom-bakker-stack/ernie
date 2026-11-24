import mlx.core as mx
import math
from typing import NamedTuple
from util.decorators import config_parse
from nn.dtypes import Activation
from nn.activation import softmax


class QKV(NamedTuple):
    """Queries, keys and values, each of shape ``(h, n, d_k)``."""

    Q: mx.array
    K: mx.array
    V: mx.array


@config_parse
def qkv_projection(
    X: mx.array,
    W_Q: mx.array,
    W_K: mx.array,
    W_V: mx.array,
    b_Q: mx.array | float = 0,
    b_K: mx.array | float = 0,
    b_V: mx.array | float = 0
) -> QKV:
    """Project the input to queries, keys and values for every head.

    Parameters
    ----------
    X : mx.array
        Input of shape ``(n, d_model)``.
    W_Q, W_K, W_V : mx.array
        Projections of shape ``(h, d_model, d_k)``.
    b_Q, b_K, b_V : mx.array or float, default 0
        Biases of shape ``(h, 1, d_k)``.

    Returns
    -------
    QKV
        ``Q``, ``K`` and ``V``, each of shape ``(h, n, d_k)``.
    """
    return QKV( Q = X @ W_Q + b_Q, K = X @ W_K + b_K, V = X @ W_V + b_V )


@config_parse
def scaled_dot_product_attention(
    Q: mx.array,
    K: mx.array,
    V: mx.array,
    act: Activation = softmax,
    M: mx.array | float = 0
) -> mx.array:
    """Scaled dot-product attention ``act(Q K^T / sqrt(d_k) + M) V``, per head.

    Parameters
    ----------
    Q, K, V : mx.array
        Queries, keys and values of shape ``(..., n, d_k)``.
    act : Activation, default softmax
        Normalisation of the scores over the last axis. ``mx.softmax``
        without ``axis`` normalises over the whole array; use ``softmax``
        from ``nn.activation``.
    M : mx.array or float, default 0
        Additive mask on the scores, broadcast to ``(..., n, n)``; ``-inf``
        blocks a key, ``0`` keeps it.

    Returns
    -------
    mx.array
        Output of shape ``(..., n, d_k)``; each row is a weighted mean of
        the rows of ``V``.
    """
    d_k = Q.shape[-1]
    return act(Q @ K.swapaxes(-1, -2) / math.sqrt(d_k) + M) @ V


@config_parse
def multi_head_attention(
    X: mx.array,
    W_Q : mx.array,
    W_K : mx.array,
    W_V : mx.array,
    W_O : mx.array,
    act : Activation = softmax,
    M   : mx.array | float = 0,
    b_Q : mx.array | float = 0,
    b_K : mx.array | float = 0,
    b_V : mx.array | float = 0,
    b_O : mx.array | float = 0
) -> mx.array:
    """Multi-head self-attention: attend per head, concatenate, project.

    Parameters
    ----------
    X : mx.array
        Input of shape ``(n, d_model)``.
    W_Q, W_K, W_V : mx.array
        Projections of shape ``(h, d_model, d_k)``, one per head.
    W_O : mx.array
        Output projection of shape ``(h * d_k, d_model)``.
    act : Activation, default softmax
        Normalisation of the scores over the keys.
    M : mx.array or float, default 0
        Additive mask on the scores, broadcast to ``(h, n, n)``.
    b_Q, b_K, b_V : mx.array or float, default 0
        Query, key and value biases of shape ``(h, 1, d_k)``.
    b_O : mx.array or float, default 0
        Output bias of shape ``(d_model,)``.

    Returns
    -------
    mx.array
        Output of shape ``(n, d_model)``.

    Examples
    --------
    >>> X, W = mx.ones((3, 4)), mx.ones((2, 4, 2))
    >>> multi_head_attention(X, W, W, W, mx.ones((4, 4))).tolist()[0]
    [16.0, 16.0, 16.0, 16.0]
    """
    # Key query value projections
    C = qkv_projection(X, W_Q, W_K, W_V, b_Q, b_K, b_V)
    # Attention operation
    Z = scaled_dot_product_attention(*C, act=act, M=M)
    # The dimensions (head, tokens, head dimensions)
    (h, n, d_k) = Z.shape
    # Multihead attention - NOTE: this is where it will go wrong with batching
    return Z.transpose(1, 0, 2).reshape(n, d_k*h) @ W_O + b_O
