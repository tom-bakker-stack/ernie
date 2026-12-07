import mlx.core as mx

from dataclasses import dataclass

from nn.dtypes import Activation
from nn.params import *
from nn.activation import softmax, GELU
from nn.linear import linear
from nn.attention import multi_head_attention
from nn.layernorm import layer_norm


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int = 30522
    n_layers: int = 12
    h: int = 12
    d_model: int = 768
    d_ffn: int = 3072
    eps: float = 1e-12
    prob_act: Activation = softmax
    act: Activation = GELU
    dtype: mx.Dtype = mx.bfloat16


def encoder(X: mx.array, params: EncoderParams, config: EncoderConfig) -> mx.array:
    """Encoder block (post-LN): attention and feed-forward, each with residual and layer norm.

    ``Z = layer_norm(X + attention(X))``, then ``layer_norm(Z + ffn(Z))``.

    Parameters
    ----------
    X : mx.array
        Input of shape ``(n, d_model)``.
    params : EncoderParams
        Parameters of the block.
    config : ErnieConfig
        Supplies ``prob_act``, ``act`` and ``eps``.

    Returns
    -------
    mx.array
        Output of shape ``(n, d_model)``.
    """
    # Attention on input X
    R = multi_head_attention(X, **params.attn, act=config.prob_act, M=0)
    # Layernorm + residual
    X = layer_norm(X + R, **params.ln1, eps=config.eps)
    # FFN
    R = linear(linear(X, **params.ffn1, act=config.act), **params.ffn2)
    # Layernorm + residual for the output
    return layer_norm(X + R, **params.ln2, eps=config.eps)

def token_types(X: mx.array, sep_id: int) -> mx.array:
    """Segment id of each token: 0 up to and including the first ``[SEP]``, 1 after.

    Parameters
    ----------
    X : mx.array
        Token ids of shape ``(n,)``, e.g. ``[CLS] A [SEP] B [SEP]``.
    sep_id : int
        Id of the ``[SEP]`` token; ``102`` in ``bert-base-uncased``.

    Returns
    -------
    mx.array
        Segment ids of shape ``(n,)``, each 0 or 1.

    Examples
    --------
    >>> token_types(mx.array([101, 5, 102, 7, 8, 102]), sep_id=102).tolist()
    [0, 0, 0, 1, 1, 1]
    """
    is_sep = (X == sep_id).astype(mx.int32)
    # Count of [SEP] strictly before each token; capped, as BERT has two segments
    return mx.minimum(mx.cumsum(is_sep) - is_sep, 1)