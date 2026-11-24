import mlx.core as mx
from util.decorators import config_parse
from nn.params import AttentionParams, LayerNormParams, LinearParams

from nn.attention import multi_head_attention
from nn.linear import linear
from nn.layernorm import layer_norm


@config_parse
def _ffn(X: mx.array, ffn1: LinearParams, ffn2: LinearParams) -> mx.array:
    """Position-wise feed-forward network, two linear layers."""
    return linear(linear(X, **ffn1), **ffn2)


@config_parse
def encoder_block(
    X: mx.array,
    attn: AttentionParams,
    ln1: LayerNormParams,
    ffn1: LinearParams,
    ffn2: LinearParams,
    ln2: LayerNormParams
) -> mx.array:
    """Transformer encoder block (post-LN): attention and feed-forward, each with residual and layer norm.

    ``Z = layer_norm(X + attention(X))``, then ``layer_norm(Z + ffn(Z))``.

    Parameters
    ----------
    X : mx.array
        Input of shape ``(n, d_model)``.
    attn : AttentionParams
        Keyword arguments for ``multi_head_attention``.
    ln1, ln2 : LayerNormParams
        Keyword arguments for ``layer_norm`` after attention and after the FFN.
    ffn1, ffn2 : LinearParams
        Keyword arguments for the two ``linear`` layers of the FFN.

    Returns
    -------
    mx.array
        Output of shape ``(n, d_model)``.
    """
    # Multihead attention
    Z = multi_head_attention(X, **attn)
    # Residual + layernorm
    Z = layer_norm(Z + X, **ln1)
    # FFN + Residual + Layernorm
    return layer_norm(Z + _ffn(Z, ffn1, ffn2), **ln2)
