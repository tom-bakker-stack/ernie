import mlx.core as mx
from nn.util import kaiming
from typing import NotRequired, TypedDict
from nn.dtypes import Activation, Generator
from nn.activation import softmax, GELU

class LinearParams(TypedDict):
    """Keyword arguments of ``linear``.

    Attributes
    ----------
    W : mx.array
        Weight of shape ``(d_in, d_out)``.
    b : mx.array, optional
        Bias broadcast to ``(..., d_out)``.
    act : Activation, optional
        Activation applied to the output.
    """

    W: mx.array
    b: NotRequired[mx.array]
    act: NotRequired[Activation]

    @staticmethod
    def init(
        n_in: int,
        n_out: int,
        bias: bool = True,
        act: Activation | None = None,
        generator: Generator = kaiming,
        dtype: mx.Dtype = mx.bfloat16
    ) -> LinearParams:
        """Random parameters for ``linear``.

        Parameters
        ----------
        n_in, n_out : int
            Input and output size.
        bias : bool, default True
            Add a zero bias; otherwise the ``b`` key is left out.
        act : Activation or None, default None
            Activation applied to the output; ``None`` leaves the ``act`` key out.
        generator : Generator, default kaiming
            Initialiser of the weight, called as ``generator(n_in, n_out, dtype, 1)``.
        dtype : mx.Dtype, default mx.bfloat16
            Type of the weight and the bias.

        Returns
        -------
        LinearParams
            ``W`` of shape ``(n_in, n_out)``, and ``b`` of shape ``(n_out,)`` and ``act`` if set.
        """
        p = LinearParams(W=generator(n_in, n_out, dtype, 1))
        if bias:
            p["b"] = mx.zeros((n_out,), dtype=dtype)
        if act is not None:
            p["act"] = act
        return p


class EmbeddingParams(TypedDict):
    """Keyword arguments of ``embedding``.

    Attributes
    ----------
    W : mx.array
        Embedding table of shape ``(vocab_size, d)``.
    """

    W: mx.array

    @staticmethod
    def init(
        vocab_size: int,
        d_model: int,
        generator: Generator = kaiming,
        dtype: mx.Dtype = mx.bfloat16
    ) -> EmbeddingParams:
        """Random parameters for ``embedding``.

        Parameters
        ----------
        vocab_size : int
            Number of tokens in the vocabulary.
        d_model : int
            Size of each embedding vector.
        generator : Generator, default kaiming
            Initialiser of the table, called as ``generator(vocab_size, d_model, dtype, 1)``.
        dtype : mx.Dtype, default mx.bfloat16
            Type of the table.

        Returns
        -------
        EmbeddingParams
            ``W`` of shape ``(vocab_size, d_model)``.
        """
        return EmbeddingParams(W=generator(vocab_size, d_model, dtype, 1))


class LayerNormParams(TypedDict):
    """Keyword arguments of ``layer_norm``.

    Attributes
    ----------
    gamma, beta : mx.array
        Scale and shift of shape ``(d,)``.
    eps : float, optional
        Added to the variance for stability.
    """

    gamma: mx.array
    beta: mx.array
    eps: NotRequired[float]

    @staticmethod
    def init(
        n_in: int,
        eps: float = 1e-5,
        dtype: mx.Dtype = mx.bfloat16
    ) -> LayerNormParams:
        """Identity parameters for ``layer_norm``: scale 1, shift 0.

        Parameters
        ----------
        n_in : int
            Size of the normalised (last) axis.
        eps : float, default 1e-5
            Added to the variance for stability.
        dtype : mx.Dtype, default mx.bfloat16
            Type of ``gamma`` and ``beta``.

        Returns
        -------
        LayerNormParams
            ``gamma`` and ``beta`` of shape ``(n_in,)``, and ``eps``.
        """
        return LayerNormParams(
            gamma=mx.ones((n_in,), dtype=dtype),
            beta=mx.zeros((n_in,), dtype=dtype),
            eps=eps
        )

class QKVParams(TypedDict):
    """Keyword arguments of ``qkv_projection``.

    Attributes
    ----------
    W_Q, W_K, W_V : mx.array
        Projections of shape ``(h, d_model, d_k)``.
    b_Q, b_K, b_V : mx.array, optional
        Biases of shape ``(h, 1, d_k)``.
    """

    W_Q: mx.array
    W_K: mx.array
    W_V: mx.array
    b_Q: NotRequired[mx.array]
    b_K: NotRequired[mx.array]
    b_V: NotRequired[mx.array]

    @staticmethod
    def init(
        h: int,
        d_model: int,
        d_k: int,
        bias: bool = True,
        generator: Generator = kaiming,
        dtype: mx.Dtype = mx.bfloat16
    ) -> QKVParams:
        """Random parameters for ``qkv_projection``, one projection per head.

        Parameters
        ----------
        h : int
            Number of heads.
        d_model : int
            Size of the input embeddings.
        d_k : int
            Size of each head's queries, keys and values; usually ``d_model // h``.
        bias : bool
            Add zero biases; otherwise the ``b_*`` keys are left out.
        generator : Generator, default kaiming
            Initialiser of each weight, called as ``generator(d_model, d_k, dtype, h)``.
        dtype : mx.Dtype, default mx.bfloat16
            Type of the weights and the biases.

        Returns
        -------
        QKVParams
            ``W_Q``, ``W_K``, ``W_V`` of shape ``(h, d_model, d_k)``, and
            ``b_Q``, ``b_K``, ``b_V`` of shape ``(h, 1, d_k)`` if ``bias``.
        """
        # reshape adds the head axis that generator drops when h == 1
        qkv = QKVParams(**{f"W_{c}": generator(d_model, d_k, dtype, h).reshape(h, d_model, d_k) for c in "QKV"})
        if bias:
            for c in "QKV": qkv[f'b_{c}'] = mx.zeros((h, 1, d_k), dtype=dtype)
        return qkv

class AttentionParams(QKVParams):
    """Keyword arguments of ``multi_head_attention``; adds to ``QKVParams``.

    Attributes
    ----------
    W_O : mx.array
        Output projection of shape ``(h * d_k, d_model)``.
    b_O : mx.array, optional
        Output bias of shape ``(d_model,)``.
    act : Activation, optional
        Normalisation of the scores over the keys.
    M : mx.array or float, optional
        Additive mask broadcast to ``(h, n, n)``.
    """

    W_O: mx.array
    b_O: NotRequired[mx.array]
    act: NotRequired[Activation]
    M: NotRequired[mx.array | float]

    @staticmethod
    def init(
        h: int,
        d_model: int,
        d_k: int,
        bias: bool = True,
        generator: Generator = kaiming,
        dtype: mx.Dtype = mx.bfloat16
    ) -> AttentionParams:
        """Random parameters for ``multi_head_attention``.

        Builds the query, key and value projections with ``QKVParams.init``,
        then adds the output projection and the softmax. ``M`` is not set.

        Parameters
        ----------
        h : int
            Number of heads.
        d_model : int
            Size of the input and output embeddings.
        d_k : int
            Size of each head's queries, keys and values; usually ``d_model // h``.
        bias : bool, default True
            Add zero biases; otherwise the ``b_*`` keys are left out.
        generator : Generator, default kaiming
            Initialiser of each weight.
        dtype : mx.Dtype, default mx.bfloat16
            Type of the weights and the biases.

        Returns
        -------
        AttentionParams
            ``QKVParams`` plus ``W_O`` of shape ``(h * d_k, d_model)``, ``b_O`` of
            shape ``(d_model,)`` if ``bias``, and ``act = softmax``.
        """
        # Initialise per parent class
        #TODO: must figure out how to pipe M in to work with variable inputs will do this later
        att = QKVParams.init(h, d_model, d_k, bias, generator, dtype)
        # Output projection: concatenated heads (h * d_k) back to d_model
        att['W_O'] = generator(h*d_k, d_model, dtype, 1)
        if bias:
            att["b_O"] = mx.zeros((d_model,), dtype=dtype)
        # Setting activation with default softmax
        att['act'] = softmax
        return att
        
        
        

class EncoderParams(TypedDict):
    """Keyword arguments of ``encoder_block``.

    Attributes
    ----------
    attn : AttentionParams
        Multi-head attention.
    ln1, ln2 : LayerNormParams
        Layer norms after attention and after the FFN.
    ffn1, ffn2 : LinearParams
        The two linear layers of the FFN.
    """

    attn: AttentionParams
    ln1: LayerNormParams
    ffn1: LinearParams
    ffn2: LinearParams
    ln2: LayerNormParams

    @staticmethod
    def init(
        h: int,
        d_model: int,
        d_k: int,
        bias: bool = True,
        eps: float = 1e-12,
        generator: Generator = kaiming,
        dtype: mx.Dtype = mx.bfloat16
    ) -> EncoderParams:
        """Random parameters for ``encoder_block``.

        Parameters
        ----------
        h : int
            Number of attention heads.
        d_model : int
            Size of the embeddings; the FFN hidden size is ``4 * d_model``.
        d_k : int
            Size of each head's queries, keys and values; usually ``d_model // h``.
        bias : bool, default True
            Add zero biases to the attention and the FFN.
        eps : float, default 1e-12
            Variance offset of both layer norms; ``1e-12`` as in BERT.
        generator : Generator, default kaiming
            Initialiser of every weight matrix; the layer norms start at
            ``gamma = 1``, ``beta = 0``.
        dtype : mx.Dtype, default mx.bfloat16
            Type of every array.

        Returns
        -------
        EncoderParams
            ``attn`` from ``AttentionParams.init``, ``ln1`` and ``ln2`` from
            ``LayerNormParams.init``, and ``ffn1`` (with GELU) and ``ffn2`` from
            ``LinearParams.init``.
        """
        return EncoderParams(
            attn = AttentionParams.init(h=h, d_model=d_model, d_k=d_k, bias=bias, generator=generator, dtype=dtype),
            ln1 = LayerNormParams.init(n_in=d_model, eps=eps, dtype=dtype),
            ffn1 = LinearParams.init(n_in = d_model, n_out = 4*d_model, act=GELU, bias=bias, generator=generator, dtype=dtype),
            ffn2 = LinearParams.init(n_in = 4*d_model, n_out = d_model, bias=bias, generator=generator, dtype=dtype),
            ln2 = LayerNormParams.init(n_in=d_model, eps=eps, dtype=dtype),
        )
