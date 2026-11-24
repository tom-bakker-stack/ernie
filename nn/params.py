import mlx.core as mx
from nn.util import kaiming
from nn.dtypes import Generator, Params

# Parameter trees of the nn functions: arrays only, so mx.grad can take them.
# Access as attributes (p.W) or as a dict (p["W"], **p); see Params.
# Non-array choices (act, eps, M) are passed at call time, e.g. from a model config.


class LinearParams(Params):
    """Parameters of ``linear``.

    Attributes
    ----------
    W : mx.array
        Weight of shape ``(d_in, d_out)``.
    b : mx.array or None, default None
        Bias broadcast to ``(..., d_out)``; ``None`` leaves the key out.
    """

    W: mx.array
    b: mx.array | None = None

    @staticmethod
    def init(
        n_in: int,
        n_out: int,
        bias: bool = True,
        generator: Generator = kaiming,
        dtype: mx.Dtype = mx.bfloat16
    ) -> LinearParams:
        """Random parameters for ``linear``.

        Parameters
        ----------
        n_in, n_out : int
            Input and output size.
        bias : bool, default True
            Add a zero bias; otherwise ``b`` is ``None``.
        generator : Generator, default kaiming
            Initialiser of the weight, called as ``generator(n_in, n_out, dtype, 1)``.
        dtype : mx.Dtype, default mx.bfloat16
            Type of the weight and the bias.

        Returns
        -------
        LinearParams
            ``W`` of shape ``(n_in, n_out)``, and ``b`` of shape ``(n_out,)`` if ``bias``.
        """
        return LinearParams(
            W=generator(n_in, n_out, dtype, 1),
            b=mx.zeros((n_out,), dtype=dtype) if bias else None
        )


class EmbeddingParams(Params):
    """Parameters of ``embedding``.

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


class LayerNormParams(Params):
    """Parameters of ``layer_norm``; ``eps`` is passed at call time.

    Attributes
    ----------
    gamma, beta : mx.array
        Scale and shift of shape ``(d,)``.
    """

    gamma: mx.array
    beta: mx.array

    @staticmethod
    def init(n_in: int, dtype: mx.Dtype = mx.bfloat16) -> LayerNormParams:
        """Identity parameters for ``layer_norm``: scale 1, shift 0.

        Parameters
        ----------
        n_in : int
            Size of the normalised (last) axis.
        dtype : mx.Dtype, default mx.bfloat16
            Type of ``gamma`` and ``beta``.

        Returns
        -------
        LayerNormParams
            ``gamma`` and ``beta`` of shape ``(n_in,)``.
        """
        return LayerNormParams(
            gamma=mx.ones((n_in,), dtype=dtype),
            beta=mx.zeros((n_in,), dtype=dtype)
        )


class QKVParams(Params):
    """Parameters of ``qkv_projection``.

    Attributes
    ----------
    W_Q, W_K, W_V : mx.array
        Projections of shape ``(h, d_model, d_k)``.
    b_Q, b_K, b_V : mx.array or None, default None
        Biases of shape ``(h, 1, d_k)``; ``None`` leaves the key out.
    """

    W_Q: mx.array
    W_K: mx.array
    W_V: mx.array
    b_Q: mx.array | None = None
    b_K: mx.array | None = None
    b_V: mx.array | None = None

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
        bias : bool, default True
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
        W = lambda: generator(d_model, d_k, dtype, h).reshape(h, d_model, d_k)
        b = lambda: mx.zeros((h, 1, d_k), dtype=dtype) if bias else None
        return QKVParams(W_Q=W(), W_K=W(), W_V=W(), b_Q=b(), b_K=b(), b_V=b())


class AttentionParams(QKVParams):
    """Parameters of ``multi_head_attention``; adds to ``QKVParams``.

    ``act`` and the mask ``M`` are passed at call time.

    Attributes
    ----------
    W_O : mx.array
        Output projection of shape ``(h * d_k, d_model)``.
    b_O : mx.array or None, default None
        Output bias of shape ``(d_model,)``; ``None`` leaves the key out.
    """

    W_O: mx.array
    b_O: mx.array | None = None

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
        then adds the output projection.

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
            ``QKVParams`` plus ``W_O`` of shape ``(h * d_k, d_model)``, and
            ``b_O`` of shape ``(d_model,)`` if ``bias``.
        """
        qkv = QKVParams.init(h, d_model, d_k, bias, generator, dtype)
        # Output projection: concatenated heads (h * d_k) back to d_model
        return AttentionParams(
            **qkv,
            W_O=generator(h * d_k, d_model, dtype, 1),
            b_O=mx.zeros((d_model,), dtype=dtype) if bias else None
        )


class EncoderParams(Params):
    """Parameters of ``encoder_block``.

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
        d_ffn: int,
        bias: bool = True,
        generator: Generator = kaiming,
        dtype: mx.Dtype = mx.bfloat16
    ) -> EncoderParams:
        """Random parameters for ``encoder_block``.

        Parameters
        ----------
        h : int
            Number of attention heads.
        d_model : int
            Size of the embeddings.
        d_k : int
            Size of each head's queries, keys and values; usually ``d_model // h``.
        d_ffn : int
            Hidden size of the FFN; ``4 * d_model`` in BERT.
        bias : bool, default True
            Add zero biases to the attention and the FFN.
        generator : Generator, default kaiming
            Initialiser of every weight matrix; the layer norms start at
            ``gamma = 1``, ``beta = 0``.
        dtype : mx.Dtype, default mx.bfloat16
            Type of every array.

        Returns
        -------
        EncoderParams
            ``attn`` from ``AttentionParams.init``, ``ln1`` and ``ln2`` from
            ``LayerNormParams.init``, and ``ffn1`` and ``ffn2`` from ``LinearParams.init``.
        """
        return EncoderParams(
            attn=AttentionParams.init(h, d_model, d_k, bias, generator, dtype),
            ln1=LayerNormParams.init(d_model, dtype),
            ffn1=LinearParams.init(d_model, d_ffn, bias, generator, dtype),
            ffn2=LinearParams.init(d_ffn, d_model, bias, generator, dtype),
            ln2=LayerNormParams.init(d_model, dtype),
        )
