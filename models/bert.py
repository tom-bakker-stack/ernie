import mlx.core as mx
from typing import Any, Callable, NamedTuple

from dataclasses import dataclass
from functools import reduce
from mlx.utils import tree_unflatten

from models.util import * 
from util.tokenizer import AutoTokenizer
from util.pe import PE
from nn.dtypes import Activation
from nn.params import *
from nn.embedding import embedding
from nn.activation import tanh
from nn.linear import linear
from nn.attention import multi_head_attention
from nn.layernorm import layer_norm

# HF linear subtree {"weight", "bias"} -> LinearParams; HF stores (out, in), X @ W needs (in, out)
def _linear(t: dict[str, mx.array]) -> LinearParams:
    # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
    return LinearParams(W=t["weight"].T, b=t["bias"])


# HF layer-norm subtree {"gamma", "beta"} -> LayerNormParams
def _layer_norm(t: dict[str, mx.array]) -> LayerNormParams:
    # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
    return LayerNormParams(gamma=t["gamma"], beta=t["beta"])

class PositionalEncodingParams(Params):
    W: mx.array

class MLSHead(Params):
    ffn : LinearParams
    ln : LayerNormParams
    b_tok: mx.array

class NSPHead(Params):
    ffn1: LinearParams
    ffn2: LinearParams


class BertParams(Params):
    embedding: EmbeddingParams
    token_type_embedding: EmbeddingParams
    pe: PositionalEncodingParams
    ln_emb: LayerNormParams
    layers: list[EncoderParams]
    mls: MLSHead
    nsp: NSPHead


@dataclass(frozen=True)
class BertConfig(EncoderConfig):
    tokenizer: AutoTokenizer = AutoTokenizer("bert-base-uncased")
    sep_id: int = 102

    @property
    def d_k(self) -> int:
        """Size of each head's queries, keys and values, ``d_model // h``."""
        return self.d_model // self.h

    def load(self, params: dict[str, mx.array]) -> BertParams:
        """Build ``BertParams`` from a Hugging Face BERT checkpoint.

        The flat names (e.g. ``bert.encoder.layer.3.attention.self.query.weight``)
        are turned into a nested tree, so each block is read from its own
        subtree. Linear weights are transposed from HF's ``(out, in)`` to
        ``(in, out)``; the query, key and value projections are split per head.
        Embedding tables keep their ``(vocab, d)`` layout.

        Parameters
        ----------
        params : dict[str, mx.array]
            Flat checkpoint, e.g. ``mx.load`` of ``bert-base-uncased/model.safetensors``.

        Returns
        -------
        BertParams
            Embeddings, ``n_layers`` encoder blocks, the MLM head and the NSP head.

        Raises
        ------
        KeyError
            If the checkpoint lacks a parameter, e.g. a different architecture.
        IndexError
            If the checkpoint has fewer than ``n_layers`` layers.
        """
        # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
        # Flat "a.b.0.c" names -> nested dicts; numeric parts become list indices
        w: dict[str, Any] = tree_unflatten(list(params.items()))  # type: ignore[assignment]
        emb, enc, cls = w["bert"]["embeddings"], w["bert"]["encoder"]["layer"], w["cls"]

        bias_shape = (self.h, 1, self.d_k)

        # (out, in) -> (in, out) = (d_model, h * d_k), then split the columns per head
        def heads(W: mx.array) -> mx.array:
            return W.T.reshape(self.d_model, self.h, self.d_k).transpose(1, 0, 2)

        def encoder_params(l: dict[str, Any]) -> EncoderParams:
            q, k, v = (l["attention"]["self"][n] for n in ("query", "key", "value"))
            return EncoderParams(
                attn=AttentionParams(
                    W_Q=heads(q["weight"]),
                    W_K=heads(k["weight"]),
                    W_V=heads(v["weight"]),
                    b_Q=q["bias"].reshape(bias_shape),
                    b_K=k["bias"].reshape(bias_shape),
                    b_V=v["bias"].reshape(bias_shape),
                    W_O=l["attention"]["output"]["dense"]["weight"].T,
                    b_O=l["attention"]["output"]["dense"]["bias"],
                ),
                ln1=_layer_norm(l["attention"]["output"]["LayerNorm"]),
                ffn1=_linear(l["intermediate"]["dense"]),
                ffn2=_linear(l["output"]["dense"]),
                ln2=_layer_norm(l["output"]["LayerNorm"]),
            )

        return BertParams(
            embedding=EmbeddingParams(W=emb["word_embeddings"]["weight"]),
            token_type_embedding=EmbeddingParams(W=emb["token_type_embeddings"]["weight"]),
            pe=PositionalEncodingParams(W=emb["position_embeddings"]["weight"]),
            ln_emb=_layer_norm(emb["LayerNorm"]),
            layers=[encoder_params(enc[l]) for l in range(self.n_layers)],
            mls=MLSHead(
                ffn=_linear(cls["predictions"]["transform"]["dense"]),
                ln=_layer_norm(cls["predictions"]["transform"]["LayerNorm"]),
                b_tok=cls["predictions"]["bias"],
            ),
            nsp=NSPHead(
                ffn1=_linear(w["bert"]["pooler"]["dense"]),
                ffn2=_linear(cls["seq_relationship"]),
            ),
        )

class BertOut(NamedTuple):
    cls: mx.array
    seq: mx.array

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


def bert(X: mx.array, params: BertParams, config: BertConfig) -> BertOut:
    # Token type ids, before X becomes embeddings
    T = token_types(X, config.sep_id)
    # Embedding: word + position + token type, then layer norm
    X = embedding(X, **params.embedding) + params.pe.W[:X.shape[0], :] \
        + embedding(T, **params.token_type_embedding)
    X = layer_norm(X, **params.ln_emb, eps=config.eps)
    # Encoder Layers
    X = reduce(lambda x, l: encoder(x, l, config=config), params.layers, X)
    # MLM head
    M = layer_norm(config.act(linear(X[1:, :], **params.mls.ffn)), **params.mls.ln, eps=config.eps)
    M = config.prob_act(M @ params.embedding.W.T + params.mls.b_tok)
    # NSP Head on the [CLS] vector
    C = tanh(linear(X[0, :], **params.nsp.ffn1))
    C = config.prob_act(linear(C, **params.nsp.ffn2))
    # Return formatted array
    return BertOut(C , M)
