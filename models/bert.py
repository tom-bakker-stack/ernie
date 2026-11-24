import mlx.core as mx
from typing import Any, Callable

from dataclasses import dataclass
from functools import reduce
from mlx.utils import tree_unflatten

from util.tokenizer import AutoTokenizer
from util.pe import PE
from nn.dtypes import Activation
from nn.params import *
from nn.embedding import embedding
from nn.activation import softmax, GELU
from nn.linear import linear
from nn.attention import multi_head_attention
from nn.layernorm import layer_norm

# HF linear subtree {"weight", "bias"} -> LinearParams; HF stores (out, in), X @ W needs (in, out)
def _linear(t: dict[str, mx.array]) -> LinearParams:
    return LinearParams(W=t["weight"].T, b=t["bias"])


# HF layer-norm subtree {"gamma", "beta"} -> LayerNormParams
def _layer_norm(t: dict[str, mx.array]) -> LayerNormParams:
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
class BertConfig:
    vocab_size: int = 30522
    n_layers: int = 12
    h: int = 12
    d_model: int = 768
    d_ffn: int = 3072
    dtype: mx.Dtype = mx.bfloat16
    tokenizer: AutoTokenizer = AutoTokenizer("bert-base-uncased")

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