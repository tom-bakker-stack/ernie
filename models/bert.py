import mlx.core as mx
from typing import Any, NamedTuple

from dataclasses import dataclass
from functools import reduce
from mlx.utils import tree_unflatten

from models.util import * 
from util.tokenizer import AutoTokenizer
from nn.params import *
from nn.embedding import embedding
from nn.activation import tanh
from nn.linear import linear
from nn.layernorm import layer_norm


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
    pe: EmbeddingParams
    ln_emb: LayerNormParams
    layers: list[EncoderParams]
    mls: MLSHead
    nsp: NSPHead

class BertOut(NamedTuple):
    cls: mx.array
    seq: mx.array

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
            Embeddings, ``n_layers`` encoder blocks, the MLM head and the NSP head, cast to ``dtype``.

        Raises
        ------
        KeyError
            If the checkpoint lacks a parameter, e.g. a different architecture.
        IndexError
            If the checkpoint has fewer than ``n_layers`` layers.
        """
        # AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
        # Flat "a.b.0.c" names -> nested dicts; numeric parts become list indices
        w: dict[str, Any] = tree_unflatten([(k, v.astype(self.dtype)) for k, v in params.items()])  # type: ignore[assignment]
        emb, enc, cls = w["bert"]["embeddings"], w["bert"]["encoder"]["layer"], w["cls"]

        bias_shape = (self.h, 1, self.d_k)

        # Loader for linear layer
        _linear         = lambda t: LinearParams(W=t["weight"].T, b=t["bias"])
        # Loader for layer normalisation
        _layer_norm     = lambda t: LayerNormParams(gamma=t["gamma"], beta=t["beta"])
        # Heads reshaper - (out, in) -> (in, out) = (d_model, h * d_k), then split the columns per head
        heads           = lambda W: W.T.reshape(self.d_model, self.h, self.d_k).transpose(1, 0, 2)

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
            pe=EmbeddingParams(W=emb["position_embeddings"]["weight"]),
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


def bert(X: mx.array, params: BertParams, config: BertConfig) -> BertOut:
    mx.metal.start_capture("mlx_trace.gputrace")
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
    mx.eval(C, M)  # force GPU work inside the capture window (MLX is lazy)
    mx.metal.stop_capture()
    return BertOut(C , M)