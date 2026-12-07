# AI-generated: written by Claude Opus 5.5 (Anthropic), reviewed by the author
import mlx.core as mx
import numpy as np
import torch
from typing import cast
from huggingface_hub import hf_hub_download
from prettytable import PrettyTable
from transformers import BertForPreTraining

from models.bert import BertConfig, BertParams, bert, token_types

NAME = "bert-base-uncased"


# Load the HF checkpoint into BertParams
def load(config: BertConfig) -> BertParams:
    weights = mx.load(hf_hub_download(NAME, "model.safetensors"))
    assert isinstance(weights, dict)
    return config.load(weights)


# Reference from HF: token type ids, NSP probabilities (2,), MLM probabilities (n, vocab)
def reference(ids: mx.array, token_type_ids: list[int]) -> tuple[list[int], np.ndarray, np.ndarray]:
    model = BertForPreTraining.from_pretrained(NAME).eval()
    x = torch.tensor([ids.tolist()])
    with torch.no_grad():
        out = model(x, token_type_ids=torch.tensor([token_type_ids]))
    nsp = out.seq_relationship_logits[0].softmax(-1).numpy()
    mlm = out.prediction_logits[0].softmax(-1).numpy()
    return token_type_ids, nsp, mlm


# Relative error ||a - b|| / ||b||
def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# Compare bert() with HF on sentence pair a, b; returns the report table
def compare(a: str, b: str, config: BertConfig, params: BertParams) -> str:
    tok = config.tokenizer
    ids = tok.encode(f"{a} [SEP] {b}")
    # HF pair encoding gives the true token types
    hf_types = tok._tokenizer(a, b).token_type_ids
    _, nsp_ref, mlm_ref = reference(ids, hf_types)

    nsp, mlm = (np.array(v.astype(mx.float32)) for v in bert(ids, params, config))
    # bert() runs the MLM head on positions 1: (after [CLS])
    mlm_ref = mlm_ref[1:]

    t = PrettyTable(["check", "ernie", "HF", "result"], align="l")
    t.add_row(["token types", "", "", token_types(ids, config.sep_id).tolist() == hf_types])
    t.add_row(["NSP P(is next)", f"{nsp[0]:.4f}", f"{nsp_ref[0]:.4f}", f"rel err {rel_err(nsp, nsp_ref):.2e}"])
    t.add_row(["MLM probabilities", "", "", f"rel err {rel_err(mlm, mlm_ref):.2e}"])
    top1, top1_ref = mlm.argmax(-1), mlm_ref.argmax(-1)
    t.add_row(["MLM top-1 tokens", "", "", f"{(top1 == top1_ref).mean():.0%} match"])

    # Predictions at [MASK] positions, side by side
    masks = [i - 1 for i, v in enumerate(cast(list[int], ids.tolist())) if v == tok._tokenizer.mask_token_id]
    for i in masks:
        ours = tok.decode(mx.array([int(top1[i])]))
        ref = tok.decode(mx.array([int(top1_ref[i])]))
        t.add_row([f"[MASK] at {i + 1}", ours, ref, ours == ref])
    return t.get_string()


# Entry point: load once, compare on one sentence pair
def main(a: str = "The software engineer discovered a critical [MASK] leak in the production server.",
         b: str = "To prevent a complete system [MASK], an emergency [MASK] was deployed before traffic spiked.",
         config: BertConfig = BertConfig(dtype=mx.bfloat16)) -> str:
    cfg = load(config)
    report = compare(a, b, config, cfg)
    print(f"Model Parameters:\n{cfg}")
    print(f"A: {a}\nB: {b}\n{report}")
    return report


if __name__ == "__main__":
    main()
