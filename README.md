# ernie

BERT in [MLX](https://github.com/ml-explore/mlx), written from scratch.

ernie builds every part of BERT from plain array operations in `mlx.core`: embeddings, multi-head attention, layer normalisation, GELU, the encoder, the pre-training heads and the AdamW optimizer.
It uses no `mlx.nn` layers and no `mlx.optimizers`.
This makes it slower and less optimised than a model built on those modules.
The goal is to understand the inner workings of BERT, not speed: each step of the model is a function you can read.

**Status: work in progress.**
The forward pass loads the original `bert-base-uncased` weights and matches Hugging Face.
AdamW is implemented and validated.
Next is self-supervised pre-training on English Wikipedia with masked language modelling (MLM) and next sentence prediction (NSP), the two objectives of the original BERT.

---

## The model matches Hugging Face

ernie loads the `bert-base-uncased` checkpoint from Hugging Face into its own parameter tree.
The loader turns the flat weight names into nested blocks, transposes the linear weights to `(in, out)` and splits the query, key and value projections per head.

```python
import mlx.core as mx
from huggingface_hub import hf_hub_download
from models.bert import BertConfig, bert

config = BertConfig(dtype=mx.bfloat16)
params = config.load(mx.load(hf_hub_download("bert-base-uncased", "model.safetensors")))

ids = config.tokenizer.encode("Paris is the [MASK] of France. [SEP] It is a large city.")
nsp, mlm = bert(ids, params, config)    # next-sentence and masked-word probabilities
```

`tests/bert.py` runs the same sentence pair through ernie and through Hugging Face's `BertForPreTraining` and compares the outputs:

```text
A: The software engineer discovered a critical [MASK] leak in the production server.
B: To prevent a complete system [MASK], an emergency [MASK] was deployed before traffic spiked.
+-------------------+---------+---------+------------------+
| check             | ernie   | HF      | result           |
+-------------------+---------+---------+------------------+
| token types       |         |         | True             |
| NSP P(is next)    | 0.9992  | 0.9992  | rel err 7.25e-06 |
| MLM probabilities |         |         | rel err 9.15e-04 |
| MLM top-1 tokens  |         |         | 100% match       |
| [MASK] at 7       | data    | data    | True             |
| [MASK] at 20      | failure | failure | True             |
| [MASK] at 24      | alarm   | alarm   | True             |
+-------------------+---------+---------+------------------+
```

ernie runs in `bfloat16` and Hugging Face in `float32`, which explains the small relative error on the probabilities.

## AdamW from scratch

`nn/optim.py` implements one AdamW step (Adam with decoupled weight decay, Loshchilov & Hutter, 2019) and the linear warmup-and-decay schedule from the BERT paper:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t,\qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
$$

$$
\theta_t = \theta_{t-1} - \eta_t\left(\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_{t-1}\right),\qquad
\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t}
$$

`tests/optimizer.py` validates it on the Rosenbrock function, a standard hard test problem with its minimum at $(1, 1)$ at the end of a long, curved valley:

![AdamW on the Rosenbrock function](docs/adamw.png)

```text
+--------------------+-----------------------+-----------+--------------+
| point              |                 theta |  f(theta) | |theta - x*| |
+--------------------+-----------------------+-----------+--------------+
| start              | (-1.200000, 1.000000) | 2.420e+01 |    2.200e+00 |
| final (5000 steps) |  (0.999998, 0.999997) | 2.590e-12 |    3.599e-06 |
| optimum x*         |  (1.000000, 1.000000) | 0.000e+00 |    0.000e+00 |
+--------------------+-----------------------+-----------+--------------+
```

---

## What is inside

| Folder | Contents |
|---|---|
| `nn/` | The building blocks, as plain functions: `activation` (GELU, softmax, tanh), `attention` (QKV projections, scaled dot-product and multi-head attention), `embedding`, `layernorm`, `linear`, `optim` (AdamW, learning-rate schedule), `params` (parameter trees), `util` (Xavier and Kaiming initialisation) |
| `models/` | `util.py`: the encoder layer and token types. `bert.py`: the full BERT with the masked-language-model and next-sentence heads, and the Hugging Face weight loader |
| `util/` | The tokenizer interface (wrapping Hugging Face's `AutoTokenizer`) and sinusoidal positional encoding |
| `data/`, `ernie.py` | Pre-training (in progress): MLM and NSP on English Wikipedia |
| `tests/` | `bert.py`: the comparison with Hugging Face. `optimizer.py`: AdamW on Rosenbrock |

Parameters are plain trees of arrays, so `mx.grad` can differentiate the whole model directly.

## Roadmap

- [x] BERT forward pass from scratch, matching Hugging Face
- [x] Loading the original `bert-base-uncased` weights
- [x] AdamW with warmup and decay, validated
- [ ] Pre-train with MLM and NSP on English Wikipedia

## Install

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Running the tests

Run from this folder:

```bash
.venv/bin/python -m tests.bert         # ernie vs Hugging Face on one sentence pair
.venv/bin/python -m tests.optimizer    # AdamW on Rosenbrock: prints the table and shows the figure
```
