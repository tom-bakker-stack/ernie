import mlx.core as mx
import math
from typing import Any
from huggingface_hub import hf_hub_download
from prettytable import PrettyTable

from util.tokenizer import AutoTokenizer
from models.bert import *

# Download the vocab and load the tokenizer
tokenizer = AutoTokenizer("bert-base-uncased")
# Download the weights file and get its local path
path = hf_hub_download("bert-base-uncased", "model.safetensors")
# Load the weights into a dict: parameter name -> array
loaded = mx.load(path)
# Ensuring type safety
assert isinstance(loaded, dict)
weights: dict[str, mx.array] = loaded
# Model configuration
print(BertConfig().load(weights))
print(f"Hugging face BERT total: {sum(math.prod(v.shape) for v in weights.values())}")