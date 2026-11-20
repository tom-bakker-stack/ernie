import mlx.core as mx
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

# Download the vocab and load the tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
# Download the weights file and get its local path
path = hf_hub_download("bert-base-uncased", "model.safetensors")
# Load the weights into a dict: parameter name -> array
weights = mx.load(path)
# Ensuring type safety
assert isinstance(weights, dict)
# Printing names
for name, arr in weights.items():
    if "embeddings" in name:
        print(name, arr.shape)