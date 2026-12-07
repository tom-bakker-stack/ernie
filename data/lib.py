import nltk
from huggingface_hub import snapshot_download
from datasets import load_dataset, IterableDataset

WIKI_DIR = "data/wiki"
SEN_DIR = "data/punkt_tab"

def download_wiki_en(dir: str = WIKI_DIR) -> None:
    # Hugginface download of the wikipedia dataset
    # Source: https://huggingface.co/datasets/wikimedia/wikipedia
    snapshot_download(
        repo_id="wikimedia/wikipedia",
        repo_type="dataset",
        allow_patterns=["20231101.en/*"],
        local_dir=WIKI_DIR
    )

def download_punkt(dir: str = SEN_DIR) -> None:
    # Downlading the punkt sentence splitter 
    nltk.download(
        "punkt_tab",
        download_dir=dir
    )

def load_wiki_en(data_dir: str = WIKI_DIR, split: str = "train") -> IterableDataset:
    # Loading the dataset from our local directory
    return load_dataset(
        "parquet", 
        data_dir=data_dir,
        split=split, 
        streaming=True
    )