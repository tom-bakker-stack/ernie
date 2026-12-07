import unicodedata
from data.lib import load_wiki_en
from typing import Callable
from functools import reduce


# Load dataset
ds = load_wiki_en()
row = next(iter(ds))
print(row)


## Sentence splitter
from nltk import sent_tokenize

Processor = Callable[[str], str]

processors: list[Processor] = [
    lambda x: x.strip(),
    lambda x: "".join(unicodedata.normalize("NFC", x))
]

process = lambda x: reduce(lambda x, f: f(x), processors, x)

for i, sen in enumerate(sent_tokenize(process(row.get("text")))):
    print(f"{i}. {sen}")