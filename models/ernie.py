from util.pe import PE
from dataclasses import dataclass
from nn.models import *
from typing import NotRequired, TypedDict, Callable


class ErnieConfig(TypedDict):
    embedding: EmbeddingParams
    layers: list[EncoderParams]
    pe: Callable[[int, int], mx.array] = PE




