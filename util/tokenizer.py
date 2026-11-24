import mlx.core as mx

from abc import ABC, abstractmethod
from transformers import AutoTokenizer as AT

class Tokenizer[E, G](ABC):
    """Turns raw input of type ``E`` into tokens of type ``G`` and token ids.

    ``tokenize`` gives the tokens; ``encode`` gives the ids, which may
    include special tokens such as ``[CLS]`` and ``[SEP]``.
    """

    @abstractmethod
    def encode(self, X: E, dtype: mx.Dtype) -> mx.array:
        """Encode the input into token ids.

        Parameters
        ----------
        X : E
            Raw input.
        dtype : mx.Dtype
            Integer dtype that holds the largest id in the vocabulary.

        Returns
        -------
        mx.array
            Token ids of shape ``(m,)``, special tokens included.
        """
        raise NotImplementedError()

    @abstractmethod
    def tokenize(self, X: E) -> list[G]:
        """Split the input into tokens, without special tokens.

        Parameters
        ----------
        X : E
            Raw input.

        Returns
        -------
        list[G]
            Tokens in input order.
        """
        raise NotImplementedError()

    @abstractmethod
    def decode(self, ids: mx.array) -> E:
        """Decode token ids back into raw input; the inverse of ``encode``.

        Parameters
        ----------
        ids : mx.array
            Token ids of shape ``(m,)``.

        Returns
        -------
        E
            Raw input, special tokens included.
        """
        raise NotImplementedError()

class AutoTokenizer(Tokenizer[str, str]):
    """Pretrained Hugging Face tokenizer that returns MLX arrays.

    Parameters
    ----------
    name_or_path : str
        Hugging Face model id or local path, e.g. ``"bert-base-uncased"``.

    Examples
    --------
    >>> tok = AutoTokenizer("bert-base-uncased")
    >>> tok.tokenize("Hello World")
    ['hello', 'world']
    >>> tok.encode("Hello World")  # 101 = [CLS], 102 = [SEP]
    array([101, 7592, 2088, 102], dtype=int32)
    """

    def __init__(self, name_or_path: str):
        # Constructing autotokenizer from transformers library
        self._tokenizer = AT.from_pretrained(name_or_path)

    def encode(self, X: str, dtype: mx.Dtype = mx.int32) -> mx.array:
        """Encode text into token ids, with ``[CLS]`` and ``[SEP]`` added.

        Parameters
        ----------
        X : str
            Text to encode.
        dtype : mx.Dtype, default mx.int32
            Integer dtype of the ids.

        Returns
        -------
        mx.array
            Token ids of shape ``(m,)``.
        """
        return mx.array(self._tokenizer.encode(X), dtype=dtype)

    def tokenize(self, X: str) -> list[str]:
        """Split text into sub-word tokens, without special tokens.

        Parameters
        ----------
        X : str
            Text to split.

        Returns
        -------
        list[str]
            Sub-word tokens.
        """
        return list(self._tokenizer.tokenize(X))

    def decode(self, ids: mx.array, skip_special: bool = False) -> str:
        """Decode token ids into text, merging sub-words such as ``##s``.

        Parameters
        ----------
        ids : mx.array
            Token ids of shape ``(m,)``.
        skip_special : bool, default False
            Drop special tokens such as ``[CLS]``, ``[SEP]``, ``[MASK]`` and ``[UNK]``.

        Returns
        -------
        str
            Decoded text; lowercase for an uncased model.

        Examples
        --------
        >>> tok = AutoTokenizer("bert-base-uncased")
        >>> tok.decode(tok.encode("The capital is [MASK]."))
        '[CLS] the capital is [MASK]. [SEP]'
        >>> tok.decode(tok.encode("Hello World"), skip_special=True)
        'hello world'
        """
        return self._tokenizer.decode(ids.tolist(), skip_special_tokens=skip_special)