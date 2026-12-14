"""`SentenceTransformerEmbedder`, the `Embedder` used for both documents and queries, and its sparse variant.

`make_embedder` picks the variant: a model that ships a sparse head (`sparse_linear.pt`, as BGE-M3 does) gets
`SparseHeadEmbedder`, which yields learned sparse weights from the same forward pass as the dense vectors.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import cast

import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError
from sentence_transformers import SentenceTransformer

from alexandria_core.db import EMBEDDING_DIMENSION, MAX_SPARSE_NONZERO, SPARSE_DIMENSION

SPARSE_HEAD_FILE = "sparse_linear.pt"

log = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    """Embeds text with a pinned sentence-transformers model. Vectors are L2-normalised for cosine search.

    encode_query / encode_document apply any query or document prompt the model's config defines,
    so models that need an instruction prefix get it without code changes here.
    """

    def __init__(self, model_name: str, revision: str, device: str | None = None, batch_size: int = 32) -> None:
        self.model_name = model_name
        self._batch_size = batch_size
        self._model = SentenceTransformer(model_name, revision=revision, device=device)
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(f"{model_name} does not report an embedding dimension")
        self.dimension: int = dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages in batches, applying the model's document prompt if it has one."""
        if not texts:
            return []
        vectors = self._model.encode_document(
            list(texts), batch_size=self._batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query, applying the model's query prompt if it has one."""
        vector = self._model.encode_query(text, normalize_embeddings=True, convert_to_numpy=True)
        return [float(x) for x in vector]


class SparseHeadEmbedder(SentenceTransformerEmbedder):
    """A `SentenceTransformerEmbedder` that also yields BGE-M3-style learned sparse weights (a `SparseEmbedder`).

    The sparse head is one linear layer over the transformer's last hidden states: each token's weight is
    relu(W·h + b); a token id that occurs more than once keeps its largest weight, special tokens (CLS, EOS, PAD,
    UNK) are dropped, and only the MAX_SPARSE_NONZERO largest weights are kept, the most pgvector's index takes.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        head: Mapping[str, torch.Tensor],
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        """Load the model and its sparse head.

        Args:
            model_name: A Hugging Face sentence-transformers model with a sparse head, e.g. BAAI/bge-m3.
            revision: The commit to pin.
            head: The sparse head's state dict (`weight` of shape (1, hidden size) and `bias`).
            device: Where to run the model; None picks automatically. The head runs on the CPU.
            batch_size: How many texts to embed at once.
        """
        super().__init__(model_name, revision, device=device, batch_size=batch_size)
        weight = head["weight"].float()
        self._head = torch.nn.Linear(weight.shape[1], 1)
        self._head.load_state_dict({"weight": weight, "bias": head["bias"].float()})
        tokenizer = self._model.tokenizer
        self.sparse_dimension: int = len(tokenizer)
        special = (tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id)
        self._special = frozenset(i for i in special if i is not None)

    def embed_documents_sparse(self, texts: Sequence[str]) -> list[tuple[list[float], dict[int, float]]]:
        """Embed passages: one (normalised vector, sparse weights) pair per text, from one forward pass."""
        if not texts:
            return []
        # output_value=None returns each text's raw model outputs: input ids, attention mask, token embeddings.
        outputs = cast(
            "list[dict[str, torch.Tensor]]",
            self._model.encode_document(list(texts), batch_size=self._batch_size, output_value=None),
        )
        return [self._split(output) for output in outputs]

    def embed_query_sparse(self, text: str) -> tuple[list[float], dict[int, float]]:
        """Embed a search query: its normalised vector and sparse weights, from one forward pass."""
        [output] = cast("list[dict[str, torch.Tensor]]", self._model.encode_query([text], output_value=None))
        return self._split(output)

    def _split(self, output: Mapping[str, torch.Tensor]) -> tuple[list[float], dict[int, float]]:
        """Turn one text's raw model outputs into its normalised vector and its sparse weights."""
        dense = torch.nn.functional.normalize(output["sentence_embedding"].float().cpu(), dim=0)
        mask = output["attention_mask"].cpu().bool()
        ids = output["input_ids"].cpu()[mask]
        hidden = output["token_embeddings"].float().cpu()[mask]
        with torch.no_grad():
            token_weights = torch.relu(self._head(hidden)).squeeze(-1)
        weights: dict[int, float] = {}
        for token, weight in zip(ids.tolist(), token_weights.tolist(), strict=True):
            if weight > 0 and token not in self._special and weight > weights.get(token, 0.0):
                weights[token] = weight
        if len(weights) > MAX_SPARSE_NONZERO:
            weights = dict(sorted(weights.items(), key=lambda item: -item[1])[:MAX_SPARSE_NONZERO])
        return [float(x) for x in dense], weights


def make_embedder(
    model_name: str, revision: str, device: str | None = None, batch_size: int = 32
) -> SentenceTransformerEmbedder:
    """Build the embedder for `model_name`: a `SparseHeadEmbedder` if the model ships a sparse head, else dense only.

    Args:
        model_name: A Hugging Face sentence-transformers model.
        revision: The commit to pin; the sparse head is read from the same commit.
        device: Where to run the model; None picks automatically.
        batch_size: How many texts to embed at once.

    Returns:
        The embedder. Without a sparse head, search uses vectors and full text only.

    Raises:
        RuntimeError: If the hub can't be reached and the cache can't say whether the model has a sparse head, so
            a model that has one would silently lose it.
    """
    try:
        path = hf_hub_download(model_name, SPARSE_HEAD_FILE, revision=revision)
    except RemoteEntryNotFoundError:
        return _dense_only(model_name, revision, device, batch_size)
    except LocalEntryNotFoundError as error:
        # Offline. The cache remembers a file the hub said was missing; anything else is unknown.
        cached = try_to_load_from_cache(model_name, SPARSE_HEAD_FILE, revision=revision)
        if cached is not None and not isinstance(cached, str):
            return _dense_only(model_name, revision, device, batch_size)
        raise RuntimeError(
            f"Can't tell whether {model_name}@{revision} has a sparse head ({SPARSE_HEAD_FILE}): the Hugging Face hub "
            "can't be reached and the cache doesn't have it. Go online once to cache it, then run offline again."
        ) from error
    head = torch.load(path, map_location="cpu", weights_only=True)
    return SparseHeadEmbedder(model_name, revision, head, device=device, batch_size=batch_size)


def _dense_only(model_name: str, revision: str, device: str | None, batch_size: int) -> SentenceTransformerEmbedder:
    log.info("%s has no %s; embedding dense vectors only", model_name, SPARSE_HEAD_FILE)
    return SentenceTransformerEmbedder(model_name, revision, device=device, batch_size=batch_size)


def check_dimensions(embedder: SentenceTransformerEmbedder) -> None:
    """Raise ValueError unless the embedder's vectors (and sparse weights, if any) fit the schema's columns."""
    if embedder.dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            f"{embedder.model_name} has {embedder.dimension} dimensions; the schema has {EMBEDDING_DIMENSION}"
        )
    if isinstance(embedder, SparseHeadEmbedder) and embedder.sparse_dimension != SPARSE_DIMENSION:
        raise ValueError(
            f"{embedder.model_name}'s sparse weights index {embedder.sparse_dimension} tokens; "
            f"the schema has {SPARSE_DIMENSION}"
        )
