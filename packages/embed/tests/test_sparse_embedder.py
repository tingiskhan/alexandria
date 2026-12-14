"""SparseHeadEmbedder's and make_embedder's own logic, with a fake model and hub. test_embedder.py covers BGE-M3."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

from alexandria_core.db import EMBEDDING_DIMENSION, MAX_SPARSE_NONZERO, SPARSE_DIMENSION
from alexandria_embed import embedder as module
from alexandria_embed.embedder import SentenceTransformerEmbedder, SparseHeadEmbedder, check_dimensions, make_embedder

CLS, EOS, PAD = 0, 2, 1
HIDDEN = 2
# The head weighs a token by its first hidden unit minus its second: relu(h0 - h1).
HEAD = {"weight": torch.tensor([[1.0, -1.0]]), "bias": torch.tensor([0.0])}


class FakeTokenizer:
    cls_token_id, eos_token_id, pad_token_id, unk_token_id = CLS, EOS, PAD, None

    def __len__(self) -> int:
        return 10


class FakeModel:
    """Returns, per text, the raw outputs sentence-transformers gives with output_value=None."""

    tokenizer = FakeTokenizer()

    def __init__(self, name: str, *, revision: str, device: str | None) -> None:
        self.calls: list[tuple[str, Any, dict[str, Any]]] = []
        self.outputs: list[dict[str, torch.Tensor]] = []

    def get_embedding_dimension(self) -> int:
        return 2

    def encode_document(self, texts: list[str], **kwargs: Any) -> list[dict[str, torch.Tensor]]:
        self.calls.append(("document", texts, kwargs))
        return self.outputs[: len(texts)]

    def encode_query(self, texts: list[str], **kwargs: Any) -> list[dict[str, torch.Tensor]]:
        self.calls.append(("query", texts, kwargs))
        return self.outputs[:1]


def output(tokens: list[tuple[int, float, bool]]) -> dict[str, torch.Tensor]:
    """Raw outputs for (token id, weight the head gives it, attended) triples; the sentence embedding is (3, 4)."""
    return {
        "input_ids": torch.tensor([t for t, _, _ in tokens]),
        "attention_mask": torch.tensor([int(a) for _, _, a in tokens]),
        "token_embeddings": torch.tensor([[w, 0.0] for _, w, _ in tokens]),
        "sentence_embedding": torch.tensor([3.0, 4.0]),
    }


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "SentenceTransformer", FakeModel)


def sparse_embedder(*outputs: dict[str, torch.Tensor]) -> SparseHeadEmbedder:
    embedder = SparseHeadEmbedder("some/model", "abc123", HEAD, batch_size=4)
    model = embedder._model
    assert isinstance(model, FakeModel)
    model.outputs = list(outputs)
    return embedder


def test_weights_keep_the_max_per_token_and_drop_special_masked_and_zero_tokens() -> None:
    embedder = sparse_embedder(
        output(
            [
                (CLS, 9.0, True),
                (5, 0.5, True),
                (5, 0.8, True),
                (6, -1.0, True),
                (7, 0.3, True),
                (EOS, 9.0, True),
                (8, 4.0, False),
                (PAD, 9.0, False),
            ]
        )
    )

    [(dense, weights)] = embedder.embed_documents_sparse(["text"])

    assert dense == pytest.approx([0.6, 0.8])
    assert weights == pytest.approx({5: 0.8, 7: 0.3})
    assert all(type(t) is int and type(w) is float for t, w in weights.items())


def test_documents_and_query_use_one_raw_pass_each() -> None:
    embedder = sparse_embedder(output([(5, 1.0, True)]), output([(6, 2.0, True)]))

    pairs = embedder.embed_documents_sparse(("a", "b"))
    query = embedder.embed_query_sparse("q")

    assert [w for _, w in pairs] == [{5: 1.0}, {6: 2.0}]
    assert query[1] == {5: 1.0}
    model = embedder._model
    assert isinstance(model, FakeModel)
    [(kind, texts, kwargs), (query_kind, query_texts, query_kwargs)] = model.calls
    assert (kind, texts, kwargs["batch_size"], kwargs["output_value"]) == ("document", ["a", "b"], 4, None)
    assert (query_kind, query_texts, query_kwargs["output_value"]) == ("query", ["q"], None)


def test_no_documents_skips_the_model() -> None:
    embedder = sparse_embedder()

    assert embedder.embed_documents_sparse([]) == []
    model = embedder._model
    assert isinstance(model, FakeModel)
    assert model.calls == []


def test_only_the_largest_weights_are_kept() -> None:
    tokens = [(10 + i, float(i + 1), True) for i in range(MAX_SPARSE_NONZERO + 5)]
    embedder = sparse_embedder(output(tokens))

    [(_, weights)] = embedder.embed_documents_sparse(["long"])

    assert len(weights) == MAX_SPARSE_NONZERO
    assert min(weights.values()) == 6.0  # the five smallest are gone


def test_sparse_dimension_is_the_vocabulary_size() -> None:
    assert sparse_embedder().sparse_dimension == 10


def raising(error: Exception) -> Callable[..., str]:
    def download(*args: Any, **kwargs: Any) -> str:
        raise error

    return download


def test_make_embedder_without_a_sparse_head_is_dense_only(monkeypatch: pytest.MonkeyPatch) -> None:
    response = httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co"))
    monkeypatch.setattr(module, "hf_hub_download", raising(RemoteEntryNotFoundError("404", response=response)))

    embedder = make_embedder("some/model", "abc123", device="cpu", batch_size=8)

    assert type(embedder) is SentenceTransformerEmbedder


def test_offline_with_the_head_known_missing_is_dense_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "hf_hub_download", raising(LocalEntryNotFoundError("offline")))
    monkeypatch.setattr(module, "try_to_load_from_cache", lambda *args, **kwargs: object())  # hub said: no such file

    assert type(make_embedder("some/model", "abc123")) is SentenceTransformerEmbedder


def test_offline_without_knowing_about_the_head_refuses_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "hf_hub_download", raising(LocalEntryNotFoundError("offline")))
    monkeypatch.setattr(module, "try_to_load_from_cache", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match=r"Can't tell whether some/model@abc123 has a sparse head"):
        make_embedder("some/model", "abc123")


def test_make_embedder_loads_the_sparse_head_from_the_same_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "sparse_linear.pt"
    torch.save(HEAD, path)
    requests: list[tuple[str, str, str]] = []

    def download(repo: str, filename: str, *, revision: str) -> str:
        requests.append((repo, filename, revision))
        return str(path)

    monkeypatch.setattr(module, "hf_hub_download", download)

    embedder = make_embedder("some/model", "abc123")

    assert isinstance(embedder, SparseHeadEmbedder)
    assert requests == [("some/model", "sparse_linear.pt", "abc123")]


class Sized:
    model_name = "m"

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension


def test_check_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    check_dimensions(Sized(EMBEDDING_DIMENSION))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="768 dimensions; the schema has 1024"):
        check_dimensions(Sized(768))  # ty: ignore[invalid-argument-type]

    sparse = sparse_embedder()
    sparse.dimension = EMBEDDING_DIMENSION
    with pytest.raises(ValueError, match=f"index 10 tokens; the schema has {SPARSE_DIMENSION}"):
        check_dimensions(sparse)
    sparse.sparse_dimension = SPARSE_DIMENSION
    check_dimensions(sparse)
