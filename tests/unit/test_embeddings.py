import asyncio

import httpx
import pytest

from tg_rag.embeddings import OpenAIEmbedder


def test_openai_embedder_empty_input() -> None:
    embedder = OpenAIEmbedder(api_key="test-key")

    assert embedder.dim == 1536
    assert asyncio.run(embedder.embed_queries([])) == []
    assert asyncio.run(embedder.embed_passages([])) == []


def test_openai_embedder_batches_and_sorts_by_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def fake_post(
        self: httpx.AsyncClient,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
    ) -> httpx.Response:
        calls.append({"url": url, "headers": headers, "json": json})
        batch = json["input"]
        assert isinstance(batch, list)
        # специально возвращаем элементы в обратном порядке, чтобы проверить сортировку по index
        data = [
            {"index": i, "embedding": [float(len(text))]}
            for i, text in reversed(list(enumerate(batch)))
        ]
        return httpx.Response(
            status_code=200,
            json={"data": data},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    embedder = OpenAIEmbedder(
        api_key="secret",
        model="test-model",
        base_url="https://example.test/v1/",
        batch_size=2,
    )
    vectors = asyncio.run(embedder.embed_passages(["a", "bb", "ccc"]))

    assert len(calls) == 2
    assert calls[0]["url"] == "https://example.test/v1/embeddings"
    assert calls[0]["headers"] == {"Authorization": "Bearer secret"}
    assert calls[0]["json"] == {"model": "test-model", "input": ["a", "bb"]}
    assert calls[1]["json"] == {"model": "test-model", "input": ["ccc"]}
    assert vectors == [[1.0], [2.0], [3.0]]


def test_openai_embedder_raises_on_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_post(
            self: httpx.AsyncClient,
            url: str,
            **kwargs: object
    ) -> httpx.Response:
        return httpx.Response(401, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    embedder = OpenAIEmbedder(api_key="bad-key")

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(embedder.embed_queries(["test"]))