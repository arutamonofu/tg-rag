import asyncio
from typing import Protocol

import httpx
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    async def embed_queries(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_passages(self, texts: list[str]) -> list[list[float]]: ...


class LocalHFEmbedder:
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._max_length = max_length
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        self._model.eval()
        # размерность вектора берём прямо из конфига модели (для e5-small это 384)
        self._dim: int = int(self._model.config.hidden_size)

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_sync(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []

        prefixed = [f"{prefix}{text}" for text in texts]
        results: list[list[float]] = []

        for i in range(0, len(prefixed), self._batch_size):
            batch = prefixed[i:i+self._batch_size]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt"
            )

            with torch.inference_mode():
                outputs = self._model(**encoded)

            mask = encoded["attention_mask"].unsqueeze(-1).float()
            sum_embeddings = (outputs.last_hidden_state * mask).sum(dim=1)
            token_counts = mask.sum(dim=1).clamp(min=1e-9)
            vectors = F.normalize(sum_embeddings / token_counts, p=2, dim=1)

            results.extend(vectors.tolist())

        return results

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts, "query: ")

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts, "passage: ")


class OpenAIEmbedder:
    def __init__(
            self,
            api_key: str,
            model: str = "text-embedding-3-small",
            dim: int = 1536,
            base_url: str = "https://api.openai.com/v1",
            batch_size: int = 64,
            timeout: float = 30.0
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._dim = dim
        self._base_url = base_url.rstrip("/")
        self._batch_size = batch_size
        self._timeout = timeout

    @property
    def dim(self) -> int:
        return self._dim

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float]] = []
        headers = {"Authorization": f"Bearer {self._api_key}"}

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for i in range(0, len(texts), self._batch_size):
                batch = texts[i:i+self._batch_size]
                response = await client.post(
                    f"{self._base_url}/embeddings",
                    headers=headers,
                    json={"model": self._model, "input": batch}
                )
                response.raise_for_status()
                payload = response.json()
                ordered = sorted(payload["data"], key=lambda item: item["index"])
                results.extend(item["embedding"] for item in ordered)

        return results

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts)