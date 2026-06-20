"""Local embedder for Graphiti, backed by fastembed (ONNX, CPU).

Avoids standing up a second llama-server purely for ``/v1/embeddings``.
Implements Graphiti's ``EmbedderClient`` contract (``create`` / ``create_batch``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable

from graphiti_core.embedder.client import EmbedderClient


class FastEmbedEmbedder(EmbedderClient):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    @staticmethod
    def _as_texts(input_data) -> list[str]:
        if isinstance(input_data, str):
            return [input_data]
        # Graphiti may hand us token-id iterables in some paths; coerce to str.
        out: list[str] = []
        for item in input_data:  # type: ignore[assignment]
            out.append(item if isinstance(item, str) else str(item))
        return out

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    async def create(self, input_data) -> list[float]:
        texts = self._as_texts(input_data)
        vecs = await asyncio.to_thread(self._embed_sync, texts)
        return vecs[0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, list(input_data_list))
