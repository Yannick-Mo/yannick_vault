"""OpenAI 兼容协议嵌入（硅基流动 / OpenAI 共用）。"""
from __future__ import annotations

import os

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from providers.base import register_embedding


class OpenAICompatibleEmbedding:
    name = "openai-compatible"
    normalize = True

    def __init__(self, api_key: str, base_url: str, model: str, dim: int) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.dim = dim

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        reraise=True,
    )
    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(input=batch, model=self.model)
            vectors = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
            if self.normalize:
                vectors = [self._normalize(v) for v in vectors]
            out.extend(vectors)
        return out

    @staticmethod
    def _normalize(vec: list[float]) -> list[float]:
        arr = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm == 0:
            return vec
        return (arr / norm).tolist()


@register_embedding("siliconflow")
class SiliconFlowEmbedding(OpenAICompatibleEmbedding):
    def __init__(self, **kwargs) -> None:
        super().__init__(
            api_key=os.environ.get("SILICONFLOW_API_KEY", ""),
            base_url=os.environ.get(
                "SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"
            ),
            model=os.environ.get("SILICONFLOW_MODEL", "BAAI/bge-m3"),
            dim=kwargs.get("dim", 1024),
        )
        self.name = "siliconflow"


@register_embedding("openai")
class OpenAIEmbedding(OpenAICompatibleEmbedding):
    def __init__(self, **kwargs) -> None:
        super().__init__(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            dim=kwargs.get("dim", 1536),
        )
        self.name = "openai"


@register_embedding("local")
class LocalEmbedding:
    """本地兜底（sentence-transformers）。重依赖，懒加载，未安装时报错。"""

    name = "local"
    normalize = True

    def __init__(self, **kwargs) -> None:
        self.dim = kwargs.get("dim", 512)
        self._model = None

    def _ensure(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover
                raise RuntimeError(
                    "本地嵌入需要安装 sentence-transformers（重依赖，默认未安装）"
                ) from e
            self._model = SentenceTransformer(
                os.environ.get("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
            )
            self.dim = self._model.get_sentence_embedding_dimension()
        return self._model

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        model = self._ensure()
        vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
        return [v.tolist() for v in vecs]
