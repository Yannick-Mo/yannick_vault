"""providers 包：Embedding / Rerank / LLM 接口与实现。

导入本包即完成所有内置 Provider 的注册。
"""
from providers import base  # noqa: F401
from providers.embedding import openai_emb  # noqa: F401
from providers.llm import llm  # noqa: F401
from providers.rerank import jina_rerank  # noqa: F401
