"""LLM：OpenAI 兼容 API 与本地 Ollama。"""
from __future__ import annotations

import json
import os
from typing import Iterator

import requests
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from providers.base import register_llm

_MESSAGES_KEYWORDS = {"api": "LLM", "ollama": "OLLAMA"}


@register_llm("api")
class OpenAICompatLLM:
    """OpenAI 兼容协议，兼容 DeepSeek / OpenAI / 硅基流动等。"""

    name = "api"
    supports_tools = True

    def __init__(self, **kwargs) -> None:
        self.api_key = kwargs.get("api_key") or os.environ.get("LLM_API_KEY", "")
        self.base_url = kwargs.get("base_url") or os.environ.get(
            "LLM_BASE_URL", "https://api.deepseek.com/v1"
        )
        self.model = kwargs.get("model") or os.environ.get("LLM_MODEL", "deepseek-chat")
        self.temperature = kwargs.get("temperature", 0.2)
        self.max_tokens = kwargs.get("max_tokens", 2048)
        if not self.api_key:
            raise RuntimeError("LLM_API_KEY 未设置（或改用 Ollama 本地模式）")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def complete(
        self,
        prompt: str,
        history: list[dict] | None = None,
        stream: bool = True,
        **kwargs,
    ) -> Iterator[str] | str:
        messages = [{"role": "system", "content": "你是一个严谨、简洁的助手。"}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})

        if stream:
            return self._stream(messages, kwargs)
        return self._complete(messages, kwargs)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    def _complete(self, messages, kwargs) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            stream=False,
        )
        return resp.choices[0].message.content or ""

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    def _stream(self, messages, kwargs) -> Iterator[str]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            stream=True,
        )
        for chunk in resp:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    # ---------- Function Calling ----------
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = True,
        **kwargs,
    ) -> Iterator[dict] | dict:
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"
        if stream:
            return self._chat_stream(params)
        return self._chat_complete(params)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    def _chat_complete(self, params) -> dict:
        resp = self.client.chat.completions.create(stream=False, **params)
        msg = resp.choices[0].message
        return {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": _normalize_tool_calls(msg.tool_calls),
        }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    def _chat_stream(self, params) -> Iterator[dict]:
        resp = self.client.chat.completions.create(stream=True, **params)
        acc: dict[int, dict] = {}
        order: list[int] = []
        for chunk in resp:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                yield {"type": "delta", "text": delta.content}
            for tc in delta.tool_calls or []:
                i = tc.index
                if i not in acc:
                    acc[i] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    order.append(i)
                if tc.id:
                    acc[i]["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        acc[i]["function"]["name"] += tc.function.name
                    if tc.function.arguments:
                        acc[i]["function"]["arguments"] += tc.function.arguments
        if order:
            yield {"type": "tool_calls", "tool_calls": [acc[i] for i in order]}


def _normalize_tool_calls(tool_calls) -> list[dict] | None:
    """把 OpenAI SDK 的 tool_calls 归一化为标准 dict。"""
    if not tool_calls:
        return None
    out = []
    for tc in tool_calls:
        out.append(
            {
                "id": tc.id or "",
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
            }
        )
    return out


@register_llm("ollama")
class OllamaLLM:
    name = "ollama"
    supports_tools = True

    def __init__(self, **kwargs) -> None:
        self.base_url = kwargs.get("base_url") or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        ).rstrip("/")
        self.model = kwargs.get("model") or os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        self.temperature = kwargs.get("temperature", 0.2)

    def complete(
        self,
        prompt: str,
        history: list[dict] | None = None,
        stream: bool = True,
        **kwargs,
    ) -> Iterator[str] | str:
        messages = [{"role": "system", "content": "你是一个严谨、简洁的助手。"}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
            },
        }
        if stream:
            return self._stream(payload)
        return self._complete(payload)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _complete(self, payload) -> str:
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _stream(self, payload) -> Iterator[str]:
        with requests.post(
            f"{self.base_url}/api/chat", json=payload, stream=True, timeout=300
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                if data.get("done"):
                    break
                chunk = data.get("message", {}).get("content", "")
                if chunk:
                    yield chunk

    # ---------- Function Calling ----------
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = True,
        **kwargs,
    ) -> Iterator[dict] | dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {"temperature": kwargs.get("temperature", self.temperature)},
        }
        if tools:
            payload["tools"] = tools
        if stream:
            return self._chat_stream(payload)
        return self._chat_complete(payload)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _chat_complete(self, payload) -> dict:
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message", {}) or {}
        return {
            "role": "assistant",
            "content": msg.get("content", ""),
            "tool_calls": _ollama_tool_calls(msg),
        }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _chat_stream(self, payload) -> Iterator[dict]:
        tool_calls = None
        with requests.post(
            f"{self.base_url}/api/chat", json=payload, stream=True, timeout=300
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message", {}) or {}
                chunk = msg.get("content", "")
                if chunk:
                    yield {"type": "delta", "text": chunk}
                calls = msg.get("tool_calls")
                if calls:
                    tool_calls = calls
                if data.get("done"):
                    break
        if tool_calls:
            yield {"type": "tool_calls", "tool_calls": _ollama_tool_calls({"tool_calls": tool_calls})}


def _ollama_tool_calls(msg: dict) -> list[dict] | None:
    """把 Ollama 的 tool_calls 归一化为 OpenAI 风格。"""
    calls = msg.get("tool_calls")
    if not calls:
        return None
    out = []
    for tc in calls:
        fn = tc.get("function", {}) or {}
        args = fn.get("arguments", {}) or {}
        out.append(
            {
                "id": tc.get("id", "") or "",
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": json.dumps(args, ensure_ascii=False) if not isinstance(args, str) else args,
                },
            }
        )
    return out
