"""OpenAI-compatible SSE adapter for vLLM, SGLang, TGI, and llama.cpp."""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any, Awaitable, Callable, TYPE_CHECKING

from ..models import (
    EngineCapabilities,
    InferenceRequest,
    StreamChunk,
    TokenLogprob,
    ToolCallDelta,
    json_dumps_bytes,
    json_loads,
)

if TYPE_CHECKING:
    import httpx


PromptTokenCounter = Callable[[InferenceRequest], int | Awaitable[int]]


class OpenAIStreamError(RuntimeError):
    pass


def _httpx() -> Any:
    try:
        import httpx
    except ImportError as error:  # pragma: no cover - exercised without the extra
        raise ImportError("OpenAICompatibleEngine requires: pip install 'self-speculation[http]'") from error
    return httpx


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            p if isinstance(p, str) else p["text"]
            for p in value
            if isinstance(p, str) or (isinstance(p, Mapping) and isinstance(p.get("text"), str))
        )
    return ""


def _argument_fragment(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json_dumps_bytes(value).decode("utf-8")


def _tool_deltas(delta: Mapping[str, Any]) -> tuple[ToolCallDelta, ...]:
    calls: list[ToolCallDelta] = []
    for item in delta.get("tool_calls") or ():
        if not isinstance(item, Mapping):
            continue
        fn = item.get("function")
        fn = fn if isinstance(fn, Mapping) else {}
        calls.append(
            ToolCallDelta(
                index=int(item.get("index", len(calls))),
                call_id=item.get("id"),
                name=str(fn.get("name") or item.get("name") or ""),
                arguments=_argument_fragment(fn.get("arguments", item.get("arguments"))),
            )
        )
    return tuple(calls)


def _completion_logprobs(value: Any) -> tuple[TokenLogprob, ...]:
    if not isinstance(value, Mapping) or not (tokens := value.get("tokens")):
        return ()
    token_logprobs, top_logprobs = value.get("token_logprobs") or (), value.get("top_logprobs") or ()
    n_lp, n_top = len(token_logprobs), len(top_logprobs)
    return tuple(
        TokenLogprob(
            token=str(token),
            logprob=token_logprobs[i] if i < n_lp else None,
            top_logprobs=dict(top) if i < n_top and isinstance((top := top_logprobs[i]), Mapping) else {},
        )
        for i, token in enumerate(tokens)
    )


def _chat_logprobs(value: Any) -> tuple[TokenLogprob, ...]:
    if not isinstance(value, Mapping):
        return ()
    return tuple(
        TokenLogprob(
            token=str(item.get("token", "")),
            logprob=item.get("logprob"),
            top_logprobs={
                str(alt.get("token", "")): alt.get("logprob")
                for alt in item.get("top_logprobs") or ()
                if isinstance(alt, Mapping) and alt.get("logprob") is not None
            },
        )
        for item in value.get("content") or ()
        if isinstance(item, Mapping)
    )


def _usage(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        return {}
    result = {str(k): v for k, v in value.items() if isinstance(v, int)}
    details = value.get("prompt_tokens_details") or value.get("input_tokens_details")
    if isinstance(details, Mapping) and isinstance(details.get("cached_tokens"), int):
        result["cache_read_tokens"] = int(details["cached_tokens"])
    for key in ("cached_tokens", "cache_read_input_tokens"):
        if isinstance(value.get(key), int):
            result["cache_read_tokens"] = int(value[key])
    return result


class OpenAICompatibleEngine:
    """Stream either raw completions or chat completions from one endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = 300.0,
        client: "httpx.AsyncClient | None" = None,
        name: str = "openai-compatible",
        choice_index: int = 0,
        prefix_cache: bool | None = None,
        cache_read_reporting: bool = False,
        stop_str_in_output: bool = False,
        request_id_field: str | None = None,
        max_context_tokens: int | None = None,
        prompt_token_counter: PromptTokenCounter | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if choice_index < 0:
            raise ValueError("choice_index must be non-negative")
        module = _httpx()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.headers = dict(headers or {})
        self.timeout = timeout
        self.name = name
        self.choice_index = choice_index
        self.request_id_field = request_id_field
        self.prompt_token_counter = prompt_token_counter
        self.capabilities = EngineCapabilities(
            prompt=True,
            chat=True,
            structured_tool_deltas=True,
            token_ids=True,
            logprobs=True,
            prefix_cache=prefix_cache,
            cache_read_reporting=cache_read_reporting,
            stop_str_in_output=stop_str_in_output,
            max_context_tokens=max_context_tokens,
        )
        self._client = client or module.AsyncClient(limits=module.Limits(max_connections=64, max_keepalive_connections=32))
        self._owns_client = client is None
        req_headers = dict(self.headers)
        if self.api_key and "Authorization" not in req_headers:
            req_headers["Authorization"] = f"Bearer {self.api_key}"
        if not any(k.lower() == "content-type" for k in req_headers):
            req_headers["Content-Type"] = "application/json"
        self._request_headers = req_headers

    async def prompt_token_count(self, request: InferenceRequest) -> int:
        if self.prompt_token_counter is None:
            raise ValueError("OpenAI-compatible prompt counting requires prompt_token_counter")
        value = self.prompt_token_counter(request)
        return int(await value if inspect.isawaitable(value) else value)

    @property
    def completions_url(self) -> str:
        return self.base_url + "/completions"

    @property
    def chat_completions_url(self) -> str:
        return self.base_url + "/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = dict(self.headers)
        if self.api_key and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, request: InferenceRequest) -> tuple[str, dict[str, Any]]:
        body = dict(request.extra)
        body["stream"] = True
        if self.capabilities.cache_read_reporting:
            stream_options = body.setdefault("stream_options", {})
            if not isinstance(stream_options, Mapping):
                raise TypeError("extra['stream_options'] must be a mapping")
            body["stream_options"] = {**dict(stream_options), "include_usage": True}
        if self.request_id_field is not None:
            body.setdefault(self.request_id_field, request.request_id)
        for attr in ("model", "max_tokens", "temperature"):
            if (val := getattr(request, attr)) is not None:
                body[attr] = val
        if request.stop:
            body["stop"] = list(request.stop)

        if request.prompt is not None:
            top_lp = body.pop("top_logprobs", None)
            if isinstance(body.get("logprobs"), bool):
                if body["logprobs"]:
                    body["logprobs"] = int(top_lp) if isinstance(top_lp, int) and not isinstance(top_lp, bool) and top_lp > 0 else 1
                else:
                    body.pop("logprobs", None)
            if (prompt_ids := body.pop("prompt_token_ids", None)) is not None:
                body["prompt"] = prompt_ids if isinstance(prompt_ids, list) else [int(t) for t in prompt_ids]
            else:
                body["prompt"] = request.prompt
                if self.name == "vllm" and request.parent_request_id is not None:
                    body.setdefault("add_special_tokens", False)
            return self.completions_url, body

        body["messages"] = [m if type(m) is dict else dict(m) for m in request.messages]
        if request.tools:
            body["tools"] = [t if type(t) is dict else dict(t) for t in request.tools]
        return self.chat_completions_url, body

    def _chunk(self, payload: Mapping[str, Any]) -> StreamChunk | None:
        choice = next(
            (item for item in payload.get("choices") or () if isinstance(item, Mapping) and int(item.get("index", 0)) == self.choice_index),
            None,
        )
        usage = _usage(payload.get("usage"))
        if choice is None:
            return StreamChunk(usage=usage, raw=payload) if usage else None
        raw_delta = choice.get("delta") or choice.get("message")
        delta = raw_delta if isinstance(raw_delta, Mapping) else {}
        is_chat = bool(delta) or "delta" in choice or "message" in choice
        text = _content_text(delta.get("content") if is_chat else choice.get("text"))
        reasoning = next((r for k in ("reasoning_content", "reasoning", "reasoning_text") if (r := _content_text(delta.get(k)))), "") if is_chat else ""
        token_ids = tuple(int(item) for item in (choice.get("token_ids") or payload.get("token_ids") or ()))
        return StreamChunk(
            text=text, reasoning=reasoning, tool_call_deltas=_tool_deltas(delta) if is_chat else (),
            token_ids=token_ids,
            logprobs=(_chat_logprobs if is_chat else _completion_logprobs)(choice.get("logprobs")),
            finish_reason=choice.get("finish_reason"), usage=usage, raw=payload,
        )

    async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
        url, body = self._payload(request)
        async with self._client.stream(
            "POST", url, content=json_dumps_bytes(body), headers=self._request_headers, timeout=self.timeout
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                stripped = line.strip()
                if not stripped or stripped.startswith((":", "event:")):
                    continue
                data = stripped[5:].lstrip() if stripped.startswith("data:") else stripped
                if data == "[DONE]":
                    break
                try:
                    payload = json_loads(data)
                except json.JSONDecodeError as error:
                    raise OpenAIStreamError(f"invalid SSE JSON: {data[:200]}") from error
                if not isinstance(payload, Mapping):
                    continue
                if payload.get("error"):
                    raise OpenAIStreamError(str(payload["error"]))
                if (chunk := self._chunk(payload)) is not None:
                    yield chunk

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "OpenAICompatibleEngine":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()


class VLLMEngine(OpenAICompatibleEngine):
    def __init__(self, base_url: str, **kwargs: Any) -> None:
        kwargs.setdefault("name", "vllm")
        kwargs.setdefault("request_id_field", "request_id")
        kwargs.setdefault("cache_read_reporting", True)
        kwargs.setdefault("stop_str_in_output", True)
        super().__init__(base_url, **kwargs)


class SGLangEngine(OpenAICompatibleEngine):
    def __init__(self, base_url: str, **kwargs: Any) -> None:
        kwargs.setdefault("name", "sglang")
        kwargs.setdefault("request_id_field", "rid")
        kwargs.setdefault("cache_read_reporting", True)
        kwargs.setdefault("stop_str_in_output", True)
        super().__init__(base_url, **kwargs)


class TGIEngine(OpenAICompatibleEngine):
    def __init__(self, base_url: str, **kwargs: Any) -> None:
        kwargs.setdefault("name", "tgi")
        super().__init__(base_url, **kwargs)


class LlamaCppEngine(OpenAICompatibleEngine):
    def __init__(self, base_url: str, **kwargs: Any) -> None:
        kwargs.setdefault("name", "llama.cpp")
        super().__init__(base_url, **kwargs)
