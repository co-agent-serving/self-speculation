"""Unified OpenAI-compatible KV-shared gateway and self-speculation sidecar.

Proxies ``/v1/*`` to any OpenAI-compatible inference engine (vLLM GPU/NPU,
SGLang, llama.cpp, etc.) while hosting ``/self-speculation/*`` control routes:

- Injects ``return_token_ids: true`` on proxied streaming Actor chat requests so
  supporting engines supply exact ``prompt_token_ids``, ``prompt_text``, and
  streamed ``token_ids`` to ``SelfSpeculationControlPlane`` for zero-drift KV
  prefix reuse on D1 forks, while stripping the gateway-injected prompt echo
  from chunk 0 before forwarding downstream.
- Signals Actor prompt prefill completion so queued pre-stream forks release
  only after prefill finishes instead of contending with Actor prefill.
- Rewrites eligible no-thinking streaming Drafter ``/v1/chat/completions``
  requests to ``/v1/completions`` via ``plan_kv_shared_chat_request`` so they
  reuse the Actor's KV prefix cache, translating completion SSE chunks back
  into standard OpenAI ``chat.completion.chunk`` tool-call frames.
- Transparently decompresses RFC 9110 ``Content-Encoding: gzip`` request bodies
  across both ``/v1/*`` and ``/self-speculation/*`` routes.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .control_plane import (
    CandidateBundleBuilder,
    SelfSpeculationControlPlane,
    SnapshotForkRunner,
    _coerce_tool_call_arguments,
    install_self_speculation_routes,
)
from .drafts import DraftFeedback
from .engines import ForkCachePolicy, InferenceEngine, VLLMEngine
from .integrations.vllm import VLLMHTTPDraftFeedback
from .models import StreamChunk, json_dumps_bytes, json_loads


DEFAULT_UPSTREAM_URL = "http://127.0.0.1:8000"
DEFAULT_GATEWAY_HOST = "127.0.0.1"
DEFAULT_GATEWAY_PORT = 8010
DEFAULT_MAX_CONTEXT_TOKENS = 65536
DEFAULT_MAX_DRAFT_TOKENS = 64
DEFAULT_MAX_CANDIDATES = 64
DEFAULT_PREWARM_WAIT_S = 1.5
DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_READ_TIMEOUT_S = 600.0
DEFAULT_WRITE_TIMEOUT_S = 60.0
DEFAULT_POOL_TIMEOUT_S = 10.0
DEFAULT_MAX_CONNECTIONS = 64
DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 32
DEFAULT_FORK_TIMEOUT_S = 60.0
DEFAULT_FEEDBACK_TIMEOUT_S = 10.0
DEFAULT_MAX_PROMPT_LENGTH_CACHE = 256
HEALTH_PATH = "/health"
SELF_SPECULATION_PREFIX = "/self-speculation"
OPENAI_API_PREFIX = "/v1"
CHAT_COMPLETION_ID_HEX_LENGTH = 16
TOOL_CALL_ID_HEX_LENGTH = 12
FALLBACK_SPECIAL_TAGS = ("<tool_call>", "</tool_call>", "<think>", "</think>")
HOP_BY_HOP_REQUEST_HEADERS = frozenset(
    {"host", "content-length", "transfer-encoding", "content-encoding"}
)
HOP_BY_HOP_RESPONSE_HEADERS = frozenset(
    {"content-length", "transfer-encoding", "content-encoding"}
)

EventSink = Callable[[dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    """Configuration for the unified OpenAI-compatible self-speculation gateway."""

    model: str
    upstream_url: str = DEFAULT_UPSTREAM_URL
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    max_self_drafts: int | None = None
    cache_policy: ForkCachePolicy = "prefer"
    prewarm_wait_s: float = DEFAULT_PREWARM_WAIT_S
    trust_remote_code: bool = True
    local_files_only: bool = True
    auth_token: str | None = None
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S
    read_timeout_s: float = DEFAULT_READ_TIMEOUT_S
    write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S
    pool_timeout_s: float = DEFAULT_POOL_TIMEOUT_S
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    max_keepalive_connections: int = DEFAULT_MAX_KEEPALIVE_CONNECTIONS
    fork_timeout_s: float = DEFAULT_FORK_TIMEOUT_S
    feedback_timeout_s: float = DEFAULT_FEEDBACK_TIMEOUT_S
    control_prefix: str = SELF_SPECULATION_PREFIX
    max_prompt_length_cache: int = DEFAULT_MAX_PROMPT_LENGTH_CACHE
    enable_kv_shared_drafter: bool = True
    enable_return_token_ids: bool = True
    enable_gzip_requests: bool = True


def make_jsonl_event_sink(path: Path) -> EventSink:
    """Create a line-buffered JSONL event logger for gateway telemetry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8", buffering=1)

    def sink(event: dict[str, Any]) -> None:
        record = {"ts": time.time(), **event}
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    return sink


def build_special_tag_encoder(tokenizer: Any) -> Callable[[str], list[int]]:
    """Build a model-agnostic encoder preserving special XML/envelope tags."""
    special_tags: tuple[str, ...] = tuple(
        sorted(
            {
                tok
                for tok in (getattr(tokenizer, "all_special_tokens", None) or ())
                if isinstance(tok, str) and tok.startswith("<") and tok.endswith(">")
            }
            | set(FALLBACK_SPECIAL_TAGS),
            key=len,
            reverse=True,
        )
    )

    def encode_draft(text: str) -> list[int]:
        if hasattr(tokenizer, "tokenize_segment"):
            out: list[int] = []
            idx = 0
            while idx < len(text):
                matched = next((tag for tag in special_tags if text.startswith(tag, idx)), None)
                if matched:
                    out.extend(tokenizer.tokenize_segment(matched, allow_special=True))
                    idx += len(matched)
                else:
                    next_pos = min(
                        (pos for tag in special_tags if (pos := text.find(tag, idx)) >= 0),
                        default=len(text),
                    )
                    out.extend(tokenizer.tokenize_segment(text[idx:next_pos], allow_special=False))
                    idx = next_pos
            return out
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]

    return encode_draft


def decompress_gzip_body(body: bytes, content_encoding: str | None) -> bytes:
    """Decompress a gzip-encoded HTTP request body when requested."""
    if body and content_encoding and content_encoding.strip().lower() == "gzip":
        return gzip.decompress(body)
    return body


class _GzipRequestDecompressionMiddleware:
    """ASGI middleware that transparently inflates ``Content-Encoding: gzip`` requests."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or ())
        encoding = next(
            (v.decode("latin-1").strip().lower() for k, v in raw_headers if k.lower() == b"content-encoding"),
            "",
        )
        if encoding != "gzip":
            await self.app(scope, receive, send)
            return
        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message.get("type") == "http.request":
                body_part = message.get("body") or b""
                if body_part:
                    chunks.append(body_part)
                if not message.get("more_body", False):
                    break
            elif message.get("type") == "http.disconnect":
                return
        compressed = b"".join(chunks)
        try:
            plain = gzip.decompress(compressed) if compressed else b""
        except (OSError, EOFError) as error:
            payload = json_dumps_bytes({"detail": f"invalid gzip request body: {error}"})
            await send(
                {
                    "type": "http.response.start",
                    "status": 400,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(payload)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": payload, "more_body": False})
            return
        filtered_headers = [
            (k, v)
            for k, v in raw_headers
            if k.lower() not in (b"content-encoding", b"content-length")
        ]
        filtered_headers.append((b"content-length", str(len(plain)).encode("ascii")))
        new_scope = {**scope, "headers": filtered_headers}
        delivered = False

        async def inflated_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": plain, "more_body": False}
            return await receive()

        await self.app(new_scope, inflated_receive, send)


def _apply_chat_template(
    tokenizer: Any,
    messages: Sequence[Any],
    tools: Sequence[Any],
    *,
    tokenize: bool,
    kwargs: Mapping[str, Any],
) -> Any:
    try:
        return tokenizer.apply_chat_template(
            list(messages),
            tools=list(tools) or None,
            tokenize=tokenize,
            add_generation_prompt=True,
            **dict(kwargs),
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            list(messages),
            tools=list(tools) or None,
            tokenize=tokenize,
            add_generation_prompt=True,
        )


def _emit_tool_call_sse_frames(
    calls: Sequence[Any],
    *,
    tools: Sequence[Any],
    format_name: str,
    chat_id: str,
    created: int,
    model_name: str,
    start_index: int,
    sent_role: bool,
) -> tuple[list[bytes], int, bool]:
    coerced = _coerce_tool_call_arguments(list(calls), tools, format_name=format_name)
    frames: list[bytes] = []
    emitted = start_index
    role_sent = sent_role
    for call in coerced:
        idx = emitted
        emitted += 1
        args_str = (
            json_dumps_bytes(call.arguments).decode("utf-8")
            if not isinstance(call.arguments, str)
            else call.arguments
        )
        delta: dict[str, Any] = {
            "tool_calls": [
                {
                    "index": idx,
                    "id": f"call_kv_{uuid.uuid4().hex[:TOOL_CALL_ID_HEX_LENGTH]}",
                    "type": "function",
                    "function": {"name": call.name, "arguments": args_str},
                }
            ]
        }
        if not role_sent:
            delta["role"] = "assistant"
            role_sent = True
        frame = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        frames.append(b"data: " + json_dumps_bytes(frame) + b"\n\n")
    return frames, emitted, role_sent


def create_gateway_app(
    config: GatewayConfig,
    *,
    tokenizer: Any | None = None,
    control_plane: SelfSpeculationControlPlane | None = None,
    proxy_client: Any | None = None,
    feedback: DraftFeedback | None = None,
    fork_engine: InferenceEngine | None = None,
    on_event: EventSink | None = None,
) -> Any:
    """Build a FastAPI application serving ``/v1/*`` and ``/self-speculation/*``."""
    try:
        import httpx
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, StreamingResponse
    except ImportError as error:  # pragma: no cover - optional server/http deps
        raise ImportError(
            "gateway requires: pip install 'self-speculation[http,server]'"
        ) from error

    upstream_base = config.upstream_url.rstrip("/")
    emit = on_event or (lambda _event: None)

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config.model,
            trust_remote_code=config.trust_remote_code,
            local_files_only=config.local_files_only,
            token=False,
        )

    encode_draft = build_special_tag_encoder(tokenizer)
    actor_template_kwargs: dict[str, dict[str, Any]] = {}
    base_str_len_cache: dict[str, tuple[str, int]] = {}

    def render_prompt_str(req: Any) -> str:
        kw = dict(actor_template_kwargs.get(req.request_id, {}))
        try:
            text = _apply_chat_template(
                tokenizer, req.messages, req.tools, tokenize=False, kwargs=kw
            )
        except Exception:
            out = _apply_chat_template(
                tokenizer, req.messages, req.tools, tokenize=True, kwargs=kw
            )
            if hasattr(out, "input_ids"):
                out = out.input_ids
            if isinstance(out, Mapping):
                out = out["input_ids"]
            if out and isinstance(out[0], Sequence):
                out = out[0]
            ids = [int(t) for t in out]
            text = tokenizer.decode(ids, skip_special_tokens=False)
            base_str_len_cache[req.request_id] = (text, len(ids))
            return text
        cached = base_str_len_cache.get(req.request_id)
        if cached is None or cached[0] != text:
            base_str_len_cache[req.request_id] = (text, len(encode_draft(text)))
            if len(base_str_len_cache) > config.max_prompt_length_cache:
                del base_str_len_cache[next(iter(base_str_len_cache))]
        return text

    def count_prompt(req: Any) -> int:
        ids = req.extra.get("prompt_token_ids")
        if ids is not None:
            return len(ids)
        parent = req.parent_request_id or req.request_id
        cached = base_str_len_cache.get(parent)
        if cached is not None and req.prompt and req.prompt.startswith(cached[0]):
            tail = req.prompt[len(cached[0]) :]
            return cached[1] + (len(encode_draft(tail)) if tail else 0)
        return len(encode_draft(req.prompt or ""))

    owns_proxy_client = proxy_client is None
    client = proxy_client or httpx.AsyncClient(
        base_url=upstream_base,
        timeout=httpx.Timeout(
            connect=config.connect_timeout_s,
            read=config.read_timeout_s,
            write=config.write_timeout_s,
            pool=config.pool_timeout_s,
        ),
        limits=httpx.Limits(
            max_connections=config.max_connections,
            max_keepalive_connections=config.max_keepalive_connections,
        ),
    )

    owns_feedback = False
    owns_fork_engine = False
    if control_plane is None:
        if feedback is None:
            feedback = VLLMHTTPDraftFeedback(upstream_base, timeout=config.feedback_timeout_s)
            owns_feedback = True
        if fork_engine is None:
            fork_engine = VLLMEngine(
                upstream_base + OPENAI_API_PREFIX,
                prefix_cache=True,
                max_context_tokens=config.max_context_tokens,
                prompt_token_counter=count_prompt,
                timeout=config.fork_timeout_s,
            )
            owns_fork_engine = True
        fork_runner = SnapshotForkRunner(
            fork_engine,
            encode_draft,
            prompt_renderer=render_prompt_str,
            token_decoder=lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False),
            max_draft_tokens=config.max_draft_tokens,
            cache_policy=config.cache_policy,
            prewarm_wait_s=config.prewarm_wait_s,
        )

        class _InstrumentedControlPlane(SelfSpeculationControlPlane):
            async def fork(self, payload: Mapping[str, Any]):
                t0 = time.perf_counter()
                req_id = str(payload.get("request_id") or "")
                snapshot = payload.get("snapshot")
                attempt = snapshot.get("attempt") if isinstance(snapshot, Mapping) else None
                try:
                    receipt = await super().fork(payload)
                    cands = (receipt.details.get("bundle") or {}).get("candidates") or ()
                    self_cand = next(
                        (c for c in cands if isinstance(c.get("fork"), dict)),
                        next(
                            (c for c in cands if "self-speculation" in (c.get("sources") or ())),
                            None,
                        ),
                    )
                    emit(
                        {
                            "event": "fork_ok",
                            "request_id": req_id,
                            "attempt": attempt,
                            "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
                            "d3_async": bool(receipt.details.get("d3_async")),
                            "tool_calls": self_cand.get("tool_calls") if self_cand else None,
                            "fork": self_cand.get("fork") if self_cand else None,
                            "draft_token_count": receipt.draft_token_count,
                        }
                    )
                    return receipt
                except Exception as exc:
                    emit(
                        {
                            "event": "fork_err",
                            "request_id": req_id,
                            "attempt": attempt,
                            "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    raise

            async def clear(self, request_id: str):
                actor_template_kwargs.pop(request_id, None)
                base_str_len_cache.pop(request_id, None)
                outcome = await super().clear(request_id)
                emit(
                    {
                        "event": "clear",
                        "request_id": request_id,
                        "verification": outcome.to_mapping() if outcome is not None else None,
                    }
                )
                return outcome

        cp_kwargs: dict[str, Any] = {}
        if config.max_self_drafts is not None:
            cp_kwargs["max_self_drafts"] = config.max_self_drafts
        control_plane = _InstrumentedControlPlane(
            feedback,
            CandidateBundleBuilder(
                encode_draft,
                max_candidates=config.max_candidates,
                max_draft_tokens=config.max_draft_tokens,
            ),
            fork_runner=fork_runner,
            **cp_kwargs,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        emit({"event": "gateway_start", "model": config.model, "upstream_url": upstream_base})
        try:
            yield
        finally:
            if owns_proxy_client:
                await client.aclose()
            if owns_fork_engine and fork_engine is not None and hasattr(fork_engine, "aclose"):
                await fork_engine.aclose()
            if owns_feedback and feedback is not None and hasattr(feedback, "aclose"):
                await feedback.aclose()

    app = FastAPI(lifespan=lifespan)
    if config.enable_gzip_requests:
        app.add_middleware(_GzipRequestDecompressionMiddleware)

    if config.auth_token:
        expected = f"Bearer {config.auth_token}"

        async def check_auth(request, call_next):
            if request.url.path != HEALTH_PATH and request.headers.get("authorization") != expected:
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
            return await call_next(request)

        app.middleware("http")(check_auth)

    install_self_speculation_routes(
        app,
        control_plane,
        prefix=config.control_prefix,
        provider=True,
        prewarmed_context=True,
    )

    @app.get(HEALTH_PATH)
    async def health() -> dict[str, Any]:
        return {"status": "ok", "model": config.model, "upstream_url": upstream_base, "vllm_url": upstream_base}

    async def proxy_openai(path: str, request: Any):
        raw_body = await request.body()
        body = (
            decompress_gzip_body(raw_body, request.headers.get("content-encoding"))
            if config.enable_gzip_requests
            else raw_body
        )
        req_id: str | None = None
        is_chat = path == "chat/completions" and request.method == "POST"
        parsed_actor_body: dict[str, Any] | None = None
        parsed_body: dict[str, Any] | None = None
        is_streaming_chat = False
        injected_return_token_ids = False
        forward_body = body

        if is_chat and body:
            try:
                parsed = json_loads(body)
                if isinstance(parsed, dict):
                    parsed_body = parsed
                    raw_id = parsed.get("request_id")
                    req_id = raw_id if isinstance(raw_id, str) and raw_id else None
                    is_streaming_chat = bool(parsed.get("stream"))
                    if req_id is not None:
                        kw = parsed.get("chat_template_kwargs")
                        if isinstance(kw, Mapping):
                            actor_template_kwargs[req_id] = dict(kw)
                        elif parsed.get("reasoning_effort") is not None:
                            actor_template_kwargs[req_id] = {
                                "reasoning_effort": parsed["reasoning_effort"]
                            }
                        parsed_actor_body = parsed
                        if (
                            config.enable_return_token_ids
                            and is_streaming_chat
                            and not parsed.get("return_token_ids")
                        ):
                            upstream_parsed = dict(parsed)
                            upstream_parsed["return_token_ids"] = True
                            forward_body = json_dumps_bytes(upstream_parsed)
                            injected_return_token_ids = True
            except Exception:
                pass

        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP_REQUEST_HEADERS
        }
        if req_id is not None and not any(k.lower() == "x-request-id" for k in headers):
            headers["x-request-id"] = req_id
        t_start = time.perf_counter()

        kv_plan: dict[str, Any] | None = None
        if (
            config.enable_kv_shared_drafter
            and is_chat
            and parsed_body is not None
            and req_id is None
            and is_streaming_chat
            and control_plane.fork_runner is not None
        ):
            try:
                kv_plan = await asyncio.to_thread(
                    control_plane.plan_kv_shared_chat_request,
                    parsed_body,
                    render_prompt=lambda m, t, kw: _apply_chat_template(
                        tokenizer, m, t, tokenize=False, kwargs=dict(kw)
                    ),
                    encode_tokens=encode_draft,
                )
            except Exception:
                kv_plan = None

        if kv_plan is not None and control_plane.fork_runner is not None:
            comp_req = client.build_request(
                "POST",
                OPENAI_API_PREFIX + "/completions",
                headers={**headers, "content-type": "application/json"},
                content=json_dumps_bytes(kv_plan["completion_body"]),
            )
            comp_resp = await client.send(comp_req, stream=True)
            if comp_resp.status_code == 200:
                comp_headers = {
                    k: v
                    for k, v in comp_resp.headers.items()
                    if k.lower() not in HOP_BY_HOP_RESPONSE_HEADERS
                }
                parser_registry = control_plane.fork_runner.parser_registry

                async def kv_chat_stream():
                    chat_id = f"chatcmpl-kv-{uuid.uuid4().hex[:CHAT_COMPLETION_ID_HEX_LENGTH]}"
                    created = int(time.time())
                    plan_model = kv_plan["model"]
                    decoder = parser_registry.decoder(
                        kv_plan["decoder_name"], initial_text=kv_plan["decoder_prefix"]
                    )
                    first_at: float | None = None
                    emitted_calls = 0
                    sent_role = False
                    last_usage = None
                    raw_text_parts: list[str] = []
                    buf = b""
                    try:
                        async for chunk in comp_resp.aiter_raw():
                            if first_at is None:
                                first_at = time.perf_counter()
                            buf += chunk
                            while True:
                                nl = buf.find(b"\n")
                                if nl < 0:
                                    break
                                line = buf[:nl].strip()
                                buf = buf[nl + 1 :]
                                if not line.startswith(b"data:"):
                                    continue
                                payload_bytes = line[5:].strip()
                                if not payload_bytes or payload_bytes == b"[DONE]":
                                    continue
                                try:
                                    obj = json_loads(payload_bytes)
                                except Exception:
                                    continue
                                if not isinstance(obj, dict):
                                    continue
                                if obj.get("usage"):
                                    last_usage = obj["usage"]
                                choices = obj.get("choices") or ()
                                if choices and isinstance(choices[0], dict):
                                    txt = choices[0].get("text") or ""
                                    if txt:
                                        raw_text_parts.append(txt)
                                        newly = decoder.feed(StreamChunk(text=txt))
                                        if newly:
                                            frames, emitted_calls, sent_role = _emit_tool_call_sse_frames(
                                                newly,
                                                tools=kv_plan["tools"],
                                                format_name=kv_plan["format_name"],
                                                chat_id=chat_id,
                                                created=created,
                                                model_name=plan_model,
                                                start_index=emitted_calls,
                                                sent_role=sent_role,
                                            )
                                            for frame in frames:
                                                yield frame
                        tail = decoder.finish()
                        if tail:
                            frames, emitted_calls, sent_role = _emit_tool_call_sse_frames(
                                tail,
                                tools=kv_plan["tools"],
                                format_name=kv_plan["format_name"],
                                chat_id=chat_id,
                                created=created,
                                model_name=plan_model,
                                start_index=emitted_calls,
                                sent_role=sent_role,
                            )
                            for frame in frames:
                                yield frame
                        if emitted_calls == 0:
                            full_txt = "".join(raw_text_parts).strip()
                            if full_txt:
                                content_frame = {
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": plan_model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"role": "assistant", "content": full_txt},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                yield b"data: " + json_dumps_bytes(content_frame) + b"\n\n"
                        finish_frame = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": plan_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": "tool_calls" if emitted_calls > 0 else "stop",
                                }
                            ],
                        }
                        yield b"data: " + json_dumps_bytes(finish_frame) + b"\n\n"
                        if last_usage is not None:
                            usage_frame = {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": plan_model,
                                "choices": [],
                                "usage": last_usage,
                            }
                            yield b"data: " + json_dumps_bytes(usage_frame) + b"\n\n"
                        yield b"data: [DONE]\n\n"
                    finally:
                        await comp_resp.aclose()
                        now = time.perf_counter()
                        emit(
                            {
                                "event": "drafter_kv_shared",
                                "cache_mode": kv_plan["cache_mode"],
                                "ttft_ms": round((first_at - t_start) * 1000, 2) if first_at else None,
                                "total_ms": round((now - t_start) * 1000, 2),
                                "calls": emitted_calls,
                            }
                        )

                return StreamingResponse(
                    kv_chat_stream(),
                    status_code=200,
                    headers=comp_headers,
                    media_type="text/event-stream",
                )
            await comp_resp.aclose()

        if is_chat and req_id is not None and parsed_actor_body is not None:
            control_plane.register_actor_context(
                req_id, parsed_actor_body, wait_for_prefill=is_streaming_chat
            )
        upstream_req = client.build_request(
            request.method,
            f"{OPENAI_API_PREFIX}/{path}",
            params=request.query_params,
            headers=headers,
            content=forward_body,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
        resp_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() not in HOP_BY_HOP_RESPONSE_HEADERS
        }

        async def body_stream():
            first_chunk_at: float | None = None
            chunks = 0
            capture_tokens = is_streaming_chat and req_id is not None
            prefill_signaled = False
            buf = b""
            try:
                if not capture_tokens:
                    async for chunk in upstream_resp.aiter_raw():
                        if first_chunk_at is None:
                            first_chunk_at = time.perf_counter()
                        chunks += 1
                        yield chunk
                else:
                    assert req_id is not None
                    async for chunk in upstream_resp.aiter_raw():
                        if first_chunk_at is None:
                            first_chunk_at = time.perf_counter()
                        chunks += 1
                        buf += chunk
                        while True:
                            nl = buf.find(b"\n")
                            if nl < 0:
                                break
                            line = buf[: nl + 1]
                            buf = buf[nl + 1 :]
                            if line.startswith(b"data:"):
                                payload_bytes = line[5:].strip()
                                if payload_bytes and payload_bytes != b"[DONE]":
                                    try:
                                        obj = json_loads(payload_bytes)
                                        if isinstance(obj, dict):
                                            p_ids = obj.get("prompt_token_ids")
                                            p_text = obj.get("prompt_text")
                                            if p_ids:
                                                control_plane.register_actor_token_ids(
                                                    req_id,
                                                    p_ids,
                                                    prompt_text=p_text if isinstance(p_text, str) else None,
                                                )
                                                prefill_signaled = True
                                                if injected_return_token_ids:
                                                    obj.pop("prompt_token_ids", None)
                                                    obj.pop("prompt_text", None)
                                                    line = b"data: " + json_dumps_bytes(obj) + b"\n"
                                            choices = obj.get("choices")
                                            if choices and isinstance(choices[0], dict):
                                                tids = choices[0].get("token_ids")
                                                if tids:
                                                    control_plane.append_actor_generated_token_ids(req_id, tids)
                                            if not prefill_signaled:
                                                control_plane.mark_actor_prefill_ready(req_id)
                                                prefill_signaled = True
                                    except Exception:
                                        pass
                            yield line
                    if buf:
                        yield buf
            finally:
                if capture_tokens and req_id is not None:
                    control_plane.mark_actor_prefill_ready(req_id)
                await upstream_resp.aclose()
                if is_chat:
                    now = time.perf_counter()
                    emit(
                        {
                            "event": "actor_chat_done",
                            "request_id": req_id,
                            "status": upstream_resp.status_code,
                            "ttft_ms": round((first_chunk_at - t_start) * 1000, 2) if first_chunk_at else None,
                            "total_ms": round((now - t_start) * 1000, 2),
                            "chunks": chunks,
                        }
                    )

        return StreamingResponse(
            body_stream(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    proxy_openai.__annotations__["request"] = Request
    app.add_api_route(
        OPENAI_API_PREFIX + "/{path:path}",
        proxy_openai,
        methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    )

    return app


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for running the unified self-speculation gateway."""
    import uvicorn

    parser = argparse.ArgumentParser(
        description="Unified OpenAI-compatible KV-shared gateway and self-speculation sidecar."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--upstream-url", "--vllm-url", dest="upstream_url", default=DEFAULT_UPSTREAM_URL)
    parser.add_argument("--host", default=DEFAULT_GATEWAY_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    parser.add_argument("--max-draft-tokens", type=int, default=DEFAULT_MAX_DRAFT_TOKENS)
    parser.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    parser.add_argument("--max-self-drafts", type=int, default=None)
    parser.add_argument("--cache-policy", default="prefer")
    parser.add_argument("--prewarm-wait-s", type=float, default=DEFAULT_PREWARM_WAIT_S)
    parser.add_argument("--auth-token", default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--no-local-files-only", action="store_true")
    parser.add_argument("--no-kv-shared-drafter", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = GatewayConfig(
        model=args.model,
        upstream_url=args.upstream_url,
        max_context_tokens=args.max_context,
        max_draft_tokens=args.max_draft_tokens,
        max_candidates=args.max_candidates,
        max_self_drafts=args.max_self_drafts,
        cache_policy=args.cache_policy,
        prewarm_wait_s=args.prewarm_wait_s,
        auth_token=args.auth_token,
        local_files_only=not args.no_local_files_only,
        enable_kv_shared_drafter=not args.no_kv_shared_drafter,
    )
    sink = make_jsonl_event_sink(args.log) if args.log is not None else None
    app = create_gateway_app(config, on_event=sink)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


__all__ = [
    "DEFAULT_CONNECT_TIMEOUT_S",
    "DEFAULT_FEEDBACK_TIMEOUT_S",
    "DEFAULT_FORK_TIMEOUT_S",
    "DEFAULT_GATEWAY_HOST",
    "DEFAULT_GATEWAY_PORT",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MAX_CONNECTIONS",
    "DEFAULT_MAX_CONTEXT_TOKENS",
    "DEFAULT_MAX_DRAFT_TOKENS",
    "DEFAULT_MAX_KEEPALIVE_CONNECTIONS",
    "DEFAULT_MAX_PROMPT_LENGTH_CACHE",
    "DEFAULT_POOL_TIMEOUT_S",
    "DEFAULT_PREWARM_WAIT_S",
    "DEFAULT_READ_TIMEOUT_S",
    "DEFAULT_UPSTREAM_URL",
    "DEFAULT_WRITE_TIMEOUT_S",
    "EventSink",
    "GatewayConfig",
    "build_special_tag_encoder",
    "create_gateway_app",
    "decompress_gzip_body",
    "main",
    "make_jsonl_event_sink",
]


if __name__ == "__main__":
    main()
