"""Structured control-plane primitives shared by agent and engine adapters."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .continuations import ContinuationPlanner
from .decoding import ParserRegistry, default_parser_registry
from .drafts import (
    DraftBoundary,
    DraftBundle,
    DraftFeedback,
    DraftReceipt,
    DraftRequest,
    DraftTokenizer,
    DraftVerificationOutcome,
    ToolCallDraftBuilder,
    ToolCallFormatterRegistry,
    default_draft_boundary,
    default_tool_call_formatter_registry,
    format_tool_call_draft,
)
from .drafts.formatters import tool_call_syntax
from .engines import (
    ForkCachePolicy,
    InferenceEngine,
    fit_request_to_context,
    validate_fork_cache,
    validate_request,
    verify_fork_cache,
)
from .forks import PrefixForkBuilder, PromptRenderer, render_fork_base
from .models import InferenceRequest, StreamSnapshot, TokenLogprob, ToolCall, json_dumps_bytes, json_loads
from .protocols import (
    ProfileRegistry,
    ProfileResolution,
    ProfileResolutionError,
    default_profile_registry,
)


DEFAULT_FORK_MAX_TOKENS = 512
MAX_PREWARM_WAIT_SECONDS = 4.0
ACTOR_PROMPT_TAIL_TOKENS = 24
ACTOR_PROMPT_TAIL_CHARS = 192
MAX_TRAILING_TOKENS_AFTER_CALL = 3
CANDIDATE_ID_HASH_LENGTH = 16
MAX_CACHED_BOUNDARIES = 64
MAX_CACHED_TOKEN_SEQUENCES = 256
DEFAULT_MAX_GENERATED_TOKENS = 131072
FORK_SUPERSESSION_LAG_TOKENS = 8
MAX_CACHED_ACTOR_PROMPTS = 32
INCREMENTAL_TOKENIZE_BACKOFF_TOKENS = 32
INCREMENTAL_TOKENIZE_MIN_OVERLAP_CHARS = 16
MAX_PREFIX_RING_PER_KEY = 4


class ControlRequestClosedError(RuntimeError):
    """A late control update targeted a request that was already cleared."""


def _positive_integer(value: Any, *, field: str, fallback: int) -> int:
    if value is None:
        return fallback
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{field} must be an integer") from error
    if result <= 0:
        raise ValueError(f"{field} must be positive")
    return result


def _array(value: Any, *, field: str) -> tuple[Any, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return tuple(value)


def _locate_raw(generated: str, call: ToolCall, cursor: int) -> tuple[int, int] | None:
    if not call.raw:
        return None
    if (pos := generated.find(call.raw, cursor)) >= 0:
        return pos, pos + len(call.raw)
    if (name_in_raw := call.raw.find(call.name)) >= 0:
        tail = call.raw[name_in_raw:]
        if (tail_pos := generated.find(tail, cursor)) >= 0:
            return tail_pos, tail_pos + len(tail)
    return None


def _token_bounds(tokens: tuple[TokenLogprob, ...]) -> tuple[str, list[tuple[int, int]]]:
    bounds: list[tuple[int, int]] = []
    offset = 0
    for token in tokens:
        end = offset + len(token.token)
        bounds.append((offset, end))
        offset = end
    return "".join(token.token for token in tokens), bounds


def _tool_name_logprobs(tokens: tuple[TokenLogprob, ...], calls: tuple[ToolCall, ...]) -> dict[str, Any]:
    """Measure only generated tokens overlapping decoded tool names."""
    generated, bounds = _token_bounds(tokens)
    spans = [(l, r, t.logprob) for t, (l, r) in zip(tokens, bounds) if t.logprob is not None and math.isfinite(t.logprob)]
    selected: list[float] = []
    cursor = matched_calls = 0
    for call in calls:
        raw_span = _locate_raw(generated, call, cursor)
        if (start := generated.find(call.name, raw_span[0] if raw_span else cursor)) < 0:
            continue
        end = start + len(call.name)
        if values := [val for l, r, val in spans if l < end and r > start]:
            selected.extend(values)
            matched_calls += 1
        cursor = max(end, raw_span[1]) if raw_span else end
    if not selected:
        return {"token_count": 0, "matched_calls": 0}
    minimum = min(selected)
    return {"token_count": len(selected), "matched_calls": matched_calls, "minimum": minimum, "minimum_probability": math.exp(minimum)}


def _per_call_logprobs(
    tokens: tuple[TokenLogprob, ...], calls: tuple[ToolCall, ...]
) -> tuple[dict[str, Any], ...]:
    """Decompose generated token logprobs per decoded call for prefix-confidence gating."""
    generated, bounds = _token_bounds(tokens)
    per_call: list[dict[str, Any]] = []
    cursor = 0
    for index, call in enumerate(calls):
        raw_span = _locate_raw(generated, call, cursor)
        if raw_span is not None:
            span_start = raw_span[0] if call.raw and generated.startswith(call.raw, raw_span[0]) else cursor
            span_end = raw_span[1]
        elif (name_pos := generated.find(call.name, cursor)) >= 0:
            span_start = cursor if index == 0 else name_pos
            next_call = calls[index + 1] if index + 1 < len(calls) else None
            after = name_pos + len(call.name)
            next_start = generated.find(next_call.raw, after) if (next_call and next_call.raw) else -1
            if next_call is not None and next_start < 0:
                next_start = generated.find(next_call.name, after)
            span_end = next_start if next_start >= 0 else len(generated)
        else:
            span_start, span_end = cursor, len(generated) if index + 1 == len(calls) else cursor

        call_tokens = tuple(t for t, (l, r) in zip(tokens, bounds) if l < span_end and r > span_start)
        values = [t.logprob for t in call_tokens if t.logprob is not None and math.isfinite(t.logprob)]
        per_call.append(
            {
                "token_count": len(values), "mean": sum(values) / len(values),
                "minimum": min(values), "tool_name": _tool_name_logprobs(call_tokens, (call,)),
            }
            if values else {"token_count": 0}
        )
        cursor = max(cursor, span_end)
    return tuple(per_call)


def _action_identity(value: Any, *, candidate_id: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("candidate.action_identity must be an object")
    try:
        version = int(value.get("version", 1))
    except (TypeError, ValueError) as error:
        raise ValueError("candidate.action_identity.version must be an integer") from error
    predicted = str(value.get("predicted_action_id") or "").strip()
    execution = str(value.get("execution_action_id") or "").strip()
    projected = value.get("projected")
    if version != 1:
        raise ValueError("candidate.action_identity.version must be 1")
    if not predicted or not execution:
        raise ValueError("candidate.action_identity action IDs must not be empty")
    if predicted != candidate_id:
        raise ValueError("candidate.id must equal its predicted_action_id")
    if not isinstance(projected, bool) or projected != (predicted != execution):
        raise ValueError("candidate.action_identity projection flag is invalid or inconsistent")
    return {"version": version, "predicted_action_id": predicted, "execution_action_id": execution, "projected": projected}


@dataclass(slots=True)
class CandidateBundleBuilder:
    """Turn ranked concrete tool calls into target-tokenizer draft choices."""

    tokenizer: DraftTokenizer
    max_candidates: int = 64
    max_draft_tokens: int = 28
    default_format: str = "tagged_json"
    profile_registry: ProfileRegistry = field(default_factory=default_profile_registry)
    formatter_registry: ToolCallFormatterRegistry = field(
        default_factory=default_tool_call_formatter_registry
    )
    max_cached_drafts: int = 512
    _draft_cache: dict[
        tuple[object, ...],
        tuple[str, tuple[int, ...], DraftBoundary | None],
    ] = field(default_factory=dict, init=False, repr=False)
    _boundary_cache: dict[str, tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        if self.max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")
        if not self.default_format.strip():
            raise ValueError("default_format must not be empty")
        if self.max_cached_drafts < 0:
            raise ValueError("max_cached_drafts must be non-negative")

    async def build(self, payload: Mapping[str, Any]) -> DraftBundle:
        request_id = _payload_request_id(payload)
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("candidates must be a non-empty array")
        if len(raw_candidates) > self.max_candidates:
            raise ValueError(f"candidates exceeds the server limit of {self.max_candidates}")

        max_draft_tokens = min(
            _positive_integer(payload.get("max_draft_tokens"), field="max_draft_tokens", fallback=self.max_draft_tokens),
            self.max_draft_tokens,
        )
        model_payload = payload.get("model") or {}
        if not isinstance(model_payload, Mapping):
            raise ValueError("model must be an object")
        requested_profile, profile_was_supplied = _requested_profile(payload)
        resolution, format_name = _resolve_protocol(
            self.profile_registry, profile=requested_profile,
            model_name=str(model_payload.get("id") or "").strip() or None,
            format_name=payload.get("format"), chat_template=_chat_template(payload),
            default_format=self.default_format,
        )
        if not format_name:
            raise ValueError("format must not be empty")
        if resolution is not None and not resolution.profile.capabilities.d3:
            raise ValueError(f"tool-call profile {resolution.profile.profile_id!r} does not declare D3 support")

        boundary_val = payload.get("boundary")
        boundary_text = str(boundary_val) if boundary_val is not None else None
        if boundary_text == "":
            raise ValueError("boundary must not be empty")
        if boundary_text is not None and resolution is not None and profile_was_supplied and boundary_text != resolution.profile.boundary_text:
            raise ValueError(f"boundary must match the selected tool-call profile: expected {resolution.profile.boundary_text!r}")
        prompt_token_count = int(payload["prompt_token_count"]) if payload.get("prompt_token_count") is not None else None
        resolved_boundary = boundary_text if boundary_text is not None else (resolution.profile.boundary_text if resolution else None)
        builder = ToolCallDraftBuilder(
            formatter=self.formatter_registry.formatter(format_name) if resolution is not None else format_tool_call_draft,
            tokenizer=self.tokenizer,
            boundary_resolver=(
                (lambda _: DraftBoundary(text=resolved_boundary, token_ids=self._boundary_cache.get(resolved_boundary, ())))
                if resolved_boundary is not None else default_draft_boundary
            ),
            max_draft_tokens=max_draft_tokens,
        )
        profile_map = resolution.to_mapping() if resolution is not None else None
        drafts: list[DraftRequest] = []
        for index, raw in enumerate(raw_candidates):
            if not isinstance(raw, Mapping):
                raise ValueError("every candidate must be an object")
            raw_call = raw.get("tool_call")
            if not isinstance(raw_call, Mapping):
                raise ValueError("candidate.tool_call must be an object")
            name = str(raw_call.get("name") or "").strip()
            if not name:
                raise ValueError("candidate.tool_call.name must not be empty")
            candidate_id = str(raw.get("id") or index)
            action_identity = _action_identity(raw.get("action_identity"), candidate_id=candidate_id)
            score = raw.get("score") or {}
            if not isinstance(score, Mapping):
                raise ValueError("candidate.score must be an object")
            call = ToolCall(name=name, arguments=raw_call.get("arguments", {}), index=0, format=format_name)
            metadata: dict[str, Any] = {
                "candidate_id": candidate_id,
                "candidate_index": index,
                "sources": _array(raw.get("sources"), field="candidate.sources"),
                "provenance": _array(raw.get("provenance"), field="candidate.provenance"),
                "score": dict(score),
            }
            if profile_map is not None:
                metadata["profile"] = profile_map
            if action_identity is not None:
                metadata["action_identity"] = action_identity

            cache_key: tuple[object, ...] | None = None
            if self.max_cached_drafts > 0:
                try:
                    args_key = json_dumps_bytes(call.arguments, sort_keys=True)
                    cache_key = (format_name, resolved_boundary, max_draft_tokens, resolution is not None, name, args_key)
                except (TypeError, ValueError):
                    pass
            cached = self._draft_cache.get(cache_key) if cache_key is not None else None
            if cached is not None:
                text, token_ids, cached_boundary = cached
                draft = DraftRequest(
                    request_id=request_id, text=text, token_ids=token_ids, boundary=cached_boundary,
                    prompt_token_count=prompt_token_count, tool_calls=(call,), metadata=metadata,
                )
            else:
                draft = await builder.build_for_request(
                    (call,), request_id=request_id, prompt_token_count=prompt_token_count, metadata=metadata
                )
                if resolved_boundary is not None and draft.boundary and draft.boundary.token_ids and len(self._boundary_cache) < MAX_CACHED_BOUNDARIES:
                    self._boundary_cache[resolved_boundary] = draft.boundary.token_ids
                if cache_key is not None:
                    self._draft_cache.pop(cache_key, None)
                    self._draft_cache[cache_key] = (draft.text, draft.token_ids, draft.boundary)
                    while len(self._draft_cache) > self.max_cached_drafts:
                        del self._draft_cache[next(iter(self._draft_cache))]
            drafts.append(draft)
        return DraftBundle(
            request_id=request_id, drafts=tuple(drafts),
            metadata={"version": payload.get("version", 1), "model": dict(model_payload), **({"profile": profile_map} if profile_map else {})},
        )


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, Mapping):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            return next((t for c in choices if (t := _schema_type(c)) and t != "null"), None)
    if "properties" in schema:
        return "object"
    return "array" if "items" in schema else None


def _coerce_xml_value(raw: Any, schema: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    kind = _schema_type(schema)
    if kind is None or kind == "string":
        return raw
    try:
        value = json_loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return int(value) if isinstance(value, float) and value.is_integer() else raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    expected = {"boolean": bool, "object": dict, "array": list}.get(kind)
    if expected is not None:
        return value if isinstance(value, expected) else raw
    return None if kind == "null" and value is None else raw


def _coerce_tool_call_arguments(
    calls: list[ToolCall],
    tools: tuple[Mapping[str, Any], ...],
    *,
    format_name: str,
) -> tuple[ToolCall, ...]:
    schemas: dict[str, Mapping[str, Any]] = {}
    if format_name in ("qwen_xml", "qwen4_xml") and tools:
        for tool in tools:
            if not isinstance(tool, Mapping):
                continue
            fn = tool.get("function") if tool.get("type") == "function" else tool
            if not isinstance(fn, Mapping):
                continue
            name = str(fn.get("name") or "").strip()
            props = fn.get("parameters", {}).get("properties") if isinstance(fn.get("parameters"), Mapping) else None
            if name and isinstance(props, Mapping):
                schemas[name] = props
    return tuple(
        ToolCall(
            name=call.name,
            arguments=(
                {k: _coerce_xml_value(v, props.get(k)) for k, v in call.arguments.items()}
                if (props := schemas.get(call.name)) and isinstance(call.arguments, Mapping)
                else call.arguments
            ),
            call_id=call.call_id,
            index=call.index,
            format=format_name,
            raw=call.raw,
        )
        for call in calls
    )


@dataclass(slots=True)
class _ActorCacheEntry:
    request: InferenceRequest | None = None
    prompt_ids: list[int] | None = None
    prompt_text: str | None = None
    generated_ids: list[int] = field(default_factory=list)
    prefill_ready: bool = False
    prewarm_event: asyncio.Event | None = None
    rendered_bases: dict[str, tuple[InferenceRequest, Any, str]] = field(default_factory=dict)


@dataclass(slots=True)
class SnapshotForkRunner:
    """Run one D1 fork from an externally captured Actor stream snapshot."""

    engine: InferenceEngine
    tokenizer: DraftTokenizer
    prompt_renderer: PromptRenderer | None = None
    default_format: str = "tagged_json"
    max_draft_tokens: int = 28
    cache_policy: ForkCachePolicy = "required"
    continuation_planner: ContinuationPlanner = field(default_factory=ContinuationPlanner)
    profile_registry: ProfileRegistry = field(default_factory=default_profile_registry)
    parser_registry: ParserRegistry = field(default_factory=default_parser_registry)
    formatter_registry: ToolCallFormatterRegistry = field(
        default_factory=default_tool_call_formatter_registry
    )
    prompt_renderers: Mapping[str, PromptRenderer] = field(default_factory=dict)
    prompt_token_id_renderer: Any = None
    token_decoder: Any = None
    max_cached_bases: int = 256
    prewarm_wait_s: float = 0.0
    _actors: dict[str, _ActorCacheEntry] = field(default_factory=dict, init=False, repr=False)
    _token_seq_cache: dict[str, tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")
        if self.max_cached_bases < 0:
            raise ValueError("max_cached_bases must be non-negative")
        if self.prewarm_wait_s < 0:
            raise ValueError("prewarm_wait_s must be non-negative")
        validate_fork_cache(self.engine, self.cache_policy)

    def _touch_actor(self, request_id: str) -> _ActorCacheEntry:
        entry = self._actors.pop(request_id, None) or _ActorCacheEntry()
        self._actors[request_id] = entry
        while len(self._actors) > self.max_cached_bases:
            oldest = self._actors.pop(next(iter(self._actors)))
            if oldest.prewarm_event is not None:
                oldest.prewarm_event.set()
        return entry

    def _wake_prewarm(self, entry: _ActorCacheEntry) -> None:
        entry.prefill_ready = True
        if entry.prewarm_event is not None:
            entry.prewarm_event.set()
            entry.prewarm_event = None

    def register_actor_context(
        self, request_id: str, provider_payload: Mapping[str, Any], *, wait_for_prefill: bool = False
    ) -> bool:
        normalized = str(request_id or "").strip()
        if self.max_cached_bases <= 0 or not normalized or not isinstance(provider_payload, Mapping):
            return False
        entry = self._touch_actor(normalized)
        entry.request = _actor_request(normalized, {}, {"provider_payload": provider_payload})
        if not wait_for_prefill or entry.prompt_ids is not None:
            self._wake_prewarm(entry)
        return True

    def register_actor_token_ids(
        self, request_id: str, prompt_token_ids: Sequence[int], *, prompt_text: str | None = None
    ) -> bool:
        normalized = str(request_id or "").strip()
        if self.max_cached_bases <= 0 or not normalized or not prompt_token_ids:
            return False
        entry = self._touch_actor(normalized)
        entry.prompt_ids = [int(token) for token in prompt_token_ids]
        if prompt_text is not None:
            entry.prompt_text = str(prompt_text)
        self._wake_prewarm(entry)
        return True

    def append_actor_generated_token_ids(self, request_id: str, token_ids: Sequence[int]) -> bool:
        normalized = str(request_id or "").strip()
        if self.max_cached_bases <= 0 or not normalized or not token_ids:
            return False
        entry = self._actors.get(normalized)
        if entry is None or (entry.prompt_ids is None and entry.request is None):
            return False
        cap = self.engine.capabilities.max_context_tokens or DEFAULT_MAX_GENERATED_TOKENS
        if len(entry.generated_ids) < cap:
            entry.generated_ids.extend(int(t) for t in token_ids[: cap - len(entry.generated_ids)])
        self._wake_prewarm(entry)
        return True

    def mark_actor_prefill_ready(self, request_id: str) -> None:
        if self.max_cached_bases > 0 and (normalized := str(request_id or "").strip()):
            if (entry := self._actors.get(normalized)) is not None:
                self._wake_prewarm(entry)

    def evict_cached_base(self, request_id: str) -> None:
        entry = self._actors.pop(request_id, None)
        if entry is not None and entry.prewarm_event is not None:
            entry.prewarm_event.set()
            entry.prewarm_event = None

    async def _wait_for_prewarmed_context(self, request_id: str, timeout_s: float) -> None:
        if timeout_s <= 0 or self.max_cached_bases <= 0:
            return
        entry = self._actors.get(request_id)
        if entry is not None and entry.request is not None and entry.prefill_ready:
            return
        entry = entry or self._touch_actor(request_id)
        event = entry.prewarm_event or asyncio.Event()
        entry.prewarm_event = event
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            pass
        finally:
            if entry.prewarm_event is event and not event.is_set():
                entry.prewarm_event = None

    async def _cached_tokenize(self, text: str) -> tuple[int, ...]:
        if not text:
            return ()
        if (cached := self._token_seq_cache.get(text)) is not None:
            return cached
        encoded = self.tokenizer(text)
        if inspect.isawaitable(encoded):
            encoded = await encoded
        result = tuple(int(item) for item in encoded)
        if len(self._token_seq_cache) < MAX_CACHED_TOKEN_SEQUENCES:
            self._token_seq_cache[text] = result
        return result

    def _resolve_actor_request(self, request_id: str, payload: Mapping[str, Any], context: Mapping[str, Any]) -> InferenceRequest:
        entry = self._actors.get(request_id)
        if not context and entry is not None and entry.request is not None:
            return entry.request
        actor_request = _actor_request(request_id, payload, context)
        if self.max_cached_bases > 0:
            entry = self._touch_actor(request_id)
            entry.request = actor_request
            entry.prefill_ready = True
        return actor_request

    async def _render_base_cached(
        self, actor_request: InferenceRequest, *, renderer: PromptRenderer | None, renderer_key: str
    ) -> str:
        if actor_request.prompt is not None or self.max_cached_bases == 0:
            return await render_fork_base(actor_request, prompt_renderer=renderer)
        entry = self._actors.get(actor_request.request_id)
        if entry is not None and entry.prompt_text is not None:
            return entry.prompt_text
        cached = entry.rendered_bases.get(renderer_key) if entry is not None else None
        signature = (actor_request.model, actor_request.messages, actor_request.tools)
        if cached is not None and (cached[0] is actor_request or cached[1] == signature):
            return cached[2]
        base_prompt = await render_fork_base(actor_request, prompt_renderer=renderer)
        self._touch_actor(actor_request.request_id).rendered_bases[renderer_key] = (actor_request, signature, base_prompt)
        return base_prompt

    async def run(
        self,
        payload: Mapping[str, Any],
        *,
        on_tool_call: Callable[[ToolCall], None] | None = None,
    ) -> DraftRequest:
        fork_started_at = time.perf_counter()
        request_id = _payload_request_id(payload)
        context = payload.get("context") or {}
        snapshot_payload = payload.get("snapshot")
        options = payload.get("options") or {}
        if not isinstance(context, Mapping):
            raise ValueError("context must be an object")
        if not isinstance(snapshot_payload, Mapping):
            raise ValueError("snapshot must be an object")
        if not isinstance(options, Mapping):
            raise ValueError("options must be an object")

        prefill_wait_ms = 0.0
        entry = self._actors.get(request_id)
        if not context and (entry is None or entry.request is None or not entry.prefill_ready):
            wait_s = self.prewarm_wait_s
            raw_wait_ms = options.get("prewarm_wait_ms")
            if isinstance(raw_wait_ms, (int, float)) and not isinstance(raw_wait_ms, bool) and raw_wait_ms > 0:
                wait_s = max(wait_s, min(MAX_PREWARM_WAIT_SECONDS, float(raw_wait_ms) / 1000.0))
            if wait_s > 0:
                wait_t0 = time.perf_counter()
                await self._wait_for_prewarmed_context(request_id, wait_s)
                prefill_wait_ms = (time.perf_counter() - wait_t0) * 1000

        build_started_at = time.perf_counter()
        actor_request = self._resolve_actor_request(request_id, payload, context)
        snapshot = StreamSnapshot(
            generated_text=str(snapshot_payload.get("generated_text") or ""),
            content=str(snapshot_payload.get("content") or ""),
            reasoning=str(snapshot_payload.get("reasoning") or ""),
            chunk_count=int(snapshot_payload.get("chunk_count") or 0),
            output_chunk_count=int(snapshot_payload.get("output_chunk_count") or 0),
            token_count=int(snapshot_payload.get("token_count") or 0),
        )
        probe_attempt = _positive_integer(snapshot_payload.get("attempt"), field="snapshot.attempt", fallback=1)
        requested_profile, _ = _requested_profile(options)
        resolution, format_name = _resolve_protocol(
            self.profile_registry, profile=requested_profile, model_name=actor_request.model,
            format_name=options.get("draft_format"), chat_template=_chat_template(payload),
            default_format=self.default_format,
        )
        if not format_name:
            raise ValueError("draft_format must not be empty")
        if resolution is not None and not (resolution.profile.capabilities.d1 and resolution.profile.capabilities.d3):
            raise ValueError(f"tool-call profile {resolution.profile.profile_id!r} does not support the D1-to-D3 fork path")
        forced_prefix_val = options.get("forced_prefix")
        forced_prefix = str(forced_prefix_val) if forced_prefix_val is not None else None
        max_tokens = _positive_integer(options.get("max_tokens"), field="max_tokens", fallback=DEFAULT_FORK_MAX_TOKENS)
        temperature = float(options.get("temperature", 0.0))
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        require_logprobs = bool(options.get("require_logprobs", False))
        if require_logprobs and not self.engine.capabilities.logprobs:
            raise ValueError(f"engine {self.engine.name!r} does not expose token logprobs")

        profile_renderer = self.prompt_renderers.get(resolution.profile.prompt_renderer) if resolution is not None else None
        if (
            actor_request.prompt is None
            and resolution is not None
            and resolution.profile.prompt_renderer not in {"configured_tools", "native_tools"}
            and profile_renderer is None
        ):
            raise ValueError(f"tool-call profile {resolution.profile.profile_id!r} requires prompt renderer {resolution.profile.prompt_renderer!r}")

        entry = self._actors.get(request_id)
        actor_prompt_ids = entry.prompt_ids if (entry is not None and actor_request.prompt is None) else None
        if actor_prompt_ids is not None and entry is not None and self.token_decoder is not None:
            if entry.prompt_text is not None:
                base_prompt = entry.prompt_text
            else:
                decoded_tail = self.token_decoder(actor_prompt_ids[-ACTOR_PROMPT_TAIL_TOKENS:])
                if inspect.isawaitable(decoded_tail):
                    decoded_tail = await decoded_tail
                base_prompt = entry.prompt_text = str(decoded_tail or "")
        else:
            renderer_key = resolution.profile.prompt_renderer if (resolution is not None and profile_renderer is not None) else "__default__"
            base_prompt = await self._render_base_cached(
                actor_request, renderer=profile_renderer or self.prompt_renderer, renderer_key=renderer_key
            )

        continuation = self.continuation_planner.plan(
            base_prompt, snapshot, tool_format=format_name, forced_prefix=forced_prefix,
            profile=resolution.profile if resolution is not None else None,
        )
        raw_stop = options.get("stop")
        stop_sequences = tuple(str(item) for item in raw_stop if str(item)) if isinstance(raw_stop, (list, tuple)) else ()
        raw_max_calls = options.get("max_calls")
        max_calls = _positive_integer(raw_max_calls, field="max_calls", fallback=0) if raw_max_calls is not None else None
        extra: dict[str, Any] = {"logprobs": True, "top_logprobs": 1} if require_logprobs else {}
        close_text = resolution.profile.close_text if resolution is not None else tool_call_syntax(continuation.tool_format).close
        if (close_text or continuation.boundary) and self.engine.capabilities.stop_str_in_output:
            extra.setdefault("skip_special_tokens", False)
        if max_calls == 1 and not stop_sequences and close_text and self.engine.capabilities.stop_str_in_output:
            stop_sequences = (close_text,)
            extra.setdefault("include_stop_str_in_output", True)

        effective_max_draft_tokens = min(
            _positive_integer(options.get("max_draft_tokens"), field="max_draft_tokens", fallback=self.max_draft_tokens),
            self.max_draft_tokens,
        )
        used_exact_token_ids = False
        close_ids: tuple[int, ...] = ()
        boundary_ids: tuple[int, ...] = ()
        call_close_ids: tuple[int, ...] = ()
        fork_tc_ids: list[int] = []
        track_tc_prefix = False
        actor_close_pos = -1
        actor_boundary_pos = -1
        snapshot_gen_len = 0
        last_checked_gen_len = 0
        if actor_prompt_ids is not None and entry is not None:
            gen_ids = list(entry.generated_ids)
            snapshot_gen_len = len(gen_ids)
            last_checked_gen_len = snapshot_gen_len
            if continuation.reasoning_format is not None:
                envelope = next(
                    (e for e in self.continuation_planner.envelopes if e.name == continuation.reasoning_format),
                    None,
                )
                if envelope is not None:
                    close_ids = await self._cached_tokenize(envelope.close)
            boundary_ids = await self._cached_tokenize(continuation.boundary)
            call_close_ids = await self._cached_tokenize(close_text) if close_text else ()
            actor_close_pos, actor_boundary_pos = _boundary_status(gen_ids, close_ids, boundary_ids)
            if actor_boundary_pos >= 0:
                raise ControlRequestClosedError("self-speculation fork superseded by actor tool call")
            suffix_text = continuation.decoder_prefix if actor_close_pos >= 0 else continuation.forced_suffix
            suffix_ids = await self._cached_tokenize(suffix_text)
            if boundary_ids:
                b_idx = _find_subsequence(suffix_ids, boundary_ids)
                if b_idx >= 0:
                    fork_tc_ids = list(suffix_ids[b_idx + len(boundary_ids) :])
                    track_tc_prefix = True
            extra["prompt_token_ids"] = [*actor_prompt_ids, *gen_ids, *suffix_ids]
            used_exact_token_ids = True
        elif self.prompt_token_id_renderer is not None:
            rendered_ids = self.prompt_token_id_renderer(
                actor_request, continuation.observed_text, continuation.forced_suffix
            )
            if asyncio.iscoroutine(rendered_ids):
                rendered_ids = await rendered_ids
            if rendered_ids is not None:
                extra["prompt_token_ids"] = (
                    rendered_ids if isinstance(rendered_ids, list) else [int(t) for t in rendered_ids]
                )

        fork_request = await PrefixForkBuilder(
            forced_prefix=continuation.forced_suffix,
            base_prompt=base_prompt,
            max_tokens=min(max_tokens, effective_max_draft_tokens),
            temperature=temperature,
            stop=stop_sequences,
            extra=extra,
        ).build(actor_request, replace(snapshot, generated_text=continuation.observed_text))
        fork_request, context_budget = await fit_request_to_context(self.engine, fork_request)
        validate_request(self.engine, fork_request)
        fork_built_at = time.perf_counter()

        decoder_name = str(options.get("decoder") or "auto").strip()
        if decoder_name == "auto" and resolution is not None:
            decoder_name = resolution.profile.parser
        decoder = self.parser_registry.decoder(decoder_name, initial_text=continuation.decoder_prefix)
        inner_prefix = (
            continuation.decoder_prefix[len(continuation.boundary) :].lstrip()
            if continuation.boundary and continuation.decoder_prefix.startswith(continuation.boundary)
            else ""
        )

        iterator = self.engine.stream(fork_request).__aiter__()
        decoded: list[ToolCall] = []
        first_chunk_ms: float | None = None
        output_chunks = 0
        decoded_tokens = 0
        logprob_tokens: list[TokenLogprob] = []
        decoded_logprob_count = 0
        trailing_after_call = ""
        trailing_tokens = 0
        stopped_early = False
        stream_finished = False
        cache_read_tokens = 0
        reported_prompt_tokens: int | None = None
        try:
            async for chunk in iterator:
                if track_tc_prefix and chunk.token_ids:
                    fork_tc_ids.extend(chunk.token_ids)
                if used_exact_token_ids:
                    live_entry = self._actors.get(request_id)
                    if live_entry is None:
                        if decoded:
                            stopped_early = True
                            break
                        raise ControlRequestClosedError(f"self-speculation request {request_id!r} closed")
                    live_gen_ids = live_entry.generated_ids
                    if boundary_ids and len(live_gen_ids) > last_checked_gen_len:
                        prev_len = last_checked_gen_len
                        last_checked_gen_len = len(live_gen_ids)
                        if actor_boundary_pos < 0:
                            actor_close_pos, actor_boundary_pos = _boundary_status(
                                live_gen_ids, close_ids, boundary_ids,
                                close_pos=actor_close_pos, start_from=prev_len,
                            )
                        if actor_boundary_pos >= 0:
                            if not track_tc_prefix:
                                superseded = True
                            else:
                                actor_tc_tail = live_gen_ids[actor_boundary_pos + len(boundary_ids) :]
                                common = min(len(actor_tc_tail), len(fork_tc_ids))
                                superseded = (
                                    (bool(call_close_ids) and _find_subsequence(actor_tc_tail, call_close_ids) >= 0)
                                    or (common > 0 and fork_tc_ids[:common] != actor_tc_tail[:common])
                                    or (len(actor_tc_tail) > len(fork_tc_ids) + FORK_SUPERSESSION_LAG_TOKENS)
                                )
                            if superseded:
                                if decoded:
                                    stopped_early = True
                                    break
                                raise ControlRequestClosedError("self-speculation fork superseded by actor tool call")
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - fork_built_at) * 1000
                output_chunks += int(chunk.has_output)
                chunk_tokens = max(len(chunk.token_ids), len(chunk.logprobs), int(chunk.has_output))
                decoded_tokens += chunk_tokens
                logprob_tokens.extend(chunk.logprobs)
                if chunk.finish_reason is not None:
                    stream_finished = True
                cache_read_tokens = max(cache_read_tokens, int(chunk.usage.get("cache_read_tokens", 0)))
                if chunk.usage.get("prompt_tokens") is not None:
                    reported_prompt_tokens = int(chunk.usage["prompt_tokens"])
                newly_decoded = decoder.feed(chunk)
                if newly_decoded:
                    decoded.extend(newly_decoded)
                    if on_tool_call is not None:
                        for coerced in _coerce_tool_call_arguments(
                            newly_decoded, actor_request.tools, format_name=format_name
                        ):
                            on_tool_call(coerced)
                    decoded_logprob_count = len(logprob_tokens)
                    last_raw = newly_decoded[-1].raw or ""
                    buf = getattr(decoder, "buffer", "")
                    end_pos = buf.rfind(last_raw) if (last_raw and buf) else -1
                    trailing_after_call = buf[end_pos + len(last_raw) :] if end_pos >= 0 else ""
                    trailing_tokens = 0
                elif decoded:
                    trailing_after_call += chunk.text
                    trailing_tokens += max(1, chunk_tokens)
                if decoded and not stream_finished and (self.cache_policy != "required" or cache_read_tokens > 0):
                    reached_max = (
                        max_calls is not None
                        and len(decoded) >= max_calls
                        and (
                            not close_text
                            or close_text in chunk.text
                            or close_text in trailing_after_call
                            or trailing_tokens >= MAX_TRAILING_TOKENS_AFTER_CALL
                        )
                    )
                    actor_advanced = (
                        used_exact_token_ids
                        and (last_checked_gen_len - snapshot_gen_len) >= FORK_SUPERSESSION_LAG_TOKENS
                    )
                    if (
                        reached_max
                        or actor_advanced
                        or decoded_tokens >= effective_max_draft_tokens
                        or _trailing_exited_tool_calls(
                            trailing_after_call, continuation.boundary, close_text, inner_prefix
                        )
                    ):
                        stopped_early = True
                        break
            if not stopped_early:
                tail_decoded = decoder.finish()
                if tail_decoded:
                    decoded.extend(tail_decoded)
                    if on_tool_call is not None:
                        for coerced in _coerce_tool_call_arguments(
                            tail_decoded, actor_request.tools, format_name=format_name
                        ):
                            on_tool_call(coerced)
                    decoded_logprob_count = len(logprob_tokens)
        finally:
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()

        if stopped_early and decoded_logprob_count > 0:
            logprob_tokens = logprob_tokens[:decoded_logprob_count]
        if not decoded:
            raise ValueError("self-speculation fork produced no complete tool call")
        cache_evidence = verify_fork_cache(
            self.engine, self.cache_policy, reused_tokens=cache_read_tokens,
            prompt_tokens=context_budget.prompt_tokens if context_budget is not None else reported_prompt_tokens,
        )
        boundary_text = str(options.get("draft_boundary") or continuation.boundary)
        if boundary_text != continuation.boundary:
            raise ValueError(f"draft_boundary must match the selected tool-call format: expected {continuation.boundary!r}")
        calls = _coerce_tool_call_arguments(decoded, actor_request.tools, format_name=format_name)
        draft_boundary_ids = boundary_ids if boundary_ids else await self._cached_tokenize(boundary_text)
        draft_builder = ToolCallDraftBuilder(
            formatter=self.formatter_registry.formatter(format_name) if resolution is not None else format_tool_call_draft,
            tokenizer=self._cached_tokenize,
            boundary_resolver=lambda _: DraftBoundary(text=boundary_text, token_ids=draft_boundary_ids),
            max_draft_tokens=effective_max_draft_tokens,
        )
        try:
            raw_sig = json_dumps_bytes([(call.name, call.arguments) for call in calls], sort_keys=True)
        except (TypeError, ValueError):
            raw_sig = json.dumps(
                [(call.name, call.arguments) for call in calls],
                ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=repr,
            ).encode("utf-8")
        candidate_id = "self:" + hashlib.sha256(raw_sig).hexdigest()[:CANDIDATE_ID_HASH_LENGTH]
        fork_completed_at = time.perf_counter()
        logprob_values = [t.logprob for t in logprob_tokens if t.logprob is not None and math.isfinite(t.logprob)]
        logprob_tuple = tuple(logprob_tokens)
        logprob_obs: dict[str, Any] = (
            {
                "token_count": len(logprob_values),
                "mean": sum(logprob_values) / len(logprob_values),
                "minimum": min(logprob_values),
                "tool_name": _tool_name_logprobs(logprob_tuple, calls),
                **({"per_call": _per_call_logprobs(logprob_tuple, calls)} if len(calls) > 1 else {}),
            }
            if logprob_values
            else {"token_count": 0}
        )
        profile_map = resolution.to_mapping() if resolution is not None else None
        fork_meta: dict[str, Any] = {
            "prefill_wait_ms": prefill_wait_ms,
            "build_ms": (fork_built_at - build_started_at) * 1000,
            "decode_ms": (fork_completed_at - fork_built_at) * 1000,
            "total_ms": (fork_completed_at - fork_started_at) * 1000,
            "first_chunk_ms": first_chunk_ms,
            "output_chunks": output_chunks,
            "decoded_tokens": decoded_tokens,
            "exact_token_ids": used_exact_token_ids,
            "logprobs": logprob_obs,
            "cache": cache_evidence.to_mapping(),
            "probe": {
                "attempt": probe_attempt,
                "snapshot_tokens": snapshot.token_count,
                "snapshot_output_chunks": snapshot.output_chunk_count,
            },
            "continuation": {
                "tool_format": continuation.tool_format,
                "tool_prefix": continuation.decoder_prefix,
                "reasoning_format": continuation.reasoning_format,
                "reconstructed_transition": continuation.reconstructed_transition,
            },
        }
        if profile_map is not None:
            fork_meta["profile"] = profile_map
        if context_budget is not None:
            fork_meta["context_budget"] = {
                "prompt_tokens": context_budget.prompt_tokens,
                "max_context_tokens": context_budget.max_context_tokens,
                "max_output_tokens": context_budget.max_output_tokens,
            }
        return await draft_builder.build_for_request(
            calls,
            request_id=request_id,
            metadata={
                "candidate_id": candidate_id,
                "candidate_index": "self",
                "sources": ("self-speculation",),
                "fork_request_id": fork_request.request_id,
                **({"profile": profile_map} if profile_map is not None else {}),
                "fork": fork_meta,
            },
        )


def _find_subsequence(haystack: Sequence[int], needle: Sequence[int], start: int = 0) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    first, width, limit = needle[0], len(needle), len(haystack) - len(needle) + 1
    needle_list = list(needle)
    hay_list = haystack if isinstance(haystack, list) else list(haystack)
    idx = max(0, start)
    while idx < limit:
        try:
            pos = hay_list.index(first, idx, limit)
        except ValueError:
            return -1
        if hay_list[pos : pos + width] == needle_list:
            return pos
        idx = pos + 1
    return -1


def _boundary_status(
    gen_ids: Sequence[int],
    close_ids: Sequence[int],
    boundary_ids: Sequence[int],
    *,
    close_pos: int = -1,
    start_from: int = 0,
) -> tuple[int, int]:
    if close_ids and close_pos < 0:
        close_pos = _find_subsequence(gen_ids, close_ids, start=max(0, start_from - len(close_ids) + 1))
    if not boundary_ids or (close_ids and close_pos < 0):
        return close_pos, -1
    after_close = close_pos + len(close_ids) if close_pos >= 0 else 0
    scan_start = max(after_close, start_from - len(boundary_ids) + 1) if start_from > 0 else after_close
    return close_pos, _find_subsequence(gen_ids, boundary_ids, start=scan_start)


def _trailing_exited_tool_calls(
    trailing: str,
    boundary: str,
    close_text: str | None = None,
    inner_prefix: str | None = None,
) -> bool:
    """True when text after a completed call leaves a tagged tool-call envelope."""
    if not trailing or not (boundary.startswith("<") and ">" in boundary):
        return False
    rest = trailing.lstrip()
    if not rest:
        return False
    closing = close_text or ("</tool_call>" if boundary == "<tool_call>" else "")
    closed = False
    if closing:
        if rest.startswith(closing):
            closed = True
            rest = rest[len(closing) :].lstrip()
            if not rest:
                return False
        elif closing.startswith(rest):
            return False
    if not closed and inner_prefix and (rest.startswith(inner_prefix) or inner_prefix.startswith(rest)):
        return False
    return not (rest.startswith(boundary) or boundary.startswith(rest))


def _resolve_protocol(
    registry: ProfileRegistry,
    *,
    profile: Any,
    model_name: str | None,
    format_name: Any,
    chat_template: str | None,
    default_format: str,
) -> tuple[ProfileResolution | None, str]:
    profile_was_supplied = profile is not None
    requested_profile = str(profile or "auto").strip().lower()
    raw_format = str(format_name).strip().lower() if format_name is not None else None
    if format_name is not None and not raw_format:
        raise ValueError("tool-call format must not be empty")
    requested_format = None if raw_format == "auto" else raw_format
    try:
        resolution = registry.resolve(
            requested_profile,
            model_name=model_name,
            format_name=requested_format,
            chat_template=chat_template,
        )
        return resolution, resolution.profile.formatter
    except ProfileResolutionError:
        if requested_profile != "auto":
            raise
        if profile_was_supplied:
            raise ProfileResolutionError(
                "tool-call profile 'auto' could not be inferred from model or "
                "chat-template metadata; set actor_profile explicitly"
            )
        if requested_format:
            return None, requested_format
    fallback = default_format.strip().lower()
    try:
        resolution = registry.resolve(format_name=fallback)
        return resolution, resolution.profile.formatter
    except ProfileResolutionError:
        return None, fallback


def _requested_profile(payload: Mapping[str, Any]) -> tuple[str | None, bool]:
    for field_name in ("actor_profile", "profile"):
        if field_name in payload:
            value = payload[field_name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            return value, True
    return None, False


def _chat_template(payload: Mapping[str, Any]) -> str | None:
    for container in (
        payload.get("model"),
        (payload.get("context") or {}).get("provider_payload")
        if isinstance(payload.get("context"), Mapping)
        else None,
    ):
        if isinstance(container, Mapping):
            value = container.get("chat_template")
            if value is not None and str(value).strip():
                return str(value)
    return None


@dataclass(slots=True)
class _ControlState:
    external: DraftBundle | None = None
    self_draft: DraftRequest | None = None
    prior_self_drafts: list[DraftRequest] = field(default_factory=list)
    closed: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active_forks: set[asyncio.Task[DraftRequest]] = field(default_factory=set)
    superseded_forks: set[asyncio.Task[DraftRequest]] = field(default_factory=set)
    pending_feedback_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    last_submitted_key: tuple[Any, ...] | None = None
    last_submitted_receipt: DraftReceipt | None = None
    latest_fork_attempt: int = 0


def _bundle_registration_key(bundle: DraftBundle) -> tuple[Any, ...]:
    return tuple(
        (
            draft.boundary.token_ids,
            draft.boundary.text,
            draft.token_ids,
            draft.prompt_token_count,
            draft.metadata.get("candidate_id"),
            tuple(draft.metadata.get("sources") or ()),
        )
        for draft in bundle.drafts
    )


class SelfSpeculationControlPlane:
    """Merge external actions and a D1 self-fork into one D3 draft bundle."""

    def __init__(
        self,
        feedback: DraftFeedback,
        candidate_builder: CandidateBundleBuilder,
        *,
        fork_runner: SnapshotForkRunner | None = None,
        max_closed_requests: int = 4096,
        max_self_drafts: int = 2,
    ) -> None:
        if max_closed_requests <= 0:
            raise ValueError("max_closed_requests must be positive")
        if max_self_drafts <= 0:
            raise ValueError("max_self_drafts must be positive")
        self.feedback = feedback
        self.candidate_builder = candidate_builder
        self.fork_runner = fork_runner
        self._states: dict[str, _ControlState] = {}
        self._states_lock = asyncio.Lock()
        self._closed_requests: dict[str, None] = {}
        self._max_closed_requests = max_closed_requests
        self._max_self_drafts = max_self_drafts
        self._actor_thinking_kwargs: dict[str, dict[str, Any]] = {}
        self._actor_req_prefix_sig: dict[str, tuple[str, bytes]] = {}
        self._actor_sig_prefill: dict[tuple[str, bytes], asyncio.Event] = {}
        self._warmed_prefix_sigs: dict[tuple[str, bytes], None] = {}
        self._actor_prompt_id_cache: dict[tuple[str, bytes], tuple[list[int], str]] = {}
        self._drafter_prefix_id_cache: dict[tuple[str, bytes, bytes], tuple[list[int], str]] = {}
        self._drafter_text_prefix_ring: dict[tuple[str, bytes], list[tuple[str, list[int]]]] = {}
        self._drafter_render_lock = threading.Lock()

    def _open_id(self, request_id: str) -> str | None:
        normalized = str(request_id or "").strip()
        if self.fork_runner is None or not normalized or normalized in self._closed_requests:
            return None
        return normalized

    def register_actor_context(
        self, request_id: str, provider_payload: Mapping[str, Any], *, wait_for_prefill: bool = False
    ) -> bool:
        n = self._open_id(request_id)
        if not n:
            return False
        ok = bool(self.fork_runner.register_actor_context(n, provider_payload, wait_for_prefill=wait_for_prefill))
        if ok and isinstance(provider_payload, Mapping) and _is_thinking_enabled(provider_payload):
            model = str(provider_payload.get("model") or "").strip()
            if model:
                self._actor_thinking_kwargs[model] = _extract_template_kwargs(provider_payload)
                if (sig := _chat_prefix_signature(provider_payload)) is not None:
                    self._actor_req_prefix_sig[n] = sig
                    if wait_for_prefill and sig not in self._actor_prompt_id_cache:
                        self._actor_sig_prefill.setdefault(sig, asyncio.Event())
                    while len(self._actor_req_prefix_sig) > MAX_CACHED_ACTOR_PROMPTS * 4:
                        evicted_sig = self._actor_req_prefix_sig.pop(next(iter(self._actor_req_prefix_sig)))
                        if (ev := self._actor_sig_prefill.pop(evicted_sig, None)) is not None:
                            ev.set()
        return ok

    def register_actor_token_ids(
        self, request_id: str, prompt_token_ids: Sequence[int], *, prompt_text: str | None = None
    ) -> bool:
        n = self._open_id(request_id)
        if not n:
            return False
        ok = bool(self.fork_runner.register_actor_token_ids(n, prompt_token_ids, prompt_text=prompt_text))
        if ok and (sig := self._actor_req_prefix_sig.get(n)) is not None:
            ids = [int(t) for t in prompt_token_ids]
            text = str(prompt_text or "")
            self._actor_prompt_id_cache.pop(sig, None)
            self._actor_prompt_id_cache[sig] = (ids, text)
            while len(self._actor_prompt_id_cache) > MAX_CACHED_ACTOR_PROMPTS:
                del self._actor_prompt_id_cache[next(iter(self._actor_prompt_id_cache))]
            if text and ids and (actor_kw := self._actor_thinking_kwargs.get(sig[0])) is not None:
                with self._drafter_render_lock:
                    self._remember_rendered_prefix((sig[0], json_dumps_bytes(actor_kw, sort_keys=True)), text, ids)
            if (ev := self._actor_sig_prefill.pop(sig, None)) is not None:
                ev.set()
        return ok

    def _mark_prefix_warm(self, sig: tuple[str, bytes]) -> None:
        self._warmed_prefix_sigs.pop(sig, None)
        self._warmed_prefix_sigs[sig] = None
        while len(self._warmed_prefix_sigs) > MAX_CACHED_ACTOR_PROMPTS:
            del self._warmed_prefix_sigs[next(iter(self._warmed_prefix_sigs))]

    def prefix_signature(self, payload: Mapping[str, Any]) -> tuple[str, bytes] | None:
        return _chat_prefix_signature(payload)

    def has_cached_prefix(self, sig: tuple[str, bytes] | None) -> bool:
        return sig is not None and sig in self._actor_prompt_id_cache

    async def acquire_prefix_prefill(
        self,
        payload: Mapping[str, Any],
        *,
        timeout_s: float,
        prefix_sig: tuple[str, bytes] | None = None,
    ) -> Any:
        """Coalesce concurrent no-thinking drafters onto a single in-flight Actor or leader-Drafter prefill."""
        noop = lambda _warmed=False: None
        if timeout_s <= 0 or self.fork_runner is None or payload.get("request_id") or not _is_thinking_disabled(payload):
            return noop
        sig = prefix_sig if prefix_sig is not None else _chat_prefix_signature(payload)
        if sig is None or sig in self._actor_prompt_id_cache or sig in self._warmed_prefix_sigs:
            return noop
        ev = self._actor_sig_prefill.get(sig)
        if ev is not None and not ev.is_set():
            try:
                await asyncio.wait_for(ev.wait(), timeout=timeout_s)
            except asyncio.TimeoutError:
                pass
            return noop
        leader = asyncio.Event()
        self._actor_sig_prefill[sig] = leader
        released = False

        def release(warmed: bool = False) -> None:
            nonlocal released
            if released:
                return
            released = True
            if warmed:
                self._mark_prefix_warm(sig)
            if self._actor_sig_prefill.get(sig) is leader:
                del self._actor_sig_prefill[sig]
            leader.set()

        return release

    def _encode_rendered_incremental(
        self,
        ring_key: tuple[str, bytes],
        rendered: str,
        encode_tokens: Any,
    ) -> list[int]:
        """Reuse verified prefix token IDs across turns/continuations with exact BPE-boundary proof."""
        ring = self._drafter_text_prefix_ring.get(ring_key)
        token_decoder = self.fork_runner.token_decoder if self.fork_runner is not None else None
        if ring and token_decoder is not None:
            best_len = 0
            best_match: tuple[list[int], int] | None = None
            for prev_text, prev_ids in reversed(ring):
                if len(prev_ids) <= INCREMENTAL_TOKENIZE_BACKOFF_TOKENS:
                    continue
                tail_ids = prev_ids[-INCREMENTAL_TOKENIZE_BACKOFF_TOKENS:]
                tail_raw = token_decoder(tail_ids)
                if inspect.isawaitable(tail_raw) or not isinstance(tail_raw, str) or not tail_raw:
                    continue
                if not prev_text.endswith(tail_raw):
                    continue
                prefix_len = len(prev_text) - len(tail_raw)
                if (
                    prefix_len <= best_len
                    or len(rendered) < prefix_len + INCREMENTAL_TOKENIZE_MIN_OVERLAP_CHARS
                    or not rendered.startswith(prev_text[:prefix_len])
                    or rendered[prefix_len : prefix_len + INCREMENTAL_TOKENIZE_MIN_OVERLAP_CHARS]
                    != tail_raw[:INCREMENTAL_TOKENIZE_MIN_OVERLAP_CHARS]
                ):
                    continue
                # Runtime proof: re-encoding tail_raw from string start must reproduce the exact cached tail IDs
                # (guards against SentencePiece add_prefix_space or tokenizer-specific BOS boundary shifts).
                if [int(t) for t in encode_tokens(tail_raw)] == tail_ids:
                    best_len = prefix_len
                    best_match = (prev_ids[:-INCREMENTAL_TOKENIZE_BACKOFF_TOKENS], prefix_len)
            if best_match is not None:
                prefix_ids, prefix_len = best_match
                rendered_ids = [*prefix_ids, *[int(t) for t in encode_tokens(rendered[prefix_len:])]]
                self._remember_rendered_prefix(ring_key, rendered, rendered_ids)
                return rendered_ids
        rendered_ids = [int(t) for t in encode_tokens(rendered)]
        if rendered_ids:
            self._remember_rendered_prefix(ring_key, rendered, rendered_ids)
        return rendered_ids

    def _remember_rendered_prefix(
        self,
        ring_key: tuple[str, bytes],
        rendered: str,
        rendered_ids: list[int],
    ) -> None:
        ring = self._drafter_text_prefix_ring.setdefault(ring_key, [])
        ring[:] = [(t, ids) for (t, ids) in ring if t != rendered]
        ring.append((rendered, rendered_ids))
        if len(ring) > MAX_PREFIX_RING_PER_KEY:
            del ring[: len(ring) - MAX_PREFIX_RING_PER_KEY]
        while len(self._drafter_text_prefix_ring) > MAX_CACHED_ACTOR_PROMPTS:
            del self._drafter_text_prefix_ring[next(iter(self._drafter_text_prefix_ring))]

    def plan_kv_shared_chat_request(
        self,
        payload: Mapping[str, Any],
        *,
        render_prompt: Any,
        encode_tokens: Any,
        prefix_sig: tuple[str, bytes] | None = None,
    ) -> dict[str, Any] | None:
        """Rewrite a no-thinking drafter chat request to share the active Actor's KV prefix cache."""
        if self.fork_runner is None or payload.get("request_id") or not payload.get("stream"):
            return None
        if not _is_thinking_disabled(payload):
            return None
        model = str(payload.get("model") or "").strip()
        actor_kw = self._actor_thinking_kwargs.get(model)
        messages = payload.get("messages")
        tools = payload.get("tools")
        if not model or actor_kw is None or not isinstance(messages, list) or not isinstance(tools, list) or not tools:
            return None
        tool_choice = payload.get("tool_choice")
        if tool_choice not in (None, "auto", "required"):
            return None
        resolution, format_name = _resolve_protocol(
            self.fork_runner.profile_registry,
            profile="auto",
            model_name=model,
            format_name=None,
            chat_template=None,
            default_format=self.fork_runner.default_format,
        )
        if resolution is None:
            return None
        force_call = tool_choice == "required"
        sig = prefix_sig if prefix_sig is not None else _chat_prefix_signature(payload)
        cached = self._actor_prompt_id_cache.get(sig) if sig is not None else None
        kw_key = json_dumps_bytes(actor_kw, sort_keys=True)
        drafter_cache_key = (sig[0], sig[1], kw_key) if sig is not None else None
        token_cache = self.fork_runner._token_seq_cache

        def _cached_suffix_ids(text: str) -> list[int]:
            if not text:
                return []
            hit = token_cache.get(text)
            if hit is None:
                hit = tuple(int(t) for t in encode_tokens(text))
                if len(token_cache) < MAX_CACHED_TOKEN_SEQUENCES:
                    token_cache[text] = hit
            return list(hit)

        if cached is None and drafter_cache_key is not None:
            cached = self._drafter_prefix_id_cache.get(drafter_cache_key)
        if cached is None:
            with self._drafter_render_lock:
                if drafter_cache_key is not None:
                    cached = self._drafter_prefix_id_cache.get(drafter_cache_key)
                if cached is None:
                    rendered = str(render_prompt(messages, tools, actor_kw))
                    cont = self.fork_runner.continuation_planner.plan(
                        rendered, StreamSnapshot(), tool_format=format_name, profile=resolution.profile
                    )
                    suffix_text = cont.forced_suffix if force_call else cont.forced_suffix[: len(cont.forced_suffix) - len(cont.decoder_prefix)]
                    rendered_ids = self._encode_rendered_incremental((model, kw_key), rendered, encode_tokens)
                    suffix_ids = _cached_suffix_ids(suffix_text)
                    if drafter_cache_key is not None and rendered_ids:
                        tail = rendered[-min(len(rendered), ACTOR_PROMPT_TAIL_CHARS) :]
                        self._drafter_prefix_id_cache.pop(drafter_cache_key, None)
                        self._drafter_prefix_id_cache[drafter_cache_key] = (rendered_ids, tail)
                        while len(self._drafter_prefix_id_cache) > MAX_CACHED_ACTOR_PROMPTS:
                            del self._drafter_prefix_id_cache[next(iter(self._drafter_prefix_id_cache))]
                    prompt_field: Any = [*rendered_ids, *suffix_ids] if rendered_ids else rendered + suffix_text
                    cache_mode = "actor_template"
        if cached is not None:
            prompt_ids, prompt_tail = cached
            if not prompt_tail and self.fork_runner.token_decoder is not None:
                decoded_tail = self.fork_runner.token_decoder(prompt_ids[-ACTOR_PROMPT_TAIL_TOKENS:])
                prompt_tail = str(decoded_tail or "") if not inspect.isawaitable(decoded_tail) else ""
            cont = self.fork_runner.continuation_planner.plan(
                prompt_tail, StreamSnapshot(), tool_format=format_name, profile=resolution.profile
            )
            suffix_text = cont.forced_suffix if force_call else cont.forced_suffix[: len(cont.forced_suffix) - len(cont.decoder_prefix)]
            suffix_ids = _cached_suffix_ids(suffix_text)
            prompt_field = [*prompt_ids, *suffix_ids]
            cache_mode = "exact_ids"
        completion_body: dict[str, Any] = {
            "model": model,
            "prompt": prompt_field,
            "stream": True,
            "stream_options": {"include_usage": True},
            "skip_special_tokens": False,
        }
        if isinstance(prompt_field, str):
            completion_body["add_special_tokens"] = False
        max_toks = payload.get("max_tokens")
        if max_toks is None:
            max_toks = payload.get("max_completion_tokens")
        if max_toks is not None:
            completion_body["max_tokens"] = max_toks
        for key in ("temperature", "top_p", "seed", "stop"):
            if payload.get(key) is not None:
                completion_body[key] = payload[key]
        close_text = resolution.profile.close_text or tool_call_syntax(format_name).close
        if force_call and payload.get("parallel_tool_calls") is False and "stop" not in completion_body and close_text:
            completion_body["stop"] = [close_text]
            completion_body["include_stop_str_in_output"] = True
        inner_prefix = (
            cont.decoder_prefix[len(cont.boundary) :].lstrip()
            if cont.boundary and cont.decoder_prefix.startswith(cont.boundary)
            else ""
        )
        return {
            "completion_body": completion_body,
            "decoder_name": resolution.profile.parser,
            "decoder_prefix": cont.decoder_prefix if force_call else "",
            "boundary": cont.boundary,
            "close_text": close_text or "",
            "inner_prefix": inner_prefix,
            "format_name": format_name,
            "tools": tuple(tools),
            "model": model,
            "cache_mode": cache_mode,
        }

    def append_actor_generated_token_ids(self, request_id: str, token_ids: Sequence[int]) -> bool:
        return bool((n := self._open_id(request_id)) and self.fork_runner.append_actor_generated_token_ids(n, token_ids))

    def mark_actor_prefill_ready(self, request_id: str) -> None:
        if self.fork_runner is not None and (normalized := str(request_id or "").strip()):
            self.fork_runner.mark_actor_prefill_ready(normalized)
            if (sig := self._actor_req_prefix_sig.get(normalized)) is not None:
                if (ev := self._actor_sig_prefill.pop(sig, None)) is not None:
                    ev.set()

    async def _commit_bundle(
        self,
        request_id: str,
        state: _ControlState,
        *,
        wait_for_active: bool,
        async_feedback: bool = False,
        attempt: int = 0,
        fallback_tokens: int = 0,
    ) -> DraftReceipt:
        combined = self._combined(request_id, state, wait_for_active=wait_for_active, include_prior_self=True)
        observed = (
            self._combined(request_id, state, wait_for_active=wait_for_active, include_prior_self=False)
            if state.prior_self_drafts else combined
        )
        reg_key = _bundle_registration_key(combined)
        if state.last_submitted_key == reg_key and state.last_submitted_receipt and state.last_submitted_receipt.registered:
            receipt = state.last_submitted_receipt
        elif async_feedback:
            self._schedule_background_feedback(request_id, state, combined, reg_key, attempt)
            receipt = DraftReceipt(request_id=request_id, registered=False, draft_token_count=fallback_tokens, details={"d3_async": True})
        else:
            try:
                receipt = await self.feedback.submit(combined)
            except Exception as error:
                if not _is_request_not_active_error(error):
                    raise
                draft_tokens = fallback_tokens or max((len(d.token_ids) for d in combined.drafts), default=0)
                receipt = DraftReceipt(
                    request_id=request_id, registered=False, draft_token_count=draft_tokens,
                    details={"d3_skipped": "request_not_active"},
                )
            if receipt.registered:
                state.last_submitted_key, state.last_submitted_receipt = reg_key, receipt
        return _receipt_with_bundle_observation(receipt, observed)

    async def submit_candidates(self, payload: Mapping[str, Any]) -> DraftReceipt:
        request_id = _payload_request_id(payload)
        state = await self._state_for(request_id)
        bundle = await self.candidate_builder.build(payload)
        async with state.lock:
            self._ensure_open(request_id, state)
            state.external = bundle
            return await self._commit_bundle(bundle.request_id, state, wait_for_active=True)

    async def fork(
        self,
        payload: Mapping[str, Any],
        *,
        on_tool_call: Callable[[ToolCall], None] | None = None,
    ) -> DraftReceipt:
        if self.fork_runner is None:
            raise RuntimeError("sidecar fork runner is not configured")
        request_id = _payload_request_id(payload)
        snapshot_payload = payload.get("snapshot")
        attempt = (
            _positive_integer(snapshot_payload.get("attempt"), field="snapshot.attempt", fallback=1)
            if isinstance(snapshot_payload, Mapping)
            else 1
        )
        state = await self._state_for(request_id)
        if attempt < state.latest_fork_attempt:
            raise ControlRequestClosedError(
                f"self-speculation fork attempt {attempt} for {request_id!r} was superseded by attempt {state.latest_fork_attempt}"
            )
        state.latest_fork_attempt = attempt
        for previous in tuple(state.active_forks):
            if not previous.done():
                state.superseded_forks.add(previous)
                previous.cancel()
        fork_task: asyncio.Task[DraftRequest] = asyncio.create_task(
            self.fork_runner.run(payload, on_tool_call=on_tool_call)
        )
        state.active_forks.add(fork_task)
        try:
            draft = await fork_task
        except asyncio.CancelledError as error:
            if not fork_task.done():
                fork_task.cancel()
                await asyncio.gather(fork_task, return_exceptions=True)
                raise
            if state.closed:
                raise ControlRequestClosedError(
                    f"self-speculation request {request_id!r} is already cleared"
                ) from error
            if fork_task in state.superseded_forks:
                raise ControlRequestClosedError(
                    f"self-speculation fork for {request_id!r} was superseded"
                ) from error
            raise
        finally:
            state.active_forks.discard(fork_task)
            state.superseded_forks.discard(fork_task)

        async with state.lock:
            self._ensure_open(request_id, state)
            if attempt < state.latest_fork_attempt:
                raise ControlRequestClosedError(
                    f"self-speculation fork attempt {attempt} for {request_id!r} was superseded by attempt {state.latest_fork_attempt}"
                )
            if self._max_self_drafts > 1:
                new_id = _draft_identity(draft)
                prior = [item for item in state.prior_self_drafts if _draft_identity(item) != new_id]
                if state.self_draft is not None and _draft_identity(state.self_draft) != new_id:
                    prior.insert(0, state.self_draft)
                state.prior_self_drafts = prior[: self._max_self_drafts - 1]
            state.self_draft = draft
            options = payload.get("options")
            return await self._commit_bundle(
                draft.request_id,
                state,
                wait_for_active=False,
                async_feedback=isinstance(options, Mapping) and bool(options.get("async_feedback", False)),
                attempt=attempt,
                fallback_tokens=len(draft.token_ids),
            )

    def _schedule_background_feedback(
        self,
        request_id: str,
        state: _ControlState,
        combined: DraftBundle,
        reg_key: tuple[Any, ...],
        attempt: int,
    ) -> None:
        for older in tuple(state.pending_feedback_tasks):
            if not older.done():
                older.cancel()

        async def _run() -> None:
            try:
                if (
                    state.closed
                    or self._states.get(request_id) is not state
                    or attempt < state.latest_fork_attempt
                    or state.last_submitted_key == reg_key
                ):
                    return
                receipt = await self.feedback.submit(combined)
                if (
                    receipt.registered
                    and not state.closed
                    and self._states.get(request_id) is state
                    and attempt >= state.latest_fork_attempt
                ):
                    state.last_submitted_key = reg_key
                    state.last_submitted_receipt = receipt
            except (asyncio.CancelledError, ControlRequestClosedError, Exception):
                return

        task = asyncio.create_task(_run())
        state.pending_feedback_tasks.add(task)
        task.add_done_callback(state.pending_feedback_tasks.discard)

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        request_id = request_id.strip()
        if not request_id:
            raise ValueError("request_id must not be empty")
        pending_feedback: tuple[asyncio.Task[None], ...] = ()
        async with self._states_lock:
            state = self._states.pop(request_id, None)
            if state is not None:
                state.closed = True
                for task in tuple(state.active_forks):
                    if not task.done():
                        task.cancel()
                pending_feedback = tuple(state.pending_feedback_tasks)
                for fb_task in pending_feedback:
                    if not fb_task.done():
                        fb_task.cancel()
            self._closed_requests.pop(request_id, None)
            self._closed_requests[request_id] = None
            while len(self._closed_requests) > self._max_closed_requests:
                del self._closed_requests[next(iter(self._closed_requests))]
        if pending_feedback:
            await asyncio.gather(*pending_feedback, return_exceptions=True)
        if self.fork_runner is not None:
            self.fork_runner.evict_cached_base(request_id)
        if (sig := self._actor_req_prefix_sig.pop(request_id, None)) is not None:
            if (ev := self._actor_sig_prefill.pop(sig, None)) is not None:
                ev.set()
        if state is not None:
            async with state.lock:
                return await self.feedback.clear(request_id)
        return await self.feedback.clear(request_id)

    async def _state_for(self, request_id: str) -> _ControlState:
        async with self._states_lock:
            if request_id in self._closed_requests:
                raise ControlRequestClosedError(f"self-speculation request {request_id!r} is already cleared")
            return self._states.setdefault(request_id, _ControlState())

    def _ensure_open(self, request_id: str, state: _ControlState) -> None:
        if state.closed or self._states.get(request_id) is not state:
            raise ControlRequestClosedError(f"self-speculation request {request_id!r} is already cleared")

    @staticmethod
    def _combined(
        request_id: str,
        state: _ControlState,
        *,
        wait_for_active: bool = True,
        include_prior_self: bool = False,
    ) -> DraftBundle:
        drafts = list(state.external.drafts if state.external is not None else ())
        self_id = _draft_identity(state.self_draft) if state.self_draft is not None else None
        if state.self_draft is not None:
            drafts.append(state.self_draft)
        prior_ids: set[tuple[object, ...]] = set()
        if include_prior_self and state.prior_self_drafts:
            for item in state.prior_self_drafts:
                prior_ids.add(_draft_identity(item))
                drafts.append(item)
        distinct: list[DraftRequest] = []
        identities: list[tuple[object, ...]] = []
        positions: dict[tuple[object, ...], int] = {}
        for draft in drafts:
            identity = _draft_identity(draft)
            pos = positions.get(identity)
            if pos is None:
                positions[identity] = len(distinct)
                distinct.append(draft)
                identities.append(identity)
            else:
                distinct[pos] = _merge_draft_metadata(distinct[pos], draft)
        # Prioritize: (0) multi-source consensus, (1) latest thinking-conditioned self-fork,
        # (2) calibrated external drafts, (3) prior self-forks.
        order = sorted(
            range(len(distinct)),
            key=lambda i: (
                0 if len(distinct[i].metadata.get("sources") or ()) > 1
                else 1 if identities[i] == self_id
                else 3 if identities[i] in prior_ids and not (set(distinct[i].metadata.get("sources") or ()) - {"self-speculation"})
                else 2,
                i,
            ),
        )
        metadata: dict[str, Any] = {"sources": "unified"}
        if not wait_for_active:
            metadata["wait_for_active"] = False
        return DraftBundle(request_id=request_id, drafts=tuple(distinct[i] for i in order), metadata=metadata)


def install_self_speculation_routes(
    app: Any,
    control_plane: SelfSpeculationControlPlane,
    *,
    prefix: str = "/self-speculation",
    provider: bool = False,
    prewarmed_context: bool = False,
) -> bool:
    """Install the portable agent-facing candidate/fork/clear protocol."""
    if not prefix.startswith("/") or prefix.endswith("/"):
        raise ValueError("route prefix must start with '/' and not end with '/'")
    state = getattr(app, "state", None)
    add_api_route = getattr(app, "add_api_route", None)
    if state is None or not callable(add_api_route):
        raise TypeError("app must be a FastAPI-compatible application")
    marker = "_self_speculation_control_plane_routes"
    if getattr(state, marker, False):
        return False
    try:
        from fastapi import HTTPException, Request, Response
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("control-plane routes require: pip install 'self-speculation[server]'") from error

    async def _guard(coro: Any) -> Any:
        try:
            return await coro
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ControlRequestClosedError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    async def _json_body(request: Request) -> Mapping[str, Any]:
        try:
            payload = json_loads(await request.body())
        except Exception as error:
            raise HTTPException(status_code=422, detail=f"invalid JSON body: {error}") from error
        if not isinstance(payload, Mapping):
            raise HTTPException(status_code=422, detail="request body must be a JSON object")
        return payload

    def _json_response(payload: Any) -> Response:
        return Response(content=json_dumps_bytes(payload), media_type="application/json")

    def receipt_payload(receipt: DraftReceipt) -> Response:
        return _json_response({
            "request_id": receipt.request_id, "registered": receipt.registered,
            "draft_token_count": receipt.draft_token_count, "accepted_token_count": receipt.accepted_token_count,
            "details": dict(receipt.details),
        })

    async def candidates(request: Request) -> Response:
        return receipt_payload(await _guard(control_plane.submit_candidates(await _json_body(request))))

    async def fork(request: Request) -> Response:
        payload = await _json_body(request)
        options = payload.get("options")
        if not (isinstance(options, Mapping) and options.get("stream") is True):
            return receipt_payload(await _guard(control_plane.fork(payload)))
        from fastapi.responses import StreamingResponse

        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        emitted = 0

        def _emit_call(call: ToolCall) -> None:
            nonlocal emitted
            queue.put_nowait(
                json_dumps_bytes({
                    "event": "tool_call",
                    "index": emitted,
                    "call": {
                        "name": call.name,
                        "arguments": call.arguments,
                        **({"call_id": call.call_id} if call.call_id is not None else {}),
                        **({"format": call.format} if call.format is not None else {}),
                    },
                }) + b"\n"
            )
            emitted += 1

        async def _run_fork() -> None:
            try:
                receipt = await control_plane.fork(payload, on_tool_call=_emit_call)
                queue.put_nowait(
                    json_dumps_bytes({
                        "event": "done",
                        "receipt": {
                            "request_id": receipt.request_id,
                            "registered": receipt.registered,
                            "draft_token_count": receipt.draft_token_count,
                            "accepted_token_count": receipt.accepted_token_count,
                            "details": dict(receipt.details),
                        },
                    }) + b"\n"
                )
            except (TypeError, ValueError) as error:
                queue.put_nowait(json_dumps_bytes({"event": "error", "status": 422, "detail": str(error)}) + b"\n")
            except ControlRequestClosedError as error:
                queue.put_nowait(json_dumps_bytes({"event": "error", "status": 409, "detail": str(error)}) + b"\n")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                queue.put_nowait(json_dumps_bytes({"event": "error", "status": 503, "detail": str(error)}) + b"\n")
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_run_fork())

        async def _stream():
            try:
                while (line := await queue.get()) is not None:
                    yield line
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        return StreamingResponse(_stream(), media_type="application/x-ndjson")

    async def clear(request: Request) -> Response:
        request_id = str((await _json_body(request)).get("request_id") or "")
        verification = await _guard(control_plane.clear(request_id))
        return _json_response({
            "status": "cleared", "request_id": request_id,
            **({"verification": verification.to_mapping()} if verification is not None else {}),
        })

    async def capabilities() -> Response:
        runner = control_plane.fork_runner
        cached = bool(runner is not None and runner.max_cached_bases > 0)
        return _json_response({
            "capabilities": {
                "fork": runner is not None, "fork_stream": runner is not None, "candidates": True,
                "logprobs": bool(runner is not None and runner.engine.capabilities.logprobs), "provider": bool(provider),
            },
            "cached_context": cached, "prewarmed_context": bool(prewarmed_context and cached),
        })

    for fn in (candidates, fork, clear):
        fn.__annotations__["request"] = Request
    add_api_route(prefix + "/candidates", candidates, methods=["POST"])
    add_api_route(prefix + "/fork", fork, methods=["POST"])
    add_api_route(prefix + "/clear", clear, methods=["POST"])
    add_api_route(prefix + "/capabilities", capabilities, methods=["GET"])
    setattr(state, marker, True)
    return True


def _actor_request(request_id: str, payload: Mapping[str, Any], context: Mapping[str, Any]) -> InferenceRequest:
    model_payload, provider_payload = payload.get("model") or {}, context.get("provider_payload") or {}
    if not isinstance(model_payload, Mapping):
        raise ValueError("model must be an object")
    if not isinstance(provider_payload, Mapping):
        raise ValueError("context.provider_payload must be an object")
    model = str(provider_payload.get("model") or "").strip() or str(model_payload.get("id") or "").strip() or None
    raw_tools = provider_payload.get("tools", context.get("tools")) or []
    if not isinstance(raw_tools, list):
        raise ValueError("context.tools must be an array")
    prompt = context.get("prompt") if context.get("prompt") is not None else provider_payload.get("prompt")
    if prompt is not None:
        return InferenceRequest(prompt=str(prompt), model=model, tools=tuple(raw_tools), request_id=request_id)
    raw_messages = provider_payload.get("messages", context.get("messages")) or []
    if not isinstance(raw_messages, list):
        raise ValueError("context.messages must be an array")
    messages = list(raw_messages)
    if (system_prompt := str(context.get("system_prompt") or "")) and not provider_payload.get("messages"):
        messages.insert(0, {"role": "system", "content": system_prompt})
    return InferenceRequest(messages=tuple(messages), model=model, tools=tuple(raw_tools), request_id=request_id)


def _extract_template_kwargs(payload: Mapping[str, Any]) -> dict[str, Any]:
    kw = payload.get("chat_template_kwargs")
    out = dict(kw) if isinstance(kw, Mapping) else {}
    if payload.get("reasoning_effort") is not None and "reasoning_effort" not in out:
        out["reasoning_effort"] = payload["reasoning_effort"]
    return out


def _is_thinking_disabled(payload: Mapping[str, Any]) -> bool:
    kw = payload.get("chat_template_kwargs")
    if isinstance(kw, Mapping) and kw.get("enable_thinking") is False:
        return True
    effort = str(payload.get("reasoning_effort") or "").strip().lower()
    return effort in ("off", "none")


def _is_thinking_enabled(payload: Mapping[str, Any]) -> bool:
    kw = payload.get("chat_template_kwargs")
    if isinstance(kw, Mapping) and kw.get("enable_thinking") is True:
        return True
    effort = str(payload.get("reasoning_effort") or "").strip().lower()
    return effort in ("minimal", "low", "medium", "high", "xhigh")


def _chat_prefix_signature(payload: Mapping[str, Any]) -> tuple[str, bytes] | None:
    model = str(payload.get("model") or "").strip()
    messages = payload.get("messages")
    if not model or not isinstance(messages, list):
        return None
    tools = payload.get("tools") or []
    try:
        digest = hashlib.sha256(json_dumps_bytes({"m": messages, "t": tools}, sort_keys=True)).digest()
    except (TypeError, ValueError):
        return None
    return (model, digest)


def _is_request_not_active_error(error: Exception) -> bool:
    return getattr(getattr(error, "response", None), "status_code", None) == 409 or type(error).__name__ == "VLLMRequestNotActiveError"


def _payload_request_id(payload: Mapping[str, Any]) -> str:
    if not (request_id := str(payload.get("request_id") or "").strip()):
        raise ValueError("request_id must not be empty")
    return request_id


def _draft_identity(draft: DraftRequest) -> tuple[object, ...]:
    b = draft.boundary
    return (
        ("text", draft.text) if draft.text else ("tokens", draft.token_ids),
        ("text", b.text) if (b is not None and b.text) else ("tokens", b.token_ids if b is not None else ()),
    )


def _metadata_array(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def _unique_metadata(values: tuple[Any, ...]) -> tuple[Any, ...]:
    if len(values) <= 1:
        return values
    unique, seen = [], set()
    for value in values:
        try:
            key: bytes | str = json_dumps_bytes(value, sort_keys=True)
        except (TypeError, ValueError):
            key = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=repr)
        if key not in seen:
            seen.add(key)
            unique.append(value)
    return tuple(unique)


def _merge_draft_metadata(primary: DraftRequest, duplicate: DraftRequest) -> DraftRequest:
    sources = tuple(sorted({
        str(s)
        for s in (*_metadata_array(primary.metadata.get("sources")), *_metadata_array(duplicate.metadata.get("sources")))
        if str(s)
    }))
    metadata: dict[str, Any] = {
        **dict(primary.metadata),
        "sources": sources,
        "source_count": len(sources),
        "candidate_ids": _unique_metadata(
            tuple(v for v in (primary.metadata.get("candidate_id"), duplicate.metadata.get("candidate_id")) if v is not None)
            + _metadata_array(primary.metadata.get("candidate_ids")) + _metadata_array(duplicate.metadata.get("candidate_ids"))
        ),
    }
    if provenance := _unique_metadata(_metadata_array(primary.metadata.get("provenance")) + _metadata_array(duplicate.metadata.get("provenance"))):
        metadata["provenance"] = provenance
    if action_ids := _unique_metadata(
        tuple(v for v in (primary.metadata.get("action_identity"), duplicate.metadata.get("action_identity")) if v is not None)
        + _metadata_array(primary.metadata.get("action_identities")) + _metadata_array(duplicate.metadata.get("action_identities"))
    ):
        metadata["action_identities"] = action_ids
    if isinstance(fork := duplicate.metadata.get("fork") or primary.metadata.get("fork"), Mapping):
        metadata["fork"] = dict(fork)
    return replace(primary, metadata=metadata)


def _receipt_with_bundle_observation(receipt: DraftReceipt, bundle: DraftBundle) -> DraftReceipt:
    candidates = tuple(_draft_observation(draft) for draft in bundle.drafts)
    return replace(
        receipt,
        details={**dict(receipt.details), "bundle": {"candidate_count": len(candidates), "candidates": candidates}},
    )


def _draft_observation(draft: DraftRequest) -> dict[str, Any]:
    meta = draft.metadata
    cid = meta.get("candidate_id")
    obs: dict[str, Any] = {
        "candidate_ids": _unique_metadata((() if cid is None else (cid,)) + _metadata_array(meta.get("candidate_ids"))),
        "sources": _metadata_array(meta.get("sources")),
        "draft_token_count": len(draft.token_ids),
        "tool_calls": tuple(
            {
                "name": c.name,
                "arguments": c.arguments,
                "index": c.index,
                "format": c.format,
                **({"call_id": c.call_id} if c.call_id is not None else {}),
            }
            for c in draft.tool_calls
        ),
    }
    if provenance := _metadata_array(meta.get("provenance")):
        obs["provenance"] = provenance
    for key in ("score", "profile", "fork"):
        if isinstance(val := meta.get(key), Mapping):
            obs[key] = dict(val)
    aid = meta.get("action_identity")
    if action_ids := _unique_metadata((() if aid is None else (aid,)) + _metadata_array(meta.get("action_identities"))):
        obs["action_identities"] = action_ids
    return obs


__all__ = [
    "CandidateBundleBuilder",
    "ControlRequestClosedError",
    "SelfSpeculationControlPlane",
    "SnapshotForkRunner",
    "install_self_speculation_routes",
]
