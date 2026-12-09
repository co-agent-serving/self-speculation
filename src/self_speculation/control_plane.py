"""Structured control-plane primitives shared by agent and engine adapters."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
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
from .models import InferenceRequest, StreamSnapshot, TokenLogprob, ToolCall
from .protocols import (
    ProfileRegistry,
    ProfileResolution,
    ProfileResolutionError,
    default_profile_registry,
)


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


def _tool_name_logprobs(
    tokens: tuple[TokenLogprob, ...],
    calls: tuple[ToolCall, ...],
) -> dict[str, Any]:
    """Measure only generated tokens overlapping decoded tool names."""

    generated = "".join(token.token for token in tokens)
    spans: list[tuple[int, int, float]] = []
    offset = 0
    for token in tokens:
        end = offset + len(token.token)
        if token.logprob is not None and math.isfinite(token.logprob):
            spans.append((offset, end, token.logprob))
        offset = end
    selected: list[float] = []
    cursor = 0
    matched_calls = 0
    for call in calls:
        search_start = cursor
        next_cursor: int | None = None
        if call.raw:
            raw_pos = generated.find(call.raw, cursor)
            if raw_pos >= 0:
                search_start = raw_pos
                next_cursor = raw_pos + len(call.raw)
            else:
                name_in_raw = call.raw.find(call.name)
                if name_in_raw >= 0:
                    tail = call.raw[name_in_raw:]
                    tail_pos = generated.find(tail, cursor)
                    if tail_pos >= 0:
                        search_start = tail_pos
                        next_cursor = tail_pos + len(tail)
        start = generated.find(call.name, search_start)
        if start < 0:
            continue
        end = start + len(call.name)
        values = [value for left, right, value in spans if left < end and right > start]
        if values:
            selected.extend(values)
            matched_calls += 1
        cursor = max(end, next_cursor) if next_cursor is not None else end
    if not selected:
        return {"token_count": 0, "matched_calls": 0}
    minimum = min(selected)
    return {
        "token_count": len(selected),
        "matched_calls": matched_calls,
        "minimum": minimum,
        "minimum_probability": math.exp(minimum),
    }


def _per_call_logprobs(
    tokens: tuple[TokenLogprob, ...],
    calls: tuple[ToolCall, ...],
) -> tuple[dict[str, Any], ...]:
    """Decompose generated token logprobs per decoded call for prefix-confidence gating."""

    generated = "".join(token.token for token in tokens)
    token_bounds: list[tuple[int, int]] = []
    offset = 0
    for token in tokens:
        end = offset + len(token.token)
        token_bounds.append((offset, end))
        offset = end

    per_call: list[dict[str, Any]] = []
    cursor = 0
    for index, call in enumerate(calls):
        span_start = cursor
        span_end: int | None = None
        if call.raw:
            raw_pos = generated.find(call.raw, cursor)
            if raw_pos >= 0:
                span_start = raw_pos
                span_end = raw_pos + len(call.raw)
            else:
                name_in_raw = call.raw.find(call.name)
                if name_in_raw >= 0:
                    tail = call.raw[name_in_raw:]
                    tail_pos = generated.find(tail, cursor)
                    if tail_pos >= 0:
                        span_start = cursor
                        span_end = tail_pos + len(tail)
        if span_end is None:
            name_pos = generated.find(call.name, cursor)
            if name_pos >= 0:
                span_start = cursor if index == 0 else name_pos
                next_call = calls[index + 1] if index + 1 < len(calls) else None
                next_start = -1
                if next_call is not None:
                    if next_call.raw:
                        next_start = generated.find(next_call.raw, name_pos + len(call.name))
                    if next_start < 0:
                        next_start = generated.find(next_call.name, name_pos + len(call.name))
                span_end = next_start if next_start >= 0 else len(generated)
            else:
                span_end = len(generated) if index + 1 == len(calls) else cursor

        call_tokens = tuple(
            token
            for token, (left, right) in zip(tokens, token_bounds)
            if left < span_end and right > span_start
        )
        values = [
            token.logprob
            for token in call_tokens
            if token.logprob is not None and math.isfinite(token.logprob)
        ]
        if values:
            per_call.append(
                {
                    "token_count": len(values),
                    "mean": sum(values) / len(values),
                    "minimum": min(values),
                    "tool_name": _tool_name_logprobs(call_tokens, (call,)),
                }
            )
        else:
            per_call.append({"token_count": 0})
        cursor = max(cursor, span_end)
    return tuple(per_call)


def _action_identity(
    value: Any, *, candidate_id: str
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("candidate.action_identity must be an object")
    try:
        version = int(value.get("version", 1))
    except (TypeError, ValueError) as error:
        raise ValueError("candidate.action_identity.version must be an integer") from error
    if version != 1:
        raise ValueError("candidate.action_identity.version must be 1")
    predicted = str(value.get("predicted_action_id") or "").strip()
    execution = str(value.get("execution_action_id") or "").strip()
    projected = value.get("projected")
    if not predicted or not execution:
        raise ValueError("candidate.action_identity action IDs must not be empty")
    if predicted != candidate_id:
        raise ValueError("candidate.id must equal its predicted_action_id")
    if not isinstance(projected, bool):
        raise ValueError("candidate.action_identity.projected must be a boolean")
    if projected != (predicted != execution):
        raise ValueError("candidate.action_identity projection flag is inconsistent")
    return {
        "version": version,
        "predicted_action_id": predicted,
        "execution_action_id": execution,
        "projected": projected,
    }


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
        request_id = str(payload.get("request_id") or "").strip()
        if not request_id:
            raise ValueError("request_id must not be empty")
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("candidates must be a non-empty array")
        if len(raw_candidates) > self.max_candidates:
            raise ValueError(
                f"candidates exceeds the server limit of {self.max_candidates}"
            )

        max_draft_tokens = min(
            _positive_integer(
                payload.get("max_draft_tokens"),
                field="max_draft_tokens",
                fallback=self.max_draft_tokens,
            ),
            self.max_draft_tokens,
        )
        model_payload = payload.get("model") or {}
        if not isinstance(model_payload, Mapping):
            raise ValueError("model must be an object")
        model_name = str(model_payload.get("id") or "").strip() or None
        requested_profile, profile_was_supplied = _requested_profile(payload)
        resolution, format_name = _resolve_protocol(
            self.profile_registry,
            profile=requested_profile,
            model_name=model_name,
            format_name=payload.get("format"),
            chat_template=_chat_template(payload),
            default_format=self.default_format,
        )
        if not format_name:
            raise ValueError("format must not be empty")
        if resolution is not None and not resolution.profile.capabilities.d3:
            raise ValueError(
                f"tool-call profile {resolution.profile.profile_id!r} "
                "does not declare D3 support"
            )
        boundary_text_value = payload.get("boundary")
        boundary_text = (
            str(boundary_text_value)
            if boundary_text_value is not None
            else None
        )
        if boundary_text == "":
            raise ValueError("boundary must not be empty")
        if (
            boundary_text is not None
            and resolution is not None
            and profile_was_supplied
            and boundary_text != resolution.profile.boundary_text
        ):
            raise ValueError(
                "boundary must match the selected tool-call profile: "
                f"expected {resolution.profile.boundary_text!r}"
            )
        prompt_token_count = (
            int(payload["prompt_token_count"])
            if payload.get("prompt_token_count") is not None
            else None
        )

        def boundary(calls: tuple[ToolCall, ...]) -> DraftBoundary:
            if boundary_text is not None:
                return DraftBoundary(text=boundary_text)
            if resolution is not None:
                return DraftBoundary(text=resolution.profile.boundary_text)
            return default_draft_boundary(calls)

        builder = ToolCallDraftBuilder(
            formatter=(
                self.formatter_registry.formatter(format_name)
                if resolution is not None
                else format_tool_call_draft
            ),
            tokenizer=self.tokenizer,
            boundary_resolver=boundary,
            max_draft_tokens=max_draft_tokens,
        )
        drafts = []
        for index, raw_candidate in enumerate(raw_candidates):
            if not isinstance(raw_candidate, Mapping):
                raise ValueError("every candidate must be an object")
            raw_call = raw_candidate.get("tool_call")
            if not isinstance(raw_call, Mapping):
                raise ValueError("candidate.tool_call must be an object")
            name = str(raw_call.get("name") or "").strip()
            if not name:
                raise ValueError("candidate.tool_call.name must not be empty")
            candidate_id = str(raw_candidate.get("id") or index)
            action_identity = _action_identity(
                raw_candidate.get("action_identity"), candidate_id=candidate_id
            )
            score = raw_candidate.get("score") or {}
            if not isinstance(score, Mapping):
                raise ValueError("candidate.score must be an object")
            call = ToolCall(
                name=name,
                arguments=raw_call.get("arguments", {}),
                index=0,
                format=format_name,
            )
            metadata = {
                "candidate_id": candidate_id,
                "candidate_index": index,
                **(
                    {"profile": resolution.to_mapping()}
                    if resolution is not None
                    else {}
                ),
                "sources": _array(
                    raw_candidate.get("sources"), field="candidate.sources"
                ),
                "provenance": _array(
                    raw_candidate.get("provenance"),
                    field="candidate.provenance",
                ),
                "score": dict(score),
            }
            if action_identity is not None:
                metadata["action_identity"] = action_identity
            cache_key: tuple[object, ...] | None = None
            if self.max_cached_drafts > 0:
                try:
                    args_key = json.dumps(
                        call.arguments,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                except (TypeError, ValueError):
                    args_key = None
                if args_key is not None:
                    resolved_boundary = (
                        boundary_text
                        if boundary_text is not None
                        else (
                            resolution.profile.boundary_text
                            if resolution is not None
                            else None
                        )
                    )
                    cache_key = (
                        format_name,
                        resolved_boundary,
                        max_draft_tokens,
                        resolution is not None,
                        name,
                        args_key,
                    )
            cached = self._draft_cache.get(cache_key) if cache_key is not None else None
            if cached is not None:
                text, token_ids, cached_boundary = cached
                draft = DraftRequest(
                    request_id=request_id,
                    text=text,
                    token_ids=token_ids,
                    boundary=cached_boundary,
                    prompt_token_count=prompt_token_count,
                    tool_calls=(call,),
                    metadata=metadata,
                )
            else:
                draft = await builder.build_for_request(
                    (call,),
                    request_id=request_id,
                    prompt_token_count=prompt_token_count,
                    metadata=metadata,
                )
                if cache_key is not None:
                    self._draft_cache.pop(cache_key, None)
                    self._draft_cache[cache_key] = (
                        draft.text,
                        draft.token_ids,
                        draft.boundary,
                    )
                    while len(self._draft_cache) > self.max_cached_drafts:
                        del self._draft_cache[next(iter(self._draft_cache))]
            drafts.append(draft)
        return DraftBundle(
            request_id=request_id,
            drafts=tuple(drafts),
            metadata={
                "version": payload.get("version", 1),
                "model": dict(model_payload),
                **(
                    {"profile": resolution.to_mapping()}
                    if resolution is not None
                    else {}
                ),
            },
        )


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, Mapping):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next(
            (str(item).lower() for item in direct if item != "null"),
            "null",
        )
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return None


def _coerce_xml_value(raw: Any, schema: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    kind = _schema_type(schema)
    if kind is None or kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return (
            value
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else raw
        )
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return raw


def _tool_parameter_schemas(
    tools: tuple[Mapping[str, Any], ...],
) -> dict[str, Mapping[str, Any]]:
    schemas: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name") or "").strip()
        if not name:
            continue
        parameters = function.get("parameters")
        if isinstance(parameters, Mapping):
            properties = parameters.get("properties")
            if isinstance(properties, Mapping):
                schemas[name] = properties
    return schemas


def _coerce_tool_call_arguments(
    calls: list[ToolCall],
    tools: tuple[Mapping[str, Any], ...],
    *,
    format_name: str,
) -> tuple[ToolCall, ...]:
    schemas = (
        _tool_parameter_schemas(tools)
        if format_name in ("qwen_xml", "qwen4_xml") and tools
        else {}
    )
    normalized: list[ToolCall] = []
    for call in calls:
        arguments = call.arguments
        properties = schemas.get(call.name)
        if properties and isinstance(arguments, Mapping):
            arguments = {
                key: _coerce_xml_value(value, properties.get(key))
                for key, value in arguments.items()
            }
        normalized.append(
            ToolCall(
                name=call.name,
                arguments=arguments,
                call_id=call.call_id,
                index=call.index,
                format=format_name,
                raw=call.raw,
            )
        )
    return tuple(normalized)


@dataclass(slots=True)
class SnapshotForkRunner:
    """Run one D1 fork from an externally captured Actor stream snapshot."""

    engine: InferenceEngine
    tokenizer: DraftTokenizer
    prompt_renderer: PromptRenderer | None = None
    default_format: str = "tagged_json"
    max_draft_tokens: int = 28
    cache_policy: ForkCachePolicy = "required"
    continuation_planner: ContinuationPlanner = field(
        default_factory=ContinuationPlanner
    )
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
    additional_call_max_tokens: int = 96
    _base_cache: dict[tuple[str, str], tuple[InferenceRequest, Any, str]] = field(
        default_factory=dict, init=False, repr=False
    )
    _request_cache: dict[str, InferenceRequest] = field(
        default_factory=dict, init=False, repr=False
    )
    _prewarm_events: dict[str, asyncio.Event] = field(
        default_factory=dict, init=False, repr=False
    )
    _actor_prompt_token_ids: dict[str, list[int]] = field(
        default_factory=dict, init=False, repr=False
    )
    _actor_prompt_text: dict[str, str] = field(
        default_factory=dict, init=False, repr=False
    )
    _actor_generated_token_ids: dict[str, list[int]] = field(
        default_factory=dict, init=False, repr=False
    )
    _prefill_ready: set[str] = field(
        default_factory=set, init=False, repr=False
    )
    _token_seq_cache: dict[str, tuple[int, ...]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")
        if self.max_cached_bases < 0:
            raise ValueError("max_cached_bases must be non-negative")
        if self.prewarm_wait_s < 0:
            raise ValueError("prewarm_wait_s must be non-negative")
        if self.additional_call_max_tokens < 0:
            raise ValueError("additional_call_max_tokens must be non-negative")
        validate_fork_cache(self.engine, self.cache_policy)

    def register_actor_context(
        self,
        request_id: str,
        provider_payload: Mapping[str, Any],
        *,
        wait_for_prefill: bool = False,
    ) -> bool:
        """Pre-populate the per-request actor context cache from a proxied request."""

        if self.max_cached_bases <= 0:
            return False
        normalized = str(request_id or "").strip()
        if not normalized or not isinstance(provider_payload, Mapping):
            return False
        actor_request = _actor_request(
            normalized, {}, {"provider_payload": provider_payload}
        )
        self._request_cache.pop(normalized, None)
        self._request_cache[normalized] = actor_request
        while len(self._request_cache) > self.max_cached_bases:
            oldest = next(iter(self._request_cache))
            del self._request_cache[oldest]
            self._prefill_ready.discard(oldest)
            self._actor_prompt_token_ids.pop(oldest, None)
            self._actor_prompt_text.pop(oldest, None)
            self._actor_generated_token_ids.pop(oldest, None)
        if not wait_for_prefill or normalized in self._actor_prompt_token_ids:
            self._prefill_ready.add(normalized)
            waiter = self._prewarm_events.pop(normalized, None)
            if waiter is not None:
                waiter.set()
        return True

    def register_actor_token_ids(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        *,
        prompt_text: str | None = None,
    ) -> bool:
        """Cache exact engine-native prompt token IDs and mark prefill ready."""

        if self.max_cached_bases <= 0:
            return False
        normalized = str(request_id or "").strip()
        if not normalized or not prompt_token_ids:
            return False
        ids = [int(token) for token in prompt_token_ids]
        self._actor_prompt_token_ids.pop(normalized, None)
        self._actor_prompt_token_ids[normalized] = ids
        if prompt_text is not None:
            self._actor_prompt_text[normalized] = str(prompt_text)
        self._actor_generated_token_ids.setdefault(normalized, [])
        while len(self._actor_prompt_token_ids) > self.max_cached_bases:
            oldest = next(iter(self._actor_prompt_token_ids))
            del self._actor_prompt_token_ids[oldest]
            self._actor_prompt_text.pop(oldest, None)
            self._actor_generated_token_ids.pop(oldest, None)
        self.mark_actor_prefill_ready(normalized)
        return True

    def append_actor_generated_token_ids(
        self,
        request_id: str,
        token_ids: Sequence[int],
    ) -> bool:
        """Append exact streamed Actor token IDs so forks avoid re-tokenization drift."""

        if self.max_cached_bases <= 0:
            return False
        normalized = str(request_id or "").strip()
        if not normalized or not token_ids:
            return False
        if (
            normalized not in self._actor_prompt_token_ids
            and normalized not in self._request_cache
        ):
            return False
        buf = self._actor_generated_token_ids.setdefault(normalized, [])
        cap = self.engine.capabilities.max_context_tokens or 131072
        if len(buf) < cap:
            remaining = cap - len(buf)
            buf.extend(int(token) for token in token_ids[:remaining])
        self.mark_actor_prefill_ready(normalized)
        return True

    def mark_actor_prefill_ready(self, request_id: str) -> None:
        normalized = str(request_id or "").strip()
        if not normalized:
            return
        self._prefill_ready.add(normalized)
        waiter = self._prewarm_events.pop(normalized, None)
        if waiter is not None:
            waiter.set()

    def evict_cached_base(self, request_id: str) -> None:
        self._request_cache.pop(request_id, None)
        self._actor_prompt_token_ids.pop(request_id, None)
        self._actor_prompt_text.pop(request_id, None)
        self._actor_generated_token_ids.pop(request_id, None)
        self._prefill_ready.discard(request_id)
        for key in [k for k in self._base_cache if k[0] == request_id]:
            self._base_cache.pop(key, None)
        waiter = self._prewarm_events.pop(request_id, None)
        if waiter is not None:
            waiter.set()

    async def _wait_for_prewarmed_context(
        self, request_id: str, timeout_s: float
    ) -> InferenceRequest | None:
        cached = self._request_cache.get(request_id)
        if (
            (cached is not None and request_id in self._prefill_ready)
            or timeout_s <= 0
            or self.max_cached_bases <= 0
        ):
            return cached
        event = self._prewarm_events.get(request_id)
        if event is None:
            event = asyncio.Event()
            self._prewarm_events[request_id] = event
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            pass
        finally:
            if self._prewarm_events.get(request_id) is event and not event.is_set():
                self._prewarm_events.pop(request_id, None)
        return self._request_cache.get(request_id)

    async def _cached_tokenize(self, text: str) -> tuple[int, ...]:
        if not text:
            return ()
        cached = self._token_seq_cache.get(text)
        if cached is not None:
            return cached
        encoded = self.tokenizer(text)
        if inspect.isawaitable(encoded):
            encoded = await encoded
        result = tuple(int(item) for item in encoded)
        if len(self._token_seq_cache) < 256:
            self._token_seq_cache[text] = result
        return result

    def _resolve_actor_request(
        self,
        request_id: str,
        payload: Mapping[str, Any],
        context: Mapping[str, Any],
    ) -> InferenceRequest:
        cached = self._request_cache.get(request_id)
        if not context and cached is not None:
            return cached
        actor_request = _actor_request(request_id, payload, context)
        if self.max_cached_bases > 0:
            self._request_cache.pop(request_id, None)
            self._request_cache[request_id] = actor_request
            self._prefill_ready.add(request_id)
            while len(self._request_cache) > self.max_cached_bases:
                del self._request_cache[next(iter(self._request_cache))]
        return actor_request

    async def _render_base_cached(
        self,
        actor_request: InferenceRequest,
        *,
        renderer: PromptRenderer | None,
        renderer_key: str,
    ) -> str:
        if actor_request.prompt is not None or self.max_cached_bases == 0:
            return await render_fork_base(
                actor_request, prompt_renderer=renderer
            )
        exact_prompt_text = self._actor_prompt_text.get(actor_request.request_id)
        if exact_prompt_text is not None:
            return exact_prompt_text
        cache_key = (actor_request.request_id, renderer_key)
        cached = self._base_cache.get(cache_key)
        if cached is not None and cached[0] is actor_request:
            return cached[2]
        signature = (
            actor_request.model,
            actor_request.messages,
            actor_request.tools,
        )
        if cached is not None and cached[1] == signature:
            return cached[2]
        base_prompt = await render_fork_base(
            actor_request, prompt_renderer=renderer
        )
        self._base_cache.pop(cache_key, None)
        self._base_cache[cache_key] = (actor_request, signature, base_prompt)
        while len(self._base_cache) > self.max_cached_bases:
            del self._base_cache[next(iter(self._base_cache))]
        return base_prompt

    async def run(self, payload: Mapping[str, Any]) -> DraftRequest:
        fork_started_at = time.perf_counter()
        request_id = str(payload.get("request_id") or "").strip()
        if not request_id:
            raise ValueError("request_id must not be empty")
        context = payload.get("context")
        snapshot_payload = payload.get("snapshot")
        options = payload.get("options") or {}
        if context is None:
            context = {}
        if not isinstance(context, Mapping):
            raise ValueError("context must be an object")
        if not isinstance(snapshot_payload, Mapping):
            raise ValueError("snapshot must be an object")
        if not isinstance(options, Mapping):
            raise ValueError("options must be an object")

        prefill_wait_ms = 0.0
        if not context and (
            request_id not in self._request_cache
            or request_id not in self._prefill_ready
        ):
            wait_s = self.prewarm_wait_s
            raw_wait_ms = options.get("prewarm_wait_ms")
            if isinstance(raw_wait_ms, (int, float)) and not isinstance(raw_wait_ms, bool) and raw_wait_ms > 0:
                wait_s = max(wait_s, min(4.0, float(raw_wait_ms) / 1000.0))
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
            output_chunk_count=int(
                snapshot_payload.get("output_chunk_count") or 0
            ),
            token_count=int(snapshot_payload.get("token_count") or 0),
        )
        probe_attempt = _positive_integer(
            snapshot_payload.get("attempt"),
            field="snapshot.attempt",
            fallback=1,
        )
        requested_profile, _ = _requested_profile(options)
        resolution, format_name = _resolve_protocol(
            self.profile_registry,
            profile=requested_profile,
            model_name=actor_request.model,
            format_name=options.get("draft_format"),
            chat_template=_chat_template(payload),
            default_format=self.default_format,
        )
        if not format_name:
            raise ValueError("draft_format must not be empty")
        if resolution is not None and (
            not resolution.profile.capabilities.d1
            or not resolution.profile.capabilities.d3
        ):
            raise ValueError(
                f"tool-call profile {resolution.profile.profile_id!r} "
                "does not support the D1-to-D3 fork path"
            )
        forced_prefix_value = options.get("forced_prefix")
        forced_prefix = (
            str(forced_prefix_value) if forced_prefix_value is not None else None
        )
        max_tokens = _positive_integer(
            options.get("max_tokens"), field="max_tokens", fallback=384
        )
        temperature = float(options.get("temperature", 0.0))
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        require_logprobs = bool(options.get("require_logprobs", False))
        if require_logprobs and not self.engine.capabilities.logprobs:
            raise ValueError(
                f"engine {self.engine.name!r} does not expose token logprobs"
            )
        profile_prompt_renderer = (
            self.prompt_renderers.get(resolution.profile.prompt_renderer)
            if resolution is not None
            else None
        )
        if (
            actor_request.prompt is None
            and resolution is not None
            and resolution.profile.prompt_renderer
            not in {"configured_tools", "native_tools"}
            and profile_prompt_renderer is None
        ):
            raise ValueError(
                f"tool-call profile {resolution.profile.profile_id!r} requires "
                f"prompt renderer {resolution.profile.prompt_renderer!r}"
            )
        actor_prompt_ids = (
            self._actor_prompt_token_ids.get(request_id)
            if actor_request.prompt is None
            else None
        )
        if (
            actor_prompt_ids is not None
            and self._actor_prompt_text.get(request_id) is None
            and self.token_decoder is not None
        ):
            decoded_tail = self.token_decoder(actor_prompt_ids[-24:])
            if inspect.isawaitable(decoded_tail):
                decoded_tail = await decoded_tail
            base_prompt = str(decoded_tail or "")
        else:
            renderer_key = (
                resolution.profile.prompt_renderer
                if resolution is not None and profile_prompt_renderer is not None
                else "__default__"
            )
            base_prompt = await self._render_base_cached(
                actor_request,
                renderer=profile_prompt_renderer or self.prompt_renderer,
                renderer_key=renderer_key,
            )
        continuation = self.continuation_planner.plan(
            base_prompt,
            snapshot,
            tool_format=format_name,
            forced_prefix=forced_prefix,
            profile=resolution.profile if resolution is not None else None,
        )
        raw_stop = options.get("stop")
        stop_sequences = (
            tuple(str(item) for item in raw_stop if str(item))
            if isinstance(raw_stop, (list, tuple))
            else ()
        )
        raw_max_calls = options.get("max_calls")
        max_calls = (
            _positive_integer(raw_max_calls, field="max_calls", fallback=0)
            if raw_max_calls is not None
            else None
        )
        extra: dict[str, Any] = (
            {"logprobs": True, "top_logprobs": 1} if require_logprobs else {}
        )
        close_text = (
            resolution.profile.close_text
            if resolution is not None
            else tool_call_syntax(continuation.tool_format).close
        )
        if (
            (close_text or continuation.boundary)
            and self.engine.capabilities.stop_str_in_output
        ):
            extra.setdefault("skip_special_tokens", False)
        if (
            max_calls == 1
            and not stop_sequences
            and close_text
            and self.engine.capabilities.stop_str_in_output
        ):
            stop_sequences = (close_text,)
            extra.setdefault("include_stop_str_in_output", True)
        used_exact_token_ids = False
        close_ids: tuple[int, ...] = ()
        boundary_ids: tuple[int, ...] = ()
        initial_close_pos = -1
        last_checked_actor_gen_len = 0
        if actor_prompt_ids is not None:
            gen_ids = list(self._actor_generated_token_ids.get(request_id) or ())
            last_checked_actor_gen_len = len(gen_ids)
            if continuation.reasoning_format is not None:
                envelope = next(
                    (
                        item
                        for item in self.continuation_planner.envelopes
                        if item.name == continuation.reasoning_format
                    ),
                    None,
                )
                if envelope is not None:
                    close_ids = await self._cached_tokenize(envelope.close)
            boundary_ids = await self._cached_tokenize(continuation.boundary)
            close_pos = _find_subsequence(gen_ids, close_ids) if close_ids else -1
            initial_close_pos = close_pos
            search_start = close_pos + len(close_ids) if close_pos >= 0 else 0
            if boundary_ids and (not close_ids or close_pos >= 0):
                if _find_subsequence(gen_ids[search_start:], boundary_ids) >= 0:
                    raise ControlRequestClosedError(
                        "self-speculation fork superseded by actor tool call"
                    )
            suffix_text = (
                continuation.decoder_prefix
                if close_pos >= 0
                else continuation.forced_suffix
            )
            suffix_ids = await self._cached_tokenize(suffix_text)
            extra["prompt_token_ids"] = [*actor_prompt_ids, *gen_ids, *suffix_ids]
            used_exact_token_ids = True
        elif self.prompt_token_id_renderer is not None:
            rendered_ids = self.prompt_token_id_renderer(
                actor_request,
                continuation.observed_text,
                continuation.forced_suffix,
            )
            if asyncio.iscoroutine(rendered_ids):
                rendered_ids = await rendered_ids
            if rendered_ids is not None:
                extra["prompt_token_ids"] = (
                    rendered_ids
                    if isinstance(rendered_ids, list)
                    else [int(t) for t in rendered_ids]
                )
        builder = PrefixForkBuilder(
            forced_prefix=continuation.forced_suffix,
            base_prompt=base_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop_sequences,
            extra=extra,
        )
        fork_request = await builder.build(
            actor_request,
            replace(snapshot, generated_text=continuation.observed_text),
        )
        fork_request, context_budget = await fit_request_to_context(
            self.engine, fork_request
        )
        validate_request(self.engine, fork_request)
        fork_built_at = time.perf_counter()
        decoder_name = str(options.get("decoder") or "auto").strip()
        if decoder_name == "auto" and resolution is not None:
            decoder_name = resolution.profile.parser
        decoder = self.parser_registry.decoder(
            decoder_name,
            initial_text=continuation.decoder_prefix,
        )
        effective_max_draft_tokens = min(
            _positive_integer(
                options.get("max_draft_tokens"),
                field="max_draft_tokens",
                fallback=self.max_draft_tokens,
            ),
            self.max_draft_tokens,
        )
        raw_additional_cap = options.get("additional_call_max_tokens")
        if raw_additional_cap is None:
            effective_additional_call_max_tokens = self.additional_call_max_tokens
        else:
            try:
                effective_additional_call_max_tokens = int(raw_additional_cap)
            except (TypeError, ValueError) as error:
                raise TypeError("additional_call_max_tokens must be an integer") from error
            if effective_additional_call_max_tokens < 0:
                raise ValueError("additional_call_max_tokens must be non-negative")
        if effective_additional_call_max_tokens > 0:
            effective_additional_call_max_tokens = min(
                effective_additional_call_max_tokens,
                effective_max_draft_tokens,
            )
        inner_prefix = (
            continuation.decoder_prefix[len(continuation.boundary) :].lstrip()
            if continuation.boundary
            and continuation.decoder_prefix.startswith(continuation.boundary)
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
                if used_exact_token_ids:
                    live_gen_ids = self._actor_generated_token_ids.get(request_id)
                    if live_gen_ids is None:
                        if decoded:
                            stopped_early = True
                            break
                        raise ControlRequestClosedError(
                            f"self-speculation request {request_id!r} closed"
                        )
                    if len(live_gen_ids) > last_checked_actor_gen_len:
                        last_checked_actor_gen_len = len(live_gen_ids)
                        live_close_pos = (
                            _find_subsequence(live_gen_ids, close_ids)
                            if close_ids
                            else -1
                        )
                        live_search_start = (
                            live_close_pos + len(close_ids)
                            if live_close_pos >= 0
                            else 0
                        )
                        actor_entered_boundary = bool(
                            boundary_ids
                            and (not close_ids or live_close_pos >= 0)
                            and _find_subsequence(
                                live_gen_ids[live_search_start:], boundary_ids
                            )
                            >= 0
                        )
                        actor_exited_reasoning = bool(
                            close_ids
                            and initial_close_pos < 0
                            and live_close_pos >= 0
                        )
                        if decoded:
                            if (max_calls is None or len(decoded) < max_calls) and (
                                actor_entered_boundary or actor_exited_reasoning
                            ):
                                stopped_early = True
                                break
                        elif actor_entered_boundary:
                            raise ControlRequestClosedError(
                                "self-speculation fork superseded by actor tool call"
                            )
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - fork_built_at) * 1000
                output_chunks += int(chunk.has_output)
                chunk_tokens = max(len(chunk.token_ids), len(chunk.logprobs))
                decoded_tokens += chunk_tokens
                logprob_tokens.extend(chunk.logprobs)
                if chunk.finish_reason is not None:
                    stream_finished = True
                cache_read_tokens = max(
                    cache_read_tokens,
                    int(chunk.usage.get("cache_read_tokens", 0)),
                )
                if chunk.usage.get("prompt_tokens") is not None:
                    reported_prompt_tokens = int(chunk.usage["prompt_tokens"])
                newly_decoded = decoder.feed(chunk)
                if newly_decoded:
                    decoded.extend(newly_decoded)
                    decoded_logprob_count = len(logprob_tokens)
                    last_raw = newly_decoded[-1].raw or ""
                    buf = getattr(decoder, "buffer", "")
                    if last_raw and buf:
                        end_pos = buf.rfind(last_raw)
                        trailing_after_call = (
                            buf[end_pos + len(last_raw) :] if end_pos >= 0 else ""
                        )
                    else:
                        trailing_after_call = ""
                    trailing_tokens = 0
                elif decoded:
                    trailing_after_call += chunk.text
                    trailing_tokens += max(1, chunk_tokens)
                if (
                    decoded
                    and not stream_finished
                    and (self.cache_policy != "required" or cache_read_tokens > 0)
                ):
                    reached_max_calls = (
                        max_calls is not None
                        and len(decoded) >= max_calls
                        and (
                            not close_text
                            or close_text in chunk.text
                            or close_text in trailing_after_call
                            or trailing_tokens >= 3
                        )
                    )
                    exceeded_additional_call_budget = (
                        effective_additional_call_max_tokens > 0
                        and (max_calls is None or len(decoded) < max_calls)
                        and trailing_tokens >= effective_additional_call_max_tokens
                    )
                    if (
                        reached_max_calls
                        or exceeded_additional_call_budget
                        or decoded_tokens >= effective_max_draft_tokens
                        or _trailing_exited_tool_calls(
                            trailing_after_call,
                            continuation.boundary,
                            close_text,
                            inner_prefix,
                        )
                    ):
                        stopped_early = True
                        break
            if not stopped_early:
                tail_decoded = decoder.finish()
                if tail_decoded:
                    decoded.extend(tail_decoded)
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
            self.engine,
            self.cache_policy,
            reused_tokens=cache_read_tokens,
            prompt_tokens=(
                context_budget.prompt_tokens
                if context_budget is not None
                else reported_prompt_tokens
            ),
        )

        boundary_text = str(
            options.get("draft_boundary") or continuation.boundary
        )
        if boundary_text != continuation.boundary:
            raise ValueError(
                "draft_boundary must match the selected tool-call format: "
                f"expected {continuation.boundary!r}"
            )
        calls = _coerce_tool_call_arguments(
            decoded,
            actor_request.tools,
            format_name=format_name,
        )
        draft_builder = ToolCallDraftBuilder(
            formatter=(
                self.formatter_registry.formatter(format_name)
                if resolution is not None
                else format_tool_call_draft
            ),
            tokenizer=self.tokenizer,
            boundary_resolver=lambda _: DraftBoundary(text=boundary_text),
            max_draft_tokens=effective_max_draft_tokens,
        )
        candidate_id = "self:" + hashlib.sha256(
            json.dumps(
                [(call.name, call.arguments) for call in calls],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=repr,
            ).encode("utf-8")
        ).hexdigest()[:16]
        fork_completed_at = time.perf_counter()
        logprob_values = [
            token.logprob
            for token in logprob_tokens
            if token.logprob is not None and math.isfinite(token.logprob)
        ]
        logprob_tuple = tuple(logprob_tokens)
        logprob_observation = (
            {
                "token_count": len(logprob_values),
                "mean": sum(logprob_values) / len(logprob_values),
                "minimum": min(logprob_values),
                "tool_name": _tool_name_logprobs(logprob_tuple, calls),
                **(
                    {"per_call": _per_call_logprobs(logprob_tuple, calls)}
                    if len(calls) > 1
                    else {}
                ),
            }
            if logprob_values
            else {"token_count": 0}
        )
        return await draft_builder.build_for_request(
            calls,
            request_id=request_id,
            metadata={
                "candidate_id": candidate_id,
                "candidate_index": "self",
                "sources": ("self-speculation",),
                "fork_request_id": fork_request.request_id,
                **(
                    {"profile": resolution.to_mapping()}
                    if resolution is not None
                    else {}
                ),
                "fork": {
                    "prefill_wait_ms": prefill_wait_ms,
                    "build_ms": (fork_built_at - build_started_at) * 1000,
                    "decode_ms": (fork_completed_at - fork_built_at) * 1000,
                    "total_ms": (fork_completed_at - fork_started_at) * 1000,
                    "first_chunk_ms": first_chunk_ms,
                    "output_chunks": output_chunks,
                    "decoded_tokens": decoded_tokens,
                    "exact_token_ids": used_exact_token_ids,
                    "logprobs": logprob_observation,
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
                        "reconstructed_transition": (
                            continuation.reconstructed_transition
                        ),
                    },
                    **(
                        {"profile": resolution.to_mapping()}
                        if resolution is not None
                        else {}
                    ),
                    **(
                        {
                            "context_budget": {
                                "prompt_tokens": context_budget.prompt_tokens,
                                "max_context_tokens": context_budget.max_context_tokens,
                                "max_output_tokens": context_budget.max_output_tokens,
                            }
                        }
                        if context_budget is not None
                        else {}
                    ),
                },
            },
        )


def _find_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    first = needle[0]
    width = len(needle)
    limit = len(haystack) - width + 1
    needle_list = list(needle)
    haystack_list = haystack if isinstance(haystack, list) else list(haystack)
    idx = 0
    while idx < limit:
        try:
            pos = haystack_list.index(first, idx, limit)
        except ValueError:
            return -1
        if haystack_list[pos : pos + width] == needle_list:
            return pos
        idx = pos + 1
    return -1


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
    if not closed and inner_prefix:
        if rest.startswith(inner_prefix) or inner_prefix.startswith(rest):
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
    """Resolve a Profile while preserving legacy custom-format extensions."""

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

    fallback_format = default_format.strip().lower()
    try:
        resolution = registry.resolve(format_name=fallback_format)
        return resolution, resolution.profile.formatter
    except ProfileResolutionError:
        return None, fallback_format


def _requested_profile(payload: Mapping[str, Any]) -> tuple[str | None, bool]:
    for field_name in ("actor_profile", "profile"):
        if field_name not in payload:
            continue
        value = payload[field_name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        return value, True
    return None, False


def _chat_template(payload: Mapping[str, Any]) -> str | None:
    model_payload = payload.get("model") or {}
    if isinstance(model_payload, Mapping):
        value = model_payload.get("chat_template")
        if value is not None and str(value).strip():
            return str(value)
    context = payload.get("context") or {}
    if isinstance(context, Mapping):
        provider_payload = context.get("provider_payload") or {}
        if isinstance(provider_payload, Mapping):
            value = provider_payload.get("chat_template")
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

    def register_actor_context(
        self,
        request_id: str,
        provider_payload: Mapping[str, Any],
        *,
        wait_for_prefill: bool = False,
    ) -> bool:
        """Cache an actor's provider payload so the first fork can omit context."""

        if self.fork_runner is None:
            return False
        normalized = str(request_id or "").strip()
        if not normalized or normalized in self._closed_requests:
            return False
        return self.fork_runner.register_actor_context(
            normalized, provider_payload, wait_for_prefill=wait_for_prefill
        )

    def register_actor_token_ids(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        *,
        prompt_text: str | None = None,
    ) -> bool:
        """Cache exact engine-native prompt token IDs and mark prefill ready."""

        if self.fork_runner is None:
            return False
        normalized = str(request_id or "").strip()
        if not normalized or normalized in self._closed_requests:
            return False
        return self.fork_runner.register_actor_token_ids(
            normalized, prompt_token_ids, prompt_text=prompt_text
        )

    def append_actor_generated_token_ids(
        self,
        request_id: str,
        token_ids: Sequence[int],
    ) -> bool:
        """Append exact streamed Actor token IDs for drift-free prefix forks."""

        if self.fork_runner is None:
            return False
        normalized = str(request_id or "").strip()
        if not normalized or normalized in self._closed_requests:
            return False
        return self.fork_runner.append_actor_generated_token_ids(
            normalized, token_ids
        )

    def mark_actor_prefill_ready(self, request_id: str) -> None:
        if self.fork_runner is None:
            return
        normalized = str(request_id or "").strip()
        if normalized:
            self.fork_runner.mark_actor_prefill_ready(normalized)

    async def submit_candidates(
        self, payload: Mapping[str, Any]
    ) -> DraftReceipt:
        request_id = _payload_request_id(payload)
        state = await self._state_for(request_id)
        bundle = await self.candidate_builder.build(payload)
        async with state.lock:
            self._ensure_open(request_id, state)
            state.external = bundle
            combined = self._combined(
                bundle.request_id, state, include_prior_self=True
            )
            observed = (
                self._combined(
                    bundle.request_id, state, include_prior_self=False
                )
                if state.prior_self_drafts
                else combined
            )
            reg_key = _bundle_registration_key(combined)
            if (
                state.last_submitted_key == reg_key
                and state.last_submitted_receipt is not None
                and state.last_submitted_receipt.registered
            ):
                receipt = state.last_submitted_receipt
            else:
                try:
                    receipt = await self.feedback.submit(combined)
                except Exception as error:
                    if not _is_request_not_active_error(error):
                        raise
                    draft_tokens = max(
                        (len(item.token_ids) for item in combined.drafts),
                        default=0,
                    )
                    receipt = DraftReceipt(
                        request_id=combined.request_id,
                        registered=False,
                        draft_token_count=draft_tokens,
                        details={"d3_skipped": "request_not_active"},
                    )
                if receipt.registered:
                    state.last_submitted_key = reg_key
                    state.last_submitted_receipt = receipt
            return _receipt_with_bundle_observation(receipt, observed)

    async def fork(self, payload: Mapping[str, Any]) -> DraftReceipt:
        if self.fork_runner is None:
            raise RuntimeError("sidecar fork runner is not configured")
        request_id = _payload_request_id(payload)
        snapshot_payload = payload.get("snapshot")
        attempt = (
            _positive_integer(
                snapshot_payload.get("attempt"),
                field="snapshot.attempt",
                fallback=1,
            )
            if isinstance(snapshot_payload, Mapping)
            else 1
        )
        state = await self._state_for(request_id)
        if attempt < state.latest_fork_attempt:
            raise ControlRequestClosedError(
                f"self-speculation fork attempt {attempt} for {request_id!r} "
                f"was superseded by attempt {state.latest_fork_attempt}"
            )
        state.latest_fork_attempt = attempt
        for previous in tuple(state.active_forks):
            if not previous.done():
                state.superseded_forks.add(previous)
                previous.cancel()
        fork_task: asyncio.Task[DraftRequest] = asyncio.create_task(
            self.fork_runner.run(payload)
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
                    f"self-speculation fork attempt {attempt} for {request_id!r} "
                    f"was superseded by attempt {state.latest_fork_attempt}"
                )
            if self._max_self_drafts > 1:
                new_identity = _draft_identity(draft)
                prior = [
                    item
                    for item in state.prior_self_drafts
                    if _draft_identity(item) != new_identity
                ]
                if (
                    state.self_draft is not None
                    and _draft_identity(state.self_draft) != new_identity
                ):
                    prior.insert(0, state.self_draft)
                state.prior_self_drafts = prior[: self._max_self_drafts - 1]
            state.self_draft = draft
            combined = self._combined(
                draft.request_id,
                state,
                wait_for_active=False,
                include_prior_self=True,
            )
            observed = (
                self._combined(
                    draft.request_id,
                    state,
                    wait_for_active=False,
                    include_prior_self=False,
                )
                if state.prior_self_drafts
                else combined
            )
            reg_key = _bundle_registration_key(combined)
            options = payload.get("options")
            async_feedback = isinstance(options, Mapping) and bool(
                options.get("async_feedback", False)
            )
            if (
                state.last_submitted_key == reg_key
                and state.last_submitted_receipt is not None
                and state.last_submitted_receipt.registered
            ):
                receipt = state.last_submitted_receipt
            elif async_feedback:
                self._schedule_background_feedback(
                    request_id, state, combined, reg_key, attempt
                )
                receipt = DraftReceipt(
                    request_id=draft.request_id,
                    registered=False,
                    draft_token_count=len(draft.token_ids),
                    details={"d3_async": True},
                )
            else:
                try:
                    receipt = await self.feedback.submit(combined)
                except Exception as error:
                    if not _is_request_not_active_error(error):
                        raise
                    receipt = DraftReceipt(
                        request_id=draft.request_id,
                        registered=False,
                        draft_token_count=len(draft.token_ids),
                        details={"d3_skipped": "request_not_active"},
                    )
                if receipt.registered:
                    state.last_submitted_key = reg_key
                    state.last_submitted_receipt = receipt
            return _receipt_with_bundle_observation(receipt, observed)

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
            except (asyncio.CancelledError, ControlRequestClosedError):
                return
            except Exception as error:
                if _is_request_not_active_error(error):
                    return
                return

        task = asyncio.create_task(_run())
        state.pending_feedback_tasks.add(task)
        task.add_done_callback(state.pending_feedback_tasks.discard)

    async def clear(
        self, request_id: str
    ) -> DraftVerificationOutcome | None:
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
        if state is not None:
            async with state.lock:
                return await self.feedback.clear(request_id)
        return await self.feedback.clear(request_id)

    async def _state_for(self, request_id: str) -> _ControlState:
        async with self._states_lock:
            if request_id in self._closed_requests:
                raise ControlRequestClosedError(
                    f"self-speculation request {request_id!r} is already cleared"
                )
            return self._states.setdefault(request_id, _ControlState())

    def _ensure_open(self, request_id: str, state: _ControlState) -> None:
        if state.closed or self._states.get(request_id) is not state:
            raise ControlRequestClosedError(
                f"self-speculation request {request_id!r} is already cleared"
            )

    @staticmethod
    def _combined(
        request_id: str,
        state: _ControlState,
        *,
        wait_for_active: bool = True,
        include_prior_self: bool = False,
    ) -> DraftBundle:
        drafts = list(state.external.drafts if state.external is not None else ())
        if state.self_draft is not None:
            drafts.append(state.self_draft)
        if include_prior_self and state.prior_self_drafts:
            drafts.extend(state.prior_self_drafts)
        distinct: list[DraftRequest] = []
        positions: dict[tuple[object, ...], int] = {}
        for draft in drafts:
            identity = _draft_identity(draft)
            position = positions.get(identity)
            if position is None:
                positions[identity] = len(distinct)
                distinct.append(draft)
            else:
                distinct[position] = _merge_draft_metadata(
                    distinct[position], draft
                )
        metadata: dict[str, Any] = {"sources": "unified"}
        if not wait_for_active:
            metadata["wait_for_active"] = False
        return DraftBundle(
            request_id=request_id,
            drafts=tuple(distinct),
            metadata=metadata,
        )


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
        from fastapi import HTTPException
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "control-plane routes require: pip install 'self-speculation[server]'"
        ) from error

    def receipt_payload(receipt: DraftReceipt) -> dict[str, Any]:
        return {
            "request_id": receipt.request_id,
            "registered": receipt.registered,
            "draft_token_count": receipt.draft_token_count,
            "accepted_token_count": receipt.accepted_token_count,
            "details": dict(receipt.details),
        }

    async def candidates(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return receipt_payload(await control_plane.submit_candidates(payload))
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ControlRequestClosedError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    async def fork(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return receipt_payload(await control_plane.fork(payload))
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ControlRequestClosedError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    async def clear(payload: dict[str, Any]) -> dict[str, Any]:
        request_id = str(payload.get("request_id") or "")
        try:
            verification = await control_plane.clear(request_id)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return {
            "status": "cleared",
            "request_id": request_id,
            **(
                {"verification": verification.to_mapping()}
                if verification is not None
                else {}
            ),
        }

    async def capabilities() -> dict[str, Any]:
        runner = control_plane.fork_runner
        return {
            "capabilities": {
                "fork": runner is not None,
                "candidates": True,
                "logprobs": bool(
                    runner is not None and runner.engine.capabilities.logprobs
                ),
                "provider": bool(provider),
            },
            "cached_context": bool(
                runner is not None and runner.max_cached_bases > 0
            ),
            "prewarmed_context": bool(
                prewarmed_context
                and runner is not None
                and runner.max_cached_bases > 0
            ),
        }

    add_api_route(prefix + "/candidates", candidates, methods=["POST"])
    add_api_route(prefix + "/fork", fork, methods=["POST"])
    add_api_route(prefix + "/clear", clear, methods=["POST"])
    add_api_route(prefix + "/capabilities", capabilities, methods=["GET"])
    setattr(state, marker, True)
    return True


def _actor_request(
    request_id: str,
    payload: Mapping[str, Any],
    context: Mapping[str, Any],
) -> InferenceRequest:
    model_payload = payload.get("model") or {}
    if not isinstance(model_payload, Mapping):
        raise ValueError("model must be an object")
    model = str(model_payload.get("id") or "").strip() or None
    provider_payload = context.get("provider_payload") or {}
    if not isinstance(provider_payload, Mapping):
        raise ValueError("context.provider_payload must be an object")
    provider_model = str(provider_payload.get("model") or "").strip()
    if provider_model:
        model = provider_model
    prompt = context.get("prompt")
    if prompt is None:
        prompt = provider_payload.get("prompt")
    if prompt is not None:
        return InferenceRequest(
            prompt=str(prompt),
            model=model,
            request_id=request_id,
        )
    raw_messages = provider_payload.get("messages", context.get("messages")) or []
    if not isinstance(raw_messages, list):
        raise ValueError("context.messages must be an array")
    messages = list(raw_messages)
    system_prompt = str(context.get("system_prompt") or "")
    if system_prompt and not provider_payload.get("messages"):
        messages.insert(0, {"role": "system", "content": system_prompt})
    raw_tools = provider_payload.get("tools", context.get("tools")) or []
    if not isinstance(raw_tools, list):
        raise ValueError("context.tools must be an array")
    return InferenceRequest(
        messages=tuple(messages),
        model=model,
        tools=tuple(raw_tools),
        request_id=request_id,
    )


def _is_request_not_active_error(error: Exception) -> bool:
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 409:
        return True
    return type(error).__name__ == "VLLMRequestNotActiveError"


def _payload_request_id(payload: Mapping[str, Any]) -> str:
    request_id = str(payload.get("request_id") or "").strip()
    if not request_id:
        raise ValueError("request_id must not be empty")
    return request_id


def _draft_identity(draft: DraftRequest) -> tuple[object, ...]:
    boundary = draft.boundary
    return (
        ("text", draft.text)
        if draft.text
        else ("tokens", draft.token_ids),
        (
            ("text", boundary.text)
            if boundary is not None and boundary.text
            else (
                "tokens",
                boundary.token_ids if boundary is not None else (),
            )
        ),
    )


def _metadata_array(value: Any) -> tuple[Any, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return ()


def _unique_metadata(values: tuple[Any, ...]) -> tuple[Any, ...]:
    unique: list[Any] = []
    seen: set[str] = set()
    for value in values:
        key = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=repr,
        )
        if key not in seen:
            seen.add(key)
            unique.append(value)
    return tuple(unique)


def _merge_draft_metadata(
    primary: DraftRequest, duplicate: DraftRequest
) -> DraftRequest:
    sources = tuple(
        sorted(
            {
                str(source)
                for source in (
                    *_metadata_array(primary.metadata.get("sources")),
                    *_metadata_array(duplicate.metadata.get("sources")),
                )
                if str(source)
            }
        )
    )
    provenance = _unique_metadata(
        _metadata_array(primary.metadata.get("provenance"))
        + _metadata_array(duplicate.metadata.get("provenance"))
    )
    candidate_ids = _unique_metadata(
        tuple(
            candidate_id
            for candidate_id in (
                primary.metadata.get("candidate_id"),
                duplicate.metadata.get("candidate_id"),
            )
            if candidate_id is not None
        )
        + _metadata_array(primary.metadata.get("candidate_ids"))
        + _metadata_array(duplicate.metadata.get("candidate_ids"))
    )
    metadata = {
        **dict(primary.metadata),
        "sources": sources,
        "source_count": len(sources),
        "candidate_ids": candidate_ids,
    }
    if provenance:
        metadata["provenance"] = provenance
    action_identities = _unique_metadata(
        tuple(
            identity
            for identity in (
                primary.metadata.get("action_identity"),
                duplicate.metadata.get("action_identity"),
            )
            if identity is not None
        )
        + _metadata_array(primary.metadata.get("action_identities"))
        + _metadata_array(duplicate.metadata.get("action_identities"))
    )
    if action_identities:
        metadata["action_identities"] = action_identities
    fork = duplicate.metadata.get("fork") or primary.metadata.get("fork")
    if isinstance(fork, Mapping):
        metadata["fork"] = dict(fork)
    return replace(primary, metadata=metadata)


def _receipt_with_bundle_observation(
    receipt: DraftReceipt, bundle: DraftBundle
) -> DraftReceipt:
    """Attach bounded, JSON-safe candidate diagnostics without changing feedback."""

    candidates = tuple(_draft_observation(draft) for draft in bundle.drafts)
    return replace(
        receipt,
        details={
            **dict(receipt.details),
            "bundle": {
                "candidate_count": len(candidates),
                "candidates": candidates,
            },
        },
    )


def _draft_observation(draft: DraftRequest) -> dict[str, Any]:
    metadata = draft.metadata
    candidate_id = metadata.get("candidate_id")
    candidate_ids = _unique_metadata(
        tuple(value for value in (candidate_id,) if value is not None)
        + _metadata_array(metadata.get("candidate_ids"))
    )
    observation: dict[str, Any] = {
        "candidate_ids": candidate_ids,
        "sources": _metadata_array(metadata.get("sources")),
        "draft_token_count": len(draft.token_ids),
        "tool_calls": tuple(
            {
                "name": call.name,
                "arguments": call.arguments,
                "index": call.index,
                "format": call.format,
                **({"call_id": call.call_id} if call.call_id is not None else {}),
            }
            for call in draft.tool_calls
        ),
    }
    provenance = _metadata_array(metadata.get("provenance"))
    if provenance:
        observation["provenance"] = provenance
    score = metadata.get("score")
    if isinstance(score, Mapping):
        observation["score"] = dict(score)
    profile = metadata.get("profile")
    if isinstance(profile, Mapping):
        observation["profile"] = dict(profile)
    action_identities = _unique_metadata(
        tuple(
            identity
            for identity in (metadata.get("action_identity"),)
            if identity is not None
        )
        + _metadata_array(metadata.get("action_identities"))
    )
    if action_identities:
        observation["action_identities"] = action_identities
    fork = metadata.get("fork")
    if isinstance(fork, Mapping):
        observation["fork"] = dict(fork)
    return observation


__all__ = [
    "CandidateBundleBuilder",
    "ControlRequestClosedError",
    "SelfSpeculationControlPlane",
    "SnapshotForkRunner",
    "install_self_speculation_routes",
]
