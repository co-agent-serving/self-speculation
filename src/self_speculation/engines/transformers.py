"""In-process Hugging Face Transformers streaming adapter."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import threading
import types
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any

from ..drafts import BoundaryDraftStore, DraftBundle, DraftReceipt, DraftVerificationOutcome
from ..models import EngineCapabilities, InferenceRequest, StreamChunk
from .transformers_cache import TransformersPrefixCache


TransformersPromptRenderer = Callable[[InferenceRequest], str | Awaitable[str]]
TransformersDraftRequestPredicate = Callable[[InferenceRequest], bool]

_MODEL_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_MODEL_LOCKS_GUARD = threading.Lock()
_FALLBACK_MODEL_LOCK = threading.RLock()


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _transformers() -> tuple[Any, Any, Any]:
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("TransformersEngine requires: pip install 'self-speculation[transformers]'") from error
    return (StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer)


def _torch() -> Any:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError("Transformers draft injection requires: pip install 'self-speculation[transformers]'") from error
    return torch


def _model_lock(model: Any) -> threading.RLock:
    try:
        with _MODEL_LOCKS_GUARD:
            if (lock := _MODEL_LOCKS.get(model)) is None:
                lock = _MODEL_LOCKS[model] = threading.RLock()
            return lock
    except TypeError:
        return _FALLBACK_MODEL_LOCK


class TransformersBoundaryCandidateGenerator:
    """Offer request-scoped boundary drafts to Transformers assisted decoding."""

    requires_model_outputs = False

    def __init__(
        self,
        store: BoundaryDraftStore,
        request_id: str,
        *,
        max_tokens: int,
        prefix_token_ids: tuple[int, ...] = (),
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.store = store
        self.request_id = request_id
        self.max_tokens = max_tokens
        self.prefix_token_ids = prefix_token_ids
        self.proposal_count = self.proposed_tokens = self.accepted_tokens = self._last_candidate_length = 0
        self._cached_tail: list[int] = []

    def get_candidates(self, input_ids: Any, **kwargs: Any) -> tuple[Any, None]:
        del kwargs
        if len(input_ids.shape) != 2 or int(input_ids.shape[0]) != 1:
            raise ValueError("Transformers boundary drafts require batch size 1 token IDs")
        if not self.store.has_request(self.request_id):
            self._last_candidate_length = 0
            return input_ids, None
        cur_len = int(input_ids.shape[1])
        if cur_len < len(self._cached_tail):
            self._cached_tail.clear()
        if cur_len > len(self._cached_tail):
            self._cached_tail.extend(input_ids[0, len(self._cached_tail) : cur_len].tolist())
        prefix_len = len(self.prefix_token_ids)
        proposal = self.store.offer(
            self.request_id,
            self._cached_tail,
            sequence_length=prefix_len + cur_len,
            max_tokens=self.max_tokens,
            prompt_offset=prefix_len,
        )
        if proposal is None:
            self._last_candidate_length = 0
            return input_ids, None
        torch = _torch()
        candidate = torch.tensor([proposal.token_ids], dtype=input_ids.dtype).to(
            device=input_ids.device, non_blocking=True
        )
        self._last_candidate_length = len(proposal.token_ids)
        self.proposal_count += 1
        self.proposed_tokens += self._last_candidate_length
        return torch.cat((input_ids, candidate), dim=-1), None

    def update_candidate_strategy(self, input_ids: Any, scores: Any, num_matches: Any) -> None:
        del input_ids, scores
        accepted = max(0, min(int(num_matches), self._last_candidate_length))
        self.accepted_tokens += accepted
        if self._last_candidate_length:
            self.store.observe_acceptance(self.request_id, accepted)
        self._last_candidate_length = 0


def _boundary_assisted_generate(
    model: Any,
    input_ids: Any,
    logits_processor: Any,
    stopping_criteria: Any,
    generation_config: Any,
    draft_candidate_generator: TransformersBoundaryCandidateGenerator,
    self_speculation_streamer: Any = None,
    synced_gpus: bool = False,
    inputs_tensor: Any = None,
    **model_kwargs: Any,
) -> Any:
    """Run Transformers' target verifier with an external candidate source."""
    if not bool(getattr(generation_config, "use_cache", False)):
        raise ValueError("Transformers draft injection requires use_cache=True")
    if int(getattr(generation_config, "num_beams", 1)) != 1:
        raise ValueError("Transformers draft injection does not support beam search")
    if int(getattr(generation_config, "num_return_sequences", 1)) != 1:
        raise ValueError("Transformers draft injection requires num_return_sequences=1")
    with _model_lock(model):
        attrs = getattr(model, "__dict__", {})
        had_getter = "_get_candidate_generator" in attrs
        prev_getter = attrs.get("_get_candidate_generator")
        model._get_candidate_generator = types.MethodType(lambda _m, **_kw: draft_candidate_generator, model)
        try:
            return model._assisted_decoding(
                input_ids,
                logits_processor=logits_processor,
                stopping_criteria=stopping_criteria,
                generation_config=generation_config,
                synced_gpus=synced_gpus,
                streamer=self_speculation_streamer,
                inputs_tensor=inputs_tensor,
                **model_kwargs,
            )
        finally:
            if had_getter:
                model._get_candidate_generator = prev_getter
            else:
                delattr(model, "_get_candidate_generator")


def _flatten_token_ids(value: Any) -> tuple[int, ...]:
    raw = value.tolist() if hasattr(value, "tolist") else value
    if raw and isinstance(raw[0], list):
        if len(raw) != 1:
            raise ValueError("TransformersEngine only supports batch size 1")
        raw = raw[0]
    return tuple(int(t) for t in raw)


def _make_streamer(tokenizer: Any, *, skip_special_tokens: bool, clean_up_tokenization_spaces: bool) -> Any:
    _, _, TextIteratorStreamer = _transformers()

    class ChunkStreamer(TextIteratorStreamer):
        def __init__(self) -> None:
            super().__init__(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            )
            self._pending_token_ids: list[int] = []
            self._end_lock = threading.Lock()
            self._ended = False

        def put(self, value: Any) -> None:
            if not (self.skip_prompt and self.next_tokens_are_prompt):
                self._pending_token_ids.extend(_flatten_token_ids(value))
            super().put(value)

        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            if text or (stream_end and self._pending_token_ids):
                self.text_queue.put(StreamChunk(text=text, token_ids=tuple(self._pending_token_ids)), timeout=self.timeout)
                self._pending_token_ids.clear()
            if stream_end:
                self.text_queue.put(self.stop_signal, timeout=self.timeout)

        def end(self) -> None:
            with self._end_lock:
                if not self._ended:
                    self._ended = True
                    super().end()

    return ChunkStreamer()


def _shape_length(value: Any) -> int:
    shape = getattr(value, "shape", ())
    if not shape:
        raise TypeError("tokenizer input_ids must expose a shape")
    return int(shape[-1])


def _to_device(inputs: Any, device: Any) -> Any:
    if device is None:
        return inputs
    if (move := getattr(inputs, "to", None)) is not None:
        return move(device)
    if not isinstance(inputs, Mapping):
        raise TypeError("tokenizer output must be a mapping or expose to(device)")
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}


def _slice_inputs(
    inputs: Mapping[str, Any], start: int = 0, end: int | None = None, *, full_attention_mask: bool = False
) -> dict[str, Any]:
    length = _shape_length(inputs["input_ids"])
    return {
        k: (
            v
            if not (shape := getattr(v, "shape", ()))
            or int(shape[-1]) != length
            or (k == "attention_mask" and full_attention_mask)
            else v[..., start:end]
        )
        for k, v in inputs.items()
    }


class TransformersEngine:
    """Stream an in-process Transformers ``generate`` call."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        prompt_renderer: TransformersPromptRenderer | None = None,
        generation_kwargs: Mapping[str, Any] | None = None,
        add_special_tokens: bool = True,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
        draft_store: BoundaryDraftStore | None = None,
        max_draft_tokens: int = 28,
        draft_request_predicate: TransformersDraftRequestPredicate | None = None,
        prefix_cache: TransformersPrefixCache | None = None,
        model_identity: str | None = None,
        max_context_tokens: int | None = None,
        name: str = "transformers",
    ) -> None:
        if model is None:
            raise ValueError("model is required")
        if tokenizer is None:
            raise ValueError("tokenizer is required")
        if max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")
        if prefix_cache is not None and model_identity != prefix_cache.model_identity:
            raise ValueError("model_identity must match the shared TransformersPrefixCache")
        self.model, self.tokenizer = model, tokenizer
        self.prompt_renderer = prompt_renderer
        self.generation_kwargs = dict(generation_kwargs or {})
        self.add_special_tokens = add_special_tokens
        self.skip_special_tokens = skip_special_tokens
        self.clean_up_tokenization_spaces = clean_up_tokenization_spaces
        self.draft_store = draft_store
        self.max_draft_tokens = max_draft_tokens
        self.draft_request_predicate = draft_request_predicate or (lambda r: r.parent_request_id is None)
        self.prefix_cache = prefix_cache
        self.name = name
        if max_context_tokens is None and (cfg := getattr(model, "config", None)) is not None:
            max_context_tokens = next(
                (int(v) for k in ("max_position_embeddings", "n_positions", "n_ctx") if (v := getattr(cfg, k, None)) is not None and int(v) > 0),
                None,
            )
        self.capabilities = EngineCapabilities(
            prompt=True,
            chat=True,
            token_ids=True,
            prefix_cache=prefix_cache is not None,
            cache_read_reporting=prefix_cache is not None,
            draft_feedback=draft_store is not None,
            max_context_tokens=max_context_tokens,
        )

    async def render_prompt(self, request: InferenceRequest) -> str:
        if request.prompt is not None:
            return request.prompt
        if self.prompt_renderer is not None:
            rendered = await _resolve(self.prompt_renderer(request))
        else:
            apply_template = getattr(self.tokenizer, "apply_chat_template", None)
            if apply_template is None:
                raise ValueError("chat requests require tokenizer.apply_chat_template or prompt_renderer")
            opts: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if request.tools:
                opts["tools"] = [dict(tool) for tool in request.tools]
            rendered = apply_template([dict(m) for m in request.messages], **opts)
        if not isinstance(rendered, str):
            raise TypeError("Transformers prompt renderer must return a string")
        return rendered

    def _encode(self, text: str, *, add_special_tokens: bool) -> tuple[int, ...]:
        encode = getattr(self.tokenizer, "encode", None)
        encoded = (
            self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
            if encode is None
            else encode(text, add_special_tokens=add_special_tokens)
        )
        return _flatten_token_ids(encoded)

    def tokenize_text(self, text: str) -> tuple[int, ...]:
        return self._encode(text, add_special_tokens=self.add_special_tokens)

    def tokenize_continuation(self, text: str) -> tuple[int, ...]:
        return self._encode(text, add_special_tokens=False)

    async def prompt_token_count(self, request: InferenceRequest) -> int:
        return len(self.tokenize_text(await self.render_prompt(request)))

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        if self.draft_store is None:
            raise RuntimeError("TransformersEngine has no configured draft_store")
        return self.draft_store.register_bundle(bundle)

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        if self.prefix_cache is not None:
            self.prefix_cache.clear(request_id)
        return None if self.draft_store is None else self.draft_store.take_outcome(request_id)

    def _request_generation_kwargs(self, request: InferenceRequest) -> dict[str, Any]:
        nested = request.extra.get("generate_kwargs") or {}
        if not isinstance(nested, Mapping):
            raise TypeError("extra['generate_kwargs'] must be a mapping")
        options = {**self.generation_kwargs, **dict(nested)}
        if request.max_tokens is not None:
            options.setdefault("max_new_tokens", request.max_tokens)
        if request.temperature is not None:
            if request.temperature <= 0:
                options.setdefault("do_sample", False)
                options.pop("temperature", None)
            else:
                options.setdefault("do_sample", True)
                options.setdefault("temperature", request.temperature)
        if request.stop:
            options.setdefault("stop_strings", list(request.stop))
            options.setdefault("tokenizer", self.tokenizer)
        return options

    async def _inputs(self, prompt: str) -> Any:
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=self.add_special_tokens)
        if not isinstance(inputs, Mapping) and not hasattr(inputs, "to"):
            raise TypeError("tokenizer must return a mapping or BatchEncoding")
        return _to_device(inputs, getattr(self.model, "device", None))

    def _prefill(self, inputs: Mapping[str, Any]) -> Any:
        with _torch().no_grad():
            output = self.model(**dict(inputs), use_cache=True, return_dict=True)
        if (past := getattr(output, "past_key_values", None)) is None:
            raise ValueError("model forward did not return past_key_values")
        return past

    async def _cached_inputs(
        self, request: InferenceRequest, inputs: Mapping[str, Any]
    ) -> tuple[dict[str, Any], int, tuple[int, ...]]:
        if self.prefix_cache is None:
            return dict(inputs), 0, ()
        token_ids = _flatten_token_ids(inputs["input_ids"])
        owner = request.parent_request_id or request.request_id
        state = self.prefix_cache.fork(owner, token_ids)
        if state is None and request.parent_request_id is None and len(token_ids) > 1:
            prefix_length = len(token_ids) - 1
            past = await asyncio.to_thread(self._prefill, _slice_inputs(inputs, end=prefix_length))
            self.prefix_cache.put(request.request_id, token_ids[:prefix_length], past)
            state = self.prefix_cache.fork(request.request_id, token_ids)
        if state is None:
            return dict(inputs), 0, ()
        reused = len(state.token_ids)
        remaining = _slice_inputs(inputs, start=reused, full_attention_mask=True)
        if _shape_length(remaining["input_ids"]) == 0:
            raise ValueError("cached prefix must leave at least one input token")
        remaining["past_key_values"] = state.past_key_values
        return remaining, reused, state.token_ids

    async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
        StoppingCriteria, StoppingCriteriaList, _ = _transformers()
        full_inputs = await self._inputs(await self.render_prompt(request))
        prompt_tokens = _shape_length(full_inputs["input_ids"])
        inputs, cache_read_tokens, cached_prefix_ids = await self._cached_inputs(request, full_inputs)
        generation_input_tokens = _shape_length(inputs["input_ids"])
        stop_event = threading.Event()

        class StopOnCancellation(StoppingCriteria):
            def __call__(self, *args: Any, **kwargs: Any) -> bool:
                return stop_event.is_set()

        options = self._request_generation_kwargs(request)
        if self.draft_store is not None and self.draft_request_predicate(request):
            if "custom_generate" in options:
                raise ValueError("generate_kwargs['custom_generate'] conflicts with draft injection")
            if options.get("use_cache") is False:
                raise ValueError("Transformers draft injection requires use_cache=True")
            options.setdefault("use_cache", True)
            options["custom_generate"] = _boundary_assisted_generate
            options["draft_candidate_generator"] = TransformersBoundaryCandidateGenerator(
                self.draft_store, request.request_id, max_tokens=self.max_draft_tokens, prefix_token_ids=cached_prefix_ids
            )
        criteria = [*list(options.pop("stopping_criteria", None) or ()), StopOnCancellation()]
        options["stopping_criteria"] = StoppingCriteriaList(criteria)
        streamer = _make_streamer(
            self.tokenizer,
            skip_special_tokens=self.skip_special_tokens,
            clean_up_tokenization_spaces=self.clean_up_tokenization_spaces,
        )
        options["streamer"] = streamer
        if "draft_candidate_generator" in options:
            options["self_speculation_streamer"] = streamer

        def generate() -> Any:
            try:
                return self.model.generate(**dict(inputs), **options)
            except BaseException:
                streamer.end()
                raise

        generation_task = asyncio.create_task(asyncio.to_thread(generate))
        iterator, iteration_end = iter(streamer), object()
        next_task: asyncio.Task[Any] | None = asyncio.create_task(asyncio.to_thread(next, iterator, iteration_end))
        completed = False
        try:
            while True:
                assert next_task is not None
                done, _ = await asyncio.wait((next_task, generation_task), return_when=asyncio.FIRST_COMPLETED)
                if generation_task in done:
                    streamer.end()
                if next_task not in done:
                    continue
                chunk = next_task.result()
                if chunk is iteration_end:
                    next_task = None
                    break
                if not isinstance(chunk, StreamChunk):
                    raise TypeError("Transformers streamer produced an invalid chunk")
                yield chunk
                next_task = asyncio.create_task(asyncio.to_thread(next, iterator, iteration_end))
            output = await generation_task
            completed = True
            completion_tokens = max(0, _shape_length(getattr(output, "sequences", output)) - generation_input_tokens)
            finish_reason = "length" if request.max_tokens is not None and completion_tokens >= request.max_tokens else "stop"
            yield StreamChunk(
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "cache_read_tokens": cache_read_tokens,
                },
                raw=output,
            )
        finally:
            stop_event.set()
            streamer.end()
            for task in ((next_task,) if next_task is not None else ()) + (() if completed else (generation_task,)):
                with contextlib.suppress(BaseException):
                    await task
