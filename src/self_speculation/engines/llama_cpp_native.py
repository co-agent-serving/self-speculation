"""In-process llama-cpp-python streaming and external draft integration."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import queue
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..drafts import BoundaryDraftStore, DraftBundle, DraftReceipt, DraftVerificationOutcome
from ..models import EngineCapabilities, InferenceRequest, StreamChunk
from .openai_compatible import _content_text, _tool_deltas


LlamaCppPromptRenderer = Callable[[InferenceRequest], str | Awaitable[str]]
LlamaCppDraftRequestPredicate = Callable[[InferenceRequest], bool]


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _numpy() -> Any:
    try:
        import numpy as np
    except ImportError as error:  # pragma: no cover - llama-cpp-python requires it
        raise ImportError("llama.cpp draft injection requires: pip install 'self-speculation[llama-cpp]'") from error
    return np


class LlamaCppBoundaryDraftModel:
    """A llama-cpp-python ``LlamaDraftModel`` backed by boundary drafts."""

    def __init__(self, store: BoundaryDraftStore, *, max_tokens: int = 28) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.store = store
        self.max_tokens = max_tokens
        self._local = threading.local()
        self.proposal_count = 0
        self.proposed_tokens = 0
        self._empty: Any = None

    @property
    def active_request_id(self) -> str | None:
        return getattr(self._local, "request_id", None)

    @contextlib.contextmanager
    def bind(self, request_id: str):
        previous = self.active_request_id
        self._local.request_id = request_id
        try:
            yield self
        finally:
            if previous is None:
                with contextlib.suppress(AttributeError):
                    del self._local.request_id
            else:
                self._local.request_id = previous

    def __call__(self, input_ids: Any, /, **kwargs: Any) -> Any:
        del kwargs
        np = _numpy()
        if self._empty is None:
            self._empty = np.array([], dtype=np.intc)
        request_id = self.active_request_id
        if request_id is None or not self.store.has_request(request_id):
            return self._empty
        ndim = getattr(input_ids, "ndim", None)
        if ndim is not None:
            if int(ndim) != 1:
                raise ValueError("llama.cpp boundary drafts require one token sequence")
            sequence = input_ids
        else:
            sequence = input_ids.tolist()
            if sequence and isinstance(sequence[0], list):
                raise ValueError("llama.cpp boundary drafts require one token sequence")
        proposal = self.store.offer(request_id, sequence, sequence_length=len(sequence), max_tokens=self.max_tokens)
        if proposal is None:
            return self._empty
        self.proposal_count += 1
        self.proposed_tokens += len(proposal.token_ids)
        return np.asarray(proposal.token_ids, dtype=np.intc)


def _chunk(payload: Any) -> StreamChunk | None:
    if not isinstance(payload, Mapping):
        raise TypeError("llama-cpp-python stream items must be mappings")
    usage = {str(k): int(v) for k, v in (payload.get("usage") or {}).items() if isinstance(v, int)}
    choices = payload.get("choices") or ()
    if not choices:
        return StreamChunk(usage=usage, raw=payload) if usage else None
    choice = choices[0]
    if not isinstance(choice, Mapping):
        return None
    delta = choice.get("delta")
    delta = delta if isinstance(delta, Mapping) else {}
    text = _content_text(delta.get("content")) if delta else _content_text(choice.get("text"))
    reasoning = next(
        (r for k in ("reasoning_content", "reasoning", "reasoning_text") if (r := _content_text(delta.get(k)))),
        "",
    )
    return StreamChunk(
        text=text,
        reasoning=reasoning,
        tool_call_deltas=_tool_deltas(delta),
        finish_reason=choice.get("finish_reason"),
        usage=usage,
        raw=payload,
    )


@dataclass(slots=True)
class _Failure:
    error: BaseException


class LlamaCppPythonEngine:
    """Adapt an in-process ``llama_cpp.Llama`` object."""

    def __init__(
        self,
        llama: Any,
        *,
        draft_model: LlamaCppBoundaryDraftModel | None = None,
        prompt_renderer: LlamaCppPromptRenderer | None = None,
        generation_kwargs: Mapping[str, Any] | None = None,
        prefix_cache: bool | None = False,
        draft_request_predicate: LlamaCppDraftRequestPredicate | None = None,
        max_context_tokens: int | None = None,
        name: str = "llama-cpp-python",
    ) -> None:
        if llama is None:
            raise ValueError("llama is required")
        installed_draft = getattr(llama, "draft_model", None)
        if draft_model is None and isinstance(installed_draft, LlamaCppBoundaryDraftModel):
            draft_model = installed_draft
        if draft_model is not None and installed_draft is not draft_model:
            raise ValueError(
                "construct llama_cpp.Llama with draft_model set to the same "
                "LlamaCppBoundaryDraftModel; installing it afterwards does not "
                "enable the logits required for verification"
            )
        self.llama = llama
        self.draft_model = draft_model
        self.prompt_renderer = prompt_renderer
        self.generation_kwargs = dict(generation_kwargs or {})
        self.draft_request_predicate = draft_request_predicate or (lambda r: not r.request_id.endswith(":fork"))
        self.name = name
        self._generation_lock = threading.RLock()
        if max_context_tokens is None and callable(n_ctx := getattr(llama, "n_ctx", None)):
            max_context_tokens = int(n_ctx())
        self.capabilities = EngineCapabilities(
            prompt=True,
            chat=True,
            structured_tool_deltas=True,
            prefix_cache=prefix_cache,
            draft_feedback=draft_model is not None,
            max_context_tokens=max_context_tokens,
        )

    async def render_prompt(self, request: InferenceRequest) -> str:
        if request.prompt is not None:
            return request.prompt
        if self.prompt_renderer is None:
            raise ValueError("rendering a llama.cpp chat prompt requires prompt_renderer")
        rendered = await _resolve(self.prompt_renderer(request))
        if not isinstance(rendered, str):
            raise TypeError("llama.cpp prompt_renderer must return a string")
        return rendered

    def _tokenize(self, text: str, *, add_bos: bool) -> tuple[int, ...]:
        return tuple(int(t) for t in self.llama.tokenize(text.encode("utf-8"), add_bos=add_bos, special=True))

    def tokenize_text(self, text: str) -> tuple[int, ...]:
        return self._tokenize(text, add_bos=True)

    def tokenize_continuation(self, text: str) -> tuple[int, ...]:
        return self._tokenize(text, add_bos=False)

    async def prompt_token_count(self, request: InferenceRequest) -> int:
        return len(self.tokenize_text(await self.render_prompt(request)))

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        if self.draft_model is None:
            raise RuntimeError("LlamaCppPythonEngine has no configured draft model")
        return self.draft_model.store.register_bundle(bundle)

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        return None if self.draft_model is None else self.draft_model.store.take_outcome(request_id)

    def _options(self, request: InferenceRequest) -> dict[str, Any]:
        nested = request.extra.get("generate_kwargs") or {}
        if not isinstance(nested, Mapping):
            raise TypeError("extra['generate_kwargs'] must be a mapping")
        options = {**self.generation_kwargs, **dict(nested), "stream": True}
        if request.max_tokens is not None:
            options.setdefault("max_tokens", request.max_tokens)
        if request.temperature is not None:
            options.setdefault("temperature", request.temperature)
        if request.stop:
            options.setdefault("stop", list(request.stop))
        return options

    def _source(self, request: InferenceRequest, options: dict[str, Any]) -> Any:
        if request.prompt is not None:
            return self.llama.create_completion(prompt=request.prompt, **options)
        if self.prompt_renderer is not None:
            raise RuntimeError("rendered chat prompts are resolved before _source")
        chat_options = dict(options)
        if request.tools:
            chat_options.setdefault("tools", [dict(tool) for tool in request.tools])
        return self.llama.create_chat_completion(messages=[dict(m) for m in request.messages], **chat_options)

    async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
        effective = (
            request.with_changes(prompt=await self.render_prompt(request), messages=())
            if request.messages and self.prompt_renderer is not None
            else request
        )
        options = self._options(effective)
        items: queue.Queue[Any] = queue.Queue()
        stop_event, end = threading.Event(), object()
        use_draft = self.draft_model is not None and self.draft_request_predicate(effective)

        def produce() -> None:
            binding = self.draft_model.bind(effective.request_id) if use_draft and self.draft_model else contextlib.nullcontext()
            source = None
            try:
                with self._generation_lock, binding:
                    source = self._source(effective, options)
                    for payload in source:
                        if stop_event.is_set():
                            break
                        items.put(payload)
            except BaseException as error:
                items.put(_Failure(error))
            finally:
                if (close := getattr(source, "close", None)) is not None:
                    close()
                items.put(end)

        producer = asyncio.create_task(asyncio.to_thread(produce))
        completed = False
        try:
            while (item := await asyncio.to_thread(items.get)) is not end:
                if isinstance(item, _Failure):
                    raise item.error
                if (chunk := _chunk(item)) is not None:
                    yield chunk
            await producer
            completed = True
        finally:
            stop_event.set()
            if not completed:
                with contextlib.suppress(BaseException):
                    await producer
