"""Request-scoped boundary drafts for SGLang's NGRAM verifier."""

from __future__ import annotations

import base64
import json
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..drafts import BoundaryDraftStore, DraftBoundary, DraftBundle, DraftRequest
from ..drafts.http import HTTPDraftFeedback


SGLANG_CONTROL_PREFIX = "self-speculation:v1:"
_STORE_ATTRIBUTE = "_self_speculation_boundary_drafts"
_PENDING_ATTRIBUTE = "_self_speculation_pending_drafts"
_PENDING_LOCK_ATTRIBUTE = "_self_speculation_pending_drafts_lock"
_LINEAR_TREE_CACHE_ATTRIBUTE = "_self_speculation_linear_trees"
_PLUGIN_REGISTERED = False


class SGLangIntegrationError(RuntimeError):
    pass


def _encode_control(payload: Mapping[str, Any]) -> str:
    raw = json.dumps({"version": 1, **dict(payload)}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return SGLANG_CONTROL_PREFIX + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_control(corpus_id: str) -> Mapping[str, Any] | None:
    if not corpus_id.startswith(SGLANG_CONTROL_PREFIX):
        return None
    encoded = corpus_id[len(SGLANG_CONTROL_PREFIX) :]
    try:
        value = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SGLangIntegrationError("invalid self-speculation SGLang control corpus ID") from error
    if not isinstance(value, Mapping) or value.get("version") != 1:
        raise SGLangIntegrationError("unsupported self-speculation SGLang control payload")
    return value


def _positive_int(value: Any, field: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise SGLangIntegrationError(f"{field} must be an integer") from error
    if result <= 0:
        raise SGLangIntegrationError(f"{field} must be positive")
    return result


def _token_ids(value: Any, field: str) -> tuple[int, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise SGLangIntegrationError(f"{field} must be a token-ID sequence")
    result = tuple(int(token) for token in value)
    if not result:
        raise SGLangIntegrationError(f"{field} must not be empty")
    return result


def _store(worker: Any, *, required: bool = False) -> BoundaryDraftStore | None:
    value = getattr(worker, _STORE_ATTRIBUTE, None)
    if isinstance(value, BoundaryDraftStore):
        return value
    if required:
        raise SGLangIntegrationError(
            "SGLang boundary store is unavailable; start the server with "
            "--speculative-algorithm NGRAM and load the self_speculation plugin"
        )
    return None


def _pending_state(worker: Any) -> tuple[dict[str, Any], Any] | None:
    pending = getattr(worker, _PENDING_ATTRIBUTE, None)
    lock = getattr(worker, _PENDING_LOCK_ATTRIBUTE, None)
    return (pending, lock) if isinstance(pending, dict) and lock is not None else None


def _worker_init(original: Callable[..., Any], worker: Any, *args: Any, **kwargs: Any) -> Any:
    result = original(worker, *args, **kwargs)
    draft_token_num = _positive_int(getattr(worker, "draft_token_num", None), "draft_token_num")
    try:
        inject_window = int(os.environ.get("SELF_SPECULATION_INJECT_WINDOW", "200"))
    except ValueError as error:
        raise SGLangIntegrationError("SELF_SPECULATION_INJECT_WINDOW must be an integer") from error
    setattr(worker, _STORE_ATTRIBUTE, BoundaryDraftStore(max_draft_tokens=draft_token_num, inject_window=inject_window))
    setattr(worker, _PENDING_ATTRIBUTE, {})
    setattr(worker, _PENDING_LOCK_ATTRIBUTE, threading.RLock())
    setattr(worker, _LINEAR_TREE_CACHE_ATTRIBUTE, {})
    return result


def _previous_tokens(worker: Any, batch: Any, index: int) -> list[int]:
    grammar_needs_sync = getattr(batch, "grammar_needs_sync", None)
    use_prev = bool(getattr(worker, "enable_overlap", False))
    if callable(grammar_needs_sync):
        use_prev = use_prev and not grammar_needs_sync()
    if not use_prev:
        return []
    lengths = getattr(worker, "prev_accept_lens", ())
    if index >= len(lengths):
        return []
    tokens = getattr(worker, "prev_token_ids", ())
    stride = int(worker.draft_token_num)
    return [int(t) for t in tokens[index * stride : index * stride + int(lengths[index])]]


def _prepare_draft_tokens(original: Callable[..., Any], worker: Any, batch: Any) -> tuple[Any, Any]:
    original_result = original(worker, batch)
    store = _store(worker)
    requests = getattr(batch, "reqs", None) if store is not None else None
    if store is None or not requests:
        return original_result
    if (state := _pending_state(worker)) is not None and state[0]:
        pending, lock = state
        resolved: list[tuple[Any, Mapping[str, Any]]] = []
        with lock:
            if pending:
                for request in requests:
                    if rid := getattr(request, "rid", None):
                        key = rid if isinstance(rid, str) else str(rid)
                        if (payload := pending.pop(key, None)) is not None:
                            resolved.append((request, payload))
        for request, payload in resolved:
            store.register_bundle(_control_bundle(payload, prompt_token_count=len(request.origin_input_ids)))
    if not store.has_active_requests:
        return original_result
    draft_token_num = int(worker.draft_token_num)
    batch_items: list[tuple[int, str, Sequence[int], int, int]] = []
    for index, request in enumerate(requests):
        if not (raw_id := getattr(request, "rid", None)):
            continue
        request_id = raw_id if isinstance(raw_id, str) else str(raw_id)
        if not store.has_request(request_id):
            continue
        prompt_len = len(request.origin_input_ids)
        prev = _previous_tokens(worker, batch, index)
        generated: Sequence[int] = [*request.output_ids, *prev] if prev else request.output_ids
        batch_items.append((index, request_id, generated, prompt_len + len(generated), prompt_len))
    matched = [(i, p.token_ids) for i, p in store.offer_batch(batch_items, max_tokens=draft_token_num)]
    if not matched:
        return original_result
    try:
        import numpy as np
    except ImportError as error:  # pragma: no cover - SGLang requires numpy
        raise SGLangIntegrationError("SGLang boundary injection requires numpy") from error
    draft_tokens, mask = original_result
    batch_size = len(requests)
    rows = np.array(draft_tokens, copy=True).reshape(batch_size, draft_token_num)
    trees = np.array(mask, copy=True).reshape(batch_size, draft_token_num, draft_token_num)
    tree_cache = getattr(worker, _LINEAR_TREE_CACHE_ATTRIBUTE, None)
    cache_key = (draft_token_num, trees.dtype)
    linear_tree = tree_cache.get(cache_key) if isinstance(tree_cache, dict) else None
    if linear_tree is None:
        linear_tree = np.tril(np.ones((draft_token_num, draft_token_num), dtype=trees.dtype))
        if isinstance(tree_cache, dict):
            tree_cache[cache_key] = linear_tree
    for index, proposed in matched:
        rows[index, : len(proposed)] = proposed
        if len(proposed) < draft_token_num:
            rows[index, len(proposed) :] = proposed[-1]
        trees[index] = linear_tree
    return rows.reshape(-1), trees.reshape(-1)


def _control_bundle(payload: Mapping[str, Any], *, prompt_token_count: int | None = None) -> DraftBundle:
    request_id = str(payload.get("request_id") or "")
    if not request_id:
        raise SGLangIntegrationError("request_id is required")
    raw_drafts = payload.get("drafts")
    if not isinstance(raw_drafts, list) or not raw_drafts:
        raise SGLangIntegrationError("drafts must be a non-empty array")
    drafts = []
    for raw in raw_drafts:
        if not isinstance(raw, Mapping):
            raise SGLangIntegrationError("every draft must be an object")
        metadata = raw.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            raise SGLangIntegrationError("draft metadata must be an object")
        observed_prompt_count = raw.get("prompt_token_count")
        drafts.append(
            DraftRequest(
                request_id=request_id,
                token_ids=_token_ids(raw.get("token_ids"), "token_ids"),
                boundary=DraftBoundary(token_ids=_token_ids(raw.get("boundary_token_ids"), "boundary_token_ids")),
                prompt_token_count=prompt_token_count if observed_prompt_count is None else int(observed_prompt_count),
                metadata=dict(metadata),
            )
        )
    return DraftBundle(request_id=request_id, drafts=tuple(drafts))


def _register_control(worker: Any, payload: Mapping[str, Any]) -> int:
    if payload.get("op") != "replace":
        raise SGLangIntegrationError("expected a replace control payload")
    bundle = _control_bundle(payload)
    store = _store(worker, required=True)
    assert store is not None
    state = _pending_state(worker)
    if any(draft.prompt_token_count is None for draft in bundle.drafts):
        if state is None:
            raise SGLangIntegrationError("SGLang pending draft state is unavailable")
        store.clear(bundle.request_id)
        with state[1]:
            state[0][bundle.request_id] = dict(payload)
        return min(max(len(d.token_ids) for d in bundle.drafts), store.max_draft_tokens)
    if state is not None:
        with state[1]:
            state[0].pop(bundle.request_id, None)
    return int(store.register_bundle(bundle).draft_token_count or 0)


def _add_external_corpus(original: Callable[..., Any], worker: Any, corpus_id: str, token_chunks: list[list[int]]) -> int:
    control = _decode_control(corpus_id)
    return original(worker, corpus_id, token_chunks) if control is None else _register_control(worker, control)


def _commit_corpus_load(original: Callable[..., Any], worker: Any, corpus_id: str, loaded_token_count: int) -> Any:
    return None if _decode_control(corpus_id) is not None else original(worker, corpus_id, loaded_token_count)


def _remove_external_corpus(original: Callable[..., Any], worker: Any, corpus_id: str) -> Any:
    control = _decode_control(corpus_id)
    if control is None:
        return original(worker, corpus_id)
    if control.get("op") != "clear":
        raise SGLangIntegrationError("expected a clear control payload")
    request_id = str(control.get("request_id") or "")
    if not request_id:
        raise SGLangIntegrationError("request_id is required")
    if (state := _pending_state(worker)) is not None:
        with state[1]:
            state[0].pop(request_id, None)
    store = _store(worker, required=True)
    assert store is not None
    store.clear(request_id)
    return None


def _clear_cache_pool(original: Callable[..., Any], worker: Any) -> Any:
    result = original(worker)
    if (store := _store(worker)) is not None:
        store.clear_all()
    if (state := _pending_state(worker)) is not None:
        with state[1]:
            state[0].clear()
    return result


def _external_corpus_manager_add(
    original: Callable[..., Any], manager: Any, request: Any, *, _output_type: Any = None
) -> Any:
    """Register tiny control payloads without occupying the corpus load slot."""
    corpus_id = str(getattr(request, "corpus_id", "") or "")
    if _decode_control(corpus_id) is None:
        return original(manager, request)
    if _output_type is None:
        from sglang.srt.managers.io_struct import AddExternalCorpusReqOutput

        _output_type = AddExternalCorpusReqOutput
    try:
        loaded = manager._worker.add_external_corpus(corpus_id, list(getattr(request, "token_chunks", None) or ()))
        manager._worker.commit_corpus_load(corpus_id, loaded)
        return _output_type(
            success=True,
            corpus_id=corpus_id,
            message="Registered request-scoped self-speculation draft.",
            loaded_token_count=loaded,
        )
    except Exception as error:
        return _output_type(success=False, message=str(error))


_HOOKS = (
    ("sglang.srt.speculative.ngram_worker.NGRAMWorker.__init__", _worker_init),
    ("sglang.srt.speculative.ngram_worker.NGRAMWorker._prepare_draft_tokens", _prepare_draft_tokens),
    ("sglang.srt.speculative.ngram_worker.NGRAMWorker.add_external_corpus", _add_external_corpus),
    ("sglang.srt.speculative.ngram_worker.NGRAMWorker.commit_corpus_load", _commit_corpus_load),
    ("sglang.srt.speculative.ngram_worker.NGRAMWorker.remove_external_corpus", _remove_external_corpus),
    ("sglang.srt.speculative.ngram_worker.NGRAMWorker.clear_cache_pool", _clear_cache_pool),
    ("sglang.srt.speculative.external_corpus_manager.ExternalCorpusManager.add", _external_corpus_manager_add),
)


def _register_hooks(registry: Any, around: Any) -> None:
    for target, hook in _HOOKS:
        registry.register(target, hook, around)


def install_sglang_plugin() -> bool:
    """Register hooks through SGLang's official general-plugin interface."""
    global _PLUGIN_REGISTERED
    if _PLUGIN_REGISTERED:
        return False
    try:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    except ImportError as error:  # pragma: no cover - optional SGLang dependency
        raise ImportError("SGLang D3 integration requires a build with sglang.srt.plugins") from error
    _register_hooks(HookRegistry, HookType.AROUND)
    _PLUGIN_REGISTERED = True
    return True


class SGLangHTTPDraftFeedback(HTTPDraftFeedback):
    """Use SGLang's NGRAM corpus routes as a request-scoped control plane."""

    def __init__(self, base_url: str, **kwargs: Any) -> None:
        kwargs.setdefault("submit_path", "/add_external_corpus")
        kwargs.setdefault("clear_path", "/remove_external_corpus")
        kwargs.setdefault("clear_method", "POST")
        kwargs.setdefault("name", "sglang-http-draft-feedback")
        super().__init__(base_url, **kwargs)

    def submit_payload(self, bundle: DraftBundle) -> Mapping[str, Any]:
        for draft in bundle.drafts:
            if not draft.token_ids:
                raise ValueError("SGLang draft feedback requires token_ids")
            if draft.boundary is None or not draft.boundary.token_ids:
                raise ValueError("SGLang draft feedback requires boundary token_ids")
        return {
            "corpus_id": _encode_control(
                {
                    "op": "replace",
                    "request_id": bundle.request_id,
                    "drafts": [
                        {
                            "token_ids": list(d.token_ids),
                            "boundary_token_ids": list(d.boundary.token_ids if d.boundary is not None else ()),
                            "prompt_token_count": d.prompt_token_count,
                            "metadata": dict(d.metadata),
                        }
                        for d in bundle.drafts
                    ],
                }
            ),
            "documents": ["_"],
        }

    def clear_payload(self, request_id: str) -> Mapping[str, Any]:
        return {"corpus_id": _encode_control({"op": "clear", "request_id": request_id})}
