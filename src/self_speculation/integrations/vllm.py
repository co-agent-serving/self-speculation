"""vLLM custom proposer integration with stable request-ID routing.

The module deliberately imports vLLM only when installation is requested, so
the base package remains usable with other engines and on non-CUDA hosts.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict
from functools import wraps
from typing import Any

from ..control_plane import CandidateBundleBuilder
from ..drafts import (
    BoundaryDraftStore,
    DraftBundle,
    DraftBoundary,
    DraftReceipt,
    DraftRequest,
    DraftVerificationOutcome,
    HTTPDraftFeedback,
)


_HOOK_MARKER = "_self_speculation_request_id_hook"
_SPECULATOR_HOOK_MARKER = "_self_speculation_v2_speculator_hook"
_RPC_MARKER = "_self_speculation_worker_rpc"
_OVERLAY_ATTR = "_self_speculation_boundary_overlay"
REGISTER_DRAFT_BUNDLE_RPC = "self_speculation_register_draft_bundle"
CLEAR_DRAFT_RPC = "self_speculation_clear_draft"
DRAFT_STATUS_RPC = "self_speculation_draft_status"
EngineClientResolver = Callable[[Any], Any | Awaitable[Any]]
_PLUGIN_ENGINE_CLIENT_STATE = "_self_speculation_engine_client"


class VLLMIntegrationError(RuntimeError):
    pass


class VLLMRequestNotActiveError(VLLMIntegrationError):
    """The control request arrived before vLLM admitted the main request."""


def _inject_window_from_env() -> int:
    try:
        return int(os.environ.get("SELF_SPECULATION_INJECT_WINDOW", "200"))
    except ValueError as error:
        raise ValueError(
            "SELF_SPECULATION_INJECT_WINDOW must be an integer"
        ) from error


def _runner_spec_token_limit(runner: Any) -> int:
    direct = getattr(runner, "num_speculative_steps", None)
    if isinstance(direct, int) and direct > 0:
        return direct
    for holder in (
        getattr(getattr(runner, "vllm_config", None), "speculative_config", None),
        getattr(runner, "speculative_config", None),
        getattr(runner, "drafter", None),
        getattr(runner, "speculator", None),
    ):
        if holder is None:
            continue
        for attr in ("num_speculative_tokens", "num_speculative_steps", "k"):
            value = getattr(holder, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    return 0


def _install_v2_speculator_overlay(runner: Any, overlay: "VLLMBoundaryOverlay") -> bool:
    speculator = getattr(runner, "speculator", None)
    if speculator is None:
        return False
    if getattr(speculator, _SPECULATOR_HOOK_MARKER, False):
        return False
    original = getattr(speculator, "propose", None)
    if not callable(original):
        return False

    @wraps(original)
    def propose_with_overlay(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if kwargs.get("dummy_run") or not overlay.store.has_active_requests:
            return result
        input_batch = (
            kwargs["input_batch"]
            if "input_batch" in kwargs
            else (args[0] if args else None)
        )
        if input_batch is None:
            return result
        return overlay.apply_v2(runner, input_batch, result)

    setattr(speculator, "propose", propose_with_overlay)
    setattr(speculator, _SPECULATOR_HOOK_MARKER, True)
    return True


def _worker_proposer(worker: Any) -> Any | None:
    runner = getattr(worker, "model_runner", None)
    proposer = getattr(runner, "drafter", None)
    if proposer is not None and hasattr(proposer, "register_draft_bundle"):
        return proposer
    speculator = getattr(runner, "speculator", None)
    if speculator is not None and hasattr(speculator, "register_draft_bundle"):
        return speculator
    if proposer is None and speculator is None:
        return None
    overlay = getattr(runner, _OVERLAY_ATTR, None)
    if overlay is not None:
        return overlay
    k = _runner_spec_token_limit(runner)
    if k <= 0:
        return None
    overlay = VLLMBoundaryOverlay(num_speculative_tokens=k)
    setattr(runner, _OVERLAY_ATTR, overlay)
    if hasattr(type(runner), "propose_draft_token_ids"):
        install_vllm_request_id_hook(type(runner))
    elif speculator is not None:
        _install_v2_speculator_overlay(runner, overlay)
    return overlay


def _worker_prompt_token_count(runner: Any, request_id: str) -> int:
    requests = getattr(runner, "requests", None)
    request_state = requests.get(request_id) if isinstance(requests, Mapping) else None
    if request_state is not None:
        count = getattr(request_state, "num_prompt_tokens", None)
        if count is not None:
            return int(count)
        prompt_token_ids = getattr(request_state, "prompt_token_ids", None)
        if prompt_token_ids is not None:
            return len(prompt_token_ids)
        prompt_embeds = getattr(request_state, "prompt_embeds", None)
        shape = getattr(prompt_embeds, "shape", None)
        if shape:
            return int(shape[0])
    req_states = getattr(runner, "req_states", None)
    req_map = getattr(req_states, "req_id_to_index", None)
    if isinstance(req_map, Mapping) and request_id in req_map:
        req_idx = int(req_map[request_id])
        prompt_len = getattr(req_states, "prompt_len", None)
        np_arr = getattr(prompt_len, "np", None)
        if np_arr is not None:
            return int(np_arr[req_idx])
        gpu_arr = getattr(prompt_len, "gpu", None)
        if gpu_arr is not None:
            return int(gpu_arr[req_idx].item())
        if prompt_len is not None:
            return int(prompt_len[req_idx])
    raise VLLMIntegrationError(
        f"prompt length is unavailable for active request {request_id!r}"
    )


def _worker_request_id(runner: Any, external_request_id: str) -> str:
    requests = getattr(runner, "requests", None)
    if not isinstance(requests, Mapping):
        req_states = getattr(runner, "req_states", None)
        requests = getattr(req_states, "req_id_to_index", None)
    if not isinstance(requests, Mapping):
        raise VLLMIntegrationError("active vLLM request mapping is unavailable")
    if external_request_id in requests:
        return external_request_id

    bases = (
        external_request_id,
        f"cmpl-{external_request_id}-0",
        f"chatcmpl-{external_request_id}",
    )
    matches = {
        str(internal_request_id)
        for internal_request_id in requests
        if any(
            str(internal_request_id) == base
            or str(internal_request_id).startswith(base + "-")
            for base in bases
        )
    }
    if len(matches) == 1:
        return matches.pop()
    if not matches:
        raise VLLMRequestNotActiveError(
            f"active vLLM request not found for external ID {external_request_id!r}"
        )
    raise VLLMIntegrationError(
        f"external vLLM request ID {external_request_id!r} is ambiguous"
    )


_DEFAULT_WORKER_TARGETS: tuple[tuple[str, str], ...] = (
    ("vllm.v1.worker.gpu_worker", "Worker"),
    ("vllm_ascend.worker.worker", "NPUWorker"),
    ("vllm_ascend.worker.worker_v1", "NPUWorker"),
    ("vllm_ascend.worker.v2.worker", "NPUWorker"),
)
_DEFAULT_RUNNER_TARGETS: tuple[tuple[str, str], ...] = (
    ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner"),
    ("vllm_ascend.worker.model_runner_v1", "NPUModelRunner"),
    ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner"),
    ("vllm_ascend.worker.model_runner", "NPUModelRunner"),
)


def _discover_classes(
    targets: tuple[tuple[str, str], ...],
) -> list[type[Any]]:
    import importlib

    found: list[type[Any]] = []
    seen: set[type[Any]] = set()
    for module_name, attr_name in targets:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, attr_name, None)
        if isinstance(cls, type) and cls not in seen:
            seen.add(cls)
            found.append(cls)
    return found


def _install_worker_rpc_on_class(worker_class: type[Any]) -> bool:
    if worker_class.__dict__.get(_RPC_MARKER, False):
        return False
    method_names = (
        REGISTER_DRAFT_BUNDLE_RPC,
        CLEAR_DRAFT_RPC,
        DRAFT_STATUS_RPC,
    )
    collisions = [name for name in method_names if name in worker_class.__dict__]
    if collisions:
        raise RuntimeError(
            "vLLM worker already defines self-speculation RPC methods: "
            + ", ".join(collisions)
        )

    def register_bundle(
        worker: Any,
        request_id: str,
        draft_token_ids: list[list[int]],
        boundary_token_ids: list[list[int]],
        prompt_token_count: int | None = None,
        candidate_metadata: list[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        proposer = _worker_proposer(worker)
        if proposer is None or not hasattr(proposer, "register_draft_bundle"):
            return {"status": "skipped", "reason": "no_boundary_proposer"}
        try:
            internal_request_id = _worker_request_id(
                worker.model_runner, request_id
            )
            if prompt_token_count is None:
                prompt_token_count = _worker_prompt_token_count(
                    worker.model_runner, internal_request_id
                )
            return proposer.register_draft_bundle(
                internal_request_id,
                draft_token_ids,
                boundary_token_ids,
                prompt_token_count,
                candidate_metadata=candidate_metadata,
                external_request_id=request_id,
            )
        except VLLMRequestNotActiveError:
            return {"status": "pending", "reason": "request_not_active"}
        except (TypeError, ValueError, VLLMIntegrationError) as error:
            return {"status": "error", "error": str(error)}

    def clear(worker: Any, request_id: str) -> dict[str, Any]:
        proposer = _worker_proposer(worker)
        if proposer is None:
            return {"status": "skipped", "reason": "no_boundary_proposer"}
        return proposer.clear_request(request_id)

    def status(worker: Any) -> dict[str, Any]:
        proposer = _worker_proposer(worker)
        if proposer is None:
            return {"status": "skipped", "reason": "no_boundary_proposer"}
        return {"status": "ok", **proposer.status()}

    setattr(worker_class, REGISTER_DRAFT_BUNDLE_RPC, register_bundle)
    setattr(worker_class, CLEAR_DRAFT_RPC, clear)
    setattr(worker_class, DRAFT_STATUS_RPC, status)
    setattr(worker_class, _RPC_MARKER, True)
    return True


def install_vllm_worker_rpc(worker_class: type[Any] | None = None) -> bool:
    """Install request-scoped draft control methods on vLLM V1 GPU/NPU workers."""

    if worker_class is not None:
        return _install_worker_rpc_on_class(worker_class)
    classes = _discover_classes(_DEFAULT_WORKER_TARGETS)
    if not classes:
        raise ImportError(
            "vLLM worker RPC integration requires vLLM V1 (GPU or vllm-ascend NPU)"
        )
    installed = False
    for cls in classes:
        if _install_worker_rpc_on_class(cls):
            installed = True
    return installed


async def _invoke_rpc(callback: Any, *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(callback):
        return await callback(*args, **kwargs)
    result = await asyncio.to_thread(callback, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _rpc_results(value: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise VLLMIntegrationError("vLLM collective_rpc must return worker results")
    results: list[Mapping[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise VLLMIntegrationError("vLLM worker result must be a mapping")
        status = str(item.get("status", "")).lower()
        if item.get("error") or status in {"error", "failed", "failure"}:
            raise VLLMIntegrationError(str(item.get("error") or item))
        results.append(item)
    if not results:
        raise VLLMIntegrationError("vLLM collective_rpc returned no workers")
    return tuple(results)


async def _engine_token_ids(engine_client: Any, text: str) -> tuple[int, ...]:
    renderer = getattr(engine_client, "renderer", None)
    tokenizer = getattr(renderer, "tokenizer", None)
    if tokenizer is None and renderer is not None:
        getter = getattr(renderer, "get_tokenizer", None)
        if callable(getter):
            tokenizer = getter()
            if inspect.isawaitable(tokenizer):
                tokenizer = await tokenizer
    if tokenizer is None:
        input_processor = getattr(engine_client, "input_processor", None)
        tokenizer = getattr(input_processor, "tokenizer", None)
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise VLLMIntegrationError(
            "vLLM engine client does not expose its target tokenizer"
        )
    encoded = encode(text, add_special_tokens=False)
    if inspect.isawaitable(encoded):
        encoded = await encoded
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids")
    elif hasattr(encoded, "ids"):
        encoded = encoded.ids
    if not isinstance(encoded, Sequence) or isinstance(encoded, (str, bytes)):
        raise VLLMIntegrationError("vLLM tokenizer.encode returned invalid token IDs")
    if encoded and isinstance(encoded[0], Sequence):
        raise VLLMIntegrationError("vLLM tokenizer.encode must return one token row")
    return tuple(int(token) for token in encoded)


def _registered_results(
    results: tuple[Mapping[str, Any], ...],
) -> tuple[Mapping[str, Any], ...]:
    registered = tuple(
        result
        for result in results
        if str(result.get("status", "")).lower() in {"ok", "registered"}
        and bool(result.get("registered", True))
    )
    if registered:
        return registered
    if any(result.get("reason") == "request_not_active" for result in results):
        raise VLLMRequestNotActiveError("vLLM main request is not active yet")
    raise VLLMIntegrationError(
        "no vLLM worker has VLLMBoundaryProposer installed"
    )


class VLLMCollectiveRPCDraftFeedback:
    """Feed D3 drafts to an in-process vLLM engine or engine client."""

    name = "vllm-collective-rpc-draft-feedback"

    def __init__(self, engine_client: Any, *, timeout: float | None = 30.0) -> None:
        collective_rpc = getattr(engine_client, "collective_rpc", None)
        if collective_rpc is None or not callable(collective_rpc):
            raise TypeError("engine_client must provide collective_rpc")
        self.engine_client = engine_client
        self.timeout = timeout

    async def _rpc(self, method: str, args: tuple[Any, ...]) -> tuple[Mapping[str, Any], ...]:
        value = await _invoke_rpc(
            self.engine_client.collective_rpc,
            method,
            timeout=self.timeout,
            args=args,
        )
        return _rpc_results(value)

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        for draft in bundle.drafts:
            if not draft.token_ids:
                raise ValueError("vLLM draft feedback requires token_ids")
            if draft.boundary is None or not draft.boundary.token_ids:
                raise ValueError("vLLM draft feedback requires boundary token_ids")
        prompt_counts = {
            draft.prompt_token_count
            for draft in bundle.drafts
            if draft.prompt_token_count is not None
        }
        if len(prompt_counts) > 1:
            raise ValueError("bundled drafts must use one prompt_token_count")
        results = await self._rpc(
            REGISTER_DRAFT_BUNDLE_RPC,
            (
                bundle.request_id,
                [list(draft.token_ids) for draft in bundle.drafts],
                [list(draft.boundary.token_ids) for draft in bundle.drafts],
                next(iter(prompt_counts), None),
                [dict(draft.metadata) for draft in bundle.drafts],
            ),
        )
        registered = _registered_results(results)
        counts = [
            int(result["draft_token_count"])
            for result in registered
            if result.get("draft_token_count") is not None
        ]
        return DraftReceipt(
            request_id=bundle.request_id,
            registered=True,
            draft_token_count=(
                min(counts)
                if counts
                else max(len(draft.token_ids) for draft in bundle.drafts)
            ),
            details={
                "candidate_count": len(bundle.drafts),
                "worker_results": results,
            },
        )

    async def clear(
        self, request_id: str
    ) -> DraftVerificationOutcome | None:
        results = await self._rpc(CLEAR_DRAFT_RPC, (request_id,))
        outcomes = [
            DraftVerificationOutcome.from_mapping(request_id, verification)
            for result in results
            for verification in (result.get("verification"),)
            if isinstance(verification, Mapping)
        ]
        return max(
            outcomes,
            key=lambda outcome: (
                len(outcome.steps),
                outcome.proposed_tokens,
                -outcome.unresolved_proposals,
            ),
            default=None,
        )

    async def status(self) -> tuple[Mapping[str, Any], ...]:
        return await self._rpc(DRAFT_STATUS_RPC, ())


class VLLMHTTPDraftFeedback(HTTPDraftFeedback):
    """Client for routes installed by ``install_vllm_http_routes``."""

    def __init__(
        self,
        base_url: str,
        *,
        prefix: str = "/self-speculation",
        **kwargs: Any,
    ) -> None:
        if not prefix.startswith("/") or prefix.endswith("/"):
            raise ValueError("route prefix must start with '/' and not end with '/'")
        kwargs.setdefault("submit_path", prefix + "/draft-bundles")
        kwargs.setdefault("clear_path", prefix + "/clear")
        kwargs.setdefault("clear_method", "POST")
        kwargs.setdefault("name", "vllm-http-draft-feedback")
        super().__init__(base_url, **kwargs)
        self.status_path = prefix + "/status"

    def clear_payload(self, request_id: str) -> Mapping[str, Any]:
        return {"request_id": request_id}

    async def status(self) -> Mapping[str, Any]:
        response = await self._client.get(
            self.base_url + self.status_path,
            headers=self._headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = self._response_payload(response)
        if not isinstance(payload, Mapping):
            raise VLLMIntegrationError("vLLM status response must be a mapping")
        return payload


def install_vllm_http_routes(
    app: Any,
    *,
    engine_client_resolver: EngineClientResolver | None = None,
    prefix: str = "/self-speculation",
    timeout: float | None = 30.0,
    registration_wait_timeout: float = 1.0,
    registration_retry_interval: float = 0.01,
    max_candidate_count: int = 64,
    max_candidate_draft_tokens: int = 256,
) -> bool:
    """Add request-scoped D3 routes to a vLLM FastAPI application."""

    if not prefix.startswith("/") or prefix.endswith("/"):
        raise ValueError("route prefix must start with '/' and not end with '/'")
    if registration_wait_timeout < 0:
        raise ValueError("registration_wait_timeout must be non-negative")
    if registration_retry_interval <= 0:
        raise ValueError("registration_retry_interval must be positive")
    if max_candidate_count <= 0:
        raise ValueError("max_candidate_count must be positive")
    if max_candidate_draft_tokens <= 0:
        raise ValueError("max_candidate_draft_tokens must be positive")
    add_api_route = getattr(app, "add_api_route", None)
    if add_api_route is None or not callable(add_api_route):
        raise TypeError("app must provide add_api_route")
    state = getattr(app, "state", None)
    if state is None:
        raise TypeError("app must provide state")
    marker = "_self_speculation_http_routes"
    if getattr(state, marker, False):
        return False
    try:
        from fastapi import HTTPException
    except ImportError as error:  # pragma: no cover - optional server dependency
        raise ImportError(
            "vLLM HTTP routes require: pip install 'self-speculation[server]'"
        ) from error

    cached_client: Any = None
    cached_feedback: VLLMCollectiveRPCDraftFeedback | None = None
    cached_builder: CandidateBundleBuilder | None = None

    async def resolve_engine_client() -> Any:
        if engine_client_resolver is None:
            engine_client = getattr(app.state, "engine_client", None)
        else:
            engine_client = engine_client_resolver(app)
            if inspect.isawaitable(engine_client):
                engine_client = await engine_client
        if engine_client is None:
            raise HTTPException(status_code=503, detail="vLLM engine client unavailable")
        return engine_client

    async def feedback_and_builder() -> tuple[
        VLLMCollectiveRPCDraftFeedback, CandidateBundleBuilder
    ]:
        nonlocal cached_client, cached_feedback, cached_builder
        engine_client = await resolve_engine_client()
        if engine_client is not cached_client or cached_feedback is None or cached_builder is None:
            cached_client = engine_client
            cached_feedback = VLLMCollectiveRPCDraftFeedback(
                engine_client, timeout=timeout
            )
            cached_builder = CandidateBundleBuilder(
                tokenizer=lambda text, client=engine_client: _engine_token_ids(
                    client, text
                ),
                max_candidates=max_candidate_count,
                max_draft_tokens=max_candidate_draft_tokens,
            )
        return cached_feedback, cached_builder

    async def feedback() -> VLLMCollectiveRPCDraftFeedback:
        current_feedback, _ = await feedback_and_builder()
        return current_feedback

    async def when_request_active(callback: Callable[[], Awaitable[Any]]) -> Any:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + registration_wait_timeout
        delay = min(registration_retry_interval, 0.002)
        while True:
            try:
                return await callback()
            except VLLMRequestNotActiveError:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise
                await asyncio.sleep(min(delay, remaining))
                delay = min(delay * 2.0, registration_retry_interval)

    def request_from_payload(payload: Mapping[str, Any]) -> DraftRequest:
        boundary_payload = payload.get("boundary")
        if not isinstance(boundary_payload, Mapping):
            raise ValueError("boundary must be an object")
        boundary = DraftBoundary(
            text=boundary_payload.get("text"),
            token_ids=tuple(
                int(token) for token in boundary_payload.get("token_ids") or ()
            ),
        )
        return DraftRequest(
            request_id=str(payload.get("request_id") or ""),
            text=str(payload.get("text") or ""),
            token_ids=tuple(int(token) for token in payload.get("token_ids") or ()),
            boundary=boundary,
            prompt_token_count=(
                int(payload["prompt_token_count"])
                if payload.get("prompt_token_count") is not None
                else None
            ),
            metadata=dict(payload.get("metadata") or {}),
        )

    def receipt_payload(receipt: DraftReceipt) -> dict[str, Any]:
        return {
            "request_id": receipt.request_id,
            "registered": receipt.registered,
            "draft_token_count": receipt.draft_token_count,
            "accepted_token_count": receipt.accepted_token_count,
            "details": dict(receipt.details),
        }

    async def submit(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            request_id = str(payload.get("request_id") or "")
            raw_drafts = payload.get("drafts")
            if not request_id:
                raise ValueError("request_id must not be empty")
            if not isinstance(raw_drafts, list) or not raw_drafts:
                raise ValueError("drafts must be a non-empty array")
            drafts = tuple(
                request_from_payload({**raw_draft, "request_id": request_id})
                for raw_draft in raw_drafts
                if isinstance(raw_draft, Mapping)
            )
            if len(drafts) != len(raw_drafts):
                raise ValueError("every bundled draft must be an object")
            bundle = DraftBundle(
                request_id=request_id,
                drafts=drafts,
                metadata=dict(payload.get("metadata") or {}),
            )
            current_feedback = await feedback()
            wait_for_active = bundle.metadata.get("wait_for_active", True) is not False
            receipt = (
                await when_request_active(lambda: current_feedback.submit(bundle))
                if wait_for_active
                else await current_feedback.submit(bundle)
            )
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except VLLMRequestNotActiveError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except VLLMIntegrationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return receipt_payload(receipt)

    async def submit_candidates(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            current_feedback, builder = await feedback_and_builder()
            bundle = await builder.build(payload)
            receipt = await when_request_active(
                lambda: current_feedback.submit(bundle)
            )
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except VLLMRequestNotActiveError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except VLLMIntegrationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return receipt_payload(receipt)

    async def clear(payload: dict[str, Any]) -> dict[str, Any]:
        request_id = str(payload.get("request_id") or "")
        if not request_id:
            raise HTTPException(status_code=422, detail="request_id must not be empty")
        try:
            verification = await (await feedback()).clear(request_id)
        except VLLMIntegrationError as error:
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

    async def status() -> dict[str, Any]:
        try:
            results = await (await feedback()).status()
        except VLLMIntegrationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return {"status": "ok", "worker_results": results}

    async def capabilities() -> dict[str, Any]:
        return {
            "capabilities": {
                "fork": False,
                "candidates": True,
                "logprobs": False,
                "provider": True,
            }
        }

    add_api_route(prefix + "/draft-bundles", submit, methods=["POST"])
    add_api_route(prefix + "/candidates", submit_candidates, methods=["POST"])
    add_api_route(prefix + "/clear", clear, methods=["POST"])
    add_api_route(prefix + "/status", status, methods=["GET"])
    add_api_route(prefix + "/capabilities", capabilities, methods=["GET"])
    setattr(state, marker, True)
    return True


class SelfSpeculationEndpointPlugin:
    """Official vLLM endpoint-plugin wrapper for the request-scoped routes."""

    name = "self_speculation"
    required_tasks = ("generate",)

    def attach_router(self, app: Any) -> None:
        install_vllm_http_routes(
            app,
            engine_client_resolver=lambda current_app: getattr(
                current_app.state,
                _PLUGIN_ENGINE_CLIENT_STATE,
                None,
            ),
        )

    async def init_state(
        self,
        engine_client: Any | None,
        state: Any,
        args: Any,
    ) -> None:
        del args
        setattr(state, _PLUGIN_ENGINE_CLIENT_STATE, engine_client)


def _install_request_id_hook_on_class(runner_class: type[Any]) -> bool:
    if runner_class.__dict__.get(_HOOK_MARKER, False):
        return False
    original = getattr(runner_class, "propose_draft_token_ids", None)
    if original is None or not callable(original):
        raise RuntimeError(
            "unsupported vLLM version: model runner propose_draft_token_ids "
            "was not found"
        )

    @wraps(original)
    def with_request_ids(runner: Any, *args: Any, **kwargs: Any) -> Any:
        drafter = getattr(runner, "drafter", None)
        setter = getattr(drafter, "set_request_ids", None)
        if setter is not None:
            input_batch = getattr(runner, "input_batch", None)
            request_ids = getattr(input_batch, "req_ids", None)
            if request_ids is None:
                raise RuntimeError("vLLM input_batch.req_ids is unavailable")
            setter(tuple(str(request_id) for request_id in request_ids))
        result = original(runner, *args, **kwargs)
        overlay = getattr(runner, _OVERLAY_ATTR, None)
        if overlay is not None and overlay.store.has_active_requests:
            sampled = kwargs.get("sampled_token_ids")
            if sampled is None and len(args) > 1:
                sampled = args[1]
            if not isinstance(sampled, (list, tuple)):
                sampled = None
            return overlay.apply(runner, result, sampled_token_ids=sampled)
        return result

    setattr(runner_class, "propose_draft_token_ids", with_request_ids)
    setattr(runner_class, _HOOK_MARKER, True)
    return True


def install_vllm_request_id_hook(runner_class: type[Any] | None = None) -> bool:
    """Route current vLLM batch request IDs into a custom proposer (GPU & NPU)."""

    if runner_class is not None:
        return _install_request_id_hook_on_class(runner_class)
    classes = _discover_classes(_DEFAULT_RUNNER_TARGETS)
    if not classes:
        raise ImportError(
            "VLLMBoundaryProposer requires vLLM V1 (GPU or vllm-ascend NPU)"
        )
    installed = False
    for cls in classes:
        if getattr(cls, "propose_draft_token_ids", None) is None:
            continue
        if _install_request_id_hook_on_class(cls):
            installed = True
    return installed


class _VLLMDraftState:
    """Shared request-scoped BoundaryDraftStore bridge for vLLM proposers."""

    def __init__(self, num_speculative_tokens: int) -> None:
        self.k = int(num_speculative_tokens)
        if self.k <= 0:
            raise ValueError("vLLM num_speculative_tokens must be positive")
        self.store = BoundaryDraftStore(
            max_draft_tokens=self.k,
            inject_window=_inject_window_from_env(),
        )
        self._alias_lock = threading.RLock()
        self._request_aliases: dict[str, str] = {}

    def register_draft_bundle(
        self,
        request_id: str,
        draft_token_ids: list[list[int]],
        boundary_token_ids: list[list[int]],
        prompt_token_count: int = 0,
        *,
        candidate_metadata: list[Mapping[str, Any]] | None = None,
        external_request_id: str | None = None,
    ) -> dict[str, Any]:
        if not draft_token_ids:
            raise ValueError("draft bundle must contain at least one candidate")
        if len(boundary_token_ids) != len(draft_token_ids):
            raise ValueError("every draft candidate needs boundary token IDs")
        if candidate_metadata is not None and len(candidate_metadata) != len(
            draft_token_ids
        ):
            raise ValueError("candidate metadata must align with draft candidates")
        external_id = external_request_id or request_id
        drafts = tuple(
            DraftRequest(
                request_id=request_id,
                token_ids=tuple(tokens),
                boundary=DraftBoundary(token_ids=tuple(boundary_token_ids[index])),
                prompt_token_count=prompt_token_count,
                metadata={
                    "candidate_id": str(index),
                    **dict(candidate_metadata[index] if candidate_metadata else {}),
                },
            )
            for index, tokens in enumerate(draft_token_ids)
        )
        with self._alias_lock:
            receipt = self.store.register_bundle(
                DraftBundle(request_id=request_id, drafts=drafts)
            )
            previous = self._request_aliases.get(external_id)
            if previous is not None and previous != request_id:
                self.store.clear(previous)
            self._request_aliases[external_id] = request_id
        return {
            "status": "ok",
            "request_id": external_id,
            "internal_request_id": receipt.request_id,
            "registered": receipt.registered,
            "draft_token_count": receipt.draft_token_count,
            **dict(receipt.details),
        }

    def clear_request(self, request_id: str) -> dict[str, Any]:
        with self._alias_lock:
            internal_request_id = self._request_aliases.pop(
                request_id, request_id
            )
        verification = self.store.take_outcome(internal_request_id)
        return {
            "status": "cleared",
            "request_id": request_id,
            "internal_request_id": internal_request_id,
            "removed": verification is not None,
            **(
                {"verification": verification.to_mapping()}
                if verification is not None
                else {}
            ),
        }

    def clear_all(self) -> dict[str, Any]:
        with self._alias_lock:
            self._request_aliases.clear()
            removed = self.store.clear_all()
        return {"status": "cleared", "removed": removed}

    def status(self) -> dict[str, Any]:
        return asdict(self.store.snapshot())


def _apply_2d_overlay(
    target: Any,
    updates: list[tuple[int, tuple[int, ...]]],
    width: int,
) -> Any:
    copied = target.clone() if hasattr(target, "clone") else target.copy()
    if hasattr(copied, "new_tensor"):
        device = getattr(copied, "device", None)
        is_accelerator = device is not None and getattr(device, "type", "cpu") != "cpu"
        if is_accelerator:
            try:
                import torch

                if len(updates) > 1 and all(len(tokens) == width for _, tokens in updates):
                    row_indices = torch.tensor(
                        [idx for idx, _ in updates], dtype=torch.long
                    ).to(device=device, non_blocking=True)
                    src = torch.tensor(
                        [list(tokens) for _, tokens in updates], dtype=copied.dtype
                    ).to(device=device, non_blocking=True)
                    copied.index_copy_(0, row_indices, src)
                    return copied
                for index, tokens in updates:
                    src = torch.tensor(tokens, dtype=copied.dtype).to(
                        device=device, non_blocking=True
                    )
                    copied[index, : len(tokens)] = src
                return copied
            except Exception:
                pass
        for index, tokens in updates:
            copied[index, : len(tokens)] = copied.new_tensor(tokens)
        return copied
    for index, tokens in updates:
        copied[index, : len(tokens)] = tokens
    return copied


class VLLMBoundaryOverlay(_VLLMDraftState):
    """Overlay D3 boundary drafts onto a native vLLM drafter (GPU & NPU MTP)."""

    def __init__(self, num_speculative_tokens: int) -> None:
        super().__init__(num_speculative_tokens)
        self._gpu_engine: Any = None
        self._gpu_engine_disabled = False

    def _get_gpu_engine(self, result: Any) -> Any | None:
        if self._gpu_engine_disabled:
            return None
        if self._gpu_engine is not None:
            return self._gpu_engine
        if not getattr(result, "is_cuda", False):
            return None
        try:
            from ._vllm_gpu_overlay import TRITON_AVAILABLE, V2GPUOverlayEngine

            if not TRITON_AVAILABLE:
                self._gpu_engine_disabled = True
                return None
            self._gpu_engine = V2GPUOverlayEngine(result.device)
            return self._gpu_engine
        except Exception:
            self._gpu_engine_disabled = True
            return None

    def register_draft_bundle(
        self,
        request_id: str,
        draft_token_ids: list[list[int]],
        boundary_token_ids: list[list[int]],
        prompt_token_count: int = 0,
        *,
        candidate_metadata: list[Mapping[str, Any]] | None = None,
        external_request_id: str | None = None,
    ) -> dict[str, Any]:
        with self._alias_lock:
            gpu = self._gpu_engine
            if gpu is not None:
                if gpu.has_slot(request_id):
                    gpu.sync_request_to_store(request_id, self.store, release=True)
                external_id = external_request_id or request_id
                previous = self._request_aliases.get(external_id)
                if previous is not None and previous != request_id and gpu.has_slot(previous):
                    gpu.sync_request_to_store(previous, self.store, release=True)
            return super().register_draft_bundle(
                request_id,
                draft_token_ids,
                boundary_token_ids,
                prompt_token_count,
                candidate_metadata=candidate_metadata,
                external_request_id=external_request_id,
            )

    def clear_request(self, request_id: str) -> dict[str, Any]:
        with self._alias_lock:
            gpu = self._gpu_engine
            if gpu is not None:
                internal_id = self._request_aliases.get(request_id, request_id)
                if gpu.has_slot(internal_id):
                    gpu.sync_request_to_store(internal_id, self.store, release=True)
            return super().clear_request(request_id)

    def clear_all(self) -> dict[str, Any]:
        with self._alias_lock:
            gpu = self._gpu_engine
            if gpu is not None and gpu.has_any_slots():
                gpu.sync_all_to_store(self.store, release=True)
            return super().clear_all()

    def status(self) -> dict[str, Any]:
        with self._alias_lock:
            gpu = self._gpu_engine
            if gpu is not None and gpu.has_any_slots():
                gpu.sync_all_to_store(self.store, release=False)
            return super().status()

    def _collect_updates(
        self,
        request_ids: Sequence[Any],
        num_tokens_no_spec: Any,
        token_ids_cpu: Any,
        *,
        width: int,
        sampled_token_ids: Sequence[Sequence[int]] | None,
    ) -> list[tuple[int, tuple[int, ...]]]:
        batch_size = len(request_ids)
        check_sampled = (
            isinstance(sampled_token_ids, (list, tuple))
            and len(sampled_token_ids) == batch_size
        )
        items: list[tuple[int, str, Any, int]] = []
        store = self.store
        for index, raw_id in enumerate(request_ids):
            request_id = raw_id if isinstance(raw_id, str) else str(raw_id)
            if not store.has_request(request_id):
                continue
            if check_sampled and not sampled_token_ids[index]:
                continue
            items.append(
                (index, request_id, token_ids_cpu[index], int(num_tokens_no_spec[index]))
            )
        if not items:
            return []
        return [
            (row_index, proposal.token_ids)
            for row_index, proposal in store.offer_batch(items, max_tokens=width)
        ]

    def _apply_value(
        self,
        value: Any,
        request_ids: Sequence[Any],
        num_tokens_no_spec: Any,
        token_ids_cpu: Any,
        sampled_token_ids: Sequence[Sequence[int]] | None,
    ) -> tuple[Any, bool]:
        batch_size = len(request_ids)
        if isinstance(value, list):
            if len(value) != batch_size:
                return value, False
            updates = self._collect_updates(
                request_ids,
                num_tokens_no_spec,
                token_ids_cpu,
                width=self.k,
                sampled_token_ids=sampled_token_ids,
            )
            if not updates:
                return value, False
            updated = list(value)
            for index, tokens in updates:
                updated[index] = list(tokens)
            return updated, True
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) == 2 and int(shape[0]) == batch_size:
            width = min(self.k, int(shape[1]))
            if width <= 0:
                return value, False
            updates = self._collect_updates(
                request_ids,
                num_tokens_no_spec,
                token_ids_cpu,
                width=width,
                sampled_token_ids=sampled_token_ids,
            )
            if not updates:
                return value, False
            return _apply_2d_overlay(value, updates, width), True
        return value, False

    def apply(
        self,
        runner: Any,
        result: Any,
        *,
        sampled_token_ids: Sequence[Sequence[int]] | None = None,
    ) -> Any:
        if not self.store.has_active_requests:
            return result
        input_batch = getattr(runner, "input_batch", None)
        request_ids = getattr(input_batch, "req_ids", None)
        num_tokens_no_spec = getattr(input_batch, "num_tokens_no_spec", None)
        token_ids_cpu = getattr(input_batch, "token_ids_cpu", None)
        if (
            request_ids is None
            or num_tokens_no_spec is None
            or token_ids_cpu is None
        ):
            return result
        if result is None:
            stored = getattr(runner, "_draft_token_ids", None)
            if stored is not None:
                updated_stored, changed = self._apply_value(
                    stored,
                    request_ids,
                    num_tokens_no_spec,
                    token_ids_cpu,
                    sampled_token_ids,
                )
                if changed:
                    setattr(runner, "_draft_token_ids", updated_stored)
            return None
        updated, changed = self._apply_value(
            result,
            request_ids,
            num_tokens_no_spec,
            token_ids_cpu,
            sampled_token_ids,
        )
        if changed:
            return updated
        inner = getattr(result, "draft_token_ids", None)
        if inner is not None:
            inner_ids = getattr(result, "req_ids", None) or request_ids
            updated_inner, inner_changed = self._apply_value(
                inner,
                inner_ids,
                num_tokens_no_spec,
                token_ids_cpu,
                sampled_token_ids,
            )
            if inner_changed:
                try:
                    setattr(result, "draft_token_ids", updated_inner)
                except (AttributeError, TypeError):
                    pass
        return result

    def apply_v2(self, runner: Any, input_batch: Any, result: Any) -> Any:
        """Overlay D3 boundary drafts onto vLLM V2 (0.34+) speculator output."""
        if result is None or not self.store.has_active_requests:
            return result
        request_ids = getattr(input_batch, "req_ids", None)
        req_states = getattr(runner, "req_states", None)
        if request_ids is None or req_states is None:
            return result
        req_map = getattr(req_states, "req_id_to_index", None)
        all_token_ids = getattr(req_states, "all_token_ids", None)
        total_len = getattr(req_states, "total_len", None)
        if not isinstance(req_map, Mapping) or all_token_ids is None or total_len is None:
            return result
        shape = getattr(result, "shape", None)
        batch_size = len(request_ids)
        if shape is None or len(shape) != 2 or int(shape[0]) != batch_size:
            return result
        width = min(self.k, int(shape[1]))
        if width <= 0:
            return result
        store = self.store
        matched_rows: list[tuple[int, str, int]] = []
        for batch_index, raw_id in enumerate(request_ids):
            request_id = raw_id if isinstance(raw_id, str) else str(raw_id)
            if not store.has_request(request_id):
                continue
            state_idx = req_map.get(request_id)
            if state_idx is None:
                continue
            matched_rows.append((batch_index, request_id, int(state_idx)))
        if not matched_rows:
            return result
        tokens_buf = getattr(all_token_ids, "gpu", all_token_ids)
        total_len_buf = getattr(total_len, "gpu", total_len)
        with self._alias_lock:
            gpu_engine = self._get_gpu_engine(result)
            if gpu_engine is not None:
                matched_rows = gpu_engine.apply(
                    store,
                    matched_rows,
                    tokens_buf,
                    total_len_buf,
                    result,
                    width,
                )
                if not matched_rows:
                    return result
        state_indices = [state_idx for _, _, state_idx in matched_rows]
        if hasattr(total_len_buf, "tolist"):
            lengths = total_len_buf[state_indices].tolist()
        else:
            lengths = [int(total_len_buf[idx]) for idx in state_indices]
        items = [
            (batch_index, request_id, tokens_buf[state_idx], int(seq_len))
            for (batch_index, request_id, state_idx), seq_len in zip(
                matched_rows, lengths
            )
            if int(seq_len) > 0
        ]
        if not items:
            return result
        updates = [
            (row_index, proposal.token_ids)
            for row_index, proposal in store.offer_batch(items, max_tokens=width)
        ]
        if not updates:
            return result
        return _apply_2d_overlay(result, updates, width)


class VLLMBoundaryProposer(_VLLMDraftState):
    """vLLM ``custom_class`` proposer backed by ``BoundaryDraftStore``.

    Configure vLLM with this fully qualified class name and register drafts via
    the worker RPC bridge. Rows without a matching registered draft return no
    proposal, preserving ordinary target-model decoding.
    """

    def __init__(self, vllm_config: Any) -> None:
        speculative_config = getattr(vllm_config, "speculative_config", None)
        if speculative_config is None:
            raise ValueError("vLLM speculative_config is required")
        super().__init__(int(getattr(speculative_config, "num_speculative_tokens", 0)))
        self._request_ids: tuple[str, ...] = ()
        install_vllm_request_id_hook()
        install_vllm_worker_rpc()

    def set_request_ids(self, request_ids: tuple[str, ...]) -> None:
        self._request_ids = tuple(str(request_id) for request_id in request_ids)

    def propose(
        self,
        sampled_token_ids: list[list[int]],
        num_tokens_no_spec: Any,
        token_ids_cpu: Any,
        slot_mappings: Any = None,
    ) -> list[list[int]]:
        del slot_mappings
        batch_size = len(sampled_token_ids)
        store = self.store
        if (
            not store.has_active_requests
            or len(self._request_ids) != batch_size
        ):
            return [[] for _ in range(batch_size)]

        items: list[tuple[int, str, Any, int]] = []
        request_ids = self._request_ids
        for index, sampled_ids in enumerate(sampled_token_ids):
            if not sampled_ids:
                continue
            request_id = request_ids[index]
            if not store.has_request(request_id):
                continue
            items.append(
                (index, request_id, token_ids_cpu[index], int(num_tokens_no_spec[index]))
            )
        proposals: list[list[int]] = [[] for _ in range(batch_size)]
        if not items:
            return proposals
        for row_index, proposal in store.offer_batch(items, max_tokens=self.k):
            proposals[row_index] = list(proposal.token_ids)
        return proposals

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
