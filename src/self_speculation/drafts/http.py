"""HTTP side-channel adapters for D3-capable inference services."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING
from urllib.parse import quote

from ..models import json_dumps_bytes, json_loads
from .base import DraftBundle, DraftReceipt, DraftRequest, DraftVerificationOutcome
from .callable import normalize_draft_receipt

if TYPE_CHECKING:
    import httpx


class DraftFeedbackHTTPError(RuntimeError):
    pass


def _httpx() -> Any:
    try:
        import httpx
    except ImportError as error:  # pragma: no cover - exercised without the extra
        raise ImportError("HTTPDraftFeedback requires: pip install 'self-speculation[http]'") from error
    return httpx


def _draft_payload(draft: DraftRequest) -> dict[str, Any]:
    return {
        "text": draft.text,
        "token_ids": list(draft.token_ids),
        "boundary": None if draft.boundary is None else {"text": draft.boundary.text, "token_ids": list(draft.boundary.token_ids)},
        "prompt_token_count": draft.prompt_token_count,
        "tool_calls": [
            {"name": c.name, "arguments": c.arguments, "id": c.call_id, "index": c.index, "format": c.format, "raw": c.raw}
            for c in draft.tool_calls
        ],
        "metadata": dict(draft.metadata),
    }


class HTTPDraftFeedback:
    """Replace request-scoped draft candidates through a sidecar."""

    def __init__(
        self,
        base_url: str,
        *,
        submit_path: str = "/drafts",
        clear_path: str = "/drafts/{request_id}",
        clear_method: str = "DELETE",
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = 30.0,
        client: "httpx.AsyncClient | None" = None,
        name: str = "http-draft-feedback",
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not submit_path.startswith("/") or not clear_path.startswith("/"):
            raise ValueError("HTTP draft paths must start with '/'")
        if not clear_method.strip():
            raise ValueError("clear_method must not be empty")
        module = _httpx()
        self.base_url, self.submit_path, self.clear_path = base_url.rstrip("/"), submit_path, clear_path
        self.clear_method, self.api_key, self.timeout, self.name = clear_method.upper(), api_key, timeout, name
        self.headers = dict(headers or {})
        self._base_headers = dict(self.headers)
        if self.api_key and "Authorization" not in self._base_headers:
            self._base_headers["Authorization"] = f"Bearer {self.api_key}"
        self._json_headers = {**self._base_headers}
        self._json_headers.setdefault("Content-Type", "application/json")
        self._submit_url = self.base_url + self.submit_path
        self._client = client or module.AsyncClient(limits=module.Limits(max_connections=64, max_keepalive_connections=32))
        self._owns_client = client is None

    def _headers(self) -> dict[str, str]:
        return dict(self._base_headers)

    def submit_payload(self, bundle: DraftBundle) -> Mapping[str, Any]:
        return {"request_id": bundle.request_id, "drafts": [_draft_payload(d) for d in bundle.drafts], "metadata": dict(bundle.metadata)}

    def clear_payload(self, request_id: str) -> Mapping[str, Any] | None:
        return None

    def _url(self, path: str, request_id: str | None = None) -> str:
        return self.base_url + (path if request_id is None else path.replace("{request_id}", quote(request_id, safe="")))

    @staticmethod
    def _response_payload(response: "httpx.Response") -> Any:
        if not response.content:
            return None
        try:
            payload = json_loads(response.content)
        except ValueError as error:
            raise DraftFeedbackHTTPError("draft sidecar returned invalid JSON") from error
        if isinstance(payload, Mapping) and (payload.get("error") or str(payload.get("status", "")).lower() in {"error", "failed", "failure"}):
            raise DraftFeedbackHTTPError(str(payload.get("error") or payload))
        return payload

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        payload = self.submit_payload(bundle)
        response = await self._client.post(
            self._submit_url,
            content=json_dumps_bytes(payload if type(payload) is dict else dict(payload)),
            headers=self._json_headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return normalize_draft_receipt(self._response_payload(response), bundle)

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        payload = self.clear_payload(request_id)
        request_kwargs: dict[str, Any] = {"headers": self._base_headers, "timeout": self.timeout}
        if payload is not None:
            request_kwargs["headers"] = self._json_headers
            request_kwargs["content"] = json_dumps_bytes(payload if type(payload) is dict else dict(payload))
        response = await self._client.request(self.clear_method, self._url(self.clear_path, request_id), **request_kwargs)
        response.raise_for_status()
        response_payload = self._response_payload(response)
        verification = response_payload.get("verification") if isinstance(response_payload, Mapping) else None
        return DraftVerificationOutcome.from_mapping(request_id, verification) if isinstance(verification, Mapping) else None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "HTTPDraftFeedback":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()


class SporkHTTPDraftFeedback(HTTPDraftFeedback):
    """Compatibility adapter for SPORK's original global vLLM sidecar."""

    def __init__(self, base_url: str, **kwargs: Any) -> None:
        kwargs.setdefault("submit_path", "/spork/set_tokens")
        kwargs.setdefault("clear_path", "/spork/clear")
        kwargs.setdefault("clear_method", "POST")
        kwargs.setdefault("name", "spork-http-draft-feedback")
        super().__init__(base_url, **kwargs)

    def submit_payload(self, bundle: DraftBundle) -> Mapping[str, Any]:
        if len(bundle.drafts) != 1:
            raise ValueError("original SPORK feedback accepts one draft only")
        draft = bundle.drafts[0]
        if not draft.token_ids:
            raise ValueError("SPORK HTTP feedback requires tokenized draft content")
        return {
            "request_id": draft.request_id,
            "draft_tokens": list(draft.token_ids),
            "prompt_len": draft.prompt_token_count or 0,
        }
