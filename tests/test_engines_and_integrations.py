from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import AsyncIterator
from types import SimpleNamespace

import httpx
import numpy as np

from self_speculation import (
    CallableEngine,
    DraftBoundary,
    DraftBundle,
    DraftRequest,
    EngineCapabilities,
    ForkCompletedEvent,
    ForkController,
    InferenceRequest,
    OpenAICompatibleEngine,
    PrefixForkBuilder,
    SGLangHTTPDraftFeedback,
    StreamChunk,
    StreamSnapshot,
    ToolCallEvent,
    VLLMNativeEngine,
    default_decoder,
    first_output_trigger,
    fit_request_to_context,
)
from self_speculation.integrations import sglang as sglang_integration


def _sse(*payloads: object) -> bytes:
    return ("".join(f"data: {json.dumps(p)}\n\n" for p in payloads) + "data: [DONE]\n\n").encode()


class EnginesAndIntegrationsTest(unittest.IsolatedAsyncioTestCase):
    async def test_controller_forks_decodes_and_emits_events(self) -> None:
        async def fake_stream(req: InferenceRequest) -> AsyncIterator[StreamChunk]:
            if "<tool_call>" in (req.prompt or ""):
                yield StreamChunk(
                    text='<tool_call>\n{"name":"read","arguments":{"path":"a.txt"}}\n</tool_call>',
                    finish_reason="stop",
                    usage={"cache_read_tokens": 5},
                )
            else:
                yield StreamChunk(text="thinking ", token_ids=(1,))
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                yield StreamChunk(text="done", finish_reason="stop")

        engine = CallableEngine(
            fake_stream,
            capabilities=EngineCapabilities(prompt=True, prefix_cache=True),
        )
        controller = ForkController(
            engine,
            PrefixForkBuilder(forced_prefix="<tool_call>\n"),
            default_decoder,
            trigger=first_output_trigger,
        )
        events = [e async for e in controller.stream(InferenceRequest(prompt="prompt", request_id="r1"))]
        tool_events = [e for e in events if isinstance(e, ToolCallEvent)]
        self.assertEqual([(e.tool_call.name, e.tool_call.arguments) for e in tool_events], [("read", {"path": "a.txt"})])
        self.assertTrue(any(isinstance(e, ForkCompletedEvent) for e in events))

    async def test_openai_compatible_engine_streams_completions_and_budget(self) -> None:
        seen_bodies: list[dict] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen_bodies.append(json.loads(req.content))
            return httpx.Response(
                200,
                content=_sse(
                    {
                        "choices": [{
                            "index": 0, "text": "tool", "token_ids": [7],
                            "logprobs": {"tokens": ["tool"], "token_logprobs": [-0.1], "top_logprobs": [{"tool": -0.1}]},
                            "finish_reason": None,
                        }]
                    },
                    {"choices": [{"index": 0, "text": "", "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 8}}},
                ),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            engine = OpenAICompatibleEngine(
                "http://engine/v1", client=client, max_context_tokens=12,
                prompt_token_counter=lambda r: len(r.prompt or ""),
            )
            bounded, budget = await fit_request_to_context(engine, InferenceRequest(prompt="12345678", max_tokens=9))
            self.assertEqual((bounded.max_tokens, budget.prompt_tokens if budget else None), (4, 8))
            chunks = [c async for c in engine.stream(InferenceRequest(prompt="P", extra={"prompt_token_ids": [1, 2, 3]}))]
            self.assertEqual(chunks[0].token_ids, (7,))
            self.assertEqual(chunks[1].usage["cache_read_tokens"], 8)
            self.assertEqual(seen_bodies[0]["prompt"], [1, 2, 3])

    async def test_vllm_native_and_sglang_worker_integration(self) -> None:
        async def gen(prompt, sampling_params, request_id):
            yield SimpleNamespace(outputs=[SimpleNamespace(text="hi", token_ids=[4], finish_reason="stop", logprobs=None)], prompt_token_ids=[1, 2], num_cached_tokens=2)

        native = VLLMNativeEngine(SimpleNamespace(generate=gen), sampling_params_factory=lambda req: req.max_tokens)
        out = [c async for c in native.stream(InferenceRequest(prompt="p", request_id="n1"))]
        self.assertEqual((out[0].text, out[0].usage["cache_read_tokens"]), ("hi", 2))

        worker = SimpleNamespace()
        sglang_integration._worker_init(lambda w: (setattr(w, "draft_token_num", 4), setattr(w, "enable_overlap", False)), worker)

        def sglang_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if req.url.path == "/add_external_corpus":
                c = sglang_integration._add_external_corpus(lambda *_: 0, worker, body["corpus_id"], [[99]])
                sglang_integration._commit_corpus_load(lambda *_: None, worker, body["corpus_id"], c)
                return httpx.Response(200, json={"success": True, "corpus_id": body["corpus_id"], "loaded_token_count": c})
            sglang_integration._remove_external_corpus(lambda *_: None, worker, body["corpus_id"])
            return httpx.Response(200, json={"success": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(sglang_handler)) as client:
            fb = SGLangHTTPDraftFeedback("http://sglang", client=client)
            receipt = await fb.submit(DraftBundle("r", (DraftRequest("r", token_ids=(10, 11), boundary=DraftBoundary(token_ids=(9,))),)))
            self.assertTrue(receipt.registered)
            batch = SimpleNamespace(
                reqs=[SimpleNamespace(rid="r", origin_input_ids=[1], output_ids=[9])],
                grammar_needs_sync=lambda: False,
            )
            drafts, _ = sglang_integration._prepare_draft_tokens(
                lambda *_: (np.asarray([2, 3, 4, 5], dtype=np.int64), np.eye(4, dtype=np.int64).reshape(-1)),
                worker, batch,
            )
            self.assertEqual(drafts.tolist(), [10, 11, 11, 11])
            await fb.clear("r")


if __name__ == "__main__":
    unittest.main()
