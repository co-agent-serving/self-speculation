from __future__ import annotations

import asyncio
import gzip
import json
import unittest
from typing import Any

import httpx
from fastapi.testclient import TestClient

from self_speculation import (
    CallableDraftFeedback,
    CallableEngine,
    CandidateBundleBuilder,
    GatewayConfig,
    SelfSpeculationControlPlane,
    SnapshotForkRunner,
    StreamChunk,
    build_special_tag_encoder,
    create_gateway_app,
)


class _FakeTokenizer:
    all_special_tokens = ("<think>", "</think>", "<tool_call>", "</tool_call>")

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(int(i)) for i in ids)

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        del add_generation_prompt
        thinking = kwargs.get("enable_thinking", True)
        rendered = f"[thinking={thinking}|tools={len(tools or ())}]" + "|".join(
            f"{m.get('role')}:{m.get('content')}" for m in messages
        ) + "<think>\n"
        return self.encode(rendered) if tokenize else rendered


class _SegmentTokenizer(_FakeTokenizer):
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special and text in self.all_special_tokens:
            return [1000 + self.all_special_tokens.index(text)]
        return [ord(ch) for ch in text]


class _AsyncSSEStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self):
        yield self._data


class GatewayTest(unittest.TestCase):
    def _make_gateway(self, upstream_handler, *, auth_token: str | None = None):
        tokenizer = _FakeTokenizer()
        encode = build_special_tag_encoder(tokenizer)
        feedback = CallableDraftFeedback(lambda bundle: {"registered": True, "count": len(bundle.drafts)})
        fork_engine = CallableEngine(lambda _req: iter([StreamChunk(text="")]))
        runner = SnapshotForkRunner(
            fork_engine,
            encode,
            prompt_renderer=lambda req: tokenizer.apply_chat_template(req.messages, tools=req.tools, tokenize=False),
            token_decoder=lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False),
            max_draft_tokens=32,
            cache_policy="prefer",
        )
        cp = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(encode, max_candidates=16, max_draft_tokens=32),
            fork_runner=runner,
        )
        events: list[dict] = []
        proxy_client = httpx.AsyncClient(
            base_url="http://upstream.test",
            transport=httpx.MockTransport(upstream_handler),
        )
        app = create_gateway_app(
            GatewayConfig(model="Qwen/Qwen3.5-35B-A3B", upstream_url="http://upstream.test", auth_token=auth_token),
            tokenizer=tokenizer,
            control_plane=cp,
            proxy_client=proxy_client,
            on_event=events.append,
        )
        return app, cp, events

    def test_special_tag_encoder_uses_tokenize_segment(self) -> None:
        enc = build_special_tag_encoder(_SegmentTokenizer())
        ids = enc("ab<tool_call>x</tool_call>")
        self.assertEqual(ids, [ord("a"), ord("b"), 1002, ord("x"), 1003])

    def test_actor_stream_captures_tokens_strips_prompt_echo_and_shares_drafter_kv(self) -> None:
        seen_upstream: list[tuple[str, dict]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            seen_upstream.append((request.url.path, payload))
            if request.url.path == "/v1/chat/completions":
                prompt_text = "[thinking=True|tools=1]user:inspect<think>\n"
                prompt_ids = [ord(c) for c in prompt_text]
                sse = (
                    f'data: {json.dumps({"id": "c1", "prompt_token_ids": prompt_ids, "prompt_text": prompt_text, "choices": [{"index": 0, "delta": {"content": "hi"}, "token_ids": [104, 105]}]})}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
            if request.url.path == "/v1/completions":
                sse = (
                    f'data: {json.dumps({"choices": [{"text": "read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"}]})}\n\n'
                    f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 9}})}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, stream=_AsyncSSEStream(sse.encode("utf-8")), headers={"content-type": "text/event-stream"})
            return httpx.Response(404)

        app, cp, events = self._make_gateway(handler, auth_token="secret")
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        messages = [{"role": "user", "content": "inspect"}]
        auth_headers = {"authorization": "Bearer secret"}
        with TestClient(app) as client:
            actor_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "request_id": "req-actor-1",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "chat_template_kwargs": {"enable_thinking": True},
            }
            resp = client.post(
                "/v1/chat/completions",
                content=gzip.compress(json.dumps(actor_body).encode("utf-8")),
                headers={**auth_headers, "content-type": "application/json", "content-encoding": "gzip"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertNotIn("prompt_token_ids", resp.text)
            self.assertNotIn("prompt_text", resp.text)
            self.assertTrue(seen_upstream[0][1].get("return_token_ids"))
            self.assertIsNotNone(cp.fork_runner._actors.get("req-actor-1"))

            drafter_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            dresp = client.post("/v1/chat/completions", json=drafter_body, headers=auth_headers)
            self.assertEqual(dresp.status_code, 200)
            self.assertEqual(seen_upstream[1][0], "/v1/completions")
            self.assertIsInstance(seen_upstream[1][1]["prompt"], list)
            data_lines = [
                json.loads(line[5:].strip())
                for line in dresp.text.splitlines()
                if line.startswith("data:") and line[5:].strip() != "[DONE]"
            ]
            tc_chunks = [c for c in data_lines if c.get("choices") and c["choices"][0].get("delta", {}).get("tool_calls")]
            self.assertEqual(len(tc_chunks), 1)
            fn = tc_chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]
            self.assertEqual(fn["name"], "read")
            self.assertEqual(json.loads(fn["arguments"]), {"path": "a.py"})
            self.assertTrue(
                any(
                    e.get("event") == "drafter_kv_shared"
                    and e.get("cache_mode") == "exact_ids"
                    and e.get("early_stop") is True
                    and e.get("single_call") is True
                    for e in events
                )
            )

    def test_gzip_middleware_on_control_routes_and_auth_check(self) -> None:
        app, _cp, _events = self._make_gateway(lambda _req: httpx.Response(200, json={"ok": True}), auth_token="secret")
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/self-speculation/capabilities").status_code, 401)
            headers = {"authorization": "Bearer secret", "content-type": "application/json", "content-encoding": "gzip"}
            body = gzip.compress(json.dumps({"request_id": "req-gz"}).encode("utf-8"))
            resp = client.post("/self-speculation/clear", content=body, headers=headers)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "cleared")
            bad = client.post("/self-speculation/clear", content=b"not-gzip", headers=headers)
            self.assertEqual(bad.status_code, 400)

    def test_concurrent_drafter_coalesces_on_actor_prefill(self) -> None:
        async def _run() -> None:
            app, cp, _events = self._make_gateway(lambda _req: httpx.Response(200, json={"ok": True}))
            del app
            tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
            messages = [{"role": "user", "content": "coalesce"}]
            actor_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "request_id": "req-coalesce",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "chat_template_kwargs": {"enable_thinking": True},
            }
            drafter_body = {
                "model": "Qwen/Qwen3.5-35B-A3B",
                "stream": True,
                "messages": messages,
                "tools": tools,
                "tool_choice": "required",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            cp.register_actor_context("req-coalesce", actor_body, wait_for_prefill=True)
            wait_task = asyncio.create_task(cp.acquire_prefix_prefill(drafter_body, timeout_s=1.0))
            await asyncio.sleep(0.01)
            self.assertFalse(wait_task.done())
            cp.register_actor_token_ids("req-coalesce", [10, 20, 30], prompt_text="<|im_start|>assistant\n<think>\n")
            release = await wait_task
            release(False)
            render_calls = 0

            def fail_render(*_args: Any) -> str:
                nonlocal render_calls
                render_calls += 1
                return "unexpected"

            plan = cp.plan_kv_shared_chat_request(
                drafter_body,
                render_prompt=fail_render,
                encode_tokens=lambda text: [ord(ch) for ch in text[:4]],
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan["cache_mode"], "exact_ids")
            self.assertEqual(render_calls, 0)
            self.assertEqual(plan["completion_body"]["prompt"][:3], [10, 20, 30])

            # Drafter arriving before Actor via x-speculation-actor-id waits for Actor's exact prompt IDs.
            early_messages = [{"role": "user", "content": "drafter-before-actor"}]
            early_actor = {**actor_body, "request_id": "req-late-actor", "messages": early_messages}
            early_drafter = {**drafter_body, "messages": early_messages}
            early_wait = asyncio.create_task(
                cp.acquire_prefix_prefill(early_drafter, timeout_s=1.0, actor_request_id="req-late-actor")
            )
            await asyncio.sleep(0.01)
            self.assertFalse(early_wait.done())
            cp.register_actor_context("req-late-actor", early_actor, wait_for_prefill=True)
            cp.register_actor_token_ids("req-late-actor", [40, 50, 60], prompt_text="<|im_start|>assistant\n<think>\n")
            (await early_wait)(False)
            early_plan = cp.plan_kv_shared_chat_request(
                early_drafter, render_prompt=fail_render, encode_tokens=lambda text: [ord(ch) for ch in text[:4]]
            )
            self.assertIsNotNone(early_plan)
            self.assertEqual(early_plan["cache_mode"], "exact_ids")
            self.assertEqual(early_plan["completion_body"]["prompt"][:3], [40, 50, 60])
            self.assertEqual(render_calls, 0)

            # Drafter arriving AFTER Actor registered (still prefilling) waits cleanly via bool prefill_ready.
            late_messages = [{"role": "user", "content": "drafter-after-actor"}]
            late_actor = {**actor_body, "request_id": "req-early-actor", "messages": late_messages}
            late_drafter = {**drafter_body, "messages": late_messages}
            cp.register_actor_context("req-early-actor", late_actor, wait_for_prefill=True)
            late_wait = asyncio.create_task(
                cp.acquire_prefix_prefill(late_drafter, timeout_s=1.0, actor_request_id="req-early-actor")
            )
            await asyncio.sleep(0.01)
            self.assertFalse(late_wait.done())
            cp.register_actor_token_ids("req-early-actor", [70, 80, 90], prompt_text="<|im_start|>assistant\n<think>\n")
            (await late_wait)(False)
            late_plan = cp.plan_kv_shared_chat_request(
                late_drafter, render_prompt=fail_render, encode_tokens=lambda text: [ord(ch) for ch in text[:4]]
            )
            self.assertEqual(late_plan["cache_mode"], "exact_ids")
            self.assertEqual(late_plan["completion_body"]["prompt"][:3], [70, 80, 90])

            # Concurrent Drafters without an Actor ID coalesce behind the first Drafter's prefill.
            drafter_pre = {**drafter_body, "messages": [{"role": "user", "content": "drafter-first"}]}
            leader_release = await cp.acquire_prefix_prefill(drafter_pre, timeout_s=1.0)
            follower_task = asyncio.create_task(cp.acquire_prefix_prefill(drafter_pre, timeout_s=1.0))
            await asyncio.sleep(0.01)
            self.assertFalse(follower_task.done())
            leader_release(True)
            (await follower_task)(False)
            # Subsequent Drafter on the warmed prefix returns immediately without waiting.
            (await cp.acquire_prefix_prefill(drafter_pre, timeout_s=1.0))(False)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
