from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator, Sequence

import httpx
from fastapi import FastAPI

from self_speculation import (
    CandidateBundleBuilder,
    ControlRequestClosedError,
    DraftBundle,
    DraftReceipt,
    DraftVerificationOutcome,
    DraftVerificationStep,
    EngineCacheReuseError,
    EngineCapabilities,
    InferenceRequest,
    SelfSpeculationControlPlane,
    SnapshotForkRunner,
    StreamChunk,
    TokenLogprob,
    install_self_speculation_routes,
)
from self_speculation.control_plane import _tool_name_logprobs


def tokenize(text: str) -> list[int]:
    return [ord(ch) for ch in text]


class FakeFeedback:
    def __init__(self, *, fail_status: int | None = None, gate: asyncio.Event | None = None, verification: DraftVerificationOutcome | None = None) -> None:
        self.submitted: list[DraftBundle] = []
        self.cleared: list[str] = []
        self.fail_status, self.gate, self.verification = fail_status, gate, verification
        self.started = asyncio.Event()

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.fail_status is not None:
            err = RuntimeError("inactive")
            err.response = type("R", (), {"status_code": self.fail_status})()  # type: ignore[attr-defined]
            raise err
        self.submitted.append(bundle)
        return DraftReceipt(
            request_id=bundle.request_id, registered=True,
            draft_token_count=max((len(d.token_ids) for d in bundle.drafts), default=0),
            details={"candidate_count": len(bundle.drafts)},
        )

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        self.cleared.append(request_id)
        return self.verification


class FakeEngine:
    name = "fake-engine"

    def __init__(self, chunks: Sequence[StreamChunk] | None = None, *, capabilities: EngineCapabilities | None = None, gate: asyncio.Event | None = None, on_chunk: object | None = None) -> None:
        self.capabilities = capabilities or EngineCapabilities(
            prompt=True, chat=True, logprobs=True, prefix_cache=True, cache_read_reporting=True, stop_str_in_output=True,
        )
        self.chunks = list(chunks) if chunks is not None else [
            StreamChunk(
                text='read","arguments":{"path":"a.txt"}}\n</tool_call>', token_ids=(1, 2, 3, 4),
                logprobs=(TokenLogprob("read", -0.1), TokenLogprob("a.txt", -0.2)),
                finish_reason="stop", usage={"cache_read_tokens": 12, "prompt_tokens": 20},
            )
        ]
        self.gate, self.on_chunk, self.requests, self.started, self.closed = gate, on_chunk, [], asyncio.Event(), False

    async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            for idx, chunk in enumerate(self.chunks):
                if callable(self.on_chunk):
                    self.on_chunk(idx, request)
                yield chunk
        finally:
            self.closed = True


class CandidateBundleBuilderTest(unittest.IsolatedAsyncioTestCase):
    async def test_builds_caches_and_resolves_profiles(self) -> None:
        calls = 0
        def counting_tok(text: str) -> list[int]:
            nonlocal calls
            calls += 1
            return tokenize(text)

        builder = CandidateBundleBuilder(counting_tok, max_candidates=2, max_draft_tokens=64)
        payload = {
            "request_id": "req-1", "actor_profile": "qwen4_xml",
            "candidates": [{
                "id": "cand-a", "sources": ["pattern-aware"],
                "action_identity": {"version": 1, "predicted_action_id": "cand-a", "execution_action_id": "cand-a", "projected": False},
                "tool_call": {"name": "read", "arguments": {"path": "a.txt"}},
            }],
        }
        b1 = await builder.build(payload)
        first_calls = calls
        b2 = await builder.build(payload)
        self.assertEqual(calls, first_calls)
        self.assertEqual(b1.drafts[0].boundary.text, "<tool_call>")
        self.assertEqual(b1.drafts[0].token_ids, b2.drafts[0].token_ids)
        self.assertIn("<function=read>", b1.drafts[0].text)

        dsml = await builder.build({
            "request_id": "req-2", "actor_profile": "auto", "model": {"id": "deepseek-ai/DeepSeek-V4"},
            "candidates": [{"id": "c", "tool_call": {"name": "read", "arguments": {"path": "x"}}}],
        })
        self.assertEqual(dsml.drafts[0].metadata["profile"]["profile"]["id"], "deepseek_v4_dsml")
        with self.assertRaisesRegex(ValueError, "boundary must match"):
            await builder.build({**payload, "boundary": "<wrong>"})
        with self.assertRaisesRegex(ValueError, "exceeds"):
            await builder.build({"request_id": "req-3", "candidates": [{"tool_call": {"name": n, "arguments": {}}} for n in "abc"]})


class SelfSpeculationControlPlaneTest(unittest.IsolatedAsyncioTestCase):
    def _plane(self, engine: FakeEngine, feedback: FakeFeedback | None = None, *, max_draft_tokens: int = 128, max_self_drafts: int = 2, prewarm_wait_s: float = 0.0, token_decoder=None) -> tuple[SelfSpeculationControlPlane, FakeFeedback]:
        fb = feedback or FakeFeedback()
        runner = SnapshotForkRunner(engine=engine, tokenizer=tokenize, max_draft_tokens=max_draft_tokens, prewarm_wait_s=prewarm_wait_s, token_decoder=token_decoder)
        return SelfSpeculationControlPlane(fb, CandidateBundleBuilder(tokenize, max_draft_tokens=max_draft_tokens), fork_runner=runner, max_self_drafts=max_self_drafts), fb

    async def test_merges_dedups_and_installs_http_routes(self) -> None:
        engine = FakeEngine()
        verification = DraftVerificationOutcome(
            request_id="actor-1",
            steps=(DraftVerificationStep(candidate_index=0, drafted_tokens=4, accepted_tokens=3),),
        )
        plane, fb = self._plane(engine, FakeFeedback(verification=verification))
        await plane.submit_candidates({
            "request_id": "actor-1",
            "candidates": [
                {"id": "ext-1", "sources": ["drafter"], "tool_call": {"name": "read", "arguments": {"path": "a.txt"}}},
                {"id": "ext-2", "sources": ["pattern-aware"], "tool_call": {"name": "grep", "arguments": {"q": "x"}}},
            ],
        })
        receipt = await plane.fork({
            "request_id": "actor-1",
            "context": {"prompt": "<|im_start|>assistant\n<think>\n"},
            "snapshot": {"generated_text": "check a.txt", "token_count": 3},
            "options": {"require_logprobs": True, "max_calls": 1},
        })
        self.assertTrue(receipt.registered)
        # Agreeing self-fork merges metadata with ext-1 rather than duplicating.
        self.assertEqual(len(fb.submitted[-1].drafts), 2)
        self.assertIn("self-speculation", fb.submitted[-1].drafts[0].metadata["sources"])
        self.assertIn("drafter", fb.submitted[-1].drafts[0].metadata["sources"])
        self.assertEqual(engine.requests[0].stop, ("</tool_call>",))
        self.assertIn("</think>", engine.requests[0].prompt or "")

        # Repeated unchanged fork skips redundant D3 submit.
        before = len(fb.submitted)
        await plane.fork({
            "request_id": "actor-1",
            "context": {"prompt": "<|im_start|>assistant\n<think>\n"},
            "snapshot": {"generated_text": "check a.txt", "attempt": 2},
        })
        self.assertEqual(len(fb.submitted), before)

        app = FastAPI()
        self.assertTrue(install_self_speculation_routes(app, plane, provider=True, prewarmed_context=True))
        self.assertFalse(install_self_speculation_routes(app, plane))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://cp") as client:
            caps = (await client.get("/self-speculation/capabilities")).json()
            self.assertTrue(caps["capabilities"]["fork"] and caps["prewarmed_context"])
            cleared = (await client.post("/self-speculation/clear", json={"request_id": "actor-1"})).json()
            self.assertEqual(cleared["verification"]["num_accepted_draft_tokens"], 3)
            late = await client.post("/self-speculation/fork", json={
                "request_id": "actor-1", "context": {"prompt": "p"}, "snapshot": {"generated_text": ""},
            })
            self.assertEqual(late.status_code, 409)

    async def test_qwen4_xml_coercion_multi_call_and_per_call_logprobs(self) -> None:
        xml = (
            "<function=read><parameter=path>a.txt</parameter><parameter=limit>10</parameter></function></tool_call>\n"
            "<tool_call>\n<function=grep><parameter=pattern>foo</parameter></function></tool_call>"
        )
        engine = FakeEngine([
            StreamChunk(
                text=xml,
                token_ids=tuple(range(1, 12)),
                logprobs=(
                    TokenLogprob("<function=read><parameter=path>a.txt</parameter><parameter=limit>10</parameter></function></tool_call>\n", -0.1),
                    TokenLogprob("<tool_call>\n<function=grep><parameter=pattern>foo</parameter></function></tool_call>", -0.4),
                ),
                finish_reason="stop",
                usage={"cache_read_tokens": 50, "prompt_tokens": 60},
            )
        ])
        plane, _ = self._plane(engine)
        receipt = await plane.fork({
            "request_id": "q4",
            "model": {"id": "Qwen/Qwen4-35B-A3B"},
            "context": {
                "prompt": "<|im_start|>assistant\n<think>\n",
                "tools": [{
                    "type": "function",
                    "function": {"name": "read", "parameters": {"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}},
                }],
            },
            "snapshot": {"generated_text": ""},
            "options": {"actor_profile": "qwen4_xml", "max_calls": 2, "require_logprobs": True},
        })
        obs = receipt.details["bundle"]["candidates"][0]
        self.assertEqual(len(obs["tool_calls"]), 2)
        self.assertEqual(obs["tool_calls"][0]["arguments"]["limit"], 10)
        self.assertEqual(len(obs["fork"]["logprobs"]["per_call"]), 2)

        # Tool name logprobs skip earlier argument occurrences of the tool name.
        stats = _tool_name_logprobs(
            (TokenLogprob('{"arg":"read"} ', -2.0), TokenLogprob("<function=", -0.5), TokenLogprob("read", -0.05), TokenLogprob(">", -0.01)),
            (type("C", (), {"name": "read", "raw": "<function=read>"})(),),
        )
        self.assertAlmostEqual(stats["minimum"], -0.05)

    async def test_exact_token_ids_prewarm_and_superseded_cancellation(self) -> None:
        gate = asyncio.Event()
        engine = FakeEngine(
            [
                StreamChunk(
                    text='<function=read><parameter=path>a</parameter></function></tool_call>',
                    token_ids=(1, 2, 3),
                    usage={"cache_read_tokens": 20},
                ),
                StreamChunk(text=" trailing prose", token_ids=(4, 5)),
            ],
            gate=gate,
        )
        plane, fb = self._plane(engine, prewarm_wait_s=0.5, token_decoder=lambda ids: "<think>\n")
        # Zero-chunk fork waits for prewarmed exact prompt token IDs.
        fork_task = asyncio.create_task(plane.fork({
            "request_id": "prewarm",
            "snapshot": {"generated_text": "", "attempt": 2},
            "options": {"actor_profile": "qwen4_xml", "async_feedback": True},
        }))
        await asyncio.sleep(0.01)
        plane.register_actor_context("prewarm", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]}, wait_for_prefill=True)
        plane.register_actor_token_ids("prewarm", [101, 102, 103])
        plane.append_actor_generated_token_ids("prewarm", [201])
        gate.set()
        receipt = await fork_task
        self.assertTrue(receipt.details.get("d3_async"))
        self.assertEqual(engine.requests[0].extra["prompt_token_ids"][:4], [101, 102, 103, 201])
        self.assertTrue(engine.closed)  # early stop on non-tool trailing text

        # Stale attempt rejected; clear drains background feedback.
        with self.assertRaises(ControlRequestClosedError):
            await plane.fork({"request_id": "prewarm", "snapshot": {"generated_text": "", "attempt": 1}})
        await plane.clear("prewarm")
        self.assertIn("prewarm", fb.cleared)

        # In-flight fork aborts immediately when Actor crosses </think><tool_call> and diverges.
        def on_chunk(idx: int, _req: InferenceRequest) -> None:
            if idx == 1:
                plane_late.append_actor_generated_token_ids("late", tokenize("</think>\n<tool_call>\n<function=bash"))

        late_engine = FakeEngine(
            [
                StreamChunk(text="<function=read", token_ids=tokenize("<function=read")),
                StreamChunk(text="><parameter=", token_ids=tokenize("><parameter=")),
            ],
            on_chunk=on_chunk,
        )
        plane_late, _ = self._plane(late_engine, token_decoder=lambda _ids: "<think>\n")
        plane_late.register_actor_context("late", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]})
        plane_late.register_actor_token_ids("late", [1, 2, 3])
        plane_late.append_actor_generated_token_ids("late", tokenize("thinking"))
        with self.assertRaisesRegex(ControlRequestClosedError, "superseded by actor tool call"):
            await plane_late.fork({"request_id": "late", "snapshot": {"generated_text": "thinking"}, "options": {"actor_profile": "qwen4_xml"}})
        self.assertTrue(late_engine.closed)

        # In-flight fork that leads Actor with an exact matching prefix completes after Actor enters <tool_call>.
        def on_lead_chunk(idx: int, _req: InferenceRequest) -> None:
            if idx == 1:
                plane_lead.append_actor_generated_token_ids("lead", tokenize("</think>\n<tool_call>\n<function="))

        lead_engine = FakeEngine(
            [
                StreamChunk(text="<function=read><parameter=path>", token_ids=tokenize("<function=read><parameter=path>"), usage={"cache_read_tokens": 20}),
                StreamChunk(text="a</parameter></function></tool_call>", token_ids=tokenize("a</parameter></function></tool_call>"), finish_reason="stop"),
            ],
            on_chunk=on_lead_chunk,
        )
        plane_lead, _ = self._plane(lead_engine, token_decoder=lambda _ids: "<think>\n")
        plane_lead.register_actor_context("lead", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]})
        plane_lead.register_actor_token_ids("lead", [1, 2, 3])
        plane_lead.append_actor_generated_token_ids("lead", tokenize("thinking"))
        lead_receipt = await plane_lead.fork({"request_id": "lead", "snapshot": {"generated_text": "thinking"}, "options": {"actor_profile": "qwen4_xml"}})
        self.assertTrue(lead_receipt.registered)

        # In-flight fork whose prefix matches Actor at equal length (within lag budget) is NOT falsely aborted.
        def on_equal_chunk(idx: int, _req: InferenceRequest) -> None:
            if idx == 1:
                plane_eq.append_actor_generated_token_ids("eq", tokenize("</think>\n<tool_call>\n<function=read"))

        eq_engine = FakeEngine(
            [
                StreamChunk(text="<function=read", token_ids=tokenize("<function=read"), usage={"cache_read_tokens": 20}),
                StreamChunk(text="><parameter=path>a</parameter></function></tool_call>", token_ids=tokenize("><parameter=path>a</parameter></function></tool_call>"), finish_reason="stop"),
            ],
            on_chunk=on_equal_chunk,
        )
        plane_eq, _ = self._plane(eq_engine, token_decoder=lambda _ids: "<think>\n")
        plane_eq.register_actor_context("eq", {"model": "Qwen/Qwen4-35B", "messages": [{"role": "user", "content": "hi"}]})
        plane_eq.register_actor_token_ids("eq", [1, 2, 3])
        plane_eq.append_actor_generated_token_ids("eq", tokenize("thinking"))
        eq_receipt = await plane_eq.fork({"request_id": "eq", "snapshot": {"generated_text": "thinking"}, "options": {"actor_profile": "qwen4_xml"}})
        self.assertTrue(eq_receipt.registered)

    async def test_plan_kv_shared_chat_request_reuses_actor_prefix(self) -> None:
        engine = FakeEngine()
        plane, _ = self._plane(engine, token_decoder=lambda _ids: "<|im_start|>assistant\n<think>\n")
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        msgs = [{"role": "user", "content": "list files"}]
        plane.register_actor_context("a1", {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "messages": msgs,
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": True},
        })
        plane.register_actor_token_ids("a1", [10, 20, 30])

        # Exact d=0 match reuses cached prompt_token_ids + forced close/tool_call suffix.
        plan_d0 = plane.plan_kv_shared_chat_request(
            {
                "model": "Qwen/Qwen4-35B-A3B-FP8",
                "messages": msgs,
                "tools": tools,
                "stream": True,
                "tool_choice": "required",
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0.0,
                "max_completion_tokens": 128,
            },
            render_prompt=lambda m, t, kw: "RENDERED<think>\n",
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_d0)
        self.assertEqual(plan_d0["cache_mode"], "exact_ids")
        self.assertEqual(plan_d0["completion_body"]["max_tokens"], 128)
        self.assertEqual(plan_d0["completion_body"]["prompt"][:3], [10, 20, 30])
        self.assertNotIn("stop", plan_d0["completion_body"])
        self.assertEqual(plan_d0["close_text"], "</tool_call>")
        self.assertTrue(plan_d0["decoder_prefix"].startswith("<tool_call>"))
        plan_single = plane.plan_kv_shared_chat_request(
            {
                "model": "Qwen/Qwen4-35B-A3B-FP8",
                "messages": msgs,
                "tools": tools,
                "stream": True,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0.0,
                "max_completion_tokens": 128,
            },
            render_prompt=lambda m, t, kw: "RENDERED<think>\n",
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_single)
        self.assertEqual(plan_single["completion_body"]["stop"], ["</tool_call>"])
        self.assertTrue(plan_single["completion_body"]["include_stop_str_in_output"])

        # d=1 continuation renders once with Actor's thinking kwargs, caches token IDs, and reuses them on repeat calls.
        captured_kw: dict[str, object] = {}
        render_calls = 0
        def render_d1(m, t, kw):
            nonlocal render_calls
            render_calls += 1
            captured_kw.update(kw)
            return "PREFIX_D1<think>\n"
        d1_payload = {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "messages": [*msgs, {"role": "assistant", "content": "ok"}],
            "tools": tools,
            "stream": True,
            "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        plan_d1 = plane.plan_kv_shared_chat_request(
            d1_payload,
            render_prompt=render_d1,
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_d1)
        self.assertEqual(plan_d1["cache_mode"], "actor_template")
        self.assertEqual(render_calls, 1)
        self.assertEqual(captured_kw.get("enable_thinking"), True)
        self.assertEqual(plan_d1["decoder_prefix"], "")
        self.assertIsInstance(plan_d1["completion_body"]["prompt"], list)
        # Repeat request with identical prefix (e.g. sibling temperature candidate) hits exact_ids without re-rendering.
        plan_d1_repeat = plane.plan_kv_shared_chat_request(
            {**d1_payload, "temperature": 0.4},
            render_prompt=render_d1,
            encode_tokens=lambda s: [ord(c) for c in s[:4]],
        )
        self.assertIsNotNone(plan_d1_repeat)
        self.assertEqual(plan_d1_repeat["cache_mode"], "exact_ids")
        self.assertEqual(render_calls, 1)
        self.assertEqual(plan_d1_repeat["completion_body"]["prompt"], plan_d1["completion_body"]["prompt"])

        # Incremental prefix tokenization across turns reuses cached prefix IDs without re-encoding the full prompt.
        plane.fork_runner.token_decoder = lambda ids: "".join(chr(t) for t in ids)
        encoded_lens: list[int] = []
        def char_encode(s: str) -> list[int]:
            encoded_lens.append(len(s))
            return [ord(c) for c in s]
        base_prefix = "system-header-and-long-history-" * 4
        p_t1 = plane.plan_kv_shared_chat_request(
            {**d1_payload, "messages": [{"role": "user", "content": "t1"}]},
            render_prompt=lambda m, _t, _kw: base_prefix + "turn1\n<think>\n",
            encode_tokens=char_encode,
        )
        encoded_lens.clear()
        p_t2 = plane.plan_kv_shared_chat_request(
            {**d1_payload, "messages": [{"role": "user", "content": "t2"}]},
            render_prompt=lambda m, _t, _kw: base_prefix + "turn1\n<|im_end|>\nturn2\n<think>\n",
            encode_tokens=char_encode,
        )
        self.assertIsNotNone(p_t1)
        self.assertIsNotNone(p_t2)
        self.assertEqual(
            p_t2["completion_body"]["prompt"][: len(base_prefix) + len("turn1\n<|im_end|>\nturn2\n<think>\n")],
            [ord(c) for c in (base_prefix + "turn1\n<|im_end|>\nturn2\n<think>\n")],
        )
        self.assertLess(max(encoded_lens), len(base_prefix))

        # Actor requests (with request_id) are never rewritten.
        self.assertIsNone(plane.plan_kv_shared_chat_request(
            {
                "request_id": "actor-2",
                "model": "Qwen/Qwen4-35B-A3B-FP8",
                "messages": msgs,
                "tools": tools,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            render_prompt=render_d1,
            encode_tokens=lambda s: [1],
        ))

    async def test_cache_miss_409_fallback_and_prior_self_drafts(self) -> None:
        miss_engine = FakeEngine([
            StreamChunk(text='read","arguments":{}}\n</tool_call>', token_ids=(1,), finish_reason="stop", usage={"cache_read_tokens": 0})
        ])
        plane, _ = self._plane(miss_engine)
        with self.assertRaises(EngineCacheReuseError):
            await plane.fork({"request_id": "miss", "context": {"prompt": "p"}, "snapshot": {"generated_text": ""}})

        # 409 request_not_active preserves D1 calls cleanly without failing.
        ok_engine = FakeEngine()
        plane_409, _ = self._plane(ok_engine, FakeFeedback(fail_status=409))
        r409 = await plane_409.fork({"request_id": "done", "context": {"prompt": "p"}, "snapshot": {"generated_text": ""}})
        self.assertFalse(r409.registered)
        self.assertEqual(r409.details["d3_skipped"], "request_not_active")
        self.assertEqual(len(r409.details["bundle"]["candidates"]), 1)

        # Distinct second self-fork retains prior self-draft in D3 bundle newest-first.
        seq = [
            'read","arguments":{"path":"1.txt"}}\n</tool_call>',
            'read","arguments":{"path":"2.txt"}}\n</tool_call>',
        ]

        class MultiCallEngine(FakeEngine):
            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                text = seq.pop(0)
                yield StreamChunk(text=text, token_ids=(1, 2), finish_reason="stop", usage={"cache_read_tokens": 10})

        plane_prior, fb_prior = self._plane(MultiCallEngine(), max_self_drafts=2)
        await plane_prior.submit_candidates({
            "request_id": "p",
            "candidates": [{"id": "ext", "sources": ["drafter"], "tool_call": {"name": "read", "arguments": {"path": "ext.txt"}}}],
        })
        await plane_prior.fork({"request_id": "p", "context": {"prompt": "x"}, "snapshot": {"generated_text": "", "attempt": 1}})
        await plane_prior.fork({"request_id": "p", "context": {"prompt": "x"}, "snapshot": {"generated_text": "y", "attempt": 2}})
        self.assertEqual(len(fb_prior.submitted[-1].drafts), 3)
        self.assertIn("2.txt", fb_prior.submitted[-1].drafts[0].text)
        self.assertIn("ext.txt", fb_prior.submitted[-1].drafts[1].text)
        self.assertIn("1.txt", fb_prior.submitted[-1].drafts[2].text)

    async def test_streaming_fork_ndjson_emits_calls_before_completion(self) -> None:
        import json
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        multi_engine = FakeEngine([
            StreamChunk(text='read","arguments":{"path":"a.py"}}\n</tool_call>\n', token_ids=(1, 2), usage={"cache_read_tokens": 10}),
            StreamChunk(text='<tool_call>\n{"name":"read","arguments":{"path":"b.py"}}\n</tool_call>', token_ids=(3, 4), finish_reason="stop", usage={"cache_read_tokens": 10}),
        ])
        plane, _ = self._plane(multi_engine)
        app = FastAPI()
        install_self_speculation_routes(app, plane)
        with TestClient(app) as client:
            caps = client.get("/self-speculation/capabilities").json()
            self.assertTrue(caps["capabilities"]["fork_stream"])
            resp = client.post(
                "/self-speculation/fork",
                json={
                    "request_id": "stream-1",
                    "context": {"prompt": "p"},
                    "snapshot": {"generated_text": ""},
                    "options": {"stream": True, "max_calls": 4},
                },
            )
            self.assertEqual(resp.status_code, 200)
            events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        self.assertEqual([e["event"] for e in events], ["tool_call", "tool_call", "done"])
        self.assertEqual([e["call"]["arguments"]["path"] for e in events[:2]], ["a.py", "b.py"])
        self.assertTrue(events[2]["receipt"]["registered"])


if __name__ == "__main__":
    unittest.main()
