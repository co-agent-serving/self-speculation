from __future__ import annotations

import asyncio
import math
import unittest
from collections.abc import AsyncIterator

import httpx
from fastapi import FastAPI

from self_speculation import (
    BoundaryDraftFeedback,
    BoundaryDraftStore,
    CandidateBundleBuilder,
    ControlRequestClosedError,
    DraftBundle,
    DraftReceipt,
    EngineCapabilities,
    EngineCacheReuseError,
    InferenceRequest,
    ParserRegistry,
    ProfileRegistry,
    ProfileResolutionError,
    SelfSpeculationControlPlane,
    SnapshotForkRunner,
    StreamChunk,
    TokenLogprob,
    ToolCall,
    ToolCallFormatterRegistry,
    ToolCallProfile,
    ToolCallProtocolCapabilities,
    install_self_speculation_routes,
)


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


class CandidateBundleBuilderTest(unittest.IsolatedAsyncioTestCase):
    async def test_builds_ranked_concrete_calls_with_one_target_tokenizer(self) -> None:
        builder = CandidateBundleBuilder(
            tokenizer=encode,
            max_draft_tokens=12,
        )

        bundle = await builder.build(
            {
                "version": 2,
                "request_id": "actor-request",
                "format": "tagged_json",
                "boundary": "<tool_call>",
                "max_draft_tokens": 8,
                "model": {"id": "tiny"},
                "candidates": [
                    {
                        "id": "read-a",
                        "action_identity": {
                            "version": 1,
                            "predicted_action_id": "read-a",
                            "execution_action_id": "covering-read",
                            "projected": True,
                        },
                        "sources": ["drafter", "pattern-aware"],
                        "provenance": [{"proposalID": "p", "actionID": "a"}],
                        "tool_call": {
                            "name": "read",
                            "arguments": {"path": "a.txt"},
                        },
                        "score": {"conditional_probability": 0.9},
                    },
                    {
                        "id": "read-b",
                        "sources": ["drafter"],
                        "tool_call": {
                            "name": "read",
                            "arguments": {"path": "b.txt"},
                        },
                    },
                ],
            }
        )

        self.assertEqual(bundle.request_id, "actor-request")
        self.assertEqual(len(bundle.drafts), 2)
        self.assertEqual(
            [draft.metadata["candidate_id"] for draft in bundle.drafts],
            ["read-a", "read-b"],
        )
        self.assertEqual(
            bundle.drafts[0].metadata["sources"],
            ("drafter", "pattern-aware"),
        )
        self.assertEqual(
            bundle.drafts[0].metadata["action_identity"],
            {
                "version": 1,
                "predicted_action_id": "read-a",
                "execution_action_id": "covering-read",
                "projected": True,
            },
        )
        self.assertEqual(bundle.drafts[0].tool_calls[0].name, "read")
        self.assertLessEqual(len(bundle.drafts[0].token_ids), 8)
        self.assertEqual(
            bundle.drafts[0].boundary.token_ids,
            tuple(encode("<tool_call>")),
        )

    async def test_rejects_unbounded_or_malformed_candidate_payloads(self) -> None:
        builder = CandidateBundleBuilder(tokenizer=encode, max_candidates=1)
        with self.assertRaisesRegex(ValueError, "server limit"):
            await builder.build(
                {
                    "request_id": "x",
                    "candidates": [
                        {"tool_call": {"name": "a"}},
                        {"tool_call": {"name": "b"}},
                    ],
                }
            )
        with self.assertRaisesRegex(ValueError, "tool_call"):
            await builder.build(
                {"request_id": "x", "candidates": [{"id": "bad"}]}
            )
        with self.assertRaisesRegex(ValueError, "predicted_action_id"):
            await builder.build(
                {
                    "request_id": "x",
                    "candidates": [
                        {
                            "id": "predicted",
                            "action_identity": {
                                "predicted_action_id": "different",
                                "execution_action_id": "different",
                                "projected": False,
                            },
                            "tool_call": {"name": "read"},
                        }
                    ],
                }
            )

    async def test_explicit_actor_profile_controls_format_and_boundary(self) -> None:
        builder = CandidateBundleBuilder(tokenizer=encode)
        payload = candidate_payload()
        payload["actor_profile"] = "qwen35_xml"

        bundle = await builder.build(payload)

        self.assertIn("<function=read>", bundle.drafts[0].text)
        self.assertEqual(bundle.drafts[0].tool_calls[0].format, "qwen_xml")
        self.assertEqual(bundle.drafts[0].boundary.text, "<tool_call>")
        self.assertEqual(
            bundle.metadata["profile"]["profile"]["id"], "qwen35_xml"
        )

    async def test_model_auto_resolves_deepseek_v4_dsml(self) -> None:
        builder = CandidateBundleBuilder(tokenizer=encode)
        payload = candidate_payload()
        payload.pop("format")
        payload.pop("boundary")
        payload["model"] = {"id": "deepseek-ai/DeepSeek-V4"}

        bundle = await builder.build(payload)

        draft = bundle.drafts[0]
        self.assertIn('<｜DSML｜invoke name="read">', draft.text)
        self.assertEqual(draft.boundary.text, "<｜DSML｜tool_calls>")
        self.assertEqual(
            bundle.metadata["profile"]["profile"]["id"],
            "deepseek_v4_dsml",
        )

        payload["format"] = "auto"
        auto_bundle = await builder.build(payload)
        self.assertEqual(
            auto_bundle.metadata["profile"]["profile"]["id"],
            "deepseek_v4_dsml",
        )

    async def test_explicit_auto_fails_closed_for_an_unknown_model(self) -> None:
        builder = CandidateBundleBuilder(tokenizer=encode)
        payload = candidate_payload()
        payload.pop("format")
        payload.pop("boundary")
        payload["actor_profile"] = "auto"
        payload["model"] = {"id": "unknown/model"}

        with self.assertRaisesRegex(ProfileResolutionError, "could not be inferred"):
            await builder.build(payload)

    async def test_legacy_payload_without_profile_keeps_tagged_json_default(self) -> None:
        builder = CandidateBundleBuilder(tokenizer=encode)
        payload = candidate_payload()
        payload.pop("format")
        payload.pop("boundary")
        payload["model"] = {"id": "unknown/model"}

        bundle = await builder.build(payload)

        self.assertEqual(bundle.drafts[0].tool_calls[0].format, "tagged_json")
        self.assertEqual(bundle.metadata["profile"]["source"], "format")

    async def test_profile_boundary_is_strict_but_legacy_override_survives(self) -> None:
        builder = CandidateBundleBuilder(tokenizer=encode)
        legacy = candidate_payload()
        legacy["boundary"] = "<custom_tool_call>"
        bundle = await builder.build(legacy)
        self.assertEqual(bundle.drafts[0].boundary.text, "<custom_tool_call>")

        explicit = {**legacy, "actor_profile": "qwen35_xml"}
        with self.assertRaisesRegex(ValueError, "selected tool-call profile"):
            await builder.build(explicit)

        inferred = candidate_payload()
        inferred["actor_profile"] = "auto"
        inferred["model"] = {"id": "Qwen/Qwen3.8-27B"}
        inferred["boundary"] = "<custom_tool_call>"
        with self.assertRaisesRegex(ValueError, "selected tool-call profile"):
            await builder.build(inferred)

    async def test_explicit_auto_does_not_fall_back_to_a_custom_legacy_format(self) -> None:
        builder = CandidateBundleBuilder(tokenizer=encode)
        payload = candidate_payload()
        payload["actor_profile"] = "auto"
        payload["model"] = {"id": "unknown/model"}
        payload["format"] = "custom_format"

        with self.assertRaisesRegex(ProfileResolutionError, "could not be inferred"):
            await builder.build(payload)


class RecordingBundleFeedback:
    name = "recording-bundles"

    def __init__(self) -> None:
        self.bundles: list[DraftBundle] = []
        self.cleared: list[str] = []

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        self.bundles.append(bundle)
        return DraftReceipt(
            request_id=bundle.request_id,
            registered=True,
            draft_token_count=max(len(draft.token_ids) for draft in bundle.drafts),
            details={"candidate_count": len(bundle.drafts)},
        )

    async def clear(self, request_id: str) -> None:
        self.cleared.append(request_id)


class GatedBundleFeedback(RecordingBundleFeedback):
    def __init__(self) -> None:
        super().__init__()
        self.slow_started = asyncio.Event()
        self.release_slow = asyncio.Event()

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        if bundle.request_id == "slow":
            self.slow_started.set()
            await self.release_slow.wait()
        return await super().submit(bundle)


class ForkEngine:
    name = "fork-engine"
    capabilities = EngineCapabilities(
        prompt=True,
        logprobs=True,
        prefix_cache=True,
        cache_read_reporting=True,
        max_context_tokens=64,
    )

    def __init__(self) -> None:
        self.requests: list[InferenceRequest] = []

    async def prompt_token_count(self, request: InferenceRequest) -> int:
        return len(request.prompt or "")

    async def stream(
        self, request: InferenceRequest
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(
            text='write","arguments":{"path":"out.txt"}}</tool_call>',
            token_ids=(1, 2),
            usage={
                "prompt_tokens": len(request.prompt or ""),
                "cache_read_tokens": 16,
            },
            logprobs=(
                TokenLogprob(token="write", logprob=-0.2),
                TokenLogprob(token="call", logprob=-0.4),
            ),
        )


class AgreeingForkEngine(ForkEngine):
    async def stream(
        self, request: InferenceRequest
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(
            text='read","arguments":{"path":"in.txt"}}</tool_call>',
            usage={"cache_read_tokens": 16},
        )


class QwenXmlForkEngine(ForkEngine):
    async def stream(
        self, request: InferenceRequest
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(
            text=(
                "write>\n<parameter=path>\nout.txt\n</parameter>"
                "\n</function>\n</tool_call>"
            ),
            usage={
                "prompt_tokens": len(request.prompt or ""),
                "cache_read_tokens": 16,
            },
        )


class CustomProfileForkEngine(ForkEngine):
    async def stream(
        self, request: InferenceRequest
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(
            text="lookup;",
            usage={"cache_read_tokens": 4},
        )


class CustomProfileParser:
    name = "custom_call"

    def parse(self, text: str):
        prefix = "[[CALL]]name="
        if not text.startswith(prefix) or not text.endswith(";"):
            return ()
        return (ToolCall(text[len(prefix) : -1], {}, format=self.name),)


class ParallelForkEngine(ForkEngine):
    async def stream(
        self, request: InferenceRequest
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(
            text='read","arguments":{"path":"a.txt"}}</tool_call>',
            usage={"cache_read_tokens": 16},
        )
        yield StreamChunk(
            text=(
                '<tool_call>{"id":"call-b","name":"read",'
                '"arguments":{"path":"b.txt"}}</tool_call>'
            ),
            finish_reason="tool_calls",
        )


class GatedForkEngine(ForkEngine):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def stream(
        self, request: InferenceRequest
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        self.started.set()
        await self.release.wait()
        yield StreamChunk(
            text='write","arguments":{"path":"out.txt"}}</tool_call>',
            usage={"cache_read_tokens": 16},
        )


class CacheMissForkEngine(ForkEngine):
    async def stream(
        self, request: InferenceRequest
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(
            text='read","arguments":{}}</tool_call>',
            usage={"prompt_tokens": len(request.prompt or "")},
        )


class SelfSpeculationControlPlaneTest(unittest.IsolatedAsyncioTestCase):
    def fixture(self):
        feedback = RecordingBundleFeedback()
        engine = ForkEngine()
        runner = SnapshotForkRunner(
            engine,
            encode,
            max_draft_tokens=32,
        )
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode, max_draft_tokens=32),
            fork_runner=runner,
        )
        return plane, feedback, engine

    async def test_merges_external_sources_and_self_fork_into_one_bundle(self) -> None:
        plane, feedback, engine = self.fixture()
        await plane.submit_candidates(candidate_payload())
        receipt = await plane.fork(fork_payload())

        self.assertEqual(receipt.details["candidate_count"], 2)
        self.assertEqual(len(feedback.bundles), 2)
        merged = feedback.bundles[-1]
        self.assertEqual(
            [draft.metadata["sources"] for draft in merged.drafts],
            [("drafter", "pattern-aware"), ("self-speculation",)],
        )
        self.assertTrue(
            str(merged.drafts[-1].metadata["candidate_id"]).startswith("self:")
        )
        self.assertEqual(
            receipt.details["bundle"]["candidates"][0]["action_identities"],
            (
                {
                    "version": 1,
                    "predicted_action_id": "external",
                    "execution_action_id": "external",
                    "projected": False,
                },
            ),
        )
        self.assertEqual(
            receipt.details["bundle"]["candidates"][0]["provenance"],
            ({"proposalID": "p", "actionID": "a"},),
        )
        observed = receipt.details["bundle"]["candidates"][-1]
        self.assertEqual(
            observed["tool_calls"],
            (
                {
                    "name": "write",
                    "arguments": {"path": "out.txt"},
                    "index": 0,
                    "format": "tagged_json",
                },
            ),
        )
        self.assertEqual(observed["fork"]["decoded_tokens"], 2)
        self.assertEqual(
            observed["fork"]["logprobs"],
            {
                "token_count": 2,
                "mean": -0.30000000000000004,
                "minimum": -0.4,
                "tool_name": {
                    "token_count": 1,
                    "matched_calls": 1,
                    "minimum": -0.2,
                    "minimum_probability": math.exp(-0.2),
                },
            },
        )
        self.assertEqual(
            observed["fork"]["context_budget"],
            {
                "prompt_tokens": 35,
                "max_context_tokens": 64,
                "max_output_tokens": 29,
            },
        )
        self.assertEqual(
            observed["fork"]["cache"],
            {
                "policy": "required",
                "configured": True,
                "reported": True,
                "verified": True,
                "reused_tokens": 16,
                "prompt_tokens": 35,
                "hit_rate": 16 / 35,
            },
        )
        self.assertEqual(
            observed["fork"]["probe"],
            {
                "attempt": 2,
                "snapshot_tokens": 4,
                "snapshot_output_chunks": 1,
            },
        )
        self.assertGreaterEqual(observed["fork"]["total_ms"], 0)
        self.assertEqual(
            engine.requests[0].prompt,
            'PROMPTobserved<tool_call>\n{"name":"',
        )
        self.assertEqual(
            engine.requests[0].extra,
            {"logprobs": True, "top_logprobs": 1},
        )
        self.assertEqual(engine.requests[0].max_tokens, 29)

        await plane.clear("actor-request")
        self.assertEqual(feedback.cleared, ["actor-request"])

    async def test_explicit_qwen_xml_profile_drives_fork_parser_and_prefix(self) -> None:
        engine = QwenXmlForkEngine()
        runner = SnapshotForkRunner(engine, encode, max_draft_tokens=64)
        payload = fork_payload()
        payload["options"].update(
            {"actor_profile": "qwen35_xml", "decoder": "auto"}
        )

        draft = await runner.run(payload)

        self.assertTrue(
            (engine.requests[0].prompt or "").endswith(
                "<tool_call>\n<function="
            )
        )
        self.assertEqual(draft.tool_calls[0].format, "qwen_xml")
        self.assertIn("<function=write>", draft.text)
        self.assertEqual(
            draft.metadata["profile"]["profile"]["id"], "qwen35_xml"
        )

    async def test_qwen_tagged_json_profile_uses_its_registered_renderer(self) -> None:
        engine = ForkEngine()
        runner = SnapshotForkRunner(
            engine,
            encode,
            max_draft_tokens=64,
            prompt_renderers={"qwen_json_tools": lambda _: "QWEN-JSON-PROMPT"},
        )
        payload = fork_payload()
        payload["model"] = {"id": "Qwen/Qwen3.8-27B"}
        payload["context"]["provider_payload"] = {
            "model": "Qwen/Qwen3.8-27B",
            "messages": [{"role": "user", "content": "read a file"}],
            "tools": [{"type": "function", "function": {"name": "read"}}],
        }
        payload["options"] = {
            **payload["options"],
            "actor_profile": "qwen35_tagged_json",
            "decoder": "auto",
        }
        payload["options"].pop("draft_format")
        payload["options"].pop("draft_boundary")

        draft = await runner.run(payload)

        self.assertTrue(
            (engine.requests[0].prompt or "").startswith("QWEN-JSON-PROMPTobserved")
        )
        self.assertTrue(
            (engine.requests[0].prompt or "").endswith(
                '<tool_call>\n{"name":"'
            )
        )
        self.assertEqual(draft.tool_calls[0].format, "tagged_json")
        self.assertTrue(draft.text.startswith('\n{"name":"write"'))

    async def test_qwen_tagged_json_chat_fails_without_its_renderer(self) -> None:
        runner = SnapshotForkRunner(
            ForkEngine(),
            encode,
            prompt_renderer=lambda _: "NATIVE-TOOL-PROMPT",
        )
        payload = fork_payload()
        payload["model"] = {"id": "Qwen/Qwen3.8-27B"}
        payload["context"]["provider_payload"] = {
            "model": "Qwen/Qwen3.8-27B",
            "messages": [{"role": "user", "content": "read a file"}],
        }
        payload["options"] = {
            **payload["options"],
            "actor_profile": "qwen35_tagged_json",
        }
        payload["options"].pop("draft_format")
        payload["options"].pop("draft_boundary")

        with self.assertRaisesRegex(ValueError, "requires prompt renderer"):
            await runner.run(payload)

    async def test_custom_profile_uses_injected_parser_formatter_and_syntax(self) -> None:
        profiles = ProfileRegistry()
        profiles.register(
            ToolCallProfile(
                profile_id="custom_call",
                parser="custom_call",
                formatter="custom_call",
                prompt_renderer="custom",
                boundary_text="[[CALL]]",
                probe_prefix="[[CALL]]name=",
                capabilities=ToolCallProtocolCapabilities(d3=True),
            )
        )
        parsers = ParserRegistry()
        parsers.register("custom_call", CustomProfileParser)
        formatters = ToolCallFormatterRegistry()
        formatters.register(
            "custom_call", lambda calls: f"name={calls[0].name};"
        )
        engine = CustomProfileForkEngine()
        runner = SnapshotForkRunner(
            engine,
            encode,
            profile_registry=profiles,
            parser_registry=parsers,
            formatter_registry=formatters,
            prompt_renderers={"custom": lambda _: "CUSTOM-PROMPT"},
        )
        payload = fork_payload()
        payload["options"].update(
            {"actor_profile": "custom_call", "decoder": "auto"}
        )
        payload["options"].pop("draft_boundary")

        draft = await runner.run(payload)

        self.assertTrue(
            (engine.requests[0].prompt or "").startswith(
                "CUSTOM-PROMPTobserved"
            )
        )
        self.assertTrue(
            (engine.requests[0].prompt or "").endswith("[[CALL]]name=")
        )
        self.assertEqual(draft.text, "name=lookup;")
        self.assertEqual(draft.boundary.text, "[[CALL]]")

    async def test_rejects_a_declared_cache_that_did_not_hit(self) -> None:
        runner = SnapshotForkRunner(CacheMissForkEngine(), encode)

        with self.assertRaisesRegex(EngineCacheReuseError, "no KV-cache reuse"):
            await runner.run(fork_payload())

    async def test_preserves_a_parallel_fork_as_one_complete_candidate(self) -> None:
        feedback = RecordingBundleFeedback()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode, max_draft_tokens=64),
            fork_runner=SnapshotForkRunner(
                ParallelForkEngine(),
                encode,
                max_draft_tokens=64,
            ),
        )

        receipt = await plane.fork(fork_payload())

        self.assertEqual(receipt.details["candidate_count"], 1)
        observed = receipt.details["bundle"]["candidates"][0]
        self.assertEqual(
            observed["tool_calls"],
            (
                {
                    "name": "read",
                    "arguments": {"path": "a.txt"},
                    "index": 0,
                    "format": "tagged_json",
                },
                {
                    "name": "read",
                    "arguments": {"path": "b.txt"},
                    "index": 1,
                    "format": "tagged_json",
                    "call_id": "call-b",
                },
            ),
        )
        self.assertEqual(
            [(call.name, call.arguments) for call in feedback.bundles[-1].drafts[0].tool_calls],
            [("read", {"path": "a.txt"}), ("read", {"path": "b.txt"})],
        )

    async def test_closes_the_rendered_reasoning_envelope_before_the_probe(self) -> None:
        plane, _, engine = self.fixture()
        engine.capabilities = EngineCapabilities(
            prompt=True,
            logprobs=True,
            prefix_cache=True,
            cache_read_reporting=True,
            max_context_tokens=64,
        )
        payload = fork_payload()
        payload["context"]["provider_payload"]["prompt"] = "PROMPT<think>\n"
        payload["snapshot"] = {
            "generated_text": "reason",
            "reasoning": "reason",
            "chunk_count": 1,
            "output_chunk_count": 1,
        }

        await plane.fork(payload)

        self.assertEqual(
            engine.requests[0].prompt,
            'PROMPT<think>\nreason\n</think>\n\n<tool_call>\n{"name":"',
        )

    async def test_deduplicates_self_agreement_by_complete_draft_content(self) -> None:
        feedback = RecordingBundleFeedback()
        engine = AgreeingForkEngine()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode, max_draft_tokens=32),
            fork_runner=SnapshotForkRunner(
                engine,
                encode,
                max_draft_tokens=32,
            ),
        )

        await plane.submit_candidates(candidate_payload())
        receipt = await plane.fork(fork_payload())

        self.assertEqual(receipt.details["candidate_count"], 1)
        merged = feedback.bundles[-1].drafts[0]
        self.assertEqual(
            merged.metadata["sources"],
            ("drafter", "pattern-aware", "self-speculation"),
        )
        self.assertEqual(merged.metadata["source_count"], 3)
        self.assertEqual(len(merged.metadata["candidate_ids"]), 2)

    async def test_clear_fences_a_late_fork_without_blocking_cleanup(self) -> None:
        feedback = RecordingBundleFeedback()
        engine = GatedForkEngine()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode),
            fork_runner=SnapshotForkRunner(engine, encode),
        )
        fork = asyncio.create_task(plane.fork(fork_payload()))
        await engine.started.wait()

        await plane.clear("actor-request")
        engine.release.set()

        with self.assertRaises(ControlRequestClosedError):
            await fork
        self.assertEqual(feedback.bundles, [])
        self.assertEqual(feedback.cleared, ["actor-request"])
        with self.assertRaises(ControlRequestClosedError):
            await plane.submit_candidates(candidate_payload())

    async def test_slow_feedback_does_not_serialize_unrelated_request_ids(self) -> None:
        feedback = GatedBundleFeedback()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode),
        )
        slow_payload = {**candidate_payload(), "request_id": "slow"}
        fast_payload = {**candidate_payload(), "request_id": "fast"}
        slow = asyncio.create_task(plane.submit_candidates(slow_payload))
        await feedback.slow_started.wait()

        fast = await asyncio.wait_for(
            plane.submit_candidates(fast_payload), timeout=0.1
        )
        feedback.release_slow.set()
        await slow

        self.assertEqual(fast.request_id, "fast")
        self.assertEqual(
            [bundle.request_id for bundle in feedback.bundles],
            ["fast", "slow"],
        )

    async def test_installs_the_agent_facing_http_contract(self) -> None:
        plane, feedback, _ = self.fixture()
        app = FastAPI()
        self.assertTrue(install_self_speculation_routes(app, plane))
        self.assertFalse(install_self_speculation_routes(app, plane))
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://control",
        )

        candidates = await client.post(
            "/self-speculation/candidates", json=candidate_payload()
        )
        fork = await client.post("/self-speculation/fork", json=fork_payload())
        clear = await client.post(
            "/self-speculation/clear",
            json={"request_id": "actor-request"},
        )

        self.assertEqual(candidates.status_code, 200)
        self.assertEqual(fork.status_code, 200)
        self.assertEqual(fork.json()["details"]["candidate_count"], 2)
        self.assertEqual(clear.status_code, 200)
        self.assertEqual(feedback.cleared, ["actor-request"])
        await client.aclose()

    async def test_clear_returns_target_verification_telemetry(self) -> None:
        store = BoundaryDraftStore(max_draft_tokens=28)
        plane = SelfSpeculationControlPlane(
            BoundaryDraftFeedback(store),
            CandidateBundleBuilder(tokenizer=encode),
        )
        app = FastAPI()
        install_self_speculation_routes(app, plane)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://control",
        ) as client:
            payload = {**candidate_payload(), "prompt_token_count": 0}
            submitted = await client.post(
                "/self-speculation/candidates",
                json=payload,
            )
            self.assertEqual(submitted.status_code, 200)
            proposal = store.offer("actor-request", encode("<tool_call>"))
            self.assertIsNotNone(proposal)
            assert proposal is not None
            accepted = min(5, len(proposal.token_ids))
            store.observe_acceptance("actor-request", accepted)

            cleared = await client.post(
                "/self-speculation/clear",
                json={"request_id": "actor-request"},
            )

        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(
            cleared.json()["verification"],
            expect_verification(len(proposal.token_ids), accepted, "external"),
        )

    async def test_qwen4_profile_coerces_typed_xml_args_and_caches_base_prompt(self) -> None:
        class TypedQwenXmlEngine(ForkEngine):
            capabilities = EngineCapabilities(
                prompt=True,
                logprobs=True,
                prefix_cache=True,
                cache_read_reporting=True,
                max_context_tokens=256,
            )

            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                self.requests.append(request)
                yield StreamChunk(
                    text="<function=read>\n<parameter=path>\nfoo.py\n</parameter>\n<parameter=offset>\n10\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>",
                    usage={"prompt_tokens": 20, "cache_read_tokens": 16},
                )

        renders = 0

        def render_prompt(_req: InferenceRequest) -> str:
            nonlocal renders
            renders += 1
            return "<|im_start|>assistant\n<think>"

        engine = TypedQwenXmlEngine()
        runner = SnapshotForkRunner(
            engine,
            encode,
            prompt_renderer=render_prompt,
            max_draft_tokens=64,
        )
        payload = {
            "request_id": "qwen4-req",
            "model": {"id": "Qwen/Qwen4-35B-A3B-FP8"},
            "context": {
                "provider_payload": {
                    "model": "Qwen/Qwen4-35B-A3B-FP8",
                    "messages": [{"role": "user", "content": "read foo.py"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "read",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "offset": {"type": "integer"},
                                    "limit": {"type": "integer"},
                                },
                            },
                        },
                    }],
                }
            },
            "snapshot": {"generated_text": "think", "reasoning": "think", "attempt": 1},
            "options": {"actor_profile": "auto"},
        }
        first = await runner.run(payload)
        second = await runner.run({**payload, "snapshot": {"generated_text": "think more", "reasoning": "think more", "attempt": 2}})
        third = await runner.run({**payload, "context": {}, "snapshot": {"generated_text": "think final", "reasoning": "think final", "attempt": 3}})
        self.assertEqual(renders, 1)
        self.assertEqual(first.tool_calls[0].arguments, {"path": "foo.py", "offset": 10, "limit": 50})
        self.assertEqual(second.metadata["profile"]["profile"]["id"], "qwen4_xml")
        self.assertEqual(third.tool_calls[0].arguments, {"path": "foo.py", "offset": 10, "limit": 50})
        self.assertEqual(
            engine.requests[0].prompt,
            "<|im_start|>assistant\n<think>think</think><tool_call>\n",
        )
        runner.evict_cached_base("qwen4-req")

    async def test_fork_preserves_d1_calls_when_d3_feedback_returns_409(self) -> None:
        class ConflictFeedback:
            name = "conflict-feedback"

            def __init__(self) -> None:
                self.seen_metadata: list[dict] = []

            async def submit(self, bundle: DraftBundle) -> DraftReceipt:
                self.seen_metadata.append(dict(bundle.metadata))
                req = httpx.Request("POST", "http://vllm/self-speculation/draft-bundles")
                resp = httpx.Response(409, request=req)
                raise httpx.HTTPStatusError("409 Conflict", request=req, response=resp)

            async def clear(self, request_id: str) -> None:
                return None

        feedback = ConflictFeedback()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode),
            fork_runner=SnapshotForkRunner(ForkEngine(), encode),
        )
        receipt = await plane.fork(fork_payload())
        self.assertFalse(receipt.registered)
        self.assertEqual(receipt.details.get("d3_skipped"), "request_not_active")
        self.assertEqual(feedback.seen_metadata[0].get("wait_for_active"), False)
        cands = receipt.details["bundle"]["candidates"]
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["tool_calls"][0]["name"], "write")

    async def test_clear_cancels_inflight_fork_and_exposes_capabilities(self) -> None:
        cancelled = asyncio.Event()

        class CancellingEngine(ForkEngine):
            def __init__(self) -> None:
                super().__init__()
                self.started = asyncio.Event()

            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                self.started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
                yield StreamChunk()

        engine = CancellingEngine()
        plane = SelfSpeculationControlPlane(
            RecordingBundleFeedback(),
            CandidateBundleBuilder(tokenizer=encode),
            fork_runner=SnapshotForkRunner(engine, encode),
        )
        fork = asyncio.create_task(plane.fork(fork_payload()))
        await engine.started.wait()
        await plane.clear("actor-request")
        await asyncio.wait_for(cancelled.wait(), timeout=1.0)
        with self.assertRaises(ControlRequestClosedError):
            await fork

        app = FastAPI()
        install_self_speculation_routes(app, plane)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://control") as client:
            caps = await client.get("/self-speculation/capabilities")
        self.assertEqual(caps.status_code, 200)
        self.assertEqual(
            caps.json()["capabilities"],
            {"fork": True, "candidates": True, "logprobs": True, "provider": False},
        )

    def test_tool_name_logprobs_skips_matching_name_inside_earlier_arguments(self) -> None:
        from self_speculation.control_plane import _tool_name_logprobs
        from self_speculation.models import TokenLogprob, ToolCall

        raw1 = "<function=bash>\n<parameter=command>read foo</parameter>\n</function>"
        raw2 = "<function=read>\n<parameter=path>foo</parameter>\n</function>"
        tokens = (
            TokenLogprob("bash", -0.02),
            TokenLogprob(">\n<parameter=command>", -0.01),
            TokenLogprob("read", -2.5),
            TokenLogprob(" foo</parameter>\n</function>\n<tool_call>\n<function=", -0.01),
            TokenLogprob("read", -0.05),
            TokenLogprob(">\n<parameter=path>foo</parameter>\n</function>", -0.01),
        )
        calls = (
            ToolCall(name="bash", arguments={"command": "read foo"}, raw=raw1),
            ToolCall(name="read", arguments={"path": "foo"}, index=1, raw=raw2),
        )
        stats = _tool_name_logprobs(tokens, calls)
        self.assertEqual(stats["matched_calls"], 2)
        self.assertAlmostEqual(stats["minimum"], -0.05)

    async def test_candidate_bundle_builder_caches_repeated_candidate_tokenization(self) -> None:
        calls = 0

        def counting_encode(text: str) -> list[int]:
            nonlocal calls
            calls += 1
            return encode(text)

        builder = CandidateBundleBuilder(tokenizer=counting_encode)
        payload = candidate_payload()
        first = await builder.build(payload)
        calls_after_first = calls
        second = await builder.build({**payload, "request_id": "actor-request-2"})
        self.assertEqual(calls, calls_after_first)
        self.assertEqual(second.drafts[0].token_ids, first.drafts[0].token_ids)
        self.assertEqual(second.drafts[0].request_id, "actor-request-2")

    async def test_fork_stops_early_after_complete_call_reaches_max_draft_tokens(self) -> None:
        chunks_yielded = 0
        closed = False

        class OverrunningEngine:
            name = "overrun"
            capabilities = EngineCapabilities(
                prompt=True, logprobs=True, prefix_cache=True, max_context_tokens=1024
            )

            async def prompt_token_count(self, request: InferenceRequest) -> int:
                return 10

            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                nonlocal chunks_yielded, closed
                try:
                    chunks_yielded += 1
                    yield StreamChunk(
                        text='read", "arguments": {"path": "a.txt"}}\n</tool_call>',
                        token_ids=(1, 2, 3, 4),
                        logprobs=(
                            TokenLogprob("read", -0.03),
                            TokenLogprob('", "arguments": ', -0.02),
                            TokenLogprob('{"path": "a.txt"}}', -0.02),
                            TokenLogprob("\n</tool_call>", -0.01),
                        ),
                    )
                    # Second call fragment pushes decoded_tokens past max_draft_tokens=6.
                    chunks_yielded += 1
                    yield StreamChunk(
                        text='\n<tool_call>\n{"name": "bash", "arguments": {"command": "slow',
                        token_ids=(5, 6, 7),
                        logprobs=(
                            TokenLogprob("\n<tool_call>", -1.5),
                            TokenLogprob("bash", -1.5),
                            TokenLogprob("slow", -1.5),
                        ),
                    )
                    chunks_yielded += 1
                    yield StreamChunk(
                        text=' trailing tokens"}}</tool_call>',
                        token_ids=(8, 9, 10),
                        logprobs=(TokenLogprob("trailing", -1.5),),
                    )
                finally:
                    closed = True

        runner = SnapshotForkRunner(
            OverrunningEngine(),
            encode,
            max_draft_tokens=6,
            cache_policy="prefer",
        )
        draft = await runner.run(
            {
                **fork_payload(),
                "options": {
                    **fork_payload()["options"],
                    "max_draft_tokens": 6,
                },
            }
        )
        self.assertTrue(closed)
        self.assertEqual(chunks_yielded, 2)
        self.assertEqual([(c.name, c.arguments) for c in draft.tool_calls], [("read", {"path": "a.txt"})])
        # Trailing uncompleted call logprobs (-1.5) must be excluded from the completed call mean.
        self.assertEqual(draft.metadata["fork"]["logprobs"]["token_count"], 4)
        self.assertGreater(draft.metadata["fork"]["logprobs"]["mean"], -0.05)

    async def test_skips_redundant_feedback_submit_when_repeated_fork_is_unchanged(self) -> None:
        plane, feedback, _ = self.fixture()
        first = await plane.fork(fork_payload())
        second_payload = fork_payload()
        second_payload["snapshot"]["attempt"] = 3
        second = await plane.fork(second_payload)

        # Identical combined draft bundle avoids a redundant feedback RPC / GPU sync.
        self.assertEqual(len(feedback.bundles), 1)
        self.assertTrue(first.registered)
        self.assertTrue(second.registered)
        self.assertEqual(second.details["bundle"]["candidates"][-1]["fork"]["probe"]["attempt"], 3)

        # Adding an external candidate changes the combined bundle and must submit again.
        await plane.submit_candidates(candidate_payload())
        self.assertEqual(len(feedback.bundles), 2)

    async def test_fork_stops_early_on_max_calls_and_non_tool_trailing_text(self) -> None:
        chunks_yielded = 0

        class MultiCallEngine(ForkEngine):
            async def stream(self, request):
                nonlocal chunks_yielded
                self.requests.append(request)
                chunks_yielded = 0
                seq = [
                    StreamChunk(
                        text='read","arguments":{"path":"a.txt"}}\n</tool_call>',
                        token_ids=(1, 2, 3),
                        logprobs=(
                            TokenLogprob(token="read", logprob=-0.02),
                            TokenLogprob(token="a.txt", logprob=-0.02),
                            TokenLogprob(token="</tool_call>", logprob=-0.01),
                        ),
                        usage={"prompt_tokens": 35, "cache_read_tokens": 16},
                    ),
                    StreamChunk(
                        text='\nNow let me explain what happened',
                        token_ids=(4, 5, 6),
                        logprobs=(
                            TokenLogprob(token="Now", logprob=-1.2),
                            TokenLogprob(token="explain", logprob=-1.2),
                            TokenLogprob(token="...", logprob=-1.2),
                        ),
                    ),
                    StreamChunk(
                        text=' in great detail...',
                        token_ids=(7, 8, 9),
                    ),
                ]
                for item in seq:
                    chunks_yielded += 1
                    yield item

        runner = SnapshotForkRunner(
            MultiCallEngine(),
            encode,
            max_draft_tokens=64,
            cache_policy="prefer",
        )
        # 1. max_calls=1 stops on the very chunk that closes </tool_call>.
        draft1 = await runner.run(
            {
                **fork_payload(),
                "options": {
                    **fork_payload()["options"],
                    "max_draft_tokens": 64,
                    "max_calls": 1,
                },
            }
        )
        self.assertEqual(chunks_yielded, 1)
        self.assertEqual([(c.name, c.arguments) for c in draft1.tool_calls], [("read", {"path": "a.txt"})])

        # 2. Without max_calls, non-tool prose after </tool_call> stops on chunk 2 (not chunk 3).
        draft2 = await runner.run(
            {
                **fork_payload(),
                "options": {
                    **fork_payload()["options"],
                    "max_draft_tokens": 64,
                },
            }
        )
        self.assertEqual(chunks_yielded, 2)
        self.assertEqual([(c.name, c.arguments) for c in draft2.tool_calls], [("read", {"path": "a.txt"})])
        self.assertEqual(draft2.metadata["fork"]["logprobs"]["token_count"], 3)

        # 3. Trailing-exit check honors arbitrary profile close_text and inner multi-call prefixes.
        from self_speculation.control_plane import _trailing_exited_tool_calls

        self.assertFalse(_trailing_exited_tool_calls("</call>\n<call>", "<call>", "</call>"))
        self.assertFalse(_trailing_exited_tool_calls("</cal", "<call>", "</call>"))
        self.assertTrue(_trailing_exited_tool_calls("</call>\nNow explaining", "<call>", "</call>"))
        self.assertFalse(
            _trailing_exited_tool_calls(
                '\n<｜DSML｜invoke name="read">',
                "<｜DSML｜tool_calls>",
                "</｜DSML｜tool_calls>",
                '<｜DSML｜invoke name="',
            )
        )
        self.assertTrue(
            _trailing_exited_tool_calls(
                "\n</｜DSML｜tool_calls>\nSummary text",
                "<｜DSML｜tool_calls>",
                "</｜DSML｜tool_calls>",
                '<｜DSML｜invoke name="',
            )
        )

    async def test_max_calls_two_preserves_special_tokens_and_handles_mtp_boundary_chunks(self) -> None:
        chunks_yielded = 0

        class MultiChunkXmlEngine(ForkEngine):
            name = "custom-engine"
            capabilities = EngineCapabilities(
                prompt=True,
                chat=True,
                token_ids=True,
                logprobs=True,
                prefix_cache=True,
                cache_read_reporting=True,
                stop_str_in_output=True,
            )

            async def stream(self, request):
                nonlocal chunks_yielded
                self.requests.append(request)
                chunks_yielded = 0
                seq = [
                    StreamChunk(
                        text='<function=read><parameter=path>a.txt</parameter>',
                        token_ids=(1, 2, 3),
                        usage={"prompt_tokens": 35, "cache_read_tokens": 16},
                    ),
                    # Single MTP chunk spans end of call 1 and <tool_call> opening of call 2.
                    StreamChunk(
                        text='</function>\n</tool_call>\n<tool_call>',
                        token_ids=(4, 5, 6),
                    ),
                    StreamChunk(
                        text='\n<function=read><parameter=path>b.txt</parameter></function>\n</tool_call>',
                        token_ids=(7, 8, 9),
                    ),
                    StreamChunk(
                        text='\n<tool_call>\n<function=read><parameter=path>c.txt</parameter></function>',
                        token_ids=(10, 11, 12),
                    ),
                ]
                for item in seq:
                    chunks_yielded += 1
                    yield item

        engine = MultiChunkXmlEngine()
        runner = SnapshotForkRunner(engine, encode, max_draft_tokens=64, cache_policy="prefer")
        draft = await runner.run(
            {
                **fork_payload(),
                "options": {
                    **fork_payload()["options"],
                    "actor_profile": "qwen4_xml",
                    "decoder": "auto",
                    "draft_format": "auto",
                    "max_draft_tokens": 64,
                    "max_calls": 2,
                },
            }
        )
        req = engine.requests[0]
        self.assertEqual(req.stop, ())
        self.assertIs(req.extra.get("skip_special_tokens"), False)
        self.assertEqual(chunks_yielded, 3)
        self.assertEqual(
            [(c.name, c.arguments) for c in draft.tool_calls],
            [("read", {"path": "a.txt"}), ("read", {"path": "b.txt"})],
        )

    async def test_multi_call_fork_emits_per_call_logprobs(self) -> None:
        class MultiCallLogprobEngine(ForkEngine):
            async def stream(self, request):
                self.requests.append(request)
                yield StreamChunk(
                    text='<function=read><parameter=path>a.txt</parameter></function>\n</tool_call>\n<tool_call>\n<function=edit><parameter=path>b.txt</parameter></function>\n</tool_call>',
                    token_ids=(1, 2, 3, 4, 5, 6),
                    logprobs=(
                        TokenLogprob(token="<function=", logprob=-0.01),
                        TokenLogprob(token="read", logprob=-0.02),
                        TokenLogprob(token="><parameter=path>a.txt</parameter></function>\n</tool_call>\n", logprob=-0.03),
                        TokenLogprob(token="<tool_call>\n<function=", logprob=-0.2),
                        TokenLogprob(token="edit", logprob=-0.9),
                        TokenLogprob(token="><parameter=path>b.txt</parameter></function>\n</tool_call>", logprob=-0.8),
                    ),
                    usage={"prompt_tokens": 35, "cache_read_tokens": 16},
                )

        runner = SnapshotForkRunner(MultiCallLogprobEngine(), encode, max_draft_tokens=64, cache_policy="prefer")
        draft = await runner.run(
            {
                **fork_payload(),
                "options": {
                    **fork_payload()["options"],
                    "actor_profile": "qwen4_xml",
                    "decoder": "auto",
                    "draft_format": "auto",
                    "max_draft_tokens": 64,
                    "max_calls": 2,
                    "require_logprobs": True,
                },
            }
        )
        lp = draft.metadata["fork"]["logprobs"]
        self.assertIn("per_call", lp)
        self.assertEqual(len(lp["per_call"]), 2)
        self.assertAlmostEqual(lp["per_call"][0]["tool_name"]["minimum"], -0.02)
        self.assertAlmostEqual(lp["per_call"][1]["tool_name"]["minimum"], -0.9)
        self.assertGreater(lp["per_call"][0]["mean"], lp["per_call"][1]["mean"])

    async def test_prewarmed_actor_context_enables_empty_first_fork_and_capability(self) -> None:
        plane, _, engine = self.fixture()
        self.assertTrue(
            plane.register_actor_context(
                "actor-request",
                {"model": "tiny", "prompt": "PREWARMED"},
            )
        )
        payload = {
            **fork_payload(),
            "context": {},
            "snapshot": {**fork_payload()["snapshot"], "attempt": 1},
        }
        receipt = await plane.fork(payload)
        self.assertTrue(receipt.registered)
        self.assertEqual(len(engine.requests), 1)
        self.assertTrue(engine.requests[0].prompt.startswith("PREWARMED"))

        app = FastAPI()
        install_self_speculation_routes(app, plane, prewarmed_context=True)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://control",
        ) as client:
            caps = await client.get("/self-speculation/capabilities")
        self.assertEqual(caps.status_code, 200)
        self.assertTrue(caps.json()["prewarmed_context"])
        self.assertTrue(caps.json()["cached_context"])

    async def test_rejects_out_of_order_stale_fork_attempt(self) -> None:
        plane, feedback, engine = self.fixture()
        attempt3 = {
            **fork_payload(),
            "snapshot": {**fork_payload()["snapshot"], "attempt": 3},
        }
        attempt2 = {
            **fork_payload(),
            "snapshot": {**fork_payload()["snapshot"], "attempt": 2},
        }
        receipt3 = await plane.fork(attempt3)
        self.assertTrue(receipt3.registered)
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(len(feedback.bundles), 1)

        with self.assertRaises(ControlRequestClosedError):
            await plane.fork(attempt2)
        # Stale out-of-order attempt must not run engine or overwrite D3 feedback.
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(len(feedback.bundles), 1)

    async def test_submit_candidates_handles_inactive_request_without_503(self) -> None:
        class VLLMRequestNotActiveError(RuntimeError):
            pass

        class InactiveFeedback(RecordingBundleFeedback):
            async def submit(self, bundle):
                raise VLLMRequestNotActiveError("request is not active on worker")

        plane = SelfSpeculationControlPlane(
            InactiveFeedback(),
            CandidateBundleBuilder(tokenizer=encode),
        )
        receipt = await plane.submit_candidates(candidate_payload())
        self.assertFalse(receipt.registered)
        self.assertEqual(receipt.details.get("d3_skipped"), "request_not_active")

    async def test_async_feedback_returns_d1_immediately_and_clear_drains_background_submit(self) -> None:
        submit_started = asyncio.Event()
        release_submit = asyncio.Event()
        submitted: list[str] = []
        cleared: list[str] = []

        class SlowFeedback(RecordingBundleFeedback):
            async def submit(self, bundle):
                submit_started.set()
                await release_submit.wait()
                submitted.append(bundle.request_id)
                return await super().submit(bundle)

            async def clear(self, request_id: str):
                cleared.append(request_id)
                return None

        feedback = SlowFeedback()
        engine = ForkEngine()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode),
            fork_runner=SnapshotForkRunner(engine, encode, max_draft_tokens=32),
        )
        payload = {
            **fork_payload(),
            "options": {**fork_payload()["options"], "async_feedback": True},
        }
        # Must return D1 receipt immediately without waiting for SlowFeedback.submit!
        receipt = await asyncio.wait_for(plane.fork(payload), timeout=0.2)
        self.assertTrue(receipt.details.get("d3_async"))
        self.assertEqual(len(receipt.details["bundle"]["candidates"]), 1)
        await asyncio.wait_for(submit_started.wait(), timeout=0.2)
        self.assertEqual(submitted, [])

        # Clearing cancels and drains pending background submit cleanly before calling feedback.clear.
        await asyncio.wait_for(plane.clear("actor-request"), timeout=0.2)
        self.assertEqual(cleared, ["actor-request"])
        self.assertEqual(submitted, [])

    async def test_prewarm_waiter_unblocks_zero_chunk_fork_when_actor_context_arrives(self) -> None:
        feedback = RecordingBundleFeedback()
        engine = ForkEngine()
        runner = SnapshotForkRunner(engine, encode, max_draft_tokens=32, prewarm_wait_s=0.5)
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(tokenizer=encode),
            fork_runner=runner,
        )
        payload = {
            **fork_payload(),
            "context": {},
            "snapshot": {
                "generated_text": "",
                "content": "",
                "reasoning": "",
                "chunk_count": 0,
                "output_chunk_count": 0,
                "attempt": 1,
            },
            "options": {**fork_payload()["options"], "prewarm_wait_ms": 400},
        }
        fork_task = asyncio.create_task(plane.fork(payload))
        await asyncio.sleep(0.02)
        self.assertFalse(fork_task.done())
        self.assertTrue(
            plane.register_actor_context(
                "actor-request",
                {"model": "tiny", "prompt": "PREWARMED_ZERO_CHUNK"},
            )
        )
        receipt = await asyncio.wait_for(fork_task, timeout=0.5)
        self.assertTrue(receipt.registered)
        self.assertEqual(len(engine.requests), 1)
        self.assertTrue(engine.requests[0].prompt.startswith("PREWARMED_ZERO_CHUNK"))

    async def test_max_calls_one_sets_stop_sequence_from_engine_capability(self) -> None:
        class StopCapableEngine(ForkEngine):
            name = "custom-engine"
            capabilities = EngineCapabilities(
                prompt=True,
                chat=True,
                token_ids=True,
                logprobs=True,
                prefix_cache=True,
                cache_read_reporting=True,
                stop_str_in_output=True,
            )

        engine = StopCapableEngine()
        runner = SnapshotForkRunner(engine, encode, max_draft_tokens=32, cache_policy="prefer")
        draft = await runner.run({
            **fork_payload(),
            "options": {
                **fork_payload()["options"],
                "actor_profile": "tagged_json",
                "max_calls": 1,
            },
        })
        self.assertEqual(len(draft.tool_calls), 1)
        req = engine.requests[0]
        self.assertEqual(req.stop, ("</tool_call>",))
        self.assertTrue(req.extra.get("include_stop_str_in_output"))
        self.assertIs(req.extra.get("skip_special_tokens"), False)

    async def test_retains_prior_distinct_self_drafts_for_d3_fallback_newest_first(self) -> None:
        responses = [
            'read","arguments":{"path":"first.txt"}}\n</tool_call>',
            'read","arguments":{"path":"second.txt"}}\n</tool_call>',
            'read","arguments":{"path":"third.txt"}}\n</tool_call>',
            'read","arguments":{"path":"fourth.txt"}}\n</tool_call>',
        ]

        class SequenceForkEngine(ForkEngine):
            async def stream(self, request):
                self.requests.append(request)
                text = responses[len(self.requests) - 1]
                yield StreamChunk(
                    text=text,
                    token_ids=(1, 2, 3),
                    logprobs=(
                        TokenLogprob(token="read", logprob=-0.02),
                        TokenLogprob(token="path", logprob=-0.02),
                    ),
                    usage={"prompt_tokens": 35, "cache_read_tokens": 16},
                )

        feedback = RecordingBundleFeedback()
        engine = SequenceForkEngine()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(encode, max_draft_tokens=20),
            fork_runner=SnapshotForkRunner(
                engine, encode, max_draft_tokens=20, cache_policy="prefer"
            ),
            max_self_drafts=3,
        )
        for attempt in range(1, 5):
            payload = fork_payload()
            payload["snapshot"]["attempt"] = attempt
            receipt = await plane.fork(payload)
            # Receipt observation keeps only the current attempt's candidate for client compatibility.
            self.assertEqual(len(receipt.details["bundle"]["candidates"]), 1)
            self.assertEqual(
                receipt.details["bundle"]["candidates"][0]["fork"]["probe"]["attempt"],
                attempt,
            )

        # Latest D3 bundle submitted to engine holds up to max_self_drafts=3 newest-first!
        latest_bundle = feedback.bundles[-1]
        paths = [d.tool_calls[0].arguments["path"] for d in latest_bundle.drafts]
        self.assertEqual(paths, ["fourth.txt", "third.txt", "second.txt"])

    async def test_drains_trailing_usage_frame_when_finish_reason_already_stopped(self) -> None:
        stream_exhausted = False

        class TrailingUsageVLLMEngine(ForkEngine):
            name = "vllm"

            async def stream(self, request):
                nonlocal stream_exhausted
                self.requests.append(request)
                yield StreamChunk(
                    text='read","arguments":{"path":"done.txt"}}\n</tool_call>',
                    token_ids=(1, 2, 3),
                    logprobs=(TokenLogprob(token="read", logprob=-0.01),),
                    finish_reason="stop",
                )
                yield StreamChunk(
                    usage={"prompt_tokens": 160, "cache_read_tokens": 128},
                )
                stream_exhausted = True

        engine = TrailingUsageVLLMEngine()
        runner = SnapshotForkRunner(engine, encode, max_draft_tokens=32, cache_policy="required")
        draft = await runner.run({
            **fork_payload(),
            "options": {
                **fork_payload()["options"],
                "actor_profile": "tagged_json",
                "max_calls": 1,
            },
        })
        self.assertTrue(stream_exhausted)
        self.assertEqual(draft.metadata["fork"]["cache"]["reused_tokens"], 128)
        self.assertEqual(draft.tool_calls[0].arguments["path"], "done.txt")

    async def test_exact_actor_token_ids_and_prefill_ready_gating(self) -> None:
        feedback = RecordingBundleFeedback()
        engine = ForkEngine()
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(encode, max_draft_tokens=32),
            fork_runner=SnapshotForkRunner(
                engine,
                encode,
                max_draft_tokens=32,
                cache_policy="prefer",
                prewarm_wait_s=0.5,
            ),
        )
        # Register actor context with wait_for_prefill=True: 0-chunk fork must wait until prefill finishes.
        self.assertTrue(
            plane.register_actor_context(
                "actor-exact",
                {
                    "model": "tiny",
                    "messages": [{"role": "user", "content": "read file"}],
                },
                wait_for_prefill=True,
            )
        )
        payload = {
            "request_id": "actor-exact",
            "context": {},
            "snapshot": {
                "generated_text": "",
                "content": "",
                "reasoning": "",
                "chunk_count": 0,
                "output_chunk_count": 0,
                "attempt": 1,
            },
            "options": {
                **fork_payload()["options"],
                "actor_profile": "tagged_json",
                "prewarm_wait_ms": 500,
            },
        }
        fork_task = asyncio.create_task(plane.fork(payload))
        await asyncio.sleep(0.02)
        self.assertFalse(fork_task.done())

        # Engine finishes prefill and reports exact prompt_token_ids + prompt_text (with open <think>).
        prompt_ids = [1001, 1002, 1003]
        self.assertTrue(
            plane.register_actor_token_ids(
                "actor-exact",
                prompt_ids,
                prompt_text="<|im_start|>assistant\n<think>",
            )
        )
        receipt = await asyncio.wait_for(fork_task, timeout=0.5)
        self.assertTrue(receipt.registered)
        req1 = engine.requests[0]
        self.assertEqual(req1.extra["prompt_token_ids"][:3], prompt_ids)
        self.assertTrue(
            receipt.details["bundle"]["candidates"][0]["fork"]["exact_token_ids"]
        )
        self.assertGreater(
            receipt.details["bundle"]["candidates"][0]["fork"]["prefill_wait_ms"],
            5.0,
        )

        # Append exact generated CoT token IDs (arbitrary IDs that would drift if re-tokenized from text).
        cot_ids = [9901, 9902, 9903]
        self.assertTrue(plane.append_actor_generated_token_ids("actor-exact", cot_ids))
        payload2 = {
            **payload,
            "snapshot": {
                "generated_text": "thinking text",
                "content": "",
                "reasoning": "thinking text",
                "chunk_count": 2,
                "output_chunk_count": 2,
                "attempt": 2,
            },
        }
        await plane.fork(payload2)
        req2 = engine.requests[1]
        expected_suffix = list(encode("\n</think>\n\n<tool_call>\n{\"name\":\""))
        self.assertEqual(req2.extra["prompt_token_ids"], [*prompt_ids, *cot_ids, *expected_suffix])

        # Once Actor emits </think>, fork must append only tool_prefix without duplicating </think>.
        self.assertTrue(
            plane.append_actor_generated_token_ids("actor-exact", encode("</think>\n"))
        )
        payload3 = {**payload2, "snapshot": {**payload2["snapshot"], "attempt": 3}}
        await plane.fork(payload3)
        req3 = engine.requests[2]
        expected_tool_prefix = list(encode("<tool_call>\n{\"name\":\""))
        self.assertEqual(
            req3.extra["prompt_token_ids"],
            [*prompt_ids, *cot_ids, *encode("</think>\n"), *expected_tool_prefix],
        )

        # Once Actor emits <tool_call>, fork must abort cleanly as closed/superseded (HTTP 409).
        self.assertTrue(
            plane.append_actor_generated_token_ids("actor-exact", encode("<tool_call>"))
        )
        payload4 = {**payload2, "snapshot": {**payload2["snapshot"], "attempt": 4}}
        with self.assertRaisesRegex(ControlRequestClosedError, "superseded by actor tool call"):
            await plane.fork(payload4)

    async def test_token_decoder_skips_full_prompt_renderer_when_exact_ids_cached(self) -> None:
        decode = lambda ids: "".join(chr(i) for i in ids)
        feedback = RecordingBundleFeedback()
        engine = ForkEngine()
        render_calls = 0

        def fail_if_rendered(_req: InferenceRequest) -> str:
            nonlocal render_calls
            render_calls += 1
            return "SHOULD_NOT_BE_RENDERED"

        runner = SnapshotForkRunner(
            engine,
            encode,
            prompt_renderer=fail_if_rendered,
            token_decoder=decode,
            max_draft_tokens=32,
            cache_policy="off",
        )
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(encode, max_draft_tokens=32),
            fork_runner=runner,
        )
        plane.register_actor_context(
            "actor-tail",
            {"model": "tiny", "messages": [{"role": "user", "content": "big conversation"}]},
            wait_for_prefill=True,
        )
        prompt_ids = list(encode("user\n<think>\n"))
        plane.register_actor_token_ids("actor-tail", prompt_ids)
        payload = {
            "request_id": "actor-tail",
            "context": {},
            "snapshot": {
                "generated_text": "",
                "content": "",
                "reasoning": "",
                "chunk_count": 0,
                "output_chunk_count": 0,
                "attempt": 1,
            },
            "options": {
                **fork_payload()["options"],
                "actor_profile": "tagged_json",
            },
        }
        receipt = await plane.fork(payload)
        self.assertTrue(receipt.registered)
        self.assertEqual(render_calls, 0)
        req = engine.requests[0]
        expected_suffix = list(encode("\n</think>\n\n<tool_call>\n{\"name\":\""))
        self.assertEqual(req.extra["prompt_token_ids"], [*prompt_ids, *expected_suffix])

    async def test_multi_call_fork_returns_completed_call1_when_actor_enters_tool_call_or_closes(self) -> None:
        feedback = RecordingBundleFeedback()
        chunks_yielded = 0
        plane_ref: list[SelfSpeculationControlPlane] = []
        mode = "boundary"
        req_id = "actor-live-1"

        class LiveBoundaryEngine:
            name = "live-boundary"
            capabilities = EngineCapabilities(
                prompt=True,
                logprobs=True,
                prefix_cache=True,
                stop_str_in_output=True,
                max_context_tokens=1024,
            )

            async def prompt_token_count(self, request: InferenceRequest) -> int:
                return 10

            async def stream(self, request: InferenceRequest) -> AsyncIterator[StreamChunk]:
                nonlocal chunks_yielded
                chunks_yielded += 1
                if mode == "closed_before_call":
                    plane_ref[0].fork_runner.evict_cached_base(req_id)
                    yield StreamChunk(
                        text='read", "arguments": {"path": "a',
                        token_ids=(1, 2),
                        logprobs=(TokenLogprob("read", -0.02), TokenLogprob('", "arguments": {"path": "a', -0.02)),
                    )
                    chunks_yielded += 1
                    yield StreamChunk(
                        text='.txt"}}\n</tool_call>',
                        token_ids=(3,),
                        logprobs=(TokenLogprob('.txt"}}\n</tool_call>', -0.02),),
                    )
                    return
                if mode == "boundary_before_call":
                    plane_ref[0].append_actor_generated_token_ids(
                        req_id, encode("</think>\n<tool_call>")
                    )
                    yield StreamChunk(
                        text='read", "arguments": {"path": "a',
                        token_ids=(1, 2),
                        logprobs=(TokenLogprob("read", -0.02), TokenLogprob('", "arguments": {"path": "a', -0.02)),
                    )
                    chunks_yielded += 1
                    yield StreamChunk(
                        text='.txt"}}\n</tool_call>',
                        token_ids=(3,),
                        logprobs=(TokenLogprob('.txt"}}\n</tool_call>', -0.02),),
                    )
                    return
                # Chunk 1 finishes Call #1 cleanly.
                yield StreamChunk(
                    text='read", "arguments": {"path": "a.txt"}}\n</tool_call>',
                    token_ids=(1, 2, 3),
                    logprobs=(
                        TokenLogprob("read", -0.02),
                        TokenLogprob('", "arguments": {"path": "a.txt"}}', -0.02),
                        TokenLogprob("\n</tool_call>", -0.01),
                    ),
                )
                # Actor now transitions while fork starts Call #2.
                if mode == "boundary":
                    plane_ref[0].append_actor_generated_token_ids(
                        req_id, encode("</think>\n<tool_call>")
                    )
                elif mode == "reasoning_closed":
                    plane_ref[0].append_actor_generated_token_ids(
                        req_id, encode("</think>\n")
                    )
                elif mode == "long_call2":
                    chunks_yielded += 1
                    yield StreamChunk(
                        text='\n<tool_call>\n{"name": "bash", "arguments": {"command": "long_start',
                        token_ids=(10, 20),
                        logprobs=(
                            TokenLogprob("\n<tool_call>", -0.4),
                            TokenLogprob("long_start", -0.4),
                        ),
                    )
                    for i in range(5):
                        chunks_yielded += 1
                        yield StreamChunk(
                            text=f" part_{i}",
                            token_ids=(30 + i, 40 + i),
                            logprobs=(
                                TokenLogprob(f"tok_a_{i}", -0.4),
                                TokenLogprob(f"tok_b_{i}", -0.4),
                            ),
                        )
                    return
                else:
                    plane_ref[0].fork_runner.evict_cached_base(req_id)
                chunks_yielded += 1
                yield StreamChunk(
                    text='\n<tool_call>\n{"name": "bash", "arguments": {"command": "echo hi"}}\n</tool_call>',
                    token_ids=(4, 5, 6),
                    logprobs=(
                        TokenLogprob("\n<tool_call>", -0.5),
                        TokenLogprob("bash", -0.5),
                        TokenLogprob("echo hi", -0.5),
                    ),
                )
                chunks_yielded += 1
                yield StreamChunk(text="", token_ids=(), finish_reason="stop")

        runner = SnapshotForkRunner(
            LiveBoundaryEngine(),
            encode,
            max_draft_tokens=64,
            cache_policy="off",
        )
        plane = SelfSpeculationControlPlane(
            feedback,
            CandidateBundleBuilder(encode, max_draft_tokens=64),
            fork_runner=runner,
        )
        plane_ref.append(plane)

        def register_live(rid: str) -> dict:
            nonlocal req_id
            req_id = rid
            plane.register_actor_context(
                rid,
                {"model": "tiny", "messages": [{"role": "user", "content": "hi"}]},
                wait_for_prefill=True,
            )
            plane.register_actor_token_ids(
                rid,
                list(encode("user\n<think>\n")),
                prompt_text="user\n<think>\n",
            )
            return {
                "request_id": rid,
                "context": {},
                "snapshot": {
                    "generated_text": "",
                    "content": "",
                    "reasoning": "",
                    "chunk_count": 0,
                    "output_chunk_count": 0,
                    "attempt": 1,
                },
                "options": {
                    **fork_payload()["options"],
                    "actor_profile": "tagged_json",
                    "max_calls": 2,
                },
            }

        # Case 1: Actor enters <tool_call> after Call #1 -> returns [Call #1] immediately without Call #2.
        mode = "boundary"
        chunks_yielded = 0
        receipt = await plane.fork(register_live("actor-live-1"))
        calls = receipt.details["bundle"]["candidates"][0]["tool_calls"]
        self.assertEqual([c["name"] for c in calls], ["read"])
        self.assertEqual(chunks_yielded, 2)

        # Case 2: Actor request closes after Call #1 -> returns [Call #1] cleanly.
        mode = "closed_after_call1"
        chunks_yielded = 0
        receipt2 = await plane.fork(register_live("actor-live-2"))
        calls2 = receipt2.details["bundle"]["candidates"][0]["tool_calls"]
        self.assertEqual([c["name"] for c in calls2], ["read"])
        self.assertEqual(chunks_yielded, 2)

        # Case 3: Actor request closes before any call is decoded -> raises ControlRequestClosedError immediately.
        mode = "closed_before_call"
        chunks_yielded = 0
        with self.assertRaises(ControlRequestClosedError):
            await plane.fork(register_live("actor-live-3"))
        self.assertEqual(chunks_yielded, 1)

        # Case 4: Actor exits reasoning (</think>) after Call #1 -> early-returns [Call #1] before <tool_call>.
        mode = "reasoning_closed"
        chunks_yielded = 0
        receipt4 = await plane.fork(register_live("actor-live-4"))
        calls4 = receipt4.details["bundle"]["candidates"][0]["tool_calls"]
        self.assertEqual([c["name"] for c in calls4], ["read"])
        self.assertEqual(chunks_yielded, 2)

        # Case 5: Actor enters <tool_call> before any call is decoded -> aborts immediately.
        mode = "boundary_before_call"
        chunks_yielded = 0
        with self.assertRaisesRegex(ControlRequestClosedError, "superseded by actor tool call"):
            await plane.fork(register_live("actor-live-5"))
        self.assertEqual(chunks_yielded, 1)

        # Case 6: Long Call #2 exceeds additional_call_max_tokens -> early-returns [Call #1] with exact logprobs.
        mode = "long_call2"
        chunks_yielded = 0
        payload6 = register_live("actor-live-6")
        payload6["options"]["additional_call_max_tokens"] = 4
        receipt6 = await plane.fork(payload6)
        cand6 = receipt6.details["bundle"]["candidates"][0]
        self.assertEqual([c["name"] for c in cand6["tool_calls"]], ["read"])
        self.assertEqual(cand6["fork"]["logprobs"]["token_count"], 3)
        self.assertEqual(chunks_yielded, 3)


def candidate_payload():
    return {
        "version": 2,
        "request_id": "actor-request",
        "format": "tagged_json",
        "boundary": "<tool_call>",
        "candidates": [
            {
                "id": "external",
                "action_identity": {
                    "version": 1,
                    "predicted_action_id": "external",
                    "execution_action_id": "external",
                    "projected": False,
                },
                "sources": ["drafter", "pattern-aware"],
                "provenance": [{"proposalID": "p", "actionID": "a"}],
                "tool_call": {
                    "name": "read",
                    "arguments": {"path": "in.txt"},
                },
            }
        ],
    }


def fork_payload():
    return {
        "request_id": "actor-request",
        "model": {"id": "tiny"},
        "context": {
            "provider_payload": {"model": "tiny", "prompt": "PROMPT"}
        },
        "snapshot": {
            "generated_text": "observed",
            "content": "observed",
            "chunk_count": 1,
            "output_chunk_count": 1,
            "token_count": 4,
            "attempt": 2,
        },
        "options": {
            "decoder": "tagged_json",
            "draft_format": "tagged_json",
            "draft_boundary": "<tool_call>",
            "max_tokens": 64,
            "max_draft_tokens": 20,
            "temperature": 0,
            "require_logprobs": True,
        },
    }


def expect_verification(
    drafted: int,
    accepted: int,
    candidate_id: str,
) -> dict:
    return {
        "num_spec_steps": 1,
        "num_draft_tokens": drafted,
        "num_accepted_draft_tokens": accepted,
        "num_rejected_draft_tokens": drafted - accepted,
        "draft_acceptance_rate": accepted / drafted,
        "mean_acceptance_length": 1 + accepted,
        "per_step_drafted": [drafted],
        "per_step_accepted": [accepted],
        "steps": [{
            "candidate_index": 0,
            "candidate_id": candidate_id,
            "candidate_ids": [candidate_id],
            "sources": ["drafter", "pattern-aware"],
            "drafted_tokens": drafted,
            "accepted_tokens": accepted,
            "rejected_tokens": drafted - accepted,
        }],
        "unresolved_proposals": 0,
        "unresolved_draft_tokens": 0,
    }


if __name__ == "__main__":
    unittest.main()
