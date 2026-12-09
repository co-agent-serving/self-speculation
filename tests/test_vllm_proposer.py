from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
from fastapi import FastAPI

from self_speculation import (
    DraftBoundary,
    DraftBundle,
    DraftRequest,
    SelfSpeculationEndpointPlugin,
    VLLMBoundaryOverlay,
    VLLMBoundaryProposer,
    VLLMCollectiveRPCDraftFeedback,
    VLLMHTTPDraftFeedback,
    VLLMIntegrationError,
    install_vllm_http_routes,
    install_vllm_request_id_hook,
    install_vllm_worker_rpc,
)


def _bundle(*drafts: DraftRequest) -> DraftBundle:
    return DraftBundle(drafts[0].request_id, drafts)


def _proposer() -> VLLMBoundaryProposer:
    config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=4))
    with patch("self_speculation.integrations.vllm.install_vllm_request_id_hook"), patch(
        "self_speculation.integrations.vllm.install_vllm_worker_rpc"
    ):
        return VLLMBoundaryProposer(config)


class FakeEngineClient:
    def __init__(self, *, pending: int = 0, results=None) -> None:
        self.calls: list[tuple[str, float | None, tuple[object, ...]]] = []
        self.pending = pending
        self.results = results
        self.renderer = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text, *, add_special_tokens: list(text.encode("utf-8")))
        )

    async def collective_rpc(self, method, *, timeout=None, args=()):
        self.calls.append((method, timeout, args))
        if self.results is not None:
            return self.results
        if method.endswith("register_draft_bundle"):
            if self.pending:
                self.pending -= 1
                return [{"status": "pending", "reason": "request_not_active"}]
            return [{"status": "ok", "registered": True, "draft_token_count": 2, "candidate_count": len(args[1])}]
        if method.endswith("draft_status"):
            return [{"status": "ok", "active_requests": 1}]
        return [{
            "status": "cleared",
            "verification": {
                "num_spec_steps": 1, "num_draft_tokens": 2,
                "num_accepted_draft_tokens": 1, "num_rejected_draft_tokens": 1,
                "per_step_drafted": [2], "per_step_accepted": [1],
            },
        }]


class VLLMProposerAndOverlayTest(unittest.IsolatedAsyncioTestCase):
    def test_request_id_hook_proposer_and_worker_rpc(self) -> None:
        class FakeRunner:
            def __init__(self, drafter, ids):
                self.drafter = drafter
                self.input_batch = SimpleNamespace(req_ids=ids)

            def propose_draft_token_ids(self, value: str) -> str:
                return value

        proposer = _proposer()
        runner = FakeRunner(proposer, ["main:fork", "main"])
        self.assertTrue(install_vllm_request_id_hook(FakeRunner))
        self.assertFalse(install_vllm_request_id_hook(FakeRunner))
        runner.propose_draft_token_ids("ok")

        proposer.register_draft_bundle(
            "main", [[20, 21], [20, 99, 30]], [[10], [10]], 2,
            candidate_metadata=[{"candidate_id": "first"}, {"candidate_id": "fallback"}],
        )
        self.assertEqual(proposer.propose([[7], [8]], [3, 3], [[90, 91, 7], [90, 91, 10]]), [[], [20, 21]])
        self.assertEqual(proposer.propose([[7], [8]], [3, 5], [[90, 91, 7, 0, 0], [90, 91, 10, 20, 99]]), [[], [30]])
        cleared = proposer.clear_request("main")
        self.assertEqual(cleared["verification"]["num_accepted_draft_tokens"], 1)

        class Worker:
            pass

        w = Worker()
        w.model_runner = SimpleNamespace(
            drafter=_proposer(),
            requests={"cmpl-main-0-rand": SimpleNamespace(prompt_token_ids=[9, 8, 7])},
        )
        self.assertTrue(install_vllm_worker_rpc(Worker))
        reg = w.self_speculation_register_draft_bundle("main", [[1, 2]], [[9]], None, None)
        self.assertEqual(reg["internal_request_id"], "cmpl-main-0-rand")
        w.model_runner.requests["chatcmpl-shared-a"] = SimpleNamespace(prompt_token_ids=[1])
        w.model_runner.requests["chatcmpl-shared-b"] = SimpleNamespace(prompt_token_ids=[1])
        self.assertEqual(w.self_speculation_register_draft_bundle("shared", [[1]], [[2]], None)["status"], "error")

    async def test_collective_rpc_http_routes_and_endpoint_plugin(self) -> None:
        client_engine = FakeEngineClient(pending=1)
        app = FastAPI()
        plugin = SelfSpeculationEndpointPlugin()
        plugin.attach_router(app)
        await plugin.init_state(client_engine, app.state, SimpleNamespace())
        self.assertFalse(install_vllm_http_routes(app))

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://vllm") as http:
            feedback = VLLMHTTPDraftFeedback("http://vllm", client=http)
            r = await feedback.submit(_bundle(DraftRequest("req", token_ids=(20, 21), boundary=DraftBoundary(token_ids=(10,)))))
            # pending=1 triggers automatic admission retry.
            self.assertTrue(r.registered)
            cand = await http.post("/self-speculation/candidates", json={
                "request_id": "actor", "format": "tagged_json", "boundary": "<tool_call>",
                "candidates": [{"id": "c", "tool_call": {"name": "read", "arguments": {"path": "a"}}}],
            })
            self.assertEqual(cand.status_code, 200)
            outcome = await feedback.clear("actor")
            self.assertEqual(outcome.accepted_tokens if outcome else None, 1)
            bad = await http.post("/self-speculation/draft-bundles", json={"request_id": "x", "drafts": [{"token_ids": [1]}]})
            self.assertEqual(bad.status_code, 422)

        with self.assertRaises(VLLMIntegrationError):
            await VLLMCollectiveRPCDraftFeedback(FakeEngineClient(results=[{"status": "skipped"}])).submit(
                _bundle(DraftRequest("x", token_ids=(1,), boundary=DraftBoundary(token_ids=(2,))))
            )

    def test_discovers_npu_workers_and_overlays_wrapped_or_stored_drafts(self) -> None:
        class FakeNPUWorker:
            pass

        class FakeNPURunner:
            def __init__(self) -> None:
                self.drafter = SimpleNamespace(num_speculative_tokens=3)
                self.input_batch = SimpleNamespace(
                    req_ids=["main", "idle"],
                    num_tokens_no_spec=np.asarray([3, 3], dtype=np.int32),
                    token_ids_cpu=np.asarray([[90, 91, 10, 0, 0], [90, 91, 5, 0, 0]], dtype=np.int32),
                )
                self.requests = {"main": SimpleNamespace(prompt_token_ids=[90, 91])}
                self._draft_token_ids = None

            def propose_draft_token_ids(self, _sched, _sampled):
                self._draft_token_ids = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
                return None

        fake_worker_mod = types.ModuleType("vllm_ascend.worker.worker")
        fake_worker_mod.NPUWorker = FakeNPUWorker
        fake_runner_mod = types.ModuleType("vllm_ascend.worker.model_runner_v1")
        fake_runner_mod.NPUModelRunner = FakeNPURunner
        with patch.dict(
            sys.modules,
            {
                "vllm_ascend": types.ModuleType("vllm_ascend"),
                "vllm_ascend.worker": types.ModuleType("vllm_ascend.worker"),
                "vllm_ascend.worker.worker": fake_worker_mod,
                "vllm_ascend.worker.model_runner_v1": fake_runner_mod,
            },
        ):
            self.assertTrue(install_vllm_worker_rpc())
            self.assertTrue(install_vllm_request_id_hook())

        worker = FakeNPUWorker()
        worker.model_runner = FakeNPURunner()
        worker.self_speculation_register_draft_bundle("main", [[20, 21, 22]], [[10]], None, None)
        worker.model_runner.propose_draft_token_ids(None, np.asarray([[10], [5]]))
        self.assertEqual(worker.model_runner._draft_token_ids.tolist(), [[20, 21, 22], [4, 5, 6]])
        wrapper = SimpleNamespace(draft_token_ids=np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.int32))
        worker.self_speculation_register_draft_bundle("main", [[30, 31, 32]], [[10]], None, None)
        worker.model_runner.input_batch.num_tokens_no_spec = np.asarray([4, 3], dtype=np.int32)
        worker.model_runner.input_batch.token_ids_cpu[0, 3] = 30
        overlay = getattr(worker.model_runner, "_self_speculation_boundary_overlay")
        overlay.apply(worker.model_runner, wrapper)
        self.assertEqual(wrapper.draft_token_ids[0, :2].tolist(), [31, 32])

    def test_vllm_v2_speculator_overlay_and_gpu_engine_sync(self) -> None:
        class FakeV2Runner:
            def __init__(self) -> None:
                self.num_speculative_steps = 3
                self.speculator = SimpleNamespace(
                    propose=lambda batch, *, dummy_run=False: np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
                )
                self.req_states = SimpleNamespace(
                    req_id_to_index={"chatcmpl-actor-1": 1, "other": 0},
                    prompt_len=SimpleNamespace(np=np.asarray([2, 2], dtype=np.int32)),
                    total_len=SimpleNamespace(gpu=np.asarray([3, 3], dtype=np.int32)),
                    all_token_ids=SimpleNamespace(gpu=np.asarray([[90, 91, 5, 0, 0], [90, 91, 10, 0, 0]], dtype=np.int32)),
                )

        class V2Worker:
            pass

        w = V2Worker()
        w.model_runner = FakeV2Runner()
        install_vllm_worker_rpc(V2Worker)
        self.assertTrue(w.self_speculation_register_draft_bundle("actor", [[20, 21, 22, 23]], [[10]], None, None)["registered"])
        batch = SimpleNamespace(req_ids=["other", "chatcmpl-actor-1"])
        self.assertEqual(w.model_runner.speculator.propose(batch, dummy_run=True).tolist(), [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(w.model_runner.speculator.propose(batch).tolist(), [[1, 2, 3], [20, 21, 22]])
        self.assertTrue(w.self_speculation_clear_draft("actor")["removed"])

        # GPU engine sync roundtrip on status + clear.
        class FakeGPU:
            slots: set[str] = set()

            def has_slot(self, rid: str) -> bool:
                return rid in self.slots

            def has_any_slots(self) -> bool:
                return bool(self.slots)

            def apply(self, store, matched, tok, tlen, result, width):
                for idx, rid, _ in matched:
                    self.slots.add(rid)
                    result[idx, : min(width, 2)] = [20, 21][:width]
                return []

            def sync_request_to_store(self, rid, store, *, release=False):
                if release:
                    self.slots.discard(rid)
                store.apply_external_sync(rid, fired=[0], scan_lengths=[4], last_boundaries=[2],
                                          last_offer_sequence_length=3, pending=((20, 21), 3, 0),
                                          steps=[[2, 2, 0]], counters=[1, 2, 0, 0, 0, 1, 2, 0])

            def sync_all_to_store(self, store, *, release=False):
                for rid in list(self.slots):
                    self.sync_request_to_store(rid, store, release=release)

        overlay = VLLMBoundaryOverlay(3)
        overlay._gpu_engine = FakeGPU()
        overlay.register_draft_bundle("r1", [[20, 21, 22]], [[10]], 2)
        r = SimpleNamespace(req_states=SimpleNamespace(
            req_id_to_index={"r1": 0},
            all_token_ids=SimpleNamespace(gpu=np.zeros((1, 8), dtype=np.int32)),
            total_len=SimpleNamespace(gpu=np.asarray([3], dtype=np.int32)),
        ))
        out = overlay.apply_v2(r, SimpleNamespace(req_ids=["r1"]), np.asarray([[1, 2, 3]], dtype=np.int64))
        self.assertEqual(out[0, :2].tolist(), [20, 21])
        self.assertEqual(overlay.clear_request("r1")["verification"]["num_accepted_draft_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
