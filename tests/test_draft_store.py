from __future__ import annotations

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

import httpx

from self_speculation import (
    BoundaryDraftStore,
    CallableDraftFeedback,
    DraftBoundary,
    DraftBundle,
    DraftReceipt,
    DraftRequest,
    HTTPDraftFeedback,
    ToolCall,
    ToolCallDraftBuilder,
    default_draft_boundary,
    format_tool_call_draft,
)


def _draft(
    request_id: str,
    *,
    tokens: tuple[int, ...] = (20, 21, 22),
    boundary: tuple[int, ...] = (10, 11),
    prompt_tokens: int = 2,
    cid: str | None = None,
) -> DraftRequest:
    return DraftRequest(
        request_id=request_id,
        token_ids=tokens,
        boundary=DraftBoundary(token_ids=boundary),
        prompt_token_count=prompt_tokens,
        metadata={"candidate_id": cid} if cid else {},
    )


class BoundaryDraftStoreTest(unittest.TestCase):
    def test_boundary_matching_prefix_skip_concurrency_and_cleanup(self) -> None:
        store = BoundaryDraftStore(max_draft_tokens=8, inject_window=1)
        store.register_bundle(DraftBundle("one", (_draft("one"),)))
        self.assertIsNone(store.offer("one", [90, 91, 5, 10]))
        prop = store.offer("one", [90, 91, 5, 10, 11, 20])
        self.assertIsNotNone(prop)
        assert prop is not None
        self.assertEqual(prop.token_ids, (21, 22))
        self.assertEqual(prop.skipped_prefix_tokens, 1)
        self.assertIsNone(store.offer("one", [90, 91, 5, 10, 11, 20]))

        # Divergent / stale tracking + thread-safe single offer.
        store.register_bundle(DraftBundle("div", (_draft("div"),)))
        self.assertIsNone(store.offer("div", [90, 91, 10, 11, 99]))
        store.register_bundle(DraftBundle("race", (_draft("race"),)))
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(lambda _: store.offer("race", [90, 91, 10, 11]), range(24)))
        self.assertEqual(sum(r is not None for r in results), 1)
        self.assertEqual(store.snapshot().divergent_drafts, 1)
        self.assertTrue(store.clear("one"))
        self.assertEqual(store.clear_all(), 2)

    def test_ranked_fallback_multistep_resync_and_verification(self) -> None:
        store = BoundaryDraftStore(max_draft_tokens=3, resync_anchor_tokens=4)
        store.register_bundle(
            DraftBundle(
                "r",
                (
                    _draft("r", tokens=(20, 21, 22, 99, 30, 31, 32, 33, 40, 41), boundary=(10,), cid="c0"),
                    _draft("r", tokens=(20, 88, 50), boundary=(10,), cid="c1"),
                ),
            )
        )
        # Step 1: c0 matches boundary.
        self.assertEqual(store.offer("r", [90, 91, 10]).token_ids, (20, 21, 22))
        # Step 2: diverges to 88 -> strict fallback c1 beats resync.
        fb = store.offer("r", [90, 91, 10, 20, 88])
        assert fb is not None
        self.assertEqual((fb.candidate_id, fb.token_ids), ("c1", (50,)))
        self.assertEqual(store.snapshot().fallback_injections, 1)

        # Suffix anchor resync on a single long draft.
        store.register_bundle(
            DraftBundle("s", (_draft("s", tokens=(20, 21, 22, 99, 30, 31, 32, 33, 40, 41), boundary=(10,)),))
        )
        self.assertEqual(store.offer("s", [90, 91, 10]).token_ids, (20, 21, 22))
        self.assertIsNone(store.offer("s", [90, 91, 10, 20, 21, 22, 88, 30, 31, 32]))
        resync = store.offer("s", [90, 91, 10, 20, 21, 22, 88, 30, 31, 32, 33])
        assert resync is not None
        self.assertEqual(resync.token_ids, (40, 41))
        self.assertIsNone(store.offer("s", [90, 91, 10, 20, 21, 22, 88, 30, 31, 32, 33, 40, 41]))
        outcome = store.take_outcome("s")
        assert outcome is not None
        self.assertEqual((outcome.proposed_tokens, outcome.accepted_tokens), (5, 5))

    def test_offer_batch_and_external_sync(self) -> None:
        store = BoundaryDraftStore(max_draft_tokens=4)
        store.register_bundle(DraftBundle("a", (_draft("a", tokens=(20, 21, 22), boundary=(10,)),)))
        batch = store.offer_batch([(0, "a", [10], 3, 2)])
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0][1].token_ids, (20, 21, 22))

        store.register_bundle(DraftBundle("g", (_draft("g", tokens=(20, 21), boundary=(10,)),)))
        store.apply_external_sync(
            "g",
            fired=[0],
            scan_lengths=[4],
            last_boundaries=[2],
            last_offer_sequence_length=3,
            pending=((20, 21), 3, 0),
            steps=[[2, 2, 0]],
            counters=[1, 2, 0, 0, 0, 1, 2, 0],
        )
        outcome = store.take_outcome("g")
        assert outcome is not None
        self.assertEqual((outcome.proposed_tokens, outcome.accepted_tokens), (2, 2))


class DraftBuilderAndFeedbackTest(unittest.IsolatedAsyncioTestCase):
    async def test_builder_callable_and_http_feedback_roundtrip(self) -> None:
        builder = ToolCallDraftBuilder(
            formatter=format_tool_call_draft,
            tokenizer=lambda s: [ord(c) for c in s],
            boundary_resolver=default_draft_boundary,
            max_draft_tokens=16,
        )
        draft = await builder.build_for_request(
            (ToolCall(name="read", arguments={"path": "a.txt"}, format="tagged_json"),),
            request_id="req",
        )
        self.assertEqual(len(draft.token_ids), 16)
        self.assertTrue(draft.boundary and draft.boundary.token_ids)

        seen: list[str] = []
        cb = CallableDraftFeedback(
            submitter=lambda b: (seen.append(b.request_id), DraftReceipt(b.request_id, True, len(b.drafts[0].token_ids)))[1],
            clearer=lambda rid: seen.append(f"clear:{rid}"),
        )
        receipt = await cb.submit(DraftBundle("req", (draft,)))
        await cb.clear("req")
        self.assertTrue(receipt.registered)
        self.assertEqual(seen, ["req", "clear:req"])

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            return httpx.Response(200, json={"request_id": body["request_id"], "registered": True, "draft_token_count": 16})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http_fb = HTTPDraftFeedback("http://engine/drafts", client=client)
            r = await http_fb.submit(DraftBundle("req", (draft,)))
            self.assertTrue(r.registered)


if __name__ == "__main__":
    unittest.main()
