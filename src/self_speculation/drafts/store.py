"""Thread-safe, request-scoped draft storage for engine-side verification."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .base import (
    DraftBundle,
    DraftReceipt,
    DraftRequest,
    DraftVerificationOutcome,
    DraftVerificationStep,
)

BoundaryTokenizer = Callable[[str], Sequence[int]]


def _slice_ints(
    sequence: Sequence[int], start: int, stop: int, *, offset: int = 0
) -> Sequence[int]:
    lo, hi = start - offset, stop - offset
    if lo >= hi:
        return ()
    if callable(getattr(sequence, "tolist", None)):
        return sequence[lo:hi].tolist()
    if isinstance(sequence, (list, tuple)):
        return sequence[lo:hi]
    return [int(sequence[i]) for i in range(lo, hi)]


def _last_subsequence(
    sequence: Sequence[int],
    needle: Sequence[int],
    *,
    start: int = 0,
    end: int | None = None,
    offset: int = 0,
) -> int | None:
    needle_len = len(needle)
    stop = offset + len(sequence) if end is None else end
    if not needle_len or stop - start < needle_len:
        return None
    window = _slice_ints(sequence, start, stop, offset=offset)
    win_len = len(window)
    if win_len < needle_len:
        return None
    last_target, last_off = needle[-1], needle_len - 1
    for rel in range(win_len - needle_len, -1, -1):
        if window[rel + last_off] != last_target:
            continue
        if last_off == 0 or all(window[rel + k] == needle[k] for k in range(last_off)):
            return start + rel
    return None


def _common_prefix_slice(
    sequence: Sequence[int],
    start: int,
    length: int,
    candidate: tuple[int, ...],
    *,
    offset: int = 0,
) -> int:
    limit = min(length, len(candidate))
    if limit <= 0:
        return 0
    window = _slice_ints(sequence, start, start + limit, offset=offset)
    matched = 0
    while matched < limit and window[matched] == candidate[matched]:
        matched += 1
    return matched


def _metadata_strings(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


@dataclass(frozen=True, slots=True)
class DraftProposal:
    request_id: str
    token_ids: tuple[int, ...]
    skipped_prefix_tokens: int
    generated_body_tokens: int
    boundary_index: int
    candidate_index: int = 0
    candidate_count: int = 1
    candidate_id: str | None = None


@dataclass(frozen=True, slots=True)
class DraftStoreSnapshot:
    active_requests: int
    registrations: int
    injections: int
    proposed_tokens: int
    divergent_drafts: int
    stale_drafts: int
    registered_candidates: int = 0
    fallback_injections: int = 0
    resolved_proposals: int = 0
    unresolved_proposals: int = 0
    unresolved_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    rejected_draft_tokens: int = 0


@dataclass(slots=True)
class _CandidateDraft:
    token_ids: tuple[int, ...]
    boundary_token_ids: tuple[int, ...]
    prompt_token_count: int
    identity: tuple[object, ...]
    candidate_id: str | None = None
    candidate_ids: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    fired: bool = False
    diverged: bool = False


@dataclass(frozen=True, slots=True)
class _PendingProposal:
    token_ids: tuple[int, ...]
    sequence_length: int
    candidate_index: int
    candidate_id: str | None
    candidate_ids: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(slots=True)
class _BoundaryScanState:
    scanned_length: int = 0
    last_boundary_abs: int = -1


@dataclass(slots=True)
class _RequestDraft:
    candidates: tuple[_CandidateDraft, ...]
    last_offer_sequence_length: int | None = None
    pending: _PendingProposal | None = None
    verification_steps: list[DraftVerificationStep] = field(default_factory=list)
    boundary_scans: dict[tuple[int, tuple[int, ...]], _BoundaryScanState] = field(
        default_factory=dict
    )


class BoundaryDraftStore:
    """Offer a registered continuation once a generated boundary appears."""

    def __init__(
        self,
        *,
        max_draft_tokens: int = 28,
        inject_window: int = 512,
        resync_anchor_tokens: int = 4,
        boundary_tokenizer: BoundaryTokenizer | None = None,
    ) -> None:
        if max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be positive")
        if inject_window < 0:
            raise ValueError("inject_window must be non-negative")
        if resync_anchor_tokens < 0:
            raise ValueError("resync_anchor_tokens must be non-negative")
        self.max_draft_tokens = max_draft_tokens
        self.inject_window = inject_window
        self.resync_anchor_tokens = resync_anchor_tokens
        self.boundary_tokenizer = boundary_tokenizer
        self._lock = threading.RLock()
        self._requests: dict[str, _RequestDraft] = {}
        self._registrations = 0
        self._injections = 0
        self._proposed_tokens = 0
        self._divergent_drafts = 0
        self._stale_drafts = 0
        self._registered_candidates = 0
        self._fallback_injections = 0
        self._resolved_proposals = 0
        self._unresolved_proposals = 0
        self._unresolved_draft_tokens = 0
        self._accepted_draft_tokens = 0
        self._rejected_draft_tokens = 0

    @property
    def has_active_requests(self) -> bool:
        return bool(self._requests)

    def has_request(self, request_id: str) -> bool:
        return request_id in self._requests

    def get_request_state(self, request_id: str) -> _RequestDraft | None:
        with self._lock:
            return self._requests.get(request_id)

    def apply_external_sync(
        self,
        request_id: str,
        *,
        fired: Sequence[int],
        scan_lengths: Sequence[int],
        last_boundaries: Sequence[int],
        last_offer_sequence_length: int | None,
        pending: tuple[tuple[int, ...], int, int] | None,
        steps: Sequence[Sequence[int]],
        counters: Sequence[int],
        initial_pending_meta: tuple[int, str | None, tuple[str, ...], tuple[str, ...]]
        | None = None,
    ) -> None:
        """Fold deferred device-side overlay updates back into this store."""
        with self._lock:
            state = self._requests.get(request_id)
            if state is None:
                return

            def _meta(idx: int) -> tuple[int, str | None, tuple[str, ...], tuple[str, ...]]:
                if idx < 0 and initial_pending_meta is not None:
                    return initial_pending_meta
                cand = state.candidates[idx] if 0 <= idx < len(state.candidates) else None
                return (
                    idx,
                    cand.candidate_id if cand else None,
                    cand.candidate_ids if cand else (),
                    cand.sources if cand else (),
                )

            for idx, cand in enumerate(state.candidates):
                if idx < len(fired):
                    code = int(fired[idx])
                    if code == 1:
                        cand.fired = True
                    elif code == 2:
                        cand.diverged = True
                if idx < len(scan_lengths) and scan_lengths[idx] > 0:
                    key = (cand.prompt_token_count, cand.boundary_token_ids)
                    prev = state.boundary_scans.get(key)
                    slen = int(scan_lengths[idx])
                    if prev is None or slen >= prev.scanned_length:
                        state.boundary_scans[key] = _BoundaryScanState(
                            scanned_length=slen,
                            last_boundary_abs=int(last_boundaries[idx]) if idx < len(last_boundaries) else -1,
                        )
            if last_offer_sequence_length is not None:
                state.last_offer_sequence_length = int(last_offer_sequence_length)
            if pending is None:
                state.pending = None
            else:
                p_tokens, p_seq_len, p_cand_idx = pending
                c_idx, c_id, c_ids, c_sources = _meta(int(p_cand_idx))
                state.pending = _PendingProposal(
                    tuple(int(t) for t in p_tokens), int(p_seq_len), c_idx, c_id, c_ids, c_sources
                )
            for row in steps:
                c_idx, c_id, c_ids, c_sources = _meta(int(row[2]))
                state.verification_steps.append(
                    DraftVerificationStep(int(row[0]), int(row[1]), c_idx, c_id, c_ids, c_sources)
                )
            if len(counters) >= 8:
                self._injections += int(counters[0])
                self._proposed_tokens += int(counters[1])
                self._divergent_drafts += int(counters[2])
                self._stale_drafts += int(counters[3])
                self._fallback_injections += int(counters[4])
                self._resolved_proposals += int(counters[5])
                self._accepted_draft_tokens += int(counters[6])
                self._rejected_draft_tokens += int(counters[7])

    def _boundary_tokens(self, draft: DraftRequest) -> tuple[int, ...]:
        if draft.boundary is None:
            raise ValueError("engine-side draft feedback requires a boundary")
        if draft.boundary.token_ids:
            return draft.boundary.token_ids
        if draft.boundary.text and self.boundary_tokenizer is not None:
            tokens = tuple(int(t) for t in self.boundary_tokenizer(draft.boundary.text))
            if tokens:
                return tokens
        raise ValueError("draft boundary needs token_ids or a configured boundary_tokenizer")

    def _candidate(self, draft: DraftRequest) -> _CandidateDraft:
        if not draft.token_ids:
            raise ValueError("engine-side draft feedback requires token_ids")
        boundary_tokens = self._boundary_tokens(draft)
        if draft.prompt_token_count is None:
            raise ValueError("engine-side draft feedback requires prompt_token_count")
        token_ids = tuple(int(t) for t in draft.token_ids)
        raw_cid = draft.metadata.get("candidate_id")
        candidate_id = str(raw_cid).strip() if raw_cid is not None else None
        if candidate_id == "":
            candidate_id = None
        candidate_ids = tuple(
            dict.fromkeys(
                v
                for v in (
                    *((candidate_id,) if candidate_id is not None else ()),
                    *_metadata_strings(draft.metadata.get("candidate_ids")),
                )
            )
        )
        identity: tuple[object, ...] = (
            ("id", candidate_id) if candidate_id is not None else ("tokens", token_ids, boundary_tokens)
        )
        return _CandidateDraft(
            token_ids=token_ids,
            boundary_token_ids=boundary_tokens,
            prompt_token_count=draft.prompt_token_count,
            identity=identity,
            candidate_id=candidate_id,
            candidate_ids=candidate_ids,
            sources=_metadata_strings(draft.metadata.get("sources")),
        )

    def register_bundle(self, bundle: DraftBundle) -> DraftReceipt:
        candidates: list[_CandidateDraft] = []
        seen: set[tuple[object, ...]] = set()
        for draft in bundle.drafts:
            candidate = self._candidate(draft)
            if candidate.identity not in seen:
                seen.add(candidate.identity)
                candidates.append(candidate)
        if not candidates:
            raise ValueError("draft bundle has no distinct candidates")

        with self._lock:
            previous = self._requests.get(bundle.request_id)
            if previous is not None:
                prev_map = {c.identity: c for c in previous.candidates}
                for cand in candidates:
                    old = prev_map.get(cand.identity)
                    if (
                        old is not None
                        and old.token_ids == cand.token_ids
                        and old.boundary_token_ids == cand.boundary_token_ids
                    ):
                        cand.fired = old.fired
                        cand.diverged = old.diverged
            self._requests[bundle.request_id] = _RequestDraft(
                candidates=tuple(candidates),
                last_offer_sequence_length=previous.last_offer_sequence_length if previous else None,
                pending=previous.pending if previous else None,
                verification_steps=list(previous.verification_steps) if previous else [],
                boundary_scans=dict(previous.boundary_scans) if previous else {},
            )
            self._registrations += 1
            self._registered_candidates += len(candidates)
        return DraftReceipt(
            request_id=bundle.request_id,
            registered=True,
            draft_token_count=max(len(c.token_ids) for c in candidates),
            details={
                "candidate_count": len(candidates),
                "input_candidate_count": len(bundle.drafts),
                "replaced": previous is not None,
            },
        )

    @staticmethod
    def _find_boundary_abs(
        state: _RequestDraft,
        sequence_token_ids: Sequence[int],
        sequence_length: int,
        prompt_token_count: int,
        boundary_token_ids: tuple[int, ...],
        *,
        prompt_offset: int = 0,
    ) -> int | None:
        prompt_start = max(prompt_offset, min(prompt_token_count, sequence_length))
        if sequence_length - prompt_start < len(boundary_token_ids):
            return None
        key = (prompt_token_count, boundary_token_ids)
        scan = state.boundary_scans.get(key)
        if scan is None or sequence_length < scan.scanned_length:
            found = _last_subsequence(
                sequence_token_ids, boundary_token_ids, start=prompt_start, end=sequence_length, offset=prompt_offset
            )
            state.boundary_scans[key] = _BoundaryScanState(sequence_length, -1 if found is None else found)
            return found
        if sequence_length > scan.scanned_length:
            search_start = max(prompt_start, scan.scanned_length - len(boundary_token_ids) + 1)
            newer = _last_subsequence(
                sequence_token_ids, boundary_token_ids, start=search_start, end=sequence_length, offset=prompt_offset
            )
            if newer is not None:
                scan.last_boundary_abs = newer
            scan.scanned_length = sequence_length
        return scan.last_boundary_abs if scan.last_boundary_abs >= prompt_start else None

    def _emit_proposal(
        self,
        request_id: str,
        state: _RequestDraft,
        candidate_index: int,
        candidate: _CandidateDraft,
        *,
        start_offset: int,
        limit: int,
        sequence_length: int,
        generated_body_len: int,
        boundary_index: int,
    ) -> DraftProposal:
        proposed = candidate.token_ids[start_offset : start_offset + limit]
        if start_offset + len(proposed) >= len(candidate.token_ids):
            candidate.fired = True
        state.last_offer_sequence_length = sequence_length
        state.pending = _PendingProposal(
            token_ids=tuple(proposed),
            sequence_length=sequence_length,
            candidate_index=candidate_index,
            candidate_id=candidate.candidate_id,
            candidate_ids=candidate.candidate_ids,
            sources=candidate.sources,
        )
        self._injections += 1
        self._proposed_tokens += len(proposed)
        if candidate_index > 0:
            self._fallback_injections += 1
        return DraftProposal(
            request_id=request_id,
            token_ids=proposed,
            skipped_prefix_tokens=start_offset,
            generated_body_tokens=generated_body_len,
            boundary_index=boundary_index,
            candidate_index=candidate_index,
            candidate_count=len(state.candidates),
            candidate_id=candidate.candidate_id,
        )

    def _offer_locked(
        self,
        request_id: str,
        sequence_token_ids: Sequence[int],
        sequence_length: int,
        max_tokens: int | None,
        prompt_offset: int,
    ) -> DraftProposal | None:
        state = self._requests.get(request_id)
        if state is None:
            return None
        self._resolve_from_sequence(state, sequence_token_ids, sequence_length, prompt_offset=prompt_offset)
        if state.last_offer_sequence_length == sequence_length:
            return None
        limit = min(max_tokens or self.max_draft_tokens, self.max_draft_tokens)
        anchor_len = self.resync_anchor_tokens
        resync_candidates: list[tuple[int, _CandidateDraft, int, int]] = []
        for candidate_index, candidate in enumerate(state.candidates):
            if candidate.fired:
                continue
            boundary_abs = self._find_boundary_abs(
                state, sequence_token_ids, sequence_length,
                candidate.prompt_token_count, candidate.boundary_token_ids, prompt_offset=prompt_offset,
            )
            if boundary_abs is None:
                continue
            boundary_index = boundary_abs - min(candidate.prompt_token_count, sequence_length)
            body_start = boundary_abs + len(candidate.boundary_token_ids)
            generated_body_len = sequence_length - body_start
            if generated_body_len > self.inject_window:
                candidate.fired = True
                self._stale_drafts += 1
                continue
            if candidate.diverged:
                if anchor_len > 0 and generated_body_len >= anchor_len and len(candidate.token_ids) > anchor_len:
                    resync_candidates.append((candidate_index, candidate, boundary_index, generated_body_len))
                continue
            common = _common_prefix_slice(
                sequence_token_ids, body_start, generated_body_len, candidate.token_ids, offset=prompt_offset
            )
            if common != generated_body_len:
                self._divergent_drafts += 1
                if anchor_len > 0 and len(candidate.token_ids) > anchor_len:
                    candidate.diverged = True
                    if generated_body_len >= anchor_len:
                        resync_candidates.append((candidate_index, candidate, boundary_index, generated_body_len))
                else:
                    candidate.fired = True
                continue
            if common >= len(candidate.token_ids):
                candidate.fired = True
                continue
            return self._emit_proposal(
                request_id, state, candidate_index, candidate,
                start_offset=common, limit=limit, sequence_length=sequence_length,
                generated_body_len=generated_body_len, boundary_index=boundary_index,
            )

        if resync_candidates:
            anchor = tuple(
                _slice_ints(sequence_token_ids, sequence_length - anchor_len, sequence_length, offset=prompt_offset)
            )
            if len(anchor) == anchor_len:
                last_tok = anchor[-1]
                for candidate_index, candidate, boundary_index, generated_body_len in resync_candidates:
                    draft_tokens = candidate.token_ids
                    match_end = next(
                        (
                            pos
                            for pos in range(len(draft_tokens) - 1, anchor_len - 1, -1)
                            if draft_tokens[pos - 1] == last_tok and draft_tokens[pos - anchor_len : pos] == anchor
                        ),
                        -1,
                    )
                    if match_end > 0:
                        return self._emit_proposal(
                            request_id, state, candidate_index, candidate,
                            start_offset=match_end, limit=limit, sequence_length=sequence_length,
                            generated_body_len=generated_body_len, boundary_index=boundary_index,
                        )
        return None

    def offer(
        self,
        request_id: str,
        sequence_token_ids: Sequence[int],
        *,
        sequence_length: int | None = None,
        max_tokens: int | None = None,
        prompt_offset: int = 0,
    ) -> DraftProposal | None:
        if prompt_offset < 0:
            raise ValueError("prompt_offset must be non-negative")
        total = prompt_offset + len(sequence_token_ids)
        seq_len = total if sequence_length is None else sequence_length
        if seq_len < prompt_offset or seq_len > total:
            raise ValueError("sequence_length is outside sequence_token_ids")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if request_id not in self._requests:
            return None
        with self._lock:
            return self._offer_locked(request_id, sequence_token_ids, seq_len, max_tokens, prompt_offset)

    def offer_batch(
        self,
        items: Sequence[
            tuple[int, str, Sequence[int], int] | tuple[int, str, Sequence[int], int, int]
        ],
        *,
        max_tokens: int | None = None,
        prompt_offset: int = 0,
    ) -> list[tuple[int, DraftProposal]]:
        if not items or not self._requests:
            return []
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        matched: list[tuple[int, DraftProposal]] = []
        with self._lock:
            for item in items:
                row_index, request_id, seq, seq_len = item[0], item[1], item[2], item[3]
                row_offset = item[4] if len(item) == 5 else prompt_offset
                proposal = self._offer_locked(request_id, seq, seq_len, max_tokens, row_offset)
                if proposal is not None:
                    matched.append((row_index, proposal))
        return matched

    def _resolve_pending(self, state: _RequestDraft, accepted_tokens: int) -> bool:
        pending = state.pending
        if pending is None:
            return False
        if accepted_tokens < 0 or accepted_tokens > len(pending.token_ids):
            raise ValueError("accepted_tokens is outside the pending proposal")
        step = DraftVerificationStep(
            drafted_tokens=len(pending.token_ids),
            accepted_tokens=accepted_tokens,
            candidate_index=pending.candidate_index,
            candidate_id=pending.candidate_id,
            candidate_ids=pending.candidate_ids,
            sources=pending.sources,
        )
        state.verification_steps.append(step)
        state.pending = None
        self._resolved_proposals += 1
        self._accepted_draft_tokens += step.accepted_tokens
        self._rejected_draft_tokens += step.rejected_tokens
        return True

    def _resolve_from_sequence(
        self, state: _RequestDraft, sequence_token_ids: Sequence[int], sequence_length: int, *, prompt_offset: int = 0
    ) -> None:
        pending = state.pending
        if pending is None or sequence_length <= pending.sequence_length or pending.sequence_length < prompt_offset:
            return
        accepted = _common_prefix_slice(
            sequence_token_ids, pending.sequence_length, sequence_length - pending.sequence_length,
            pending.token_ids, offset=prompt_offset,
        )
        self._resolve_pending(state, accepted)

    def observe_acceptance(self, request_id: str, accepted_tokens: int) -> bool:
        with self._lock:
            state = self._requests.get(request_id)
            return self._resolve_pending(state, int(accepted_tokens)) if state is not None else False

    @staticmethod
    def _outcome(request_id: str, state: _RequestDraft) -> DraftVerificationOutcome:
        pending = state.pending
        return DraftVerificationOutcome(
            request_id=request_id,
            steps=tuple(state.verification_steps),
            unresolved_proposals=1 if pending is not None else 0,
            unresolved_draft_tokens=len(pending.token_ids) if pending is not None else 0,
        )

    def outcome(self, request_id: str) -> DraftVerificationOutcome | None:
        with self._lock:
            state = self._requests.get(request_id)
            return self._outcome(request_id, state) if state is not None else None

    def take_outcome(self, request_id: str) -> DraftVerificationOutcome | None:
        with self._lock:
            state = self._requests.pop(request_id, None)
            if state is None:
                return None
            outcome = self._outcome(request_id, state)
            self._unresolved_proposals += outcome.unresolved_proposals
            self._unresolved_draft_tokens += outcome.unresolved_draft_tokens
            return outcome

    def clear(self, request_id: str) -> bool:
        return self.take_outcome(request_id) is not None

    def clear_all(self) -> int:
        with self._lock:
            count = len(self._requests)
            for state in self._requests.values():
                if state.pending is not None:
                    self._unresolved_proposals += 1
                    self._unresolved_draft_tokens += len(state.pending.token_ids)
            self._requests.clear()
            return count

    def snapshot(self) -> DraftStoreSnapshot:
        with self._lock:
            return DraftStoreSnapshot(
                active_requests=len(self._requests),
                registrations=self._registrations,
                injections=self._injections,
                proposed_tokens=self._proposed_tokens,
                divergent_drafts=self._divergent_drafts,
                stale_drafts=self._stale_drafts,
                registered_candidates=self._registered_candidates,
                fallback_injections=self._fallback_injections,
                resolved_proposals=self._resolved_proposals,
                unresolved_proposals=self._unresolved_proposals,
                unresolved_draft_tokens=self._unresolved_draft_tokens,
                accepted_draft_tokens=self._accepted_draft_tokens,
                rejected_draft_tokens=self._rejected_draft_tokens,
            )


@dataclass(slots=True)
class BoundaryDraftFeedback:
    """Expose ``BoundaryDraftStore`` through the controller feedback protocol."""

    store: BoundaryDraftStore
    name: str = "boundary-draft-store"

    async def submit(self, bundle: DraftBundle) -> DraftReceipt:
        return self.store.register_bundle(bundle)

    async def clear(self, request_id: str) -> DraftVerificationOutcome | None:
        return self.store.take_outcome(request_id)
