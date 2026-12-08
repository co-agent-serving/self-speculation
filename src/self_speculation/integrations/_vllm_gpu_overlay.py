"""Zero-sync Triton GPU fast path for vLLM V2 D3 boundary draft overlay.

Eliminates per-step CPU-GPU synchronization (``.tolist()``) inside
``VLLMBoundaryOverlay.apply_v2`` while preserving exact ``BoundaryDraftStore``
semantics, including incremental boundary scanning, ``inject_window`` expiry,
ranked multi-candidate fallback, and full per-step verification accounting.

Only imported lazily on CUDA vLLM V2 runners; non-CUDA and NPU paths remain
completely untouched.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


MAX_SLOTS = 64
MAX_CANDS = 32
MAX_BOUND_POOL = 256
MAX_DRAFT_POOL = 4096
MAX_K = 32
MAX_LOG_STEPS = 512
NUM_COUNTERS = 8
RING_DEPTH = 16


if TRITON_AVAILABLE:

    @triton.jit
    def _v2_boundary_overlay_kernel(
        dispatch_batch_ptr,
        dispatch_state_ptr,
        dispatch_slot_ptr,
        all_token_ids_ptr,
        all_token_ids_stride0,
        total_len_ptr,
        result_ptr,
        result_stride0,
        # Slot configuration & candidate pools
        slot_num_cands_ptr,
        cand_prompt_len_ptr,
        cand_bound_off_ptr,
        cand_bound_len_ptr,
        cand_draft_off_ptr,
        cand_draft_len_ptr,
        bound_pool_ptr,
        draft_pool_ptr,
        # Mutable per-candidate GPU state
        cand_fired_ptr,
        cand_scan_len_ptr,
        cand_last_bound_ptr,
        # Mutable per-slot GPU state
        slot_last_offer_len_ptr,
        slot_has_pending_ptr,
        slot_pending_seq_len_ptr,
        slot_pending_cand_idx_ptr,
        slot_pending_len_ptr,
        slot_pending_tokens_ptr,
        # Verification step log & counters
        slot_step_count_ptr,
        slot_step_log_ptr,
        slot_counters_ptr,
        # Runtime scalars
        width: tl.int32,
        inject_window: tl.int32,
        MAX_CANDS_C: tl.constexpr,
        MAX_BOUND_POOL_C: tl.constexpr,
        MAX_DRAFT_POOL_C: tl.constexpr,
        MAX_K_C: tl.constexpr,
        MAX_LOG_STEPS_C: tl.constexpr,
        NUM_COUNTERS_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch_idx = tl.load(dispatch_batch_ptr + pid).to(tl.int64)
        state_idx = tl.load(dispatch_state_ptr + pid).to(tl.int64)
        slot = tl.load(dispatch_slot_ptr + pid).to(tl.int32)
        seq_len = tl.load(total_len_ptr + state_idx).to(tl.int32)

        if seq_len > 0:
            tok_row_ptr = all_token_ids_ptr + state_idx * all_token_ids_stride0
            cand_base = slot * MAX_CANDS_C
            bound_base = slot * MAX_BOUND_POOL_C
            draft_base = slot * MAX_DRAFT_POOL_C
            pend_tok_base = slot * MAX_K_C
            ctr_base = slot * NUM_COUNTERS_C

            # 1. Resolve any pending proposal from a previous step.
            has_pending = tl.load(slot_has_pending_ptr + slot)
            if has_pending != 0:
                pend_seq = tl.load(slot_pending_seq_len_ptr + slot)
                if seq_len > pend_seq:
                    pend_len = tl.load(slot_pending_len_ptr + slot)
                    emitted = seq_len - pend_seq
                    cmp_limit = tl.where(emitted < pend_len, emitted, pend_len)
                    accepted = tl.zeros((), dtype=tl.int32)
                    matching = tl.full((), 1, dtype=tl.int32)
                    while (accepted < cmp_limit) & (matching != 0):
                        actual_tok = tl.load(tok_row_ptr + pend_seq + accepted).to(tl.int32)
                        draft_tok = tl.load(slot_pending_tokens_ptr + pend_tok_base + accepted)
                        if actual_tok == draft_tok:
                            accepted += 1
                        else:
                            matching = tl.zeros((), dtype=tl.int32)

                    step_idx = tl.load(slot_step_count_ptr + slot)
                    if step_idx < MAX_LOG_STEPS_C:
                        log_off = (slot * MAX_LOG_STEPS_C + step_idx) * 3
                        pend_cand = tl.load(slot_pending_cand_idx_ptr + slot)
                        tl.store(slot_step_log_ptr + log_off, pend_len)
                        tl.store(slot_step_log_ptr + log_off + 1, accepted)
                        tl.store(slot_step_log_ptr + log_off + 2, pend_cand)
                        tl.store(slot_step_count_ptr + slot, step_idx + 1)

                    rejected = pend_len - accepted
                    tl.store(
                        slot_counters_ptr + ctr_base + 5,
                        tl.load(slot_counters_ptr + ctr_base + 5) + 1,
                    )
                    tl.store(
                        slot_counters_ptr + ctr_base + 6,
                        tl.load(slot_counters_ptr + ctr_base + 6) + accepted,
                    )
                    tl.store(
                        slot_counters_ptr + ctr_base + 7,
                        tl.load(slot_counters_ptr + ctr_base + 7) + rejected,
                    )
                    tl.store(slot_has_pending_ptr + slot, tl.zeros((), dtype=tl.int32))

            # 2. Skip if we already proposed at this exact sequence length.
            last_offer = tl.load(slot_last_offer_len_ptr + slot)
            if last_offer != seq_len:
                num_cands = tl.load(slot_num_cands_ptr + slot)
                c = tl.zeros((), dtype=tl.int32)
                proposed_found = tl.zeros((), dtype=tl.int32)

                while (c < num_cands) & (proposed_found == 0):
                    c_off = cand_base + c
                    fired = tl.load(cand_fired_ptr + c_off)
                    if fired == 0:
                        p_len = tl.load(cand_prompt_len_ptr + c_off)
                        prompt_start = tl.where(p_len < seq_len, p_len, seq_len)
                        b_len = tl.load(cand_bound_len_ptr + c_off)

                        if (b_len > 0) & ((seq_len - prompt_start) >= b_len):
                            b_off = bound_base + tl.load(cand_bound_off_ptr + c_off)
                            scan_len = tl.load(cand_scan_len_ptr + c_off)
                            last_b = tl.load(cand_last_bound_ptr + c_off)

                            # Incremental boundary search (identical to _find_boundary_abs).
                            if (scan_len <= 0) | (seq_len < scan_len):
                                search_lo = prompt_start
                                last_b = tl.full((), -1, dtype=tl.int32)
                                need_scan = tl.full((), 1, dtype=tl.int32)
                            elif seq_len > scan_len:
                                s_start = scan_len - b_len + 1
                                search_lo = tl.where(s_start > prompt_start, s_start, prompt_start)
                                need_scan = tl.full((), 1, dtype=tl.int32)
                            else:
                                search_lo = prompt_start
                                need_scan = tl.zeros((), dtype=tl.int32)

                            if need_scan != 0:
                                last_target = tl.load(bound_pool_ptr + b_off + b_len - 1)
                                pos = seq_len - b_len
                                found = tl.full((), -1, dtype=tl.int32)
                                while (pos >= search_lo) & (found < 0):
                                    tail_tok = tl.load(tok_row_ptr + pos + b_len - 1).to(tl.int32)
                                    if tail_tok == last_target:
                                        ok = tl.full((), 1, dtype=tl.int32)
                                        k = tl.zeros((), dtype=tl.int32)
                                        while (k < (b_len - 1)) & (ok != 0):
                                            t_val = tl.load(tok_row_ptr + pos + k).to(tl.int32)
                                            b_val = tl.load(bound_pool_ptr + b_off + k)
                                            if t_val != b_val:
                                                ok = tl.zeros((), dtype=tl.int32)
                                            k += 1
                                        if ok != 0:
                                            found = pos
                                    pos -= 1
                                if found >= 0:
                                    last_b = found
                                tl.store(cand_last_bound_ptr + c_off, last_b)
                                tl.store(cand_scan_len_ptr + c_off, seq_len)

                            if last_b >= prompt_start:
                                body_start = last_b + b_len
                                gen_body_len = seq_len - body_start
                                if gen_body_len > inject_window:
                                    tl.store(cand_fired_ptr + c_off, tl.full((), 1, dtype=tl.int32))
                                    tl.store(
                                        slot_counters_ptr + ctr_base + 3,
                                        tl.load(slot_counters_ptr + ctr_base + 3) + 1,
                                    )
                                else:
                                    d_off = draft_base + tl.load(cand_draft_off_ptr + c_off)
                                    d_len = tl.load(cand_draft_len_ptr + c_off)
                                    pfx_limit = tl.where(gen_body_len < d_len, gen_body_len, d_len)
                                    common = tl.zeros((), dtype=tl.int32)
                                    pfx_ok = tl.full((), 1, dtype=tl.int32)
                                    while (common < pfx_limit) & (pfx_ok != 0):
                                        actual_tok = tl.load(tok_row_ptr + body_start + common).to(
                                            tl.int32
                                        )
                                        cand_tok = tl.load(draft_pool_ptr + d_off + common)
                                        if actual_tok == cand_tok:
                                            common += 1
                                        else:
                                            pfx_ok = tl.zeros((), dtype=tl.int32)

                                    if common != gen_body_len:
                                        tl.store(
                                            cand_fired_ptr + c_off,
                                            tl.full((), 1, dtype=tl.int32),
                                        )
                                        tl.store(
                                            slot_counters_ptr + ctr_base + 2,
                                            tl.load(slot_counters_ptr + ctr_base + 2) + 1,
                                        )
                                    else:
                                        rem = d_len - common
                                        if rem <= 0:
                                            tl.store(
                                                cand_fired_ptr + c_off,
                                                tl.full((), 1, dtype=tl.int32),
                                            )
                                        else:
                                            prop_len = tl.where(rem < width, rem, width)
                                            if (common + prop_len) >= d_len:
                                                tl.store(
                                                    cand_fired_ptr + c_off,
                                                    tl.full((), 1, dtype=tl.int32),
                                                )
                                            out_row_ptr = result_ptr + batch_idx * result_stride0
                                            j = tl.zeros((), dtype=tl.int32)
                                            while j < prop_len:
                                                tok = tl.load(draft_pool_ptr + d_off + common + j)
                                                tl.store(
                                                    out_row_ptr + j,
                                                    tok.to(result_ptr.dtype.element_ty),
                                                )
                                                tl.store(
                                                    slot_pending_tokens_ptr + pend_tok_base + j,
                                                    tok,
                                                )
                                                j += 1

                                            tl.store(slot_last_offer_len_ptr + slot, seq_len)
                                            tl.store(
                                                slot_has_pending_ptr + slot,
                                                tl.full((), 1, dtype=tl.int32),
                                            )
                                            tl.store(slot_pending_seq_len_ptr + slot, seq_len)
                                            tl.store(slot_pending_cand_idx_ptr + slot, c)
                                            tl.store(slot_pending_len_ptr + slot, prop_len)

                                            tl.store(
                                                slot_counters_ptr + ctr_base + 0,
                                                tl.load(slot_counters_ptr + ctr_base + 0) + 1,
                                            )
                                            tl.store(
                                                slot_counters_ptr + ctr_base + 1,
                                                tl.load(slot_counters_ptr + ctr_base + 1) + prop_len,
                                            )
                                            if c > 0:
                                                tl.store(
                                                    slot_counters_ptr + ctr_base + 4,
                                                    tl.load(slot_counters_ptr + ctr_base + 4) + 1,
                                                )
                                            proposed_found = tl.full((), 1, dtype=tl.int32)
                    c += 1


class V2GPUOverlayEngine:
    """Manage GPU-resident slot tables and async Triton launches for ``apply_v2``."""

    def __init__(self, device: torch.device, max_slots: int = MAX_SLOTS) -> None:
        self.device = device
        self.max_slots = max_slots
        self._req_to_slot: dict[str, int] = {}
        self._free_slots: list[int] = list(range(max_slots - 1, -1, -1))
        self._slot_dirty: set[int] = set()
        self._slot_num_cands_cpu: dict[int, int] = {}
        self._ring_idx = 0
        self._initial_pending_meta: dict[
            int, tuple[int, str | None, tuple[str, ...], tuple[str, ...]]
        ] = {}

        # Pre-allocated pinned CPU + GPU dispatch ring buffer (zero alloc per step).
        self._dispatch_cpu = torch.zeros(
            (RING_DEPTH, 3, max_slots), dtype=torch.int32, pin_memory=True
        )
        self._dispatch_np = self._dispatch_cpu.numpy()
        self._dispatch_gpu = torch.zeros(
            (RING_DEPTH, 3, max_slots), dtype=torch.int32, device=device
        )

        # Pre-allocated per-slot pinned upload staging buffers (zero-sync async upload).
        self._cand_meta_cpu = torch.zeros(
            (max_slots, 8, MAX_CANDS), dtype=torch.int32, pin_memory=True
        )
        self._cand_meta_np = self._cand_meta_cpu.numpy()
        self._bound_cpu = torch.zeros(
            (max_slots, MAX_BOUND_POOL), dtype=torch.int32, pin_memory=True
        )
        self._bound_np = self._bound_cpu.numpy()
        self._draft_cpu = torch.zeros(
            (max_slots, MAX_DRAFT_POOL), dtype=torch.int32, pin_memory=True
        )
        self._draft_np = self._draft_cpu.numpy()
        self._pend_tok_cpu = torch.zeros(
            (max_slots, MAX_K), dtype=torch.int32, pin_memory=True
        )
        self._pend_tok_np = self._pend_tok_cpu.numpy()

        # Per-slot immutable-per-registration metadata on GPU.
        z = lambda shape: torch.zeros(shape, dtype=torch.int32, device=device)
        self.slot_num_cands = z((max_slots,))
        self.cand_prompt_len = z((max_slots, MAX_CANDS))
        self.cand_bound_off = z((max_slots, MAX_CANDS))
        self.cand_bound_len = z((max_slots, MAX_CANDS))
        self.cand_draft_off = z((max_slots, MAX_CANDS))
        self.cand_draft_len = z((max_slots, MAX_CANDS))
        self.bound_pool = z((max_slots, MAX_BOUND_POOL))
        self.draft_pool = z((max_slots, MAX_DRAFT_POOL))

        # Mutable per-slot GPU state.
        self.cand_fired = z((max_slots, MAX_CANDS))
        self.cand_scan_len = z((max_slots, MAX_CANDS))
        self.cand_last_bound = torch.full(
            (max_slots, MAX_CANDS), -1, dtype=torch.int32, device=device
        )
        self.slot_last_offer_len = torch.full(
            (max_slots,), -1, dtype=torch.int32, device=device
        )
        self.slot_has_pending = z((max_slots,))
        self.slot_pending_seq_len = z((max_slots,))
        self.slot_pending_cand_idx = z((max_slots,))
        self.slot_pending_len = z((max_slots,))
        self.slot_pending_tokens = z((max_slots, MAX_K))

        # Verification log & incremental counters.
        self.slot_step_count = z((max_slots,))
        self.slot_step_log = z((max_slots, MAX_LOG_STEPS, 3))
        self.slot_counters = z((max_slots, NUM_COUNTERS))

    def has_slot(self, request_id: str) -> bool:
        return request_id in self._req_to_slot

    def has_any_slots(self) -> bool:
        return bool(self._req_to_slot)

    def _can_host_bundle(self, state: Any, width: int) -> bool:
        if width > MAX_K:
            return False
        cands = state.candidates
        if not cands or len(cands) > MAX_CANDS:
            return False
        total_bound = sum(len(c.boundary_token_ids) for c in cands)
        total_draft = sum(len(c.token_ids) for c in cands)
        return total_bound <= MAX_BOUND_POOL and total_draft <= MAX_DRAFT_POOL

    def _upload_slot(self, slot: int, state: Any) -> None:
        cands = state.candidates
        num_cands = len(cands)
        meta = self._cand_meta_np[slot]
        meta[:, :num_cands] = 0
        meta[7, :num_cands] = -1  # cand_last_bound

        b_np = self._bound_np[slot]
        d_np = self._draft_np[slot]
        b_cursor = 0
        d_cursor = 0
        for idx, cand in enumerate(cands):
            bl = len(cand.boundary_token_ids)
            dl = len(cand.token_ids)
            meta[0, idx] = int(cand.prompt_token_count)
            meta[1, idx] = b_cursor
            meta[2, idx] = bl
            meta[3, idx] = d_cursor
            meta[4, idx] = dl
            meta[5, idx] = 1 if cand.fired else 0
            b_np[b_cursor : b_cursor + bl] = cand.boundary_token_ids
            d_np[d_cursor : d_cursor + dl] = cand.token_ids
            b_cursor += bl
            d_cursor += dl
            scan = state.boundary_scans.get(
                (cand.prompt_token_count, cand.boundary_token_ids)
            )
            if scan is not None:
                meta[6, idx] = int(scan.scanned_length)
                meta[7, idx] = int(scan.last_boundary_abs)

        meta_cpu = self._cand_meta_cpu[slot]
        self.cand_prompt_len[slot, :num_cands].copy_(meta_cpu[0, :num_cands], non_blocking=True)
        self.cand_bound_off[slot, :num_cands].copy_(meta_cpu[1, :num_cands], non_blocking=True)
        self.cand_bound_len[slot, :num_cands].copy_(meta_cpu[2, :num_cands], non_blocking=True)
        self.cand_draft_off[slot, :num_cands].copy_(meta_cpu[3, :num_cands], non_blocking=True)
        self.cand_draft_len[slot, :num_cands].copy_(meta_cpu[4, :num_cands], non_blocking=True)
        self.cand_fired[slot, :num_cands].copy_(meta_cpu[5, :num_cands], non_blocking=True)
        self.cand_scan_len[slot, :num_cands].copy_(meta_cpu[6, :num_cands], non_blocking=True)
        self.cand_last_bound[slot, :num_cands].copy_(meta_cpu[7, :num_cands], non_blocking=True)
        if b_cursor > 0:
            self.bound_pool[slot, :b_cursor].copy_(
                self._bound_cpu[slot, :b_cursor], non_blocking=True
            )
        if d_cursor > 0:
            self.draft_pool[slot, :d_cursor].copy_(
                self._draft_cpu[slot, :d_cursor], non_blocking=True
            )

        self.slot_num_cands[slot].fill_(num_cands)
        self.slot_last_offer_len[slot].fill_(
            -1
            if state.last_offer_sequence_length is None
            else int(state.last_offer_sequence_length)
        )
        if state.pending is not None:
            pend = state.pending
            plen = min(len(pend.token_ids), MAX_K)
            self._initial_pending_meta[slot] = (
                int(pend.candidate_index),
                pend.candidate_id,
                tuple(pend.candidate_ids),
                tuple(pend.sources),
            )
            self.slot_has_pending[slot].fill_(1)
            self.slot_pending_seq_len[slot].fill_(int(pend.sequence_length))
            self.slot_pending_cand_idx[slot].fill_(-1)
            self.slot_pending_len[slot].fill_(plen)
            self._pend_tok_np[slot, :plen] = pend.token_ids[:plen]
            self.slot_pending_tokens[slot, :plen].copy_(
                self._pend_tok_cpu[slot, :plen], non_blocking=True
            )
        else:
            self._initial_pending_meta.pop(slot, None)
            self.slot_has_pending[slot].fill_(0)

        self.slot_step_count[slot].fill_(0)
        self.slot_counters[slot].zero_()
        self._slot_num_cands_cpu[slot] = num_cands
        self._slot_dirty.discard(slot)

    def sync_request_to_store(
        self,
        request_id: str,
        store: Any,
        *,
        release: bool = False,
    ) -> None:
        """Pull GPU state and step logs back into ``BoundaryDraftStore`` (cold path)."""
        slot = self._req_to_slot.get(request_id)
        if slot is None:
            return
        dirty = slot in self._slot_dirty
        self._slot_dirty.discard(slot)
        initial_pending_meta = (
            self._initial_pending_meta.pop(slot, None)
            if release
            else self._initial_pending_meta.get(slot)
        )
        num_cands = self._slot_num_cands_cpu.get(slot, 0)
        if release:
            self._req_to_slot.pop(request_id, None)
            self._slot_num_cands_cpu.pop(slot, None)
            self._free_slots.append(slot)
        if not dirty:
            return

        # Batch scalar state, counters, pending tokens, and per-candidate arrays into one D2H sync.
        parts = [
            self.slot_step_count[slot : slot + 1],
            self.slot_last_offer_len[slot : slot + 1],
            self.slot_has_pending[slot : slot + 1],
            self.slot_pending_seq_len[slot : slot + 1],
            self.slot_pending_cand_idx[slot : slot + 1],
            self.slot_pending_len[slot : slot + 1],
            self.slot_counters[slot],
            self.slot_pending_tokens[slot],
        ]
        if num_cands > 0:
            parts.extend(
                (
                    self.cand_fired[slot, :num_cands],
                    self.cand_scan_len[slot, :num_cands],
                    self.cand_last_bound[slot, :num_cands],
                )
            )
        packed = torch.cat(parts, dim=0).tolist()
        step_count = int(packed[0])
        last_offer = int(packed[1])
        has_pending = int(packed[2])
        p_seq = int(packed[3])
        p_cand = int(packed[4])
        p_len = int(packed[5])
        cursor = 6
        counters = packed[cursor : cursor + NUM_COUNTERS]
        cursor += NUM_COUNTERS
        pend_all = packed[cursor : cursor + MAX_K]
        cursor += MAX_K
        if num_cands > 0:
            fired = packed[cursor : cursor + num_cands]
            cursor += num_cands
            scan_len = packed[cursor : cursor + num_cands]
            cursor += num_cands
            last_bound = packed[cursor : cursor + num_cands]
        else:
            fired = []
            scan_len = []
            last_bound = []
        pending_tuple = (
            (tuple(pend_all[:p_len]), p_seq, p_cand) if has_pending else None
        )
        steps = (
            self.slot_step_log[slot, :step_count].tolist() if step_count > 0 else []
        )

        # Reset delta accumulators on GPU so repeated status() calls never double-count.
        if not release:
            self.slot_step_count[slot].fill_(0)
            self.slot_counters[slot].zero_()

        store.apply_external_sync(
            request_id,
            fired=fired,
            scan_lengths=scan_len,
            last_boundaries=last_bound,
            last_offer_sequence_length=None if last_offer < 0 else last_offer,
            pending=pending_tuple,
            steps=steps,
            counters=counters,
            initial_pending_meta=initial_pending_meta,
        )

    def sync_all_to_store(self, store: Any, *, release: bool = False) -> None:
        for req_id in list(self._req_to_slot):
            self.sync_request_to_store(req_id, store, release=release)

    def apply(
        self,
        store: Any,
        matched_rows: list[tuple[int, str, int]],
        tokens_buf: torch.Tensor,
        total_len_buf: torch.Tensor,
        result: torch.Tensor,
        width: int,
    ) -> list[tuple[int, str, int]]:
        """Run async GPU overlay for eligible rows; return any fallback rows."""
        if (
            not TRITON_AVAILABLE
            or not result.is_cuda
            or tokens_buf.ndim != 2
            or tokens_buf.stride(1) != 1
            or total_len_buf.ndim != 1
            or total_len_buf.stride(0) != 1
            or result.ndim != 2
            or result.stride(1) != 1
        ):
            return matched_rows

        dispatched: list[tuple[int, int, int]] = []
        fallback: list[tuple[int, str, int]] = []

        for batch_index, request_id, state_idx in matched_rows:
            slot = self._req_to_slot.get(request_id)
            if slot is None:
                state = store.get_request_state(request_id)
                if state is None or not self._can_host_bundle(state, width) or not self._free_slots:
                    fallback.append((batch_index, request_id, state_idx))
                    continue
                slot = self._free_slots.pop()
                self._req_to_slot[request_id] = slot
                self._upload_slot(slot, state)
            dispatched.append((batch_index, state_idx, slot))

        if dispatched:
            n = len(dispatched)
            ring = self._ring_idx
            self._ring_idx = (ring + 1) & (RING_DEPTH - 1)
            np_row = self._dispatch_np[ring]
            for idx, (b_idx, s_idx, slot) in enumerate(dispatched):
                np_row[0, idx] = b_idx
                np_row[1, idx] = s_idx
                np_row[2, idx] = slot
                self._slot_dirty.add(slot)
            gpu_row = self._dispatch_gpu[ring]
            gpu_row[:, :n].copy_(self._dispatch_cpu[ring, :, :n], non_blocking=True)

            _v2_boundary_overlay_kernel[(n,)](
                gpu_row[0],
                gpu_row[1],
                gpu_row[2],
                tokens_buf,
                tokens_buf.stride(0),
                total_len_buf,
                result,
                result.stride(0),
                self.slot_num_cands,
                self.cand_prompt_len,
                self.cand_bound_off,
                self.cand_bound_len,
                self.cand_draft_off,
                self.cand_draft_len,
                self.bound_pool,
                self.draft_pool,
                self.cand_fired,
                self.cand_scan_len,
                self.cand_last_bound,
                self.slot_last_offer_len,
                self.slot_has_pending,
                self.slot_pending_seq_len,
                self.slot_pending_cand_idx,
                self.slot_pending_len,
                self.slot_pending_tokens,
                self.slot_step_count,
                self.slot_step_log,
                self.slot_counters,
                width,
                store.inject_window,
                MAX_CANDS_C=MAX_CANDS,
                MAX_BOUND_POOL_C=MAX_BOUND_POOL,
                MAX_DRAFT_POOL_C=MAX_DRAFT_POOL,
                MAX_K_C=MAX_K,
                MAX_LOG_STEPS_C=MAX_LOG_STEPS,
                NUM_COUNTERS_C=NUM_COUNTERS,
                num_warps=1,
            )

        return fallback
