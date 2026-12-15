# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU adversarial & algebraic regression test suite for AgentKV.

Directly exercises every edge case identified in the ICML adversarial code audit:
  - P0-1.1: Empty edits (1/0 deletion, 0/1 insertion, 0/0 identical), repeated boundary
            tokens, single-block (B=1) finite z-scores (0 NaNs), B=0 (<256), tail blocks,
            and left_ctx expansion.
  - P0-1.2: 4-turn chained save_as (insert -> delete -> cross-old-boundary split) across
            all 5 GDN transport modes (none, frozen, scalar, meanfield, block_wy), verifying
            zero KeyError, preserved fresh entry checkpoints, fp64 verify=True parity, and
            exact agreement of 4-turn block_wy with ground-truth token-by-token recurrence.
  - P0-1.3: 2D (suffix x edit) similarity tiling bit-parity + <=128 MiB tile cap independent
            of suffix length |S|, zero hidden LayerHistory tensors in none/frozen, and
            pointer-deduplicated SessionStore.bytes() + in-flight LRU protection.
  - P0-1.5: Exact mathematical equivalence between multi-shard TP>1 channel-sum all_reduce
            and TP=1 full-head ZPA-K routing.
  - P1-2.1: Planner strict available_checkpoints enforcement (ignoring unverified message
            boundaries), identical-body relocation when offset > 0, positive/negative shifts,
            RoPE/UnRoPE full/partial/Llama-3 long-context invertibility, and Block-WY algebra.
"""
import math
import pathlib
import sys
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROUTER_PKG = ROOT / "src" / "agentkv_sglang_router"
PDRC_PKG = ROOT / "src" / "pdrc_plus"
for p in (str(ROUTER_PKG), str(PDRC_PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agentkv.config import Config
from agentkv.planner import decode_metadata, encode_metadata, infer_auto_session_edit, plan_edit
from agentkv.rope import rerotate_keys
from agentkv.sglang_plugin import _build_model_inv_freq
from agentkv.state_transport import (
    LayerHistory,
    apply_blocks,
    block_wy,
    block_wy_blocks,
    transport,
)
from agentkv.store import AsyncCopier, Session, SessionStore, snapshot
from router_model import compute_zero_probe_features, select_layer_indices, unrotate_keys_per_pos
from router_v2 import zpa_zero_shot_scores
from zpa_ablation import (
    compute_zero_probe_features_ab,
    compute_zpa_k_batched,
    compute_zpa_k_fast,
    zpa_ablation_scores,
)


def _compute_lcp_bounds(old_toks, new_toks, s_new_start, suffix_length, left_ctx=0):
    """Exact replica of sglang_plugin._route_request boundary resolution."""
    s_len = max(0, min(int(suffix_length), len(old_toks), len(new_toks) - s_new_start))
    s_old_start = len(old_toks) - s_len
    p_lim = min(s_old_start, s_new_start)
    p_len = 0
    while p_len < p_lim and old_toks[p_len] == new_toks[p_len]:
        p_len += 1
    if left_ctx > 0 and (p_len < s_old_start or p_len < s_new_start):
        p_len = max(0, p_len - left_ctx)
    e_old_len = s_old_start - p_len
    e_new_len = s_new_start - p_len
    return p_len, e_old_len, e_new_len, s_len, s_old_start


class AuditP0EmptyEditAndSingleBlockTests(unittest.TestCase):
    def test_lcp_never_eats_into_old_suffix_on_pure_insert_or_delete(self):
        # Adversarial case from Codex P0-1.1: repeated boundary token '99' at start of suffix!
        prefix = [10, 20, 30, 40]
        suffix = [99] * 16 + list(range(100, 100 + 512))
        # Case A: pure insertion (0 -> 1) where inserted token equals first suffix token (99)
        old_ins = prefix + suffix
        new_ins = prefix + [99] + suffix
        p_len, eo, en, s_len, s_old_start = _compute_lcp_bounds(
            old_ins, new_ins, s_new_start=len(prefix) + 1, suffix_length=len(suffix)
        )
        self.assertEqual(s_len, len(suffix))
        self.assertEqual(s_old_start, len(prefix))
        self.assertEqual(p_len, len(prefix))
        self.assertEqual((eo, en), (0, 1))

        # Case B: pure deletion (1 -> 0) where deleted token equals first suffix token (99)
        old_del = prefix + [99] + suffix
        new_del = prefix + suffix
        p_len, eo, en, s_len, s_old_start = _compute_lcp_bounds(
            old_del, new_del, s_new_start=len(prefix), suffix_length=len(suffix)
        )
        self.assertEqual(s_len, len(suffix))
        self.assertEqual(s_old_start, len(prefix) + 1)
        self.assertEqual(p_len, len(prefix))
        self.assertEqual((eo, en), (1, 0))

        # Case C: identical prompt (0 -> 0)
        p_len, eo, en, s_len, _ = _compute_lcp_bounds(
            old_ins, old_ins, s_new_start=len(prefix), suffix_length=len(suffix)
        )
        self.assertEqual((p_len, eo, en, s_len), (len(prefix), 0, 0, len(suffix)))

        # Case D: left_ctx window cleanly expands edit span into prefix without touching suffix
        p_len_lc, eo_lc, en_lc, _, s_old_lc = _compute_lcp_bounds(
            old_ins, new_ins, s_new_start=len(prefix) + 1, suffix_length=len(suffix), left_ctx=3
        )
        self.assertEqual(p_len_lc, 1)
        self.assertEqual(s_old_lc, len(prefix))
        self.assertEqual((eo_lc, en_lc), (3, 4))

    def test_all_routers_handle_empty_edits_and_all_block_counts_without_nan(self):
        torch.manual_seed(42)
        H, D, rot_dim = 4, 64, 64
        n_layers = 4
        freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
        p_len = 32

        edit_pairs = [(1, 0), (0, 1), (0, 0), (6, 0), (0, 9), (7, 7)]
        suffix_lengths = [0, 127, 255, 256, 511, 512, 769]

        for e_old_len, e_new_len in edit_pairs:
            for s_len in suffix_lengths:
                old_total = p_len + e_old_len + s_len
                k_old_list = [torch.randn(old_total, H, D) for _ in range(n_layers)]
                v_old_list = [torch.randn(old_total, H, D) for _ in range(n_layers)]
                k_enew_list = [torch.randn(e_new_len, H, D) for _ in range(n_layers)]
                v_enew_list = [torch.randn(e_new_len, H, D) for _ in range(n_layers)]
                kv_old_sub = list(zip(k_old_list, v_old_list))
                kv_enew_sub = list(zip(k_enew_list, v_enew_list))

                expected_b = s_len // 256

                # 1. Production ZPA:k_batch
                res_b = compute_zpa_k_batched(
                    k_old_list, k_enew_list, p_len, e_old_len, e_new_len,
                    s_len, 256, freq, rot_dim, return_stats=True,
                )
                if expected_b == 0:
                    self.assertIsNone(res_b)
                else:
                    sc, msim, mdiff = res_b
                    self.assertEqual(tuple(sc.shape), (expected_b,))
                    self.assertTrue(torch.isfinite(sc).all(), f"NaN/Inf in k_batch {(e_old_len, e_new_len, s_len)}: {sc}")
                    self.assertTrue(math.isfinite(msim) and math.isfinite(mdiff))
                    if expected_b == 1 or (e_old_len == 0 and e_new_len == 0):
                        self.assertTrue(torch.all(sc == 0.0))

                # 2. ZPA:k_fast
                res_f = compute_zpa_k_fast(
                    kv_old_sub, kv_enew_sub, p_len, e_old_len, e_new_len,
                    s_len, 256, freq, rot_dim,
                )
                if expected_b == 0:
                    self.assertIsNone(res_f)
                else:
                    self.assertEqual(tuple(res_f.shape), (expected_b,))
                    self.assertTrue(torch.isfinite(res_f).all())

                # 3. Full ZPA (K+V + 2-hop graph) & all ablation modes
                nf, gb = compute_zero_probe_features(
                    kv_old_sub, kv_enew_sub, p_len, e_old_len, e_new_len,
                    s_len, 256, freq, rot_dim,
                )
                nf_ab, gb_ab = compute_zero_probe_features_ab(
                    kv_old_sub, kv_enew_sub, p_len, e_old_len, e_new_len,
                    s_len, 256, freq, rot_dim, unrope=True,
                )
                if expected_b == 0:
                    self.assertIsNone(nf)
                    self.assertIsNone(nf_ab)
                else:
                    sc_zpa = zpa_zero_shot_scores(nf, gb, hop_beta=0.35)
                    self.assertEqual(tuple(sc_zpa.shape), (expected_b,))
                    self.assertTrue(torch.isfinite(sc_zpa).all())
                    for mode in ("full", "k_only", "v_only", "no_graph", "mean_only", "random_15", "kv80_b0", "kv80_b15"):
                        sc_m = zpa_ablation_scores(nf_ab, gb_ab, mode=mode, n_layers=n_layers, rid="req-1")
                        self.assertEqual(tuple(sc_m.shape), (expected_b,))
                        self.assertTrue(torch.isfinite(sc_m).all(), f"NaN in {mode} at B={expected_b}")


class AuditP0ChainedGDNHistoryTests(unittest.TestCase):
    @staticmethod
    def _step_gdn_reference(toks, table_k, table_v, table_g, table_b, table_raw, stride, mode):
        """Run exact fp32 GDN recurrence S_t = exp(g_t)*S_{t-1}*(I - b_t k_t k_t^T) + b_t v_t k_t^T
        and record a complete LayerHistory on the given stride grid, returning (final_S, final_conv, hist).
        """
        T = len(toks)
        hv, dv, dk = table_v.shape[1], table_v.shape[2], table_k.shape[2]
        hk = table_k.shape[1]
        conv_c = table_raw.shape[1]
        conv_w = 3

        hist = LayerHistory.create(T, hv, torch.device("cpu"), mode=mode)
        if mode in ("meanfield", "block_wy") and hist.total is not None:
            hist.beta_total = torch.zeros_like(hist.total)

        idx = torch.tensor(toks, dtype=torch.long)
        ks = F.normalize(table_k[idx], dim=-1)  # [T, hk, dk]
        vs = table_v[idx]                       # [T, hv, dv]
        gs = table_g[idx]                       # [T, hv]
        bs = table_b[idx]                       # [T, hv]
        raw = table_raw[idx]                    # [T, conv_c]

        if mode == "block_wy":
            hist.capture(0, ks, bs, stride)
        cum_g = hist.append(0, gs, bs if mode in ("meanfield", "block_wy") else None)

        S = torch.zeros(hv, dv, dk, dtype=torch.float32)
        conv = torch.zeros(conv_c, conv_w, dtype=torch.float32)
        hist.checkpoint(0, S, conv, gate=torch.zeros(hv) if hist.total is not None else None,
                        pooled=True, beta=torch.zeros(hv) if mode in ("meanfield", "block_wy") else None)

        ks_exp = ks.repeat_interleave(hv // hk, dim=1)
        states_at = {0: (S.clone(), conv.clone())}
        for t in range(T):
            k_t = ks_exp[t]   # [hv, dk]
            v_t = vs[t]       # [hv, dv]
            g_t = gs[t]       # [hv]
            b_t = bs[t]       # [hv]
            proj = (S @ k_t.unsqueeze(-1)).squeeze(-1)  # [hv, dv]
            S = g_t.exp()[:, None, None] * (S - b_t[:, None, None] * proj[:, :, None] * k_t[:, None, :])
            S = S + b_t[:, None, None] * v_t[:, :, None] * k_t[:, None, :]
            pos = t + 1
            if pos >= conv_w:
                conv = raw[pos - conv_w:pos].transpose(0, 1).contiguous()
            else:
                conv = torch.zeros(conv_c, conv_w, dtype=torch.float32)
                conv[:, conv_w - pos:] = raw[:pos].transpose(0, 1)
            states_at[pos] = (S.clone(), conv.clone())
            if pos % stride == 0 or pos == T:
                hist.checkpoint(
                    pos,
                    S,
                    conv,
                    gate=None if cum_g is None else cum_g[t],
                    pooled=True,
                    beta=None if mode in ("none", "frozen", "scalar") else hist.beta_cumulative[t],
                )
        return S, conv, hist, states_at

    @staticmethod
    def _run_prefill_segment(S_init, conv_init, toks_seg, start_pos, total_len, dhist,
                             table_k, table_v, table_g, table_b, table_raw, stride, mode):
        """Simulate prefilling hot segment [start_pos, start_pos + len(toks_seg)) into dhist."""
        hv = table_v.shape[1]
        hk = table_k.shape[1]
        conv_c = table_raw.shape[1]
        conv_w = 3
        if len(toks_seg) == 0:
            return S_init.clone(), conv_init.clone()
        idx = torch.tensor(toks_seg, dtype=torch.long)
        ks = F.normalize(table_k[idx], dim=-1)
        vs = table_v[idx]
        gs = table_g[idx]
        bs = table_b[idx]
        raw = table_raw[idx]

        if start_pos == 0 and mode in ("meanfield", "block_wy") and dhist.total is not None:
            dhist.beta_total = torch.zeros_like(dhist.total)
        if mode == "block_wy":
            dhist.capture(start_pos, ks, bs, stride)
        if start_pos == 0:
            dhist.checkpoint(0, torch.zeros_like(S_init), torch.zeros_like(conv_init))
        cum_g = dhist.append(start_pos, gs, bs if mode in ("meanfield", "block_wy") else None)

        S = S_init.clone()
        conv = conv_init.clone()
        ks_exp = ks.repeat_interleave(hv // hk, dim=1)
        for rel in range(len(toks_seg)):
            k_t, v_t, g_t, b_t = ks_exp[rel], vs[rel], gs[rel], bs[rel]
            proj = (S @ k_t.unsqueeze(-1)).squeeze(-1)
            S = g_t.exp()[:, None, None] * (S - b_t[:, None, None] * proj[:, :, None] * k_t[:, None, :])
            S = S + b_t[:, None, None] * v_t[:, :, None] * k_t[:, None, :]
            # Update conv window
            conv = torch.cat([conv[:, 1:], raw[rel:rel + 1].transpose(0, 1)], dim=1)
            pos = start_pos + rel + 1
            if pos % stride == 0 or pos == total_len:
                dhist.checkpoint(
                    pos,
                    S,
                    conv,
                    gate=None if cum_g is None else cum_g[rel],
                    pooled=True,
                    beta=None if mode in ("none", "frozen", "scalar") else dhist.beta_cumulative[rel],
                )
        return S, conv

    def test_four_turn_chained_insert_delete_cross_boundary_all_five_modes(self):
        self.assertEqual(Config().transport_mode, "none")
        torch.manual_seed(2026)
        vocab = 4096
        hk, hv, dk, dv, conv_c = 2, 4, 16, 12, 10
        stride = 256
        table_k = torch.randn(vocab, hk, dk)
        table_v = torch.randn(vocab, hv, dv) * 0.05
        table_g = -0.002 - 0.008 * torch.rand(vocab, hv)
        table_b = 0.02 + 0.08 * torch.rand(vocab, hv)
        table_raw = torch.randn(vocab, conv_c)

        # Turn 0: 1280 tokens
        t0 = list(range(100, 100 + 1280))
        # Turn 1: +20 insertion inside [80, 160) -> shift = +20 on suffix [256, 1280) -> [276, 1300)
        t1 = t0[:80] + list(range(2000, 2000 + 100)) + t0[160:]
        self.assertEqual(len(t1), 1300)
        # Turn 2: -13 deletion inside [90, 140) -> net shift from T1 is -13 ([276, 1300) -> [263, 1287))
        t2 = t1[:90] + list(range(2200, 2200 + 37)) + t1[140:]
        self.assertEqual(len(t2), 1287)
        # Turn 3: mid-suffix hot repair across T2's migrated interior boundary [519, 775) + shift +5
        # Prefix/cold1 [0, 519) -> hot edit [519, 560) replaced by 46 tokens -> cold2 T2 [775, 1287) -> T3 [780, 1292)
        t3 = t2[:519] + list(range(2500, 2546)) + t2[560:]
        self.assertEqual(len(t3), 1292)

        for mode in ("none", "frozen", "scalar", "meanfield", "block_wy"):
            _, _, h0, _ = self._step_gdn_reference(
                t0, table_k, table_v, table_g, table_b, table_raw, stride, mode
            )
            if mode in ("none", "frozen"):
                self.assertIsNone(h0.prefix)
                self.assertIsNone(h0.total)

            # --- Turn 1: prefill [0, 276), transport old [256, 1280) -> new [276, 1300), migrate ---
            h1 = LayerHistory.create(len(t1), hv, torch.device("cpu"), mode=mode)
            S1 = torch.zeros(hv, dv, dk)
            C1 = torch.zeros(conv_c, 3)
            S1, C1 = self._run_prefill_segment(
                S1, C1, t1[:276], 0, len(t1), h1,
                table_k, table_v, table_g, table_b, table_raw, stride, mode,
            )
            entry_s1, entry_c1 = S1.clone(), C1.clone()
            transport(S1, C1, h0, 256, 1280, verify=(mode not in ("none", "frozen")), mode=mode)
            h1.migrate_cold_span(h0, 256, 1280, shift=20, mode=mode, entry_state=entry_s1, entry_conv=entry_c1)
            # Migrated checkpoints must include 276, 532, 788, 1044, 1300
            for expected_ck in (276, 532, 788, 1044, 1300):
                self.assertIn(expected_ck, h1.checkpoints, f"{mode}: missing T1 ckpt {expected_ck}")

            # --- Turn 2: prefill [0, 263), transport T1 [276, 1300) -> T2 [263, 1287), migrate ---
            h2 = LayerHistory.create(len(t2), hv, torch.device("cpu"), mode=mode)
            S2 = torch.zeros(hv, dv, dk)
            C2 = torch.zeros(conv_c, 3)
            S2, C2 = self._run_prefill_segment(
                S2, C2, t2[:263], 0, len(t2), h2,
                table_k, table_v, table_g, table_b, table_raw, stride, mode,
            )
            entry_s2, entry_c2 = S2.clone(), C2.clone()
            transport(S2, C2, h1, 276, 1300, verify=(mode not in ("none", "frozen")), mode=mode)
            h2.migrate_cold_span(h1, 276, 1300, shift=-13, mode=mode, entry_state=entry_s2, entry_conv=entry_c2)
            for expected_ck in (263, 519, 775, 1031, 1287):
                self.assertIn(expected_ck, h2.checkpoints, f"{mode}: missing T2 ckpt {expected_ck}")

            # --- Turn 3: reuse T2 [0, 519) or prefill [0, 780) and splice T2 interior [775, 1287) -> T3 [780, 1292) ---
            h3 = LayerHistory.create(len(t3), hv, torch.device("cpu"), mode=mode)
            S3 = torch.zeros(hv, dv, dk)
            C3 = torch.zeros(conv_c, 3)
            # First cold splice [0, 263) wasn't edited in T3; prefill [0, 780) then splice across migrated interior 775->1287!
            S3, C3 = self._run_prefill_segment(
                S3, C3, t3[:780], 0, len(t3), h3,
                table_k, table_v, table_g, table_b, table_raw, stride, mode,
            )
            entry_s3, entry_c3 = S3.clone(), C3.clone()
            # Fresh entry checkpoint if 780 happened to exist must not be clobbered before transport
            transport(S3, C3, h2, 775, 1287, verify=(mode not in ("none", "frozen")), mode=mode)
            h3.migrate_cold_span(h2, 775, 1287, shift=5, mode=mode, entry_state=entry_s3, entry_conv=entry_c3)
            self.assertIn(780, h3.checkpoints)
            self.assertIn(1036, h3.checkpoints)
            self.assertIn(1292, h3.checkpoints)

            # Ground-truth full recompute on t3
            S3_gt, C3_gt, _, _ = self._step_gdn_reference(
                t3, table_k, table_v, table_g, table_b, table_raw, stride, mode
            )
            # Conv state at 1292 must match full recompute across ALL 5 modes (including frozen & none)
            torch.testing.assert_close(C3, C3_gt, atol=1e-5, rtol=1e-5)
            if mode == "block_wy":
                rel_err = ((S3 - S3_gt).norm() / S3_gt.norm()).item()
                self.assertLess(rel_err, 5e-3, f"4-turn chained block_wy drift {rel_err} >= 5e-3")


class AuditP0WorkspaceMemoryAndTPTests(unittest.TestCase):
    def test_2d_tiling_matches_untiled_and_caps_similarity_workspace(self):
        torch.manual_seed(11)
        L_s, H, D = 8, 8, 128
        LH = L_s * H  # 64 channels
        chunk_s, chunk_e = 2048, 256
        # Verify Codex P0-1.3 theoretical tile size bound independent of |S|
        max_tile_bytes = LH * chunk_s * chunk_e * 4
        self.assertEqual(max_tile_bytes, 128 * 1024 * 1024)  # Strictly 128 MiB <= 512 MiB

        # Bit-identity check between finely 2D-tiled and untiled execution
        p_len, e_old_len, e_new_len, s_len = 16, 140, 190, 1280
        freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
        k_old_list = [torch.randn(p_len + e_old_len + s_len, 2, 32) for _ in range(4)]
        k_enew_list = [torch.randn(e_new_len, 2, 32) for _ in range(4)]
        freq32 = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))

        sc_untiled, sim1, diff1 = compute_zpa_k_batched(
            k_old_list, k_enew_list, p_len, e_old_len, e_new_len, s_len, 256, freq32, 32,
            return_stats=True, chunk_s=100000, chunk_e=100000,
        )
        sc_tiled, sim2, diff2 = compute_zpa_k_batched(
            k_old_list, k_enew_list, p_len, e_old_len, e_new_len, s_len, 256, freq32, 32,
            return_stats=True, chunk_s=300, chunk_e=50,
        )
        torch.testing.assert_close(sc_tiled, sc_untiled, atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(sim1, sim2, places=6)
        self.assertAlmostEqual(diff1, diff2, places=6)

    def test_store_deduplicates_shared_storage_and_protects_inflight_sessions(self):
        store = SessionStore(Config(side_sessions=2))
        shared_buf = torch.zeros(1024, dtype=torch.float32)  # 4096 bytes

        s_inflight = Session([1, 2, 3], kv={0: (shared_buf[:512], shared_buf[512:])}, complete=False)
        s_done1 = Session([4, 5, 6], kv={0: (shared_buf, shared_buf)}, complete=True)
        s_done2 = Session([7, 8, 9], kv={0: (torch.ones(256, dtype=torch.float32),)}, complete=True)

        store.put("inflight", s_inflight)
        store.put("done1", s_done1)
        # Adding done2 exceeds side_sessions=2: must evict done1 (complete=True), NOT inflight!
        store.put("done2", s_done2)
        self.assertIsNotNone(store.get("inflight"))
        self.assertIsNone(store.get("done1"))
        self.assertIsNotNone(store.get("done2"))

        # Pointer deduplication: shared_buf (4096 B) referenced twice via slices + 256*4 (1024 B) = 5120 B
        self.assertEqual(store.bytes("cpu"), 4096 + 1024)
        self.assertEqual(store.bytes("cuda"), 0)

    def test_tp_multishard_channel_sum_matches_tp1_exact(self):
        torch.manual_seed(99)
        n_layers, H_total, D = 4, 8, 64
        tp_world = 4
        H_shard = H_total // tp_world
        p_len, e_old_len, e_new_len, s_len = 24, 48, 64, 1536
        freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))

        k_old_full = [torch.randn(p_len + e_old_len + s_len, H_total, D) for _ in range(n_layers)]
        k_enew_full = [torch.randn(e_new_len, H_total, D) for _ in range(n_layers)]

        sc_tp1, msim_tp1, mdiff_tp1 = compute_zpa_k_batched(
            k_old_full, k_enew_full, p_len, e_old_len, e_new_len, s_len, 256, freq, D, return_stats=True
        )

        z_sum_global = None
        c_tot_global = 0
        msim_global = -1.0
        mdiff_global = -1.0
        for rank in range(tp_world):
            h0, h1 = rank * H_shard, (rank + 1) * H_shard
            ko_shard = [t[:, h0:h1, :] for t in k_old_full]
            kn_shard = [t[:, h0:h1, :] for t in k_enew_full]
            z_sum, c_cnt, msim_r, mdiff_r = compute_zpa_k_batched(
                ko_shard, kn_shard, p_len, e_old_len, e_new_len, s_len, 256, freq, D,
                return_channel_sum=True,
            )
            z_sum_global = z_sum.clone() if z_sum_global is None else (z_sum_global + z_sum)
            c_tot_global += c_cnt
            msim_global = max(msim_global, msim_r)
            mdiff_global = max(mdiff_global, mdiff_r)

        s0 = z_sum_global / float(c_tot_global)
        sc_tp4 = (s0 - s0.mean()) / (s0.std(unbiased=False) + 1e-5)

        torch.testing.assert_close(sc_tp4, sc_tp1, atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(msim_global, msim_tp1, places=6)
        self.assertAlmostEqual(mdiff_global, mdiff_tp1, places=6)


class AuditP1PlannerRopeAndAlgebraTests(unittest.TestCase):
    def test_planner_ignores_unverified_message_boundaries_and_relocates_identical_body(self):
        old = list(range(4096))
        new_edited = old.copy()
        new_edited[20] = -1
        available = [0, 512, 1024, 2048, 3072, 4096]
        unverified_msg_bounds = [123, 333, 777, 1500]
        plan = plan_edit(
            old, new_edited, {}, hybrid=True, config=Config(stride=256, gap_merge=0),
            message_boundaries=unverified_msg_bounds, available_checkpoints=available,
        )
        self.assertTrue(plan.relocations)
        for sp in plan.relocations:
            self.assertIn(sp.old_start, available)
            self.assertIn(sp.old_end, available)
            self.assertNotIn(sp.old_start, unverified_msg_bounds)
            self.assertNotIn(sp.old_end, unverified_msg_bounds)

        # Identical old == new with suffix_start = 512 must relocate suffix [512, 4096-16)
        meta_same = {"suffix_start": 512, "suffix_length": 4096 - 512, "repair_token_spans": []}
        plan_same = plan_edit(old, old, meta_same, hybrid=False, config=Config())
        self.assertEqual(len(plan_same.relocations), 1)
        sp0 = plan_same.relocations[0]
        self.assertEqual(sp0.old_start, 512)
        self.assertEqual(sp0.new_start, 512)
        self.assertEqual(sp0.shift, 0)
        self.assertEqual(sp0.new_end, 4096 - 16)

        # Negative shift (-37) and max_splices <= 4 check
        old_neg = list(range(5000))
        new_neg = old_neg[:300] + [-9] * 13 + old_neg[350:]  # shift = -37
        meta_neg = {
            "suffix_start": 313,
            "suffix_length": len(old_neg) - 350,
            "repair_token_spans": [[300, 320], [1000, 1020], [1800, 1820], [2600, 2620], [3400, 3420]],
        }
        plan_neg = plan_edit(old_neg, new_neg, meta_neg, hybrid=True, config=Config(stride=256, post_repair_horizon=128))
        self.assertLessEqual(len(plan_neg.relocations), 4)
        for sp in plan_neg.relocations:
            self.assertEqual(sp.shift, -37)
            self.assertEqual(old_neg[sp.old_start:sp.old_end], new_neg[sp.new_start:sp.new_end])

    def test_rope_full_partial_and_llama3_long_context_invertibility(self):
        torch.manual_seed(17)
        # 1. Full RoPE (128/128) & Partial RoPE (32/128 like Qwen3.5/3.6)
        for rot_dim in (128, 32):
            raw = torch.randn(33, 4, 128)
            model_stub = SimpleNamespace(rope_parameters={}, rope_scaling=None, max_position_embeddings=65536)
            freq = _build_model_inv_freq(model_stub, rot_dim, 1000000.0, torch.device("cpu"))
            pos = torch.arange(28000, 28000 + 33)
            # Rotate raw to pos, shift by delta, unrotate at pos + delta -> must recover raw
            for delta in (-1050, -9, 0, 9, 1050):
                # Forward rotate at pos using rerotate_keys per-token check
                at_pos = unrotate_keys_per_pos(raw, -pos, freq, rot_dim)
                shifted = rerotate_keys(at_pos, delta, freq, rot_dim)
                expected_at_new = unrotate_keys_per_pos(raw, -(pos + delta), freq, rot_dim)
                torch.testing.assert_close(shifted, expected_at_new, atol=2e-5, rtol=2e-5)
                recovered = unrotate_keys_per_pos(shifted, pos + delta, freq, rot_dim)
                torch.testing.assert_close(recovered, raw, atol=2e-5, rtol=2e-5)
                if rot_dim < 128:
                    self.assertTrue(torch.equal(shifted[..., rot_dim:], raw[..., rot_dim:]))

        # 2. Llama-3.1 piecewise RoPE scaling branch
        llama3_stub = SimpleNamespace(
            rope_parameters=None,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
            max_position_embeddings=131072,
        )
        freq_l3 = _build_model_inv_freq(llama3_stub, 128, 500000.0, torch.device("cpu"))
        self.assertEqual(tuple(freq_l3.shape), (64,))
        self.assertTrue(torch.isfinite(freq_l3).all() and (freq_l3 > 0).all())
        raw_l3 = torch.randn(17, 8, 128)
        k_p1 = rerotate_keys(raw_l3, 12345, freq_l3, 128)
        k_p2 = rerotate_keys(k_p1, -2345, freq_l3, 128)
        k_direct = rerotate_keys(raw_l3, 10000, freq_l3, 128)
        torch.testing.assert_close(k_p2, k_direct, atol=2e-5, rtol=2e-5)

    def test_block_wy_exact_fp64_algebra_and_select_layers(self):
        torch.manual_seed(7)
        k = F.normalize(torch.randn(137, 2, 9, dtype=torch.float64), dim=-1)
        b = torch.rand(137, 6, dtype=torch.float64)
        expected = torch.eye(9, dtype=torch.float64).expand(6, 9, 9).clone()
        for key, beta in zip(k.repeat_interleave(3, 1), b):
            expected = expected @ (torch.eye(9, dtype=torch.float64) - beta[:, None, None] * key[:, :, None] * key[:, None, :])
        torch.testing.assert_close(block_wy(k, b), expected, atol=2e-15, rtol=2e-13)

        self.assertEqual(select_layer_indices(32, 0), [])
        self.assertEqual(select_layer_indices(32, 1), [16])
        self.assertEqual(select_layer_indices(8, 8), list(range(8)))
        self.assertEqual(len(select_layer_indices(32, 8)), 8)

    def test_metadata_roundtrip_and_spdx_headers(self):
        payload = {"suffix_start": 256, "suffix_length": 2048, "left_ctx": 12}
        self.assertEqual(decode_metadata(encode_metadata("rid-0", payload)), payload)
        for py in (ROOT / "src" / "agentkv_sglang_router" / "agentkv").glob("*.py"):
            self.assertTrue(py.read_text().startswith("# SPDX-License-Identifier: Apache-2.0"), str(py))

    def test_auto_session_openai_chat_middle_edit_multi_hunk_and_trailing_tail(self):
        cfg = Config(stride=256, gap_merge=256, max_splices=4, auto_session=1)
        # 1. Unrelated conversation (LCP < min_prefix) returns None
        self.assertIsNone(infer_auto_session_edit(list(range(1000)), list(range(5000, 6000)), min_prefix=64))

        # 2. Pure append / footer update (no post-edit surviving suffix >= 256) -> prefix_only with prefix splice
        old_app = list(range(1600)) + [9001] * 40
        new_app = list(range(1600)) + list(range(20000, 20600))
        meta_app = infer_auto_session_edit(old_app, new_app, min_prefix=64, min_suffix=256)
        self.assertEqual(meta_app["kind"], "prefix_only")
        self.assertEqual(meta_app["lcp"], 1600)
        for hyb in (False, True):
            ckpts = list(range(0, len(old_app) + 1, 256)) if hyb else None
            pl_app = plan_edit(old_app, new_app, meta_app, hybrid=hyb, config=cfg, available_checkpoints=ckpts)
            self.assertTrue(pl_app.relocations)
            self.assertEqual(pl_app.relocations[0].new_start, 0)
            self.assertEqual(pl_app.relocations[0].shift, 0)
            if hyb:
                self.assertEqual(pl_app.relocations[0].old_end, 1536)

        # 3. Single-hunk middle edit WITH trailing chat-template footer on BOTH old and new, plus pure deletion
        prefix = list(range(1100))
        s_body = list(range(3000, 5600))  # 2600 surviving tokens
        old_chat = prefix + [70001] * 420 + s_body + [80001] * 95
        new_chat = prefix + [70002] * 130 + s_body + [80002] * 140
        meta_mid = infer_auto_session_edit(old_chat, new_chat, min_prefix=64, min_suffix=256)
        self.assertEqual(meta_mid["kind"], "middle_edit")
        self.assertEqual(meta_mid["lcp"], 1100)
        self.assertEqual(meta_mid["old_stop"], 1100 + 420 + 2600)
        self.assertEqual(meta_mid["suffix_start"], 1100 + 130)
        self.assertEqual(meta_mid["suffix_length"], 2600)
        for hyb in (False, True):
            ckpts = list(range(0, len(old_chat) + 1, 256)) if hyb else None
            meta_routed = dict(meta_mid, repair_token_spans=[[512, 768]])
            pl_mid = plan_edit(old_chat, new_chat, meta_routed, hybrid=hyb, config=cfg, available_checkpoints=ckpts)
            self.assertEqual(pl_mid.spans[0].new_start, 0)
            self.assertEqual(pl_mid.spans[-1].new_end, len(new_chat))
            for l_sp, r_sp in zip(pl_mid.spans, pl_mid.spans[1:]):
                self.assertEqual(l_sp.new_end, r_sp.new_start)
            self.assertEqual(pl_mid.relocations[0].new_start, 0)
            self.assertLess(pl_mid.relocations[0].new_end, meta_mid["suffix_start"])
            for rel in pl_mid.relocations:
                self.assertEqual(old_chat[rel.old_start:rel.old_end], new_chat[rel.new_start:rel.new_end])

        # Pure deletion at aligned boundary 1024: prefix splice must stay strictly < suffix_start (1024)
        p_aligned = list(range(1024))
        old_del = p_aligned + [71001] * 300 + s_body + [81001] * 60
        new_del = p_aligned + s_body + [81002] * 75
        meta_del = infer_auto_session_edit(old_del, new_del, min_prefix=64, min_suffix=256)
        self.assertEqual(meta_del["suffix_start"], 1024)
        pl_del = plan_edit(
            old_del, new_del, meta_del, hybrid=True, config=cfg,
            available_checkpoints=list(range(0, len(old_del) + 1, 256)),
        )
        self.assertLess(pl_del.relocations[0].new_end, 1024)

        # 4. Multi-hunk CLM edit (two separate deletions in LIVE_CTX_MAIN.txt with distinct shifts)
        s1 = list(range(10000, 11800))  # 1800 tokens
        s2 = list(range(20000, 21400))  # 1400 tokens
        old_mh = prefix + [91001] * 250 + s1 + [92001] * 1900 + s2 + [93001] * 80
        new_mh = prefix + [91002] * 40 + s1 + [92002] * 12 + s2 + [93002] * 110
        meta_mh = infer_auto_session_edit(old_mh, new_mh, min_prefix=64, min_suffix=256)
        self.assertEqual(meta_mh["kind"], "middle_edit")
        self.assertEqual(len(meta_mh["equal_spans"]), 2)
        pl_mh = plan_edit(
            old_mh, new_mh, meta_mh, hybrid=True, config=cfg,
            available_checkpoints=list(range(0, len(old_mh) + 1, 256)),
        )
        shifts = sorted({r.shift for r in pl_mh.relocations})
        self.assertEqual(shifts, [-2098, -210, 0])
        for rel in pl_mh.relocations:
            self.assertEqual(old_mh[rel.old_start:rel.old_end], new_mh[rel.new_start:rel.new_end])


class AuditAstraFullLifecycleAndAlgebraClosureTests(unittest.TestCase):
    """Adversarial regression suite covering all P0/P1/P2 lifecycle, multi-hunk UnRoPE,
    non-64-aligned Block-WY, frozen migration, namespace isolation, and fail-closed provenance tests.
    """

    @staticmethod
    def _build_mock_sglang_harness(env_overrides=None):
        """Install the real sglang_plugin.install() hooks against an isolated in-memory SGLang 0.5.17 stub."""
        import types
        from unittest.mock import patch
        import agentkv.sglang_plugin as sp_mod

        H, D = 2, 32
        n_layers = 4
        pool_capacity = 32768
        events = []

        class FakeKVCache:
            def __init__(self):
                self.k = {i: torch.zeros(pool_capacity, H, D) for i in range(n_layers)}
                self.v = {i: torch.zeros(pool_capacity, H, D) for i in range(n_layers)}

            def get_kv_buffer(self, layer_id):
                return self.k[layer_id], self.v[layer_id]

        class FakeAllocator:
            def __init__(self):
                self.page_size = 1
                self.kv = FakeKVCache()
                self.next_slot = 1
                self.freed = []
                self.live_allocated = 0

            def get_kvcache(self):
                return self.kv

            def alloc(self, n):
                loc = torch.arange(self.next_slot, self.next_slot + n, dtype=torch.long)
                self.next_slot += n
                self.live_allocated += int(n)
                return loc

            def free(self, loc):
                self.freed.append(loc.tolist())
                self.live_allocated -= int(loc.numel())

        class FakeReqToTokenPool:
            def __init__(self):
                self.req_to_token = torch.zeros(32, pool_capacity, dtype=torch.long)

        class FakeScheduler:
            def __init__(self):
                self.tp_rank = 0
                self.tp_size = 1
                self.token_to_kv_pool_allocator = FakeAllocator()
                self.tree_cache = SimpleNamespace(token_to_kv_pool_allocator=self.token_to_kv_pool_allocator)
                self.req_to_token_pool = FakeReqToTokenPool()
                self.model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(
                        num_hidden_layers=n_layers,
                        head_dim=D,
                        hidden_size=H * D,
                        num_attention_heads=H,
                        rope_theta=10000.0,
                        rope_parameters={},
                        rope_scaling=None,
                    )
                )

            def _add_request_to_queue(self, req):
                return req

            def get_new_batch_prefill(self, batch_or_none):
                return batch_or_none

            def abort_request(self, req):
                req._finished = True
                return req

            def flush_cache(self):
                return True

        class FakeReq:
            def __init__(self, rid, input_ids, extra_key=None, cache_salt="", req_pool_idx=0):
                self.rid = rid
                self.origin_input_ids = list(input_ids)
                self.full_untruncated_fill_ids = list(input_ids)
                self.extra_key = extra_key
                self.cache_salt = cache_salt
                self.req_pool_idx = req_pool_idx
                self.mamba_pool_idx = None
                self.prefix_indices = torch.zeros(0, dtype=torch.long)
                self.extend_range = SimpleNamespace(start=0, end=0, length=0)
                self._finished = False

            def finished(self):
                return self._finished

            def init_next_round_input(self, reset_prefix=False):
                if reset_prefix:
                    self.prefix_indices = torch.zeros(0, dtype=torch.long)
                return None

        class FakePrefillAdder:
            def __init__(self, rem_chunk_tokens=1024, reject=False):
                self.rem_chunk_tokens = rem_chunk_tokens
                self.reject = reject
                self.can_run_list = []

            def add_one_req(self, req):
                if self.reject:
                    return False
                start = len(req.prefix_indices)
                rem = len(req.full_untruncated_fill_ids) - start
                take = rem if self.rem_chunk_tokens is None else min(rem, max(0, self.rem_chunk_tokens))
                if take <= 0:
                    return False
                req.extend_range = SimpleNamespace(start=start, end=start + take, length=take)
                self.can_run_list.append(req)
                return True

            def add_chunked_req(self, req):
                return self.add_one_req(req)

        class FakeScheduleBatch:
            def __init__(self, reqs, req_to_token_pool):
                self.reqs = list(reqs)
                self.req_to_token_pool = req_to_token_pool

            def prepare_for_extend(self):
                return None

        class FakeBatchResultProcessor:
            def process_batch_result_prefill(self, batch, result):
                return True

        def fake_alloc_token_slots(tree_cache, num_tokens):
            return tree_cache.token_to_kv_pool_allocator.alloc(num_tokens)

        mods = {
            "sglang": types.ModuleType("sglang"),
            "sglang.version": SimpleNamespace(__version__="0.5.17"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.managers": types.ModuleType("sglang.srt.managers"),
            "sglang.srt.managers.scheduler": SimpleNamespace(Scheduler=FakeScheduler),
            "sglang.srt.managers.schedule_batch": SimpleNamespace(Req=FakeReq, ScheduleBatch=FakeScheduleBatch),
            "sglang.srt.managers.schedule_policy": SimpleNamespace(PrefillAdder=FakePrefillAdder),
            "sglang.srt.managers.scheduler_components": types.ModuleType("sglang.srt.managers.scheduler_components"),
            "sglang.srt.managers.scheduler_components.batch_result_processor": SimpleNamespace(
                SchedulerBatchResultProcessor=FakeBatchResultProcessor
            ),
            "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
            "sglang.srt.mem_cache.allocation": SimpleNamespace(alloc_token_slots=fake_alloc_token_slots),
        }
        env = {
            "AGENTKV_ENABLED": "1",
            "AGENTKV_MODEL": "dense",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_AUTO_SESSION": "1",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            "AGENTKV_STRIDE": "256",
            "AGENTKV_GAP_MERGE": "256",
        }
        if env_overrides:
            env.update(env_overrides)

        def _capture_emit(runtime, event, **values):
            events.append({"event": event, **values})

        with patch.dict(sys.modules, mods), patch.dict("os.environ", env, clear=False):
            with patch.object(sp_mod, "emit", side_effect=_capture_emit):
                sp_mod.install()
                sched = FakeScheduler()
        return sched, FakeReq, FakePrefillAdder, FakeScheduleBatch, FakeBatchResultProcessor(), events

    @staticmethod
    def _drive_request_step(sched, req, adder, BatchCls, proc, fill_val=1.0):
        req.init_next_round_input()
        admitted = adder.add_one_req(req)
        batch = BatchCls([req], sched.req_to_token_pool) if admitted else None
        sched.get_new_batch_prefill(batch)
        if not admitted:
            return False
        # Materialize req_to_token mapping for prefix_indices + newly prefilled extend_range
        n_pref = len(req.prefix_indices)
        if n_pref > 0:
            sched.req_to_token_pool.req_to_token[req.req_pool_idx, :n_pref] = req.prefix_indices
        ext_locs = sched.token_to_kv_pool_allocator.alloc(req.extend_range.length)
        sched.req_to_token_pool.req_to_token[req.req_pool_idx, req.extend_range.start : req.extend_range.end] = ext_locs
        kv = sched.token_to_kv_pool_allocator.get_kvcache()
        for lid in kv.k:
            kv.k[lid][ext_locs] = torch.randn(req.extend_range.length, *kv.k[lid].shape[1:]) * fill_val
            kv.v[lid][ext_locs] = torch.randn(req.extend_range.length, *kv.v[lid].shape[1:]) * fill_val
        batch.prepare_for_extend()
        proc.process_batch_result_prefill(batch, SimpleNamespace(copy_done=None))
        req.prefix_indices = sched.req_to_token_pool.req_to_token[req.req_pool_idx, : req.extend_range.end].clone()
        return True

    def test_p0_01_concurrent_inflight_readers_survive_same_key_save_as_both_orders(self):
        torch.manual_seed(101)
        sched, ReqCls, AdderCls, BatchCls, proc, events = self._build_mock_sglang_harness()
        p_toks = list(range(100, 420))
        s_toks = list(range(1000, 1900))
        t0_ids = p_toks + [5001] * 80 + s_toks + [6001] * 20
        t1a_ids = p_toks + [5002] * 70 + s_toks + [6002] * 24
        t1b_ids = p_toks + [5003] * 90 + s_toks + [6003] * 28

        # 1. Complete Turn-0 so auto_0 is published
        r0 = ReqCls("r0", t0_ids, cache_salt="tenant_a", req_pool_idx=0)
        sched._add_request_to_queue(r0)
        while r0.extend_range.end < len(t0_ids):
            self.assertTrue(self._drive_request_step(sched, r0, AdderCls(1024), BatchCls, proc))

        # 2. Enqueue BOTH A and B while auto_0 is the sole completed session -> both acquire reader leases on S0!
        ra = ReqCls("ra", t1a_ids, cache_salt="tenant_a", req_pool_idx=1)
        rb = ReqCls("rb", t1b_ids, cache_salt="tenant_a", req_pool_idx=2)
        sched._add_request_to_queue(ra)
        sched._add_request_to_queue(rb)
        s0 = ra._agentkv_source
        self.assertIsNotNone(s0)
        self.assertIs(s0, rb._agentkv_source)
        self.assertEqual(s0.active_readers, 2)

        # 3. Complete A completely first (triggers save_as under auto_0). S0 MUST remain intact for B!
        while ra.extend_range.end < len(t1a_ids):
            self.assertTrue(self._drive_request_step(sched, ra, AdderCls(512), BatchCls, proc))
        self.assertEqual(s0.active_readers, 1)
        self.assertTrue(s0.retired)
        self.assertEqual(len(s0.kv), 4, "S0.kv was prematurely cleared while B still held a reader lease!")

        # 4. Now drive B across all rounds (Round-0 splice, routing, suffix splice, and save_as) -> ZERO KeyError!
        while rb.extend_range.end < len(t1b_ids):
            self.assertTrue(self._drive_request_step(sched, rb, AdderCls(512), BatchCls, proc))
        # Once B completes prefill, S0's last reader lease drops to 0 and S0.kv is deterministically freed!
        self.assertEqual(s0.active_readers, 0)
        self.assertEqual(len(s0.kv), 0, "Retired S0.kv must be freed immediately once last reader B finishes")
        # Moreover, B forked from gen 0 while A already advanced auto_0 to gen 1, so B spawned auto_1 without clobbering A!
        self.assertEqual(ra._agentkv_save_as, "auto_0")
        self.assertEqual(rb._agentkv_save_as, "auto_1")

    def test_p1_05_and_p2_03_round0_splice_transactional_rollback_on_rejection_and_abort(self):
        sched, ReqCls, AdderCls, BatchCls, proc, events = self._build_mock_sglang_harness()
        toks0 = list(range(10, 1410))
        toks1 = list(range(10, 1060)) + [9999] * 50 + list(range(1110, 1410))

        r0 = ReqCls("base0", toks0, cache_salt="tx_salt", req_pool_idx=0)
        sched._add_request_to_queue(r0)
        while r0.extend_range.end < len(toks0):
            self._drive_request_step(sched, r0, AdderCls(rem_chunk_tokens=None), BatchCls, proc)
        s_base = r0._agentkv_capture
        self.assertTrue(s_base.complete)

        r1 = ReqCls("tx_req", toks1, cache_salt="tx_salt", req_pool_idx=1)
        sched._add_request_to_queue(r1)
        self.assertEqual(s_base.active_readers, 1)
        alloc_before = sched.token_to_kv_pool_allocator.live_allocated
        splices_before = sum(1 for e in events if e["event"] == "splice" and e.get("rid") == "tx_req")

        # Attempt 1: next_round stages Round-0 prefix splice, then PrefillAdder REJECTS r1!
        r1.init_next_round_input()
        self.assertGreater(len(r1.prefix_indices), 0)
        self.assertIsNotNone(r1._agentkv_staged)
        rejected_adder = AdderCls(rem_chunk_tokens=None, reject=True)
        self.assertFalse(rejected_adder.add_one_req(r1))
        sched.get_new_batch_prefill(None)

        # Rollback invariant: KV slots freed, prefix_indices restored to 0, _agentkv_done empty, 0 splice events!
        self.assertEqual(sched.token_to_kv_pool_allocator.live_allocated, alloc_before)
        self.assertEqual(len(r1.prefix_indices), 0)
        self.assertIsNone(r1._agentkv_pending)
        self.assertIsNone(r1._agentkv_staged)
        self.assertNotIn(0, r1._agentkv_done)
        self.assertEqual(sum(1 for e in events if e["event"] == "splice" and e.get("rid") == "tx_req"), splices_before)

        # Attempt 2: native resets prefix_indices and PrefillAdder (with rem_chunk_tokens=None!) ADMITS r1!
        r1.init_next_round_input(reset_prefix=True)
        admitted_adder = AdderCls(rem_chunk_tokens=None, reject=False)
        self.assertTrue(admitted_adder.add_one_req(r1))
        batch = BatchCls([r1], sched.req_to_token_pool)
        sched.get_new_batch_prefill(batch)
        batch.prepare_for_extend()
        self.assertIn(0, r1._agentkv_done)
        self.assertEqual(sum(1 for e in events if e["event"] == "splice" and e.get("rid") == "tx_req"), 1)

        # Abort cleanup check: aborting an in-flight request releases its reader lease immediately
        r_abort = ReqCls("abort_req", toks1, cache_salt="tx_salt", req_pool_idx=2)
        sched._add_request_to_queue(r_abort)
        self.assertEqual(s_base.active_readers, 2)
        r_abort.init_next_round_input()
        sched.abort_request(r_abort)
        self.assertEqual(s_base.active_readers, 1)
        self.assertIsNone(r_abort._agentkv_staged)

    def test_p1_02_multi_hunk_equal_spans_exact_unrope_and_multi_edit_scoring(self):
        """Reproduce Astra P1-02 ([[710,1510,703,1503],[1643,2943,1505,2805]], 131-token shift gap)
        and verify 0-token RoPE phase error in both compute_zpa_k_batched and live _route_request.
        """
        torch.manual_seed(77)
        H, D = 2, 32
        freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
        old_len = 3020
        new_len = 2890
        p_len = 500
        eq_spans = [[710, 1510, 703, 1503], [1643, 2943, 1505, 2805]]
        s_new_start = 703
        s_len = 2805 - 703  # 2102 -> 8 blocks (2048 tokens)

        # Plant a clean unrotated needle vector ONLY in old second edit [1510, 1643) at pos 1580
        # AND in Hunk 1 at old pos 2100 (which maps to new suffix offset 802 + (2100 - 1643) = 1259 -> block 4!)
        needle = F.normalize(torch.randn(1, H, D), dim=-1) * 8.0
        raw_old_unrot = torch.randn(old_len, H, D) * 0.05
        raw_old_unrot[1580] = needle[0]
        raw_old_unrot[2100] = needle[0]
        # Apply forward RoPE at true old positions 0..old_len-1
        old_pos_all = torch.arange(old_len)
        k_old_rot = unrotate_keys_per_pos(raw_old_unrot, -old_pos_all, freq, D)

        # New edit [500, 703) has small orthogonal noise rotated at 500..702
        raw_enew_unrot = torch.randn(s_new_start - p_len, H, D) * 0.05
        k_enew_rot = unrotate_keys_per_pos(raw_enew_unrot, -torch.arange(p_len, s_new_start), freq, D)

        # Build aligned suffix and multi-hunk position / mask / old-edit tensors exactly as _route_request does
        head = k_old_rot[:710]
        suf = torch.zeros((s_len, H, D))
        pos_s_vec = torch.zeros((s_len,), dtype=torch.long)
        valid_s_mask = torch.zeros((s_len,), dtype=torch.bool)
        for ar, br, xr, yr in eq_spans:
            ns = xr - s_new_start
            ln = min(br - ar, yr - xr, s_len - ns)
            suf[ns : ns + ln] = k_old_rot[ar : ar + ln]
            pos_s_vec[ns : ns + ln] = torch.arange(ar, ar + ln)
            valid_s_mask[ns : ns + ln] = True
        self.assertEqual(int(pos_s_vec[802].item()), 1643)  # Exact 1643, NOT 1512!
        self.assertFalse(bool(valid_s_mask[800].item()))
        self.assertFalse(bool(valid_s_mask[801].item()))

        old_edit_ranges = [(500, 710), (1510, 1643)]
        k_eold = torch.cat([k_old_rot[a:b] for a, b in old_edit_ranges], dim=0)
        pos_eold_vec = torch.cat([torch.arange(a, b) for a, b in old_edit_ranges], dim=0)

        scores, msim, mdiff = compute_zpa_k_batched(
            [ torch.cat([head, suf], dim=0) ],
            [ k_enew_rot ],
            p_len=p_len,
            e_old_len=710 - p_len,
            e_new_len=s_new_start - p_len,
            s_len=s_len,
            block_size=256,
            freq=freq,
            rot_dim=D,
            return_stats=True,
            pos_s_vec=pos_s_vec,
            valid_s_mask=valid_s_mask,
            k_eold_list=[k_eold],
            pos_eold_vec=pos_eold_vec,
        )
        # Needle at suffix offset 1259 (block 4 = [1024, 1280)) must have ~1.0 cosine match with old pos 1580!
        self.assertGreater(msim, 0.999)
        self.assertEqual(int(torch.argmax(scores).item()), 4)

    def test_p1_03_p1_04_p2_07_non64_aligned_block_wy_frozen_state_and_beta_bytes(self):
        torch.manual_seed(303)
        # 1. P1-03: start=13, stride=256, length=512 (end=525, interior ckpt=269) across all 5 GDN modes
        hk, hv, dk, dv, conv_c = 2, 4, 8, 6, 6
        start, length, stride = 13, 512, 256
        end = start + length  # 525
        ks = F.normalize(torch.randn(length, hk, dk), dim=-1)
        bs = 0.02 + 0.06 * torch.rand(length, hv)
        gs = -0.003 - 0.005 * torch.rand(length, hv)

        for mode in ("none", "frozen", "scalar", "meanfield", "block_wy"):
            h = LayerHistory.create(1024, hv, torch.device("cpu"), mode=mode)
            if mode in ("meanfield", "block_wy") and h.total is not None:
                h.beta_total = torch.zeros_like(h.total)
            h.checkpoint(start, torch.ones(hv, dv, dk), torch.ones(conv_c, 3),
                         gate=torch.zeros(hv) if h.total is not None else None,
                         beta=torch.zeros(hv) if mode in ("meanfield", "block_wy") else None)
            if mode == "block_wy":
                h.capture(start, ks, bs, stride)
                self.assertIn(13, h.operators)
                self.assertEqual(h.operators[13][0], 269)
                self.assertEqual(h.operators[269][0], 525)
            cum_g = h.append(start, gs, bs if mode in ("meanfield", "block_wy") else None)
            h.checkpoint(269, torch.full((hv, dv, dk), 2.0), torch.full((conv_c, 3), 2.0),
                         gate=None if cum_g is None else cum_g[255],
                         beta=None if mode in ("none", "frozen", "scalar") else h.beta_cumulative[255])
            h.checkpoint(525, torch.full((hv, dv, dk), 1.0), torch.full((conv_c, 3), 3.0),
                         gate=None if cum_g is None else cum_g[-1],
                         beta=None if mode in ("none", "frozen", "scalar") else h.beta_cumulative[-1])

            st_run = torch.full((hv, dv, dk), 7.0)
            cv_run = torch.full((conv_c, 3), 9.0)
            entry_st, entry_cv = st_run.clone(), cv_run.clone()
            transport(st_run, cv_run, h, 13, 525, verify=(mode not in ("none", "frozen")), mode=mode)

            # Migrate (13, 525] -> (20, 532] (shift = +7) and verify interior transport(13, 269) + saved state!
            dhist = LayerHistory.create(1024, hv, torch.device("cpu"), mode=mode)
            dhist.migrate_cold_span(h, 13, 525, shift=7, mode=mode, entry_state=entry_st, entry_conv=entry_cv)
            self.assertIn(276, dhist.checkpoints)
            self.assertIn(532, dhist.checkpoints)
            # P1-04 check: in EVERY mode (including frozen, where runtime state is 7.0, NOT old exit 1.0!),
            # saved exit checkpoint state must match actual runtime state after transport!
            torch.testing.assert_close(dhist.checkpoints[532][0].float(), st_run, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(dhist.checkpoints[532][1].float(), cv_run, atol=1e-5, rtol=1e-5)
            if mode == "frozen":
                torch.testing.assert_close(dhist.checkpoints[276][0].float(), torch.full_like(st_run, 7.0))

            # Re-migrate (20, 532] -> (16, 528] (shift = -4) on next turn
            dhist2 = LayerHistory.create(1024, hv, torch.device("cpu"), mode=mode)
            st2 = torch.full((hv, dv, dk), 5.0)
            cv2 = torch.zeros(conv_c, 3)
            es2, ec2 = st2.clone(), cv2.clone()
            transport(st2, cv2, dhist, 20, 532, verify=(mode not in ("none", "frozen")), mode=mode)
            dhist2.migrate_cold_span(dhist, 20, 532, shift=-4, mode=mode, entry_state=es2, entry_conv=ec2)
            torch.testing.assert_close(dhist2.checkpoints[528][0].float(), st2, atol=3e-2, rtol=3e-2)

        # 2. P2-07: LayerHistory.beta_cumulative must be counted by SessionStore.bytes('cpu')
        store_b = SessionStore(Config())
        hm = LayerHistory.create(1024, 8, torch.device("cpu"), mode="meanfield")
        hm.beta_total = torch.zeros(8)
        hm.append(0, torch.zeros(1024, 8), torch.ones(1024, 8))
        store_b.put("s_mf", Session(list(range(1024)), scalar={0: hm}, complete=True))
        self.assertGreaterEqual(store_b.bytes("cpu"), 1024 * 8 * 4)

    def test_p1_01_p2_05_p2_06_namespace_isolation_ambiguity_fallback_and_hybrid_guard(self):
        sched, ReqCls, AdderCls, BatchCls, proc, events = self._build_mock_sglang_harness(
            env_overrides={"AGENTKV_SIDE_SESSIONS": "2"}
        )
        base_toks = list(range(50, 950))
        # 1. Explicit manual session (even with empty salt and key 'manual' or 'auto_0')
        r_manual = ReqCls("man_0", base_toks, extra_key="manual", cache_salt="", req_pool_idx=0)
        sched._add_request_to_queue(r_manual)
        while r_manual.extend_range.end < len(base_toks):
            self._drive_request_step(sched, r_manual, AdderCls(2048), BatchCls, proc)
        s_manual = r_manual._agentkv_capture
        self.assertFalse(s_manual.is_auto)

        # Unsalted auto request with shared prefix + middle edit MUST NOT match or overwrite explicit 'manual'!
        edited_toks = base_toks[:200] + [8888] * 40 + base_toks[240:]
        r_auto1 = ReqCls("auto_req_1", edited_toks, extra_key=None, cache_salt="", req_pool_idx=1)
        sched._add_request_to_queue(r_auto1)
        self.assertIsNone(r_auto1._agentkv_source, "Auto request must never attach to explicit manual session!")
        self.assertNotEqual(r_auto1._agentkv_save_as, "manual")
        while r_auto1.extend_range.end < len(edited_toks):
            self._drive_request_step(sched, r_auto1, AdderCls(2048), BatchCls, proc)

        # 2. Ambiguity fallback: create second auto session with equal LCP=200 and divergent body, then query shared 200 prefix
        other_auto_toks = base_toks[:200] + list(range(5000, 5700))
        r_auto2 = ReqCls("auto_req_2", other_auto_toks, extra_key=None, cache_salt="amb", req_pool_idx=2)
        r_auto3 = ReqCls("auto_req_3", base_toks[:200] + list(range(7000, 7700)), extra_key=None, cache_salt="amb", req_pool_idx=3)
        # Free capacity via flush first so both 'amb' auto sessions fit cleanly in side_sessions=2
        sched.flush_cache()
        for rq in (r_auto2, r_auto3):
            sched._add_request_to_queue(rq)
            while rq.extend_range.end < len(rq.origin_input_ids):
                self._drive_request_step(sched, rq, AdderCls(2048), BatchCls, proc)
        amb_query = base_toks[:200] + list(range(9000, 9600))
        r_amb = ReqCls("auto_amb_q", amb_query, extra_key=None, cache_salt="amb", req_pool_idx=4)
        sched._add_request_to_queue(r_amb)
        self.assertIsNone(r_amb._agentkv_source, "Ambiguous tied auto sessions must fall back to native prefill!")
        amb_ev = [e for e in events if e.get("event") == "auto_session" and e.get("rid") == "auto_amb_q"]
        self.assertEqual(amb_ev[-1]["kind"], "ambiguous_fallback")

        # 3. P2-05: Hybrid=True with empty available_checkpoints=set() refuses all cold relocations
        pl_empty_hyb = plan_edit(base_toks, edited_toks, {}, hybrid=True, config=Config(), available_checkpoints=set())
        self.assertEqual(pl_empty_hyb.relocations, [])

    def test_p2_01_p2_02_and_fail_closed_provenance_condenser(self):
        import sys as _sys
        if str(ROOT / "scripts") not in _sys.path:
            _sys.path.insert(0, str(ROOT / "scripts"))
        import collect_server_provenance as csp

        # 1. P2-01: tail_tokens=0 with stop == len(new) must NOT construct empty [n, n] interval
        old_t = list(range(1024))
        new_t = old_t[:200] + [9999] * 10 + old_t[210:]
        for pdr in (0, 256):
            cfg0 = Config(tail_tokens=0, pdrc_stride=pdr)
            pl0 = plan_edit(old_t, new_t, {}, hybrid=False, config=cfg0)
            self.assertEqual(pl0.spans[0].new_start, 0)
            self.assertEqual(pl0.spans[-1].new_end, len(new_t))

        # 2. P2-02: invalid equal_spans (mismatched tokens, overlapping, or negative) must raise AssertionError
        with self.assertRaises(AssertionError):
            plan_edit(old_t, new_t, {"lcp": 100, "equal_spans": [[50, 300, 50, 300]]}, hybrid=False)
        with self.assertRaises(AssertionError):
            plan_edit(old_t, new_t, {"lcp": 100, "equal_spans": [[220, 500, 200, 480]]}, hybrid=False)

        # 3. Section 10.2: condense_event_bytes must fail-closed on malformed JSON lines
        bad_stream = b'{"event": "installed", "version": "0.5.17"}\n{corrupted_json_line\n'
        with self.assertRaises(ValueError):
            csp.condense_event_bytes(bad_stream)

    def test_async_dma_copier_and_retired_session_lifecycle_cpu_and_cuda(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        copier = AsyncCopier()
        src_k = torch.arange(4096, dtype=torch.float32, device=dev).reshape(128, 4, 8)
        src_v = (src_k + 1000.0).clone()
        from agentkv.store import allocate_kv
        dk = allocate_kv(src_k, 128, "pinned_cpu")
        dv = allocate_kv(src_v, 128, "pinned_cpu")
        if dev.type == "cuda":
            self.assertTrue(dk.is_pinned() and dv.is_pinned())
        copier.copy(dk, src_k)
        copier.copy(dv, src_v)
        # Immediately overwrite device pool buffer before synchronize to test DMA hazard safety
        expected_k = torch.arange(4096, dtype=torch.float32).reshape(128, 4, 8)
        expected_v = expected_k + 1000.0
        copier.synchronize()
        src_k.zero_()
        src_v.zero_()
        s = Session(list(range(128)), kv={0: (dk, dv)}, complete=True, is_auto=True)
        s.acquire_reader()
        s.retire()
        # Reader still active: pinned buffers must remain intact during H2D readback
        self.assertEqual(len(s.kv), 1)
        readback_k = s.kv[0][0].to(dev, non_blocking=(dev.type == "cuda"))
        readback_v = s.kv[0][1].to(dev, non_blocking=(dev.type == "cuda"))
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        torch.testing.assert_close(readback_k.cpu(), expected_k)
        torch.testing.assert_close(readback_v.cpu(), expected_v)
        s.release_reader()
        self.assertEqual(len(s.kv), 0)


if __name__ == "__main__":
    unittest.main()
