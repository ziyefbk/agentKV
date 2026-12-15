# SPDX-License-Identifier: Apache-2.0
"""Controlled 5-Level Oracle Hop-1 vs. Hop-2 (+ Equal-Budget Placebo) Causal Repair Ablation Suite:

Directly tests the causal effect of repairing ONLY 1-hop dependencies vs. ONLY 2-hop
dependencies vs. EQUAL-BUDGET Hop-1 + Random Cold Placebo vs. BOTH 1-hop + 2-hop dependencies
in live SGLang 0.5.17 (`pinned_cpu`, `stride=256`, `gdn_none`) across Dense and Hybrid LLMs:

1. `oracle_none_scr`      : 0% suffix repair (relocate all suffix blocks without repair)
2. `oracle_hop1_only`     : Recompute ONLY ground-truth Hop-1 blocks; strictly skip Hop-2
3. `oracle_hop2_only`     : Recompute ONLY ground-truth Hop-2 blocks; strictly skip Hop-1
4. `oracle_hop1_plus_rand`: Recompute ground-truth Hop-1 + equal-width distant cold filler blocks
                            (exact same token recompute budget as `oracle_hop1_and_hop2`, 0% Hop-2!)
5. `oracle_hop1_and_hop2` : Recompute BOTH ground-truth Hop-1 and Hop-2 blocks
6. `live_shallow_l0_15`   : Live Layer-0 key router (`sel_idx=[0]`, rho=15%)
7. `live_zpak_lc0_15`     : Live AgentKV-ZPA-K router (`lc=0`, rho=15%)
8. `live_zpak_lc32_15`    : Live AgentKV-ZPA-K router (`lc=32`, rho=15%)
9. `stock_radix`          : 100% non-prefix full-prefill reference

Evaluated across three complementary multi-hop suites (60 items/model):
- `B1_code_2hop` (n=20): Path- and index-decoupled 2-hop Python call chain `E (fn0) -> Hop-1 (fn1 at ~3.5K) -> Hop-2 (fn2 at ~8.5K, distinct module paths, permuted non-indexed intermediate codewords, 0 root function/key identifiers) -> Q (~12K)`
- `B2_matrix_2hop` (n=20): Path- and index-decoupled 2-variable tuple 2-hop chain `E (fn0) -> Hop-1 ((zone, mode) at ~3.5K) -> Hop-2 (4x2 branch matrix fn2 at ~8.5K) -> Q (~12K)`
- `A_m1_official` (n=20): Official `panel_multihop.json` M1 benchmark (`gt_hop1` body/symbol blocks vs. `gt_caller` header blocks)
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import sys

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import gap_eval_utils as gu
from run_a800_g4_layer_ablation import build_gt_annotated_tasks
import run_mab_speed as sp
from run_stage2_audit_202 import timed_request_strict
from run_stage2b_closure_a800 import start_sglang_server_tp
from run_stage2c_closure_a800 import parse_detailed_events
from run_stage3_isoquality_a800 import paired_bootstrap_ci, stop_server_safe
from transformers import AutoTokenizer


DOMAINS = [
    ("auth", "load_auth_profile", "resolve_trust_tier", "select_token_broker"),
    ("billing", "get_ledger_region", "compute_tax_bracket", "resolve_clearing_gateway"),
    ("storage", "read_replica_mode", "derive_durability_class", "pick_archive_bucket"),
    ("scheduler", "fetch_queue_regime", "map_preemption_band", "assign_dispatch_pool"),
    ("telemetry", "current_trace_level", "resolve_sampling_tier", "select_collector_sink"),
    ("tls", "active_cipher_suite", "classify_handshake_grade", "choose_cert_authority"),
    ("cache", "get_eviction_profile", "resolve_shard_topology", "select_ring_coordinator"),
    ("webhook", "read_delivery_policy", "compute_retry_envelope", "pick_egress_relay"),
    ("quota", "load_tenant_plan", "derive_burst_ceiling", "select_limiter_cluster"),
    ("search", "active_index_epoch", "resolve_analyzer_chain", "choose_query_federator"),
    ("media", "get_transcode_preset", "map_bitrate_ladder", "select_cdn_origin"),
    ("audit", "current_compliance_tag", "resolve_retention_class", "pick_vault_partition"),
    ("mesh", "load_ingress_flavor", "derive_circuit_policy", "select_envoy_upstream"),
    ("mlops", "read_serving_tier", "compute_batch_profile", "choose_inference_queue"),
    ("dns", "active_zone_stamp", "resolve_anycast_group", "select_resolver_pop"),
    ("backup", "get_snapshot_cadence", "map_recovery_objective", "pick_offsite_target"),
    ("notify", "load_channel_urgency", "derive_escalation_rung", "select_pager_bridge"),
    (" secrets", "current_kms_profile", "resolve_envelope_tier", "choose_hsm_cluster"),
    ("stream", "read_partition_mode", "compute_commit_quorum", "select_broker_leader"),
    ("deploy", "active_rollout_track", "derive_canary_gate", "pick_traffic_router"),
]


def _extract_clean_filler_chunks(data_dir: Path) -> list[str]:
    raw = json.loads((data_dir / "extra" / "multihop_probe" / "panel_multihop.json").read_text(encoding="utf-8"))
    chunks = []
    for item in raw[:20]:
        s = item["S_text"]
        # Take clean SWE transcript slices after char 17000 (past resolve_handler)
        tail = s[17000:] if len(s) > 25000 else s[-12000:]
        chunks.append(tail)
    return chunks


def _locate_block_set(s_clean: str, s_ids: list[int], tok, needle: str, block_size: int = 256) -> list[int]:
    enc_s = tok(s_clean, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc_s["offset_mapping"]
    n_blk = len(s_ids) // block_size
    pos = s_clean.find(needle)
    assert pos >= 0, f"Needle not found: {needle!r}"
    ga, gb = pos, pos + len(needle)
    blks = set()
    for ti, (ca, cb_c) in enumerate(offs):
        bi = ti // block_size
        if bi < n_blk and cb_c > ga and ca < gb:
            blks.add(bi)
    assert blks, f"No full blocks overlapped {needle!r}"
    return sorted(blks)


def _slice_filler_tokens(tok, text_pool: list[str], idx: int, target_chars: int) -> str:
    src = text_pool[idx % len(text_pool)] + "\n" + text_pool[(idx + 5) % len(text_pool)]
    start = (idx * 911) % max(1, len(src) - target_chars - 200)
    piece = src[start : start + target_chars]
    return f"\n<|im_start|>tool\n# Repository module snapshot #{idx}\n{piece}\n<|im_end|>\n"


MID_CODEWORDS = [
    "amber_lane", "cobalt_ring", "quartz_mesh", "velvet_arc",
    "cedar_pulse", "onyx_frame", "topaz_grid", "ivory_span",
]

OUT_ENDPOINTS = [
    "gw-aurora-alpha", "gw-boreal-delta", "gw-cipher-kappa", "gw-drifter-omega",
    "gw-eclipse-sigma", "gw-falcon-theta", "gw-granite-zeta", "gw-harbor-lambda",
]

OUT_GATES = [
    "latch-crimson-east", "latch-emerald-west", "latch-indigo-north", "latch-ochre-south",
    "latch-pewter-core", "latch-saffron-edge", "latch-titanium-hub", "latch-vermilion-rim",
]


def _select_equal_budget_placebo_blocks(h1_blks: list[int], h2_blks: list[int], n_blk: int) -> list[int]:
    """Select an equal-width contiguous cold-filler block interval strictly separated from
    both gt_hop1 and gt_hop2 (by >= 4 blocks) and away from the trailing tail blocks, so
    `oracle_hop1_plus_rand` matches `oracle_hop1_and_hop2`'s exact token recompute budget."""
    k2 = max(1, len(h2_blks))
    forbid = set()
    for b in set(h1_blks) | set(h2_blks):
        for d in range(-4, 5):
            forbid.add(b + d)
    # Prefer the midpoint of cold2 between Hop-1 and Hop-2
    mid_start = max(2, (max(h1_blks) + min(h2_blks) - k2) // 2)
    candidates = [mid_start] + list(range(2, max(3, n_blk - k2 - 3)))
    for c0 in candidates:
        cand = list(range(c0, c0 + k2))
        if cand[-1] < n_blk - 3 and not (set(cand) & forbid):
            return cand
    # Fallback for dense multi-block official M1 items: pick k2 non-overlapping cold blocks
    avail = [b for b in range(1, max(2, n_blk - 2)) if b not in (set(h1_blks) | set(h2_blks))]
    return avail[:k2]


def build_causal_2hop_suites(tok, data_dir: Path, block_size: int = 256) -> dict[str, list[dict]]:
    filler_pool = _extract_clean_filler_chunks(data_dir)
    b1_items, b2_items = [], []

    for i in range(20):
        dom, fn0, fn1, fn2 = [x.strip() for x in DOMAINS[i]]
        # Path-decoupled module names and non-indexed permuted intermediate/final codewords:
        # E uses in_keys; Hop-1 permutes in_keys -> mid_vals via (j*5 + 3 + i) % 8;
        # Hop-2 permutes mid_vals -> out_vals via (j*3 + 1 + i) % 8 in dictionary-shuffled display order!
        in_keys = [
            f"seed_{dom}_alpha", f"seed_{dom}_bravo", f"seed_{dom}_charlie", f"seed_{dom}_delta",
            f"seed_{dom}_echo", f"seed_{dom}_foxtrot", f"seed_{dom}_golf", f"seed_{dom}_hotel",
        ]
        mid_vals = [MID_CODEWORDS[(j * 5 + 3 + i) % 8] for j in range(8)]
        out_vals = [OUT_ENDPOINTS[(j * 3 + 1 + i) % 8] for j in range(8)]

        old_idx = (i * 3) % 8
        new_idx = (old_idx + 5) % 8
        k_old, k_new = in_keys[old_idx], in_keys[new_idx]
        ans_old, ans_new = out_vals[old_idx], out_vals[new_idx]

        p_txt = (
            "<|im_start|>system\nYou are an expert code and systems reasoning assistant. "
            "Always evaluate live code buffers accurately and reply with ONLY the exact return value requested.<|im_end|>\n"
            f"<|im_start|>user\nInspect the repository workspace #{i:02d} and track live configuration changes.<|im_end|>\n"
        ) + _slice_filler_tokens(tok, filler_pool, i, 1800)

        rcfg_rel = f"/packages/bootstrap_cfg/entry_seed_{i:02d}.py"
        hop1_rel = f"/adapters/policy_bridge/tier_mapper_{i:02d}.py"
        hop2_rel_b1 = f"/gateways/egress_mesh/route_selector_{i:02d}.py"
        hop2_rel_b2 = f"/gateways/egress_mesh/gate_evaluator_{i:02d}.py"

        e_old_txt = (
            f"<|im_start|>tool\n# LIVE ACTIVE FILE: {rcfg_rel}\n"
            f"def {fn0}() -> str:\n"
            f'    """Authoritative live deployment key for {dom}."""\n'
            f'    active_key = "{k_old}"\n'
            f"    return active_key\n<|im_end|>\n"
        )
        e_new_txt = (
            f"<|im_start|>tool\n# LIVE ACTIVE FILE: {rcfg_rel}\n"
            f"def {fn0}() -> str:\n"
            f'    """Authoritative live deployment key for {dom} (updated revision r2)."""\n'
            f'    active_key = "{k_new}"\n'
            f"    return active_key\n<|im_end|>\n"
        )

        # Suite B1: Path- & Index-Decoupled 2-Hop Symbolic Function Call Chain
        disp_order_2 = [(j * 3 + 2) % 8 for j in range(8)]
        map1_str = ", ".join(f'"{in_keys[j]}": "{mid_vals[j]}"' for j in range(8))
        map2_str = ", ".join(f'"{mid_vals[u]}": "{out_vals[u]}"' for u in disp_order_2)

        hop1_code_b1 = (
            f"# FILE: {hop1_rel}\n"
            f"from packages.bootstrap_cfg.entry_seed_{i:02d} import {fn0}\n\n"
            f"def {fn1}() -> str:\n"
            f'    """Map the live seed key from {fn0}() to an internal lane codeword."""\n'
            f"    root_k = {fn0}()\n"
            f"    lane_table = {{{map1_str}}}\n"
            f"    return lane_table[root_k]"
        )
        hop1_mod_b1 = f"<|im_start|>tool\n{hop1_code_b1}\n<|im_end|>\n"
        # Hop-2 shares neither directory path, domain token, root function identifier, nor index order with E!
        hop2_code_b1 = (
            f"# FILE: {hop2_rel_b1}\n"
            f"from adapters.policy_bridge.tier_mapper_{i:02d} import {fn1}\n\n"
            f"def {fn2}() -> str:\n"
            f'    """Resolve the live upstream gateway strictly from {fn1}()."""\n'
            f"    cur_lane = {fn1}()\n"
            f"    gateway_table = {{{map2_str}}}\n"
            f"    return gateway_table[cur_lane]"
        )
        hop2_mod_b1 = f"<|im_start|>tool\n{hop2_code_b1}\n<|im_end|>\n"

        cold1 = _slice_filler_tokens(tok, filler_pool, i + 1, 11500)
        cold2 = _slice_filler_tokens(tok, filler_pool, i + 7, 15500)
        cold3 = _slice_filler_tokens(tok, filler_pool, i + 13, 11500)
        s_txt_b1 = cold1 + hop1_mod_b1 + cold2 + hop2_mod_b1 + cold3
        q_b1 = (
            f"Based on the current live codebase above, what exact string does `{fn2}()` "
            f"in `{hop2_rel_b1}` return right now?\n"
            "Answer concisely with ONLY the exact return string."
        )
        p_ids, old_ids, new_ids, s_ids, q_ids, s_clean = gu.encode_pesq(tok, p_txt, e_old_txt, e_new_txt, s_txt_b1, q_b1)
        h1_blks = _locate_block_set(s_clean, s_ids, tok, hop1_code_b1, block_size)
        h2_blks = _locate_block_set(s_clean, s_ids, tok, hop2_code_b1, block_size)
        assert min(h2_blks) - max(h1_blks) >= 10, f"Insufficient separation: {h1_blks} vs {h2_blks}"
        hrand_b1 = _select_equal_budget_placebo_blocks(h1_blks, h2_blks, len(s_ids) // block_size)

        b1_items.append(dict(
            id=f"C2H_B1_{i:02d}",
            panel="B1_code_2hop",
            p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
            answers=[ans_new], stale=[ans_old], options=[], kind="cb",
            gt_hop1=h1_blks, gt_hop2=h2_blks, gt_placebo=hrand_b1,
            gt_all=sorted(set(h1_blks) | set(h2_blks)),
        ))

        # Suite B2: Path- & Index-Decoupled 2-Variable Tuple / Branch-Matrix 2-Hop Chain
        zones = ["sector-boreal", "sector-austral", "sector-levant", "sector-zephyr"]
        modes = ["regime-quorum", "regime-express"]
        base_tuples = [(zones[j // 2], modes[j % 2]) for j in range(8)]
        tuples_8 = [base_tuples[(j * 5 + 1 + i) % 8] for j in range(8)]
        gates_8 = [OUT_GATES[(j * 3 + 5 + i) % 8] for j in range(8)]
        g_old, g_new = gates_8[old_idx], gates_8[new_idx]

        tmap1 = ", ".join(f'"{in_keys[j]}": ("{tuples_8[j][0]}", "{tuples_8[j][1]}")' for j in range(8))
        branches2 = "\n".join(
            f'    if zn == "{tuples_8[u][0]}" and md == "{tuples_8[u][1]}":\n        return "{gates_8[u]}"'
            for u in disp_order_2
        )
        hop1_code_b2 = (
            f"# FILE: {hop1_rel}\n"
            f"from packages.bootstrap_cfg.entry_seed_{i:02d} import {fn0}\n\n"
            f"def {fn1}_tuple() -> tuple[str, str]:\n"
            f'    """Derive (sector, regime) pair from live {fn0}()."""\n'
            f"    rk = {fn0}()\n"
            f"    pair_map = {{{tmap1}}}\n"
            f"    return pair_map[rk]"
        )
        hop1_mod_b2 = f"<|im_start|>tool\n{hop1_code_b2}\n<|im_end|>\n"
        hop2_code_b2 = (
            f"# FILE: {hop2_rel_b2}\n"
            f"from adapters.policy_bridge.tier_mapper_{i:02d} import {fn1}_tuple\n\n"
            f"def {fn2}_gate() -> str:\n"
            f'    """Evaluate 2-factor release latch strictly from {fn1}_tuple()."""\n'
            f"    zn, md = {fn1}_tuple()\n"
            f"{branches2}\n"
            f'    return "latch-invalid"'
        )
        hop2_mod_b2 = f"<|im_start|>tool\n{hop2_code_b2}\n<|im_end|>\n"
        s_txt_b2 = cold1 + hop1_mod_b2 + cold2 + hop2_mod_b2 + cold3
        q_b2 = (
            f"Based on the current live codebase above, what exact latch string does `{fn2}_gate()` "
            f"in `{hop2_rel_b2}` return right now?\n"
            "Answer concisely with ONLY the exact latch string."
        )
        p2, o2, n2, s2, q2, sc2 = gu.encode_pesq(tok, p_txt, e_old_txt, e_new_txt, s_txt_b2, q_b2)
        h1_b2 = _locate_block_set(sc2, s2, tok, hop1_code_b2, block_size)
        h2_b2 = _locate_block_set(sc2, s2, tok, hop2_code_b2, block_size)
        assert min(h2_b2) - max(h1_b2) >= 10, f"Insufficient separation B2: {h1_b2} vs {h2_b2}"
        hrand_b2 = _select_equal_budget_placebo_blocks(h1_b2, h2_b2, len(s2) // block_size)

        b2_items.append(dict(
            id=f"C2H_B2_{i:02d}",
            panel="B2_matrix_2hop",
            p=p2, old=o2, new=n2, s=s2, q_ids=q2,
            answers=[g_new], stale=[g_old], options=[], kind="cb",
            gt_hop1=h1_b2, gt_hop2=h2_b2, gt_placebo=hrand_b2,
            gt_all=sorted(set(h1_b2) | set(h2_b2)),
        ))

    # Suite A: Official panel_multihop M1 (20 items)
    gt_tasks = build_gt_annotated_tasks(tok, block_size=block_size)
    m1_items = []
    for row in gt_tasks["m1m2"]:
        if not str(row.get("panel", "")).startswith("M1"):
            continue
        h2 = sorted(set(row["gt_caller"]))
        h1 = sorted(set(row["gt_all"]) - set(h2))
        rc = dict(row)
        rc["gt_hop1"] = h1
        rc["gt_hop2"] = h2
        rc["gt_placebo"] = _select_equal_budget_placebo_blocks(h1, h2, len(row["s"]) // block_size)
        m1_items.append(rc)

    return {
        "B1_code_2hop": b1_items,
        "B2_matrix_2hop": b2_items,
        "A_m1_official": m1_items,
    }


def _padded_spans(blocks: list[int], s_len: int, pref_len: int, stride: int = 256, block_size: int = 256, avoid_blocks: list[int] | None = None) -> list[list[int]]:
    """Convert block indices to suffix-relative repair spans aligned cleanly soHybrid stride=256
    inward cold-span rounding covers 100% of requested blocks without touching distant avoid_blocks."""
    if not blocks:
        return []
    avoid = set(avoid_blocks or [])
    spans = []
    for b in sorted(set(blocks)):
        a = b * block_size
        e = min(s_len, (b + 1) * block_size)
        # Pad by 1 block on each side ONLY if that neighbor is not in avoid_blocks,
        # guaranteeing 100% coverage even under Hybrid stride=256 checkpoint alignment
        if (b - 1) >= 0 and (b - 1) not in avoid:
            a = max(0, (b - 1) * block_size)
        if (b + 1) * block_size <= s_len and (b + 1) not in avoid:
            e = min(s_len, (b + 2) * block_size)
        spans.append([a, e])
    spans.sort()
    merged = []
    for a, e in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([a, e])
    return merged


def _block_recomputed_frac(blocks: list[int], splice_spans: list[list[int]], pref_len: int, s_len: int, block_size: int = 256) -> float:
    if not blocks:
        return 0.0
    tot_tok, cold_tok = 0, 0
    for b in blocks:
        ba = pref_len + b * block_size
        be = pref_len + min(s_len, (b + 1) * block_size)
        if be <= ba:
            continue
        tot_tok += (be - ba)
        for ns, ln, _sh in splice_spans:
            sa, se = int(ns), int(ns) + int(ln)
            ov = max(0, min(be, se) - max(ba, sa))
            cold_tok += ov
    return round(max(0.0, 1.0 - cold_tok / max(1, tot_tok)) * 100.0, 2)


def _matched_stale(gen: str, row: dict) -> float:
    low = gen.strip().lower()
    for st in (row.get("stale") or []):
        if st and st.strip().lower() in low:
            return 100.0
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(os.environ.get("AGENTKV_DATA_DIR", "datasets"))
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    mname = Path(args.model_path).name

    suites = build_causal_2hop_suites(tok, data_dir, block_size=256)
    print(f"=== Built Hop-1/Hop-2 Oracle Ablation Suites for {mname}: { {k: len(v) for k, v in suites.items()} } ===", flush=True)

    all_rows: dict[str, dict[str, list[dict]]] = {sn: {} for sn in suites}

    # Phase 1: Stock + RadixCache (100% prefill ceiling)
    mf = 0.85 if "27B" in mname else 0.80
    proc_s, log_s = start_sglang_server_tp(
        args.model_path, args.gpus, args.port, f"hop12_stock_{mname}", out_dir,
        enabled=False, extra_env={}, tp_size=1, enable_radix=True, mem_frac=mf,
    )
    try:
        for sname, items in suites.items():
            srows = []
            for row in items:
                sp.flush_safe(args.port)
                rid = f"stk_{sname}_{row['id']}"
                _ = timed_request_strict(args.port, dict(
                    input_ids=row["p"] + row["old"] + row["s"],
                    rid=f"{rid}_t0", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                ))
                r1 = timed_request_strict(args.port, dict(
                    input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"],
                    rid=rid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))
                em, _ = gu.score_universal(r1["generated"], row)
                st_hit = _matched_stale(r1["generated"], row)
                srows.append(dict(
                    id=row["id"], em=em, stale_pct=st_hit, ttft_ms=round(r1["http_ttft_ms"], 2),
                    generated=r1["generated"].strip()[:120],
                    hop1_recomp_pct=100.0, hop2_recomp_pct=100.0, realized_recomp_pct=100.0,
                ))
            all_rows[sname]["stock_radix"] = srows
            print(f"[{mname} | {sname:15s} | stock_radix         ] EM={statistics.mean(x['em'] for x in srows):6.2f}% Stale={statistics.mean(x['stale_pct'] for x in srows):5.1f}% TTFT={statistics.median(x['ttft_ms'] for x in srows):6.1f}ms", flush=True)
    finally:
        stop_server_safe(proc_s, log_s, args.gpus)

    # Phase 2: AgentKV Server (`pinned_cpu, stride=256, gdn_none, ZPA:k_batch`)
    # Use max_splices=16 so multi-block official M1 Hop-1 sets never drop cold Hop-2 islands
    mpath = out_dir / f"hop12_akv_{mname}.metrics.jsonl"
    mpath.unlink(missing_ok=True)
    xenv = {
        "AGENTKV_STRIDE": "256",
        "AGENTKV_GAP_MERGE": "256",
        "AGENTKV_MAX_SPLICES": "16",
        "AGENTKV_SIDE_DEVICE": "pinned_cpu",
        "AGENTKV_SIDE_SESSIONS": "8",
        "AGENTKV_TRANSPORT_MODE": "none",
        "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
        "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        "AGENTKV_METRICS_PATH": str(mpath),
    }
    proc_a, log_a = start_sglang_server_tp(
        args.model_path, args.gpus, args.port, f"hop12_akv_{mname}", out_dir,
        enabled=True, extra_env=xenv, tp_size=1, enable_radix=False, mem_frac=mf,
    )
    modes = [
        "oracle_none_scr",
        "oracle_hop1_only",
        "oracle_hop2_only",
        "oracle_hop1_plus_rand",
        "oracle_hop1_and_hop2",
        "live_shallow_l0_15",
        "live_zpak_lc0_15",
        "live_zpak_lc32_15",
    ]
    try:
        for sname, items in suites.items():
            for mk in modes:
                all_rows[sname][mk] = []
            for row in items:
                sp.flush_safe(args.port)
                sess = f"h12_{sname}_{row['id']}"
                # Single shared Turn-0 session save
                _ = timed_request_strict(args.port, dict(
                    input_ids=row["p"] + row["old"] + row["s"],
                    extra_key=sess, rid=f"{sess}_t0", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                ))
                pref = row["p"] + row["new"]
                pref_len = len(pref)
                s_len = len(row["s"])
                h1 = row["gt_hop1"]
                h2 = row["gt_hop2"]
                hrand = row["gt_placebo"]

                spans_h1 = (
                    _padded_spans(h1, s_len, pref_len, avoid_blocks=h2)
                    if sname != "A_m1_official"
                    else [[b * 256, min(s_len, (b + 1) * 256)] for b in h1]
                )
                spans_h2 = (
                    _padded_spans(h2, s_len, pref_len, avoid_blocks=h1)
                    if sname != "A_m1_official"
                    else [[b * 256, min(s_len, (b + 1) * 256)] for b in h2]
                )
                spans_h1_rand = (
                    _padded_spans(sorted(set(h1) | set(hrand)), s_len, pref_len, avoid_blocks=h2)
                    if sname != "A_m1_official"
                    else [[b * 256, min(s_len, (b + 1) * 256)] for b in sorted(set(h1) | set(hrand))]
                )
                spans_both = (
                    _padded_spans(sorted(set(h1) | set(h2)), s_len, pref_len)
                    if sname != "A_m1_official"
                    else [[b * 256, min(s_len, (b + 1) * 256)] for b in sorted(set(h1) | set(h2))]
                )

                mode_metas = {
                    "oracle_none_scr": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=[], top_frac=0.0),
                    "oracle_hop1_only": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=spans_h1, top_frac=0.0),
                    "oracle_hop2_only": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=spans_h2, top_frac=0.0),
                    "oracle_hop1_plus_rand": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=spans_h1_rand, top_frac=0.0),
                    "oracle_hop1_and_hop2": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=spans_both, top_frac=0.0),
                    "live_shallow_l0_15": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=[], top_frac=0.15, sel_idx=[0], left_ctx=0),
                    "live_zpak_lc0_15": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=[], top_frac=0.15, left_ctx=0),
                    "live_zpak_lc32_15": dict(suffix_start=pref_len, suffix_length=s_len, repair_token_spans=[], top_frac=0.15, left_ctx=32),
                }

                for mk in modes:
                    erid = encode_metadata(f"{sess}_{mk}", mode_metas[mk])
                    res = timed_request_strict(args.port, dict(
                        input_ids=pref + row["s"] + row["q_ids"],
                        extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=32),
                    ))
                    em, _ = gu.score_universal(res["generated"], row)
                    st_hit = _matched_stale(res["generated"], row)
                    all_rows[sname][mk].append(dict(
                        id=row["id"], erid=erid, pref_len=pref_len, s_len=s_len,
                        gt_hop1=h1, gt_hop2=h2, gt_placebo=hrand,
                        em=em, stale_pct=st_hit, ttft_ms=round(res["http_ttft_ms"], 2),
                        generated=res["generated"].strip()[:120],
                    ))

            ev_map = parse_detailed_events(mpath)
            for mk in modes:
                mrows = all_rows[sname][mk]
                for r in mrows:
                    ev = ev_map.get(r["erid"], {})
                    sp_spans = ev.get("splice_spans", [])
                    sp_tok = sum(int(sp[1]) for sp in sp_spans)
                    hb = set(ev.get("hot_blocks", []))
                    r["splice_spans"] = sp_spans
                    r["hot_blocks"] = sorted(hb)
                    r["realized_recomp_pct"] = round(max(0.0, 1.0 - sp_tok / max(1, r["s_len"])) * 100.0, 2)
                    r["hop1_recomp_pct"] = _block_recomputed_frac(r["gt_hop1"], sp_spans, r["pref_len"], r["s_len"])
                    r["hop2_recomp_pct"] = _block_recomputed_frac(r["gt_hop2"], sp_spans, r["pref_len"], r["s_len"])
                    r["placebo_recomp_pct"] = _block_recomputed_frac(r["gt_placebo"], sp_spans, r["pref_len"], r["s_len"])
                    r["router_hit_hop1"] = 100.0 if (hb & set(r["gt_hop1"])) else 0.0
                    r["router_hit_hop2"] = 100.0 if (hb & set(r["gt_hop2"])) else 0.0
                    if sname != "A_m1_official":
                        if mk == "oracle_hop1_only":
                            assert r["hop1_recomp_pct"] == 100.0 and r["hop2_recomp_pct"] == 0.0, (
                                f"Isolation violated in {mk} {r['id']}: h1={r['hop1_recomp_pct']}, h2={r['hop2_recomp_pct']}"
                            )
                        elif mk == "oracle_hop2_only":
                            assert r["hop2_recomp_pct"] == 100.0 and r["hop1_recomp_pct"] == 0.0, (
                                f"Isolation violated in {mk} {r['id']}: h1={r['hop1_recomp_pct']}, h2={r['hop2_recomp_pct']}"
                            )
                        elif mk == "oracle_hop1_plus_rand":
                            assert (
                                r["hop1_recomp_pct"] == 100.0
                                and r["hop2_recomp_pct"] == 0.0
                                and r["placebo_recomp_pct"] == 100.0
                            ), (
                                f"Placebo isolation violated in {mk} {r['id']}: "
                                f"h1={r['hop1_recomp_pct']}, h2={r['hop2_recomp_pct']}, pl={r['placebo_recomp_pct']}"
                            )
                        elif mk == "oracle_hop1_and_hop2":
                            assert r["hop1_recomp_pct"] == 100.0 and r["hop2_recomp_pct"] == 100.0, (
                                f"Full coverage violated in {mk} {r['id']}: h1={r['hop1_recomp_pct']}, h2={r['hop2_recomp_pct']}"
                            )
            if sname != "A_m1_official":
                for r_pl, r_bo in zip(all_rows[sname]["oracle_hop1_plus_rand"], all_rows[sname]["oracle_hop1_and_hop2"]):
                    assert abs(r_pl["realized_recomp_pct"] - r_bo["realized_recomp_pct"]) <= 0.05, (
                        f"Equal-budget mismatch on {r_pl['id']}: placebo={r_pl['realized_recomp_pct']}% vs both={r_bo['realized_recomp_pct']}%"
                    )
                print(
                    f"[{mname} | {sname:15s} | {mk:20s}] "
                    f"EM={statistics.mean(x['em'] for x in mrows):6.2f}% "
                    f"Stale={statistics.mean(x['stale_pct'] for x in mrows):5.1f}% "
                    f"H1_rec={statistics.mean(x['hop1_recomp_pct'] for x in mrows):5.1f}% "
                    f"H2_rec={statistics.mean(x['hop2_recomp_pct'] for x in mrows):5.1f}% "
                    f"TTFT={statistics.median(x['ttft_ms'] for x in mrows):6.1f}ms",
                    flush=True,
                )
    finally:
        stop_server_safe(proc_a, log_a, args.gpus)

    summary = {"model": mname, "suites": {}}
    for sname, mdict in all_rows.items():
        stk_t = statistics.median(x["ttft_ms"] for x in mdict["stock_radix"])
        s_sum = {}
        for mk, mrows in mdict.items():
            (out_dir / f"rows_{mname}_{sname}_{mk}.json").write_text(json.dumps(mrows, indent=2), encoding="utf-8")
            med_t = statistics.median(x["ttft_ms"] for x in mrows)
            rec = dict(
                n=len(mrows),
                em=round(statistics.mean(x["em"] for x in mrows), 2),
                stale_answer_pct=round(statistics.mean(x["stale_pct"] for x in mrows), 2),
                med_ttft_ms=round(med_t, 2),
                speedup_vs_stock=round(stk_t / max(0.1, med_t), 2),
                mean_realized_recomp_pct=round(statistics.mean(x["realized_recomp_pct"] for x in mrows), 2),
                mean_hop1_recomp_pct=round(statistics.mean(x["hop1_recomp_pct"] for x in mrows), 2),
                mean_hop2_recomp_pct=round(statistics.mean(x["hop2_recomp_pct"] for x in mrows), 2),
            )
            if mk.startswith("live_"):
                rec["router_hit_hop1_pct"] = round(statistics.mean(x["router_hit_hop1"] for x in mrows), 2)
                rec["router_hit_hop2_pct"] = round(statistics.mean(x["router_hit_hop2"] for x in mrows), 2)
            if mk != "oracle_hop1_only" and "oracle_hop1_only" in mdict:
                rec["delta_em_vs_hop1_only_pp"] = round(
                    rec["em"] - statistics.mean(x["em"] for x in mdict["oracle_hop1_only"]), 2
                )
                rec["delta_em_vs_hop1_only_ci95"] = paired_bootstrap_ci(
                    [x["em"] for x in mrows], [x["em"] for x in mdict["oracle_hop1_only"]], stat="mean_diff"
                )
            if mk != "oracle_hop1_plus_rand" and "oracle_hop1_plus_rand" in mdict:
                rec["delta_em_vs_hop1_plus_rand_pp"] = round(
                    rec["em"] - statistics.mean(x["em"] for x in mdict["oracle_hop1_plus_rand"]), 2
                )
                rec["delta_em_vs_hop1_plus_rand_ci95"] = paired_bootstrap_ci(
                    [x["em"] for x in mrows], [x["em"] for x in mdict["oracle_hop1_plus_rand"]], stat="mean_diff"
                )
            s_sum[mk] = rec
        summary["suites"][sname] = s_sum

    (out_dir / f"summary_hop12_{mname}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== FINISHED Hop-1/Hop-2 Oracle Ablation for {mname} -> {out_dir / f'summary_hop12_{mname}.json'} ===", flush=True)


if __name__ == "__main__":
    main()
