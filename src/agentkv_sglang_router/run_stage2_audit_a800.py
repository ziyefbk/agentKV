# SPDX-License-Identifier: Apache-2.0
"""Stage-2 Adversarial-Audit Supplement on A800-80G (Authorized Idle GPUs 4 & 6 ONLY):

1. On Hybrid `Qwen3.5-9B` (GPU 6):
   - Same-Prompt `Live Stock + RadixCache` (`enable_radix=True`) on `m1m2 (40)`, `cb_stale (41)`,
     and `letta_8turn (20x8=160 turns)` + Open-Loop Poisson QPS (`N=60/rate x 5 rates = 300 reqs`).
   - Complete 4-Operator Unified Production-Config (`stride=256, side_device=pinned_cpu, ZPA:k_batch, rho=0.15`)
     GDN State-Transport Ablation: `none`, `frozen`, `scalar`, `meanfield`.
   - Live 8-Turn Chained `save_as` (`20x8=160 turns`) under BOTH `gdn_none` AND differential `gdn_meanfield`
     (end-to-end live GPU verification of `LayerHistory.migrate_cold_span` in SGLang 0.5.17).
   - Open-Loop Poisson Scheduled-Arrival QPS (`agentkv_zpak`, `N=60/rate x 5 rates = 300 reqs`) with
     asynchronous `non_blocking=True` pinned-CPU cold-KV DMA.

2. On Dense `Meta Llama-3.1-8B-Instruct` (GPU 4):
   - Same-Prompt `Live Stock + RadixCache` (`enable_radix=True`) on `m1m2 (40)`, `cb_stale (41)`
     + Open-Loop Poisson QPS (`N=60/rate x 5 rates = 300 reqs`).
   - Controlled Sub-Line Diff Intervention (`left_ctx in {0, 16, 32}` crossed with `L_s=8` default vs `L_s=2 [L0,L31]`)
     on `m1m2 (40)` — directly testing diff-trimming vs. layer-selection vs. model-family effects (Reviewer #2 Q4).
   - Open-Loop Poisson Scheduled-Arrival QPS (`agentkv_zpak`, 32-layer Dense Full-Attention `pinned_cpu`
     with `non_blocking=True` DMA, `N=60/rate x 5 rates = 300 reqs`).
"""
import argparse
import json
from pathlib import Path
import sys
import time

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
from run_a800_g0_llama31 import start_a800_server
from run_a800_g4_layer_ablation import build_gt_annotated_tasks, even_idx
import run_memoryagentbench as mab
from run_stage2_audit_202 import (
    eval_agentkv_chained_8turn,
    eval_agentkv_suite,
    eval_stock_radix_tasks,
    gpu_hbm_mib,
    pct_quantile,
    timed_request_strict,
)
from run_sys1_letta_202 import build_letta_8turn_chains
from transformers import AutoTokenizer


def run_openloop_poisson_qps_mutable(
    port: int,
    gpus: str,
    items_16: list[dict],
    mode: str,
    out_dir: Path,
    qps_list=(0.5, 1.0, 2.0, 4.0, 6.0),
    n_reqs: int = 60,
):
    """True mutable-middle Open-Loop Poisson arrival benchmark across 16 pre-warmed ~12K sessions.
    Every request r_i carries a distinct per-request middle edit `E_new^(r_i)` after identical prefix `P`
    so RadixCache hits 100% of `P` without falsely hitting stale Turn-1 suffixes on 80GB KV pools,
    and BOTH `live_stock_radix` and `agentkv_zpak` evaluate the exact same 300 distinct prompts.
    """
    import concurrent.futures
    import random
    import statistics
    import run_mab_speed as sp

    sp.flush_safe(port)
    hbm_before_prewarm = gpu_hbm_mib(gpus)
    sess_keys = []
    for i, row in enumerate(items_16):
        sk = f"olqm_{mode}_s{i}"
        sess_keys.append(sk)
        req_body = dict(
            input_ids=row["p"] + row["old"] + row["s"],
            rid=sk + "_o", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        )
        if mode != "live_stock_radix":
            req_body["extra_key"] = sk
        timed_request_strict(port, req_body)
    hbm_after_16sess = gpu_hbm_mib(gpus)

    results = {
        "_hbm_mib": {
            "before_prewarm_mib": hbm_before_prewarm,
            "after_16_sessions_mib": hbm_after_16sess,
            "delta_16_sessions_mib": hbm_after_16sess - hbm_before_prewarm,
        }
    }
    all_req_logs = {}

    for q_idx, qps in enumerate(qps_list):
        rng = random.Random(202600 + int(round(qps * 100)))
        offsets = []
        acc = 0.0
        for _ in range(n_reqs):
            acc += rng.expovariate(qps)
            offsets.append(acc)
        if offsets:
            t_shift = offsets[0]
            offsets = [x - t_shift for x in offsets]

        def _send(req_idx: int, sched_t: float):
            row = items_16[req_idx % len(items_16)]
            # Distinct per-request middle mutation at E_new[0] preserving exact token count and identical P
            e_mut = list(row["new"])
            wave = q_idx * 100 + req_idx
            if e_mut:
                e_mut[0] = ((e_mut[0] + wave * 17) % 20000) + 200
            pref = row["p"] + e_mut
            if mode == "live_stock_radix":
                o = timed_request_strict(port, dict(
                    input_ids=pref + row["s"] + row["q_ids"],
                    rid=f"olqm_stkr_{qps}_{req_idx}", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=16),
                ), sched_t=sched_t)
            else:
                sk = sess_keys[req_idx % len(items_16)]
                erid = encode_metadata(
                    f"olqm_zpa_{qps}_{req_idx}",
                    dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15),
                )
                o = timed_request_strict(port, dict(
                    input_ids=pref + row["s"] + row["q_ids"],
                    extra_key=sk, rid=erid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=16),
                ), sched_t=sched_t)
            return dict(
                req_idx=req_idx,
                session_idx=req_idx % len(items_16),
                sched_offset_s=round(offsets[req_idx], 4),
                total_ttft_ms=round(o["total_ttft_ms"], 1),
                client_queue_ms=round(o["client_queue_ms"], 2),
                http_ttft_ms=round(o["http_ttft_ms"], 1),
                e2e_ms=round(o["e2e_ms"], 1),
                cached_tokens=o["cached_tokens"],
                prompt_tokens=o["prompt_tokens"],
            )

        t0_wall = time.perf_counter()
        futs = []
        peak_hbm = hbm_after_16sess
        with concurrent.futures.ThreadPoolExecutor(max_workers=96) as ex:
            for r_i, off_s in enumerate(offsets):
                target = t0_wall + off_s
                now = time.perf_counter()
                if target > now:
                    time.sleep(target - now)
                futs.append(ex.submit(_send, r_i, target))
                if r_i in (n_reqs // 3, 2 * n_reqs // 3):
                    peak_hbm = max(peak_hbm, gpu_hbm_mib(gpus))
            outs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0_wall
        peak_hbm = max(peak_hbm, gpu_hbm_mib(gpus))

        tot_ttfts = sorted(o["total_ttft_ms"] for o in outs)
        http_ttfts = sorted(o["http_ttft_ms"] for o in outs)
        c_queues = [o["client_queue_ms"] for o in outs]
        e2es = sorted(o["e2e_ms"] for o in outs)
        slo_ok = sum(1 for v in tot_ttfts if v <= 2000.0)

        results[str(qps)] = dict(
            qps_target=qps,
            n_reqs=n_reqs,
            arrival_process="poisson_open_loop_unique_middle_edits",
            achieved_rps=round(n_reqs / max(0.01, wall_s), 2),
            slo_2s_pass_pct=round(100.0 * slo_ok / n_reqs, 1),
            slo_2s_goodput_rps=round(slo_ok / max(0.01, wall_s), 2),
            mean_total_ttft_ms=round(statistics.mean(tot_ttfts), 1),
            p50_total_ttft_ms=round(pct_quantile(tot_ttfts, 0.50), 1),
            p95_total_ttft_ms=round(pct_quantile(tot_ttfts, 0.95), 1),
            p99_total_ttft_ms=round(pct_quantile(tot_ttfts, 0.99), 1),
            max_total_ttft_ms=round(tot_ttfts[-1], 1),
            p50_http_ttft_ms=round(pct_quantile(http_ttfts, 0.50), 1),
            mean_client_queue_ms=round(statistics.mean(c_queues), 2),
            max_client_queue_ms=round(max(c_queues), 2),
            p50_e2e_ms=round(pct_quantile(e2es, 0.50), 1),
            mean_cached_tokens=round(statistics.mean(o["cached_tokens"] for o in outs), 1),
            peak_gpu_hbm_mib=peak_hbm,
        )
        all_req_logs[str(qps)] = outs
        r_pt = results[str(qps)]
        print(
            f"  [OpenLoop-Poisson QPS={qps:3.1f} | {mode:16s}] rps={r_pt['achieved_rps']:4.2f} "
            f"| P50={r_pt['p50_total_ttft_ms']:6.1f}ms P95={r_pt['p95_total_ttft_ms']:6.1f}ms "
            f"P99={r_pt['p99_total_ttft_ms']:6.1f}ms | SLO<2s={r_pt['slo_2s_pass_pct']:5.1f}% "
            f"| RadixHit={r_pt['mean_cached_tokens']:.0f}tok | HBM={peak_hbm}MiB",
            flush=True,
        )
    (out_dir / f"rows_openloop_qps_{mode}.json").write_text(json.dumps(all_req_logs, indent=2))
    return results


def eval_agentkv_suite_custom_layers(
    port: int,
    gpus: str,
    tag: str,
    out_dir: Path,
    tname: str,
    rows_in: list[dict],
    rho: float = 0.15,
    left_ctx: int = 0,
    sel_idx: list[int] | None = None,
    stk_med_ttft: float = 1000.0,
):
    import gap_eval_utils as gu
    import run_mab_speed as sp
    from run_step1_a800_g1 import parse_metrics_jsonl
    import statistics

    rows = []
    ltag = "def" if sel_idx is None else f"L{len(sel_idx)}"
    for row in rows_in:
        sp.flush_safe(port)
        sess = f"{tag}_{tname}_{row['id']}_lc{left_ctx}_{ltag}"
        t0r = timed_request_strict(port, dict(
            input_ids=row["p"] + row["old"] + row["s"],
            extra_key=sess, rid=sess + "_o", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        ))
        pref = row["p"] + row["new"]
        meta = dict(
            suffix_start=len(pref),
            suffix_length=len(row["s"]),
            repair_token_spans=[],
            top_frac=rho,
        )
        if left_ctx > 0:
            meta["left_ctx"] = left_ctx
        if sel_idx is not None:
            meta["sel_idx"] = sel_idx
        erid = encode_metadata(sess + "_e", meta)
        res = timed_request_strict(port, dict(
            input_ids=pref + row["s"] + row["q_ids"],
            extra_key=sess, rid=erid, stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=32),
        ))
        em, f1 = gu.score_universal(res["generated"], row)
        rows.append(dict(
            id=row["id"], panel=row.get("panel", tname), erid=erid,
            s_len=len(row["s"]), total_tokens=res["prompt_tokens"],
            gt_all=row.get("gt_all", []), gt_caller=row.get("gt_caller", []),
            t0_ttft_ms=round(t0r["total_ttft_ms"], 1),
            ttft_ms=round(res["total_ttft_ms"], 1),
            e2e_ms=round(res["e2e_ms"], 1),
            em=em, f1=round(f1, 2),
        ))

    plans, splices, saved = parse_metrics_jsonl(out_dir / f"{tag}.jsonl")
    for r in rows:
        pl = plans.get(r["erid"], {})
        sp_tok = int(splices.get(r["erid"], 0))
        r["splice_tokens"] = sp_tok
        r["realized_suffix_recomp_pct"] = round(100.0 * max(0.0, 1.0 - sp_tok / max(1, r["s_len"])), 2)
        r["router_ms"] = float(pl.get("router_ms", 0.0))
        r["n_hot"] = int(pl.get("n_hot", 0))
        r["hot_blocks"] = pl.get("hot_blocks", [])
        r["e_old_len"] = int(pl.get("e_old_len", -1))
        r["e_new_len"] = int(pl.get("e_new_len", -1))

    med_t = statistics.median(r["ttft_ms"] for r in rows)
    m1_rows = [r for r in rows if str(r["panel"]).startswith("M1")]
    m2_rows = [r for r in rows if str(r["panel"]).startswith("M2")]
    rec = dict(
        n=len(rows),
        em=round(statistics.mean(r["em"] for r in rows), 2),
        m1_em=round(statistics.mean(r["em"] for r in m1_rows), 2) if m1_rows else 0.0,
        m2_em=round(statistics.mean(r["em"] for r in m2_rows), 2) if m2_rows else 0.0,
        med_ttft_ms=round(med_t, 1),
        ttft_speedup_vs_stock_radix=round(stk_med_ttft / max(0.1, med_t), 2),
        med_router_ms=round(statistics.median(r["router_ms"] for r in rows), 2),
        mean_realized_suffix_recomp_pct=round(statistics.mean(r["realized_suffix_recomp_pct"] for r in rows), 2),
    )
    if m1_rows:
        hits1, m1_recs, cal_recs, far_recs = [], [], [], []
        for r in m1_rows:
            hot = set(r["hot_blocks"])
            gt_a = set(r["gt_all"])
            gt_c = set(r["gt_caller"])
            gt_f = {b for b in gt_a if b >= 15}
            if gt_a:
                hits1.append(100.0 if (gt_a & hot) else 0.0)
                m1_recs.append(100.0 * len(gt_a & hot) / len(gt_a))
            if gt_c:
                cal_recs.append(100.0 * len(gt_c & hot) / len(gt_c))
            if gt_f:
                far_recs.append(100.0 * len(gt_f & hot) / len(gt_f))
        rec["m1_hit1_pct"] = round(statistics.mean(hits1), 2)
        rec["m1_gt_recall_pct"] = round(statistics.mean(m1_recs), 2)
        rec["m1_caller_recall_pct"] = round(statistics.mean(cal_recs), 2)
        rec["m1_far_recall_pct"] = round(statistics.mean(far_recs), 2)
    return rec, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    assert str(args.gpus) in ("0", "4", "5", "6", "7"), f"STRICT SAFETY: Only idle A800 GPUs 0/4/5/6/7 authorized, got {args.gpus}"
    free_check = int(mab.gpu_mem(str(args.gpus))[0])
    assert free_check <= 16, f"STRICT SAFETY ABORT: GPU {args.gpus} is NOT idle ({free_check} MiB used)!"

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_stage2_a800.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    mkind = mab._detect_model_kind(args.model_path)
    mname = Path(args.model_path).name
    summary["model"] = mname
    summary["model_kind"] = mkind
    summary["hardware"] = "A800-80GB"
    summary["gpu_index"] = str(args.gpus)

    gt_tasks = build_gt_annotated_tasks(tok, 256)
    chains_all = build_letta_8turn_chains(tok)
    m1_10 = [c for c in chains_all if str(c["panel"]).startswith("M1")][:10]
    m2_10 = [c for c in chains_all if str(c["panel"]).startswith("M2")][:10]
    chains_20 = (m1_10 + m2_10) if (len(m1_10) + len(m2_10) == 20) else chains_all[:20]
    qps_items_16 = gt_tasks["m1m2"][:16]
    stock_tasks = {"m1m2": gt_tasks["m1m2"], "cb_stale": gt_tasks["cb_stale"]}

    # 1. Live Stock + RadixCache + Open-Loop Poisson QPS
    if "stock_radix" not in summary or "openloop_qps_stock_radix" not in summary:
        proc, logf = start_a800_server(
            args.model_path, args.gpus, args.port, "s2a_stock_radix", out_dir,
            enabled=False, extra_env={"AGENTKV_SIDE_SESSIONS": "18"}, mem_frac=0.72, max_reqs=8, enable_radix=True,
        )
        try:
            w = gt_tasks["m1m2"][0]
            timed_request_strict(args.port, dict(
                input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"],
                rid="wu_stkr", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8),
            ))
            if "stock_radix" not in summary:
                summary["stock_radix"] = eval_stock_radix_tasks(args.port, args.gpus, stock_tasks, chains_20, out_dir, mname)
                sum_path.write_text(json.dumps(summary, indent=2))
            if "openloop_qps_stock_radix" not in summary:
                print(f"=== {mname} (A800) Open-Loop Poisson QPS: live_stock_radix ===", flush=True)
                summary["openloop_qps_stock_radix"] = run_openloop_poisson_qps_mutable(
                    args.port, args.gpus, qps_items_16, "live_stock_radix", out_dir
                )
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)
            time.sleep(2)

    stk_m1m2_t = summary["stock_radix"]["m1m2"]["med_ttft_ms"]
    stk_cb_t = summary["stock_radix"]["cb_stale"]["med_ttft_ms"]
    stk_c8_t = summary["stock_radix"]["letta_8turn_20x8"]["med_ttft_ms"]
    stk_c8_tot = summary["stock_radix"]["letta_8turn_20x8"]["med_chain_total_with_t0_ms"]

    # 2. Production AgentKV (stride=256, pinned_cpu, ZPA:k_batch, none, non_blocking=True) + Open-Loop Poisson QPS
    if "agentkv_unified_none" not in summary or "openloop_qps_agentkv" not in summary:
        xenv_u = {
            "AGENTKV_STRIDE": "256",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_SIDE_SESSIONS": "18",
            "AGENTKV_TRANSPORT_MODE": "none",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        }
        proc, logf = start_a800_server(
            args.model_path, args.gpus, args.port, "s2a_zpak_none", out_dir,
            enabled=True, extra_env=xenv_u, mem_frac=0.72, max_reqs=8, enable_radix=False,
        )
        try:
            w = gt_tasks["m1m2"][0]
            timed_request_strict(args.port, dict(
                input_ids=w["p"] + w["old"] + w["s"], extra_key="wu_z", rid="wu_zo", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
            er_wu = encode_metadata("wu_ze", dict(suffix_start=len(w["p"] + w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15))
            timed_request_strict(args.port, dict(
                input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], extra_key="wu_z", rid=er_wu, stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=8),
            ))

            if "agentkv_unified_none" not in summary:
                u_res = {}
                if mkind == "dense":
                    # Controlled sub-line diff intervention on Llama-3.1-8B-Instruct:
                    # left_ctx in {0, 16, 32} x {L8_default, L2=[0,31]}
                    for sname, sidx in [("L8_default", even_idx(32, 8)), ("L2_0_31", even_idx(32, 2))]:
                        for lc in (0, 16, 32):
                            k_cfg = f"m1m2_{sname}_lc{lc}"
                            rec_i, rows_i = eval_agentkv_suite_custom_layers(
                                args.port, args.gpus, "s2a_zpak_none", out_dir, k_cfg,
                                gt_tasks["m1m2"], rho=0.15, left_ctx=lc, sel_idx=sidx, stk_med_ttft=stk_m1m2_t
                            )
                            u_res[k_cfg] = rec_i
                            (out_dir / f"rows_zpak_{k_cfg}.json").write_text(json.dumps(rows_i, indent=2))
                            print(f"[{mname} | {k_cfg}] {rec_i}", flush=True)
                    rec_cb, rows_cb = eval_agentkv_suite(args.port, args.gpus, "s2a_zpak_none", out_dir, "cb_stale", gt_tasks["cb_stale"], rho=0.15, stk_med_ttft=stk_cb_t)
                    u_res["cb_stale"] = rec_cb
                    (out_dir / "rows_zpak_none_cb_stale.json").write_text(json.dumps(rows_cb, indent=2))
                else:
                    rec_m, rows_m = eval_agentkv_suite(args.port, args.gpus, "s2a_zpak_none", out_dir, "m1m2", gt_tasks["m1m2"], rho=0.15, left_ctx=0, stk_med_ttft=stk_m1m2_t)
                    u_res["m1m2"] = rec_m
                    (out_dir / "rows_zpak_none_m1m2.json").write_text(json.dumps(rows_m, indent=2))
                    print(f"[{mname} | ZPA-K none 256/pinned | m1m2] {rec_m}", flush=True)

                    rec_cb, rows_cb = eval_agentkv_suite(args.port, args.gpus, "s2a_zpak_none", out_dir, "cb_stale", gt_tasks["cb_stale"], rho=0.15, stk_med_ttft=stk_cb_t)
                    u_res["cb_stale"] = rec_cb
                    (out_dir / "rows_zpak_none_cb_stale.json").write_text(json.dumps(rows_cb, indent=2))
                    print(f"[{mname} | ZPA-K none 256/pinned | cb_stale] {rec_cb}", flush=True)

                    rec_c8, rows_c8 = eval_agentkv_chained_8turn(args.port, args.gpus, "s2a_zpak_none", out_dir, chains_20, stk_c8_t, stk_c8_tot)
                    u_res["letta_8turn_20x8"] = rec_c8
                    (out_dir / "rows_zpak_none_letta8t.json").write_text(json.dumps(rows_c8, indent=2))
                    print(f"[{mname} | ZPA-K none 256/pinned | Letta-8T] {rec_c8}", flush=True)

                summary["agentkv_unified_none"] = u_res
                sum_path.write_text(json.dumps(summary, indent=2))

            if "openloop_qps_agentkv" not in summary:
                print(f"=== {mname} (A800) Open-Loop Poisson QPS: agentkv_zpak ===", flush=True)
                summary["openloop_qps_agentkv"] = run_openloop_poisson_qps_mutable(
                    args.port, args.gpus, qps_items_16, "agentkv_zpak", out_dir
                )
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)
            time.sleep(2)

    # 3. Hybrid Qwen3.5-9B ONLY: Complete Same-Machine 4-Operator Unified 256/pinned_cpu/ZPA:k_batch
    #    Ablation (none, frozen, scalar, meanfield) + 8-Turn Chained Differential save_as (meanfield)
    if mkind == "hybrid":
        gdn_ab = summary.setdefault("unified_gdn_ablation_256_pinned_kbatch", {})
        gdn_ab["none"] = {
            "m1m2": summary["agentkv_unified_none"]["m1m2"],
            "cb_stale": summary["agentkv_unified_none"]["cb_stale"],
            "letta_8turn_20x8": summary["agentkv_unified_none"]["letta_8turn_20x8"],
        }
        sum_path.write_text(json.dumps(summary, indent=2))

        for tmode in ("frozen", "scalar", "meanfield"):
            if tmode in gdn_ab:
                continue
            tag = f"s2a_gdn_{tmode}"
            xenv_g = {
                "AGENTKV_STRIDE": "256",
                "AGENTKV_SIDE_DEVICE": "pinned_cpu",
                "AGENTKV_SIDE_SESSIONS": "6",
                "AGENTKV_TRANSPORT_MODE": tmode,
                "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
                "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            }
            proc, logf = start_a800_server(
                args.model_path, args.gpus, args.port, tag, out_dir,
                enabled=True, extra_env=xenv_g, mem_frac=0.72, max_reqs=8, enable_radix=False,
            )
            try:
                m_entry = {}
                rm, rwm = eval_agentkv_suite(args.port, args.gpus, tag, out_dir, "m1m2", gt_tasks["m1m2"], rho=0.15, stk_med_ttft=stk_m1m2_t)
                rc, rwc = eval_agentkv_suite(args.port, args.gpus, tag, out_dir, "cb_stale", gt_tasks["cb_stale"], rho=0.15, stk_med_ttft=stk_cb_t)
                m_entry["m1m2"] = rm
                m_entry["cb_stale"] = rc
                (out_dir / f"rows_{tag}_m1m2.json").write_text(json.dumps(rwm, indent=2))
                (out_dir / f"rows_{tag}_cb_stale.json").write_text(json.dumps(rwc, indent=2))
                print(f"[{mname} A800 | Unified 256/pinned/k_batch GDN={tmode}] m1m2={rm['em']}% ({rm['med_ttft_ms']}ms) | cb={rc['em']}% ({rc['med_ttft_ms']}ms)", flush=True)

                if tmode == "meanfield":
                    rc8, rwc8 = eval_agentkv_chained_8turn(args.port, args.gpus, tag, out_dir, chains_20, stk_c8_t, stk_c8_tot)
                    m_entry["letta_8turn_20x8"] = rc8
                    (out_dir / f"rows_{tag}_letta8t.json").write_text(json.dumps(rwc8, indent=2))
                    print(f"[{mname} A800 | 8-Turn Chained Differential GDN=meanfield] {rc8}", flush=True)

                gdn_ab[tmode] = m_entry
                sum_path.write_text(json.dumps(summary, indent=2))
            finally:
                mab.stop_server(proc, logf, args.gpus)
                time.sleep(2)

    print(f"=== A800 STAGE 2 COMPLETE ON {mname} (GPU {args.gpus}) ===", flush=True)


if __name__ == "__main__":
    main()
