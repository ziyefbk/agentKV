# SPDX-License-Identifier: Apache-2.0
"""Stage-2 Adversarial-Audit All-Green Supplement on caotianci-202 (GPUs 4 & 6 ONLY):

1. Same-Target-Prompt `Live Stock + RadixCache` (`enable_radix=True`) strong baseline
   across `m1m2 (40)`, `cb_stale (41)`, `cb_clean (72)`, and `letta_8turn (20x8=160 turns)`,
   recording exact SGLang `meta_info.cached_tokens`, Turn-0 prefill ms, Turn-1 TTFT ms, and EM/F1.
2. Paired Clean-Edit (`cb_clean`, n=72) evaluation comparing `Live Stock + RadixCache` vs.
   `AgentKV (rho=0.15)`, `AgentKV (rho=0.00)`, and `AgentKV Auto-Gate (rho=0.15, min_diff=0.035)`.
3. Unified Production-Config (`stride=256, side_device=pinned_cpu, router=ZPA:k_batch, rho=0.15`)
   GDN State-Transport Ablation (`none`, `frozen`, `scalar`, `meanfield`) on Hybrid `Qwen3.5-9B`,
   PLUS 8-turn chained `save_as` verification under BOTH `gdn_none` AND differential `gdn_meanfield`
   (proving live multi-turn `LayerHistory.migrate_cold_span` in SGLang 0.5.17 with zero KeyErrors).
4. Controlled Left-Context Window (`left_ctx=0` vs `left_ctx=16`) ablation on `m1m2 (40)`.
5. True Open-Loop Poisson Scheduled-Arrival Concurrent QPS Benchmark (`N=60` reqs/rate x 5 rates
   = 300 reqs/mode across 16 pre-warmed ~12K sessions, `max_workers=96`), measuring full
   `total_ttft_ms = t_first_nonempty_token - t_scheduled_arrival` = `client_queue_ms + http_ttft_ms`,
   true empirical P50 / P95 / P99, <2.0s SLO goodput, AND live `nvidia-smi` GPU HBM usage (MiB)
   comparing `Live Stock + RadixCache` vs `AgentKV (pinned_cpu)`.
"""
import argparse
import concurrent.futures
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import gap_eval_utils as gu
from run_a800_g4_layer_ablation import build_gt_annotated_tasks
import run_mab_speed as sp
import run_memoryagentbench as mab
from run_step1_a800_g1 import load_cb_clean, parse_metrics_jsonl
from run_sys1_letta_202 import build_letta_8turn_chains, start_202_server
from transformers import AutoTokenizer


def timed_request_strict(port: int, data: dict, sched_t: float | None = None) -> dict:
    """Measure TTFT strictly to the first SSE chunk with non-empty text or completion_tokens >= 1,
    starting from scheduled arrival `sched_t` (decomposed into client_queue_ms + http_ttft_ms).
    """
    dispatch_t = time.perf_counter()
    origin_t = dispatch_t if sched_t is None else sched_t
    first_tok_t = None
    last = None
    with mab.http(port, "generate", data) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                break
            chunk = json.loads(body)
            assert "error" not in chunk, chunk
            meta = chunk.get("meta_info") or {}
            has_tok = bool(chunk.get("text", "")) or int(meta.get("completion_tokens", 0)) >= 1
            if first_tok_t is None and has_tok:
                first_tok_t = time.perf_counter()
            last = chunk
    end_t = time.perf_counter()
    assert last is not None
    ft = first_tok_t if first_tok_t is not None else end_t
    meta_last = last.get("meta_info") or {}
    return dict(
        generated=last.get("text", ""),
        total_ttft_ms=1000.0 * (ft - origin_t),
        client_queue_ms=1000.0 * max(0.0, dispatch_t - origin_t),
        http_ttft_ms=1000.0 * (ft - dispatch_t),
        e2e_ms=1000.0 * (end_t - origin_t),
        cached_tokens=int(meta_last.get("cached_tokens", 0)),
        prompt_tokens=len(data["input_ids"]),
    )


def pct_quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    w = pos - lo
    return sorted_vals[lo] * (1.0 - w) + sorted_vals[hi] * w


def gpu_hbm_mib(gpus: str) -> int:
    return int(mab.gpu_mem(str(gpus))[0])


def run_openloop_poisson_qps(
    port: int,
    gpus: str,
    items_16: list[dict],
    mode: str,
    out_dir: Path,
    qps_list=(0.5, 1.0, 2.0, 4.0, 6.0),
    n_reqs: int = 60,
):
    """Open-loop Poisson arrival benchmark across 16 pre-warmed ~12K sessions."""
    sp.flush_safe(port)
    hbm_before_prewarm = gpu_hbm_mib(gpus)
    sess_keys = []
    for i, row in enumerate(items_16):
        sk = f"olq_{mode}_s{i}"
        sess_keys.append(sk)
        if mode == "live_stock_radix":
            # Pre-warm Turn-0 into SGLang's live RadixCache so prefix P hits naturally!
            timed_request_strict(port, dict(
                input_ids=row["p"] + row["old"] + row["s"],
                rid=sk + "_o", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
        else:
            timed_request_strict(port, dict(
                input_ids=row["p"] + row["old"] + row["s"],
                extra_key=sk, rid=sk + "_o", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
    hbm_after_16sess = gpu_hbm_mib(gpus)

    results = {
        "_hbm_mib": {
            "before_prewarm_mib": hbm_before_prewarm,
            "after_16_sessions_mib": hbm_after_16sess,
            "delta_16_sessions_mib": hbm_after_16sess - hbm_before_prewarm,
        }
    }
    all_req_logs = {}

    for qps in qps_list:
        rng = random.Random(202600 + int(round(qps * 100)))
        offsets = []
        acc = 0.0
        for _ in range(n_reqs):
            acc += rng.expovariate(qps)
            offsets.append(acc)
        # Shift first arrival to t=0
        if offsets:
            t_shift = offsets[0]
            offsets = [x - t_shift for x in offsets]

        def _send(req_idx: int, sched_t: float):
            row = items_16[req_idx % len(items_16)]
            pref = row["p"] + row["new"]
            if mode == "live_stock_radix":
                o = timed_request_strict(port, dict(
                    input_ids=pref + row["s"] + row["q_ids"],
                    rid=f"olq_stkr_{qps}_{req_idx}", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=16),
                ), sched_t=sched_t)
            else:
                sk = sess_keys[req_idx % len(items_16)]
                erid = encode_metadata(
                    f"olq_zpa_{qps}_{req_idx}",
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
            arrival_process="poisson_open_loop",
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
            f"| HBM={peak_hbm}MiB",
            flush=True,
        )
    (out_dir / f"rows_openloop_qps_{mode}.json").write_text(json.dumps(all_req_logs, indent=2))
    return results


def eval_stock_radix_tasks(port: int, gpus: str, tasks: dict, chains_20: list[dict], out_dir: Path, mname: str) -> dict:
    """Evaluate same-target-prompt Live Stock + RadixCache (Turn-0 kept in RadixCache!)."""
    out = {"gpu_idle_hbm_mib": gpu_hbm_mib(gpus)}
    for tname, rows_in in tasks.items():
        rows = []
        for row in rows_in:
            sp.flush_safe(port)
            t0r = timed_request_strict(port, dict(
                input_ids=row["p"] + row["old"] + row["s"],
                rid=f"stkr_{tname}_{row['id']}_o", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
            # Do NOT flush before Turn 1: let RadixCache reuse prefix P naturally!
            res = timed_request_strict(port, dict(
                input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"],
                rid=f"stkr_{tname}_{row['id']}_e", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=32),
            ))
            em, f1 = gu.score_universal(res["generated"], row)
            rows.append(dict(
                id=row["id"], panel=row.get("panel", tname),
                p_len=len(row["p"]), total_tokens=res["prompt_tokens"],
                cached_tokens=res["cached_tokens"],
                t0_ttft_ms=round(t0r["total_ttft_ms"], 1),
                ttft_ms=round(res["total_ttft_ms"], 1),
                e2e_ms=round(res["e2e_ms"], 1),
                em=em, f1=round(f1, 2),
            ))
        rec = dict(
            n=len(rows),
            em=round(statistics.mean(r["em"] for r in rows), 2),
            f1=round(statistics.mean(r["f1"] for r in rows), 2),
            med_t0_ms=round(statistics.median(r["t0_ttft_ms"] for r in rows), 1),
            med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1),
            med_e2e_ms=round(statistics.median(r["e2e_ms"] for r in rows), 1),
            mean_cached_tokens=round(statistics.mean(r["cached_tokens"] for r in rows), 1),
            mean_prompt_tokens=round(statistics.mean(r["total_tokens"] for r in rows), 1),
            cache_hit_pct=round(100.0 * sum(r["cached_tokens"] for r in rows) / max(1, sum(r["total_tokens"] for r in rows)), 2),
        )
        out[tname] = rec
        (out_dir / f"rows_stock_radix_{tname}.json").write_text(json.dumps(rows, indent=2))
        print(
            f"[{mname} | Stock+Radix | {tname:8s}] EM={rec['em']:6.2f}% F1={rec['f1']:6.2f} "
            f"| T0={rec['med_t0_ms']:6.1f}ms T1_TTFT={rec['med_ttft_ms']:6.1f}ms "
            f"| RadixHit={rec['mean_cached_tokens']:.0f}/{rec['mean_prompt_tokens']:.0f} ({rec['cache_hit_pct']}%)",
            flush=True,
        )

    # Chained 8-turn Letta on exact same mutated target prompts with RadixCache active across turns
    by_turn = {str(t): [] for t in range(1, 9)}
    c_rows = []
    for ch in chains_20:
        sp.flush_safe(port)
        t0r = timed_request_strict(port, dict(
            input_ids=ch["p"] + ch["e0"] + ch["s"],
            rid=f"stkr_c8_{ch['id']}_t0", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        ))
        chain_sum_ms = t0r["e2e_ms"]
        for td in ch["turns"]:
            t = td["turn"]
            res = timed_request_strict(port, dict(
                input_ids=ch["p"] + td["e_ids"] + ch["s"] + ch["q_ids"],
                rid=f"stkr_c8_{ch['id']}_t{t}", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=24),
            ))
            chain_sum_ms += res["e2e_ms"]
            em, f1 = gu.score_universal(res["generated"], dict(
                answers=td["answers"], stale=td["stale"], options=td["options"], kind="cb"
            ))
            by_turn[str(t)].append(em)
            c_rows.append(dict(
                id=ch["id"], turn=t, em=em, f1=round(f1, 2),
                ttft_ms=round(res["total_ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1),
                cached_tokens=res["cached_tokens"], prompt_tokens=res["prompt_tokens"],
                t0_e2e_ms=round(t0r["e2e_ms"], 1) if t == 1 else 0.0,
                chain_total_e2e_ms=round(chain_sum_ms, 1) if t == 8 else 0.0,
            ))
    chain_totals = [r["chain_total_e2e_ms"] for r in c_rows if r["turn"] == 8]
    out["letta_8turn_20x8"] = dict(
        n_turns=len(c_rows),
        n_chains=len(chains_20),
        overall_em=round(statistics.mean(r["em"] for r in c_rows), 2),
        turn8_em=round(statistics.mean(by_turn["8"]), 2),
        turn_em={k: round(statistics.mean(v), 2) for k, v in by_turn.items()},
        med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in c_rows), 1),
        med_chain_total_with_t0_ms=round(statistics.median(chain_totals), 1),
        mean_cached_tokens=round(statistics.mean(r["cached_tokens"] for r in c_rows), 1),
        cache_hit_pct=round(100.0 * sum(r["cached_tokens"] for r in c_rows) / max(1, sum(r["prompt_tokens"] for r in c_rows)), 2),
    )
    (out_dir / "rows_stock_radix_letta8t.json").write_text(json.dumps(c_rows, indent=2))
    print(
        f"[{mname} | Stock+Radix | Letta-8T] EM={out['letta_8turn_20x8']['overall_em']}% "
        f"| T1..8 med_TTFT={out['letta_8turn_20x8']['med_ttft_ms']}ms "
        f"| 8-Turn+T0 total={out['letta_8turn_20x8']['med_chain_total_with_t0_ms']}ms",
        flush=True,
    )
    return out


def eval_agentkv_suite(
    port: int,
    gpus: str,
    tag: str,
    out_dir: Path,
    tname: str,
    rows_in: list[dict],
    rho: float = 0.15,
    min_diff: float = 0.0,
    left_ctx: int = 0,
    stk_med_ttft: float = 1000.0,
) -> tuple[dict, list[dict]]:
    rows = []
    for row in rows_in:
        sp.flush_safe(port)
        sess = f"{tag}_{tname}_{row['id']}_r{int(rho*100)}_lc{left_ctx}_md{int(min_diff*1000)}"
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
        if min_diff > 0.0:
            meta["min_diff"] = min_diff
        if left_ctx > 0:
            meta["left_ctx"] = left_ctx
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
        r["realized_total_recomp_pct"] = round(100.0 * max(0.0, 1.0 - sp_tok / max(1, r["total_tokens"])), 2)
        r["router_ms"] = float(pl.get("router_ms", 0.0))
        r["n_hot"] = int(pl.get("n_hot", 0))
        r["hot_blocks"] = pl.get("hot_blocks", [])
        r["max_diff"] = float(pl.get("max_diff", -1.0))

    med_t = statistics.median(r["ttft_ms"] for r in rows)
    rec = dict(
        n=len(rows),
        em=round(statistics.mean(r["em"] for r in rows), 2),
        f1=round(statistics.mean(r["f1"] for r in rows), 2),
        med_t0_ms=round(statistics.median(r["t0_ttft_ms"] for r in rows), 1),
        med_ttft_ms=round(med_t, 1),
        ttft_speedup_vs_stock_radix=round(stk_med_ttft / max(0.1, med_t), 2),
        med_router_ms=round(statistics.median(r["router_ms"] for r in rows), 2),
        mean_realized_suffix_recomp_pct=round(statistics.mean(r["realized_suffix_recomp_pct"] for r in rows), 2),
        mean_realized_total_recomp_pct=round(statistics.mean(r["realized_total_recomp_pct"] for r in rows), 2),
        gpu_hbm_mib=gpu_hbm_mib(gpus),
    )
    if saved:
        sv_vals = list(saved.values())
        rec["mean_gpu_kv_bytes"] = round(statistics.mean(float(v.get("gpu_kv_bytes", 0)) for v in sv_vals), 1)
        rec["mean_gpu_gdn_bytes"] = round(statistics.mean(float(v.get("gpu_gdn_bytes", 0)) for v in sv_vals), 1)
        rec["mean_cpu_kv_mib"] = round(statistics.mean(float(v.get("cpu_kv_bytes", 0)) for v in sv_vals) / (1024**2), 2)
        rec["mean_cpu_gdn_mib"] = round(statistics.mean(float(v.get("cpu_gdn_bytes", 0)) for v in sv_vals) / (1024**2), 2)

    m1_rows = [r for r in rows if str(r["panel"]).startswith("M1")]
    m2_rows = [r for r in rows if str(r["panel"]).startswith("M2")]
    if m1_rows and m2_rows:
        rec["m1_em"] = round(statistics.mean(r["em"] for r in m1_rows), 2)
        rec["m2_em"] = round(statistics.mean(r["em"] for r in m2_rows), 2)
        m1_recs, cal_recs, far_recs = [], [], []
        for r in m1_rows:
            hot = set(r["hot_blocks"])
            gt_a = set(r["gt_all"])
            gt_c = set(r["gt_caller"])
            gt_f = {b for b in gt_a if b >= 15}
            if gt_a:
                m1_recs.append(100.0 * len(gt_a & hot) / len(gt_a))
            if gt_c:
                cal_recs.append(100.0 * len(gt_c & hot) / len(gt_c))
            if gt_f:
                far_recs.append(100.0 * len(gt_f & hot) / len(gt_f))
        if m1_recs:
            rec["m1_gt_recall_pct"] = round(statistics.mean(m1_recs), 2)
        if cal_recs:
            rec["m1_caller_recall_pct"] = round(statistics.mean(cal_recs), 2)
        if far_recs:
            rec["m1_far_recall_pct"] = round(statistics.mean(far_recs), 2)
    return rec, rows


def eval_agentkv_chained_8turn(
    port: int, gpus: str, tag: str, out_dir: Path, chains_20: list[dict], stk_med_ttft: float, stk_chain_ms: float
) -> tuple[dict, list[dict]]:
    by_turn = {str(t): [] for t in range(1, 9)}
    c_rows = []
    for ch in chains_20:
        sp.flush_safe(port)
        prev_sess = f"{tag}_c8_{ch['id']}_s0"
        t0r = timed_request_strict(port, dict(
            input_ids=ch["p"] + ch["e0"] + ch["s"],
            extra_key=prev_sess, rid=prev_sess + "_o", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        ))
        chain_sum_ms = t0r["e2e_ms"]
        for td in ch["turns"]:
            t = td["turn"]
            next_sess = f"{tag}_c8_{ch['id']}_s{t}"
            pref = ch["p"] + td["e_ids"]
            body = pref + ch["s"]
            meta = dict(suffix_start=len(pref), suffix_length=len(ch["s"]), repair_token_spans=[], top_frac=0.15)
            if t < 8:
                meta["save_as"] = next_sess
                meta["save_len"] = len(body)
            erid = encode_metadata(f"{tag}_c8_{ch['id']}_t{t}", meta)
            res = timed_request_strict(port, dict(
                input_ids=body + ch["q_ids"],
                extra_key=prev_sess, rid=erid, stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=24),
            ))
            chain_sum_ms += res["e2e_ms"]
            em, f1 = gu.score_universal(res["generated"], dict(
                answers=td["answers"], stale=td["stale"], options=td["options"], kind="cb"
            ))
            by_turn[str(t)].append(em)
            c_rows.append(dict(
                id=ch["id"], turn=t, erid=erid, em=em, f1=round(f1, 2),
                ttft_ms=round(res["total_ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1),
                t0_e2e_ms=round(t0r["e2e_ms"], 1) if t == 1 else 0.0,
                chain_total_e2e_ms=round(chain_sum_ms, 1) if t == 8 else 0.0,
            ))
            prev_sess = next_sess
    chain_totals = [r["chain_total_e2e_ms"] for r in c_rows if r["turn"] == 8]
    med_t = statistics.median(r["ttft_ms"] for r in c_rows)
    med_ch = statistics.median(chain_totals)
    rec = dict(
        n_turns=len(c_rows),
        n_chains=len(chains_20),
        overall_em=round(statistics.mean(r["em"] for r in c_rows), 2),
        turn8_em=round(statistics.mean(by_turn["8"]), 2),
        turn_em={k: round(statistics.mean(v), 2) for k, v in by_turn.items()},
        med_ttft_ms=round(med_t, 1),
        ttft_speedup_vs_stock_radix=round(stk_med_ttft / max(0.1, med_t), 2),
        med_chain_total_with_t0_ms=round(med_ch, 1),
        chain_total_speedup_with_t0=round(stk_chain_ms / max(0.1, med_ch), 2),
        gpu_hbm_mib=gpu_hbm_mib(gpus),
    )
    return rec, c_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    assert str(args.gpus) in ("4", "6"), f"STRICT SAFETY: Only idle GPUs 4 or 6 authorized, got {args.gpus}"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_stage2.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    mkind = mab._detect_model_kind(args.model_path)
    mname = Path(args.model_path).name
    summary["model"] = mname
    summary["model_kind"] = mkind
    summary["gpu_index"] = str(args.gpus)

    gt_tasks = build_gt_annotated_tasks(tok, 256)
    cb_clean_items = load_cb_clean(tok)
    chains_all = build_letta_8turn_chains(tok)
    chains_20 = chains_all[:20]  # 10 M1 + 10 M2 balanced chains -> 160 turns
    m1_20 = [c for c in chains_all if str(c["panel"]).startswith("M1")][:10]
    m2_20 = [c for c in chains_all if str(c["panel"]).startswith("M2")][:10]
    if len(m1_20) + len(m2_20) == 20:
        chains_20 = m1_20 + m2_20
    qps_items_16 = gt_tasks["m1m2"][:16]

    stock_tasks = {"m1m2": gt_tasks["m1m2"], "cb_stale": gt_tasks["cb_stale"], "cb_clean": cb_clean_items}

    # -------------------------------------------------------------------------
    # Phase 1: Same-Prompt Live Stock + RadixCache (enable_radix=True) + Open-Loop QPS
    # -------------------------------------------------------------------------
    if "stock_radix" not in summary or "openloop_qps_stock_radix" not in summary:
        proc, logf = start_202_server(
            args.model_path, args.gpus, args.port, "s2_stock_radix", out_dir,
            enabled=False, extra_env={"AGENTKV_SIDE_SESSIONS": "18"}, enable_radix=True,
        )
        try:
            w = gt_tasks["m1m2"][0]
            timed_request_strict(args.port, dict(
                input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"],
                rid="wu_stkr", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8),
            ))
            if "stock_radix" not in summary:
                summary["stock_radix"] = eval_stock_radix_tasks(
                    args.port, args.gpus, stock_tasks, chains_20, out_dir, mname
                )
                sum_path.write_text(json.dumps(summary, indent=2))
            if "openloop_qps_stock_radix" not in summary:
                print(f"=== {mname} Open-Loop Poisson QPS: live_stock_radix ===", flush=True)
                summary["openloop_qps_stock_radix"] = run_openloop_poisson_qps(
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

    # -------------------------------------------------------------------------
    # Phase 2: Unified Production AgentKV (stride=256, pinned_cpu, ZPA:k_batch, none)
    # -------------------------------------------------------------------------
    if "agentkv_unified_none" not in summary or "openloop_qps_agentkv" not in summary:
        xenv_u = {
            "AGENTKV_STRIDE": "256",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_SIDE_SESSIONS": "18",
            "AGENTKV_TRANSPORT_MODE": "none",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        }
        proc, logf = start_202_server(
            args.model_path, args.gpus, args.port, "s2_zpak_none", out_dir,
            enabled=True, extra_env=xenv_u, enable_radix=False,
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
                rec_m, rows_m = eval_agentkv_suite(args.port, args.gpus, "s2_zpak_none", out_dir, "m1m2", gt_tasks["m1m2"], rho=0.15, left_ctx=0, stk_med_ttft=stk_m1m2_t)
                u_res["m1m2_lc0"] = rec_m
                (out_dir / "rows_zpak_none_m1m2_lc0.json").write_text(json.dumps(rows_m, indent=2))
                print(f"[{mname} | ZPA-K none 256/pinned | m1m2 lc=0] {rec_m}", flush=True)

                rec_mlc, rows_mlc = eval_agentkv_suite(args.port, args.gpus, "s2_zpak_none", out_dir, "m1m2", gt_tasks["m1m2"], rho=0.15, left_ctx=16, stk_med_ttft=stk_m1m2_t)
                u_res["m1m2_lc16"] = rec_mlc
                (out_dir / "rows_zpak_none_m1m2_lc16.json").write_text(json.dumps(rows_mlc, indent=2))
                print(f"[{mname} | ZPA-K none 256/pinned | m1m2 lc=16] {rec_mlc}", flush=True)

                rec_cb, rows_cb = eval_agentkv_suite(args.port, args.gpus, "s2_zpak_none", out_dir, "cb_stale", gt_tasks["cb_stale"], rho=0.15, stk_med_ttft=stk_cb_t)
                u_res["cb_stale"] = rec_cb
                (out_dir / "rows_zpak_none_cb_stale.json").write_text(json.dumps(rows_cb, indent=2))
                print(f"[{mname} | ZPA-K none 256/pinned | cb_stale] {rec_cb}", flush=True)

                stk_cln_t = summary["stock_radix"]["cb_clean"]["med_ttft_ms"]
                for cname, r_v, md_v in [("cb_clean_rho15", 0.15, 0.0), ("cb_clean_rho00", 0.00, 0.0), ("cb_clean_autogate", 0.15, 0.035)]:
                    rc, rws = eval_agentkv_suite(args.port, args.gpus, "s2_zpak_none", out_dir, cname, cb_clean_items, rho=r_v, min_diff=md_v, stk_med_ttft=stk_cln_t)
                    u_res[cname] = rc
                    (out_dir / f"rows_zpak_{cname}.json").write_text(json.dumps(rws, indent=2))
                    print(f"[{mname} | ZPA-K | {cname}] {rc}", flush=True)

                rec_c8, rows_c8 = eval_agentkv_chained_8turn(args.port, args.gpus, "s2_zpak_none", out_dir, chains_20, stk_c8_t, stk_c8_tot)
                u_res["letta_8turn_20x8"] = rec_c8
                (out_dir / "rows_zpak_none_letta8t.json").write_text(json.dumps(rows_c8, indent=2))
                print(f"[{mname} | ZPA-K none 256/pinned | Letta-8T] {rec_c8}", flush=True)

                summary["agentkv_unified_none"] = u_res
                sum_path.write_text(json.dumps(summary, indent=2))

            if "openloop_qps_agentkv" not in summary:
                print(f"=== {mname} Open-Loop Poisson QPS: agentkv_zpak ===", flush=True)
                summary["openloop_qps_agentkv"] = run_openloop_poisson_qps(
                    args.port, args.gpus, qps_items_16, "agentkv_zpak", out_dir
                )
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)
            time.sleep(2)

    # -------------------------------------------------------------------------
    # Phase 3 (Hybrid Qwen3.5-9B ONLY): Unified 256/pinned_cpu/ZPA:k_batch GDN Operator
    # Ablation (frozen, scalar, meanfield) + 8-Turn Chained Differential save_as (meanfield)
    # -------------------------------------------------------------------------
    if mkind == "hybrid":
        gdn_ab = summary.setdefault("unified_gdn_ablation_256_pinned_kbatch", {})
        gdn_ab["none"] = {
            "m1m2": summary["agentkv_unified_none"]["m1m2_lc0"],
            "cb_stale": summary["agentkv_unified_none"]["cb_stale"],
            "letta_8turn_20x8": summary["agentkv_unified_none"]["letta_8turn_20x8"],
        }
        sum_path.write_text(json.dumps(summary, indent=2))

        for tmode in ("frozen", "scalar", "meanfield"):
            if tmode in gdn_ab:
                continue
            tag = f"s2_gdn_{tmode}"
            xenv_g = {
                "AGENTKV_STRIDE": "256",
                "AGENTKV_SIDE_DEVICE": "pinned_cpu",
                "AGENTKV_SIDE_SESSIONS": "6",
                "AGENTKV_TRANSPORT_MODE": tmode,
                "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
                "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            }
            proc, logf = start_202_server(
                args.model_path, args.gpus, args.port, tag, out_dir,
                enabled=True, extra_env=xenv_g, enable_radix=False,
            )
            try:
                m_entry = {}
                rm, rwm = eval_agentkv_suite(args.port, args.gpus, tag, out_dir, "m1m2", gt_tasks["m1m2"], rho=0.15, stk_med_ttft=stk_m1m2_t)
                rc, rwc = eval_agentkv_suite(args.port, args.gpus, tag, out_dir, "cb_stale", gt_tasks["cb_stale"], rho=0.15, stk_med_ttft=stk_cb_t)
                m_entry["m1m2"] = rm
                m_entry["cb_stale"] = rc
                (out_dir / f"rows_{tag}_m1m2.json").write_text(json.dumps(rwm, indent=2))
                (out_dir / f"rows_{tag}_cb_stale.json").write_text(json.dumps(rwc, indent=2))
                print(f"[{mname} | Unified 256/pinned/k_batch GDN={tmode}] m1m2={rm['em']}% ({rm['med_ttft_ms']}ms) | cb={rc['em']}% ({rc['med_ttft_ms']}ms)", flush=True)

                if tmode == "meanfield":
                    rc8, rwc8 = eval_agentkv_chained_8turn(args.port, args.gpus, tag, out_dir, chains_20, stk_c8_t, stk_c8_tot)
                    m_entry["letta_8turn_20x8"] = rc8
                    (out_dir / f"rows_{tag}_letta8t.json").write_text(json.dumps(rwc8, indent=2))
                    print(f"[{mname} | 8-Turn Chained Differential GDN=meanfield] {rc8}", flush=True)

                gdn_ab[tmode] = m_entry
                sum_path.write_text(json.dumps(summary, indent=2))
            finally:
                mab.stop_server(proc, logf, args.gpus)
                time.sleep(2)

    print(f"=== STAGE 2 COMPLETE ON {mname} (GPU {args.gpus}) ===", flush=True)


if __name__ == "__main__":
    main()
