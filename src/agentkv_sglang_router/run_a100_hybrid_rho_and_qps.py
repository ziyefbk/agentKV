# SPDX-License-Identifier: Apache-2.0
"""GPU 5 (Hybrid Qwen3.5-9B on A100-40GB):
  Part A: Same-hardware A100 7-point rho Pareto curve (0..30%) on m1m2 (40), cb_stale (41), lme_ms (133)
          + stride in {64, 256, 512} x side_device in {gpu, pinned_cpu} memory/latency matrix + live_stock!
  Part B: Online concurrent QPS serving throughput sweep (QPS = 0.5, 1.0, 2.0, 4.0, 6.0 req/s)
          comparing Live Stock vs AgentKV (ZPA-K 15% + gdn_none, pinned_cpu).
"""
import os
import argparse, concurrent.futures, json, statistics, sys, time
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_live_pdrc_eval as live_ev
from run_step1_a800_g1 import parse_metrics_jsonl
from run_sys1_letta_202 import start_202_server
from transformers import AutoTokenizer


def run_qps_sweep(port, items_8, mode, qps_list=(0.5, 1.0, 2.0, 4.0, 6.0), n_reqs=24):
    """Paced concurrent arrival sweep on 8 pre-warmed ~12K sessions."""
    sp.flush_safe(port)
    sess_keys = []
    if mode != "live_stock":
        for i, row in enumerate(items_8):
            sk = f"qps_{mode}_s{i}"
            sess_keys.append(sk)
            sp.timed_request(port, dict(
                input_ids=row["p"] + row["old"] + row["s"], extra_key=sk, rid=sk + "_o", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
    results = {}
    for qps in qps_list:
        def _send(req_idx):
            row = items_8[req_idx % len(items_8)]
            pref = row["p"] + row["new"]
            if mode == "live_stock":
                return sp.timed_request(port, dict(
                    input_ids=pref + row["s"] + row["q_ids"],
                    rid=f"qps_stk_{qps}_{req_idx}", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=16),
                ))
            sk = sess_keys[req_idx % len(items_8)]
            erid = encode_metadata(
                f"qps_zpa_{qps}_{req_idx}",
                dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15),
            )
            return sp.timed_request(port, dict(
                input_ids=pref + row["s"] + row["q_ids"], extra_key=sk, rid=erid, stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=16),
            ))

        t0_wall = time.perf_counter()
        futs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for r_i in range(n_reqs):
                target = t0_wall + r_i / qps
                now = time.perf_counter()
                if target > now:
                    time.sleep(target - now)
                futs.append(ex.submit(_send, r_i))
            outs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0_wall
        ttfts = sorted(o["ttft_ms"] for o in outs)
        e2es = sorted(o["e2e_ms"] for o in outs)
        results[str(qps)] = dict(
            qps_target=qps, n_reqs=n_reqs,
            achieved_rps=round(n_reqs / max(0.01, wall_s), 2),
            mean_ttft_ms=round(statistics.mean(ttfts), 1),
            p50_ttft_ms=round(ttfts[len(ttfts) // 2], 1),
            p99_ttft_ms=round(ttfts[min(len(ttfts) - 1, int(0.99 * len(ttfts)))], 1),
            p50_e2e_ms=round(e2es[len(e2es) // 2], 1),
        )
        print(f"  [QPS={qps:3.1f} | {mode:11s}] achieved={results[str(qps)]['achieved_rps']:4.2f} req/s | P50_TTFT={results[str(qps)]['p50_ttft_ms']:6.1f}ms | P99_TTFT={results[str(qps)]['p99_ttft_ms']:6.1f}ms", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B"))
    ap.add_argument("--gpus", default="5")
    ap.add_argument("--port", type=int, default=31615)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a100_complete/g5_hybrid9b_rho_qps")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_g5_hybrid9b.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {
        "live_stock": {}, "rho_curve": {}, "stride_device": {}, "qps_curve": {}
    }

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    all_tasks = live_ev.load_tasks(tok)
    rhos = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    # 1. live_stock + Stock QPS curve
    if any(t not in summary["live_stock"] for t in ("m1m2", "cb_stale", "lme_ms")) or "live_stock" not in summary["qps_curve"]:
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "h9b_stock", out_dir, False, {})
        try:
            for tname in ("m1m2", "cb_stale", "lme_ms"):
                if tname in summary["live_stock"]:
                    continue
                rows, t0_l = [], []
                for row in all_tasks[tname]:
                    sp.flush_safe(args.port)
                    t0r = sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], rid=f"hstk_{tname}_{row['id']}_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    t0_l.append(round(t0r["ttft_ms"], 1))
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(input_ids=row["p"]+row["new"]+row["s"]+row["q_ids"], rid=f"hstk_{tname}_{row['id']}_e", stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = live_ev.score_row(res["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = dict(n=len(rows), em=round(statistics.mean(x["em"] for x in rows), 2), f1=round(statistics.mean(x["f1"] for x in rows), 2),
                           med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rows), 1), med_t0_ms=round(statistics.median(t0_l), 1))
                summary["live_stock"][tname] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Hybrid9B A100 Stock | {tname:8s}] EM={rec['em']}% F1={rec['f1']} | T0={rec['med_t0_ms']}ms | TTFT={rec['med_ttft_ms']}ms", flush=True)
            if "live_stock" not in summary["qps_curve"]:
                print("=== Hybrid9B A100 QPS Sweep: live_stock ===", flush=True)
                summary["qps_curve"]["live_stock"] = run_qps_sweep(args.port, all_tasks["m1m2"][:8], "live_stock")
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 2. 7-point rho curve (stride=256, pinned_cpu — 0 MB GPU HBM!) + AgentKV QPS curve
    if any(t not in summary["rho_curve"] for t in ("m1m2", "cb_stale", "lme_ms")) or "agentkv_zpak" not in summary["qps_curve"]:
        xenv = {"AGENTKV_STRIDE": "256", "AGENTKV_SIDE_DEVICE": "pinned_cpu", "AGENTKV_SIDE_SESSIONS": "10", "AGENTKV_TRANSPORT_MODE": "none", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "h9b_s256_cpu", out_dir, True, xenv)
        try:
            for tname in ("m1m2", "cb_stale", "lme_ms"):
                if tname in summary["rho_curve"]:
                    continue
                rows_by = {f"{r:.2f}": [] for r in rhos}
                t0_l, t0_rids = [], []
                for row in all_tasks[tname]:
                    sp.flush_safe(args.port)
                    sess = f"hrho_{tname}_{row['id']}"
                    t0r = sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    t0_l.append(round(t0r["ttft_ms"], 1))
                    t0_rids.append(sess+"_o")
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    for rho in rhos:
                        erid = encode_metadata(f"{sess}_r{int(round(rho*100))}", dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho))
                        res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                        em, f1 = live_ev.score_row(res["generated"], row)
                        rows_by[f"{rho:.2f}"].append(dict(id=row["id"], erid=erid, s_len=s_len, em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, splices, saved = parse_metrics_jsonl(out_dir / "h9b_s256_cpu.jsonl")
                stk_t = summary["live_stock"][tname]["med_ttft_ms"]
                summary["rho_curve"][tname] = {}
                for rho in rhos:
                    rk = f"{rho:.2f}"
                    rr = rows_by[rk]
                    med_t = statistics.median(x["ttft_ms"] for x in rr)
                    r_ms = [float(plans.get(x["erid"], {}).get("router_ms", 0.0)) for x in rr]
                    recomp = [max(0.0, 1.0 - splices.get(x["erid"], 0) / max(1, x["s_len"])) for x in rr]
                    rec = dict(n=len(rr), em=round(statistics.mean(x["em"] for x in rr), 2), f1=round(statistics.mean(x["f1"] for x in rr), 2),
                               med_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                               med_t0_ms=round(statistics.median(t0_l), 1), med_router_ms=round(statistics.median(r_ms), 2),
                               mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2))
                    summary["rho_curve"][tname][rk] = rec
                    print(f"[Hybrid9B A100 rho={rk} | {tname:8s}] EM={rec['em']:6.2f}% F1={rec['f1']:5.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x) | router={rec['med_router_ms']}ms | recomp={rec['mean_realized_recomp_pct']}%", flush=True)
                if tname in ("m1m2", "cb_stale"):
                    summary["stride_device"].setdefault("s256_cpu", {})[tname] = summary["rho_curve"][tname]["0.15"]
                sum_path.write_text(json.dumps(summary, indent=2))
            if "agentkv_zpak" not in summary["qps_curve"]:
                print("=== Hybrid9B A100 QPS Sweep: agentkv_zpak ===", flush=True)
                summary["qps_curve"]["agentkv_zpak"] = run_qps_sweep(args.port, all_tasks["m1m2"][:8], "agentkv_zpak")
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 3. Stride=64/256/512 x gpu on m1m2 + cb_stale (A100 same-hardware)
    for tag, stride_s, sdev in [("s64_gpu", "64", "gpu"), ("s256_gpu", "256", "gpu"), ("s512_gpu", "512", "gpu")]:
        if tag in summary["stride_device"] and all(t in summary["stride_device"][tag] for t in ("m1m2", "cb_stale")):
            continue
        xenv = {"AGENTKV_STRIDE": stride_s, "AGENTKV_SIDE_DEVICE": sdev, "AGENTKV_SIDE_SESSIONS": "2", "AGENTKV_TRANSPORT_MODE": "none", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, f"h9b_{tag}", out_dir, True, xenv)
        try:
            summary["stride_device"].setdefault(tag, {})
            for tname in ("m1m2", "cb_stale"):
                rows, t0_l = [], []
                for row in all_tasks[tname]:
                    sp.flush_safe(args.port)
                    sess = f"hstr_{tag}_{tname}_{row['id']}"
                    t0r = sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    t0_l.append(round(t0r["ttft_ms"], 1))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = live_ev.score_row(res["generated"], row)
                    rows.append(dict(id=row["id"], erid=erid, s_len=len(row["s"]), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, _, _ = parse_metrics_jsonl(out_dir / f"h9b_{tag}.jsonl")
                stk_t = summary["live_stock"][tname]["med_ttft_ms"]
                med_t = statistics.median(x["ttft_ms"] for x in rows)
                r_ms = [float(plans.get(x["erid"], {}).get("router_ms", 0.0)) for x in rows]
                rec = dict(n=len(rows), em=round(statistics.mean(x["em"] for x in rows), 2), med_t0_ms=round(statistics.median(t0_l), 1),
                           med_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2), med_router_ms=round(statistics.median(r_ms), 2))
                summary["stride_device"][tag][tname] = rec
                print(f"[Hybrid9B A100 {tag:8s} | {tname:8s}] EM={rec['em']}% | T0={rec['med_t0_ms']}ms | TTFT={rec['med_ttft_ms']}ms ({rec['ttft_speedup']}x) | router={rec['med_router_ms']}ms", flush=True)
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print("G5_HYBRID9B_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
