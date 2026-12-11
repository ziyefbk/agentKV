# SPDX-License-Identifier: Apache-2.0
"""GPUs 6 & 7 (Dense Qwen3-8B & Hybrid Qwen3.5-9B on A100-40GB):
  Official LongBench (2wikimqa=100, musique=100, repobench-p=100 = 300 items) unified under ZPA-K + gdn_none
  comparing Live Stock, Live AgentKVShift (gamma=1), Live SCR (0%), and AgentKV (ZPA-K 15% + gdn_none)!
  Optionally also runs the Online Concurrent QPS Serving Throughput Sweep (--with-qps).
"""
import argparse, json, statistics, sys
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
from run_a100_hybrid_rho_and_qps import run_qps_sweep
import gap_eval_utils as gu
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--with-qps", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_longbench.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {
        "model": Path(args.model_path).name, "longbench": {}, "qps_curve": {}
    }

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model_kind = mab._detect_model_kind(args.model_path)
    mname_disp = Path(args.model_path).name
    lb_tasks = gu.load_longbench_universal(tok, n_per_task=100)
    for t in lb_tasks:
        summary["longbench"].setdefault(t, {})
    m1m2_8 = live_ev.load_tasks(tok)["m1m2"][:8] if args.with_qps else []
    print(f"=== LongBench ({mname_disp}, {model_kind}) on GPU {args.gpus}: { {k: len(v) for k, v in lb_tasks.items()} } ===", flush=True)

    # 1. live_stock (+ Stock QPS if requested)
    if any("live_stock" not in summary["longbench"][t] for t in lb_tasks) or (args.with_qps and "live_stock" not in summary["qps_curve"]):
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "lb_stock", out_dir, False, {})
        try:
            for tname, items in lb_tasks.items():
                if "live_stock" in summary["longbench"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"],
                        rid=f"lbstk_{tname}_{row['id']}", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=max_new),
                    ))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = dict(n=len(rows), em=round(statistics.mean(r["em"] for r in rows), 2), f1=round(statistics.mean(r["f1"] for r in rows), 2),
                           med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1), ttft_speedup=1.00)
                summary["longbench"][tname]["live_stock"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | LongBench {tname:11s} | live_stock  ] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
            if args.with_qps and "live_stock" not in summary["qps_curve"]:
                print(f"=== {mname_disp} A100 QPS Sweep: live_stock ===", flush=True)
                summary["qps_curve"]["live_stock"] = run_qps_sweep(args.port, m1m2_8, "live_stock")
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 2. live_agentkvshift
    if any("live_agentkvshift" not in summary["longbench"][t] for t in lb_tasks):
        if model_kind == "hybrid":
            xenv_sh = {"AGENTKV_STRIDE": "64", "AGENTKV_PDRC_STRIDE": "1024", "AGENTKV_PDRC_PROBE": "64", "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2"}
        else:
            xenv_sh = {"AGENTKV_STRIDE": "256", "AGENTKV_PDRC_STRIDE": "512", "AGENTKV_PDRC_PROBE": "16", "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "lb_shift", out_dir, True, xenv_sh)
        try:
            for tname, items in lb_tasks.items():
                if "live_agentkvshift" in summary["longbench"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"lbshf_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                stk_t = summary["longbench"][tname]["live_stock"]["med_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                rec = dict(n=len(rows), em=round(statistics.mean(r["em"] for r in rows), 2), f1=round(statistics.mean(r["f1"] for r in rows), 2),
                           med_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2))
                summary["longbench"][tname]["live_agentkvshift"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | LongBench {tname:11s} | agentkvshift] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 3. Single ZPA:k_batch server -> TRUE live_scr (0%) + agentkv_zpak (15% + gdn_none) (+ QPS if requested)
    need_zpa = any(m not in summary["longbench"][t] for t in lb_tasks for m in ("live_scr", "agentkv_zpak")) or (args.with_qps and "agentkv_zpak" not in summary["qps_curve"])
    if need_zpa:
        xenv_zpa = {"AGENTKV_STRIDE": "256", "AGENTKV_SIDE_DEVICE": "pinned_cpu", "AGENTKV_SIDE_SESSIONS": "10", "AGENTKV_TRANSPORT_MODE": "none", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "lb_zpak", out_dir, True, xenv_zpa)
        try:
            for tname, items in lb_tasks.items():
                if "live_scr" in summary["longbench"][tname] and "agentkv_zpak" in summary["longbench"][tname]:
                    continue
                rows_by = {"live_scr": [], "agentkv_zpak": []}
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"lbzpa_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    for mkey, rho in [("live_scr", 0.00), ("agentkv_zpak", 0.15)]:
                        erid = encode_metadata(f"{sess}_{mkey}", dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho))
                        res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                        em, f1 = gu.score_universal(res["generated"], row)
                        rows_by[mkey].append(dict(id=row["id"], erid=erid, s_len=s_len, em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, splices, _ = parse_metrics_jsonl(out_dir / "lb_zpak.jsonl")
                stk_t = summary["longbench"][tname]["live_stock"]["med_ttft_ms"]
                for mkey, rows in rows_by.items():
                    med_t = statistics.median(r["ttft_ms"] for r in rows)
                    r_ms = [float(plans.get(r["erid"], {}).get("router_ms", 0.0)) for r in rows]
                    recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                    rec = dict(n=len(rows), em=round(statistics.mean(r["em"] for r in rows), 2), f1=round(statistics.mean(r["f1"] for r in rows), 2),
                               med_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                               med_router_ms=round(statistics.median(r_ms), 2), mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2))
                    summary["longbench"][tname][mkey] = rec
                    print(f"[{mname_disp} | LongBench {tname:11s} | {mkey:12s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x) | recomp={rec['mean_realized_recomp_pct']}%", flush=True)
                sum_path.write_text(json.dumps(summary, indent=2))
            if args.with_qps and "agentkv_zpak" not in summary["qps_curve"]:
                print(f"=== {mname_disp} A100 QPS Sweep: agentkv_zpak ===", flush=True)
                summary["qps_curve"]["agentkv_zpak"] = run_qps_sweep(args.port, m1m2_8, "agentkv_zpak")
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print(f"LONGBENCH_ALL_DONE ({mname_disp})", flush=True)


if __name__ == "__main__":
    main()
