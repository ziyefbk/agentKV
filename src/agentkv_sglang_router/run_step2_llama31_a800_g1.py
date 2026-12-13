# SPDX-License-Identifier: Apache-2.0
"""Step 2 on A800-80G GPU 1 ONLY: Cross-Family Non-Qwen Evaluation on Meta Llama-3.1-8B-Instruct!
In 3 single server launches (live_stock, live_agentkvshift, and ZPA:k_batch covering SCR 0% + ZPA-K 15% + 7-pt rho curve),
evaluates Llama-3.1-8B-Instruct across ALL 7 benchmarks:
  - m1m2 (40), cb_stale (41), lme_ms (133)
  - Official LoCoMo multi-session mutable-middle QA (120) + exact GT downstream evidence-block recall
  - Official LongBench: 2wikimqa (100), musique (100), repobench-p (100)
"""
import os
import argparse, collections, json, statistics, sys
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_live_pdrc_eval as live_ev
from run_live_router_eval import start_router_server
from run_step1_a800_g1 import parse_metrics_jsonl, warmup_server
import gap_eval_utils as gu
from transformers import AutoTokenizer


def summarize_rows(rows, tname, stock_ttft=None, plans=None, splices=None):
    em_avg = statistics.mean(r["em"] for r in rows)
    f1_avg = statistics.mean(r["f1"] for r in rows)
    med_ttft = statistics.median(r["ttft_ms"] for r in rows)
    rec = dict(
        n=len(rows),
        em=round(em_avg, 2),
        f1=round(f1_avg, 2),
        med_ttft_ms=round(med_ttft, 1),
    )
    if stock_ttft and stock_ttft.get(tname):
        rec["ttft_speedup"] = round(stock_ttft[tname] / max(0.1, med_ttft), 2)
    if tname == "m1m2":
        rec["m1_em"] = round(statistics.mean(r["em"] for r in rows if str(r.get("panel", "")).startswith("M1")), 2)
        rec["m2_em"] = round(statistics.mean(r["em"] for r in rows if str(r.get("panel", "")).startswith("M2")), 2)
    if plans is not None and splices is not None:
        r_ms = [float(plans.get(r["erid"], {}).get("router_ms", 0.0)) for r in rows]
        recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
        rec["med_router_ms"] = round(statistics.median(r_ms), 2)
        rec["mean_realized_recomp_pct"] = round(100.0 * statistics.mean(recomp), 2)
        if tname == "locomo":
            hits, recs = [], []
            for r in rows:
                gt = set(r.get("gt_blocks", []))
                if not gt:
                    continue
                hot = set(plans.get(r["erid"], {}).get("hot_blocks", []))
                inter = len(gt & hot)
                hits.append(100.0 if inter >= 1 else 0.0)
                recs.append(100.0 * inter / len(gt))
            if hits:
                rec["gt_hit1_pct"] = round(statistics.mean(hits), 2)
                rec["gt_recall_pct"] = round(statistics.mean(recs), 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("AGENTKV_LLAMA31_8B_PATH", "models/Llama-3.1-8B-Instruct"))
    ap.add_argument("--gpus", default="1")
    ap.add_argument("--port", type=int, default=31512)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/step2_llama31_a800_g1")
    args = ap.parse_args()

    assert str(args.gpus) == "1", f"STRICT CONSTRAINT: Only GPU 1 allowed on A800-80G, got {args.gpus}"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_step2_llama31.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {"tasks": {}, "rho_curve": {}}

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tasks = gu.load_core_tasks_universal(tok)
    tasks["locomo"] = gu.load_locomo_items(tok, per_conv=12)
    lb_tasks = gu.load_longbench_universal(tok, n_per_task=100)
    tasks.update(lb_tasks)
    print(f"=== Llama-3.1-8B-Instruct Loaded Tasks: { {k: len(v) for k, v in tasks.items()} } ===", flush=True)

    for t in tasks:
        summary["tasks"].setdefault(t, {})
    stock_ttft = {t: summary["tasks"][t]["live_stock"]["med_ttft_ms"] for t in tasks if "live_stock" in summary["tasks"].get(t, {})}

    # -------------------------------------------------------------------------
    # 1. live_stock (100% full prefill)
    # -------------------------------------------------------------------------
    if any("live_stock" not in summary["tasks"][t] for t in tasks):
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, "llama_stock", out_dir, {"AGENTKV_ENABLED": "0"})
        try:
            warmup_server(args.port, tasks["m1m2"][0], "llama_stock", enabled=False)
            for tname, items in tasks.items():
                if "live_stock" in summary["tasks"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"],
                        rid=f"lstk_{tname}_{row['id']}", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=max_new),
                    ))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], panel=row.get("panel", tname), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = summarize_rows(rows, tname)
                stock_ttft[tname] = rec["med_ttft_ms"]
                rec["ttft_speedup"] = 1.00
                summary["tasks"][tname]["live_stock"] = rec
                (out_dir / f"rows_stock_{tname}.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | live_stock | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # 2. live_agentkvshift (gamma=1, Wiener shift + boundary probes)
    # -------------------------------------------------------------------------
    if any("live_agentkvshift" not in summary["tasks"][t] for t in tasks):
        xenv_shift = {
            "AGENTKV_SIDE_DEVICE": "gpu",
            "AGENTKV_STRIDE": "256",
            "AGENTKV_PDRC_STRIDE": "512",
            "AGENTKV_PDRC_PROBE": "16",
            "AGENTKV_PDRC_THRESH": "99.0",
            "AGENTKV_PDRC_WIENER": "2",
        }
        proc, logf = live_ev.start_pdrc_server(args.model_path, args.gpus, args.port, "llama_shift", out_dir, True, xenv_shift)
        try:
            warmup_server(args.port, tasks["m1m2"][0], "llama_shift", enabled=True)
            for tname, items in tasks.items():
                if "live_agentkvshift" in summary["tasks"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"lshf_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                    res = sp.timed_request(args.port, dict(
                        input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=max_new),
                    ))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], panel=row.get("panel", tname), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = summarize_rows(rows, tname, stock_ttft=stock_ttft)
                summary["tasks"][tname]["live_agentkvshift"] = rec
                (out_dir / f"rows_shift_{tname}.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | agentkvshift | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec.get('ttft_speedup', 0):.2f}x)", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # 3. ZPA:k_batch -> simultaneously evaluates live_scr (0%) + zpa_k (15%) across ALL 7 tasks
    #    PLUS 7-point rho curve on m1m2 & cb_stale!
    # -------------------------------------------------------------------------
    need_zpa = any(("live_scr" not in summary["tasks"][t] or "zpa_k" not in summary["tasks"][t]) for t in tasks)
    if need_zpa:
        xenv_zpa = {
            "AGENTKV_SIDE_DEVICE": "gpu",
            "AGENTKV_STRIDE": "256",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        }
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, "llama_zpak", out_dir, xenv_zpa)
        try:
            warmup_server(args.port, tasks["m1m2"][0], "llama_zpak", enabled=True)
            for tname, items in tasks.items():
                if "live_scr" in summary["tasks"][tname] and "zpa_k" in summary["tasks"][tname]:
                    continue
                rhos = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30] if tname in ("m1m2", "cb_stale") else [0.00, 0.15]
                rows_by_rho = {f"{r:.2f}": [] for r in rhos}
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"lzpa_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    for rho in rhos:
                        rkey = f"{rho:.2f}"
                        erid = encode_metadata(
                            f"{sess}_r{int(round(rho*100))}",
                            dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho),
                        )
                        res = sp.timed_request(args.port, dict(
                            input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=max_new),
                        ))
                        em, f1 = gu.score_universal(res["generated"], row)
                        rows_by_rho[rkey].append(dict(
                            id=row["id"], erid=erid, panel=row.get("panel", tname),
                            s_len=s_len, gt_blocks=row.get("gt_blocks", []),
                            em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1),
                        ))
                plans, splices, _ = parse_metrics_jsonl(out_dir / "llama_zpak.jsonl")
                summary["tasks"][tname]["live_scr"] = summarize_rows(rows_by_rho["0.00"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
                summary["tasks"][tname]["zpa_k"] = summarize_rows(rows_by_rho["0.15"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
                if len(rhos) > 2:
                    summary["rho_curve"][tname] = {
                        f"{r:.2f}": summarize_rows(rows_by_rho[f"{r:.2f}"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
                        for r in rhos
                    }
                (out_dir / f"rows_zpak_{tname}.json").write_text(json.dumps(rows_by_rho, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                r0 = summary["tasks"][tname]["live_scr"]
                r15 = summary["tasks"][tname]["zpa_k"]
                print(f"[Llama-3.1 | live_scr     | {tname:11s}] EM={r0['em']:6.2f}% F1/ES={r0['f1']:6.2f} | TTFT={r0['med_ttft_ms']:6.1f}ms ({r0.get('ttft_speedup', 0):.2f}x)", flush=True)
                print(f"[Llama-3.1 | ZPA-K (15%)  | {tname:11s}] EM={r15['em']:6.2f}% F1/ES={r15['f1']:6.2f} | TTFT={r15['med_ttft_ms']:6.1f}ms ({r15.get('ttft_speedup', 0):.2f}x) | router={r15.get('med_router_ms', 0)}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print("STEP2_LLAMA31_DONE", flush=True)


if __name__ == "__main__":
    main()
