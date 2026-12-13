# SPDX-License-Identifier: Apache-2.0
"""GPU 6 on A800-80G ONLY: 48-Layer Hybrid Qwen3.6-27B Unified Under ZPA-K + gdn_none!
Compares on single 80GB A800 (side_device=pinned_cpu, 0 MB extra GPU HBM):
  - live_stock (100%)
  - live_scr (0%, gdn_none)
  - zpak_gdn_none_h0 (ZPA-K 15% + gdn_none, H=0)
  - zpak_gdn_none_h1536 (ZPA-K 15% + gdn_none, H=1536)
  - zpak_meanfield_h1536 (ZPA-K 15% + meanfield, H=1536)
across m1m2 (40), cb_stale (41), Letta-8Turn (20x8=160 chained turns), and LongBench (2wikimqa=60, musique=60, repobench-p=60).
"""
import os
import argparse, json, statistics, sys
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_compactbench as cb
from run_step1_a800_g1 import parse_metrics_jsonl
from run_a800_g0_llama31 import start_a800_server, build_universal_letta_8turn, summarize_rows
import gap_eval_utils as gu
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("AGENTKV_QWEN36_27B_PATH", "models/Qwen3.6-27B"))
    ap.add_argument("--gpus", default="6")
    ap.add_argument("--port", type=int, default=31706)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a800_final/g6_qwen27b")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_qwen27b.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {"tasks": {}, "letta_8turn": {}}

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    core = gu.load_core_tasks_universal(tok)
    tasks = {"m1m2": core["m1m2"], "cb_stale": core["cb_stale"]}
    tasks.update(gu.load_longbench_universal(tok, n_per_task=60))
    chains20 = build_universal_letta_8turn(tok)[:10] + build_universal_letta_8turn(tok)[20:30]  # 10 M1 + 10 M2 = 20x8=160 turns
    for t in tasks:
        summary["tasks"].setdefault(t, {})
    stock_ttft = {t: summary["tasks"][t]["live_stock"]["med_ttft_ms"] for t in tasks if "live_stock" in summary["tasks"].get(t, {})}
    print(f"=== 48-Layer Hybrid Qwen3.6-27B on GPU {args.gpus}: tasks={ {k:len(v) for k,v in tasks.items()} }, chains={len(chains20)}x8 ===", flush=True)

    # 1. live_stock
    if any("live_stock" not in summary["tasks"][t] for t in tasks) or "live_stock" not in summary["letta_8turn"]:
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "stock27b", out_dir, False, {}, mem_frac=0.85, max_reqs=4)
        try:
            for tname, items in tasks.items():
                if "live_stock" in summary["tasks"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(input_ids=row["p"]+row["new"]+row["s"]+row["q_ids"], rid=f"stk27_{tname}_{row['id']}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], panel=row.get("panel", tname), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = summarize_rows(rows, tname)
                stock_ttft[tname] = rec["med_ttft_ms"]
                rec["ttft_speedup"] = 1.00
                summary["tasks"][tname]["live_stock"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Qwen3.6-27B | live_stock | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
            if "live_stock" not in summary["letta_8turn"]:
                by_t = {str(t): [] for t in range(1, 9)}
                all_r = []
                for ch in chains20:
                    sp.flush_safe(args.port)
                    for td in ch["turns"]:
                        res = sp.timed_request(args.port, dict(input_ids=ch["p"]+td["e_ids"]+ch["s"]+ch["q_ids"], rid=f"stk27_c8_{ch['id']}_{td['turn']}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        ro = dict(id=ch["id"], turn=td["turn"], em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        by_t[str(td["turn"])].append(ro); all_r.append(ro)
                summary["letta_8turn"]["live_stock"] = dict(
                    overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(statistics.median(r["ttft_ms"] for r in all_r), 1), ttft_speedup=1.00,
                )
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Qwen3.6-27B | Letta-8Turn | live_stock] Overall={summary['letta_8turn']['live_stock']['overall_em']}% | TTFT={summary['letta_8turn']['live_stock']['med_turn_ttft_ms']}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 2. ZPA-K + gdn_none (H=0) -> runs BOTH live_scr (0%) AND zpak_none_h0 (15%) across ALL tasks + Letta-8Turn!
    if any(m not in summary["tasks"][t] for t in tasks for m in ("live_scr", "zpak_none_h0")) or any(m not in summary["letta_8turn"] for m in ("live_scr", "zpak_none_h0")):
        xenv = {"AGENTKV_SIDE_DEVICE": "pinned_cpu", "AGENTKV_SIDE_SESSIONS": "2", "AGENTKV_STRIDE": "256", "AGENTKV_TRANSPORT_MODE": "none", "AGENTKV_POST_REPAIR_HORIZON": "0", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "zpak27_none_h0", out_dir, True, xenv, mem_frac=0.85, max_reqs=4)
        try:
            for tname, items in tasks.items():
                if "live_scr" in summary["tasks"][tname] and "zpak_none_h0" in summary["tasks"][tname]:
                    continue
                rows_by = {"live_scr": [], "zpak_none_h0": []}
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"z27h0_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    for mkey, rho in [("live_scr", 0.00), ("zpak_none_h0", 0.15)]:
                        erid = encode_metadata(f"{sess}_{mkey}", dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho))
                        res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                        em, f1 = gu.score_universal(res["generated"], row)
                        rows_by[mkey].append(dict(id=row["id"], erid=erid, panel=row.get("panel", tname), s_len=s_len, em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak27_none_h0.jsonl")
                for mkey in ("live_scr", "zpak_none_h0"):
                    rec = summarize_rows(rows_by[mkey], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
                    summary["tasks"][tname][mkey] = rec
                    print(f"[Qwen3.6-27B | {mkey:14s} | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec.get('ttft_speedup',0)}x)", flush=True)
                sum_path.write_text(json.dumps(summary, indent=2))

            for mkey, rho in [("live_scr", 0.00), ("zpak_none_h0", 0.15)]:
                if mkey in summary["letta_8turn"]:
                    continue
                by_t = {str(t): [] for t in range(1, 9)}
                all_r = []
                for ch in chains20:
                    sp.flush_safe(args.port)
                    prev_s = f"{mkey}27_{ch['id']}_0"
                    sp.timed_request(args.port, dict(input_ids=ch["p"]+ch["e0"]+ch["s"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    for td in ch["turns"]:
                        next_s = f"{mkey}27_{ch['id']}_{td['turn']}"
                        pref = ch["p"] + td["e_ids"]
                        body = pref + ch["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(ch["s"]), repair_token_spans=[], top_frac=rho)
                        if td["turn"] < 8:
                            meta["save_as"] = next_s; meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(input_ids=body+ch["q_ids"], extra_key=prev_s, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        ro = dict(id=ch["id"], erid=erid, s_len=len(ch["s"]), turn=td["turn"], em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        by_t[str(td["turn"])].append(ro); all_r.append(ro)
                        prev_s = next_s
                stk8 = summary["letta_8turn"]["live_stock"]["med_turn_ttft_ms"]
                med8 = statistics.median(r["ttft_ms"] for r in all_r)
                summary["letta_8turn"][mkey] = dict(
                    overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(med8, 1), ttft_speedup=round(stk8 / max(0.1, med8), 2),
                )
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Qwen3.6-27B | Letta-8Turn | {mkey:14s}] Overall={summary['letta_8turn'][mkey]['overall_em']}% | TTFT={med8:.1f}ms ({summary['letta_8turn'][mkey]['ttft_speedup']}x)", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 3. Compare ZPA-K + gdn_none (H=1536) vs ZPA-K + meanfield (H=1536) on m1m2 & cb_stale!
    for mkey, tmode in [("zpak_none_h1536", "none"), ("zpak_mf_h1536", "meanfield")]:
        if all(mkey in summary["tasks"][t] for t in ("m1m2", "cb_stale")):
            continue
        xenv = {"AGENTKV_SIDE_DEVICE": "pinned_cpu", "AGENTKV_SIDE_SESSIONS": "2", "AGENTKV_STRIDE": "256", "AGENTKV_TRANSPORT_MODE": tmode, "AGENTKV_POST_REPAIR_HORIZON": "1536", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, f"z27_{mkey}", out_dir, True, xenv, mem_frac=0.85, max_reqs=4)
        try:
            for tname in ("m1m2", "cb_stale"):
                if mkey in summary["tasks"][tname]:
                    continue
                rows = []
                for row in tasks[tname]:
                    sp.flush_safe(args.port)
                    sess = f"{mkey}_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(f"{sess}_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], erid=erid, panel=row.get("panel", tname), s_len=len(row["s"]), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, splices, _ = parse_metrics_jsonl(out_dir / f"z27_{mkey}.jsonl")
                rec = summarize_rows(rows, tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
                summary["tasks"][tname][mkey] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Qwen3.6-27B | {mkey:16s} | {tname:11s}] EM={rec['em']:6.2f}% | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec.get('ttft_speedup',0)}x)", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print("G6_QWEN27B_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
