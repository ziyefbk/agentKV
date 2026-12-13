# SPDX-License-Identifier: Apache-2.0
"""GPU 4 on A800-80G ONLY: Parallel Llama-3.1-8B-Instruct ZPA-K + SCR Shard B
(LongBench 300 items: 2wikimqa, musique, repobench-p + Letta-8Turn 320 chained turns for live_scr & zpa_k).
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
    ap.add_argument("--model-path", default=os.environ.get("AGENTKV_LLAMA31_8B_PATH", "models/Llama-3.1-8B-Instruct"))
    ap.add_argument("--gpus", default="4")
    ap.add_argument("--port", type=int, default=31704)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a800_final/g4_llama31_zpak")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_llama31_zpak_b.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {"tasks": {}, "letta_8turn": {}}

    g0_sum_path = Path(os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a800_final/g0_llama31/summary_llama31.json")
    g0_sum = json.loads(g0_sum_path.read_text()) if g0_sum_path.exists() else {"tasks": {}, "letta_8turn": {}}

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tasks = gu.load_longbench_universal(tok, n_per_task=100)
    chains = build_universal_letta_8turn(tok)
    for t in tasks:
        summary["tasks"].setdefault(t, {})
    stock_ttft = {t: g0_sum["tasks"][t]["live_stock"]["med_ttft_ms"] for t in tasks if "live_stock" in g0_sum.get("tasks", {}).get(t, {})}
    stk8 = g0_sum.get("letta_8turn", {}).get("live_stock", {}).get("med_turn_ttft_ms", 1028.6)

    xenv_zpa = {
        "AGENTKV_STRIDE": "256", "AGENTKV_SIDE_DEVICE": "pinned_cpu",
        "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15",
    }
    proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "zpak_b", out_dir, True, xenv_zpa)
    try:
        for tname, items in tasks.items():
            if "live_scr" in summary["tasks"][tname] and "zpa_k" in summary["tasks"][tname]:
                continue
            rows_by = {"0.00": [], "0.15": []}
            max_new = 48 if tname == "repobench-p" else 32
            for row in items:
                sp.flush_safe(args.port)
                sess = f"zpab_{tname}_{row['id']}"
                sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                pref = row["p"] + row["new"]
                s_len = len(row["s"])
                for rho in (0.00, 0.15):
                    erid = encode_metadata(f"{sess}_r{int(round(rho*100))}", dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows_by[f"{rho:.2f}"].append(dict(id=row["id"], erid=erid, panel=row.get("panel", tname), s_len=s_len, em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
            plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak_b.jsonl")
            summary["tasks"][tname]["live_scr"] = summarize_rows(rows_by["0.00"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
            summary["tasks"][tname]["zpa_k"] = summarize_rows(rows_by["0.15"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
            sum_path.write_text(json.dumps(summary, indent=2))
            r0, r15 = summary["tasks"][tname]["live_scr"], summary["tasks"][tname]["zpa_k"]
            print(f"[Llama-3.1 G4 | live_scr     | {tname:11s}] EM={r0['em']:6.2f}% F1/ES={r0['f1']:6.2f} | TTFT={r0['med_ttft_ms']:6.1f}ms ({r0.get('ttft_speedup',0)}x)", flush=True)
            print(f"[Llama-3.1 G4 | ZPA-K (15%)  | {tname:11s}] EM={r15['em']:6.2f}% F1/ES={r15['f1']:6.2f} | TTFT={r15['med_ttft_ms']:6.1f}ms ({r15.get('ttft_speedup',0)}x)", flush=True)

        for mkey, rho in [("live_scr", 0.00), ("zpa_k", 0.15)]:
            if mkey in summary["letta_8turn"]:
                continue
            by_t = {str(t): [] for t in range(1, 9)}
            all_r = []
            for ch in chains:
                sp.flush_safe(args.port)
                prev_s = f"{mkey}_b8_{ch['id']}_0"
                sp.timed_request(args.port, dict(input_ids=ch["p"]+ch["e0"]+ch["s"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                for td in ch["turns"]:
                    next_s = f"{mkey}_b8_{ch['id']}_{td['turn']}"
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
            plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak_b.jsonl")
            med8 = statistics.median(r["ttft_ms"] for r in all_r)
            recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in all_r]
            summary["letta_8turn"][mkey] = dict(
                overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                med_turn_ttft_ms=round(med8, 1), ttft_speedup=round(stk8 / max(0.1, med8), 2),
                mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2),
            )
            sum_path.write_text(json.dumps(summary, indent=2))
            print(f"[Llama-3.1 G4 | Letta-8Turn | {mkey:12s}] Overall={summary['letta_8turn'][mkey]['overall_em']}% | TTFT={med8:.1f}ms ({summary['letta_8turn'][mkey]['ttft_speedup']}x)", flush=True)
    finally:
        mab.stop_server(proc, logf, args.gpus)

    print("G4_LLAMA31_ZPAK_B_DONE", flush=True)


if __name__ == "__main__":
    main()
