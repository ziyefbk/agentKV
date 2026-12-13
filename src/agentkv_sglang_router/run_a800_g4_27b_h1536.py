# SPDX-License-Identifier: Apache-2.0
"""GPU 4 on A800-80G ONLY: Parallel Qwen3.6-27B H=1536 Shard (zpak_none_h1536 across all 5 tasks + Letta-8Turn, plus zpak_mf_h1536 on m1m2 & cb_stale)."""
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
    ap.add_argument("--gpus", default="4")
    ap.add_argument("--port", type=int, default=31704)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a800_final/g4_qwen27b_h1536")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_qwen27b_h1536.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {"tasks": {}, "letta_8turn": {}}

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    core = gu.load_core_tasks_universal(tok)
    tasks = {"m1m2": core["m1m2"], "cb_stale": core["cb_stale"]}
    tasks.update(gu.load_longbench_universal(tok, n_per_task=60))
    all_ch = build_universal_letta_8turn(tok)
    chains20 = all_ch[:10] + all_ch[20:30]
    for t in tasks:
        summary["tasks"].setdefault(t, {})

    # 1. zpak_none_h1536 across all 5 tasks + Letta-8Turn
    xenv_none = {
        "AGENTKV_SIDE_DEVICE": "pinned_cpu", "AGENTKV_SIDE_SESSIONS": "3",
        "AGENTKV_STRIDE": "256", "AGENTKV_TRANSPORT_MODE": "none",
        "AGENTKV_POST_REPAIR_HORIZON": "1536",
        "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15",
    }
    if any("zpak_none_h1536" not in summary["tasks"][t] for t in tasks) or "zpak_none_h1536" not in summary["letta_8turn"]:
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "z27_none_h1536", out_dir, True, xenv_none, mem_frac=0.85, max_reqs=4)
        try:
            for tname, items in tasks.items():
                if "zpak_none_h1536" in summary["tasks"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"zn15_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(f"{sess}_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], erid=erid, panel=row.get("panel", tname), s_len=len(row["s"]), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, splices, _ = parse_metrics_jsonl(out_dir / "z27_none_h1536.jsonl")
                rec = summarize_rows(rows, tname, plans=plans, splices=splices)
                summary["tasks"][tname]["zpak_none_h1536"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Qwen3.6-27B G4 | zpak_none_h1536 | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms | recomp={rec.get('mean_realized_recomp_pct',0)}%", flush=True)

            if "zpak_none_h1536" not in summary["letta_8turn"]:
                by_t = {str(t): [] for t in range(1, 9)}
                all_r = []
                for ch in chains20:
                    sp.flush_safe(args.port)
                    prev_s = f"zn15_8_{ch['id']}_0"
                    sp.timed_request(args.port, dict(input_ids=ch["p"]+ch["e0"]+ch["s"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    for td in ch["turns"]:
                        next_s = f"zn15_8_{ch['id']}_{td['turn']}"
                        pref = ch["p"] + td["e_ids"]
                        body = pref + ch["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(ch["s"]), repair_token_spans=[], top_frac=0.15)
                        if td["turn"] < 8:
                            meta["save_as"] = next_s; meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(input_ids=body+ch["q_ids"], extra_key=prev_s, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        ro = dict(id=ch["id"], erid=erid, s_len=len(ch["s"]), turn=td["turn"], em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        by_t[str(td["turn"])].append(ro); all_r.append(ro)
                        prev_s = next_s
                plans, splices, _ = parse_metrics_jsonl(out_dir / "z27_none_h1536.jsonl")
                med8 = statistics.median(r["ttft_ms"] for r in all_r)
                recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in all_r]
                summary["letta_8turn"]["zpak_none_h1536"] = dict(
                    overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(med8, 1),
                    mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2),
                )
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Qwen3.6-27B G4 | Letta-8Turn | zpak_none_h1536] Overall={summary['letta_8turn']['zpak_none_h1536']['overall_em']}% | TTFT={med8:.1f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 2. zpak_mf_h1536 on m1m2 & cb_stale
    xenv_mf = dict(xenv_none, AGENTKV_TRANSPORT_MODE="meanfield")
    if any("zpak_mf_h1536" not in summary["tasks"][t] for t in ("m1m2", "cb_stale")):
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "z27_mf_h1536", out_dir, True, xenv_mf, mem_frac=0.85, max_reqs=4)
        try:
            for tname in ("m1m2", "cb_stale"):
                if "zpak_mf_h1536" in summary["tasks"][tname]:
                    continue
                rows = []
                for row in tasks[tname]:
                    sp.flush_safe(args.port)
                    sess = f"zm15_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(f"{sess}_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], erid=erid, panel=row.get("panel", tname), s_len=len(row["s"]), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, splices, _ = parse_metrics_jsonl(out_dir / "z27_mf_h1536.jsonl")
                rec = summarize_rows(rows, tname, plans=plans, splices=splices)
                summary["tasks"][tname]["zpak_mf_h1536"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Qwen3.6-27B G4 | zpak_mf_h1536   | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print("G4_QWEN27B_H1536_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
