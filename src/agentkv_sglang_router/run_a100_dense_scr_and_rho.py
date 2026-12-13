# SPDX-License-Identifier: Apache-2.0
"""GPU 4 (Dense Qwen3-8B on A100-40GB):
  Part A: Re-run TRUE live_scr (0% recompute, with clamped suffix_start fix) across ALL 5 real-system benchmarks:
          Letta-LoCoMo (119), Letta-8Turn (40x8), Aider-SWE (16x~5), Aider-TDD (20), OpenHands-6S (24x6).
  Part B: A100 7-point rho Pareto curve (0..30%) on m1m2 (40), cb_stale (41), lme_ms (133)
          + side_device (gpu vs pinned_cpu) memory/latency bill + same-hardware live_stock!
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
import run_live_pdrc_eval as live_ev
from run_step1_a800_g1 import parse_metrics_jsonl
from run_sys1_letta_202 import start_202_server, build_letta_locomo, build_letta_8turn_chains
from run_sys23_aider_openhands_202 import (
    load_aider_chained_sessions, load_aider_tdd_tasks, build_openhands_condenser_episodes,
    run_tdd_episode, score_aider_probe,
)
import gap_eval_utils as gu
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("AGENTKV_QWEN3_8B_PATH", "models/Qwen3-8B"))
    ap.add_argument("--gpus", default="4")
    ap.add_argument("--port", type=int, default=31614)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a100_complete/g4_dense8b_scr_rho")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_g4_dense8b.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {
        "dense_true_scr": {}, "rho_curve": {}, "side_device": {}, "live_stock": {}
    }

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    run_tdd_episode._tok = tok
    base_s1 = json.loads(Path(os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/three_systems_202/sys1_dense8b_g4/summary_sys1_letta.json").read_text())
    base_s23 = json.loads(Path(os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/three_systems_202/sys23_dense8b_g6/summary_sys23.json").read_text())

    # -------------------------------------------------------------------------
    # Part A: TRUE live_scr (0% recompute) across all 5 real-system benchmarks
    # -------------------------------------------------------------------------
    need_scr = any(k not in summary["dense_true_scr"] for k in ("letta_locomo", "letta_8turn", "aider_swe", "aider_tdd", "openhands_6s"))
    if need_scr:
        xenv = {"AGENTKV_SIDE_DEVICE": "pinned_cpu", "AGENTKV_STRIDE": "256", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.0"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "dense_scr", out_dir, True, xenv)
        try:
            # 1. Letta-LoCoMo
            if "letta_locomo" not in summary["dense_true_scr"]:
                loc_items = build_letta_locomo(tok)
                rows = []
                for row in loc_items:
                    sp.flush_safe(args.port)
                    sess = f"dscr_loc_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.0))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], erid=erid, s_len=len(row["s"]), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                _, splices, _ = parse_metrics_jsonl(out_dir / "dense_scr.jsonl")
                stk_t = base_s1["letta_locomo"]["live_stock"]["med_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                rec = dict(n=len(rows), em=round(statistics.mean(r["em"] for r in rows), 2), f1=round(statistics.mean(r["f1"] for r in rows), 2),
                           med_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                           mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2))
                summary["dense_true_scr"]["letta_locomo"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Dense8B TRUE-SCR | Letta-LoCoMo] EM={rec['em']}% F1={rec['f1']} | TTFT={rec['med_ttft_ms']}ms ({rec['ttft_speedup']}x) | recomp={rec['mean_realized_recomp_pct']}%", flush=True)

            # 2. Letta-8Turn
            if "letta_8turn" not in summary["dense_true_scr"]:
                chains = build_letta_8turn_chains(tok)
                by_turn = {str(t): [] for t in range(1, 9)}
                all_rows = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    prev_s = f"dscr_c8_{ch['id']}_s0"
                    sp.timed_request(args.port, dict(input_ids=ch["p"]+ch["e0"]+ch["s"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    for td in ch["turns"]:
                        t = td["turn"]
                        next_s = f"dscr_c8_{ch['id']}_s{t}"
                        pref = ch["p"] + td["e_ids"]
                        body = pref + ch["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(ch["s"]), repair_token_spans=[], top_frac=0.0)
                        if t < 8:
                            meta["save_as"] = next_s
                            meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(input_ids=body+ch["q_ids"], extra_key=prev_s, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        ro = dict(id=ch["id"], erid=erid, s_len=len(ch["s"]), turn=t, em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        by_turn[str(t)].append(ro)
                        all_rows.append(ro)
                        prev_s = next_s
                _, splices, _ = parse_metrics_jsonl(out_dir / "dense_scr.jsonl")
                stk_t = base_s1["letta_chained_8turn"]["live_stock"]["med_turn_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in all_rows)
                recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in all_rows]
                rec = dict(n_turns_total=len(all_rows), overall_em=round(statistics.mean(r["em"] for r in all_rows), 2),
                           turn_em={str(t): round(statistics.mean(r["em"] for r in by_turn[str(t)]), 2) for t in range(1, 9)},
                           med_turn_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                           mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2))
                summary["dense_true_scr"]["letta_8turn"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Dense8B TRUE-SCR | Letta-8Turn ] Overall={rec['overall_em']}% T1={rec['turn_em']['1']}% T8={rec['turn_em']['8']}% | TTFT={rec['med_turn_ttft_ms']}ms ({rec['ttft_speedup']}x) | recomp={rec['mean_realized_recomp_pct']}%", flush=True)

            # 3. Aider-SWE
            if "aider_swe" not in summary["dense_true_scr"]:
                swe_sessions = load_aider_chained_sessions(tok, max_sessions=26)
                rows = []
                for sess in swe_sessions:
                    sp.flush_safe(args.port)
                    prev_s = f"dscr_swe_{sess['id']}_s0"
                    sp.timed_request(args.port, dict(input_ids=sess["p"]+sess["e0"]+sess["s"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    n_r = len(sess["rounds"])
                    for idx, rd in enumerate(sess["rounds"]):
                        next_s = f"dscr_swe_{sess['id']}_s{rd['t']}"
                        pref = sess["p"] + rd["e_ids"]
                        body = pref + sess["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(sess["s"]), repair_token_spans=[], top_frac=0.0)
                        if idx + 1 < n_r:
                            meta["save_as"] = next_s
                            meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(input_ids=body+rd["q_ids"], extra_key=prev_s, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=64)))
                        em, sim, st_hit = score_aider_probe(res["generated"], rd["expected_new"], rd["stale_old"])
                        rows.append(dict(id=sess["id"], erid=erid, s_len=len(sess["s"]), round=rd["t"], em=em, sim=sim, stale_hit=st_hit, ttft_ms=round(res["ttft_ms"], 1)))
                        prev_s = next_s
                _, splices, _ = parse_metrics_jsonl(out_dir / "dense_scr.jsonl")
                stk_t = base_s23["aider_chained_swe"]["live_stock"]["med_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                rec = dict(n_rounds=len(rows), em=round(statistics.mean(r["em"] for r in rows), 2), edit_sim=round(statistics.mean(r["sim"] for r in rows), 2),
                           med_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                           mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2))
                summary["dense_true_scr"]["aider_swe"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Dense8B TRUE-SCR | Aider-SWE   ] EM={rec['em']}% Sim={rec['edit_sim']} | TTFT={rec['med_ttft_ms']}ms ({rec['ttft_speedup']}x) | recomp={rec['mean_realized_recomp_pct']}%", flush=True)

            # 4. Aider-TDD
            if "aider_tdd" not in summary["dense_true_scr"]:
                tdd_tasks = load_aider_tdd_tasks(tok)
                rows = [run_tdd_episode(args.port, t, "live_scr", extra_top_frac=0.0) for t in tdd_tasks]
                stk_t = base_s23["aider_unittest_tdd"]["live_stock"]["med_t1_ttft_ms"]
                med_t = statistics.median(r["t1_ttft_ms"] for r in rows)
                rec = dict(n=len(rows), pass_rate=round(statistics.mean(r["passed"] for r in rows), 2),
                           turn1_pass_rate=round(statistics.mean(r["first_turn_pass"] for r in rows), 2),
                           med_t1_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2))
                summary["dense_true_scr"]["aider_tdd"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Dense8B TRUE-SCR | Aider-TDD   ] Pass={rec['pass_rate']}% (T1={rec['turn1_pass_rate']}%) | TTFT={rec['med_t1_ttft_ms']}ms ({rec['ttft_speedup']}x)", flush=True)

            # 5. OpenHands-6S
            if "openhands_6s" not in summary["dense_true_scr"]:
                oh_episodes = build_openhands_condenser_episodes(tok, n_episodes=24, n_steps=6)
                rows = []
                by_step = {str(k): [] for k in range(1, 7)}
                for ep in oh_episodes:
                    sp.flush_safe(args.port)
                    prev_s = f"dscr_oh_{ep['id']}_s0"
                    sp.timed_request(args.port, dict(input_ids=ep["doc0"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    for st in ep["steps"]:
                        next_s = f"dscr_oh_{ep['id']}_s{st['step']}"
                        meta = dict(suffix_start=st["suffix_start"], suffix_length=st["suffix_length"], repair_token_spans=[], top_frac=0.0)
                        if st["step"] < 6:
                            meta["save_as"] = next_s
                            meta["save_len"] = st["save_len"]
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(input_ids=st["doc_ids"]+ep["q_ids"], extra_key=prev_s, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], st["answers"], st["stale"], st["options"])
                        ro = dict(id=ep["id"], erid=erid, s_len=st["suffix_length"], step=st["step"], em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        rows.append(ro)
                        by_step[str(st["step"])].append(ro)
                        prev_s = next_s
                _, splices, _ = parse_metrics_jsonl(out_dir / "dense_scr.jsonl")
                stk_t = base_s23["openhands_condenser"]["live_stock"]["med_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                rec = dict(n_steps_total=len(rows), overall_em=round(statistics.mean(r["em"] for r in rows), 2),
                           step_em={str(k): round(statistics.mean(r["em"] for r in by_step[str(k)]), 2) for k in range(1, 7)},
                           med_ttft_ms=round(med_t, 1), ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                           mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2))
                summary["dense_true_scr"]["openhands_6s"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Dense8B TRUE-SCR | OpenHands-6S] Overall={rec['overall_em']}% S1={rec['step_em']['1']}% S6={rec['step_em']['6']}% | TTFT={rec['med_ttft_ms']}ms ({rec['ttft_speedup']}x) | recomp={rec['mean_realized_recomp_pct']}%", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # Part B: A100 7-point rho Pareto curve on Dense Qwen3-8B (pinned_cpu vs gpu) + live_stock
    # -------------------------------------------------------------------------
    all_tasks = live_ev.load_tasks(tok)
    rhos = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    if any(t not in summary["live_stock"] for t in ("m1m2", "cb_stale", "lme_ms")):
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "dense_stock", out_dir, False, {})
        try:
            for tname in ("m1m2", "cb_stale", "lme_ms"):
                if tname in summary["live_stock"]:
                    continue
                rows, t0_l = [], []
                for row in all_tasks[tname]:
                    sp.flush_safe(args.port)
                    t0r = sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], rid=f"dstk_{tname}_{row['id']}_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    t0_l.append(round(t0r["ttft_ms"], 1))
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(input_ids=row["p"]+row["new"]+row["s"]+row["q_ids"], rid=f"dstk_{tname}_{row['id']}_e", stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = live_ev.score_row(res["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = dict(n=len(rows), em=round(statistics.mean(x["em"] for x in rows), 2), f1=round(statistics.mean(x["f1"] for x in rows), 2),
                           med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rows), 1), med_t0_ms=round(statistics.median(t0_l), 1))
                summary["live_stock"][tname] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Dense8B A100 Stock | {tname:8s}] EM={rec['em']}% F1={rec['f1']} | T0={rec['med_t0_ms']}ms | TTFT={rec['med_ttft_ms']}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    if any(t not in summary["rho_curve"] for t in ("m1m2", "cb_stale", "lme_ms")):
        xenv = {"AGENTKV_SIDE_DEVICE": "gpu", "AGENTKV_SIDE_SESSIONS": "2", "AGENTKV_STRIDE": "256", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "dense_rho_gpu", out_dir, True, xenv)
        try:
            for tname in ("m1m2", "cb_stale", "lme_ms"):
                if tname in summary["rho_curve"]:
                    continue
                rows_by = {f"{r:.2f}": [] for r in rhos}
                t0_l, t0_rids = [], []
                for row in all_tasks[tname]:
                    sp.flush_safe(args.port)
                    sess = f"drho_{tname}_{row['id']}"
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
                plans, splices, saved = parse_metrics_jsonl(out_dir / "dense_rho_gpu.jsonl")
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
                    print(f"[Dense8B A100 rho={rk} | {tname:8s}] EM={rec['em']:6.2f}% F1={rec['f1']:5.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x) | router={rec['med_router_ms']}ms | recomp={rec['mean_realized_recomp_pct']}%", flush=True)
                sum_path.write_text(json.dumps(summary, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print("G4_DENSE8B_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
