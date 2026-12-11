# SPDX-License-Identifier: Apache-2.0
"""Live SGLang 0.5.17 Single-Variable Ablation for AgentKV-ZPA (0-Probe, Training-Free)
on m1m2 (40: M1 code multi-hop + M2 narrative multi-hop) and cb_stale (41: CompactBench stale).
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
from run_live_router_eval import start_router_server
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--modes", required=True, help="Comma-separated ablation modes e.g. no_unrope,k_only,v_only")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--worker-tag", default="w0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model_kind = mab._detect_model_kind(args.model_path)
    all_tasks = live_ev.load_tasks(tok)
    tasks = {"m1m2": all_tasks["m1m2"], "cb_stale": all_tasks["cb_stale"]}

    if model_kind == "hybrid":
        ref_ttft = {"m1m2": 1283.6, "cb_stale": 1364.0}
        gdn_stride = "64"
    else:
        ref_ttft = {"m1m2": 1412.0, "cb_stale": 1510.9}
        gdn_stride = "256"

    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    summary = {t: {} for t in tasks}
    mname_disp = Path(args.model_path).name

    for ab_mode in mode_list:
        mname = f"ab_{ab_mode}"
        xenv = {
            "AGENTKV_STRIDE": gdn_stride,
            "AGENTKV_ROUTER_CKPT": f"ZPA:{ab_mode}",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        }
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, mname, out_dir, xenv)
        try:
            # 2-step warmup
            w = tasks["m1m2"][0]
            for wi in range(2):
                sp.flush_safe(args.port)
                sess = f"wu_{mname}_{wi}"
                sp.timed_request(args.port, dict(
                    input_ids=w["p"] + w["old"] + w["s"], extra_key=sess, rid=sess + "_o", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                ))
                pref = w["p"] + w["new"]
                erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(w["s"]), repair_token_spans=[]))
                sp.timed_request(args.port, dict(
                    input_ids=pref + w["s"] + w["q_ids"], extra_key=sess, rid=erid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=8),
                ))

            for tname, items in tasks.items():
                rows = []
                for row in items:
                    sp.flush_safe(args.port)
                    rid_key = row["id"]
                    sess = f"{mname}_{tname}_{rid_key}"
                    t0r = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                    res = sp.timed_request(args.port, dict(
                        input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=32),
                    ))
                    em, f1 = live_ev.score_row(res["generated"], row)
                    rows.append(dict(
                        id=rid_key, panel=row.get("panel", tname), em=em, f1=round(f1, 2),
                        ttft_ms=round(res["ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1), t0_ms=round(t0r["ttft_ms"], 1),
                    ))
                med_ttft = statistics.median(r["ttft_ms"] for r in rows)
                med_e2e = statistics.median(r["e2e_ms"] for r in rows)
                em_avg = statistics.mean(r["em"] for r in rows)
                f1_avg = statistics.mean(r["f1"] for r in rows)
                spd = ref_ttft[tname] / max(1e-6, med_ttft)
                rec = dict(n=len(rows), em=round(em_avg, 2), f1=round(f1_avg, 2),
                           med_ttft_ms=round(med_ttft, 1), med_e2e_ms=round(med_e2e, 1), speedup_vs_stock=round(spd, 2))
                extra = ""
                if tname == "m1m2":
                    m1 = statistics.mean(r["em"] for r in rows if str(r["panel"]).startswith("M1"))
                    m2 = statistics.mean(r["em"] for r in rows if str(r["panel"]).startswith("M2"))
                    rec["m1_em"] = round(m1, 2)
                    rec["m2_em"] = round(m2, 2)
                    extra = f" (M1={m1:.1f}%, M2={m2:.1f}%)"
                print(f"[{mname_disp} | {mname:14s} | {tname:8s}] EM={em_avg:.2f}% F1={f1_avg:.2f}{extra} | med_TTFT={med_ttft:6.1f}ms ({spd:.2f}x) | E2E={med_e2e:6.1f}ms", flush=True)
                summary[tname][mname] = rec
                (out_dir / f"results_{mname}_{tname}.json").write_text(json.dumps(rows, indent=2))
            rms = []
            for line in (out_dir / f"{mname}.jsonl").read_text().splitlines():
                if '"router_plan"' in line:
                    rms.append(json.loads(line)["router_ms"])
            if rms:
                print(f"  -> [{mname}] router_plan calls={len(rms)} | med_router_ms={statistics.median(rms):.2f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)
    (out_dir / f"summary_{args.worker_tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"ZPA_ABLATION_DONE ({mname_disp} | {args.worker_tag})", flush=True)


if __name__ == "__main__":
    main()
