# SPDX-License-Identifier: Apache-2.0
"""Expanded 4-Benchmark Live SGLang 0.5.17 GDN Simplification Suite on Hybrid Qwen3.5-9B (ZPA-K 15%):
Tests gdn_none (pure snapshot restore, 0 formula) vs gdn_frozen (no state snapshot) vs gdn_meanfield
across:
  1. CrossCodeEval Python (100 items: code completion right at the end of suffix S!)
  2. MemoryAgentBench Conflict_Resolution mh_6k (100 items: multi-hop fact consolidation)
  3. LongMemEval multi-session (133 items: long multi-session dialogue)
  4. LongMemEval knowledge-update (78 items: dynamic fact updates)
Total = 411 items x 3 modes = 1,233 live SGLang evaluations.
"""
import os
import argparse, json, statistics, sys
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import pyarrow.parquet as pq
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_longmemeval as lme
import run_crosscodeeval as cce
from run_live_router_eval import start_router_server
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B"))
    ap.add_argument("--gpus", default="7")
    ap.add_argument("--port", type=int, default=31478)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/gdn_expanded_ablation")
    ap.add_argument("--modes", default="none,frozen,meanfield")
    ap.add_argument("--worker-tag", default="all")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)

    # 1. CrossCodeEval Python (first 100 items)
    cce_items = cce.build_items(tok, limit=100)
    # 2. MAB Conflict_Resolution row 0 = factconsolidation_mh_6k (100 items)
    mab_table = pq.read_table(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/memoryagentbench/Conflict_Resolution.parquet").to_pylist()
    _, mab_mh6k = mab.build_split_items(mab_table[0], tok)
    # 3 & 4. LongMemEval multi-session (133) + knowledge-update (78)
    lme_ms = lme.build_items(tok, types=("multi-session",))
    lme_ku = lme.build_items(tok, types=("knowledge-update",))

    suites = [
        ("cce_py100", cce_items, "cce", 48),
        ("mab_mh6k",  mab_mh6k,  "mab", 32),
        ("lme_ms",    lme_ms,    "lme", 48),
        ("lme_ku",    lme_ku,    "lme", 48),
    ]
    print("Prepared suites:", {k: len(v) for k, v, _, _ in suites}, flush=True)

    tmodes = [m.strip() for m in args.modes.split(",") if m.strip()]
    summary = {k: {} for k, _, _, _ in suites}
    mname_disp = Path(args.model_path).name

    for tmode in tmodes:
        mname = f"gdn_{tmode}"
        xenv = {
            "AGENTKV_STRIDE": "64",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_fast",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            "AGENTKV_TRANSPORT_MODE": tmode,
        }
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, mname, out_dir, xenv)
        try:
            # 2-step warmup
            w = cce_items[0]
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

            for sname, items, skind, max_tok in suites:
                rows = []
                for idx, row in enumerate(items):
                    sp.flush_safe(args.port)
                    rid_key = str(row.get("id", idx))
                    sess = f"{mname}_{sname}_{idx}"
                    t0r = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                    res = sp.timed_request(args.port, dict(
                        input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=max_tok),
                    ))
                    if skind == "cce":
                        m1, m2 = cce.score_code(res["generated"], row["gt"])
                    elif skind == "mab":
                        m1, m2 = mab.score_qa(res["generated"], row["answers"])
                    else:
                        m1, m2 = lme.score_lme(res["generated"], row["answer"])
                    rows.append(dict(
                        id=rid_key, em=m1, f1_or_es=round(m2, 2),
                        ttft_ms=round(res["ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1), t0_ms=round(t0r["ttft_ms"], 1),
                    ))
                med_ttft = statistics.median(r["ttft_ms"] for r in rows)
                med_t0 = statistics.median(r["t0_ms"] for r in rows)
                med_e2e = statistics.median(r["e2e_ms"] for r in rows)
                em_avg = statistics.mean(r["em"] for r in rows)
                m2_avg = statistics.mean(r["f1_or_es"] for r in rows)
                m2_lbl = "ES" if skind == "cce" else "F1"
                rec = dict(n=len(rows), em=round(em_avg, 2), secondary=round(m2_avg, 2), secondary_metric=m2_lbl,
                           med_t0_ms=round(med_t0, 1), med_ttft_ms=round(med_ttft, 1), med_e2e_ms=round(med_e2e, 1))
                print(f"[{mname_disp} | {mname:13s} | {sname:9s}] EM={em_avg:5.2f}% {m2_lbl}={m2_avg:5.2f} | T0={med_t0:6.1f}ms | TTFT={med_ttft:6.1f}ms | E2E={med_e2e:6.1f}ms", flush=True)
                summary[sname][mname] = rec
                (out_dir / f"results_{mname}_{sname}.json").write_text(json.dumps(rows, indent=2))
        finally:
            mab.stop_server(proc, logf, args.gpus)
    (out_dir / f"summary_gdn_expanded_{args.worker_tag}.json").write_text(json.dumps(summary, indent=2))
    print("GDN_EXPANDED_ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
