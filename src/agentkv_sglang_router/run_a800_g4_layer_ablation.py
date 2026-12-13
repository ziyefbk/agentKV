# SPDX-License-Identifier: Apache-2.0
"""GPU 4 on A800-80G ONLY: Sampled Layer-Count Sensitivity Ablation L_s in {1(shallow), 1(mid), 2, 4, 8, 16, 32}
with Exact Ground-Truth Hop-Block Recall Audit & Router Latency across:
  1. Meta Llama-3.1-8B-Instruct (32 Full-Attn layers)
  2. Hybrid Qwen3.5-9B (8 Full-Attn layers out of 32)
"""
import argparse, json, re, statistics, sys
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import run_memoryagentbench as mab
import run_mab_speed as sp
from run_step1_a800_g1 import parse_metrics_jsonl
from run_a800_g0_llama31 import start_a800_server
import gap_eval_utils as gu
from transformers import AutoTokenizer


def build_gt_annotated_tasks(tok, block_size=256):
    import os
    data_dir = Path(os.getenv("AGENTKV_DATA_DIR", "datasets"))
    llama = gu.is_llama_family(tok)
    out = {}
    for tname, path, only_stale in [
        ("m1m2", str(data_dir / "extra/multihop_probe/panel_multihop.json"), False),
        ("cb_stale", str(data_dir.joinpath("extra", "data", "panel_b_fact_override.json")), True),
    ]:
        raw = json.loads(Path(path).read_text())
        items = []
        for item in raw:
            p_txt, old_txt, new_txt, s_txt = item["P_text"], item["E_old_text"], item["E_new_text"], item["S_text"]
            probe = item["probe"]
            q, answers, stale, options = probe["question"], probe["answer"], probe["stale"], probe["options"]
            if only_stale and not any(st in s_txt for st in stale if st):
                continue
            q_prompt = f"{q}\nOptions:\n" + "\n".join(f"- {o}" for o in options) + "\nAnswer with ONLY the exact option text." if options else f"{q}\nAnswer concisely with ONLY the exact value or code."
            p_ids, old_ids, new_ids, s_ids, q_ids, s_clean = gu.encode_pesq(tok, p_txt, old_txt, new_txt, s_txt, q_prompt)

            enc_s = tok(s_clean, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc_s["offset_mapping"]
            n_blk = len(s_ids) // block_size
            gt_all, gt_caller = set(), set()

            def _add_term_blocks(term, target_set, span_pad=0):
                if not term:
                    return
                for m in re.finditer(re.escape(term), s_clean):
                    ga, gb = m.start(), min(len(s_clean), m.end() + span_pad)
                    for ti, (ca, cb_c) in enumerate(offs):
                        bi = ti // block_size
                        if bi < n_blk and cb_c > ga and ca < gb:
                            target_set.add(bi)

            panel = str(item.get("panel", tname))
            if panel.startswith("M1"):
                for sym in (item.get("changed_symbols") or []):
                    _add_term_blocks(sym, gt_all)
                cfn = item.get("caller_fn")
                if cfn:
                    _add_term_blocks(f"def {cfn}", gt_caller, span_pad=450)
                    gt_all |= gt_caller
            elif panel.startswith("M2"):
                for st in (answers + stale):
                    _add_term_blocks(st, gt_all)
            else:
                for st in stale:
                    _add_term_blocks(st, gt_all)

            items.append(dict(
                id=item["id"], panel=panel, p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
                answers=answers, stale=stale, options=options, kind="cb",
                gt_all=sorted(gt_all), gt_caller=sorted(gt_caller),
            ))
        out[tname] = items
    return out


def even_idx(n, k):
    return [int(round(i * (n - 1) / (k - 1))) for i in range(k)]


def run_layer_sweep_for_model(model_path, gpus, port, out_dir: Path, configs):
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tasks = build_gt_annotated_tasks(tok)
    mname = Path(model_path).name
    tag = f"ls_{mname}"
    xenv = {"AGENTKV_SIDE_DEVICE": "gpu", "AGENTKV_SIDE_SESSIONS": "2", "AGENTKV_STRIDE": "256", "AGENTKV_TRANSPORT_MODE": "none", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
    proc, logf = start_a800_server(model_path, gpus, port, tag, out_dir, True, xenv)
    res_model = {}
    try:
        # Warmup
        w = tasks["m1m2"][0]
        sp.flush_safe(port)
        sp.timed_request(port, dict(input_ids=w["p"]+w["old"]+w["s"], extra_key="wu", rid="wu_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
        sp.timed_request(port, dict(input_ids=w["p"]+w["new"]+w["s"]+w["q_ids"], extra_key="wu", rid=encode_metadata("wu_e", dict(suffix_start=len(w["p"]+w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15)), stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

        rows_by_cfg = {cname: {"m1m2": [], "cb_stale": []} for cname, _ in configs}
        for tname in ("m1m2", "cb_stale"):
            for row in tasks[tname]:
                sp.flush_safe(port)
                sess = f"ls_{tname}_{row['id']}"
                sp.timed_request(port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                pref = row["p"] + row["new"]
                s_len = len(row["s"])
                for cname, sidx in configs:
                    erid = encode_metadata(f"{sess}_{cname}", dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=0.15, sel_idx=sidx))
                    r = sp.timed_request(port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, _ = gu.score_universal(r["generated"], row)
                    rows_by_cfg[cname][tname].append(dict(
                        id=row["id"], erid=erid, panel=row["panel"], em=em, ttft_ms=round(r["ttft_ms"], 1),
                        gt_all=row["gt_all"], gt_caller=row["gt_caller"],
                    ))

        plans, _, _ = parse_metrics_jsonl(out_dir / f"{tag}.jsonl")
        for cname, sidx in configs:
            m_rows = rows_by_cfg[cname]["m1m2"]
            c_rows = rows_by_cfg[cname]["cb_stale"]
            m1_r = [x for x in m_rows if x["panel"].startswith("M1")]
            m2_r = [x for x in m_rows if x["panel"].startswith("M2")]

            def _audit(rlist, key="gt_all", min_blk=0):
                hits, recs = [], []
                for x in rlist:
                    gt = {b for b in x[key] if b >= min_blk}
                    if not gt:
                        continue
                    hot = set(plans.get(x["erid"], {}).get("hot_blocks", []))
                    inter = len(gt & hot)
                    hits.append(100.0 if inter >= 1 else 0.0)
                    recs.append(100.0 * inter / len(gt))
                return (round(statistics.mean(hits), 1) if hits else 0.0), (round(statistics.mean(recs), 1) if recs else 0.0)

            m1_hit, m1_rec = _audit(m1_r, "gt_all", 0)
            _, m1_cal = _audit(m1_r, "gt_caller", 0)
            _, m1_far = _audit(m1_r, "gt_all", 15)
            _, m2_rec = _audit(m2_r, "gt_all", 0)
            cb_hit, cb_rec = _audit(c_rows, "gt_all", 0)
            rms = [float(plans.get(x["erid"], {}).get("router_ms", 0.0)) for x in (m_rows + c_rows)]

            rec = dict(
                n_layers_sampled=len(sidx), sel_idx=sidx,
                m1m2_em=round(statistics.mean(x["em"] for x in m_rows), 2),
                m1_em=round(statistics.mean(x["em"] for x in m1_r), 2),
                m2_em=round(statistics.mean(x["em"] for x in m2_r), 2),
                cb_em=round(statistics.mean(x["em"] for x in c_rows), 2),
                m1_hit1=m1_hit, m1_rec=m1_rec, m1_caller_rec=m1_cal, m1_far_rec=m1_far,
                m2_rec=m2_rec, cb_hit1=cb_hit, cb_rec=cb_rec,
                med_router_ms=round(statistics.median(rms), 2),
                med_ttft_m1m2_ms=round(statistics.median(x["ttft_ms"] for x in m_rows), 1),
            )
            res_model[cname] = rec
            print(f"[{mname} | {cname:11s} (Ls={len(sidx):2d})] M1+M2={rec['m1m2_em']:5.1f}% (M1={rec['m1_em']:.0f}/M2={rec['m2_em']:.0f}) CB={rec['cb_em']:5.1f}% | M1_Rec={m1_rec:4.1f}% Caller={m1_cal:4.1f}% Far={m1_far:4.1f}% | router={rec['med_router_ms']:5.2f}ms", flush=True)
    finally:
        mab.stop_server(proc, logf, gpus)
    return res_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="4")
    ap.add_argument("--port", type=int, default=31704)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a800_final/g4_layer_ablation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_layer_ablation.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}

    if "Llama-3.1-8B-Instruct" not in summary:
        cfgs_llama = [
            ("L1_shallow0", [0]),
            ("L1_mid16",    [16]),
            ("L2",          even_idx(32, 2)),
            ("L4",          even_idx(32, 4)),
            ("L8_default",  even_idx(32, 8)),
            ("L16",         even_idx(32, 16)),
            ("L32_all",     list(range(32))),
        ]
        summary["Llama-3.1-8B-Instruct"] = run_layer_sweep_for_model(os.environ.get("AGENTKV_LLAMA31_8B_PATH", "models/Llama-3.1-8B-Instruct"), args.gpus, args.port, out_dir, cfgs_llama)
        sum_path.write_text(json.dumps(summary, indent=2))

    if "Qwen3.5-9B" not in summary:
        cfgs_h9b = [
            ("L1_first",   [0]),
            ("L1_mid",     [4]),
            ("L2",         even_idx(8, 2)),
            ("L4",         even_idx(8, 4)),
            ("L8_all_fa",  list(range(8))),
        ]
        summary["Qwen3.5-9B"] = run_layer_sweep_for_model(os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B"), args.gpus, args.port, out_dir, cfgs_h9b)
        sum_path.write_text(json.dumps(summary, indent=2))

    print("G4_LAYER_ABLATION_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
