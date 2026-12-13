# SPDX-License-Identifier: Apache-2.0
"""Step 1 on A800-80G GPU 1 ONLY (Hybrid Qwen3.5-9B, AGENTKV_TRANSPORT_MODE=none, ZPA:k_batch):
  1A: Batched ZPA-K (<10ms) + 7-point recompute ratio Pareto curve rho in {0, 5, 10, 15, 20, 25, 30}%
      across m1m2 (40), cb_stale (41), lme_ms (133).
  1B: Unrelated-edit evaluation & adaptive zero-recompute affinity gate on full CompactBench (113 items: 41 stale + 72 clean).
  1C: GDN checkpoint stride in {64, 256, 512} x side_device in {gpu, pinned_cpu} runtime-measured memory & latency matrix
      + same-hardware live_stock (100% prefill) baseline.
"""
import os
import argparse, collections, json, os, statistics, sys, time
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


def parse_metrics_jsonl(jsonl_path: Path):
    by_rid_plan = {}
    by_rid_splice = collections.defaultdict(int)
    by_rid_saved = {}
    if not jsonl_path.exists():
        return by_rid_plan, by_rid_splice, by_rid_saved
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        kind = ev.get("event")
        rid = ev.get("rid", "")
        if kind == "router_plan":
            by_rid_plan[rid] = ev
        elif kind == "splice":
            by_rid_splice[rid] += int(ev.get("tokens", 0))
        elif kind == "session_saved":
            by_rid_saved[rid] = ev
    return by_rid_plan, by_rid_splice, by_rid_saved


def load_cb_clean(tok):
    raw = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets")).joinpath("extra", "data", "panel_b_fact_override.json").read_text())
    items = []
    for item in raw:
        p_txt, old_txt, new_txt, s_txt = item["P_text"], item["E_old_text"], item["E_new_text"], item["S_text"]
        probe = item["probe"]
        q, answers, stale, options = probe["question"], probe["answer"], probe["stale"], probe["options"]
        if any(st in s_txt for st in stale if st):
            continue
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        old_ids = tok.encode(old_txt, add_special_tokens=False)
        new_ids = tok.encode(new_txt, add_special_tokens=False)
        s_ids = tok.encode(s_txt, add_special_tokens=False)
        if options:
            prompt = f"{q}\nOptions:\n" + "\n".join(f"- {o}" for o in options) + "\nAnswer with ONLY the exact option text."
        else:
            prompt = f"{q}\nAnswer concisely with ONLY the exact value or code."
        q_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = tok.encode(q_text, add_special_tokens=False)
        items.append(dict(
            id=item["id"], panel="cb_clean",
            p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
            answers=answers, stale=stale, options=options, kind="cb",
        ))
    return items


def warmup_server(port, w_row, tag, enabled=True):
    for wi in range(2):
        sp.flush_safe(port)
        sess = f"wu_{tag}_{wi}"
        if enabled:
            sp.timed_request(port, dict(
                input_ids=w_row["p"] + w_row["old"] + w_row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
            pref = w_row["p"] + w_row["new"]
            erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(w_row["s"]), repair_token_spans=[], top_frac=0.15))
            sp.timed_request(port, dict(
                input_ids=pref + w_row["s"] + w_row["q_ids"], extra_key=sess, rid=erid, stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=8),
            ))
        else:
            sp.timed_request(port, dict(
                input_ids=w_row["p"] + w_row["new"] + w_row["s"] + w_row["q_ids"], rid=sess + "_stock", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=8),
            ))


def save_ckpt(out_dir: Path, data: dict):
    (out_dir / "summary_step1.json").write_text(json.dumps(data, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B"))
    ap.add_argument("--gpus", default="1")
    ap.add_argument("--port", type=int, default=31511)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/step1_a800_g1")
    args = ap.parse_args()

    assert str(args.gpus) == "1", f"STRICT CONSTRAINT: Only GPU 1 allowed on A800-80G, got {args.gpus}"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_step1.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "rho_curve": {}, "unrelated_gate": {}, "stride_device": {}, "live_stock": {}
    }

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    all_tasks = live_ev.load_tasks(tok)
    cb_clean = load_cb_clean(tok)
    rhos = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    # =========================================================================
    # Stage 1A + 1B: ZPA:k_batch (stride=64, side_device=gpu, transport=none)
    # =========================================================================
    tag_1a = "zpak_s64_gpu"
    need_1a = any(t not in summary["rho_curve"] for t in ("m1m2", "cb_stale", "lme_ms")) or ("cb_clean" not in summary["unrelated_gate"])
    if need_1a:
        xenv = {
            "AGENTKV_STRIDE": "64",
            "AGENTKV_SIDE_DEVICE": "gpu",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            "AGENTKV_TRANSPORT_MODE": "none",
        }
        print(f"=== Launching {tag_1a} on GPU {args.gpus} ===", flush=True)
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, tag_1a, out_dir, xenv)
        try:
            warmup_server(args.port, all_tasks["m1m2"][0], tag_1a, enabled=True)

            for tname in ("m1m2", "cb_stale", "lme_ms"):
                if tname in summary["rho_curve"]:
                    print(f"[Skip 1A {tname}: already in summary]", flush=True)
                    continue
                items = all_tasks[tname]
                rows_by_rho = {f"{r:.2f}": [] for r in rhos}
                t0_list = []
                t0_rids = []
                for row in items:
                    sp.flush_safe(args.port)
                    rid_key = row["id"]
                    sess = f"s1a_{tname}_{rid_key}"
                    t0_rid = sess + "_o"
                    t0r = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=t0_rid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    t0_list.append(round(t0r["ttft_ms"], 1))
                    t0_rids.append((t0_rid, len(row["p"]) + len(row["old"]) + len(row["s"])))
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
                            sampling_params=dict(temperature=0, max_new_tokens=32),
                        ))
                        em, f1 = live_ev.score_row(res["generated"], row)
                        rows_by_rho[rkey].append(dict(
                            id=rid_key, erid=erid, panel=row.get("panel", tname),
                            s_len=s_len, em=em, f1=round(f1, 2),
                            ttft_ms=round(res["ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1),
                        ))

                plans, splices, saved = parse_metrics_jsonl(out_dir / f"{tag_1a}.jsonl")
                summary["rho_curve"][tname] = {}
                for rho in rhos:
                    rkey = f"{rho:.2f}"
                    rrows = rows_by_rho[rkey]
                    r_ms_list, recomp_list, msim_list, mdiff_list = [], [], [], []
                    for rr in rrows:
                        pl = plans.get(rr["erid"], {})
                        spl = splices.get(rr["erid"], 0)
                        r_ms = float(pl.get("router_ms", 0.0))
                        recomp = max(0.0, 1.0 - spl / max(1, rr["s_len"]))
                        rr["router_ms"] = r_ms
                        rr["spliced_tokens"] = spl
                        rr["realized_recomp_frac"] = round(recomp, 4)
                        rr["max_sim"] = pl.get("max_sim", -1.0)
                        rr["max_diff"] = pl.get("max_diff", -1.0)
                        r_ms_list.append(r_ms)
                        recomp_list.append(recomp)
                        if rr["max_sim"] >= 0:
                            msim_list.append(rr["max_sim"])
                            mdiff_list.append(rr["max_diff"])
                    rec = dict(
                        n=len(rrows),
                        em=round(statistics.mean(x["em"] for x in rrows), 2),
                        f1=round(statistics.mean(x["f1"] for x in rrows), 2),
                        med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rrows), 1),
                        med_t0_ms=round(statistics.median(t0_list), 1),
                        med_router_ms=round(statistics.median(r_ms_list), 2),
                        p95_router_ms=round(sorted(r_ms_list)[int(0.95 * (len(r_ms_list) - 1))], 2),
                        mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp_list), 2),
                    )
                    if tname == "m1m2":
                        rec["m1_em"] = round(statistics.mean(x["em"] for x in rrows if str(x["panel"]).startswith("M1")), 2)
                        rec["m2_em"] = round(statistics.mean(x["em"] for x in rrows if str(x["panel"]).startswith("M2")), 2)
                    summary["rho_curve"][tname][rkey] = rec
                    print(f"[1A {tname:8s} | rho={rkey}] EM={rec['em']:6.2f}% F1={rec['f1']:5.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms | router={rec['med_router_ms']:5.2f}ms | realized_recomp={rec['mean_realized_recomp_pct']:5.2f}%", flush=True)

                # Also record stride=64, side_device=gpu memory telemetry from 1A (rho=0.15)
                if tname in ("m1m2", "cb_stale"):
                    gpu_kv_b, cpu_kv_b, cpu_gdn_b, tok_cnts, ck_cnts = [], [], [], [], []
                    for trid, tlen in t0_rids:
                        sv = saved.get(trid)
                        if sv:
                            gpu_kv_b.append(sv["gpu_kv_bytes"])
                            cpu_kv_b.append(sv["cpu_kv_bytes"])
                            cpu_gdn_b.append(sv["cpu_gdn_bytes"])
                            tok_cnts.append(sv["tokens"])
                            ck_cnts.append(sv["n_ckpts"])
                    summary["stride_device"].setdefault("s64_gpu", {})[tname] = dict(
                        summary["rho_curve"][tname]["0.15"],
                        med_tokens=int(statistics.median(tok_cnts)) if tok_cnts else 0,
                        med_n_ckpts=int(statistics.median(ck_cnts)) if ck_cnts else 0,
                        med_gpu_kv_mb=round(statistics.median(gpu_kv_b) / (1024**2), 2) if gpu_kv_b else 0.0,
                        med_cpu_kv_mb=round(statistics.median(cpu_kv_b) / (1024**2), 2) if cpu_kv_b else 0.0,
                        med_cpu_gdn_mb=round(statistics.median(cpu_gdn_b) / (1024**2), 2) if cpu_gdn_b else 0.0,
                        gpu_kb_per_tok=round(statistics.median(gpu_kv_b) / max(1, statistics.median(tok_cnts)) / 1024.0, 2) if gpu_kv_b else 0.0,
                        cpu_kb_per_tok=round((statistics.median(cpu_kv_b) + statistics.median(cpu_gdn_b)) / max(1, statistics.median(tok_cnts)) / 1024.0, 2) if cpu_gdn_b else 0.0,
                    )
                (out_dir / f"rows_1a_{tname}.json").write_text(json.dumps(rows_by_rho, indent=2))
                save_ckpt(out_dir, summary)

            # Stage 1B: Evaluate 72 clean (unrelated edit) items of CompactBench at rho=0.00 & rho=0.15
            if "cb_clean" not in summary["unrelated_gate"]:
                clean_rows = {"0.00": [], "0.15": []}
                for row in cb_clean:
                    sp.flush_safe(args.port)
                    rid_key = row["id"]
                    sess = f"s1b_clean_{rid_key}"
                    sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    for rho in (0.00, 0.15):
                        rkey = f"{rho:.2f}"
                        erid = encode_metadata(
                            f"{sess}_r{int(round(rho*100))}",
                            dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho),
                        )
                        res = sp.timed_request(args.port, dict(
                            input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=32),
                        ))
                        em, f1 = live_ev.score_row(res["generated"], row)
                        clean_rows[rkey].append(dict(
                            id=rid_key, erid=erid, s_len=s_len, em=em, f1=round(f1, 2),
                            ttft_ms=round(res["ttft_ms"], 1),
                        ))
                plans, splices, _ = parse_metrics_jsonl(out_dir / f"{tag_1a}.jsonl")
                for rkey, rrows in clean_rows.items():
                    for rr in rrows:
                        pl = plans.get(rr["erid"], {})
                        spl = splices.get(rr["erid"], 0)
                        rr["router_ms"] = float(pl.get("router_ms", 0.0))
                        rr["realized_recomp_frac"] = round(max(0.0, 1.0 - spl / max(1, rr["s_len"])), 4)
                        rr["max_sim"] = pl.get("max_sim", -1.0)
                        rr["max_diff"] = pl.get("max_diff", -1.0)
                    summary["unrelated_gate"][f"cb_clean_{rkey}"] = dict(
                        n=len(rrows),
                        em=round(statistics.mean(x["em"] for x in rrows), 2),
                        f1=round(statistics.mean(x["f1"] for x in rrows), 2),
                        med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rrows), 1),
                        mean_realized_recomp_pct=round(100.0 * statistics.mean(x["realized_recomp_frac"] for x in rrows), 2),
                        med_max_sim=round(statistics.median(x["max_sim"] for x in rrows), 4),
                        med_max_diff=round(statistics.median(x["max_diff"] for x in rrows), 4),
                    )
                summary["unrelated_gate"]["cb_clean"] = True
                (out_dir / "rows_1b_cb_clean.json").write_text(json.dumps(clean_rows, indent=2))
                save_ckpt(out_dir, summary)
                print(f"[1B cb_clean] 0.00={summary['unrelated_gate']['cb_clean_0.00']} | 0.15={summary['unrelated_gate']['cb_clean_0.15']}", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # =========================================================================
    # Stage 1C: Stride x Side-Device Matrix + Same-Hardware live_stock Baseline
    # =========================================================================
    configs_1c = [
        ("s256_gpu", "256", "gpu"),
        ("s512_gpu", "512", "gpu"),
        ("s256_cpu", "256", "pinned_cpu"),
        ("s64_cpu",  "64",  "pinned_cpu"),
    ]
    for cfg_tag, stride_s, sdev in configs_1c:
        if cfg_tag in summary["stride_device"] and all(t in summary["stride_device"][cfg_tag] for t in ("m1m2", "cb_stale")):
            print(f"[Skip 1C {cfg_tag}: already done]", flush=True)
            continue
        xenv = {
            "AGENTKV_STRIDE": stride_s,
            "AGENTKV_SIDE_DEVICE": sdev,
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            "AGENTKV_TRANSPORT_MODE": "none",
        }
        print(f"=== Launching 1C {cfg_tag} (stride={stride_s}, side={sdev}) on GPU {args.gpus} ===", flush=True)
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, f"c1c_{cfg_tag}", out_dir, xenv)
        try:
            warmup_server(args.port, all_tasks["m1m2"][0], cfg_tag, enabled=True)
            summary["stride_device"].setdefault(cfg_tag, {})
            for tname in ("m1m2", "cb_stale"):
                items = all_tasks[tname]
                rows, t0_list, t0_rids = [], [], []
                for row in items:
                    sp.flush_safe(args.port)
                    rid_key = row["id"]
                    sess = f"s1c_{cfg_tag}_{tname}_{rid_key}"
                    t0_rid = sess + "_o"
                    t0r = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=t0_rid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    t0_list.append(round(t0r["ttft_ms"], 1))
                    t0_rids.append(t0_rid)
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    erid = encode_metadata(
                        sess + "_e",
                        dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=0.15),
                    )
                    res = sp.timed_request(args.port, dict(
                        input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=32),
                    ))
                    em, f1 = live_ev.score_row(res["generated"], row)
                    rows.append(dict(
                        id=rid_key, erid=erid, panel=row.get("panel", tname),
                        s_len=s_len, em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1),
                    ))
                plans, splices, saved = parse_metrics_jsonl(out_dir / f"c1c_{cfg_tag}.jsonl")
                r_ms_list = [float(plans.get(r["erid"], {}).get("router_ms", 0.0)) for r in rows]
                recomp_list = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                gpu_kv_b, cpu_kv_b, cpu_gdn_b, tok_cnts, ck_cnts = [], [], [], [], []
                for trid in t0_rids:
                    sv = saved.get(trid)
                    if sv:
                        gpu_kv_b.append(sv["gpu_kv_bytes"])
                        cpu_kv_b.append(sv["cpu_kv_bytes"])
                        cpu_gdn_b.append(sv["cpu_gdn_bytes"])
                        tok_cnts.append(sv["tokens"])
                        ck_cnts.append(sv["n_ckpts"])
                rec = dict(
                    n=len(rows),
                    em=round(statistics.mean(x["em"] for x in rows), 2),
                    f1=round(statistics.mean(x["f1"] for x in rows), 2),
                    med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rows), 1),
                    med_t0_ms=round(statistics.median(t0_list), 1),
                    med_router_ms=round(statistics.median(r_ms_list), 2),
                    mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp_list), 2),
                    med_tokens=int(statistics.median(tok_cnts)) if tok_cnts else 0,
                    med_n_ckpts=int(statistics.median(ck_cnts)) if ck_cnts else 0,
                    med_gpu_kv_mb=round(statistics.median(gpu_kv_b) / (1024**2), 2) if gpu_kv_b else 0.0,
                    med_cpu_kv_mb=round(statistics.median(cpu_kv_b) / (1024**2), 2) if cpu_kv_b else 0.0,
                    med_cpu_gdn_mb=round(statistics.median(cpu_gdn_b) / (1024**2), 2) if cpu_gdn_b else 0.0,
                    gpu_kb_per_tok=round(statistics.median(gpu_kv_b) / max(1, statistics.median(tok_cnts)) / 1024.0, 2) if gpu_kv_b else 0.0,
                    cpu_kb_per_tok=round((statistics.median(cpu_kv_b) + statistics.median(cpu_gdn_b)) / max(1, statistics.median(tok_cnts)) / 1024.0, 2) if cpu_gdn_b else 0.0,
                )
                if tname == "m1m2":
                    rec["m1_em"] = round(statistics.mean(x["em"] for x in rows if str(x["panel"]).startswith("M1")), 2)
                    rec["m2_em"] = round(statistics.mean(x["em"] for x in rows if str(x["panel"]).startswith("M2")), 2)
                summary["stride_device"][cfg_tag][tname] = rec
                print(f"[1C {cfg_tag:8s} | {tname:8s}] EM={rec['em']:6.2f}% | T0={rec['med_t0_ms']:6.1f}ms | TTFT={rec['med_ttft_ms']:6.1f}ms | router={rec['med_router_ms']:5.2f}ms | GPU_KV={rec['med_gpu_kv_mb']:.1f}MB ({rec['gpu_kb_per_tok']}KB/t) | CPU={rec['med_cpu_kv_mb']+rec['med_cpu_gdn_mb']:.1f}MB ({rec['cpu_kb_per_tok']}KB/t, ckpts={rec['med_n_ckpts']})", flush=True)
                save_ckpt(out_dir, summary)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # Same-hardware live_stock (100% prefill, AGENTKV_ENABLED=0) on A800-80G GPU 1
    if any(t not in summary["live_stock"] for t in ("m1m2", "cb_stale", "lme_ms")):
        print(f"=== Launching live_stock (AGENTKV_ENABLED=0) on GPU {args.gpus} ===", flush=True)
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, "c1c_stock", out_dir, {"AGENTKV_ENABLED": "0"})
        try:
            warmup_server(args.port, all_tasks["m1m2"][0], "stock", enabled=False)
            for tname in ("m1m2", "cb_stale", "lme_ms"):
                if tname in summary["live_stock"]:
                    continue
                items = all_tasks[tname]
                rows, t0_list = [], []
                for row in items:
                    sp.flush_safe(args.port)
                    rid_key = row["id"]
                    t0r = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], rid=f"stk_{tname}_{rid_key}_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    t0_list.append(round(t0r["ttft_ms"], 1))
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"], rid=f"stk_{tname}_{rid_key}_e", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=32),
                    ))
                    em, f1 = live_ev.score_row(res["generated"], row)
                    rows.append(dict(id=rid_key, panel=row.get("panel", tname), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = dict(
                    n=len(rows),
                    em=round(statistics.mean(x["em"] for x in rows), 2),
                    f1=round(statistics.mean(x["f1"] for x in rows), 2),
                    med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rows), 1),
                    med_t0_ms=round(statistics.median(t0_list), 1),
                )
                if tname == "m1m2":
                    rec["m1_em"] = round(statistics.mean(x["em"] for x in rows if str(x["panel"]).startswith("M1")), 2)
                    rec["m2_em"] = round(statistics.mean(x["em"] for x in rows if str(x["panel"]).startswith("M2")), 2)
                summary["live_stock"][tname] = rec
                print(f"[1C live_stock | {tname:8s}] EM={rec['em']:6.2f}% F1={rec['f1']:5.2f} | T0={rec['med_t0_ms']:6.1f}ms | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
                save_ckpt(out_dir, summary)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print("STEP1_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
