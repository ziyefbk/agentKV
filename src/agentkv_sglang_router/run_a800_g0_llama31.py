# SPDX-License-Identifier: Apache-2.0
"""GPU 0 on A800-80G ONLY: Cross-Family Non-Qwen Validation on Meta Llama-3.1-8B-Instruct!
Evaluates Llama-3.1-8B-Instruct across:
  1. Core benchmarks: m1m2 (40), cb_stale (41), lme_ms (133) + 7-point rho Pareto curve on m1m2 & cb_stale
  2. Official LoCoMo (119) + Append-Only + SGLang RadixCache + GT downstream evidence-block recall
  3. Letta-8Turn (40 x 8 = 320 chained core_memory_replace turns: Stock, Append+Radix, SCR 0%, AgentKVShift, ZPA-K 15%)
  4. Official LongBench (2wikimqa=100, musique=100, repobench-p=100)
"""
import os
import argparse, json, os, statistics, subprocess, sys
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_compactbench as cb
from run_step1_a800_g1 import parse_metrics_jsonl
import gap_eval_utils as gu
from transformers import AutoTokenizer


def start_a800_server(model_path, gpus, port, tag, out_dir, enabled, extra_env, mem_frac=0.76, enable_radix=False, max_reqs=8):
    assert str(gpus) in ("0", "4", "6"), f"STRICT SAFETY: Only GPUs 0,4,6 authorized on A800, got {gpus}"
    assert all(m <= 16 for m in mab.gpu_mem(gpus)), f"GPU {gpus} busy: {mab.gpu_mem(gpus)}"
    model_kind = mab._detect_model_kind(model_path)
    storage_dir = out_dir / f"storage_{tag}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpus),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{R_ROOT}/agentkv/_site:{R_ROOT}:{ORIG_ROOT}",
        AGENTKV_ENABLED="1" if enabled else "0",
        AGENTKV_MODEL=model_kind,
        AGENTKV_SIDE_DEVICE="pinned_cpu",
        AGENTKV_SIDE_SESSIONS="4",
        AGENTKV_STRIDE="256",
        AGENTKV_TRANSPORT_MODE="none",
        AGENTKV_POST_REPAIR_HORIZON="0",
        AGENTKV_SCALAR_VERIFY="0",
        AGENTKV_PDRC_STRIDE="0",
        AGENTKV_METRICS_PATH=str(out_dir / f"{tag}.jsonl"),
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        HF_HUB_OFFLINE="1",
    )
    env.update(extra_env)
    for var, name in [
        ("HF_HOME", "hf"), ("XDG_CACHE_HOME", "xdg"), ("TRITON_CACHE_DIR", "triton"),
        ("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("CUDA_CACHE_PATH", "cuda"), ("TVM_FFI_CACHE_DIR", "tvm_ffi"),
        ("TMPDIR", "tmp"), ("PIP_CACHE_DIR", "pip"),
    ]:
        d = ORIG_ROOT / "cache" / name
        d.mkdir(parents=True, exist_ok=True)
        env[var] = str(d)
    env["PATH"] = str(Path(mab.PYTHON).parent) + ":" + env["PATH"]
    cmd = [
        mab.PYTHON, "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--tp-size", "1", "--dtype", "bfloat16",
        "--mem-fraction-static", str(mem_frac),
        "--max-running-requests", str(max_reqs),
        "--context-length", "32768",
        "--chunked-prefill-size", "1024",
        "--attention-backend", "flashinfer",
        "--disable-cuda-graph", "--disable-overlap-schedule",
        "--file-storage-path", str(storage_dir),
    ]
    if not enable_radix:
        cmd.append("--disable-radix-cache")
    if model_kind == "hybrid":
        cmd.extend(["--mm-feature-transport", "cpu"])
    (out_dir / f"{tag}.jsonl").write_text("")
    logf = (out_dir / f"{tag}.log").open("w")
    proc = subprocess.Popen(cmd, env=env, cwd=R_ROOT, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(900):
        assert proc.poll() is None, f"Server {tag} exited early; check {out_dir}/{tag}.log"
        try:
            with mab.http(port, "health"):
                break
        except OSError:
            import time; time.sleep(1)
    else:
        raise TimeoutError(f"Server {tag} timeout")
    return proc, logf


def build_universal_letta_8turn(tok):
    raw = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/extra/multihop_probe/panel_multihop.json").read_text())
    llama = gu.is_llama_family(tok)
    notes = [
        "\n[core_memory_replace rev=1 | source=user_turn | status=committed]\n",
        "\n[core_memory_replace rev=2 | source=sleep_time_consolidation | verified_by=memory_daemon_v2 | status=active_rollback]\n",
        "\n[core_memory_replace rev=3 | status=hotfix]\n",
        "\n[core_memory_replace rev=4 | source=conflict_resolver | audit_note=superseded_prior_entry_after_session_sync | status=committed]\n",
        "\n[core_memory_replace rev=5 | source=agent_tool_call | sync_epoch=5]\n",
        "\n[core_memory_replace rev=6 | source=background_compactor | detail=reconciled_workspace_and_user_profile_block_state_v6 | status=verified]\n",
        "\n[core_memory_replace rev=7 | rev_tag=7]\n",
        "\n[core_memory_replace rev=8 | source=final_session_commit | integrity_check=passed_all_assertions]\n",
    ]
    chains = []
    for item in raw:
        p_raw = (
            "Letta Stateful Agent Runtime. The <core_memory> XML block below is updated in-place "
            "via core_memory_replace() and holds the authoritative current state. Historical logs never override <core_memory>.\n"
            + item["P_text"]
        )
        e0_raw = "<core_memory>\n<active_state>\n" + gu.sanitize_body_for_model(item["E_old_text"], llama) + "\n</active_state>\n</core_memory>\n"
        probe = item["probe"]
        opts = probe["options"]
        q_prompt = f"{probe['question']}\nOptions:\n" + "\n".join(f"- {o}" for o in opts) + "\nAnswer with ONLY the exact option text."
        p_ids, e0_ids, _, s_ids, q_ids, _ = gu.encode_pesq(tok, p_raw, e0_raw, e0_raw, item["S_text"], q_prompt)
        turns = []
        for t_idx in range(8):
            t_num = t_idx + 1
            use_new = (t_num % 2 == 1)
            base_e = gu.sanitize_body_for_model(item["E_new_text"] if use_new else item["E_old_text"], llama)
            ans = probe["answer"] if use_new else probe["stale"]
            stl = probe["stale"] if use_new else probe["answer"]
            et_txt = "<core_memory>\n<active_state>\n" + base_e + notes[t_idx] + "</active_state>\n</core_memory>\n"
            et_ids = tok.encode(et_txt, add_special_tokens=False)
            app_txt = f"\n[Tool core_memory_replace turn={t_num}]: Updated authoritative <core_memory> active_state to:\n{base_e}{notes[t_idx]}\n"
            turns.append(dict(turn=t_num, e_ids=et_ids, app_ev_ids=tok.encode(app_txt, add_special_tokens=False), answers=ans, stale=stl, options=opts))
        chains.append(dict(id=item["id"], panel=item.get("panel", "M"), p=p_ids, e0=e0_ids, s=s_ids, q_ids=q_ids, turns=turns))
    return chains


def summarize_rows(rows, tname, stock_ttft=None, plans=None, splices=None):
    em_avg = statistics.mean(r["em"] for r in rows)
    f1_avg = statistics.mean(r["f1"] for r in rows)
    med_ttft = statistics.median(r["ttft_ms"] for r in rows)
    rec = dict(n=len(rows), em=round(em_avg, 2), f1=round(f1_avg, 2), med_ttft_ms=round(med_ttft, 1))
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
                if gt:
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
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--port", type=int, default=31700)
    ap.add_argument("--out-dir", default=os.environ.get("AGENTKV_OUT_ROOT", "results_out") + "/a800_final/g0_llama31")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_llama31.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {"tasks": {}, "rho_curve": {}, "letta_8turn": {}}

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tasks = gu.load_core_tasks_universal(tok)
    tasks["locomo"] = gu.load_locomo_items(tok, per_conv=12)
    tasks.update(gu.load_longbench_universal(tok, n_per_task=100))
    chains = build_universal_letta_8turn(tok)
    for t in tasks:
        summary["tasks"].setdefault(t, {})
    stock_ttft = {t: summary["tasks"][t]["live_stock"]["med_ttft_ms"] for t in tasks if "live_stock" in summary["tasks"].get(t, {})}
    print(f"=== Llama-3.1-8B-Instruct on GPU {args.gpus}: tasks={ {k:len(v) for k,v in tasks.items()} }, chains={len(chains)}x8 ===", flush=True)

    # 1. live_stock
    if any("live_stock" not in summary["tasks"][t] for t in tasks) or "live_stock" not in summary["letta_8turn"]:
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "stock", out_dir, False, {})
        try:
            for tname, items in tasks.items():
                if "live_stock" in summary["tasks"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(input_ids=row["p"]+row["new"]+row["s"]+row["q_ids"], rid=f"stk_{tname}_{row['id']}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], panel=row.get("panel", tname), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = summarize_rows(rows, tname)
                stock_ttft[tname] = rec["med_ttft_ms"]
                rec["ttft_speedup"] = 1.00
                summary["tasks"][tname]["live_stock"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | live_stock | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
            if "live_stock" not in summary["letta_8turn"]:
                by_t = {str(t): [] for t in range(1, 9)}
                all_r = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    for td in ch["turns"]:
                        res = sp.timed_request(args.port, dict(input_ids=ch["p"]+td["e_ids"]+ch["s"]+ch["q_ids"], rid=f"stk_c8_{ch['id']}_{td['turn']}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        ro = dict(id=ch["id"], turn=td["turn"], em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        by_t[str(td["turn"])].append(ro); all_r.append(ro)
                summary["letta_8turn"]["live_stock"] = dict(
                    overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(statistics.median(r["ttft_ms"] for r in all_r), 1), ttft_speedup=1.00,
                )
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | Letta-8Turn | live_stock] Overall={summary['letta_8turn']['live_stock']['overall_em']}% | TTFT={summary['letta_8turn']['live_stock']['med_turn_ttft_ms']}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 2. append_only_radix on LoCoMo & Letta-8Turn
    if "append_only_radix" not in summary["tasks"]["locomo"] or "append_only_radix" not in summary["letta_8turn"]:
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "append_radix", out_dir, False, {}, enable_radix=True)
        try:
            if "append_only_radix" not in summary["tasks"]["locomo"]:
                app_hdr = tok.encode("\n[core_memory_replace]: Updated authoritative memory:\n", add_special_tokens=False)
                rows = []
                for row in tasks["locomo"]:
                    sp.flush_safe(args.port)
                    base_d = row["p"] + row["old"] + row["s"]
                    sp.timed_request(args.port, dict(input_ids=base_d, rid=f"appl_{row['id']}_0", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    res = sp.timed_request(args.port, dict(input_ids=base_d + app_hdr + row["new"] + row["q_ids"], rid=f"appl_{row['id']}_1", stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = summarize_rows(rows, "locomo", stock_ttft=stock_ttft)
                summary["tasks"]["locomo"]["append_only_radix"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | append_radix | locomo     ] EM={rec['em']}% F1={rec['f1']} | TTFT={rec['med_ttft_ms']}ms ({rec.get('ttft_speedup', 0)}x)", flush=True)
            if "append_only_radix" not in summary["letta_8turn"]:
                by_t = {str(t): [] for t in range(1, 9)}
                all_r = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    rdoc = list(ch["p"] + ch["e0"] + ch["s"])
                    sp.timed_request(args.port, dict(input_ids=rdoc, rid=f"app8_{ch['id']}_0", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    for td in ch["turns"]:
                        rdoc = rdoc + td["app_ev_ids"]
                        res = sp.timed_request(args.port, dict(input_ids=rdoc + ch["q_ids"], rid=f"app8_{ch['id']}_{td['turn']}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        ro = dict(id=ch["id"], turn=td["turn"], em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        by_t[str(td["turn"])].append(ro); all_r.append(ro)
                stk8 = summary["letta_8turn"]["live_stock"]["med_turn_ttft_ms"]
                med8 = statistics.median(r["ttft_ms"] for r in all_r)
                summary["letta_8turn"]["append_only_radix"] = dict(
                    overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(med8, 1), ttft_speedup=round(stk8 / max(0.1, med8), 2),
                )
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | Letta-8Turn | append_radix] Overall={summary['letta_8turn']['append_only_radix']['overall_em']}% | TTFT={med8:.1f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 3. live_agentkvshift
    if any("live_agentkvshift" not in summary["tasks"][t] for t in tasks) or "live_agentkvshift" not in summary["letta_8turn"]:
        xenv_sh = {"AGENTKV_STRIDE": "256", "AGENTKV_PDRC_STRIDE": "512", "AGENTKV_PDRC_PROBE": "16", "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2"}
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "shift", out_dir, True, xenv_sh)
        try:
            for tname, items in tasks.items():
                if "live_agentkvshift" in summary["tasks"][tname]:
                    continue
                rows = []
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"shf_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                    res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], panel=row.get("panel", tname), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = summarize_rows(rows, tname, stock_ttft=stock_ttft)
                summary["tasks"][tname]["live_agentkvshift"] = rec
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | agentkvshift | {tname:11s}] EM={rec['em']:6.2f}% F1/ES={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec.get('ttft_speedup', 0)}x)", flush=True)
            if "live_agentkvshift" not in summary["letta_8turn"]:
                by_t = {str(t): [] for t in range(1, 9)}
                all_r = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    prev_s = f"sh8_{ch['id']}_0"
                    sp.timed_request(args.port, dict(input_ids=ch["p"]+ch["e0"]+ch["s"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    for td in ch["turns"]:
                        next_s = f"sh8_{ch['id']}_{td['turn']}"
                        pref = ch["p"] + td["e_ids"]
                        body = pref + ch["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(ch["s"]), repair_token_spans=[])
                        if td["turn"] < 8:
                            meta["save_as"] = next_s; meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(input_ids=body+ch["q_ids"], extra_key=prev_s, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=24)))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        ro = dict(id=ch["id"], turn=td["turn"], em=100.0 if ok else 0.0, ttft_ms=round(res["ttft_ms"], 1))
                        by_t[str(td["turn"])].append(ro); all_r.append(ro)
                        prev_s = next_s
                stk8 = summary["letta_8turn"]["live_stock"]["med_turn_ttft_ms"]
                med8 = statistics.median(r["ttft_ms"] for r in all_r)
                summary["letta_8turn"]["live_agentkvshift"] = dict(
                    overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(med8, 1), ttft_speedup=round(stk8 / max(0.1, med8), 2),
                )
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | Letta-8Turn | agentkvshift] Overall={summary['letta_8turn']['live_agentkvshift']['overall_em']}% | TTFT={med8:.1f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # 4. ZPA:k_batch -> TRUE live_scr (0%) + zpa_k (15%) + 7-pt rho curve + Letta-8Turn!
    need_zpa = any(m not in summary["tasks"][t] for t in tasks for m in ("live_scr", "zpa_k")) or any(m not in summary["letta_8turn"] for m in ("live_scr", "zpa_k"))
    if need_zpa:
        xenv_zpa = {"AGENTKV_STRIDE": "256", "AGENTKV_SIDE_DEVICE": "pinned_cpu", "AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}
        proc, logf = start_a800_server(args.model_path, args.gpus, args.port, "zpak", out_dir, True, xenv_zpa)
        try:
            for tname, items in tasks.items():
                if "live_scr" in summary["tasks"][tname] and "zpa_k" in summary["tasks"][tname]:
                    continue
                rhos = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30] if tname in ("m1m2", "cb_stale") else [0.00, 0.15]
                rows_by = {f"{r:.2f}": [] for r in rhos}
                max_new = 48 if tname == "repobench-p" else 32
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"zpa_{tname}_{row['id']}"
                    sp.timed_request(args.port, dict(input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    for rho in rhos:
                        erid = encode_metadata(f"{sess}_r{int(round(rho*100))}", dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho))
                        res = sp.timed_request(args.port, dict(input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=max_new)))
                        em, f1 = gu.score_universal(res["generated"], row)
                        rows_by[f"{rho:.2f}"].append(dict(id=row["id"], erid=erid, panel=row.get("panel", tname), s_len=s_len, gt_blocks=row.get("gt_blocks", []), em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak.jsonl")
                summary["tasks"][tname]["live_scr"] = summarize_rows(rows_by["0.00"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
                summary["tasks"][tname]["zpa_k"] = summarize_rows(rows_by["0.15"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices)
                if len(rhos) > 2:
                    summary["rho_curve"][tname] = {f"{r:.2f}": summarize_rows(rows_by[f"{r:.2f}"], tname, stock_ttft=stock_ttft, plans=plans, splices=splices) for r in rhos}
                sum_path.write_text(json.dumps(summary, indent=2))
                r0, r15 = summary["tasks"][tname]["live_scr"], summary["tasks"][tname]["zpa_k"]
                print(f"[Llama-3.1 | live_scr     | {tname:11s}] EM={r0['em']:6.2f}% F1/ES={r0['f1']:6.2f} | TTFT={r0['med_ttft_ms']:6.1f}ms ({r0.get('ttft_speedup',0)}x) | recomp={r0.get('mean_realized_recomp_pct',0)}%", flush=True)
                print(f"[Llama-3.1 | ZPA-K (15%)  | {tname:11s}] EM={r15['em']:6.2f}% F1/ES={r15['f1']:6.2f} | TTFT={r15['med_ttft_ms']:6.1f}ms ({r15.get('ttft_speedup',0)}x) | router={r15.get('med_router_ms',0)}ms", flush=True)

            for mkey, rho in [("live_scr", 0.00), ("zpa_k", 0.15)]:
                if mkey in summary["letta_8turn"]:
                    continue
                by_t = {str(t): [] for t in range(1, 9)}
                all_r = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    prev_s = f"{mkey}_8_{ch['id']}_0"
                    sp.timed_request(args.port, dict(input_ids=ch["p"]+ch["e0"]+ch["s"], extra_key=prev_s, rid=prev_s+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    for td in ch["turns"]:
                        next_s = f"{mkey}_8_{ch['id']}_{td['turn']}"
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
                plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak.jsonl")
                stk8 = summary["letta_8turn"]["live_stock"]["med_turn_ttft_ms"]
                med8 = statistics.median(r["ttft_ms"] for r in all_r)
                recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in all_r]
                summary["letta_8turn"][mkey] = dict(
                    overall_em=round(statistics.mean(r["em"] for r in all_r), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_t[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(med8, 1), ttft_speedup=round(stk8 / max(0.1, med8), 2),
                    mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2),
                )
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[Llama-3.1 | Letta-8Turn | {mkey:12s}] Overall={summary['letta_8turn'][mkey]['overall_em']}% | TTFT={med8:.1f}ms ({summary['letta_8turn'][mkey]['ttft_speedup']}x) | recomp={summary['letta_8turn'][mkey]['mean_realized_recomp_pct']}%", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print("G0_LLAMA31_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
