# SPDX-License-Identifier: Apache-2.0
"""Real Production System 1: Letta (MemGPT) <core_memory> In-Place Memory Engine
on caotianci-202 GPUs 4-7 ONLY (Dense Qwen3-8B & Hybrid Qwen3.5-9B).
Evaluates:
  1A. letta_locomo (119 official LoCoMo multi-session items with Letta <core_memory> XML layout + GT block recall)
  1B. letta_chained_8turn (40 ~12K sessions x 8 consecutive un-refreshed core_memory_replace calls = 320 live turns/mode,
      comparing Live Stock, Append-Only + SGLang RadixCache, Chained SCR 0%, Chained AgentKVShift, Chained AgentKV ZPA-K + gdn_none).
"""
import os
import argparse, collections, json, os, statistics, subprocess, sys, time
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


def start_202_server(model_path, gpus, port, tag, out_dir, enabled, extra_env, enable_radix=False, use_router_plugin=True):
    assert str(gpus) in ("4", "5", "6", "7"), f"STRICT SAFETY: Only GPUs 4-7 allowed on 202, got {gpus}"
    assert all(m <= 16 for m in mab.gpu_mem(gpus)), f"GPU {gpus} busy: {mab.gpu_mem(gpus)}"
    model_kind = mab._detect_model_kind(model_path)
    storage_dir = out_dir / f"storage_{tag}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    plug_root = R_ROOT if use_router_plugin else ORIG_ROOT
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpus),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{plug_root}/agentkv/_site:{plug_root}:{ORIG_ROOT}",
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
        "--mem-fraction-static", "0.72",
        "--max-running-requests", "8",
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
            time.sleep(1)
    else:
        raise TimeoutError(f"Server {tag} timeout")
    return proc, logf


def build_letta_locomo(tok):
    base = gu.load_locomo_items(tok, per_conv=12)
    sys_hdr = tok.encode(
        "<|im_start|>system\nYou are a Letta (MemGPT) stateful memory agent. "
        "Your <core_memory> block below is edited in-place via core_memory_replace() and always reflects "
        "consolidated authoritative user memory ahead of the <fifo_message_buffer>.\n",
        add_special_tokens=False,
    )
    cm_open = tok.encode(
        "<core_memory>\n<persona>Long-term memory assistant tracking user events, dates, and relationships.</persona>\n<human>\n",
        add_special_tokens=False,
    )
    cm_close = tok.encode("\n</human>\n</core_memory>\n<fifo_message_buffer>\n", add_special_tokens=False)
    buf_close = tok.encode("\n</fifo_message_buffer><|im_end|>\n", add_special_tokens=False)
    out = []
    for it in base:
        # Keep exact suffix block alignment for GT recall by putting cm_close at end of E and buf_close at start of q_ids!
        it2 = dict(it)
        it2["p"] = sys_hdr + it["p"] + cm_open
        it2["old"] = it["old"] + cm_close
        it2["new"] = it["new"] + cm_close
        it2["q_ids"] = buf_close + it["q_ids"]
        out.append(it2)
    return out


def build_letta_8turn_chains(tok):
    raw = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/extra/multihop_probe/panel_multihop.json").read_text())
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
        p_txt = (
            "<|im_start|>system\nLetta Stateful Agent Runtime. The <core_memory> XML block below is updated in-place "
            "via core_memory_replace() and holds the authoritative current state. Historical tool/chat logs in "
            "<fifo_message_buffer> never override <core_memory>.<|im_end|>\n"
            + item["P_text"]
        )
        e_old_raw = "<core_memory>\n<active_state>\n" + item["E_old_text"] + "\n</active_state>\n</core_memory>\n"
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        e0_ids = tok.encode(e_old_raw, add_special_tokens=False)
        s_ids = tok.encode(item["S_text"], add_special_tokens=False)
        probe = item["probe"]
        opts = probe["options"]
        q_prompt = (
            f"{probe['question']}\nOptions:\n"
            + "\n".join(f"- {o}" for o in opts)
            + "\nAnswer with ONLY the exact option text."
        )
        q_ids = tok.encode(
            f"<|im_start|>user\n{q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
        turns = []
        for t_idx in range(8):
            t_num = t_idx + 1
            use_new = (t_num % 2 == 1)
            base_e_txt = item["E_new_text"] if use_new else item["E_old_text"]
            ans = probe["answer"] if use_new else probe["stale"]
            stl = probe["stale"] if use_new else probe["answer"]
            et_txt = "<core_memory>\n<active_state>\n" + base_e_txt + notes[t_idx] + "</active_state>\n</core_memory>\n"
            et_ids = tok.encode(et_txt, add_special_tokens=False)
            app_ev_txt = (
                f"\n<|im_start|>tool\n[core_memory_replace turn={t_num}]: Updated authoritative <core_memory> active_state to:\n"
                f"{base_e_txt}{notes[t_idx]}<|im_end|>\n"
            )
            app_ev_ids = tok.encode(app_ev_txt, add_special_tokens=False)
            turns.append(dict(
                turn=t_num, e_ids=et_ids, app_ev_ids=app_ev_ids,
                answers=ans, stale=stl, options=opts,
            ))
        chains.append(dict(
            id=item["id"], panel=item.get("panel", "M"),
            p=p_ids, e0=e0_ids, s=s_ids, q_ids=q_ids, turns=turns,
        ))
    return chains


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_sys1_letta.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {
        "model": Path(args.model_path).name, "letta_locomo": {}, "letta_chained_8turn": {}
    }

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model_kind = mab._detect_model_kind(args.model_path)
    loc_items = build_letta_locomo(tok)
    chains = build_letta_8turn_chains(tok)
    mname_disp = Path(args.model_path).name
    print(f"=== System 1 Letta ({mname_disp}, {model_kind}) on GPU {args.gpus}: locomo={len(loc_items)}, chains={len(chains)}x8 ===", flush=True)

    # -------------------------------------------------------------------------
    # Mode 1: live_stock (100% full re-prefill on both 1A & 1B)
    # -------------------------------------------------------------------------
    if "live_stock" not in summary["letta_locomo"] or "live_stock" not in summary["letta_chained_8turn"]:
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "stock", out_dir, False, {})
        try:
            # Warmup
            w = loc_items[0]
            sp.timed_request(args.port, dict(input_ids=w["p"]+w["new"]+w["s"]+w["q_ids"], rid="wu_stk", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            if "live_stock" not in summary["letta_locomo"]:
                rows = []
                for row in loc_items:
                    sp.flush_safe(args.port)
                    res = sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"],
                        rid=f"stk_loc_{row['id']}", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=32),
                    ))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                rec = dict(
                    n=len(rows),
                    em=round(statistics.mean(r["em"] for r in rows), 2),
                    f1=round(statistics.mean(r["f1"] for r in rows), 2),
                    med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1),
                    ttft_speedup=1.00,
                )
                summary["letta_locomo"]["live_stock"] = rec
                (out_dir / "rows_locomo_stock.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Letta-LoCoMo | live_stock] EM={rec['em']:6.2f}% F1={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)

            if "live_stock" not in summary["letta_chained_8turn"]:
                by_turn = {str(t): [] for t in range(1, 9)}
                all_rows = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    for td in ch["turns"]:
                        t = td["turn"]
                        res = sp.timed_request(args.port, dict(
                            input_ids=ch["p"] + td["e_ids"] + ch["s"] + ch["q_ids"],
                            rid=f"stk_c8_{ch['id']}_t{t}", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=24),
                        ))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        em = 100.0 if ok else 0.0
                        r_obj = dict(id=ch["id"], panel=ch["panel"], turn=t, em=em, ttft_ms=round(res["ttft_ms"], 1))
                        by_turn[str(t)].append(r_obj)
                        all_rows.append(r_obj)
                rec = dict(
                    n_turns_total=len(all_rows),
                    overall_em=round(statistics.mean(r["em"] for r in all_rows), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_turn[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(statistics.median(r["ttft_ms"] for r in all_rows), 1),
                    mean_8turn_sum_ttft_ms=round(sum(r["ttft_ms"] for r in all_rows) / len(chains), 1),
                    ttft_speedup=1.00,
                )
                summary["letta_chained_8turn"]["live_stock"] = rec
                (out_dir / "rows_c8_stock.json").write_text(json.dumps(all_rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Letta-8Turn  | live_stock] Overall={rec['overall_em']:6.2f}% T1={rec['turn_em']['1']}% T8={rec['turn_em']['8']}% | med_TTFT={rec['med_turn_ttft_ms']:6.1f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # Mode 2: append_only_radix on 1B (Native SGLang RadixAttention, appending updates at tail!)
    # -------------------------------------------------------------------------
    if "append_only_radix" not in summary["letta_chained_8turn"]:
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "append_radix", out_dir, False, {}, enable_radix=True)
        try:
            by_turn = {str(t): [] for t in range(1, 9)}
            all_rows = []
            for ch in chains:
                sp.flush_safe(args.port)
                running_doc = list(ch["p"] + ch["e0"] + ch["s"])
                # Prime Turn 0 into SGLang RadixCache
                sp.timed_request(args.port, dict(
                    input_ids=running_doc, rid=f"app_c8_{ch['id']}_t0", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                ))
                for td in ch["turns"]:
                    t = td["turn"]
                    running_doc = running_doc + td["app_ev_ids"]
                    res = sp.timed_request(args.port, dict(
                        input_ids=running_doc + ch["q_ids"],
                        rid=f"app_c8_{ch['id']}_t{t}", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=24),
                    ))
                    ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                    em = 100.0 if ok else 0.0
                    r_obj = dict(id=ch["id"], panel=ch["panel"], turn=t, em=em, ttft_ms=round(res["ttft_ms"], 1), prompt_toks=len(running_doc))
                    by_turn[str(t)].append(r_obj)
                    all_rows.append(r_obj)
            stk_t = summary["letta_chained_8turn"]["live_stock"]["med_turn_ttft_ms"]
            med_t = statistics.median(r["ttft_ms"] for r in all_rows)
            rec = dict(
                n_turns_total=len(all_rows),
                overall_em=round(statistics.mean(r["em"] for r in all_rows), 2),
                turn_em={str(t): round(statistics.mean(r["em"] for r in by_turn[str(t)]), 2) for t in range(1, 9)},
                med_turn_ttft_ms=round(med_t, 1),
                mean_8turn_sum_ttft_ms=round(sum(r["ttft_ms"] for r in all_rows) / len(chains), 1),
                ttft_speedup=round(stk_t / max(0.1, med_t), 2),
            )
            summary["letta_chained_8turn"]["append_only_radix"] = rec
            (out_dir / "rows_c8_append_radix.json").write_text(json.dumps(all_rows, indent=2))
            sum_path.write_text(json.dumps(summary, indent=2))
            print(f"[{mname_disp} | Letta-8Turn  | append_radix] Overall={rec['overall_em']:6.2f}% T1={rec['turn_em']['1']}% T8={rec['turn_em']['8']}% | med_TTFT={rec['med_turn_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # Mode 3: live_agentkvshift (gamma=1, Wiener KV shift + boundary probe)
    # -------------------------------------------------------------------------
    if "live_agentkvshift" not in summary["letta_locomo"] or "live_agentkvshift" not in summary["letta_chained_8turn"]:
        if model_kind == "hybrid":
            xenv_sh = {"AGENTKV_STRIDE": "64", "AGENTKV_PDRC_STRIDE": "1024", "AGENTKV_PDRC_PROBE": "64", "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2"}
        else:
            xenv_sh = {"AGENTKV_STRIDE": "256", "AGENTKV_PDRC_STRIDE": "512", "AGENTKV_PDRC_PROBE": "16", "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "agentkvshift", out_dir, True, xenv_sh)
        try:
            if "live_agentkvshift" not in summary["letta_locomo"]:
                rows = []
                for row in loc_items:
                    sp.flush_safe(args.port)
                    sess = f"shf_loc_{row['id']}"
                    sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                    res = sp.timed_request(args.port, dict(
                        input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=32),
                    ))
                    em, f1 = gu.score_universal(res["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1)))
                stk_loc_t = summary["letta_locomo"]["live_stock"]["med_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                rec = dict(
                    n=len(rows),
                    em=round(statistics.mean(r["em"] for r in rows), 2),
                    f1=round(statistics.mean(r["f1"] for r in rows), 2),
                    med_ttft_ms=round(med_t, 1),
                    ttft_speedup=round(stk_loc_t / max(0.1, med_t), 2),
                )
                summary["letta_locomo"]["live_agentkvshift"] = rec
                (out_dir / "rows_locomo_shift.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Letta-LoCoMo | agentkvshift] EM={rec['em']:6.2f}% F1={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)

            if "live_agentkvshift" not in summary["letta_chained_8turn"]:
                by_turn = {str(t): [] for t in range(1, 9)}
                all_rows = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    prev_sess = f"shf_c8_{ch['id']}_s0"
                    sp.timed_request(args.port, dict(
                        input_ids=ch["p"] + ch["e0"] + ch["s"], extra_key=prev_sess, rid=prev_sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    for td in ch["turns"]:
                        t = td["turn"]
                        next_sess = f"shf_c8_{ch['id']}_s{t}"
                        pref = ch["p"] + td["e_ids"]
                        body = pref + ch["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(ch["s"]), repair_token_spans=[])
                        if t < 8:
                            meta["save_as"] = next_sess
                            meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_sess}_e", meta)
                        res = sp.timed_request(args.port, dict(
                            input_ids=body + ch["q_ids"], extra_key=prev_sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=24),
                        ))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        em = 100.0 if ok else 0.0
                        r_obj = dict(id=ch["id"], panel=ch["panel"], turn=t, em=em, ttft_ms=round(res["ttft_ms"], 1))
                        by_turn[str(t)].append(r_obj)
                        all_rows.append(r_obj)
                        prev_sess = next_sess
                stk_t = summary["letta_chained_8turn"]["live_stock"]["med_turn_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in all_rows)
                rec = dict(
                    n_turns_total=len(all_rows),
                    overall_em=round(statistics.mean(r["em"] for r in all_rows), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_turn[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(med_t, 1),
                    mean_8turn_sum_ttft_ms=round(sum(r["ttft_ms"] for r in all_rows) / len(chains), 1),
                    ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                )
                summary["letta_chained_8turn"]["live_agentkvshift"] = rec
                (out_dir / "rows_c8_shift.json").write_text(json.dumps(all_rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Letta-8Turn  | agentkvshift] Overall={rec['overall_em']:6.2f}% T1={rec['turn_em']['1']}% T8={rec['turn_em']['8']}% | med_TTFT={rec['med_turn_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # Mode 4 & 5 on ONE Server: live_scr (0%) + agentkv_zpak (15% + gdn_none)
    # -------------------------------------------------------------------------
    need_zpa = any(m not in summary["letta_locomo"] or m not in summary["letta_chained_8turn"] for m in ("live_scr", "agentkv_zpak"))
    if need_zpa:
        xenv_zpa = {
            "AGENTKV_STRIDE": "256",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_TRANSPORT_MODE": "none",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        }
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "zpak", out_dir, True, xenv_zpa)
        try:
            # Warmup
            w = loc_items[0]
            sp.flush_safe(args.port)
            sp.timed_request(args.port, dict(input_ids=w["p"]+w["old"]+w["s"], extra_key="wu_z", rid="wu_zo", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
            er_wu = encode_metadata("wu_ze", dict(suffix_start=len(w["p"]+w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15))
            sp.timed_request(args.port, dict(input_ids=w["p"]+w["new"]+w["s"]+w["q_ids"], extra_key="wu_z", rid=er_wu, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            # 1A: Letta-LoCoMo (run Turn 0 once per item, then rho=0.00 [SCR] and rho=0.15 [ZPA-K])
            if "live_scr" not in summary["letta_locomo"] or "agentkv_zpak" not in summary["letta_locomo"]:
                rows_by = {"live_scr": [], "agentkv_zpak": []}
                for row in loc_items:
                    sp.flush_safe(args.port)
                    sess = f"zloc_{row['id']}"
                    sp.timed_request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    s_len = len(row["s"])
                    for mkey, rho in [("live_scr", 0.00), ("agentkv_zpak", 0.15)]:
                        erid = encode_metadata(
                            f"{sess}_{mkey}",
                            dict(suffix_start=len(pref), suffix_length=s_len, repair_token_spans=[], top_frac=rho),
                        )
                        res = sp.timed_request(args.port, dict(
                            input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=32),
                        ))
                        em, f1 = gu.score_universal(res["generated"], row)
                        rows_by[mkey].append(dict(
                            id=row["id"], erid=erid, s_len=s_len, gt_blocks=row.get("gt_blocks", []),
                            em=em, f1=round(f1, 2), ttft_ms=round(res["ttft_ms"], 1),
                        ))
                plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak.jsonl")
                stk_loc_t = summary["letta_locomo"]["live_stock"]["med_ttft_ms"]
                for mkey, rows in rows_by.items():
                    med_t = statistics.median(r["ttft_ms"] for r in rows)
                    r_ms = [float(plans.get(r["erid"], {}).get("router_ms", 0.0)) for r in rows]
                    recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                    rec = dict(
                        n=len(rows),
                        em=round(statistics.mean(r["em"] for r in rows), 2),
                        f1=round(statistics.mean(r["f1"] for r in rows), 2),
                        med_ttft_ms=round(med_t, 1),
                        ttft_speedup=round(stk_loc_t / max(0.1, med_t), 2),
                        med_router_ms=round(statistics.median(r_ms), 2),
                        mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2),
                    )
                    if mkey == "agentkv_zpak":
                        hits, recs = [], []
                        for r in rows:
                            gt = set(r["gt_blocks"])
                            if gt:
                                hot = set(plans.get(r["erid"], {}).get("hot_blocks", []))
                                inter = len(gt & hot)
                                hits.append(100.0 if inter >= 1 else 0.0)
                                recs.append(100.0 * inter / len(gt))
                        if hits:
                            rec["gt_hit1_pct"] = round(statistics.mean(hits), 2)
                            rec["gt_recall_pct"] = round(statistics.mean(recs), 2)
                    summary["letta_locomo"][mkey] = rec
                    print(f"[{mname_disp} | Letta-LoCoMo | {mkey:12s}] EM={rec['em']:6.2f}% F1={rec['f1']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x) | router={rec['med_router_ms']}ms | GT_Hit1={rec.get('gt_hit1_pct', '-')}%", flush=True)
                (out_dir / "rows_locomo_zpak.json").write_text(json.dumps(rows_by, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))

            # 1B: Chained 8-turn core_memory_replace (run SCR 0% chain, then ZPA-K 15% chain)
            for mkey, rho in [("live_scr", 0.00), ("agentkv_zpak", 0.15)]:
                if mkey in summary["letta_chained_8turn"]:
                    continue
                by_turn = {str(t): [] for t in range(1, 9)}
                all_rows = []
                for ch in chains:
                    sp.flush_safe(args.port)
                    prev_sess = f"{mkey}_c8_{ch['id']}_s0"
                    sp.timed_request(args.port, dict(
                        input_ids=ch["p"] + ch["e0"] + ch["s"], extra_key=prev_sess, rid=prev_sess + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    for td in ch["turns"]:
                        t = td["turn"]
                        next_sess = f"{mkey}_c8_{ch['id']}_s{t}"
                        pref = ch["p"] + td["e_ids"]
                        body = pref + ch["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(ch["s"]), repair_token_spans=[], top_frac=rho)
                        if t < 8:
                            meta["save_as"] = next_sess
                            meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_sess}_e", meta)
                        res = sp.timed_request(args.port, dict(
                            input_ids=body + ch["q_ids"], extra_key=prev_sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=24),
                        ))
                        ok, _ = cb.score_item(res["generated"], td["answers"], td["stale"], td["options"])
                        em = 100.0 if ok else 0.0
                        r_obj = dict(id=ch["id"], erid=erid, panel=ch["panel"], turn=t, s_len=len(ch["s"]), em=em, ttft_ms=round(res["ttft_ms"], 1))
                        by_turn[str(t)].append(r_obj)
                        all_rows.append(r_obj)
                        prev_sess = next_sess
                plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak.jsonl")
                stk_t = summary["letta_chained_8turn"]["live_stock"]["med_turn_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in all_rows)
                r_ms = [float(plans.get(r["erid"], {}).get("router_ms", 0.0)) for r in all_rows]
                recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in all_rows]
                rec = dict(
                    n_turns_total=len(all_rows),
                    overall_em=round(statistics.mean(r["em"] for r in all_rows), 2),
                    turn_em={str(t): round(statistics.mean(r["em"] for r in by_turn[str(t)]), 2) for t in range(1, 9)},
                    med_turn_ttft_ms=round(med_t, 1),
                    mean_8turn_sum_ttft_ms=round(sum(r["ttft_ms"] for r in all_rows) / len(chains), 1),
                    ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                    med_router_ms=round(statistics.median(r_ms), 2),
                    mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2),
                )
                summary["letta_chained_8turn"][mkey] = rec
                (out_dir / f"rows_c8_{mkey}.json").write_text(json.dumps(all_rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Letta-8Turn  | {mkey:12s}] Overall={rec['overall_em']:6.2f}% T1={rec['turn_em']['1']}% T8={rec['turn_em']['8']}% | med_TTFT={rec['med_turn_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x) | router={rec['med_router_ms']}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print(f"SYS1_LETTA_DONE ({mname_disp})", flush=True)


if __name__ == "__main__":
    main()
