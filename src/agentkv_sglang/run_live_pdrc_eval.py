# SPDX-License-Identifier: Apache-2.0
"""Live SGLang 0.5.17 End-to-End Accuracy + Wall-Clock TTFT Evaluation of
Single-Pass Streaming Online AgentKV-PDRC (Zero Regex, Zero AST, Zero Custom CUDA Kernels)
across BOTH Dense Qwen3-8B and Hybrid Qwen3.5-9B on:
  1. M1+M2 (40 hard multi-hop items)
  2. CompactBench stale_in_S (41 hard ~12K overrides)
  3. LongMemEval multi-session (133 cross-session items)
Compares: live_stock | live_scr | live_agentkvshift (gamma=1) | live_pdrc (Wiener + Adaptive Recompute).
"""
import os
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]
from agentkv.planner import encode_metadata
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_compactbench as cb
import run_longmemeval as lme
from transformers import AutoTokenizer


def start_pdrc_server(model_path, gpus, port, tag, out_dir, enabled, extra_env):
    assert all(m <= 16 for m in mab.gpu_mem(gpus)), f"GPU {gpus} busy: {mab.gpu_mem(gpus)}"
    model_kind = mab._detect_model_kind(model_path)
    storage_dir = out_dir / f"storage_{tag}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpus),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{ROOT}/agentkv/_site:{ROOT}",
        AGENTKV_ENABLED="1" if enabled else "0",
        AGENTKV_MODEL=model_kind,
        AGENTKV_SIDE_DEVICE="gpu",
        AGENTKV_TRANSPORT_MODE="meanfield",
        AGENTKV_POST_REPAIR_HORIZON="0",
        AGENTKV_SCALAR_VERIFY="0",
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
        d = ROOT / "cache" / name
        d.mkdir(parents=True, exist_ok=True)
        env[var] = str(d)
    env["PATH"] = str(Path(mab.PYTHON).parent) + ":" + env["PATH"]
    cmd = [
        mab.PYTHON, "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--tp-size", "1", "--dtype", "bfloat16",
        "--mem-fraction-static", "0.76",
        "--max-running-requests", "8",
        "--context-length", "32768",
        "--chunked-prefill-size", "1024",
        "--attention-backend", "flashinfer",
        "--disable-cuda-graph", "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--file-storage-path", str(storage_dir),
    ]
    if model_kind == "hybrid":
        cmd.extend(["--mm-feature-transport", "cpu"])
    (out_dir / f"{tag}.jsonl").write_text("")
    logf = (out_dir / f"{tag}.log").open("w")
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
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


def load_tasks(tok):
    tasks = {}
    # 1. M1+M2 (40 items)
    for tname, path, only_stale in [
        ("m1m2", os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/extra/multihop_probe/panel_multihop.json", False),
        ("cb_stale", str(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets")).joinpath("extra", "data", "panel_b_fact_override.json")), True),
    ]:
        raw = json.loads(Path(path).read_text())
        items = []
        for item in raw:
            p_txt, old_txt, new_txt, s_txt = item["P_text"], item["E_old_text"], item["E_new_text"], item["S_text"]
            probe = item["probe"]
            q, answers, stale, options = probe["question"], probe["answer"], probe["stale"], probe["options"]
            if only_stale and not any(st in s_txt for st in stale if st):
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
                id=item["id"], panel=item.get("panel", tname),
                p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
                answers=answers, stale=stale, options=options, kind="cb",
            ))
        tasks[tname] = items

    # 3. LongMemEval multi-session (133 items)
    lme_items = lme.build_items(tok, types=("multi-session",))
    for x in lme_items:
        x["kind"] = "lme"
    tasks["lme_ms"] = lme_items
    return tasks


def score_row(pred, row):
    if row["kind"] == "cb":
        ok, _ = cb.score_item(pred, row["answers"], row["stale"], row["options"])
        return (100.0 if ok else 0.0), (100.0 if ok else 0.0)
    return lme.score_lme(pred, row["answer"])


def run_model(model_path, gpus, port, out_dir):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model_kind = mab._detect_model_kind(model_path)
    tasks = load_tasks(tok)
    print(f"=== LIVE SGLANG PDRC EVAL: {Path(model_path).name} ({model_kind}) | tasks={ {k:len(v) for k,v in tasks.items()} } ===", flush=True)

    # For Hybrid: stride=64 aligns zero-FLOP Triton GDN checkpoints with 64-tok probes per 1024-tok segment (6.25%)
    # For Dense:  16-tok probes per 512-tok segment (3.1%)
    if model_kind == "hybrid":
        pdrc_stride, pdrc_probe, gdn_stride, thresh = "1024", "64", "64", "0.08"
    else:
        pdrc_stride, pdrc_probe, gdn_stride, thresh = "512", "16", "256", "0.06"

    modes = [
        ("live_stock", False, {}),
        ("live_scr", True, {"AGENTKV_PDRC_STRIDE": "0"}),
        ("live_agentkvshift", True, {
            "AGENTKV_STRIDE": gdn_stride, "AGENTKV_PDRC_STRIDE": pdrc_stride,
            "AGENTKV_PDRC_PROBE": pdrc_probe, "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2",
        }),
        ("live_pdrc", True, {
            "AGENTKV_STRIDE": gdn_stride, "AGENTKV_PDRC_STRIDE": pdrc_stride,
            "AGENTKV_PDRC_PROBE": pdrc_probe, "AGENTKV_PDRC_THRESH": thresh, "AGENTKV_PDRC_WIENER": "1",
        }),
    ]

    summary = {t: {} for t in tasks}
    stock_ttft = {}

    for mname, enabled, xenv in modes:
        proc, logf = start_pdrc_server(model_path, gpus, port, mname, out_dir, enabled, xenv)
        try:
            # 2 warmups
            w = tasks["m1m2"][0]
            for wi in range(2):
                sp.flush_safe(port)
                if enabled:
                    sess = f"wu_{mname}_{wi}"
                    sp.timed_request(port, dict(input_ids=w["p"]+w["old"]+w["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = w["p"]+w["new"]
                    erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(w["s"]), repair_token_spans=[]))
                    sp.timed_request(port, dict(input_ids=pref+w["s"]+w["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))
                else:
                    sp.timed_request(port, dict(input_ids=w["p"]+w["new"]+w["s"]+w["q_ids"], rid=f"wu_{mname}_{wi}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            for tname, items in tasks.items():
                rows = []
                for row in items:
                    sp.flush_safe(port)
                    if not enabled:
                        res = sp.timed_request(port, dict(
                            input_ids=row["p"]+row["new"]+row["s"]+row["q_ids"],
                            rid=f"{mname}_{tname}_{row['id']}", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=32),
                        ))
                        t0_ms = 0.0
                    else:
                        sess = f"{mname}_{tname}_{row['id']}"
                        t0r = sp.timed_request(port, dict(
                            input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                        ))
                        t0_ms = t0r["ttft_ms"]
                        pref = row["p"] + row["new"]
                        erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                        res = sp.timed_request(port, dict(
                            input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=32),
                        ))
                    em, f1 = score_row(res["generated"], row)
                    rows.append(dict(id=row["id"], panel=row.get("panel", tname), em=em, f1=round(f1, 2),
                                     ttft_ms=round(res["ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1),
                                     old_ms=round(t0_ms, 1), pred=res["generated"][:60]))
                med_ttft = statistics.median(r["ttft_ms"] for r in rows)
                if mname == "live_stock":
                    stock_ttft[tname] = med_ttft
                spd = stock_ttft[tname] / med_ttft
                em_m = statistics.mean(r["em"] for r in rows)
                f1_m = statistics.mean(r["f1"] for r in rows)
                extra = ""
                if tname == "m1m2":
                    m1 = statistics.mean(r["em"] for r in rows if r["panel"] == "M1")
                    m2 = statistics.mean(r["em"] for r in rows if r["panel"] == "M2")
                    extra = f" (M1={m1:.1f}%, M2={m2:.1f}%)"
                print(f"[{Path(model_path).name} | {mname:17s} | {tname:8s}] EM={em_m:5.2f}% F1={f1_m:5.2f}{extra} | med_TTFT={med_ttft:6.1f}ms ({spd:.2f}x)", flush=True)
                summary[tname][mname] = dict(n=len(rows), em=round(em_m, 2), f1=round(f1_m, 2),
                                             med_ttft_ms=round(med_ttft, 1), ttft_speedup=round(spd, 2))
                (out_dir / f"results_{mname}_{tname}.json").write_text(json.dumps(rows, indent=2))

            # Count pdrc events from metrics jsonl
            evs = [json.loads(l) for l in (out_dir / f"{mname}.jsonl").read_text().splitlines() if l.strip()]
            n_rec = sum(1 for e in evs if e.get("event") == "pdrc_recompute")
            n_rel = sum(1 for e in evs if e.get("event") == "pdrc_relocate")
            if n_rec + n_rel > 0:
                print(f"  -> [{mname}] streaming decisions: recompute={n_rec} ({100*n_rec/(n_rec+n_rel):.1f}%), wiener_relocate={n_rel} ({100*n_rel/(n_rec+n_rel):.1f}%)", flush=True)
        finally:
            sp.stop_server_safe(proc, logf, gpus)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== LIVE SGLANG SUMMARY ({Path(model_path).name}) ===\n" + json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--gpus", default="4")
    p.add_argument("--port", type=int, default=31520)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run_model(args.model_path, args.gpus, args.port, args.out_dir)


if __name__ == "__main__":
    main()
