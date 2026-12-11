# SPDX-License-Identifier: Apache-2.0
"""Live SGLang 0.5.17 End-to-End Accuracy + Wall-Clock TTFT Evaluation of
AgentKV-PDRC+ (1.7M-param Zero-Probe Learned KV Drift Router — 0% probes, 0 regex, 0 AST!)
across m1m2 (40), cb_stale (41), lme_ms (133) for BOTH Dense Qwen3-8B and Hybrid Qwen3.5-9B.
"""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_live_pdrc_eval as live_ev
from transformers import AutoTokenizer


def start_router_server(model_path, gpus, port, tag, out_dir, extra_env):
    assert all(m <= 16 for m in mab.gpu_mem(gpus)), f"GPU {gpus} busy: {mab.gpu_mem(gpus)}"
    model_kind = mab._detect_model_kind(model_path)
    storage_dir = out_dir / f"storage_{tag}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpus),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{R_ROOT}/agentkv/_site:{R_ROOT}:{ORIG_ROOT}",
        AGENTKV_ENABLED="1",
        AGENTKV_MODEL=model_kind,
        AGENTKV_SIDE_DEVICE="gpu",
        AGENTKV_TRANSPORT_MODE="meanfield",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model_kind = mab._detect_model_kind(args.model_path)
    tasks = live_ev.load_tasks(tok)
    if model_kind == "hybrid":
        ref_ttft = {"m1m2": 1283.6, "cb_stale": 1364.0, "lme_ms": 1494.8}
        gdn_stride = "64"
    else:
        ref_ttft = {"m1m2": 1412.0, "cb_stale": 1510.9, "lme_ms": 1686.1}
        gdn_stride = "256"

    modes = [
        ("live_zpa_0probe_15", {"AGENTKV_STRIDE": gdn_stride, "AGENTKV_ROUTER_CKPT": "ZPA", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}),
        ("live_pdrc_plus_v2_15", {"AGENTKV_STRIDE": gdn_stride, "AGENTKV_ROUTER_CKPT": args.ckpt, "AGENTKV_ROUTER_TOP_FRAC": "0.15"}),
    ]

    summary = {t: {} for t in tasks}
    mname_disp = Path(args.model_path).name
    for mname, xenv in modes:
        proc, logf = start_router_server(args.model_path, args.gpus, args.port, mname, out_dir, xenv)
        try:
            w = tasks["m1m2"][0]
            for wi in range(2):
                sp.flush_safe(args.port)
                sess = f"wu_{mname}_{wi}"
                sp.timed_request(args.port, dict(input_ids=w["p"]+w["old"]+w["s"], extra_key=sess, rid=sess+"_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                pref = w["p"]+w["new"]
                erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(w["s"]), repair_token_spans=[]))
                sp.timed_request(args.port, dict(input_ids=pref+w["s"]+w["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            for tname, items in tasks.items():
                rows = []
                for row in items:
                    sp.flush_safe(args.port)
                    sess = f"{mname}_{tname}_{row['id']}"
                    t0r = sp.timed_request(args.port, dict(
                        input_ids=row["p"]+row["old"]+row["s"], extra_key=sess, rid=sess+"_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess+"_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[]))
                    res = sp.timed_request(args.port, dict(
                        input_ids=pref+row["s"]+row["q_ids"], extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=32),
                    ))
                    em, f1 = live_ev.score_row(res["generated"], row)
                    rows.append(dict(id=row["id"], panel=row.get("panel", tname), em=em, f1=round(f1, 2),
                                     ttft_ms=round(res["ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1), t0_ms=round(t0r["ttft_ms"], 1)))
                med_ttft = statistics.median(r["ttft_ms"] for r in rows)
                med_e2e = statistics.median(r["e2e_ms"] for r in rows)
                em_avg = statistics.mean(r["em"] for r in rows)
                f1_avg = statistics.mean(r["f1"] for r in rows)
                spd = ref_ttft[tname] / max(1e-6, med_ttft)
                extra = ""
                if tname == "m1m2":
                    m1 = statistics.mean(r["em"] for r in rows if str(r["panel"]).startswith("M1"))
                    m2 = statistics.mean(r["em"] for r in rows if str(r["panel"]).startswith("M2"))
                    extra = f" (M1={m1:.1f}%, M2={m2:.1f}%)"
                print(f"[{mname_disp} | {mname:18s} | {tname:8s}] EM={em_avg:.2f}% F1={f1_avg:.2f}{extra} | med_TTFT={med_ttft:6.1f}ms ({spd:.2f}x) | E2E={med_e2e:6.1f}ms", flush=True)
                summary[tname][mname] = dict(n=len(rows), em=round(em_avg, 2), f1=round(f1_avg, 2),
                                             med_ttft_ms=round(med_ttft, 1), med_e2e_ms=round(med_e2e, 1), speedup_vs_stock=round(spd, 2))
                (out_dir / f"results_{mname}_{tname}.json").write_text(json.dumps(rows, indent=2))
            # Summarize router_plan latency from jsonl
            rms = []
            for line in (out_dir / f"{mname}.jsonl").read_text().splitlines():
                if "\"router_plan\"" in line:
                    rms.append(json.loads(line)["router_ms"])
            if rms:
                print(f"  -> [{mname}] router_plan calls={len(rms)} | med_router_ms={statistics.median(rms):.2f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"LIVE_ROUTER_DONE ({mname_disp})", flush=True)


if __name__ == "__main__":
    main()
