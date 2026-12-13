# SPDX-License-Identifier: Apache-2.0
"""Stage-2B Hardware-Level Audit Closure on A800-80G (Authorized Idle GPUs ONLY):

1. `--mode openloop_mutable` (e.g. GPU 4, Hybrid Qwen3.5-9B):
   - Per-request uniquely-mutated middle edits (`E_new^(r_i)`) across 300 Open-Loop Poisson
     requests/mode (`N=60/rate x 5 rates`), eliminating duplicate Turn-1 full-prompt RadixCache
     hits on 80GB KV pools while allowing 100% prefix-`P` RadixCache hits.
   - Records per-request `status`, `finish_reason`, `completion_tokens` (asserted >= 1),
     `first_token_nonempty`, `generated_preview`, `cached_tokens`, `prompt_tokens`,
     `sched_offset_s`, `client_queue_ms`, `http_ttft_ms`, `total_ttft_ms`, `e2e_ms`.
   - Records raw 1.0-second `nvidia-smi` time-series CSV (`nvidia_smi_timeseries.csv`) across
     cold-start idle, server startup, 16-session prewarm, all 5 QPS tiers, and teardown.

2. `--mode openloop_and_leftctx` (e.g. GPU 5, Dense Llama-3.1-8B-Instruct):
   - Same-prompt `Stock+RadixCache` on `m1m2 (40)` & `cb_stale (41)`, per-request mutable
     Open-Loop Poisson QPS (`300` reqs/mode) + raw 1.0s `nvidia-smi_timeseries.csv`, AND
     controlled `left_ctx in {0, 16, 32} x {L8_default, L2=[0,31]}` intervention on `m1m2 (40)`.

3. `--mode tp2_verify` (e.g. GPUs `6,7`, `--tp-size 2` real 2-GPU NCCL SGLang deployment):
   - Runs live 2-GPU Tensor-Parallel SGLang 0.5.17 (`--tp-size 2`, `AGENTKV_LOG_ALL_RANKS=1`)
     across BOTH Dense `Llama-3.1-8B-Instruct` AND Hybrid `Qwen3.5-9B`, logging rank-0 and
     rank-1 router & splice telemetry independently, verifying 100% cross-rank plan consensus
     (`hot_blocks_rank0 == hot_blocks_rank1` and `splices_rank0 == splices_rank1` on every request),
     4-turn chained variable-shift `save_as`, accuracy/speedup vs. `TP=2 Stock+Radix`, and raw
     2-GPU `nvidia-smi_timeseries.csv`.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import threading
import time

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import gap_eval_utils as gu
from run_a800_g4_layer_ablation import build_gt_annotated_tasks, even_idx
import run_mab_speed as sp
import run_memoryagentbench as mab
from run_stage2_audit_202 import pct_quantile
from run_stage2_audit_a800 import eval_agentkv_suite_custom_layers
from run_step1_a800_g1 import parse_metrics_jsonl
from transformers import AutoTokenizer


class NvidiaSmiSampler:
    """Background 1.0-second raw nvidia-smi CSV logger tagged with current experiment phase."""
    def __init__(self, gpus: str, csv_path: Path, interval_s: float = 1.0):
        self.gpus = str(gpus)
        self.csv_path = csv_path
        self.interval_s = interval_s
        self.phase = "cold_idle"
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.csv_path.write_text(
            "unix_ts,iso_ts,phase,gpu_index,memory_used_mib,memory_total_mib,utilization_gpu_pct\n",
            encoding="utf-8",
        )
        self._sample_once()
        self._thr.start()

    def set_phase(self, phase: str):
        self.phase = phase
        self._sample_once()

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def _sample_once(self):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpus}",
                    "--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=4,
            )
            ts = round(time.time(), 3)
            with self.csv_path.open("a", encoding="utf-8") as f:
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 5:
                        iso_t, idx, mu, mt, util = parts
                        f.write(f"{ts},{iso_t},{self.phase},{idx},{mu},{mt},{util}\n")
        except Exception:
            pass

    def stop(self):
        self._sample_once()
        self._stop.set()
        self._thr.join(timeout=3)


def start_sglang_server_tp(
    model_path: str,
    gpus: str,
    port: int,
    tag: str,
    out_dir: Path,
    enabled: bool,
    extra_env: dict,
    tp_size: int = 1,
    mem_frac: float = 0.72,
    max_reqs: int = 8,
    enable_radix: bool = False,
):
    model_kind = mab._detect_model_kind(model_path)
    storage_dir = out_dir / f"storage_{tag}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpus),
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
        "--tp-size", str(tp_size), "--dtype", "bfloat16",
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
    r1_p = out_dir / f"{tag}.rank1.jsonl"
    if r1_p.exists():
        r1_p.unlink()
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


def timed_request_audited(port: int, data: dict, sched_t: float | None = None) -> dict:
    """Strict audited streaming request recording exact finish_reason, completion_tokens,
    first_token_nonempty, cached_tokens, client_queue_ms, http_ttft_ms, total_ttft_ms, and e2e_ms.
    """
    dispatch_t = time.perf_counter()
    origin_t = dispatch_t if sched_t is None else sched_t
    first_tok_t = None
    first_tok_nonempty = False
    last = None
    with mab.http(port, "generate", data) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                break
            chunk = json.loads(body)
            assert "error" not in chunk, chunk
            meta = chunk.get("meta_info") or {}
            txt = chunk.get("text", "")
            ctok = int(meta.get("completion_tokens", 0))
            if first_tok_t is None and (bool(txt) or ctok >= 1):
                first_tok_t = time.perf_counter()
                first_tok_nonempty = bool(txt) or ctok >= 1
            last = chunk
    end_t = time.perf_counter()
    assert last is not None, "Empty SSE response"
    ft = first_tok_t if first_tok_t is not None else end_t
    meta_last = last.get("meta_info") or {}
    fin = meta_last.get("finish_reason")
    fin_type = fin.get("type", str(fin)) if isinstance(fin, dict) else str(fin)
    comp_toks = int(meta_last.get("completion_tokens", 0))
    assert comp_toks >= 1, f"Expected >=1 completion_tokens, got {comp_toks}: {meta_last}"
    return dict(
        status="ok",
        finish_reason=fin_type,
        completion_tokens=comp_toks,
        first_token_nonempty=first_tok_nonempty,
        generated=last.get("text", ""),
        total_ttft_ms=1000.0 * (ft - origin_t),
        client_queue_ms=1000.0 * max(0.0, dispatch_t - origin_t),
        http_ttft_ms=1000.0 * (ft - dispatch_t),
        e2e_ms=1000.0 * (end_t - origin_t),
        cached_tokens=int(meta_last.get("cached_tokens", 0)),
        prompt_tokens=len(data["input_ids"]),
    )


def run_openloop_mutable_audited(
    port: int,
    gpus: str,
    items_16: list[dict],
    mode: str,
    out_dir: Path,
    smi: NvidiaSmiSampler,
    qps_list=(0.5, 1.0, 2.0, 4.0, 6.0),
    n_reqs: int = 60,
) -> dict:
    sp.flush_safe(port)
    smi.set_phase(f"{mode}_before_prewarm")
    hbm_before = max(mab.gpu_mem(str(gpus)))
    sess_keys = []
    smi.set_phase(f"{mode}_prewarm_16sess")
    for i, row in enumerate(items_16):
        sk = f"olqm2_{mode}_s{i}"
        sess_keys.append(sk)
        req_body = dict(
            input_ids=row["p"] + row["old"] + row["s"],
            rid=sk + "_o", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        )
        if mode != "live_stock_radix":
            req_body["extra_key"] = sk
        timed_request_audited(port, req_body)
    smi.set_phase(f"{mode}_steady_16sess_ready")
    hbm_after = max(mab.gpu_mem(str(gpus)))

    results = {
        "_hbm_mib": {
            "before_prewarm_mib": int(hbm_before),
            "after_16_sessions_mib": int(hbm_after),
            "delta_16_sessions_mib": int(hbm_after - hbm_before),
        },
        "_timing_definition": {
            "total_ttft_ms": "(t_first_nonempty_sse_token - t_scheduled_poisson_arrival) * 1000",
            "client_queue_ms": "max(0, t_worker_http_dispatch - t_scheduled_poisson_arrival) * 1000",
            "http_ttft_ms": "(t_first_nonempty_sse_token - t_worker_http_dispatch) * 1000",
            "per_request_mutation": "Unique middle edit token E_new^(q_idx, req_idx) after identical prefix P on every request, preventing duplicate Turn-1 full-prompt RadixCache hits.",
        },
    }
    all_req_logs = {}

    for q_idx, qps in enumerate(qps_list):
        smi.set_phase(f"{mode}_qps_{qps}")
        rng = random.Random(202600 + int(round(qps * 100)))
        offsets = []
        acc = 0.0
        for _ in range(n_reqs):
            acc += rng.expovariate(qps)
            offsets.append(acc)
        t_shift = offsets[0]
        offsets = [x - t_shift for x in offsets]

        def _send(req_idx: int, sched_t: float):
            row = items_16[req_idx % len(items_16)]
            e_mut = list(row["new"])
            wave = (q_idx + 1) * 1000 + req_idx
            if len(e_mut) >= 2:
                e_mut[0] = ((e_mut[0] + wave * 31) % 20000) + 200
                e_mut[1] = ((e_mut[1] + wave * 17) % 20000) + 200
            elif e_mut:
                e_mut[0] = ((e_mut[0] + wave * 31) % 20000) + 200
            else:
                e_mut = [((wave * 31) % 20000) + 200]
            pref = row["p"] + e_mut
            if mode == "live_stock_radix":
                o = timed_request_audited(port, dict(
                    input_ids=pref + row["s"] + row["q_ids"],
                    rid=f"olqm2_stkr_{qps}_{req_idx}", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=16, ignore_eos=True),
                ), sched_t=sched_t)
                assert o["cached_tokens"] <= len(row["p"]) + 2, (
                    f"Unexpected full-prompt cache hit ({o['cached_tokens']} > {len(row['p'])})!"
                )
            else:
                sk = sess_keys[req_idx % len(items_16)]
                erid = encode_metadata(
                    f"olqm2_zpa_{qps}_{req_idx}",
                    dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15),
                )
                o = timed_request_audited(port, dict(
                    input_ids=pref + row["s"] + row["q_ids"],
                    extra_key=sk, rid=erid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=16, ignore_eos=True),
                ), sched_t=sched_t)
            return dict(
                req_idx=req_idx,
                session_idx=req_idx % len(items_16),
                status=o["status"],
                finish_reason=o["finish_reason"],
                completion_tokens=o["completion_tokens"],
                first_token_nonempty=o["first_token_nonempty"],
                generated_preview=o["generated"][:32],
                sched_offset_s=round(offsets[req_idx], 4),
                total_ttft_ms=round(o["total_ttft_ms"], 1),
                client_queue_ms=round(o["client_queue_ms"], 2),
                http_ttft_ms=round(o["http_ttft_ms"], 1),
                e2e_ms=round(o["e2e_ms"], 1),
                cached_tokens=o["cached_tokens"],
                p_len=len(row["p"]),
                prompt_tokens=o["prompt_tokens"],
            )

        t0_wall = time.perf_counter()
        futs = []
        peak_hbm = int(hbm_after)
        with concurrent.futures.ThreadPoolExecutor(max_workers=96) as ex:
            for r_i, off_s in enumerate(offsets):
                target = t0_wall + off_s
                now = time.perf_counter()
                if target > now:
                    time.sleep(target - now)
                futs.append(ex.submit(_send, r_i, target))
                if r_i in (n_reqs // 3, 2 * n_reqs // 3):
                    peak_hbm = max(peak_hbm, int(max(mab.gpu_mem(str(gpus)))))
            outs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0_wall
        peak_hbm = max(peak_hbm, int(max(mab.gpu_mem(str(gpus)))))

        tot_ttfts = sorted(o["total_ttft_ms"] for o in outs)
        http_ttfts = sorted(o["http_ttft_ms"] for o in outs)
        c_queues = [o["client_queue_ms"] for o in outs]
        e2es = sorted(o["e2e_ms"] for o in outs)
        slo_ok = sum(1 for v in tot_ttfts if v <= 2000.0)
        ok_cnt = sum(1 for o in outs if o["status"] == "ok" and o["completion_tokens"] >= 16)
        sub100 = sum(1 for v in tot_ttfts if v < 100.0)

        results[str(qps)] = dict(
            qps_target=qps,
            n_reqs=n_reqs,
            n_succeeded_16tok=ok_cnt,
            n_sub_100ms=sub100,
            arrival_process="poisson_open_loop_unique_per_request_middle_edit",
            achieved_rps=round(n_reqs / max(0.01, wall_s), 2),
            slo_2s_pass_pct=round(100.0 * slo_ok / n_reqs, 1),
            slo_2s_goodput_rps=round(slo_ok / max(0.01, wall_s), 2),
            mean_total_ttft_ms=round(statistics.mean(tot_ttfts), 1),
            min_total_ttft_ms=round(tot_ttfts[0], 1),
            p50_total_ttft_ms=round(pct_quantile(tot_ttfts, 0.50), 1),
            p95_total_ttft_ms=round(pct_quantile(tot_ttfts, 0.95), 1),
            p99_total_ttft_ms=round(pct_quantile(tot_ttfts, 0.99), 1),
            max_total_ttft_ms=round(tot_ttfts[-1], 1),
            p50_http_ttft_ms=round(pct_quantile(http_ttfts, 0.50), 1),
            mean_client_queue_ms=round(statistics.mean(c_queues), 2),
            max_client_queue_ms=round(max(c_queues), 2),
            p50_e2e_ms=round(pct_quantile(e2es, 0.50), 1),
            mean_cached_tokens=round(statistics.mean(o["cached_tokens"] for o in outs), 1),
            peak_gpu_hbm_mib=peak_hbm,
        )
        all_req_logs[str(qps)] = outs
        r_pt = results[str(qps)]
        print(
            f"  [Mutable-OpenLoop QPS={qps:3.1f} | {mode:16s}] rps={r_pt['achieved_rps']:4.2f} "
            f"| min/P50/P95/P99={r_pt['min_total_ttft_ms']:5.0f}/{r_pt['p50_total_ttft_ms']:6.1f}/"
            f"{r_pt['p95_total_ttft_ms']:6.1f}/{r_pt['p99_total_ttft_ms']:6.1f}ms "
            f"| SLO<2s={r_pt['slo_2s_pass_pct']:5.1f}% | sub100ms={sub100} "
            f"| RadixHit={r_pt['mean_cached_tokens']:.0f}tok | HBM={peak_hbm}MiB",
            flush=True,
        )
    (out_dir / f"rows_openloop_mutable_{mode}.json").write_text(json.dumps(all_req_logs, indent=2))
    return results


def parse_rank_consensus(r0_path: Path, r1_path: Path) -> dict:
    def _load(p: Path):
        plans, splices = {}, {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            rid = ev.get("rid")
            if not rid:
                continue
            if ev.get("event") == "router_plan":
                plans[rid] = (ev.get("n_blocks"), ev.get("n_hot"), tuple(ev.get("hot_blocks", [])), ev.get("max_sim"), ev.get("max_diff"))
            elif ev.get("event") == "splice":
                splices.setdefault(rid, []).append((ev.get("new_start"), ev.get("tokens"), ev.get("shift")))
        return plans, splices

    assert r0_path.exists() and r1_path.exists(), f"Missing rank logs: {r0_path}, {r1_path}"
    p0, s0 = _load(r0_path)
    p1, s1 = _load(r1_path)
    all_plan_rids = sorted(set(p0) | set(p1))
    plan_matches = sum(1 for r in all_plan_rids if p0.get(r) == p1.get(r))
    all_sp_rids = sorted(set(s0) | set(s1))
    sp_matches = sum(1 for r in all_sp_rids if s0.get(r) == s1.get(r))
    return dict(
        n_routed_requests=len(all_plan_rids),
        plan_exact_match_count=plan_matches,
        plan_consensus_pct=round(100.0 * plan_matches / max(1, len(all_plan_rids)), 2),
        n_spliced_requests=len(all_sp_rids),
        splice_exact_match_count=sp_matches,
        splice_consensus_pct=round(100.0 * sp_matches / max(1, len(all_sp_rids)), 2),
    )


def run_tp2_verification(gpus: str, port: int, out_dir: Path, smi: NvidiaSmiSampler) -> dict:
    models = [
        ("Llama-3.1-8B-Instruct", os.environ.get("AGENTKV_LLAMA31_8B_PATH", "models/Llama-3.1-8B-Instruct")),
        ("Qwen3.5-9B", os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B")),
    ]
    summary_tp2 = {"tp_size": 2, "gpus": gpus, "models": {}}
    for mname, mpath in models:
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        gt_tasks = build_gt_annotated_tasks(tok, 256)
        m_res = {}

        # 1. TP=2 Stock + RadixCache baseline
        smi.set_phase(f"tp2_{mname}_stock_radix")
        proc, logf = start_sglang_server_tp(
            mpath, gpus, port, f"tp2_{mname}_stock", out_dir,
            enabled=False, extra_env={}, tp_size=2, mem_frac=0.72, max_reqs=8, enable_radix=True,
        )
        try:
            w = gt_tasks["m1m2"][0]
            timed_request_audited(port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], rid="wu_tp2s", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))
            stk_rec = {}
            for tname in ("m1m2", "cb_stale"):
                rows = []
                for row in gt_tasks[tname]:
                    sp.flush_safe(port)
                    timed_request_audited(port, dict(input_ids=row["p"] + row["old"] + row["s"], rid=f"tp2s_{tname}_{row['id']}_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    o = timed_request_audited(port, dict(input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"], rid=f"tp2s_{tname}_{row['id']}_e", stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = gu.score_universal(o["generated"], row)
                    rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), ttft_ms=round(o["total_ttft_ms"], 1), cached_tokens=o["cached_tokens"], finish_reason=o["finish_reason"], completion_tokens=o["completion_tokens"]))
                stk_rec[tname] = dict(
                    n=len(rows),
                    em=round(statistics.mean(r["em"] for r in rows), 2),
                    med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1),
                    mean_cached_tokens=round(statistics.mean(r["cached_tokens"] for r in rows), 1),
                    gpu_hbm_per_rank_mib=[int(x) for x in mab.gpu_mem(str(gpus))],
                )
                (out_dir / f"rows_tp2_stock_{mname}_{tname}.json").write_text(json.dumps(rows, indent=2))
            m_res["stock_radix_tp2"] = stk_rec
        finally:
            mab.stop_server(proc, logf, gpus)
            time.sleep(2)

        # 2. TP=2 AgentKV (ZPA:k_batch, pinned_cpu, stride=256, AGENTKV_LOG_ALL_RANKS=1)
        tag = f"tp2_{mname}_zpak"
        smi.set_phase(tag)
        xenv = {
            "AGENTKV_STRIDE": "256",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_SIDE_SESSIONS": "8",
            "AGENTKV_TRANSPORT_MODE": "none",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            "AGENTKV_LOG_ALL_RANKS": "1",
        }
        proc, logf = start_sglang_server_tp(
            mpath, gpus, port, tag, out_dir,
            enabled=True, extra_env=xenv, tp_size=2, mem_frac=0.72, max_reqs=8, enable_radix=False,
        )
        try:
            w = gt_tasks["m1m2"][0]
            timed_request_audited(port, dict(input_ids=w["p"] + w["old"] + w["s"], extra_key="wu2", rid="wu2_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
            erw = encode_metadata("wu2_e", dict(suffix_start=len(w["p"] + w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15))
            timed_request_audited(port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], extra_key="wu2", rid=erw, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            akv_rec = {}
            for tname in ("m1m2", "cb_stale"):
                rows = []
                for row in gt_tasks[tname]:
                    sp.flush_safe(port)
                    sess = f"tp2z_{mname}_{tname}_{row['id']}"
                    timed_request_audited(port, dict(input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    pref = row["p"] + row["new"]
                    erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15))
                    o = timed_request_audited(port, dict(input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                    em, f1 = gu.score_universal(o["generated"], row)
                    rows.append(dict(id=row["id"], erid=erid, em=em, f1=round(f1, 2), ttft_ms=round(o["total_ttft_ms"], 1), finish_reason=o["finish_reason"], completion_tokens=o["completion_tokens"]))
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                stk_t = m_res["stock_radix_tp2"][tname]["med_ttft_ms"]
                akv_rec[tname] = dict(
                    n=len(rows),
                    em=round(statistics.mean(r["em"] for r in rows), 2),
                    med_ttft_ms=round(med_t, 1),
                    ttft_speedup_vs_tp2_stock_radix=round(stk_t / max(0.1, med_t), 2),
                    gpu_hbm_per_rank_mib=[int(x) for x in mab.gpu_mem(str(gpus))],
                )
                (out_dir / f"rows_tp2_zpak_{mname}_{tname}.json").write_text(json.dumps(rows, indent=2))

            # 4-turn variable-shift (+48 insertion, -32 deletion, 0 replacement, +16 insertion) chained save_as at TP=2
            ch_row = gt_tasks["cb_stale"][0]
            sp.flush_safe(port)
            prev_s = f"tp2_ch_{mname}_s0"
            timed_request_audited(port, dict(input_ids=ch_row["p"] + ch_row["old"] + ch_row["s"], extra_key=prev_s, rid=prev_s + "_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
            chain_4t = []
            pad_tok = ch_row["new"][0] if ch_row["new"] else 200
            variants = [
                ("turn1_insert_plus48", list(ch_row["new"]) + [pad_tok] * 48),
                ("turn2_delete_minus32", list(ch_row["new"][:max(1, len(ch_row["new"]) - 16)])),
                ("turn3_exact_new", list(ch_row["new"])),
                ("turn4_insert_plus16", [pad_tok] * 16 + list(ch_row["new"])),
            ]
            for t_i, (vname, e_ids) in enumerate(variants, 1):
                nxt_s = f"tp2_ch_{mname}_s{t_i}"
                pref = ch_row["p"] + e_ids
                body = pref + ch_row["s"]
                meta = dict(suffix_start=len(pref), suffix_length=len(ch_row["s"]), repair_token_spans=[], top_frac=0.15)
                if t_i < 4:
                    meta["save_as"] = nxt_s
                    meta["save_len"] = len(body)
                erid = encode_metadata(f"tp2_ch_{mname}_t{t_i}", meta)
                o = timed_request_audited(port, dict(input_ids=body + ch_row["q_ids"], extra_key=prev_s, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                em, _ = gu.score_universal(o["generated"], ch_row)
                chain_4t.append(dict(turn=t_i, edit_type=vname, em=em, ttft_ms=round(o["total_ttft_ms"], 1), completion_tokens=o["completion_tokens"]))
                prev_s = nxt_s

            consensus = parse_rank_consensus(out_dir / f"{tag}.jsonl", out_dir / f"{tag}.rank1.jsonl")
            assert consensus["plan_consensus_pct"] == 100.0, f"Rank plan mismatch! {consensus}"
            assert consensus["splice_consensus_pct"] == 100.0, f"Rank splice mismatch! {consensus}"
            m_res["agentkv_zpak_tp2"] = akv_rec
            m_res["chained_4turn_variable_shift_tp2"] = chain_4t
            m_res["cross_rank_consensus"] = consensus
            print(f"[TP=2 LIVE VERIFIED | {mname}] {m_res}", flush=True)
        finally:
            mab.stop_server(proc, logf, gpus)
            time.sleep(2)

        summary_tp2["models"][mname] = m_res
        (out_dir / "summary_tp2_verify.json").write_text(json.dumps(summary_tp2, indent=2))
    return summary_tp2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["openloop_mutable", "openloop_and_leftctx", "tp2_verify"], required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip()]
    for g in gpu_ids:
        assert g in ("0", "4", "5", "6", "7"), f"STRICT SAFETY: Unauthorized GPU {g}"
    cur_mems = mab.gpu_mem(str(args.gpus))
    assert all(m <= 16 for m in cur_mems), f"STRICT SAFETY ABORT: GPUs {args.gpus} NOT idle ({cur_mems} MiB)!"

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    smi = NvidiaSmiSampler(args.gpus, out_dir / "nvidia_smi_timeseries.csv", interval_s=1.0)
    smi.start()

    try:
        if args.mode == "tp2_verify":
            assert len(gpu_ids) == 2, "tp2_verify requires 2 GPUs (e.g. 6,7)"
            run_tp2_verification(args.gpus, args.port, out_dir, smi)
        else:
            assert args.model_path, "--model-path required"
            sum_path = out_dir / "summary_stage2b_a800.json"
            summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
            tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
            mkind = mab._detect_model_kind(args.model_path)
            mname = Path(args.model_path).name
            summary.update(model=mname, model_kind=mkind, hardware="A800-80GB", gpu_index=str(args.gpus))
            gt_tasks = build_gt_annotated_tasks(tok, 256)
            qps_items_16 = gt_tasks["m1m2"][:16]

            # 1. Stock + RadixCache
            if "openloop_mutable_stock_radix" not in summary:
                smi.set_phase("boot_stock_radix")
                proc, logf = start_sglang_server_tp(
                    args.model_path, args.gpus, args.port, "s2b_stock_radix", out_dir,
                    enabled=False, extra_env={}, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=True,
                )
                try:
                    w = gt_tasks["m1m2"][0]
                    timed_request_audited(args.port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], rid="wu_s", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))
                    if args.mode == "openloop_and_leftctx" and "stock_radix" not in summary:
                        smi.set_phase("eval_stock_radix_tasks")
                        st_out = {}
                        for tname in ("m1m2", "cb_stale"):
                            rows = []
                            for row in gt_tasks[tname]:
                                sp.flush_safe(args.port)
                                t0r = timed_request_audited(args.port, dict(input_ids=row["p"] + row["old"] + row["s"], rid=f"s2bs_{tname}_{row['id']}_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                                o = timed_request_audited(args.port, dict(input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"], rid=f"s2bs_{tname}_{row['id']}_e", stream=True, sampling_params=dict(temperature=0, max_new_tokens=32)))
                                em, f1 = gu.score_universal(o["generated"], row)
                                rows.append(dict(id=row["id"], em=em, f1=round(f1, 2), t0_ttft_ms=round(t0r["total_ttft_ms"], 1), ttft_ms=round(o["total_ttft_ms"], 1), cached_tokens=o["cached_tokens"], prompt_tokens=o["prompt_tokens"], finish_reason=o["finish_reason"], completion_tokens=o["completion_tokens"]))
                            st_out[tname] = dict(
                                n=len(rows),
                                em=round(statistics.mean(r["em"] for r in rows), 2),
                                med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1),
                                mean_cached_tokens=round(statistics.mean(r["cached_tokens"] for r in rows), 1),
                                cache_hit_pct=round(100.0 * sum(r["cached_tokens"] for r in rows) / max(1, sum(r["prompt_tokens"] for r in rows)), 2),
                            )
                            (out_dir / f"rows_stock_radix_{tname}.json").write_text(json.dumps(rows, indent=2))
                        summary["stock_radix"] = st_out
                        sum_path.write_text(json.dumps(summary, indent=2))

                    print(f"=== {mname} (A800) Mutable-Middle Open-Loop Poisson QPS: live_stock_radix ===", flush=True)
                    summary["openloop_mutable_stock_radix"] = run_openloop_mutable_audited(
                        args.port, args.gpus, qps_items_16, "live_stock_radix", out_dir, smi
                    )
                    sum_path.write_text(json.dumps(summary, indent=2))
                finally:
                    smi.set_phase("teardown_stock_radix")
                    mab.stop_server(proc, logf, args.gpus)
                    time.sleep(2)

            # 2. AgentKV (stride=256, pinned_cpu, ZPA:k_batch, none, non_blocking=True)
            if "openloop_mutable_agentkv" not in summary or (args.mode == "openloop_and_leftctx" and "left_ctx_layer_grid" not in summary):
                smi.set_phase("boot_agentkv_zpak")
                xenv_u = {
                    "AGENTKV_STRIDE": "256",
                    "AGENTKV_SIDE_DEVICE": "pinned_cpu",
                    "AGENTKV_SIDE_SESSIONS": "18",
                    "AGENTKV_TRANSPORT_MODE": "none",
                    "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
                    "AGENTKV_ROUTER_TOP_FRAC": "0.15",
                }
                proc, logf = start_sglang_server_tp(
                    args.model_path, args.gpus, args.port, "s2b_zpak_none", out_dir,
                    enabled=True, extra_env=xenv_u, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=False,
                )
                try:
                    w = gt_tasks["m1m2"][0]
                    timed_request_audited(args.port, dict(input_ids=w["p"] + w["old"] + w["s"], extra_key="wu_z", rid="wu_zo", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                    erw = encode_metadata("wu_ze", dict(suffix_start=len(w["p"] + w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15))
                    timed_request_audited(args.port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], extra_key="wu_z", rid=erw, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

                    if args.mode == "openloop_and_leftctx" and "left_ctx_layer_grid" not in summary:
                        smi.set_phase("eval_left_ctx_layer_grid")
                        stk_m_t = summary["stock_radix"]["m1m2"]["med_ttft_ms"]
                        grid = {}
                        for sname, sidx in [("L8_default", even_idx(32, 8)), ("L2_0_31", even_idx(32, 2))]:
                            for lc in (0, 16, 32):
                                k_cfg = f"m1m2_{sname}_lc{lc}"
                                rec_i, rows_i = eval_agentkv_suite_custom_layers(
                                    args.port, args.gpus, "s2b_zpak_none", out_dir, k_cfg,
                                    gt_tasks["m1m2"], rho=0.15, left_ctx=lc, sel_idx=sidx, stk_med_ttft=stk_m_t
                                )
                                grid[k_cfg] = rec_i
                                (out_dir / f"rows_zpak_{k_cfg}.json").write_text(json.dumps(rows_i, indent=2))
                                print(f"[{mname} | {k_cfg}] {rec_i}", flush=True)
                        summary["left_ctx_layer_grid"] = grid
                        sum_path.write_text(json.dumps(summary, indent=2))

                    if "openloop_mutable_agentkv" not in summary:
                        print(f"=== {mname} (A800) Mutable-Middle Open-Loop Poisson QPS: agentkv_zpak ===", flush=True)
                        summary["openloop_mutable_agentkv"] = run_openloop_mutable_audited(
                            args.port, args.gpus, qps_items_16, "agentkv_zpak", out_dir, smi
                        )
                        _, _, saved = parse_metrics_jsonl(out_dir / "s2b_zpak_none.jsonl")
                        if saved:
                            sv = list(saved.values())
                            summary["side_cache_telemetry"] = dict(
                                n_sessions_saved=len(sv),
                                mean_gpu_kv_bytes=round(statistics.mean(float(v.get("gpu_kv_bytes", 0)) for v in sv), 1),
                                mean_gpu_gdn_bytes=round(statistics.mean(float(v.get("gpu_gdn_bytes", 0)) for v in sv), 1),
                                mean_cpu_kv_mib=round(statistics.mean(float(v.get("cpu_kv_bytes", 0)) for v in sv) / (1024**2), 2),
                                mean_cpu_gdn_mib=round(statistics.mean(float(v.get("cpu_gdn_bytes", 0)) for v in sv) / (1024**2), 2),
                            )
                        sum_path.write_text(json.dumps(summary, indent=2))
                finally:
                    smi.set_phase("teardown_agentkv_zpak")
                    mab.stop_server(proc, logf, args.gpus)
                    time.sleep(2)
    finally:
        smi.set_phase("finished_idle")
        smi.stop()
    print(f"=== STAGE 2B CLOSURE COMPLETE ({args.mode}, GPUs={args.gpus}) ===", flush=True)


if __name__ == "__main__":
    main()
