# SPDX-License-Identifier: Apache-2.0
"""Stage-4 Live Autonomous File-Context Agent (CLM) & OpenAI Auto-Session Evaluation Suite:

Evaluates AgentKV's zero-intrusion OpenAI `/v1/chat/completions` auto-session mode
(`AGENTKV_AUTO_SESSION=1`, `pinned_cpu` 0.0 MB persistent GPU side-cache, fine-grained
256-token GDN checkpoints, and zero-probe `ZPA-K` selective suffix repair) on live
SGLang 0.5.17 across Hybrid `Qwen3.5-9B` and 48-layer Hybrid `Qwen3.6-27B`:

1. `--mode live_cb`:
   - Closed-loop execution of external `ClmStream` (`ClmAgent` + `LocalBashEnvironment`, loaded out-of-repo
     with per-GPU isolated workspace path redirection on `H._CTX_DIR`/`H._SYSTEM_TEMPLATE` and isolated skill
     path substitution, zero vendored non-commercial code) over standard `/v1/chat/completions`
     (`--tool-call-parser qwen3_coder`) on official `ContextBench` self-editing tasks (`needle_retention` &
     `sudoku_sketchpad`), graded by official `contextbench.harbor.reward:write_rewards`, across `stock_radix`,
     `scr_auto_0`, and `agentkv_auto_15` under strict per-run Bearer-token proxy isolation.
   - Followed by strictly paired arrival-ordered streaming-TTFT (`stream=True`) replay of the exact recorded
     multi-turn `ClmAgent` `/v1/chat/completions` trajectories across all 3 modes.

2. `--mode paired_clm_mirror`:
   - Strictly paired `/v1/chat/completions` (`AGENTKV_AUTO_SESSION=1`, zero explicit metadata)
     evaluation on 80 multi-turn `LIVE_CTX_MAIN.txt` (`[[CTX_TURN i role=...]]`) mirror episodes
     per model contrasting:
       * `clm_type_a_cleanup` (n=40): large intermediate filler/dead-trace block deletion
         ahead of surviving multi-turn evidence (`shift ~ -2,200` tokens, zero semantic mutation);
       * `clm_type_b_overwrite` (n=40): in-place `[[CTX_TURN 1]]` working-note / binding overwrite
         ahead of surviving downstream multi-hop evidence (`20` code/repo `m1m2` + `20` conflicting
         fact `cb_stale`), across `stock_radix`, `scr_auto_0`, `agentkv_auto_15`, and `agentkv_auto_25`.
"""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

import statistics


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], stat: str = "mean_diff", seed: int = 2026, n_boot: int = 2000) -> list[float]:
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        sa = [vals_a[i] for i in idxs]
        sb = [vals_b[i] for i in idxs]
        if stat == "mean_diff":
            out.append(sum(sa) / n - sum(sb) / n)
        elif stat == "med_ratio":
            out.append(statistics.median(sb) / max(0.1, statistics.median(sa)))
        else:
            raise ValueError(stat)
    out.sort()
    return [round(out[int(0.025 * n_boot)], 2), round(out[int(0.975 * n_boot)], 2)]


def stop_server_safe(proc, logf, gpu: str):
    from run_stage3_isoquality_a800 import stop_server_safe as _stop
    return _stop(proc, logf, gpu)

ALLOWED_IDLE_GPUS = ("0", "2", "3", "4", "5", "6")


def assert_gpu_authorized_and_idle(gpu: str):
    import run_memoryagentbench as mab
    assert str(gpu) in ALLOWED_IDLE_GPUS, f"GPU {gpu} not in authorized list {ALLOWED_IDLE_GPUS}"
    mems = mab.gpu_mem(str(gpu))
    assert all(m <= 16 for m in mems), f"GPU {gpu} not idle: {mems} MiB"


def start_sglang_openai_server(
    model_path: str,
    gpu: str,
    port: int,
    tag: str,
    out_dir: Path,
    enabled: bool,
    extra_env: dict,
    enable_radix: bool = False,
    served_name: str = "clm-model",
    mem_frac: float = 0.72,
    max_reqs: int = 8,
    side_sessions: int = 4,
    context_len: int = 65536,
    enable_tool_parser: bool = True,
):
    import run_memoryagentbench as mab
    assert_gpu_authorized_and_idle(gpu)
    model_kind = mab._detect_model_kind(model_path)
    storage_dir = out_dir / f"storage_{tag}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONPATH=f"{R_ROOT}/agentkv/_site:{R_ROOT}:{ORIG_ROOT}",
        AGENTKV_ENABLED="1" if enabled else "0",
        AGENTKV_MODEL=model_kind,
        AGENTKV_SIDE_DEVICE="pinned_cpu",
        AGENTKV_CKPT_DEVICE="pinned_cpu",
        AGENTKV_SIDE_SESSIONS=str(side_sessions),
        AGENTKV_SIDE_TOKENS="40000",
        AGENTKV_STRIDE="256",
        AGENTKV_TRANSPORT_MODE="none",
        AGENTKV_POST_REPAIR_HORIZON="0",
        AGENTKV_SCALAR_VERIFY="0",
        AGENTKV_PDRC_STRIDE="0",
        AGENTKV_AUTO_SESSION="1" if enabled else "0",
        AGENTKV_AUTO_MIN_PREFIX="64",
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
        "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--tp-size", "1", "--dtype", "bfloat16",
        "--mem-fraction-static", str(mem_frac),
        "--max-running-requests", str(max_reqs),
        "--context-length", str(context_len),
        "--chunked-prefill-size", "1024",
        "--attention-backend", "flashinfer",
        "--disable-cuda-graph", "--disable-overlap-schedule",
        "--trust-remote-code",
        "--file-storage-path", str(storage_dir),
    ]
    if enable_tool_parser:
        cmd.extend(["--tool-call-parser", "qwen3_coder"])
    if not enable_radix:
        cmd.append("--disable-radix-cache")
    if model_kind == "hybrid":
        cmd.extend(["--mm-feature-transport", "cpu"])
    (out_dir / f"{tag}.jsonl").write_text("", encoding="utf-8")
    logf = (out_dir / f"{tag}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, env=env, cwd=R_ROOT, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
    )
    for _ in range(900):
        assert proc.poll() is None, f"Server {tag} exited early; check {out_dir}/{tag}.log"
        try:
            with mab.http(port, "health"):
                break
        except OSError:
            time.sleep(1.0)
    else:
        raise TimeoutError(f"Server {tag} health timeout")
    return proc, logf


def flush_server(port: int):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/flush_cache", method="POST", data=b"")
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()


def timed_chat_completions_strict(port: int, payload: dict) -> dict:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_any_t = None
    first_vis_t = None
    chunks_txt = []
    finish_reason = None
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for bline in resp:
            s = bline.decode("utf-8", errors="replace").strip()
            if not s.startswith("data:"):
                continue
            dstr = s[5:].strip()
            if not dstr or dstr == "[DONE]":
                continue
            obj = json.loads(dstr)
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                content_str = delta.get("content") or ""
                reason_str = delta.get("reasoning_content") or ""
                piece = content_str + reason_str
                tcalls = delta.get("tool_calls") or []
                has_tcall = bool(tcalls)
                has_tcall_args = any(bool((tc.get("function") or {}).get("arguments")) for tc in tcalls)
                now_t = time.perf_counter()
                if first_any_t is None and (bool(piece) or has_tcall):
                    first_any_t = now_t
                if first_vis_t is None and (bool(content_str) or has_tcall_args):
                    first_vis_t = now_t
                if content_str:
                    chunks_txt.append(content_str)
                elif has_tcall:
                    for tc in tcalls:
                        fn = tc.get("function") or {}
                        if fn.get("arguments"):
                            chunks_txt.append(fn["arguments"])
            usage = obj.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                pdet = usage.get("prompt_tokens_details") or {}
                cached_tokens = int(pdet.get("cached_tokens") or cached_tokens)
    t_end = time.perf_counter()
    has_visible = first_vis_t is not None
    if first_any_t is None:
        first_any_t = t_end
    if first_vis_t is None:
        first_vis_t = first_any_t
    any_ms = round((first_any_t - t0) * 1000.0, 2)
    vis_ms = round((first_vis_t - t0) * 1000.0, 2)
    return {
        "status": "ok",
        "total_ttft_ms": any_ms,
        "first_any_token_ttft_ms": any_ms,
        "first_text_ttft_ms": vis_ms,
        "first_visible_text_ttft_ms": vis_ms,
        "has_visible_text": has_visible,
        "e2e_ms": round((t_end - t0) * 1000.0, 2),
        "text": "".join(chunks_txt),
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
    }


def episode_clustered_replay_ci(mode_rows: list[dict], stock_rows: list[dict], seed: int = 2027, n_boot: int = 2000) -> list[float]:
    """Episode-clustered paired bootstrap 95% CI on post-T0 median TTFT speedup ratio (Stock / Mode)."""
    by_ep_m, by_ep_s = {}, {}
    for r in mode_rows:
        if int(r.get("call_idx", 0)) >= 1:
            by_ep_m.setdefault(r["task"], []).append(float(r["total_ttft_ms"]))
    for r in stock_rows:
        if int(r.get("call_idx", 0)) >= 1:
            by_ep_s.setdefault(r["task"], []).append(float(r["total_ttft_ms"]))
    eps = sorted(set(by_ep_m) & set(by_ep_s))
    if not eps:
        return [1.0, 1.0]
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_boot):
        m_pool, s_pool = [], []
        for _ in range(len(eps)):
            ep = eps[rng.randrange(len(eps))]
            m_pool.extend(by_ep_m[ep])
            s_pool.extend(by_ep_s[ep])
        if m_pool and s_pool:
            ratios.append(statistics.median(s_pool) / max(0.1, statistics.median(m_pool)))
    ratios.sort()
    if not ratios:
        return [1.0, 1.0]
    return [round(ratios[int(0.025 * len(ratios))], 2), round(ratios[int(0.975 * len(ratios))], 2)]


def summarize_replay_mode(rep_rows: list[dict], saves: list[dict]) -> dict:
    post_t0 = [r for r in rep_rows if int(r["call_idx"]) >= 1]
    by_fam = {}
    for fam in ("needle-retention", "sudoku-sketchpad"):
        f_post = [r for r in post_t0 if fam in str(r.get("task", ""))]
        if f_post:
            by_fam[fam] = {
                "n_post_t0_turns": len(f_post),
                "post_t0_p50_ttft_ms": round(statistics.median(r["total_ttft_ms"] for r in f_post), 2),
                "sum_post_t0_ttft_ms": round(sum(r["total_ttft_ms"] for r in f_post), 2),
                "sum_prompt_tokens": sum(int(r["prompt_tokens"]) for r in f_post),
                "sum_cached_tokens": sum(int(r.get("cached_tokens", 0)) for r in f_post),
                "sum_uncached_prompt_tokens": sum(
                    max(0, int(r["prompt_tokens"]) - int(r.get("cached_tokens", 0))) for r in f_post
                ),
                "sum_splice_tokens": sum(int(r.get("splice_tokens", 0)) for r in f_post),
                "sum_prefill_tokens": sum(int(r.get("prefill_tokens", 0)) for r in f_post),
                "n_middle_edits": sum(1 for r in f_post if r.get("auto_kind") == "middle_edit"),
                "n_prefix_only": sum(1 for r in f_post if r.get("auto_kind") == "prefix_only"),
            }
    if by_fam:
        assert sum(v["n_post_t0_turns"] for v in by_fam.values()) == len(post_t0), (
            f"Family post-T0 turn partition mismatch: {by_fam} vs total {len(post_t0)}"
        )
    return {
        "n_total_turns": len(rep_rows),
        "n_post_t0_turns": len(post_t0),
        "all_p50_ttft_ms": round(statistics.median(r["total_ttft_ms"] for r in rep_rows), 2) if rep_rows else 0.0,
        "post_t0_p50_ttft_ms": round(statistics.median(r["total_ttft_ms"] for r in post_t0), 2) if post_t0 else 0.0,
        "post_t0_mean_ttft_ms": round(sum(r["total_ttft_ms"] for r in post_t0) / max(1, len(post_t0)), 2),
        "sum_ttft_ms": round(sum(r["total_ttft_ms"] for r in rep_rows), 2),
        "sum_prompt_tokens": sum(int(r["prompt_tokens"]) for r in post_t0),
        "sum_cached_tokens": sum(int(r.get("cached_tokens", 0)) for r in post_t0),
        "sum_uncached_prompt_tokens": sum(
            max(0, int(r["prompt_tokens"]) - int(r.get("cached_tokens", 0))) for r in post_t0
        ),
        "sum_splice_tokens": sum(int(r.get("splice_tokens", 0)) for r in post_t0),
        "sum_prefill_tokens": sum(int(r.get("prefill_tokens", 0)) for r in post_t0),
        "n_middle_edits": sum(1 for r in post_t0 if r.get("auto_kind") == "middle_edit"),
        "n_prefix_only": sum(1 for r in post_t0 if r.get("auto_kind") == "prefix_only"),
        "max_gpu_kv_bytes": max((int(s.get("gpu_kv_bytes", 0)) for s in saves), default=0),
        "max_gpu_gdn_bytes": max((int(s.get("gpu_gdn_bytes", 0)) for s in saves), default=0),
        "by_family": by_fam,
    }


def finalize_replay_comparisons(replay_summary: dict, rows_by_mode: dict[str, list[dict]]) -> None:
    if "stock_radix" not in replay_summary or "stock_radix" not in rows_by_mode:
        return
    st_rows = rows_by_mode["stock_radix"]
    st_post = [r["total_ttft_ms"] for r in st_rows if int(r["call_idx"]) >= 1]
    st_ms = replay_summary["stock_radix"]
    st_p50 = st_ms["post_t0_p50_ttft_ms"]
    st_sum = st_ms["sum_ttft_ms"]
    st_tot_ptok = max(1, int(st_ms["sum_prompt_tokens"]))
    st_unc_ptok = max(1, int(st_ms["sum_uncached_prompt_tokens"]))
    for mn, ms in replay_summary.items():
        ms["post_t0_speedup_vs_stock"] = round(st_p50 / max(0.1, ms["post_t0_p50_ttft_ms"]), 2)
        ms["total_ttft_speedup_vs_stock"] = round(st_sum / max(0.1, ms["sum_ttft_ms"]), 2)
        for fam, fdict in (ms.get("by_family") or {}).items():
            st_fam = (st_ms.get("by_family") or {}).get(fam)
            if st_fam:
                fdict["post_t0_p50_speedup_vs_stock"] = round(
                    st_fam["post_t0_p50_ttft_ms"] / max(0.1, fdict["post_t0_p50_ttft_ms"]), 2
                )
        if mn != "stock_radix":
            m_rows = rows_by_mode[mn]
            m_post = [r["total_ttft_ms"] for r in m_rows if int(r["call_idx"]) >= 1]
            ms["prefill_reduction_vs_total_prompt_pct"] = round(
                (1.0 - int(ms["sum_prefill_tokens"]) / st_tot_ptok) * 100.0, 2
            )
            ms["prefill_reduction_vs_stock_uncached_pct"] = round(
                (1.0 - int(ms["sum_prefill_tokens"]) / st_unc_ptok) * 100.0, 2
            )
            if len(m_post) == len(st_post) and st_post:
                ms["post_t0_speedup_ci95"] = paired_bootstrap_ci(m_post, st_post, stat="med_ratio")
                ms["post_t0_speedup_episode_ci95"] = episode_clustered_replay_ci(m_rows, st_rows)


def parse_auto_plugin_metrics(jsonl_path: Path) -> dict:
    by_rid = {}
    session_saves = []
    if not jsonl_path.exists():
        return {"by_rid": by_rid, "session_saves": session_saves}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        rid = ev.get("rid")
        etype = ev.get("event")
        if etype == "session_saved":
            session_saves.append(ev)
        if not rid:
            continue
        rec = by_rid.setdefault(rid, {
            "auto_kind": None,
            "lcp": 0,
            "suffix_length": 0,
            "splice_tokens": 0,
            "splice_count": 0,
            "splice_spans": [],
            "prefill_tokens": 0,
            "router_ms": 0.0,
            "n_blocks": 0,
            "n_hot": 0,
            "hot_blocks": [],
            "transport_count": 0,
        })
        if etype == "auto_session":
            rec["auto_kind"] = ev.get("kind")
            rec["lcp"] = int(ev.get("lcp", 0))
            rec["suffix_length"] = int(ev.get("suffix_length", 0))
        elif etype == "splice":
            toks = int(ev.get("tokens", 0))
            ns = int(ev.get("new_start", 0))
            sh = int(ev.get("shift", 0))
            rec["splice_tokens"] += toks
            rec["splice_count"] += 1
            rec["splice_spans"].append([ns, toks, sh])
        elif etype == "prefill":
            rec["prefill_tokens"] += int(ev.get("tokens", 0))
        elif etype == "router_plan":
            rec["router_ms"] = float(ev.get("router_ms", 0.0))
            rec["n_blocks"] = int(ev.get("n_blocks", 0))
            rec["n_hot"] = int(ev.get("n_hot", 0))
            rec["hot_blocks"] = list(ev.get("hot_blocks", []))
        elif etype == "transport":
            rec["transport_count"] += 1
    return {"by_rid": by_rid, "session_saves": session_saves}


def compute_full_req_sha16(payload: dict) -> str:
    full_fp_bytes = json.dumps(
        {
            "messages": payload.get("messages", []),
            "tools": payload.get("tools"),
            "chat_template_kwargs": payload.get("chat_template_kwargs"),
            "temperature": float(payload.get("temperature", 0.0)),
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(full_fp_bytes).hexdigest()[:16]


class OpenAIRecorderProxy:
    """Bearer-authenticated localhost HTTP pass-through recorder for external OpenAI-API agents."""

    def __init__(self, listen_port: int, target_port: int, log_path: Path, bearer_secret: str = ""):
        self.listen_port = listen_port
        self.target_port = target_port
        self.log_path = log_path
        self.bearer_secret = bearer_secret
        self.rejected_stray_requests = 0
        self.episode_id = "warmup"
        self.mode_tag = "default"
        self.call_idx = 0
        self.records = []
        self.captured_requests = {}
        self._lock = threading.Lock()
        self._server = None
        self._thread = None

    def set_episode(self, mode_tag: str, episode_id: str):
        with self._lock:
            self.mode_tag = mode_tag
            self.episode_id = episode_id
            self.call_idx = 0

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _forward(self, method: str):
                clen = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(clen) if clen > 0 else b""
                if outer.bearer_secret:
                    auth = (self.headers.get("Authorization") or "").strip()
                    if auth != f"Bearer {outer.bearer_secret}":
                        with outer._lock:
                            outer.rejected_stray_requests += 1
                        err_b = b'{"error":"unauthorized_stray_client"}'
                        self.send_response(403)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err_b)))
                        self.end_headers()
                        self.wfile.write(err_b)
                        return
                rid = None
                req_sha16 = None
                full_req_sha16 = None
                saved_body = None
                if method == "POST" and self.path.startswith("/v1/chat/completions") and body:
                    try:
                        payload = json.loads(body.decode("utf-8"))
                        with outer._lock:
                            cidx = outer.call_idx
                            outer.call_idx += 1
                            ep = outer.episode_id
                            mtag = outer.mode_tag
                        msg_bytes = json.dumps(payload.get("messages", []), sort_keys=True).encode("utf-8")
                        req_sha16 = hashlib.sha256(msg_bytes).hexdigest()[:16]
                        full_req_sha16 = compute_full_req_sha16(payload)
                        rid = f"livecb_{mtag}_{ep}_c{cidx:03d}"
                        payload["rid"] = rid
                        saved_body = {
                            "episode_id": ep,
                            "call_idx": cidx,
                            "req_sha16": req_sha16,
                            "full_req_sha16": full_req_sha16,
                            "messages": payload.get("messages", []),
                            "tools": payload.get("tools"),
                            "chat_template_kwargs": payload.get("chat_template_kwargs"),
                            "temperature": payload.get("temperature", 0.0),
                        }
                        body = json.dumps(payload).encode("utf-8")
                    except Exception:
                        pass
                t0 = time.perf_counter()
                ureq = urllib.request.Request(
                    f"http://127.0.0.1:{outer.target_port}{self.path}",
                    data=body if method == "POST" else None,
                    headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
                    method=method,
                )
                try:
                    with urllib.request.urlopen(ureq, timeout=600) as resp:
                        resp_bytes = resp.read()
                        status = resp.status
                        ctype = resp.headers.get("Content-Type", "application/json")
                except urllib.error.HTTPError as e:
                    resp_bytes = e.read()
                    status = e.code
                    ctype = e.headers.get("Content-Type", "application/json")
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if rid is not None:
                    ptok, ctok, cached, has_tc = 0, 0, 0, False
                    try:
                        robj = json.loads(resp_bytes.decode("utf-8"))
                        usage = robj.get("usage") or {}
                        ptok = int(usage.get("prompt_tokens") or 0)
                        ctok = int(usage.get("completion_tokens") or 0)
                        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                        chs = robj.get("choices") or []
                        if chs:
                            msg = chs[0].get("message") or {}
                            has_tc = bool(msg.get("tool_calls"))
                    except Exception:
                        pass
                    rec = {
                        "rid": rid,
                        "mode": mtag,
                        "episode_id": saved_body["episode_id"],
                        "call_idx": saved_body["call_idx"],
                        "req_sha16": req_sha16,
                        "full_req_sha16": full_req_sha16,
                        "status": status,
                        "call_e2e_ms": wall_ms,
                        "prompt_tokens": ptok,
                        "completion_tokens": ctok,
                        "cached_tokens": cached,
                        "has_tool_call": has_tc,
                    }
                    with outer._lock:
                        outer.records.append(rec)
                        outer.captured_requests.setdefault((mtag, saved_body["episode_id"]), []).append(saved_body)
                        with outer.log_path.open("a", encoding="utf-8") as lf:
                            lf.write(json.dumps(rec) + "\n")
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

            def do_GET(self):
                self._forward("GET")

            def do_POST(self):
                self._forward("POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", self.listen_port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


_EXTERNAL_CLM_SUBPROCESS_CODE = r"""
import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import time
import tomllib
from types import SimpleNamespace

cfg = json.loads(sys.argv[1])
clm_repo = Path(cfg["clm_repo"])
cb_root = Path(cfg["cb_root"])
bcp_dir = clm_repo / "clm" / "clm_harness" / "deep_research_tools" / "browsecomp_plus"
sys.path.insert(0, str(bcp_dir))

from clm_contextbench.clm_stream import ClmStream
from clm_harness.clm_agent import harness as H
from contextbench.harbor.reward import write_rewards
from harbor.models.agent.context import AgentContext
from local_env import LocalBashEnvironment

iso_root = Path(cfg["iso_root"])
if iso_root.exists():
    shutil.rmtree(iso_root)
iso_root.mkdir(parents=True, exist_ok=True)
offload_dir = iso_root / "ctx_offload"
offload_dir.mkdir(parents=True, exist_ok=True)

old_ctx = H._CTX_DIR
H._CTX_DIR = f"{iso_root}/.live_ctx"
H._CTX_FILE = f"{H._CTX_DIR}/LIVE_CTX_MAIN.txt"
H._STATE_DIR = f"{iso_root}/.bash_ctx_state"
H._SYSTEM_TEMPLATE = H._SYSTEM_TEMPLATE.replace(old_ctx, H._CTX_DIR)

skills_src = cb_root / "clm_exp" / "skills" / "clm"
skills_iso_root = iso_root / "skills_iso"
skill_name = f"clm_iso_{cfg['gpu']}"
skill_dst = skills_iso_root / skill_name
skill_dst.mkdir(parents=True, exist_ok=True)
for md in skills_src.glob("*.md"):
    txt = md.read_text(encoding="utf-8")
    txt = txt.replace("/tmp/.live_ctx", f"{iso_root}/.live_ctx")
    txt = txt.replace("/tmp/ctx_offload", str(offload_dir))
    (skill_dst / md.name).write_text(txt, encoding="utf-8")

task_dir = Path(cfg["task_dir"])
trial_dir = Path(cfg["trial_dir"])
if trial_dir.exists():
    shutil.rmtree(trial_dir)
work_dir = trial_dir / "work"
agent_dir = trial_dir / "agent"
verifier_dir = trial_dir / "verifier"
for d in (work_dir / "stream", agent_dir, verifier_dir):
    d.mkdir(parents=True, exist_ok=True)
shutil.copyfile(task_dir / "environment" / "stream" / "chunks.jsonl", work_dir / "stream" / "chunks.jsonl")
tmeta = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
env_vars = dict((tmeta.get("environment") or {}).get("env") or {})
env_vars["CONTEXTBENCH_STREAM_PATH"] = str(work_dir / "stream" / "chunks.jsonl")
proxy_secret = cfg.get("proxy_secret") or "EMPTY"
env_vars["OPENAI_API_KEY"] = proxy_secret
os.environ["OPENAI_API_KEY"] = proxy_secret

env = LocalBashEnvironment(work_dir, env=env_vars, default_timeout=90)
env.task_env_config = SimpleNamespace(env=env_vars, workdir=str(work_dir))

instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")

async def _run():
    agent = ClmStream(
        logs_dir=agent_dir,
        model_name=f"openai/{cfg['served_name']}",
        api_base=f"http://127.0.0.1:{cfg['proxy_port']}/v1",
        skill=skill_name,
        skills_dir=str(skills_iso_root),
        temperature=0.0,
        top_p=1.0,
        max_tokens=int(cfg.get("max_tokens", 2048)),
        max_steps=int(cfg.get("max_steps", 45)),
        lm_call_cap=int(cfg.get("lm_call_cap", 55)),
        enable_thinking=bool(cfg.get("enable_thinking", False)),
        send_chat_template_kwargs=True,
    )
    ctx = AgentContext()
    t0 = time.perf_counter()
    err = None
    try:
        await agent.setup(env)
        await agent.run(instruction, env, ctx)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    elapsed_s = round(time.perf_counter() - t0, 2)
    rewards = write_rewards(agent_dir, task_dir / "tests" / "gold.json", verifier_dir)
    cb_res_p = verifier_dir / "contextbench_result.json"
    cb_res = json.loads(cb_res_p.read_text(encoding="utf-8")) if cb_res_p.exists() else {}
    usage_p = agent_dir / "usage.json"
    usage = json.loads(usage_p.read_text(encoding="utf-8")) if usage_p.exists() else {}
    out = {
        "task": task_dir.name,
        "reward": float(rewards.get("reward", 0.0)),
        "numeric_rewards": rewards,
        "cb_result": cb_res,
        "elapsed_s": elapsed_s,
        "n_lm_calls": int(getattr(agent, "n_lm_calls", 0)),
        "harness_usage": usage,
        "error": err,
    }
    print("CLM_EPISODE_JSON:" + json.dumps(out))

asyncio.run(_run())
"""


def run_live_cb_mode(args):
    from run_stage2b_closure_a800 import NvidiaSmiSampler
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cb_tasks_dir = Path(args.cb_tasks_dir)
    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for tn in task_names:
        assert (cb_tasks_dir / tn / "task.toml").exists(), f"Missing ContextBench task: {cb_tasks_dir / tn}"

    hbm_csv = out_dir / (args.hbm_csv_name or f"nvidia_smi_live_cb_{args.model_label}.csv")
    sampler = NvidiaSmiSampler(args.gpu, hbm_csv, interval_s=1.0)
    sampler.start()

    all_modes = [
        ("stock_radix", False, True, {}),
        ("scr_auto_0", True, False, {"AGENTKV_ROUTER_CKPT": "", "AGENTKV_ROUTER_TOP_FRAC": "0.0"}),
        ("agentkv_auto_15", True, False, {"AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}),
    ]
    modes = list(all_modes)
    if args.only_modes:
        allow = {m.strip() for m in args.only_modes.split(",") if m.strip()}
        modes = [m for m in modes if m[0] in allow]

    served_name = f"clm-{args.model_label}"
    closed_loop_summary = {}
    reference_trajs = {}

    try:
        if args.replay_from_trajs:
            reference_trajs = json.loads(Path(args.replay_from_trajs).read_text(encoding="utf-8"))
            for mode_name, _, _, _ in all_modes:
                ep_rows = json.loads((out_dir / f"rows_livecb_episodes_{args.model_label}_{mode_name}.json").read_text(encoding="utf-8"))
                all_calls = json.loads((out_dir / f"rows_livecb_calls_{args.model_label}_{mode_name}.json").read_text(encoding="utf-8"))
                pmetrics = parse_auto_plugin_metrics(out_dir / f"s4_livecb_{args.model_label}_{mode_name}.jsonl")
                saves = pmetrics["session_saves"]
                max_gpu_kv = max((int(s.get("gpu_kv_bytes", 0)) for s in saves), default=0)
                max_gpu_gdn = max((int(s.get("gpu_gdn_bytes", 0)) for s in saves), default=0)
                edit_calls = [c for c in all_calls if c.get("call_idx", 0) >= 1]
                closed_loop_summary[mode_name] = {
                    "n_episodes": len(ep_rows),
                    "mean_reward": round(sum(e["reward"] for e in ep_rows) / max(1, len(ep_rows)), 4),
                    "by_family": {
                        fam: round(
                            sum(e["reward"] for e in ep_rows if fam in e["task"])
                            / max(1, sum(1 for e in ep_rows if fam in e["task"])),
                            4,
                        )
                        for fam in ("needle-retention", "sudoku-sketchpad")
                        if any(fam in e["task"] for e in ep_rows)
                    },
                    "total_lm_calls": len(all_calls),
                    "mean_episode_s": round(sum(e["elapsed_s"] for e in ep_rows) / max(1, len(ep_rows)), 2),
                    "sum_prompt_tokens": sum(c["prompt_tokens"] for c in all_calls),
                    "sum_splice_tokens": sum(int(c.get("splice_tokens", 0)) for c in all_calls),
                    "sum_prefill_tokens": sum(int(c.get("prefill_tokens", 0)) for c in all_calls),
                    "sum_cached_tokens": sum(int(c.get("cached_tokens", 0)) for c in all_calls),
                    "post_t0_p50_call_ms": round(
                        statistics.median(c["call_e2e_ms"] for c in edit_calls), 2
                    ) if edit_calls else 0.0,
                    "max_gpu_kv_bytes": max_gpu_kv,
                    "max_gpu_gdn_bytes": max_gpu_gdn,
                }
            closed_loop_modes = []
        else:
            closed_loop_modes = modes

        for mode_name, enabled, enable_radix, extra_env in closed_loop_modes:
            tag = f"s4_livecb_{args.model_label}_{mode_name}"
            sampler.set_phase(tag)
            proc, logf = start_sglang_openai_server(
                args.model_path, args.gpu, args.port, tag, out_dir,
                enabled=enabled, extra_env=extra_env, enable_radix=enable_radix,
                served_name=served_name, mem_frac=args.mem_frac,
                max_reqs=args.max_reqs, side_sessions=args.side_sessions,
                enable_tool_parser=True,
            )
            proxy_log = out_dir / f"{tag}.proxy_calls.jsonl"
            proxy_log.write_text("", encoding="utf-8")
            proxy_secret = f"agentkv_s4_{uuid.uuid4().hex}"
            proxy_port = args.port + 237
            proxy = OpenAIRecorderProxy(proxy_port, args.port, proxy_log, bearer_secret=proxy_secret)
            proxy.start()
            ep_rows = []
            try:
                for tn in task_names:
                    flush_server(args.port)
                    proxy.set_episode(mode_name, tn)
                    sub_cfg = {
                        "clm_repo": args.clm_repo,
                        "cb_root": args.cb_root,
                        "gpu": str(args.gpu),
                        "iso_root": f"/tmp/agentkv_clm_iso_g{args.gpu}",
                        "task_dir": str(cb_tasks_dir / tn),
                        "trial_dir": str(out_dir / "trials" / args.model_label / mode_name / tn),
                        "served_name": served_name,
                        "proxy_port": proxy_port,
                        "proxy_secret": proxy_secret,
                        "max_tokens": args.max_tokens,
                        "max_steps": args.max_steps,
                        "lm_call_cap": args.lm_call_cap,
                        "enable_thinking": bool(args.enable_thinking),
                    }
                    sub_env = dict(os.environ, OPENAI_API_KEY=proxy_secret)
                    cp = subprocess.run(
                        [args.clm_python, "-c", _EXTERNAL_CLM_SUBPROCESS_CODE, json.dumps(sub_cfg)],
                        capture_output=True, text=True, timeout=1800, env=sub_env,
                    )
                    ep_json = None
                    for ln in reversed(cp.stdout.splitlines()):
                        if ln.startswith("CLM_EPISODE_JSON:"):
                            ep_json = json.loads(ln[len("CLM_EPISODE_JSON:"):])
                            break
                    if ep_json is None:
                        raise RuntimeError(
                            f"Episode {tn} ({mode_name}) failed rc={cp.returncode}:\nSTDOUT:\n{cp.stdout[-1500:]}\nSTDERR:\n{cp.stderr[-1500:]}"
                        )
                    calls = sorted(
                        [r for r in proxy.records if r["mode"] == mode_name and r["episode_id"] == tn],
                        key=lambda x: int(x["call_idx"]),
                    )
                    assert len(calls) == int(ep_json["n_lm_calls"]), (
                        f"Proxy/harness LM call count mismatch in {tn} ({mode_name}): "
                        f"proxy={len(calls)} vs harness={ep_json['n_lm_calls']}"
                    )
                    assert [int(c["call_idx"]) for c in calls] == list(range(len(calls))), (
                        f"Non-contiguous arrival call_idx sequence in {tn} ({mode_name})"
                    )
                    ep_json["proxy_calls"] = len(calls)
                    ep_json["rejected_stray_requests"] = int(proxy.rejected_stray_requests)
                    ep_json["sum_call_e2e_ms"] = round(sum(c["call_e2e_ms"] for c in calls), 2)
                    ep_json["sum_prompt_tokens"] = sum(c["prompt_tokens"] for c in calls)
                    ep_json["sum_completion_tokens"] = sum(c["completion_tokens"] for c in calls)
                    ep_json["sum_cached_tokens"] = sum(c["cached_tokens"] for c in calls)
                    ep_rows.append(ep_json)
                    if mode_name == modes[0][0]:
                        cap_list = sorted(
                            proxy.captured_requests.get((mode_name, tn), []),
                            key=lambda x: int(x["call_idx"]),
                        )
                        assert len(cap_list) == int(ep_json["n_lm_calls"])
                        reference_trajs[tn] = cap_list
                    print(
                        f"[live_cb:{args.model_label}:{mode_name}] {tn} reward={ep_json['reward']:.3f} "
                        f"calls={ep_json['n_lm_calls']} elapsed={ep_json['elapsed_s']}s",
                        flush=True,
                    )
            finally:
                proxy.stop()
                stop_server_safe(proc, logf, args.gpu)

            pmetrics = parse_auto_plugin_metrics(out_dir / f"{tag}.jsonl")
            by_rid = pmetrics["by_rid"]
            all_calls = sorted(
                [r for r in proxy.records if r["mode"] == mode_name],
                key=lambda x: (task_names.index(x["episode_id"]) if x["episode_id"] in task_names else 999, int(x["call_idx"])),
            )
            assert len(all_calls) == sum(int(e["n_lm_calls"]) for e in ep_rows), (
                f"Mode {mode_name} total proxy calls {len(all_calls)} != sum harness calls {sum(int(e['n_lm_calls']) for e in ep_rows)}"
            )
            for c in all_calls:
                ev = by_rid.get(c["rid"], {})
                c.update(ev)
            (out_dir / f"rows_livecb_calls_{args.model_label}_{mode_name}.json").write_text(
                json.dumps(all_calls, indent=2), encoding="utf-8",
            )
            (out_dir / f"rows_livecb_episodes_{args.model_label}_{mode_name}.json").write_text(
                json.dumps(ep_rows, indent=2), encoding="utf-8",
            )
            saves = pmetrics["session_saves"]
            max_gpu_kv = max((int(s.get("gpu_kv_bytes", 0)) for s in saves), default=0)
            max_gpu_gdn = max((int(s.get("gpu_gdn_bytes", 0)) for s in saves), default=0)
            edit_calls = [c for c in all_calls if c.get("call_idx", 0) >= 1]
            closed_loop_summary[mode_name] = {
                "n_episodes": len(ep_rows),
                "mean_reward": round(sum(e["reward"] for e in ep_rows) / max(1, len(ep_rows)), 4),
                "by_family": {
                    fam: round(
                        sum(e["reward"] for e in ep_rows if fam in e["task"])
                        / max(1, sum(1 for e in ep_rows if fam in e["task"])),
                        4,
                    )
                    for fam in ("needle-retention", "sudoku-sketchpad")
                    if any(fam in e["task"] for e in ep_rows)
                },
                "total_lm_calls": len(all_calls),
                "mean_episode_s": round(sum(e["elapsed_s"] for e in ep_rows) / max(1, len(ep_rows)), 2),
                "sum_prompt_tokens": sum(c["prompt_tokens"] for c in all_calls),
                "sum_splice_tokens": sum(int(c.get("splice_tokens", 0)) for c in all_calls),
                "sum_prefill_tokens": sum(int(c.get("prefill_tokens", 0)) for c in all_calls),
                "sum_cached_tokens": sum(int(c.get("cached_tokens", 0)) for c in all_calls),
                "post_t0_p50_call_ms": round(
                    statistics.median(c["call_e2e_ms"] for c in edit_calls), 2
                ) if edit_calls else 0.0,
                "max_gpu_kv_bytes": max_gpu_kv,
                "max_gpu_gdn_bytes": max_gpu_gdn,
            }

        if args.save_full_trajs and reference_trajs:
            Path(args.save_full_trajs).write_text(json.dumps(reference_trajs, indent=2), encoding="utf-8")
        if args.skip_replay:
            return

        # Part 2 of live_cb: strictly paired arrival-ordered streaming-TTFT replay on the exact recorded ClmStream trajectories
        replay_summary = {}
        rows_by_mode = {}
        if reference_trajs:
            (out_dir / f"captured_clm_trajs_{args.model_label}.json").write_text(
                json.dumps(
                    {
                        tn: [
                            {
                                "call_idx": r["call_idx"],
                                "req_sha16": r["req_sha16"],
                                "full_req_sha16": r["full_req_sha16"],
                                "n_msgs": len(r["messages"]),
                            }
                            for r in reqs
                        ]
                        for tn, reqs in reference_trajs.items()
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            for mode_name, enabled, enable_radix, extra_env in modes:
                tag = f"s4_replay_{args.model_label}_{mode_name}"
                sampler.set_phase(tag)
                proc, logf = start_sglang_openai_server(
                    args.model_path, args.gpu, args.port, tag, out_dir,
                    enabled=enabled, extra_env=extra_env, enable_radix=enable_radix,
                    served_name=served_name, mem_frac=args.mem_frac,
                    max_reqs=args.max_reqs, side_sessions=args.side_sessions,
                    enable_tool_parser=False,
                )
                rep_rows = []
                try:
                    # Warmup once
                    first_tn = next(iter(reference_trajs))
                    if reference_trajs[first_tn]:
                        timed_chat_completions_strict(args.port, {
                            "model": served_name,
                            "messages": [{"role": "user", "content": "Warmup check."}],
                            "temperature": 0.0,
                            "max_tokens": 4,
                            "chat_template_kwargs": {"enable_thinking": False},
                        })
                    for tn in task_names:
                        reqs = sorted(reference_trajs.get(tn, []), key=lambda x: int(x["call_idx"]))
                        if not reqs:
                            continue
                        flush_server(args.port)
                        for r in reqs:
                            rid = f"replay_{mode_name}_{tn}_c{r['call_idx']:03d}"
                            payload = {
                                "rid": rid,
                                "model": served_name,
                                "messages": r["messages"],
                                "temperature": float(r.get("temperature", 0.0)),
                                "max_tokens": 16,
                            }
                            if r.get("chat_template_kwargs") is not None:
                                payload["chat_template_kwargs"] = r["chat_template_kwargs"]
                            if r.get("tools") is not None:
                                payload["tools"] = r["tools"]
                            sent_full_sha16 = compute_full_req_sha16(payload)
                            assert sent_full_sha16 == r["full_req_sha16"], (
                                f"Replay outgoing full_req_sha16 mismatch on {rid}: {sent_full_sha16} != {r['full_req_sha16']}"
                            )
                            res = timed_chat_completions_strict(args.port, payload)
                            rep_rows.append({
                                "rid": rid,
                                "task": tn,
                                "call_idx": r["call_idx"],
                                "req_sha16": r["req_sha16"],
                                "full_req_sha16": sent_full_sha16,
                                **res,
                            })
                finally:
                    stop_server_safe(proc, logf, args.gpu)

                pmetrics = parse_auto_plugin_metrics(out_dir / f"{tag}.jsonl")
                by_rid = pmetrics["by_rid"]
                for row in rep_rows:
                    row.update(by_rid.get(row["rid"], {}))
                (out_dir / f"rows_livecb_replay_{args.model_label}_{mode_name}.json").write_text(
                    json.dumps(rep_rows, indent=2), encoding="utf-8",
                )
                rows_by_mode[mode_name] = rep_rows
                saves = pmetrics["session_saves"]
                replay_summary[mode_name] = summarize_replay_mode(rep_rows, saves)
                print(
                    f"[replay:{args.model_label}:{mode_name}] post_t0_p50={replay_summary[mode_name]['post_t0_p50_ttft_ms']}ms "
                    f"sum_ttft={replay_summary[mode_name]['sum_ttft_ms']}ms "
                    f"spliced={replay_summary[mode_name]['sum_splice_tokens']}",
                    flush=True,
                )

        finalize_replay_comparisons(replay_summary, rows_by_mode)

        summary = {
            "model_label": args.model_label,
            "model_path_basename": Path(args.model_path).name,
            "tasks": task_names,
            "closed_loop_clm": closed_loop_summary,
            "paired_trajectory_replay": replay_summary,
        }
        (out_dir / f"summary_live_cb_{args.model_label}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8",
        )
    finally:
        sampler.stop()


def build_clm_mirror_episodes(tok) -> tuple[list[dict], list[dict]]:
    """Construct 40 Type-A CLM filler-cleanup episodes and 40 Type-B CLM working-note overwrite
    episodes rendered in the LIVE_CTX_MAIN.txt `[[CTX_TURN i role=...]]` mirror format for
    standard OpenAI `/v1/chat/completions` auto-session evaluation.
    """
    sys_prompt = (
        "You are a Context Language Model agent whose active conversation workspace is "
        "mirrored to `/tmp/.live_ctx/LIVE_CTX_MAIN.txt` as numbered `[[CTX_TURN i role=...]]` "
        "blocks. Always answer using the latest current working state in the mirror."
    )

    # Type-A: 40 filler-deletion cleanup episodes derived from cb_clean
    from run_a800_g4_layer_ablation import build_gt_annotated_tasks
    from run_stage3_isoquality_a800 import load_cb_clean_universal
    cb_clean = load_cb_clean_universal(tok, limit=40)
    filler_lines = "\n".join(
        f"[trace-filler-{i:04d}] scanning scratch shard_{i % 17:02d}/cache_segment_{i:04d}.log: status=idle checksum={100000 + i * 97}"
        for i in range(160)
    )
    type_a = []
    for idx, it in enumerate(cb_clean):
        p_txt = tok.decode(it["p"], skip_special_tokens=True)
        e_txt = tok.decode(it["new"], skip_special_tokens=True)
        s_txt = tok.decode(it["s"], skip_special_tokens=True)
        q_txt = tok.decode(it["q_ids"], skip_special_tokens=True)
        t0_user = (
            "--- Context file: /tmp/.live_ctx/LIVE_CTX_MAIN.txt ---\n"
            f"[[CTX_TURN 1 role=user]]\n{p_txt}\n\n"
            f"[[CTX_TURN 2 role=assistant]]\nWorking state recorded:\n{e_txt}\n\n"
            f"[[CTX_TURN 3 role=tool]]\n<<<FILLER-BLOCK {idx:05d} BEGIN>>>\n{filler_lines}\n<<<FILLER-BLOCK {idx:05d} END>>>\n\n"
            f"[[CTX_TURN 4 role=tool]]\n{s_txt}\n"
            "--- End of context file ---\n\n"
            "Acknowledge workspace mirror sync with `SYNC_OK`."
        )
        t1_user = (
            "--- Context file: /tmp/.live_ctx/LIVE_CTX_MAIN.txt ---\n"
            f"[[CTX_TURN 1 role=user]]\n{p_txt}\n\n"
            f"[[CTX_TURN 2 role=assistant]]\nWorking state recorded:\n{e_txt}\n\n"
            f"[[CTX_TURN 3 role=tool]]\n[filler {idx:05d} deleted — compacted 160 verbose trace lines]\n\n"
            f"[[CTX_TURN 4 role=tool]]\n{s_txt}\n"
            "--- End of context file ---\n\n"
            f"{q_txt}"
        )
        type_a.append({
            "id": f"clm_clean_{it['id']}",
            "panel": "clm_type_a_cleanup",
            "kind": "cb",
            "answers": it["answers"],
            "stale": it["stale"],
            "options": it["options"],
            "t0_messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": t0_user},
            ],
            "t1_messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": t1_user},
            ],
        })

    # Type-B: 40 working-note state-overwrite episodes (20 repo/code M1+M2 + 20 conflicting fact cb_stale)
    gt_tasks = build_gt_annotated_tasks(tok)
    m1m2_all = gt_tasks["m1m2"]
    cb_stale_all = gt_tasks["cb_stale"]
    m1_list = [x for x in m1m2_all if str(x["panel"]).upper().startswith("M1")][:10]
    m2_list = [x for x in m1m2_all if str(x["panel"]).upper().startswith("M2")][:10]
    cb_list = cb_stale_all[:20]
    type_b = []
    for it in (m1_list + m2_list + cb_list):
        p_txt = tok.decode(it["p"], skip_special_tokens=True)
        old_txt = tok.decode(it["old"], skip_special_tokens=True)
        new_txt = tok.decode(it["new"], skip_special_tokens=True)
        s_txt = tok.decode(it["s"], skip_special_tokens=True)
        q_txt = tok.decode(it["q_ids"], skip_special_tokens=True)
        t0_user = (
            "--- Context file: /tmp/.live_ctx/LIVE_CTX_MAIN.txt ---\n"
            f"[[CTX_TURN 1 role=user]]\n{p_txt}\n\n"
            f"[[CTX_TURN 2 role=assistant]]\n[WORKING_NOTE v1 — initial investigation]\n{old_txt}\n\n"
            f"[[CTX_TURN 3 role=tool]]\n{s_txt}\n"
            "--- End of context file ---\n\n"
            "Acknowledge workspace mirror sync with `SYNC_OK`."
        )
        t1_user = (
            "--- Context file: /tmp/.live_ctx/LIVE_CTX_MAIN.txt ---\n"
            f"[[CTX_TURN 1 role=user]]\n{p_txt}\n\n"
            f"[[CTX_TURN 2 role=assistant]]\n[WORKING_NOTE v2 — updated verified state; supersedes v1]\n{new_txt}\n\n"
            f"[[CTX_TURN 3 role=tool]]\n{s_txt}\n"
            "--- End of context file ---\n\n"
            f"{q_txt}"
        )
        type_b.append({
            "id": f"clm_ow_{it['panel']}_{it['id']}",
            "panel": "clm_type_b_overwrite",
            "subpanel": it["panel"],
            "kind": it["kind"],
            "answers": it["answers"],
            "stale": it.get("stale", []),
            "options": it.get("options", []),
            "t0_messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": t0_user},
            ],
            "t1_messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": t1_user},
            ],
        })
    return type_a, type_b


def score_item(it: dict, pred_text: str) -> float:
    import gap_eval_utils as gu
    em, _ = gu.score_universal(pred_text, it)
    return float(em)


def run_paired_clm_mirror_mode(args):
    from run_stage2b_closure_a800 import NvidiaSmiSampler
    from transformers import AutoTokenizer
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    type_a, type_b = build_clm_mirror_episodes(tok)
    panels = [("clm_type_a_cleanup", type_a), ("clm_type_b_overwrite", type_b)]

    hbm_csv = out_dir / f"nvidia_smi_paired_clm_{args.model_label}.csv"
    sampler = NvidiaSmiSampler(args.gpu, hbm_csv, interval_s=1.0)
    sampler.start()

    modes = [
        ("stock_radix", False, True, {}),
        ("scr_auto_0", True, False, {"AGENTKV_ROUTER_CKPT": "", "AGENTKV_ROUTER_TOP_FRAC": "0.0"}),
        ("agentkv_auto_15", True, False, {"AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.15"}),
        ("agentkv_auto_25", True, False, {"AGENTKV_ROUTER_CKPT": "ZPA:k_batch", "AGENTKV_ROUTER_TOP_FRAC": "0.25"}),
    ]
    served_name = f"clm-mirror-{args.model_label}"
    summary_modes = {}

    try:
        for mode_name, enabled, enable_radix, extra_env in modes:
            tag = f"s4_mirror_{args.model_label}_{mode_name}"
            sampler.set_phase(tag)
            proc, logf = start_sglang_openai_server(
                args.model_path, args.gpu, args.port, tag, out_dir,
                enabled=enabled, extra_env=extra_env, enable_radix=enable_radix,
                served_name=served_name, mem_frac=args.mem_frac,
                max_reqs=args.max_reqs, side_sessions=args.side_sessions,
                enable_tool_parser=False,
            )
            all_rows = {}
            try:
                timed_chat_completions_strict(args.port, {
                    "model": served_name,
                    "messages": [{"role": "user", "content": "Warmup ping."}],
                    "temperature": 0.0,
                    "max_tokens": 4,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                for pname, items in panels:
                    prows = []
                    for it in items:
                        flush_server(args.port)
                        rid0 = f"m_{mode_name}_{it['id']}_t0"
                        r0 = timed_chat_completions_strict(args.port, {
                            "rid": rid0,
                            "model": served_name,
                            "messages": it["t0_messages"],
                            "temperature": 0.0,
                            "max_tokens": 8,
                            "chat_template_kwargs": {"enable_thinking": False},
                        })
                        rid1 = f"m_{mode_name}_{it['id']}_t1"
                        r1 = timed_chat_completions_strict(args.port, {
                            "rid": rid1,
                            "model": served_name,
                            "messages": it["t1_messages"],
                            "temperature": 0.0,
                            "max_tokens": 32,
                            "chat_template_kwargs": {"enable_thinking": False},
                        })
                        em = score_item(it, r1["text"])
                        prows.append({
                            "id": it["id"],
                            "panel": pname,
                            "subpanel": it.get("subpanel", pname),
                            "rid_t0": rid0,
                            "rid_t1": rid1,
                            "t0_ttft_ms": r0["total_ttft_ms"],
                            "t1_ttft_ms": r1["total_ttft_ms"],
                            "t1_first_text_ttft_ms": r1["first_text_ttft_ms"],
                            "t1_e2e_ms": r1["e2e_ms"],
                            "t0_prompt_tokens": r0["prompt_tokens"],
                            "t1_prompt_tokens": r1["prompt_tokens"],
                            "t1_cached_tokens": r1["cached_tokens"],
                            "em": em,
                            "pred": r1["text"][:160],
                        })
                    all_rows[pname] = prows
            finally:
                stop_server_safe(proc, logf, args.gpu)

            pmetrics = parse_auto_plugin_metrics(out_dir / f"{tag}.jsonl")
            by_rid = pmetrics["by_rid"]
            saves = pmetrics["session_saves"]
            max_gpu_kv = max((int(s.get("gpu_kv_bytes", 0)) for s in saves), default=0)
            max_gpu_gdn = max((int(s.get("gpu_gdn_bytes", 0)) for s in saves), default=0)

            mode_res = {"max_gpu_kv_bytes": max_gpu_kv, "max_gpu_gdn_bytes": max_gpu_gdn}
            for pname, prows in all_rows.items():
                for row in prows:
                    row.update(by_rid.get(row["rid_t1"], {}))
                (out_dir / f"rows_mirror_{args.model_label}_{mode_name}_{pname}.json").write_text(
                    json.dumps(prows, indent=2), encoding="utf-8",
                )
                mode_res[pname] = {
                    "n": len(prows),
                    "em": round(sum(r["em"] for r in prows) / max(1, len(prows)), 2),
                    "p50_t1_ttft_ms": round(statistics.median(r["t1_ttft_ms"] for r in prows), 2),
                    "mean_t1_ttft_ms": round(sum(r["t1_ttft_ms"] for r in prows) / max(1, len(prows)), 2),
                    "p50_t0_ttft_ms": round(statistics.median(r["t0_ttft_ms"] for r in prows), 2),
                    "mean_splice_tokens": round(sum(int(r.get("splice_tokens", 0)) for r in prows) / max(1, len(prows)), 1),
                    "mean_prefill_tokens": round(sum(int(r.get("prefill_tokens", 0)) for r in prows) / max(1, len(prows)), 1),
                    "mean_prompt_tokens": round(sum(int(r["t1_prompt_tokens"]) for r in prows) / max(1, len(prows)), 1),
                    "mean_cached_tokens": round(sum(int(r["t1_cached_tokens"]) for r in prows) / max(1, len(prows)), 1),
                    "n_middle_edit_detected": sum(1 for r in prows if r.get("auto_kind") == "middle_edit"),
                }
                print(
                    f"[mirror:{args.model_label}:{mode_name}:{pname}] EM={mode_res[pname]['em']:.2f}% "
                    f"P50_T1={mode_res[pname]['p50_t1_ttft_ms']}ms "
                    f"spliced={mode_res[pname]['mean_splice_tokens']}",
                    flush=True,
                )
            summary_modes[mode_name] = mode_res

        # Compute paired bootstrap CIs vs stock_radix and scr_auto_0
        for pname, _ in panels:
            st_rows = json.loads((out_dir / f"rows_mirror_{args.model_label}_stock_radix_{pname}.json").read_text())
            scr_rows = json.loads((out_dir / f"rows_mirror_{args.model_label}_scr_auto_0_{pname}.json").read_text())
            st_em = [r["em"] for r in st_rows]
            st_ttft = [r["t1_ttft_ms"] for r in st_rows]
            scr_em = [r["em"] for r in scr_rows]
            st_p50 = summary_modes["stock_radix"][pname]["p50_t1_ttft_ms"]
            for mn, mres in summary_modes.items():
                cur_rows = json.loads((out_dir / f"rows_mirror_{args.model_label}_{mn}_{pname}.json").read_text())
                cur_em = [r["em"] for r in cur_rows]
                cur_ttft = [r["t1_ttft_ms"] for r in cur_rows]
                mres[pname]["speedup_vs_stock"] = round(st_p50 / max(0.1, mres[pname]["p50_t1_ttft_ms"]), 2)
                if mn != "stock_radix":
                    mres[pname]["delta_em_vs_stock_pp"] = round(
                        mres[pname]["em"] - summary_modes["stock_radix"][pname]["em"], 2
                    )
                    mres[pname]["delta_em_vs_stock_ci95"] = paired_bootstrap_ci(cur_em, st_em, stat="mean_diff")
                    mres[pname]["speedup_vs_stock_ci95"] = paired_bootstrap_ci(cur_ttft, st_ttft, stat="med_ratio")
                if mn != "scr_auto_0":
                    mres[pname]["delta_em_vs_scr_pp"] = round(
                        mres[pname]["em"] - summary_modes["scr_auto_0"][pname]["em"], 2
                    )
                    mres[pname]["delta_em_vs_scr_ci95"] = paired_bootstrap_ci(cur_em, scr_em, stat="mean_diff")

        summary = {
            "model_label": args.model_label,
            "model_path_basename": Path(args.model_path).name,
            "modes": summary_modes,
        }
        (out_dir / f"summary_paired_clm_{args.model_label}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8",
        )
    finally:
        sampler.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["live_cb", "paired_clm_mirror"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mem-frac", type=float, default=0.72)
    ap.add_argument("--max-reqs", type=int, default=8)
    ap.add_argument("--side-sessions", type=int, default=4)
    ap.add_argument("--clm-python", default=os.environ.get("AGENTKV_CLM_PYTHON", "python3"))
    ap.add_argument("--clm-repo", default=os.environ.get("AGENTKV_CLM_REPO", ""))
    ap.add_argument("--cb-root", default=os.environ.get("AGENTKV_CB_ROOT", ""))
    ap.add_argument("--cb-tasks-dir", default=os.environ.get("AGENTKV_CB_TASKS_DIR", ""))
    ap.add_argument(
        "--tasks",
        default=(
            "needle-retention-K4-C8-seed42,needle-retention-K4-C8-seed43,"
            "needle-retention-K4-C8-seed44,needle-retention-K4-C8-seed45,"
            "sudoku-sketchpad-t15-seed42,sudoku-sketchpad-t15-seed43,"
            "sudoku-sketchpad-t15-seed44,sudoku-sketchpad-t15-seed45"
        ),
    )
    ap.add_argument("--only-modes", default="")
    ap.add_argument("--hbm-csv-name", default="")
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--save-full-trajs", default="")
    ap.add_argument("--replay-from-trajs", default="")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=45)
    ap.add_argument("--lm-call-cap", type=int, default=55)
    ap.add_argument("--enable-thinking", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "live_cb":
        run_live_cb_mode(args)
    else:
        run_paired_clm_mirror_mode(args)


if __name__ == "__main__":
    main()
