# SPDX-License-Identifier: Apache-2.0
"""Live SGLang 0.5.17 evaluation on public CompactBench (113 items, Panel B)."""
import argparse
import bisect
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
from agentkv.planner import encode_metadata
from agentkv.selectors import entity_1hop

PYTHON = "/data/caotianci/qwen35_sd_bench/venv-sglang/bin/python"


def normalized(text):
    return " ".join(text.strip().strip("`\"'.,:;!? \t\r\n").split()).casefold()


def gpu_mem(gpus):
    out = subprocess.check_output(
        ["nvidia-smi", "-i", gpus, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [int(x.strip()) for x in out.strip().splitlines() if x.strip()]


def http(port, route, data=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=600)


def request(port, data):
    start = time.perf_counter()
    ttft = None
    last = None
    with http(port, "generate", data) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                break
            last = json.loads(body)
            assert "error" not in last, last
            if ttft is None and last.get("text"):
                ttft = 1000.0 * (time.perf_counter() - start)
    assert last is not None
    if ttft is None:
        ttft = 1000.0 * (time.perf_counter() - start)
    return dict(
        rid=data["rid"],
        generated=last.get("text", ""),
        ttft_ms=ttft,
        e2e_ms=1000.0 * (time.perf_counter() - start),
        prompt_tokens=len(data["input_ids"]),
    )


def start_server(args, enabled, horizon, tag, out_dir):
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    assert all(m == 0 for m in gpu_mem(args.gpus)), f"GPUs {args.gpus} not free: {gpu_mem(args.gpus)}"
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpus,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{ROOT}/agentkv/_site:{ROOT}:{ROOT}/vendor",
        AGENTKV_ENABLED="1" if enabled else "0",
        AGENTKV_MODEL=args.model,
        AGENTKV_SIDE_DEVICE=args.side_device,
        AGENTKV_TRANSPORT_MODE=args.transport_mode,
        AGENTKV_POST_REPAIR_HORIZON=str(horizon),
        AGENTKV_SCALAR_VERIFY="0",
        AGENTKV_METRICS_PATH=str(out_dir / f"{tag}.jsonl"),
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        HF_HUB_OFFLINE="1",
    )
    for var, name in [
        ("HF_HOME", "hf"), ("XDG_CACHE_HOME", "xdg"), ("TRITON_CACHE_DIR", "triton"),
        ("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("CUDA_CACHE_PATH", "cuda"), ("TVM_FFI_CACHE_DIR", "tvm_ffi"),
        ("TMPDIR", "tmp"), ("PIP_CACHE_DIR", "pip"),
    ]:
        d = ROOT / "cache" / name
        d.mkdir(parents=True, exist_ok=True)
        env[var] = str(d)
    env["PATH"] = str(Path(PYTHON).parent) + ":" + env["PATH"]
    cmd = [
        PYTHON, "-m", "sglang.launch_server",
        "--model-path", args.model_path,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--tp-size", str(len(gpu_list)),
        "--dtype", "bfloat16",
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--max-running-requests", "8",
        "--context-length", "32768",
        "--chunked-prefill-size", "1024",
        "--attention-backend", "flashinfer",
        "--disable-cuda-graph",
        "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--mm-feature-transport", "cpu",
        "--file-storage-path", str(ROOT / "storage"),
    ]
    (out_dir / f"{tag}.jsonl").write_text("")
    logf = (out_dir / f"{tag}.log").open("w")
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(900):
        assert proc.poll() is None, f"Server exited early; see {out_dir}/{tag}.log"
        try:
            with http(args.port, "health"):
                break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError(f"Server {tag} failed to become healthy")
    return proc, logf


def stop_server(proc, logf, gpus):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    logf.close()
    for _ in range(150):
        if all(m == 0 for m in gpu_mem(gpus)):
            break
        time.sleep(0.2)
    assert all(m == 0 for m in gpu_mem(gpus)), f"GPUs {gpus} did not clear: {gpu_mem(gpus)}"


def random_spans(s_len, item_id, frac=0.10, block=32):
    n_blocks = max(1, (s_len + block - 1) // block)
    k = max(1, math.ceil(n_blocks * frac))
    seed = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(range(n_blocks), min(k, n_blocks)))
    spans = []
    for b in chosen:
        a, e = b * block, min(s_len, (b + 1) * block)
        if a < e:
            if spans and a <= spans[-1][1]:
                spans[-1][1] = e
            else:
                spans.append([a, e])
    return spans


def prepare_items(model_path, data_path, limit=0):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    raw = json.loads(Path(data_path).read_text())
    if limit > 0:
        raw = raw[:limit]
    prepared = []
    for item in raw:
        p, old, new, s = item["P_text"], item["E_old_text"], item["E_new_text"], item["S_text"]
        enc_old = tok(p + old + s, add_special_tokens=False, return_offsets_mapping=True)
        enc_new = tok(p + new + s, add_special_tokens=False, return_offsets_mapping=True)
        so_old = [a for a, _ in enc_old["offset_mapping"]]
        so_new = [a for a, _ in enc_new["offset_mapping"]]
        pl = bisect.bisect_left(so_old, len(p))
        pn = bisect.bisect_left(so_new, len(p))
        old_end = bisect.bisect_left(so_old, len(p) + len(old))
        new_end = bisect.bisect_left(so_new, len(p) + len(new))
        if pl == pn and enc_old["input_ids"][:pl] == enc_new["input_ids"][:pn] and enc_old["input_ids"][old_end:] == enc_new["input_ids"][new_end:]:
            p_ids = enc_new["input_ids"][:pn]
            old_ids = enc_old["input_ids"][pl:old_end]
            new_ids = enc_new["input_ids"][pn:new_end]
            s_ids = enc_new["input_ids"][new_end:]
            s_base = len(p) + len(new)
            s_offsets = [(max(0, a - s_base), max(0, b - s_base)) for a, b in enc_new["offset_mapping"][new_end:]]
        else:
            p_ids = tok.encode(p, add_special_tokens=False)
            old_ids = tok.encode(old, add_special_tokens=False)
            new_ids = tok.encode(new, add_special_tokens=False)
            enc_s = tok(s, add_special_tokens=False, return_offsets_mapping=True)
            s_ids = enc_s["input_ids"]
            s_offsets = enc_s["offset_mapping"]
        probe = item["probe"]
        q, answers, stale, options = probe["question"], probe["answer"], probe["stale"], probe["options"]
        if options:
            prompt = f"{q}\nOptions:\n" + "\n".join(f"- {o}" for o in options) + "\nAnswer with ONLY the exact option text."
        else:
            prompt = f"{q}\nAnswer concisely with ONLY the exact value or code."
        q_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = tok.encode(q_text, add_special_tokens=False)
        ss = len(p_ids) + len(new_ids)
        t0 = time.perf_counter()
        ag_spans = entity_1hop(s, s_offsets, old, new, ss)
        plan_ms = (time.perf_counter() - t0) * 1000.0
        r10_spans = random_spans(len(s_ids), item["id"], frac=0.10)
        stale_in_s = any(st in s for st in stale if st)
        prepared.append(dict(
            id=item["id"], p=p_ids, old=old_ids, new=new_ids, s=s_ids, q=q_ids,
            answers=answers, stale=stale, options=options, stale_in_S=stale_in_s,
            agentkv_spans=ag_spans, random10_spans=r10_spans, cpu_planner_ms=plan_ms,
        ))
    return prepared


def score_item(text, answers, stale, options):
    clean = normalized(text)
    other = stale + [o for o in options if o not in answers]
    acc = float(
        clean in {normalized(x) for x in answers}
        or (any(normalized(x) in clean for x in answers if x)
            and not any(normalized(x) in clean for x in other if x))
    )
    stale_hit = float(any(normalized(x) in clean for x in stale if x))
    return acc, stale_hit


def parse_metrics(jsonl_path, rid_prefix):
    splices = 0
    transports = 0
    prefill_tok = 0
    if not jsonl_path.exists():
        return splices, transports, prefill_tok
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        rid = str(ev.get("rid", ""))
        if not rid.startswith(rid_prefix):
            continue
        if ev.get("event") == "splice":
            splices += 1
        elif ev.get("event") == "transport":
            transports += 1
        elif ev.get("event") == "plan":
            prefill_tok += int(ev.get("native_prefill_tokens", 0))
    return splices, transports, prefill_tok


def run_mode(port, items, mode, jsonl_path):
    results = []
    for idx, row in enumerate(items):
        with http(port, "flush_cache", {}):
            pass
        sess = f"cb_{mode}_{row['id']}"
        old_payload = dict(
            input_ids=row["p"] + row["old"] + row["s"],
            extra_key=sess,
            rid=sess + "_old",
            stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        )
        old_res = request(port, old_payload)
        prefix = row["p"] + row["new"]
        edit_rid = sess + "_edit"
        if mode != "stock":
            spans = [] if mode == "scr" else (row["random10_spans"] if mode == "random10" else row["agentkv_spans"])
            edit_rid = encode_metadata(edit_rid, dict(
                suffix_start=len(prefix),
                suffix_length=len(row["s"]),
                repair_token_spans=spans,
            ))
        edit_payload = dict(
            input_ids=prefix + row["s"] + row["q"],
            extra_key=sess,
            rid=edit_rid,
            stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=32),
        )
        ed_res = request(port, edit_payload)
        acc, stale_hit = score_item(ed_res["generated"], row["answers"], row["stale"], row["options"])
        sp, tr, _ = parse_metrics(jsonl_path, sess + "_edit")
        results.append(dict(
            id=row["id"],
            stale_in_S=row["stale_in_S"],
            acc=acc,
            stale_hit=stale_hit,
            generated=ed_res["generated"],
            answers=row["answers"],
            stale=row["stale"],
            ttft_ms=ed_res["ttft_ms"],
            e2e_ms=ed_res["e2e_ms"],
            old_turn_ms=old_res["e2e_ms"],
            prompt_tokens=ed_res["prompt_tokens"],
            shift=len(row["new"]) - len(row["old"]),
            splices=sp,
            transports=tr,
            repair_tokens=sum(b - a for a, b in (row["agentkv_spans"] if mode == "agentkv" else (row["random10_spans"] if mode == "random10" else []))),
        ))
        if (idx + 1) % 25 == 0 or idx + 1 == len(items):
            cur_acc = statistics.mean(r["acc"] for r in results) * 100
            cur_ttft = statistics.median(r["ttft_ms"] for r in results)
            print(f"[{mode}] {idx+1}/{len(items)} acc={cur_acc:.1f}% med_ttft={cur_ttft:.1f}ms", flush=True)
    return results


def summarize(all_res):
    out = {}
    stock_med = statistics.median(r["ttft_ms"] for r in all_res["stock"]) if "stock" in all_res else None
    stock_old = statistics.mean(r["old_turn_ms"] for r in all_res["stock"]) if "stock" in all_res else None
    for mode, rows in all_res.items():
        st = [r for r in rows if r["stale_in_S"]]
        sf = [r for r in rows if not r["stale_in_S"]]
        med_ttft = statistics.median(r["ttft_ms"] for r in rows)
        mean_old = statistics.mean(r["old_turn_ms"] for r in rows)
        out[mode] = dict(
            n=len(rows),
            all_acc=round(statistics.mean(r["acc"] for r in rows) * 100, 2),
            all_stale=round(statistics.mean(r["stale_hit"] for r in rows) * 100, 2),
            stale_in_S_n=len(st),
            stale_in_S_acc=round(statistics.mean(r["acc"] for r in st) * 100, 2) if st else 0.0,
            stale_in_S_stale=round(statistics.mean(r["stale_hit"] for r in st) * 100, 2) if st else 0.0,
            clean_S_n=len(sf),
            clean_S_acc=round(statistics.mean(r["acc"] for r in sf) * 100, 2) if sf else 0.0,
            med_ttft_ms=round(med_ttft, 1),
            speedup_vs_stock=round(stock_med / med_ttft, 2) if stock_med else 1.0,
            mean_old_ms=round(mean_old, 1),
            old_overhead_pct=round((mean_old / stock_old - 1.0) * 100, 1) if stock_old else 0.0,
            mean_repair_tokens=round(statistics.mean(r["repair_tokens"] for r in rows), 1),
            total_splices=sum(r["splices"] for r in rows),
        )
    return out


def main():
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dense", "hybrid"], required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--mem-fraction-static", type=float, default=0.72)
    p.add_argument("--side-device", default="pinned_cpu")
    p.add_argument("--transport-mode", default="meanfield")
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--data", default=str(ROOT.parent / "data/panel_b_fact_override.json"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--modes", default="stock,scr,random10,agentkv")
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    items = prepare_items(args.model_path, args.data, args.limit)
    print(f"Prepared {len(items)} CompactBench items (stale_in_S={sum(x['stale_in_S'] for x in items)})", flush=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    all_res = {}
    for m in list(modes):
        rf = out_dir / f"results_{m}.json"
        if rf.exists():
            all_res[m] = json.loads(rf.read_text())
            modes.remove(m)
            print(f"Resuming: loaded existing {rf.name} ({len(all_res[m])} items)", flush=True)
    # Group server launches: (stock -> disabled), (scr/random10 -> enabled H=0), (agentkv -> enabled H=args.horizon)
    groups = []
    if "stock" in modes:
        groups.append(("stock", False, 0, ["stock"]))
    non_ag = [m for m in modes if m in ("scr", "random10")]
    if non_ag and args.horizon > 0:
        groups.append(("scr_r10", True, 0, non_ag))
        if "agentkv" in modes:
            groups.append(("agentkv", True, args.horizon, ["agentkv"]))
    else:
        en_modes = [m for m in modes if m != "stock"]
        if en_modes:
            groups.append(("agentkv_all", True, args.horizon, en_modes))

    for tag, enabled, horizon, grp_modes in groups:
        proc, logf = start_server(args, enabled, horizon, tag, out_dir)
        try:
            for m in grp_modes:
                res = run_mode(args.port, items, m, out_dir / f"{tag}.jsonl")
                all_res[m] = res
                (out_dir / f"results_{m}.json").write_text(json.dumps(res, indent=2))
        finally:
            stop_server(proc, logf, args.gpus)

    summary = summarize(all_res)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== COMPACTBENCH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
