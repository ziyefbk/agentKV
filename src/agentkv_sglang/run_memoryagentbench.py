# SPDX-License-Identifier: Apache-2.0
"""Full-accuracy evaluation on official MemoryAgentBench Conflict_Resolution (ICLR 2026)
across factconsolidation_{mh,sh}_{6k,32k} (400 official questions):
Compare Append-Only (raw) vs Live Stock vs Live SCR (0%) vs Live AgentKV (entity_1hop)."""
import argparse
from collections import Counter, defaultdict
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import statistics
import string
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
from agentkv.planner import encode_metadata
from agentkv.selectors import entity_1hop

_DEFAULT_PY = "/data/caotianci/venv-sglang/bin/python"
PYTHON = os.getenv("AGENTKV_PYTHON", _DEFAULT_PY if Path(_DEFAULT_PY).exists() else sys.executable)
DATA_DIR = Path(os.getenv("AGENTKV_DATA_DIR", "/data/caotianci/agentkv/data"))


def norm_ans(s):
    s = str(s).lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def score_qa(pred, answers):
    pn = norm_ans(pred)
    pt = pn.split()
    em = 0.0
    f1 = 0.0
    for a in answers:
        an = norm_ans(a)
        if an and (an == pn or an in pn):
            em = 100.0
        gt = an.split()
        if pt and gt:
            common = sum((Counter(pt) & Counter(gt)).values())
            if common:
                pr = common / len(pt)
                rc = common / len(gt)
                f1 = max(f1, 200.0 * pr * rc / (pr + rc))
        elif pt == gt:
            f1 = 100.0
    return em, f1


def gpu_mem(gpu):
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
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
    assert last is not None
    return dict(
        generated=last.get("text", ""),
        e2e_ms=1000.0 * (time.perf_counter() - start),
        prompt_tokens=len(data["input_ids"]),
    )


def _detect_model_kind(model_path):
    cfg = Path(model_path) / "config.json"
    txt = cfg.read_text().lower() if cfg.exists() else ""
    if "linear_attention" in txt or "qwen3_5" in txt or "qwen3_next" in txt or "qwen3_6" in txt:
        return "hybrid"
    return "dense"


def start_server(args, enabled, horizon, tag, out_dir, enable_radix=False):
    assert all(m <= 16 for m in gpu_mem(args.gpus)), f"GPU {args.gpus} not free: {gpu_mem(args.gpus)}"
    model_kind = _detect_model_kind(args.model_path)
    tp_size = str(len([g for g in str(args.gpus).split(",") if g.strip()]))
    storage_dir = Path(out_dir) / f"storage_{tag}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(args.gpus),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{ROOT}/agentkv/_site:{ROOT}:{ROOT}/vendor",
        AGENTKV_ENABLED="1" if enabled else "0",
        AGENTKV_MODEL=model_kind,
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
        "--tp-size", tp_size,
        "--dtype", "bfloat16",
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--max-running-requests", "8",
        "--context-length", "32768",
        "--chunked-prefill-size", "1024",
        "--attention-backend", "flashinfer",
        "--disable-cuda-graph",
        "--disable-overlap-schedule",
        "--file-storage-path", str(storage_dir),
    ]
    if model_kind == "hybrid":
        cmd.extend(["--mm-feature-transport", "cpu"])
    if not enable_radix:
        cmd.append("--disable-radix-cache")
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
        raise TimeoutError(f"Server {tag} timeout")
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
    assert all(m == 0 for m in gpu_mem(gpus)), f"GPU {gpus} did not clear"


def split_fact_key(body):
    for pat in [
        r"^(.+?\bis married to)\s+(.+)\.$",
        r"^(.+?\bwas born in the city of)\s+(.+)\.$",
        r"^(.+?\bdied in the city of)\s+(.+)\.$",
        r"^(.+?\bworked in the city of)\s+(.+)\.$",
        r"^(.+?\bplays the position of)\s+(.+)\.$",
        r"^(.+?\bis located in the continent of)\s+(.+)\.$",
        r"^(.+?\bis located in the city of)\s+(.+)\.$",
        r"^(.+?\bis associated with the sport of)\s+(.+)\.$",
        r"^(.+?\bwas created in the country of)\s+(.+)\.$",
        r"^(.+?\bwas written in the language of)\s+(.+)\.$",
        r"^(.+?\bis a citizen of)\s+(.+)\.$",
        r"^(.+?\bis)\s+(.+)\.$",
    ]:
        m = re.match(pat, body)
        if m:
            return m.group(1), m.group(2)
    parts = body.rsplit(" ", 2)
    return parts[0], " ".join(parts[1:])


def build_split_items(row, tok, max_ctx_tokens=28000):
    src = row["metadata"]["source"]
    raw_ctx = row["context"]
    raw_lines = [re.sub(r"^\d+\.\s+", "", l.strip()) for l in raw_ctx.splitlines() if re.match(r"^\d+\.\s", l.strip())]

    order = []
    history = defaultdict(list)
    for body in raw_lines:
        k, _ = split_fact_key(body)
        if k not in history:
            order.append(k)
        history[k].append(body)

    latest_lines = [f"{i}. {history[k][-1]}\n" for i, k in enumerate(order)]
    old_lines = [f"{i}. {history[k][0]}\n" for i, k in enumerate(order)]
    updated_slots = [i for i, k in enumerate(order) if len(history[k]) > 1]

    raw_ids = tok.encode(raw_ctx, add_special_tokens=False)
    if len(raw_ids) > max_ctx_tokens:
        raw_ids = raw_ids[-max_ctx_tokens:]

    header = "Here is a list of facts:\n"
    stop_w = {
        "which", "where", "located", "country", "citizenship", "spouse", "author",
        "associated", "sport", "capital", "language", "official", "documents",
        "written", "origin", "birthplace", "university", "educated", "chairperson",
        "current", "government",
    }
    items = []
    for qi, (q, ans) in enumerate(zip(row["questions"], row["answers"])):
        ans_list = ans if isinstance(ans, list) else [str(ans)]
        q_lower = q.lower()
        q_ents = [e.lower() for e in re.findall(r"[A-Z][A-Za-z0-9'\-]+(?:\s+[A-Z][A-Za-z0-9'\-]+)*", q[1:]) if len(e) > 2]
        matched_upd = [
            i for i in updated_slots
            if any(e in order[i].lower() for e in q_ents) or (order[i].lower() in q_lower)
        ]
        if not matched_upd:
            q_words = [w.lower() for w in re.findall(r"[A-Za-z]{5,}", q) if w.lower() not in stop_w]
            matched_upd = [i for i in updated_slots if any(w in order[i].lower() for w in q_words)]

        edit_idx = matched_upd[0] if matched_upd else (updated_slots[qi % len(updated_slots)] if updated_slots else 0)
        p_txt = header + "".join(latest_lines[:edit_idx])
        e_old = old_lines[edit_idx]
        e_new = latest_lines[edit_idx]
        s_txt = "".join(latest_lines[edit_idx + 1:])

        q_prompt = (
            "Based ONLY on the most up-to-date facts listed above (if a fact is updated later, use the latest version), "
            f"answer the following question with ONLY the short exact entity name, without explanation.\nQuestion: {q}"
        )
        q_txt = f"<|im_start|>user\n{q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = tok.encode(q_txt, add_special_tokens=False)

        p_ids = tok.encode(p_txt, add_special_tokens=False)
        old_ids = tok.encode(e_old, add_special_tokens=False)
        new_ids = tok.encode(e_new, add_special_tokens=False)
        enc_s = tok(s_txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids = enc_s["input_ids"]
        s_offsets = enc_s["offset_mapping"]
        if len(p_ids) + max(len(old_ids), len(new_ids)) + len(s_ids) + len(q_ids) > 30000:
            keep_s = 30000 - len(p_ids) - max(len(old_ids), len(new_ids)) - len(q_ids)
            s_ids = s_ids[:keep_s]
            s_offsets = s_offsets[:keep_s]
            s_txt = tok.decode(s_ids)

        ss = len(p_ids) + len(new_ids)
        ag_spans = entity_1hop(s_txt, s_offsets, e_old, e_new, ss) if len(s_ids) > 0 else []
        items.append(dict(
            id=f"{src}_{qi:03d}", split=src, q=q, answers=ans_list,
            edit_idx=edit_idx, total_slots=len(order), has_q_match=bool(matched_upd),
            p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
            agentkv_spans=ag_spans,
        ))
    return raw_ids, items


def main():
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--gpus", default="1")
    p.add_argument("--port", type=int, default=31401)
    p.add_argument("--mem-fraction-static", type=float, default=0.80)
    p.add_argument("--side-device", default="gpu")
    p.add_argument("--transport-mode", default="meanfield")
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--rows", default="0,4,1,5")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    table = pq.read_table(str(DATA_DIR / "memoryagentbench/Conflict_Resolution.parquet")).to_pylist()
    row_idxs = [int(x) for x in args.rows.split(",")]
    splits = []
    for ri in row_idxs:
        raw_ids, items = build_split_items(table[ri], tok)
        src = table[ri]["metadata"]["source"]
        ltok = len(items[0]["p"]) + len(items[0]["new"]) + len(items[0]["s"])
        qmat = sum(x["has_q_match"] for x in items)
        msp = statistics.mean(len(x["agentkv_spans"]) for x in items)
        print(f"Prepared {src}: n={len(items)}, raw_tok={len(raw_ids)}, live_tok~{ltok}, q_matched={qmat}/{len(items)}, mean_spans={msp:.2f}", flush=True)
        splits.append((src, raw_ids, items))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = {}

    # 1. Append-Only (RadixAttention enabled)
    proc, logf = start_server(args, False, 0, "append_only", out_dir, enable_radix=True)
    try:
        app_rows = []
        for src, raw_ids, items in splits:
            with http(args.port, "flush_cache", {}):
                pass
            for row in items:
                rid = "app_" + row["id"]
                res = request(args.port, dict(
                    input_ids=raw_ids + row["q_ids"],
                    rid=rid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))
                em, f1 = score_qa(res["generated"], row["answers"])
                app_rows.append(dict(id=row["id"], split=src, em=em, f1=round(f1, 2), generated=res["generated"], answers=row["answers"]))
            sub = [r for r in app_rows if r["split"] == src]
            print(f"[append_only] {src}: EM={statistics.mean(r['em'] for r in sub):.1f}% F1={statistics.mean(r['f1'] for r in sub):.2f}", flush=True)
        all_res["append_only"] = app_rows
        (out_dir / "results_append_only.json").write_text(json.dumps(app_rows, indent=2))
    finally:
        stop_server(proc, logf, args.gpus)

    # 2. Live Stock (In-place consolidated memory, 100% exact full prefill; RadixAttention shares consolidated memory across Qs)
    proc, logf = start_server(args, False, 0, "live_stock", out_dir, enable_radix=True)
    try:
        st_rows = []
        for src, _, items in splits:
            with http(args.port, "flush_cache", {}):
                pass
            for row in items:
                rid = "st_" + row["id"]
                res = request(args.port, dict(
                    input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"],
                    rid=rid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))
                em, f1 = score_qa(res["generated"], row["answers"])
                st_rows.append(dict(id=row["id"], split=src, em=em, f1=round(f1, 2), generated=res["generated"], answers=row["answers"]))
            sub = [r for r in st_rows if r["split"] == src]
            print(f"[live_stock]  {src}: EM={statistics.mean(r['em'] for r in sub):.1f}% F1={statistics.mean(r['f1'] for r in sub):.2f}", flush=True)
        all_res["live_stock"] = st_rows
        (out_dir / "results_live_stock.json").write_text(json.dumps(st_rows, indent=2))
    finally:
        stop_server(proc, logf, args.gpus)

    # 3. Live SCR & 4. Live AgentKV
    if args.horizon > 0:
        mode_groups = [("live_scr", 0, ["live_scr"]), ("live_agentkv", args.horizon, ["live_agentkv"])]
    else:
        mode_groups = [("scr_and_agentkv", 0, ["live_scr", "live_agentkv"])]

    for gtag, h, sub_modes in mode_groups:
        proc, logf = start_server(args, True, h, gtag, out_dir, enable_radix=False)
        try:
            for mode in sub_modes:
                m_rows = []
                for src, _, items in splits:
                    for row in items:
                        with http(args.port, "flush_cache", {}):
                            pass
                        sess = f"mab_{mode}_" + row["id"]
                        request(args.port, dict(
                            input_ids=row["p"] + row["old"] + row["s"],
                            extra_key=sess, rid=sess + "_old", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                        ))
                        prefix = row["p"] + row["new"]
                        spans = [] if mode == "live_scr" else row["agentkv_spans"]
                        erid = encode_metadata(sess + "_edit", dict(
                            suffix_start=len(prefix), suffix_length=len(row["s"]), repair_token_spans=spans,
                        ))
                        res = request(args.port, dict(
                            input_ids=prefix + row["s"] + row["q_ids"],
                            extra_key=sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=32),
                        ))
                        em, f1 = score_qa(res["generated"], row["answers"])
                        m_rows.append(dict(
                            id=row["id"], split=src, em=em, f1=round(f1, 2),
                            generated=res["generated"], answers=row["answers"],
                            repair_tokens=sum(b - a for a, b in spans),
                        ))
                    sub = [r for r in m_rows if r["split"] == src]
                    print(f"[{mode:12s}] {src}: EM={statistics.mean(r['em'] for r in sub):.1f}% F1={statistics.mean(r['f1'] for r in sub):.2f}", flush=True)
                all_res[mode] = m_rows
                (out_dir / f"results_{mode}.json").write_text(json.dumps(m_rows, indent=2))
        finally:
            stop_server(proc, logf, args.gpus)

    summary = {}
    for src, _, _ in splits:
        summary[src] = {}
        for mode, rows in all_res.items():
            sub = [r for r in rows if r["split"] == src]
            summary[src][mode] = dict(
                n=len(sub),
                em=round(statistics.mean(r["em"] for r in sub), 2),
                f1=round(statistics.mean(r["f1"] for r in sub), 2),
            )
    summary["ALL_400"] = {
        mode: dict(
            n=len(rows),
            em=round(statistics.mean(r["em"] for r in rows), 2),
            f1=round(statistics.mean(r["f1"] for r in rows), 2),
        )
        for mode, rows in all_res.items()
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MEMORYAGENTBENCH CONFLICT_RESOLUTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
