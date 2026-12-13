# SPDX-License-Identifier: Apache-2.0
"""Full-accuracy evaluation on official CrossCodeEval Python (500 cross-file items):
Turn 1 == untouched official CrossCodeEval Python prompt; Stock vs SCR (0%) vs AgentKV (depgraph_1hop)."""
import os
import argparse
import ast
import ctypes
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import signal
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
from agentkv.planner import encode_metadata
from agentkv.selectors import depgraph_1hop
import run_memoryagentbench as mab


def first_code_line(text):
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#") and not s.startswith("```"):
            return s
    return text.strip()


def score_code(pred, gt):
    p = first_code_line(pred)
    g = first_code_line(gt)
    em = 100.0 if p == g else 0.0
    es = SequenceMatcher(None, p, g).ratio() * 100.0
    return em, es


def parse_cf_list(val):
    if isinstance(val, dict):
        return val.get("list", [])
    if isinstance(val, str) and val.strip():
        try:
            d = ast.literal_eval(val)
            if isinstance(d, dict):
                return d.get("list", [])
        except Exception:
            pass
    return []


def extract_syms(old_txt, new_txt):
    syms = []
    for txt in (new_txt, old_txt):
        for m in re.finditer(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{2,})", txt):
            if m.group(1) not in syms:
                syms.append(m.group(1))
    if not syms:
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{4,})\b", new_txt):
            w = m.group(1)
            if w not in ("return", "import", "assert", "isinstance", "Exception", "self") and w not in syms:
                syms.append(w)
            if len(syms) >= 8:
                break
    return syms[:10]


def build_items(tok, limit=500):
    import pyarrow.parquet as pq
    raw = pq.read_table(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/crosscodeeval/python.parquet").to_pylist()
    parsed = []
    for r in raw:
        chunks = parse_cf_list(r.get("crossfile_context_retrieval"))
        if len(chunks) >= 3 and r.get("prompt") and r.get("groundtruth"):
            parsed.append((r, chunks))

    items = []
    for idx, (r, chunks) in enumerate(parsed):
        if len(items) >= limit:
            break
        # Format cross-file snippets + current file prefix
        segs = [f"# File: {c.get('filename', 'unknown.py')}\n{c.get('retrieved_chunk', '')}\n\n" for c in chunks]
        # Replace chunk 1 (middle cross-file dependency) in Turn 0 with a real donor chunk from another item
        donor_chunks = parsed[(idx + 11) % len(parsed)][1]
        d0 = donor_chunks[0]
        e_old = f"# File: {d0.get('filename', 'donor.py')}\n{d0.get('retrieved_chunk', '')}\n\n"
        e_new = segs[1]
        if e_old == e_new:
            continue
        p_txt = "# Cross-file repository context:\n" + segs[0]
        s_txt = "".join(segs[2:]) + "# Current file:\n" + r["prompt"]
        q_prompt = (
            "Given the cross-file repository context and current Python file above, "
            "complete ONLY the exact next line of Python code without explanation or markdown."
        )
        q_txt = f"<|im_start|>user\n{q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        p_ids = tok.encode(p_txt, add_special_tokens=False)
        old_ids = tok.encode(e_old, add_special_tokens=False)
        new_ids = tok.encode(e_new, add_special_tokens=False)
        enc_s = tok(s_txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids = enc_s["input_ids"]
        s_offsets = enc_s["offset_mapping"]
        q_ids = tok.encode(q_txt, add_special_tokens=False)
        if len(s_ids) < 256 or len(p_ids) + max(len(old_ids), len(new_ids)) + len(s_ids) + len(q_ids) > 24000:
            continue

        ss = len(p_ids) + len(new_ids)
        syms = extract_syms(e_old, e_new)
        ag_spans = depgraph_1hop(s_txt, s_offsets, syms, ss)
        items.append(dict(
            id=f"cce_{len(items):04d}", p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
            gt=r["groundtruth"], agentkv_spans=ag_spans,
        ))
    return items


def main():
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--gpus", default="1")
    p.add_argument("--port", type=int, default=31403)
    p.add_argument("--mem-fraction-static", type=float, default=0.78)
    p.add_argument("--side-device", default="gpu")
    p.add_argument("--transport-mode", default="meanfield")
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    items = build_items(tok, args.limit)
    print(f"Prepared CrossCodeEval Python: n={len(items)}, mean_tok={statistics.mean(len(x['p'])+len(x['new'])+len(x['s'])+len(x['q_ids']) for x in items):.0f}", flush=True)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = {}

    # 1. Stock
    proc, logf = mab.start_server(args, False, 0, "stock", out_dir, enable_radix=False)
    try:
        rows = []
        for idx, row in enumerate(items):
            with mab.http(args.port, "flush_cache", {}):
                pass
            res = mab.request(args.port, dict(
                input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"],
                rid=f"cce_st_{idx}", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=48),
            ))
            em, es = score_code(res["generated"], row["gt"])
            rows.append(dict(id=row["id"], em=em, es=round(es, 2), generated=res["generated"], gt=row["gt"]))
        all_res["stock"] = rows
        (out_dir / "results_stock.json").write_text(json.dumps(rows, indent=2))
        print(f"[stock]   n={len(rows)} EM={statistics.mean(r['em'] for r in rows):.2f}% ES={statistics.mean(r['es'] for r in rows):.2f}", flush=True)
    finally:
        mab.stop_server(proc, logf, args.gpus)

    # 2. SCR & 3. AgentKV
    if args.horizon > 0:
        groups = [("scr", 0, ["scr"]), ("agentkv", args.horizon, ["agentkv"])]
    else:
        groups = [("scr_and_agentkv", 0, ["scr", "agentkv"])]

    for gtag, h, sub_modes in groups:
        proc, logf = mab.start_server(args, True, h, gtag, out_dir, enable_radix=False)
        try:
            for mode in sub_modes:
                rows = []
                for idx, row in enumerate(items):
                    with mab.http(args.port, "flush_cache", {}):
                        pass
                    sess = f"cce_{mode}_{idx}"
                    mab.request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"],
                        extra_key=sess, rid=sess + "_old", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    prefix = row["p"] + row["new"]
                    spans = [] if mode == "scr" else row["agentkv_spans"]
                    erid = encode_metadata(sess + "_edit", dict(
                        suffix_start=len(prefix), suffix_length=len(row["s"]), repair_token_spans=spans,
                    ))
                    res = mab.request(args.port, dict(
                        input_ids=prefix + row["s"] + row["q_ids"],
                        extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=48),
                    ))
                    em, es = score_code(res["generated"], row["gt"])
                    rows.append(dict(id=row["id"], em=em, es=round(es, 2), generated=res["generated"], gt=row["gt"],
                                     repair_tokens=sum(b - a for a, b in spans)))
                all_res[mode] = rows
                (out_dir / f"results_{mode}.json").write_text(json.dumps(rows, indent=2))
                print(f"[{mode:7s}] n={len(rows)} EM={statistics.mean(r['em'] for r in rows):.2f}% ES={statistics.mean(r['es'] for r in rows):.2f}", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    summary = {
        mode: dict(n=len(rows), em=round(statistics.mean(r["em"] for r in rows), 2),
                   es=round(statistics.mean(r["es"] for r in rows), 2))
        for mode, rows in all_res.items()
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== CROSSCODEEVAL PYTHON SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
