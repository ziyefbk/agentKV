# SPDX-License-Identifier: Apache-2.0
"""Live SGLang 0.5.17 evaluation on official LongBench (2wikimqa, musique, repobench-p)
under authentic Dynamic Middle-Document Overwrite (Turn 1 == untouched official LongBench)."""
import argparse
import bisect
from collections import Counter
import ctypes
from difflib import SequenceMatcher
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import statistics
import string
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
from agentkv.planner import encode_metadata
from agentkv.selectors import depgraph_1hop, entity_1hop
import run_compactbench as cb

LB_DIR = Path(os.environ.get("AGENTKV_DATA_DIR", "datasets")).joinpath("longbench", "data")


def norm_qa(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred, answers):
    pt = norm_qa(pred).split()
    best = 0.0
    for a in answers:
        gt = norm_qa(a).split()
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        common = sum((Counter(pt) & Counter(gt)).values())
        if common == 0:
            continue
        prec = common / len(pt)
        rec = common / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best * 100.0


def qa_em(pred, answers):
    pn = norm_qa(pred)
    return 100.0 if any(norm_qa(a) == pn or (norm_qa(a) and norm_qa(a) in pn) for a in answers) else 0.0


def first_code_line(text):
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#") and not s.startswith("```"):
            return s
    return text.strip()


def code_sim(pred, answers):
    p = first_code_line(pred)
    best = 0.0
    for a in answers:
        g = first_code_line(a)
        best = max(best, SequenceMatcher(None, p, g).ratio() * 100.0)
    return best


def split_passages(ctx):
    ms = list(re.finditer(r"(?m)^Passage \d+:\n", ctx))
    if len(ms) < 4:
        return []
    parts = []
    for i, m in enumerate(ms):
        a = m.start()
        b = ms[i + 1].start() if i + 1 < len(ms) else len(ctx)
        parts.append(ctx[a:b])
    return parts


def split_py_files(ctx):
    ms = list(re.finditer(r"(?m)^[A-Za-z0-9_./-]+\.py\n", ctx))
    if len(ms) < 4:
        return []
    parts = []
    for i, m in enumerate(ms):
        a = m.start()
        b = ms[i + 1].start() if i + 1 < len(ms) else len(ctx)
        parts.append(ctx[a:b])
    return parts


def extract_code_symbols(old_txt, new_txt):
    syms = []
    for txt in (new_txt, old_txt):
        for m in re.finditer(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{2,})", txt):
            if m.group(1) not in syms:
                syms.append(m.group(1))
    if not syms:
        # fallback to prominent CamelCase/snake_case identifiers
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{4,})\b", new_txt):
            w = m.group(1)
            if w not in ("return", "import", "assert", "isinstance", "Exception") and w not in syms:
                syms.append(w)
            if len(syms) >= 8:
                break
    return syms[:12]


def build_task_items(task, tok, n_items, max_tokens=22000):
    fn = {"2wikimqa": "2wikimqa.jsonl", "musique": "musique.jsonl", "repobench-p": "repobench-p.jsonl"}[task]
    raw = [json.loads(l) for l in (LB_DIR / fn).open()]
    if task == "repobench-p":
        raw = [r for r in raw if r.get("language") == "python"]

    # Collect donor pool of segments from other items for authentic length-changing Turn 0
    segmented = []
    for r in raw:
        segs = split_py_files(r["context"]) if task == "repobench-p" else split_passages(r["context"])
        if len(segs) >= 4:
            segmented.append((r, segs))

    items = []
    for idx, (r, segs) in enumerate(segmented):
        if len(items) >= n_items:
            break
        # Pick an early/middle segment (index 1 .. len//2 - 1) with highest overlap with query/input
        q_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", r["input"].lower()))
        lo, hi = 1, max(2, len(segs) // 2)
        best_m = max(range(lo, hi), key=lambda m: len(q_words & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", segs[m].lower()))))
        donor_segs = segmented[(idx + 7) % len(segmented)][1]
        donor = donor_segs[min(best_m, len(donor_segs) - 1)]
        if task != "repobench-p":
            # Keep the same Passage header label, replace body with donor passage body
            hdr = segs[best_m].splitlines(True)[0]
            donor_body = "".join(donor.splitlines(True)[1:])
            e_old = hdr + donor_body
        else:
            e_old = donor

        p_txt = "".join(segs[:best_m])
        e_new = segs[best_m]
        s_txt = "".join(segs[best_m + 1:])
        if e_old == e_new or len(s_txt) < 1000:
            continue

        if task == "repobench-p":
            q_prompt = (
                "Given the repository cross-file code above, complete ONLY the next single line of Python code for:\n"
                + r["input"][-1800:]
                + "\nOutput ONLY the next line of code without explanation or markdown."
            )
            max_new = 48
        else:
            q_prompt = (
                f"Answer the following multi-hop question concisely using ONLY the passages above. "
                f"Give ONLY the short answer without explanation.\nQuestion: {r['input']}"
            )
            max_new = 32
        q_txt = f"<|im_start|>user\n{q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        # Tokenize cleanly with exact prefix/suffix alignment
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        old_ids = tok.encode(e_old, add_special_tokens=False)
        new_ids = tok.encode(e_new, add_special_tokens=False)
        enc_s = tok(s_txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids = enc_s["input_ids"]
        s_offsets = enc_s["offset_mapping"]
        q_ids = tok.encode(q_txt, add_special_tokens=False)
        if max(len(p_ids) + len(old_ids) + len(s_ids), len(p_ids) + len(new_ids) + len(s_ids) + len(q_ids)) > max_tokens:
            continue
        if len(s_ids) < 512:
            continue

        ss = len(p_ids) + len(new_ids)
        t0 = time.perf_counter()
        if task == "repobench-p":
            syms = extract_code_symbols(e_old, e_new)
            ag_spans = depgraph_1hop(s_txt, s_offsets, syms, ss)
        else:
            ag_spans = entity_1hop(s_txt, s_offsets, e_old, e_new, ss)
        plan_ms = (time.perf_counter() - t0) * 1000.0
        item_id = f"{task}_{len(items):03d}"
        r10_spans = cb.random_spans(len(s_ids), item_id, frac=0.10)
        items.append(dict(
            id=item_id, orig_id=r.get("_id", str(idx)), task=task,
            p=p_ids, old=old_ids, new=new_ids, s=s_ids, q=q_ids,
            answers=r["answers"], max_new=max_new,
            agentkv_spans=ag_spans, random10_spans=r10_spans,
            cpu_planner_ms=plan_ms,
        ))
    return items


def run_mode(port, items, mode, jsonl_path):
    rows = []
    for idx, row in enumerate(items):
        with cb.http(port, "flush_cache", {}):
            pass
        sess = f"lb_{mode}_{row['id']}"
        old_payload = dict(
            input_ids=row["p"] + row["old"] + row["s"],
            extra_key=sess, rid=sess + "_old", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        )
        old_res = cb.request(port, old_payload)
        prefix = row["p"] + row["new"]
        edit_rid = sess + "_edit"
        if mode != "stock":
            spans = [] if mode == "scr" else (row["random10_spans"] if mode == "random10" else row["agentkv_spans"])
            edit_rid = encode_metadata(edit_rid, dict(
                suffix_start=len(prefix), suffix_length=len(row["s"]), repair_token_spans=spans,
            ))
        edit_payload = dict(
            input_ids=prefix + row["s"] + row["q"],
            extra_key=sess, rid=edit_rid, stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=row["max_new"]),
        )
        ed_res = cb.request(port, edit_payload)
        gen = ed_res["generated"]
        if row["task"] == "repobench-p":
            primary = code_sim(gen, row["answers"])
            secondary = 100.0 if any(first_code_line(gen) == first_code_line(a) for a in row["answers"]) else 0.0
        else:
            primary = qa_f1(gen, row["answers"])
            secondary = qa_em(gen, row["answers"])
        sp, tr, _ = cb.parse_metrics(jsonl_path, sess + "_edit")
        rows.append(dict(
            id=row["id"], orig_id=row["orig_id"], task=row["task"],
            primary=round(primary, 2), secondary=round(secondary, 2),
            generated=gen, answers=row["answers"],
            ttft_ms=ed_res["ttft_ms"], e2e_ms=ed_res["e2e_ms"],
            old_turn_ms=old_res["e2e_ms"], prompt_tokens=ed_res["prompt_tokens"],
            shift=len(row["new"]) - len(row["old"]), splices=sp, transports=tr,
            repair_tokens=sum(b - a for a, b in (row["agentkv_spans"] if mode == "agentkv" else (row["random10_spans"] if mode == "random10" else []))),
        ))
        if (idx + 1) % 50 == 0 or idx + 1 == len(items):
            print(f"[{mode}] {idx+1}/{len(items)} mean_primary={statistics.mean(r['primary'] for r in rows):.2f} med_ttft={statistics.median(r['ttft_ms'] for r in rows):.1f}ms", flush=True)
    return rows


def summarize(all_res, tasks):
    out = {}
    for task in tasks:
        out[task] = {}
        stock_rows = [r for r in all_res.get("stock", []) if r["task"] == task]
        stock_med = statistics.median(r["ttft_ms"] for r in stock_rows) if stock_rows else None
        stock_old = statistics.mean(r["old_turn_ms"] for r in stock_rows) if stock_rows else None
        for mode, rows in all_res.items():
            sub = [r for r in rows if r["task"] == task]
            med = statistics.median(r["ttft_ms"] for r in sub)
            old = statistics.mean(r["old_turn_ms"] for r in sub)
            out[task][mode] = dict(
                n=len(sub),
                primary_score=round(statistics.mean(r["primary"] for r in sub), 2),
                secondary_em=round(statistics.mean(r["secondary"] for r in sub), 2),
                med_ttft_ms=round(med, 1),
                speedup_vs_stock=round(stock_med / med, 2) if stock_med else 1.0,
                mean_old_ms=round(old, 1),
                old_overhead_pct=round((old / stock_old - 1.0) * 100, 1) if stock_old else 0.0,
                mean_prompt_tokens=round(statistics.mean(r["prompt_tokens"] for r in sub), 0),
                mean_repair_tokens=round(statistics.mean(r["repair_tokens"] for r in sub), 1),
                total_splices=sum(r["splices"] for r in sub),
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
    p.add_argument("--tasks", default="2wikimqa,musique,repobench-p")
    p.add_argument("--per-task", type=int, default=100)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--modes", default="stock,scr,random10,agentkv")
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    items = []
    for t in tasks:
        sub = build_task_items(t, tok, args.per_task)
        print(f"Prepared {t}: {len(sub)} items (mean_prompt={statistics.mean(len(x['p'])+len(x['new'])+len(x['s'])+len(x['q']) for x in sub):.0f}, mean_ag_spans={statistics.mean(len(x['agentkv_spans']) for x in sub):.2f})", flush=True)
        items.extend(sub)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    all_res = {}
    for m in list(modes):
        rf = out_dir / f"results_{m}.json"
        if rf.exists():
            all_res[m] = json.loads(rf.read_text())
            modes.remove(m)
            print(f"Resuming: loaded existing {rf.name} ({len(all_res[m])} items)", flush=True)
    groups = []
    if "stock" in modes:
        groups.append(("stock", False, 0, ["stock"]))
    non_ag = [m for m in modes if m in ("scr", "random10")]
    if non_ag and args.horizon > 0:
        groups.append(("scr_r10", True, 0, non_ag))
        if "agentkv" in modes:
            groups.append(("agentkv", True, args.horizon, ["agentkv"]))
    else:
        en = [m for m in modes if m != "stock"]
        if en:
            groups.append(("agentkv_all", True, args.horizon, en))

    for tag, enabled, horizon, grp_modes in groups:
        proc, logf = cb.start_server(args, enabled, horizon, tag, out_dir)
        try:
            for m in grp_modes:
                res = run_mode(args.port, items, m, out_dir / f"{tag}.jsonl")
                all_res[m] = res
                (out_dir / f"results_{m}.json").write_text(json.dumps(res, indent=2))
        finally:
            cb.stop_server(proc, logf, args.gpus)

    summary = summarize(all_res, tasks)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== LONGBENCH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
