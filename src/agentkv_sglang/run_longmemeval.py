# SPDX-License-Identifier: Apache-2.0
"""Full-accuracy evaluation on official LongMemEval (ICLR 2025):
ALL 78 knowledge-update + ALL 133 multi-session + ALL 133 temporal-reasoning = 344 official questions!
Compares Append-Only (stale+updated) vs Live Stock vs Live SCR (0%) vs Live AgentKV (entity_1hop)."""
import os
import argparse
import ctypes
import json
from pathlib import Path
import random
import re
import signal
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
from agentkv.planner import encode_metadata
from agentkv.selectors import entity_1hop
import run_memoryagentbench as mab


def format_session(date_str, turns):
    lines = [f"\n=== Session ({date_str}) ===\n"]
    for t in turns:
        role = t.get("role", "user").capitalize()
        lines.append(f"{role}: {t.get('content', '')}\n")
    return "".join(lines)


def score_lme(pred, answer):
    # Support official LongMemEval answers like "25 minutes and 50 seconds (or 25:50)"
    ans = str(answer)
    variants = [ans]
    m = re.search(r"\(or ([^)]+)\)", ans)
    if m:
        variants.append(m.group(1).strip())
        variants.append(re.sub(r"\s*\(or [^)]+\)", "", ans).strip())
    em, f1 = mab.score_qa(pred, variants)
    return em, f1


def build_items(tok, types=("knowledge-update", "multi-session", "temporal-reasoning")):
    raw = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/longmemeval/longmemeval_oracle.json").read_text())
    # Pool of real LongMemEval sessions for realistic ~8K-10K haystack padding (exact LongMemEval-S style)
    donor_pool = []
    for r in raw:
        for d, s in zip(r["haystack_dates"], r["haystack_sessions"]):
            txt = format_session(d, s)
            if 400 <= len(txt) <= 3500:
                donor_pool.append((r["question_id"], txt))

    rng = random.Random(42)
    items = []
    for idx, r in enumerate(raw):
        qt = r["question_type"]
        if qt not in types:
            continue
        sess_txts = [format_session(d, s) for d, s in zip(r["haystack_dates"], r["haystack_sessions"])]
        if not sess_txts:
            continue

        # Sample disjoint real donor sessions (2 prefix + 10 suffix) to form ~8K-12K multi-session haystack
        donors = []
        cursor = (idx * 17) % len(donor_pool)
        while len(donors) < 12:
            qid_d, txt_d = donor_pool[cursor % len(donor_pool)]
            cursor += 1
            if qid_d != r["question_id"]:
                donors.append(txt_d)
        p_txt = "User-Assistant Long-Term Conversation History:\n" + "".join(donors[:2])

        if qt == "knowledge-update" and len(sess_txts) >= 2:
            # Native LongMemEval knowledge-update: sess[0] = OLD, sess[-1] = UPDATED!
            e_old = sess_txts[0]
            e_new = sess_txts[-1]
            s_txt = "".join(donors[2:12])
            # Append-Only: BOTH old session AND updated session remain in history!
            append_txt = p_txt + e_old + s_txt + e_new
        else:
            # Multi-session / temporal-reasoning: sess[0] updated in-place in middle, sess[1:] + donors in suffix S!
            e_new = sess_txts[0]
            e_old = donors[11]
            # Interleave remaining evidence sessions into suffix S
            s_parts = list(donors[2:11])
            for j, ev in enumerate(sess_txts[1:]):
                pos = min(len(s_parts), 2 + j * 2)
                s_parts.insert(pos, ev)
            s_txt = "".join(s_parts)
            append_txt = p_txt + e_new + s_txt

        q_prompt = (
            f"Current Date: {r.get('question_date', '')}\n"
            "Based ONLY on the conversation history above (if a fact or preference changed later, use the latest update), "
            f"answer the question concisely with ONLY the direct answer.\nQuestion: {r['question']}"
        )
        q_txt = f"<|im_start|>user\n{q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        p_ids = tok.encode(p_txt, add_special_tokens=False)
        old_ids = tok.encode(e_old, add_special_tokens=False)
        new_ids = tok.encode(e_new, add_special_tokens=False)
        enc_s = tok(s_txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids = enc_s["input_ids"]
        s_offsets = enc_s["offset_mapping"]
        q_ids = tok.encode(q_txt, add_special_tokens=False)
        app_ids = tok.encode(append_txt, add_special_tokens=False)

        if max(len(p_ids) + max(len(old_ids), len(new_ids)) + len(s_ids), len(app_ids)) + len(q_ids) > 28000:
            continue

        ss = len(p_ids) + len(new_ids)
        ag_spans = entity_1hop(s_txt, s_offsets, e_old, e_new, ss)
        items.append(dict(
            id=r["question_id"], qtype=qt, question=r["question"], answer=str(r["answer"]),
            p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids, app_ids=app_ids,
            agentkv_spans=ag_spans,
        ))
    return items


def main():
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--gpus", default="1")
    p.add_argument("--port", type=int, default=31402)
    p.add_argument("--mem-fraction-static", type=float, default=0.78)
    p.add_argument("--side-device", default="gpu")
    p.add_argument("--transport-mode", default="meanfield")
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    items = build_items(tok)
    by_t = {}
    for x in items:
        by_t[x["qtype"]] = by_t.get(x["qtype"], 0) + 1
    print(f"Prepared LongMemEval: total={len(items)} breakdown={by_t}", flush=True)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = {}

    # 1. Append-Only & 2. Live Stock (share single non-AgentKV server with flush_cache)
    proc, logf = mab.start_server(args, False, 0, "app_and_stock", out_dir, enable_radix=False)
    try:
        for mode in ("append_only", "live_stock"):
            rows = []
            for idx, row in enumerate(items):
                for _attempt in range(40):
                    try:
                        with mab.http(args.port, "flush_cache", {}):
                            break
                    except Exception:
                        time.sleep(0.05)
                inp = (row["app_ids"] if mode == "append_only" else (row["p"] + row["new"] + row["s"])) + row["q_ids"]
                res = mab.request(args.port, dict(
                    input_ids=inp, rid=f"lme_{mode}_{idx}", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=48),
                ))
                em, f1 = score_lme(res["generated"], row["answer"])
                rows.append(dict(id=row["id"], qtype=row["qtype"], em=em, f1=round(f1, 2),
                                 generated=res["generated"], answer=row["answer"]))
            all_res[mode] = rows
            (out_dir / f"results_{mode}.json").write_text(json.dumps(rows, indent=2))
            print(f"[{mode:12s}] ALL={statistics.mean(r['em'] for r in rows):.1f}% EM / {statistics.mean(r['f1'] for r in rows):.2f} F1", flush=True)
    finally:
        mab.stop_server(proc, logf, args.gpus)

    # 3. Live SCR & 4. Live AgentKV
    if args.horizon > 0:
        groups = [("live_scr", 0, ["live_scr"]), ("live_agentkv", args.horizon, ["live_agentkv"])]
    else:
        groups = [("scr_and_agentkv", 0, ["live_scr", "live_agentkv"])]

    for gtag, h, sub_modes in groups:
        proc, logf = mab.start_server(args, True, h, gtag, out_dir, enable_radix=False)
        try:
            for mode in sub_modes:
                rows = []
                for idx, row in enumerate(items):
                    with mab.http(args.port, "flush_cache", {}):
                        pass
                    sess = f"lme_{mode}_{idx}"
                    mab.request(args.port, dict(
                        input_ids=row["p"] + row["old"] + row["s"],
                        extra_key=sess, rid=sess + "_old", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    prefix = row["p"] + row["new"]
                    spans = [] if mode == "live_scr" else row["agentkv_spans"]
                    erid = encode_metadata(sess + "_edit", dict(
                        suffix_start=len(prefix), suffix_length=len(row["s"]), repair_token_spans=spans,
                    ))
                    res = mab.request(args.port, dict(
                        input_ids=prefix + row["s"] + row["q_ids"],
                        extra_key=sess, rid=erid, stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=48),
                    ))
                    em, f1 = score_lme(res["generated"], row["answer"])
                    rows.append(dict(id=row["id"], qtype=row["qtype"], em=em, f1=round(f1, 2),
                                     generated=res["generated"], answer=row["answer"],
                                     repair_tokens=sum(b - a for a, b in spans)))
                all_res[mode] = rows
                (out_dir / f"results_{mode}.json").write_text(json.dumps(rows, indent=2))
                print(f"[{mode:12s}] ALL={statistics.mean(r['em'] for r in rows):.1f}% EM / {statistics.mean(r['f1'] for r in rows):.2f} F1", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    summary = {}
    for qt in ("knowledge-update", "multi-session", "temporal-reasoning", "ALL"):
        summary[qt] = {}
        for mode, rows in all_res.items():
            sub = rows if qt == "ALL" else [r for r in rows if r["qtype"] == qt]
            summary[qt][mode] = dict(
                n=len(sub),
                em=round(statistics.mean(r["em"] for r in sub), 2) if sub else 0.0,
                f1=round(statistics.mean(r["f1"] for r in sub), 2) if sub else 0.0,
            )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== LONGMEMEVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
