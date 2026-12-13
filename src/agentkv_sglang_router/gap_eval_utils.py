# SPDX-License-Identifier: Apache-2.0
"""Model-family-universal dataset builders (Qwen3 / Qwen3.5 / Qwen3.6 + Meta Llama-3.1)
for:
  1. Core tasks: m1m2 (40), cb_stale (41), lme_ms (133)
  2. Official LoCoMo (locomo10.json, ACL 2024): 120 multi-session mutable-middle QA items + exact GT evidence-block audit
  3. Official LongBench: 2wikimqa (100), musique (100), repobench-p (100)
"""
import os
import json, re, sys
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
if str(ORIG_ROOT) not in sys.path:
    sys.path.insert(0, str(ORIG_ROOT))

import run_compactbench as cb
import run_longmemeval as lme
import run_longbench as lb
import run_memoryagentbench as mab


def is_llama_family(tok) -> bool:
    vocab = tok.get_vocab()
    return "<|start_header_id|>" in vocab and "<|im_start|>" not in vocab


def sanitize_body_for_model(txt: str, llama: bool) -> str:
    if not llama:
        return txt
    txt = txt.replace("<|im_start|>tool\n", "[Tool]\n").replace("<|im_start|>user\n", "[User]\n")
    txt = txt.replace("<|im_start|>assistant\n", "[Assistant]\n").replace("<|im_start|>system\n", "[System]\n")
    txt = txt.replace("<|im_start|>", "").replace("<|im_end|>", "")
    return txt


def encode_pesq(tok, p_txt: str, old_txt: str, new_txt: str, s_txt: str, q_prompt: str):
    llama = is_llama_family(tok)
    p_clean = sanitize_body_for_model(p_txt, llama)
    old_clean = sanitize_body_for_model(old_txt, llama)
    new_clean = sanitize_body_for_model(new_txt, llama)
    s_clean = sanitize_body_for_model(s_txt, llama)
    if llama:
        p_framed = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are a careful assistant. Read the context accurately and follow instructions strictly.\n\n"
            + p_clean
        )
        q_framed = (
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            + q_prompt
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    else:
        p_framed = p_clean
        q_framed = f"<|im_start|>user\n{q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    p_ids = tok.encode(p_framed, add_special_tokens=False)
    old_ids = tok.encode(old_clean, add_special_tokens=False)
    new_ids = tok.encode(new_clean, add_special_tokens=False)
    s_ids = tok.encode(s_clean, add_special_tokens=False)
    q_ids = tok.encode(q_framed, add_special_tokens=False)
    return p_ids, old_ids, new_ids, s_ids, q_ids, s_clean


def load_core_tasks_universal(tok):
    tasks = {}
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
            if options:
                q_prompt = f"{q}\nOptions:\n" + "\n".join(f"- {o}" for o in options) + "\nAnswer with ONLY the exact option text."
            else:
                q_prompt = f"{q}\nAnswer concisely with ONLY the exact value or code."
            p_ids, old_ids, new_ids, s_ids, q_ids, _ = encode_pesq(tok, p_txt, old_txt, new_txt, s_txt, q_prompt)
            items.append(dict(
                id=item["id"], panel=item.get("panel", tname),
                p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
                answers=answers, stale=stale, options=options, kind="cb",
            ))
        tasks[tname] = items

    raw_lme = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/longmemeval/longmemeval_oracle.json").read_text())
    donor_pool = []
    for r in raw_lme:
        for d, s in zip(r["haystack_dates"], r["haystack_sessions"]):
            txt = lme.format_session(d, s)
            if 400 <= len(txt) <= 3500:
                donor_pool.append((r["question_id"], txt))
    lme_items = []
    for idx, r in enumerate(raw_lme):
        if r["question_type"] != "multi-session":
            continue
        sess_txts = [lme.format_session(d, s) for d, s in zip(r["haystack_dates"], r["haystack_sessions"])]
        if not sess_txts:
            continue
        donors = []
        cursor = (idx * 17) % len(donor_pool)
        while len(donors) < 12:
            qid_d, txt_d = donor_pool[cursor % len(donor_pool)]
            cursor += 1
            if qid_d != r["question_id"]:
                donors.append(txt_d)
        p_txt = "User-Assistant Long-Term Conversation History:\n" + "".join(donors[:2])
        e_new = sess_txts[0]
        e_old = donors[11]
        s_parts = list(donors[2:11])
        for j, ev in enumerate(sess_txts[1:]):
            pos = min(len(s_parts), 2 + j * 2)
            s_parts.insert(pos, ev)
        s_txt = "".join(s_parts)
        q_prompt = (
            f"Current Date: {r.get('question_date', '')}\n"
            "Based ONLY on the conversation history above (if a fact or preference changed later, use the latest update), "
            f"answer the question concisely with ONLY the direct answer.\nQuestion: {r['question']}"
        )
        p_ids, old_ids, new_ids, s_ids, q_ids, _ = encode_pesq(tok, p_txt, e_old, e_new, s_txt, q_prompt)
        if len(p_ids) + max(len(old_ids), len(new_ids)) + len(s_ids) + len(q_ids) > 28000:
            continue
        lme_items.append(dict(
            id=r["question_id"], panel="lme_ms", qtype="multi-session",
            p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
            answer=str(r["answer"]), kind="lme",
        ))
    tasks["lme_ms"] = lme_items
    return tasks


def _format_locomo_session(conv: dict, sess_summaries: dict, snum: int) -> tuple[str, dict]:
    dt = conv.get(f"session_{snum}_date_time", f"Session {snum}")
    turns = conv.get(f"session_{snum}", [])
    summ = sess_summaries.get(f"session_{snum}_summary", "")
    parts = [f"\n=== Session {snum} ({dt}) ===\n"]
    if summ:
        parts.append(f"[Consolidated Session {snum} Memory Summary]: {summ.strip()}\n")
    dia_spans = {}
    cur_len = sum(len(x) for x in parts)
    for t in turns:
        did = str(t.get("dia_id", ""))
        spk = t.get("speaker", "Speaker")
        txt = t.get("text", "")
        line = f"[{did}] {spk}: {txt}\n"
        dia_spans[did] = (cur_len, cur_len + len(line))
        parts.append(line)
        cur_len += len(line)
    return "".join(parts), dia_spans


def load_locomo_items(tok, per_conv: int = 12, max_tokens: int = 25000, block_size: int = 256):
    raw = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/locomo/locomo10.json").read_text())
    conv_sessions = []
    for ci, entry in enumerate(raw):
        conv = entry["conversation"]
        ssum = entry.get("session_summary", {}) or {}
        snums = sorted(int(k.split("_")[1]) for k in conv if re.fullmatch(r"session_\d+", k) and isinstance(conv[k], list))
        smap = {}
        for sn in snums:
            smap[sn] = _format_locomo_session(conv, ssum, sn)
        conv_sessions.append((ci, entry.get("sample_id", f"conv_{ci}"), snums, smap, entry["qa"]))

    items = []
    for ci, sample_id, snums, smap, qas in conv_sessions:
        donor_conv = conv_sessions[(ci + 5) % len(conv_sessions)]
        donor_txts = [donor_conv[3][sn][0] for sn in donor_conv[2]]

        cands = []
        for qi, q in enumerate(qas):
            cat = int(q.get("category", 0))
            if cat == 5 or "answer" not in q or not str(q["answer"]).strip():
                continue
            evs = [str(e).strip() for e in q.get("evidence", [])]
            ev_sids = sorted({int(m.group(1)) for e in evs for m in [re.match(r"D(\d+):", e)] if m and int(m.group(1)) in smap})
            if len(ev_sids) < 2:
                continue
            gap = ev_sids[-1] - ev_sids[0]
            prio = (0 if cat in (1, 2) else 1, 0 if gap >= 2 else 1, -gap, qi)
            cands.append((prio, qi, q, evs, ev_sids))

        cands.sort(key=lambda x: x[0])
        picked = 0
        for _, qi, q, evs, ev_sids in cands:
            if picked >= per_conv:
                break
            s_edit = ev_sids[0]
            idx_edit = snums.index(s_edit)
            p_hdr = f"Long-Term Multi-Session Dialogue & Consolidated Memory ({sample_id}):\n"
            if idx_edit == 0:
                p_txt = p_hdr + donor_txts[0]
            else:
                p_txt = p_hdr + "".join(smap[sn][0] for sn in snums[:idx_edit])
            e_new = smap[s_edit][0]
            e_old = donor_txts[(qi + 1) % len(donor_txts)]

            s_parts = []
            gt_char_spans = []
            cur_s_char = 0
            for sn in snums[idx_edit + 1:]:
                stxt, dspans = smap[sn]
                for ev_id in evs:
                    if ev_id in dspans:
                        a, b = dspans[ev_id]
                        gt_char_spans.append((cur_s_char + a, cur_s_char + b))
                s_parts.append(stxt)
                cur_s_char += len(stxt)
            s_txt = "".join(s_parts)
            if len(s_txt) < 1500:
                continue

            q_prompt = (
                "Based ONLY on the multi-session conversation and memory summaries above, "
                "answer the following question concisely with ONLY the short, direct answer (no explanation).\n"
                f"Question: {q['question']}"
            )
            llama = is_llama_family(tok)
            p_ids, old_ids, new_ids, s_ids, q_ids, s_clean = encode_pesq(tok, p_txt, e_old, e_new, s_txt, q_prompt)

            if len(p_ids) + max(len(old_ids), len(new_ids)) + len(s_ids) + len(q_ids) > max_tokens:
                last_ev_idx = snums.index(ev_sids[-1])
                s_parts_trim, gt_char_spans, cur_s_char = [], [], 0
                for sn in snums[idx_edit + 1 : min(len(snums), last_ev_idx + 3)]:
                    stxt, dspans = smap[sn]
                    for ev_id in evs:
                        if ev_id in dspans:
                            a, b = dspans[ev_id]
                            gt_char_spans.append((cur_s_char + a, cur_s_char + b))
                    s_parts_trim.append(stxt)
                    cur_s_char += len(stxt)
                s_txt = "".join(s_parts_trim)
                p_ids, old_ids, new_ids, s_ids, q_ids, s_clean = encode_pesq(tok, p_txt, e_old, e_new, s_txt, q_prompt)
                if len(p_ids) + max(len(old_ids), len(new_ids)) + len(s_ids) + len(q_ids) > max_tokens or len(s_ids) < 1024:
                    continue

            enc_s = tok(s_clean, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc_s["offset_mapping"]
            n_blk = len(s_ids) // block_size
            gt_blocks = set()
            for ev_id in evs:
                tag = f"[{ev_id}]"
                pos = s_clean.find(tag)
                if pos >= 0:
                    line_end = s_clean.find("\n", pos)
                    ga = pos
                    gb = line_end if line_end > pos else min(len(s_clean), pos + 200)
                    for ti, (ca, cb_c) in enumerate(offs):
                        bi = ti // block_size
                        if bi < n_blk and cb_c > ga and ca < gb:
                            gt_blocks.add(bi)

            items.append(dict(
                id=f"{sample_id}_q{qi:03d}",
                conv_id=sample_id,
                category=int(q.get("category", 1)),
                ev_sessions=ev_sids,
                gt_blocks=sorted(gt_blocks),
                p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
                answer=str(q["answer"]),
                kind="locomo",
            ))
            picked += 1
    return items


def score_universal(pred: str, row: dict) -> tuple[float, float]:
    kind = row["kind"]
    if kind == "cb":
        ok, _ = cb.score_item(pred, row["answers"], row["stale"], row["options"])
        return (100.0 if ok else 0.0), (100.0 if ok else 0.0)
    if kind == "lme":
        return lme.score_lme(pred, row["answer"])
    if kind == "locomo":
        ans = str(row["answer"])
        variants = [ans]
        if ";" in ans:
            variants.extend([v.strip() for v in ans.split(";") if v.strip()])
        em, f1 = mab.score_qa(pred, variants)
        return em, f1
    if kind == "lb_qa":
        return lb.qa_em(pred, row["answers"]), lb.qa_f1(pred, row["answers"])
    if kind == "lb_code":
        es = lb.code_sim(pred, row["answers"])
        em = 100.0 if any(lb.first_code_line(pred) == lb.first_code_line(a) for a in row["answers"]) else 0.0
        return em, es
    raise ValueError(f"Unknown kind: {kind}")


def load_longbench_universal(tok, n_per_task: int = 100, max_tokens: int = 22000):
    llama = is_llama_family(tok)
    out = {}
    for task in ("2wikimqa", "musique", "repobench-p"):
        base_items = lb.build_task_items(task, tok, n_per_task, max_tokens=max_tokens)
        if llama:
            sys_prefix = tok.encode(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                "You are a careful assistant. Answer concisely based strictly on the provided context.\n\n",
                add_special_tokens=False,
            )
            for it in base_items:
                q_dec = tok.decode(it["q"], skip_special_tokens=False)
                m = re.search(r"<\|im_start\|>user\n(.*)<\|im_end\|>", q_dec, flags=re.S)
                q_body = m.group(1) if m else q_dec
                it["p"] = sys_prefix + it["p"]
                it["q"] = tok.encode(
                    "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                    + q_body
                    + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                    add_special_tokens=False,
                )
        for it in base_items:
            it["q_ids"] = it["q"]
            it["kind"] = "lb_code" if task == "repobench-p" else "lb_qa"
        out[task] = base_items
    return out
