# SPDX-License-Identifier: Apache-2.0
"""Stage-3 Iso-Quality Accuracy-Latency & Controlled Mechanism Suite (Authorized Idle A800 GPUs):

Addresses Senior AC review priorities with request-level provenance and paired bootstrap CIs:
1. `--mode iso_quality`:
   Same-model, same-target-prompt, same-SGLang-0.5.17-server-stack (`pinned_cpu, stride=256`)
   iso-quality evaluation reported SEPARATELY on `cb_stale (41)` and `m1m2 (40)` (plus `M1` vs `M2`
   and 8-turn chained `Letta-8Turn` including `T0` capture + `save_as`):
   - `Stock + RadixCache` (100% non-prefix recompute reference)
   - `SCR` (`rho=0.00`, zero-repair RoPE relocation + `gdn_none`)
   - `Boundary+Recency Sparse` (verifiable deterministic sparse baseline: `ceil(k/2)` edit-adjacent
     blocks + `floor(k/2)` trailing recency blocks, 0.0 ms router overhead) across `rho in {0.10, 0.15, 0.25, 0.35, 0.50}`
   - `Shallow-L0 Sparse` (`CacheBlend-L1`-style shallow Full-Attn Layer-0 key-affinity selector, `sel_idx=[0]`)
     across `rho in {0.10, 0.15, 0.25, 0.35, 0.50}`
   - `AgentKV (ZPA-K, lc=0)` across `rho in {0.05, 0.10, 0.15, 0.25, 0.35, 0.50}`
   - On Llama-3.1-8B-Instruct, also `AgentKV (ZPA-K, lc=32)` across `rho in {0.10, 0.15, 0.25, 0.35, 0.50}`
     tested on BOTH `cb_stale` and `m1m2` (no per-task parameter cherry-picking).

2. `--mode controlled_2x2`:
   Orthogonal 2x2 mechanism experiment separating positional shift (`Delta = 0` exact equal-length
   middle edit vs. `Delta = +64` shifted edit) from semantic dependency mutation (`cb_clean` irrelevant
   edits vs. `cb_stale` & `m1m2` dependency-mutating edits) across `Llama-3.1-8B-Instruct` and `Qwen3.5-9B`.

3. `--mode fixed_plan_gdn`:
   Hybrid `Qwen3.5-9B` (`stride=256, pinned_cpu`) controlled recurrent-state attribution across
   `m1m2 (40)`, `cb_stale (41)`, and `cce_py100 (100)` (181 items total): locks the exact per-item
   `repair_token_spans` selected by `ZPA-K (rho=0.15)` and switches ONLY `AGENTKV_TRANSPORT_MODE`
   across `frozen`, `scalar`, `meanfield`, and `none` (asserting 181/181 bit-identical splice spans).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata
import gap_eval_utils as gu
from run_a800_g0_llama31 import build_universal_letta_8turn
from run_a800_g4_layer_ablation import build_gt_annotated_tasks
import run_crosscodeeval as cce
import run_mab_speed as sp
import run_memoryagentbench as mab
from run_stage2_audit_202 import pct_quantile, timed_request_strict
from run_stage2b_closure_a800 import NvidiaSmiSampler, start_sglang_server_tp
from run_stage2c_closure_a800 import parse_detailed_events, sha16_ids
import signal
from transformers import AutoTokenizer


def stop_server_safe(proc, logf, gpus: str):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        logf.close()
    except Exception:
        pass
    for _ in range(30):
        if all(m <= 8 for m in mab.gpu_mem(str(gpus))):
            return
        time.sleep(1.0)
    raise AssertionError(f"GPU {gpus} did not clear within 30s: {mab.gpu_mem(str(gpus))}")


def load_cb_clean_universal(tok, limit: int = 41) -> list[dict]:
    raw_p = Path(os.environ.get("AGENTKV_DATA_DIR", "datasets")).joinpath("extra", "data", "panel_b_fact_override.json")
    raw = json.loads(raw_p.read_text(encoding="utf-8"))
    items = []
    for item in raw:
        p_txt, old_txt, new_txt, s_txt = item["P_text"], item["E_old_text"], item["E_new_text"], item["S_text"]
        probe = item["probe"]
        q, answers, stale, options = probe["question"], probe["answer"], probe["stale"], probe["options"]
        if any(st in s_txt for st in stale if st):
            continue
        if options:
            q_prompt = f"{q}\nOptions:\n" + "\n".join(f"- {o}" for o in options) + "\nAnswer with ONLY the exact option text."
        else:
            q_prompt = f"{q}\nAnswer concisely with ONLY the exact value or code."
        p_ids, old_ids, new_ids, s_ids, q_ids, _ = gu.encode_pesq(tok, p_txt, old_txt, new_txt, s_txt, q_prompt)
        items.append(dict(
            id=item["id"], panel="cb_clean",
            p=p_ids, old=old_ids, new=new_ids, s=s_ids, q_ids=q_ids,
            answers=answers, stale=stale, options=options, kind="cb",
        ))
        if len(items) >= limit:
            break
    return items


def boundary_recency_spans(s_len: int, rho: float, block_size: int = 256) -> tuple[list[int], list[list[int]]]:
    n_blk = s_len // block_size
    if n_blk <= 0 or rho <= 0.0:
        return [], []
    k = min(n_blk, max(1, int(round(n_blk * rho))))
    k_front = (k + 1) // 2
    k_back = k - k_front
    chosen = set(range(min(n_blk, k_front)))
    for bi in range(max(0, n_blk - k_back), n_blk):
        chosen.add(bi)
    idx = 0
    while len(chosen) < k and idx < n_blk:
        chosen.add(idx)
        idx += 1
    blks = sorted(chosen)
    spans = [[bi * block_size, min(s_len, (bi + 1) * block_size)] for bi in blks]
    return blks, spans


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 2000, seed: int = 2026, stat: str = "mean_diff") -> list[float]:
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        if stat == "mean_diff":
            boots.append(statistics.mean(vals_a[i] - vals_b[i] for i in idxs))
        elif stat == "med_ratio":
            ma = statistics.median(vals_a[i] for i in idxs)
            mb = statistics.median(vals_b[i] for i in idxs)
            boots.append(mb / max(0.1, ma))
        else:
            ma = statistics.median(vals_a[i] for i in idxs)
            mb = statistics.median(vals_b[i] for i in idxs)
            boots.append(ma - mb)
    boots.sort()
    return [round(pct_quantile(boots, 0.025), 2), round(pct_quantile(boots, 0.975), 2)]


def score_item(gen: str, row: dict) -> tuple[float, float]:
    if row.get("kind") == "cce":
        em, es = cce.score_code(gen, row["gt"])
        return float(em), float(es)
    em, f1 = gu.score_universal(gen, row)
    return float(em), float(f1)


def eval_stock_radix_single(port: int, tname: str, rows_in: list[dict], max_tok: int = 32) -> tuple[dict, list[dict]]:
    rows = []
    for idx, row in enumerate(rows_in):
        sp.flush_safe(port)
        rid_id = str(row.get("id", idx))
        t0r = timed_request_strict(port, dict(
            input_ids=row["p"] + row["old"] + row["s"],
            rid=f"s3_stkr_{tname}_{rid_id}_o", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        ))
        target_ids = row["p"] + row["new"] + row["s"] + row["q_ids"]
        res = timed_request_strict(port, dict(
            input_ids=target_ids,
            rid=f"s3_stkr_{tname}_{rid_id}_e", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=max_tok),
        ))
        em, sec = score_item(res["generated"], row)
        rows.append(dict(
            id=rid_id, panel=row.get("panel", tname),
            s_len=len(row["s"]),
            delta_tokens=len(row["new"]) - len(row["old"]),
            total_tokens=res["prompt_tokens"],
            cached_tokens=res["cached_tokens"],
            t0_ttft_ms=round(t0r["total_ttft_ms"], 1),
            ttft_ms=round(res["total_ttft_ms"], 1),
            e2e_ms=round(res["e2e_ms"], 1),
            em=em, secondary=round(sec, 2),
            target_sha16=sha16_ids(target_ids),
        ))
    rec = dict(
        n=len(rows),
        em=round(statistics.mean(r["em"] for r in rows), 2),
        secondary=round(statistics.mean(r["secondary"] for r in rows), 2),
        med_t0_ms=round(statistics.median(r["t0_ttft_ms"] for r in rows), 1),
        med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1),
        mean_ttft_ms=round(statistics.mean(r["ttft_ms"] for r in rows), 1),
        med_e2e_ms=round(statistics.median(r["e2e_ms"] for r in rows), 1),
        mean_cached_tokens=round(statistics.mean(r["cached_tokens"] for r in rows), 1),
        cache_hit_pct=round(100.0 * sum(r["cached_tokens"] for r in rows) / max(1, sum(r["total_tokens"] for r in rows)), 2),
    )
    m1_r = [r for r in rows if str(r["panel"]).startswith("M1")]
    m2_r = [r for r in rows if str(r["panel"]).startswith("M2")]
    if m1_r and m2_r:
        rec["m1_em"] = round(statistics.mean(r["em"] for r in m1_r), 2)
        rec["m2_em"] = round(statistics.mean(r["em"] for r in m2_r), 2)
    return rec, rows


def eval_plugin_single(
    port: int,
    tag: str,
    out_dir: Path,
    mlabel: str,
    tname: str,
    rows_in: list[dict],
    rho: float,
    stock_rows: list[dict] | None = None,
    left_ctx: int = 0,
    sel_idx: list[int] | None = None,
    mode_kind: str = "zpak",
    locked_spans_by_id: dict[str, list[list[int]]] | None = None,
    max_tok: int = 32,
) -> tuple[dict, list[dict]]:
    rows = []
    for idx, row in enumerate(rows_in):
        sp.flush_safe(port)
        rid_id = str(row.get("id", idx))
        sess = f"{tag}_{mlabel}_{tname}_{rid_id}_r{int(round(rho*100))}_lc{left_ctx}"
        t0r = timed_request_strict(port, dict(
            input_ids=row["p"] + row["old"] + row["s"],
            extra_key=sess, rid=sess + "_o", stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        ))
        pref = row["p"] + row["new"]
        forced_blks = []
        if locked_spans_by_id is not None:
            rep_spans = locked_spans_by_id[rid_id]
        elif mode_kind == "boundary_recency":
            forced_blks, rep_spans = boundary_recency_spans(len(row["s"]), rho, 256)
        else:
            rep_spans = []
        meta = dict(
            suffix_start=len(pref),
            suffix_length=len(row["s"]),
            repair_token_spans=rep_spans,
            top_frac=rho if not rep_spans else 0.0,
        )
        if left_ctx > 0:
            meta["left_ctx"] = left_ctx
        if sel_idx is not None:
            meta["sel_idx"] = sel_idx
        erid = encode_metadata(sess + "_e", meta)
        target_ids = pref + row["s"] + row["q_ids"]
        res = timed_request_strict(port, dict(
            input_ids=target_ids,
            extra_key=sess, rid=erid, stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=max_tok),
        ))
        em, sec = score_item(res["generated"], row)
        rows.append(dict(
            id=rid_id, panel=row.get("panel", tname), erid=erid,
            s_len=len(row["s"]),
            delta_tokens=len(row["new"]) - len(row["old"]),
            total_tokens=res["prompt_tokens"],
            gt_all=row.get("gt_all", []), gt_caller=row.get("gt_caller", []),
            forced_blocks=forced_blks,
            t0_ttft_ms=round(t0r["total_ttft_ms"], 1),
            ttft_ms=round(res["total_ttft_ms"], 1),
            e2e_ms=round(res["e2e_ms"], 1),
            em=em, secondary=round(sec, 2),
            target_sha16=sha16_ids(target_ids),
        ))

    ev_map = parse_detailed_events(out_dir / f"{tag}.jsonl")
    for r in rows:
        ev = ev_map.get(r["erid"], {})
        sp_spans = ev.get("splice_spans", [])
        sp_tok = sum(int(x[1]) for x in sp_spans)
        r["splice_spans"] = sp_spans
        r["splice_tokens"] = sp_tok
        r["realized_suffix_recomp_pct"] = round(100.0 * max(0.0, 1.0 - sp_tok / max(1, r["s_len"])), 2)
        r["realized_total_recomp_pct"] = round(100.0 * max(0.0, 1.0 - sp_tok / max(1, r["total_tokens"])), 2)
        r["router_ms"] = float(ev.get("router_ms", 0.0))
        r["hot_blocks"] = ev.get("hot_blocks", r["forced_blocks"])
        r["n_hot"] = len(r["hot_blocks"])

    med_t = statistics.median(r["ttft_ms"] for r in rows)
    rec = dict(
        n=len(rows),
        nominal_rho=rho,
        em=round(statistics.mean(r["em"] for r in rows), 2),
        secondary=round(statistics.mean(r["secondary"] for r in rows), 2),
        med_t0_ms=round(statistics.median(r["t0_ttft_ms"] for r in rows), 1),
        med_ttft_ms=round(med_t, 1),
        mean_ttft_ms=round(statistics.mean(r["ttft_ms"] for r in rows), 1),
        p90_ttft_ms=round(pct_quantile(sorted(r["ttft_ms"] for r in rows), 0.90), 1),
        med_e2e_ms=round(statistics.median(r["e2e_ms"] for r in rows), 1),
        med_router_ms=round(statistics.median(r["router_ms"] for r in rows), 2),
        mean_realized_suffix_recomp_pct=round(statistics.mean(r["realized_suffix_recomp_pct"] for r in rows), 2),
        mean_realized_total_recomp_pct=round(statistics.mean(r["realized_total_recomp_pct"] for r in rows), 2),
    )
    if stock_rows is not None and len(stock_rows) == len(rows):
        for r, sr in zip(rows, stock_rows):
            assert r["target_sha16"] == sr["target_sha16"], f"Target prompt mismatch on {r['id']}"
        stk_med = statistics.median(sr["ttft_ms"] for sr in stock_rows)
        stk_em = statistics.mean(sr["em"] for sr in stock_rows)
        rec["em_diff_vs_stock_pp"] = round(rec["em"] - stk_em, 2)
        rec["em_diff_vs_stock_ci95_pp"] = paired_bootstrap_ci([r["em"] for r in rows], [sr["em"] for sr in stock_rows], stat="mean_diff")
        rec["ttft_speedup_vs_stock_radix"] = round(stk_med / max(0.1, med_t), 2)
        rec["ttft_speedup_ci95"] = paired_bootstrap_ci([r["ttft_ms"] for r in rows], [sr["ttft_ms"] for sr in stock_rows], stat="med_ratio")
        rec["med_ttft_diff_vs_stock_ms_ci95"] = paired_bootstrap_ci([r["ttft_ms"] for r in rows], [sr["ttft_ms"] for sr in stock_rows], stat="med_diff")

    m1_r = [r for r in rows if str(r["panel"]).startswith("M1")]
    m2_r = [r for r in rows if str(r["panel"]).startswith("M2")]
    if m1_r and m2_r:
        rec["m1_em"] = round(statistics.mean(r["em"] for r in m1_r), 2)
        rec["m2_em"] = round(statistics.mean(r["em"] for r in m2_r), 2)
        cal_recs, gt_recs = [], []
        for r in m1_r:
            hot = set(r["hot_blocks"])
            gt_a = set(r["gt_all"])
            gt_c = set(r["gt_caller"])
            if gt_a:
                gt_recs.append(100.0 * len(gt_a & hot) / len(gt_a))
            if gt_c:
                cal_recs.append(100.0 * len(gt_c & hot) / len(gt_c))
        if gt_recs:
            rec["m1_gt_recall_pct"] = round(statistics.mean(gt_recs), 2)
        if cal_recs:
            rec["m1_caller_recall_pct"] = round(statistics.mean(cal_recs), 2)
    return rec, rows


def eval_letta_8turn_mode(
    port: int,
    tag: str,
    out_dir: Path,
    mlabel: str,
    chains_20: list[dict],
    mode_kind: str,
    rho: float = 0.15,
    left_ctx: int = 0,
    sel_idx: list[int] | None = None,
    stock_chain_rows: list[dict] | None = None,
) -> tuple[dict, list[dict]]:
    by_turn = {str(t): [] for t in range(1, 9)}
    c_rows = []
    for ch in chains_20:
        sp.flush_safe(port)
        if mode_kind == "stock_radix":
            t0r = timed_request_strict(port, dict(
                input_ids=ch["p"] + ch["e0"] + ch["s"],
                rid=f"s3_c8_{mlabel}_{ch['id']}_t0", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
            chain_sum = t0r["e2e_ms"]
            for td in ch["turns"]:
                t = td["turn"]
                target_ids = ch["p"] + td["e_ids"] + ch["s"] + ch["q_ids"]
                res = timed_request_strict(port, dict(
                    input_ids=target_ids,
                    rid=f"s3_c8_{mlabel}_{ch['id']}_t{t}", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=24),
                ))
                chain_sum += res["e2e_ms"]
                em, f1 = gu.score_universal(res["generated"], dict(answers=td["answers"], stale=td["stale"], options=td["options"], kind="cb"))
                by_turn[str(t)].append(em)
                c_rows.append(dict(
                    id=ch["id"], turn=t, em=em, f1=round(f1, 2),
                    ttft_ms=round(res["total_ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1),
                    cached_tokens=res["cached_tokens"], prompt_tokens=res["prompt_tokens"],
                    t0_e2e_ms=round(t0r["e2e_ms"], 1) if t == 1 else 0.0,
                    chain_total_e2e_ms=round(chain_sum, 1) if t == 8 else 0.0,
                    target_sha16=sha16_ids(target_ids),
                ))
        else:
            prev_sess = f"s3_c8_{mlabel}_{ch['id']}_s0"
            t0r = timed_request_strict(port, dict(
                input_ids=ch["p"] + ch["e0"] + ch["s"],
                extra_key=prev_sess, rid=prev_sess + "_o", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
            chain_sum = t0r["e2e_ms"]
            for td in ch["turns"]:
                t = td["turn"]
                next_sess = f"s3_c8_{mlabel}_{ch['id']}_s{t}"
                pref = ch["p"] + td["e_ids"]
                body = pref + ch["s"]
                if mode_kind == "boundary_recency":
                    _, rep_spans = boundary_recency_spans(len(ch["s"]), rho, 256)
                else:
                    rep_spans = []
                meta = dict(
                    suffix_start=len(pref),
                    suffix_length=len(ch["s"]),
                    repair_token_spans=rep_spans,
                    top_frac=rho if not rep_spans else 0.0,
                )
                if left_ctx > 0:
                    meta["left_ctx"] = left_ctx
                if sel_idx is not None:
                    meta["sel_idx"] = sel_idx
                if t < 8:
                    meta["save_as"] = next_sess
                    meta["save_len"] = len(body)
                erid = encode_metadata(f"s3_c8_{mlabel}_{ch['id']}_t{t}", meta)
                target_ids = body + ch["q_ids"]
                res = timed_request_strict(port, dict(
                    input_ids=target_ids,
                    extra_key=prev_sess, rid=erid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=24),
                ))
                chain_sum += res["e2e_ms"]
                em, f1 = gu.score_universal(res["generated"], dict(answers=td["answers"], stale=td["stale"], options=td["options"], kind="cb"))
                by_turn[str(t)].append(em)
                c_rows.append(dict(
                    id=ch["id"], turn=t, erid=erid, em=em, f1=round(f1, 2),
                    s_len=len(ch["s"]),
                    ttft_ms=round(res["total_ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1),
                    t0_e2e_ms=round(t0r["e2e_ms"], 1) if t == 1 else 0.0,
                    chain_total_e2e_ms=round(chain_sum, 1) if t == 8 else 0.0,
                    target_sha16=sha16_ids(target_ids),
                ))
                prev_sess = next_sess

    if mode_kind != "stock_radix":
        ev_map = parse_detailed_events(out_dir / f"{tag}.jsonl")
        for r in c_rows:
            ev = ev_map.get(r["erid"], {})
            sp_tok = sum(int(x[1]) for x in ev.get("splice_spans", []))
            r["realized_suffix_recomp_pct"] = round(100.0 * max(0.0, 1.0 - sp_tok / max(1, r["s_len"])), 2)

    chain_totals = [r["chain_total_e2e_ms"] for r in c_rows if r["turn"] == 8]
    odd_ems = [r["em"] for r in c_rows if r["turn"] % 2 == 1]
    even_ems = [r["em"] for r in c_rows if r["turn"] % 2 == 0]
    rec = dict(
        n_turns=len(c_rows),
        n_chains=len(chains_20),
        overall_em=round(statistics.mean(r["em"] for r in c_rows), 2),
        odd_mutated_em=round(statistics.mean(odd_ems), 2),
        even_em=round(statistics.mean(even_ems), 2),
        turn7_em=round(statistics.mean(by_turn["7"]), 2),
        turn8_em=round(statistics.mean(by_turn["8"]), 2),
        med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in c_rows), 1),
        med_chain_total_with_t0_ms=round(statistics.median(chain_totals), 1),
    )
    if mode_kind != "stock_radix":
        rec["mean_realized_suffix_recomp_pct"] = round(statistics.mean(r["realized_suffix_recomp_pct"] for r in c_rows), 2)
    if stock_chain_rows is not None and len(stock_chain_rows) == len(c_rows):
        for r, sr in zip(c_rows, stock_chain_rows):
            assert r["target_sha16"] == sr["target_sha16"]
        stk_c_tot = [sr["chain_total_e2e_ms"] for sr in stock_chain_rows if sr["turn"] == 8]
        stk_med_ch = statistics.median(stk_c_tot)
        stk_med_t = statistics.median(sr["ttft_ms"] for sr in stock_chain_rows)
        ch_em_a = [statistics.mean(c_rows[i * 8:(i + 1) * 8][j]["em"] for j in range(8)) for i in range(len(chains_20))]
        ch_em_b = [statistics.mean(stock_chain_rows[i * 8:(i + 1) * 8][j]["em"] for j in range(8)) for i in range(len(chains_20))]
        rec["em_diff_vs_stock_ci95_pp"] = paired_bootstrap_ci(ch_em_a, ch_em_b, stat="mean_diff")
        rec["ttft_speedup_vs_stock_radix"] = round(stk_med_t / max(0.1, rec["med_ttft_ms"]), 2)
        rec["chain_total_speedup_with_t0"] = round(stk_med_ch / max(0.1, rec["med_chain_total_with_t0_ms"]), 2)
        rec["chain_speedup_ci95"] = paired_bootstrap_ci(chain_totals, stk_c_tot, stat="med_ratio")
    return rec, c_rows


def run_iso_quality_mode(model_path: str, gpus: str, port: int, out_dir: Path, smi: NvidiaSmiSampler) -> dict:
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    mname = Path(model_path).name
    is_llama = "llama" in mname.lower()
    gt_tasks = build_gt_annotated_tasks(tok, 256)
    chains_all = build_universal_letta_8turn(tok)
    m1_10 = [c for c in chains_all if str(c["panel"]).startswith("M1")][:10]
    m2_10 = [c for c in chains_all if str(c["panel"]).startswith("M2")][:10]
    chains_20 = (m1_10 + m2_10) if (len(m1_10) + len(m2_10) == 20) else chains_all[:20]

    summary = {"mode": "iso_quality", "model": mname, "gpu": gpus, "single_edit": {"cb_stale": {}, "m1m2": {}}, "letta_8turn_with_t0_saveas": {}}
    stock_rows_map = {}

    # Phase 1: Same-Prompt Stock + RadixCache
    smi.set_phase(f"iso_{mname}_stock_radix")
    proc, logf = start_sglang_server_tp(
        model_path, gpus, port, f"s3_iso_{mname}_stock", out_dir,
        enabled=False, extra_env={}, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=True,
    )
    try:
        w = gt_tasks["m1m2"][0]
        timed_request_strict(port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], rid="wu_s3s", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))
        for tname in ("cb_stale", "m1m2"):
            rec, rows = eval_stock_radix_single(port, tname, gt_tasks[tname], max_tok=32)
            summary["single_edit"][tname]["stock_radix"] = rec
            stock_rows_map[tname] = rows
            (out_dir / f"rows_{mname}_{tname}_stock_radix.json").write_text(json.dumps(rows, indent=2))
            print(f"[ISO | {mname} | {tname:8s} | stock_radix] EM={rec['em']:6.2f}% | med_TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
        crec, crows = eval_letta_8turn_mode(port, f"s3_iso_{mname}_stock", out_dir, "stock_radix", chains_20, "stock_radix")
        summary["letta_8turn_with_t0_saveas"]["stock_radix"] = crec
        stock_chain_rows = crows
        (out_dir / f"rows_{mname}_letta8t_stock_radix.json").write_text(json.dumps(crows, indent=2))
        print(f"[ISO | {mname} | Letta-8T | stock_radix] EM={crec['overall_em']:6.2f}% | chain+T0={crec['med_chain_total_with_t0_ms']:7.1f}ms", flush=True)
    finally:
        stop_server_safe(proc, logf, gpus)
        time.sleep(2)

    # Phase 2: AgentKV Plugin Server (supports SCR, Boundary+Recency, Shallow-L0, and ZPA-K sweeps in one identical server!)
    tag = f"s3_iso_{mname}_plugin"
    smi.set_phase(tag)
    xenv = {
        "AGENTKV_STRIDE": "256",
        "AGENTKV_SIDE_DEVICE": "pinned_cpu",
        "AGENTKV_SIDE_SESSIONS": "12",
        "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
        "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        "AGENTKV_TRANSPORT_MODE": "none",
    }
    proc, logf = start_sglang_server_tp(
        model_path, gpus, port, tag, out_dir,
        enabled=True, extra_env=xenv, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=False,
    )
    try:
        w = gt_tasks["m1m2"][0]
        sp.flush_safe(port)
        timed_request_strict(port, dict(input_ids=w["p"] + w["old"] + w["s"], extra_key="wu_iso", rid="wu_iso_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
        er_w = encode_metadata("wu_iso_e", dict(suffix_start=len(w["p"] + w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15))
        timed_request_strict(port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], extra_key="wu_iso", rid=er_w, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

        rhos_base = [0.10, 0.15, 0.25, 0.35, 0.50]
        rhos_akv = [0.05, 0.10, 0.15, 0.25, 0.35, 0.50]

        for tname in ("cb_stale", "m1m2"):
            s_rows = stock_rows_map[tname]
            # 1. SCR (0%)
            rec0, r0 = eval_plugin_single(port, tag, out_dir, "scr_00", tname, gt_tasks[tname], 0.0, stock_rows=s_rows)
            summary["single_edit"][tname]["scr_00"] = rec0
            (out_dir / f"rows_{mname}_{tname}_scr_00.json").write_text(json.dumps(r0, indent=2))
            print(f"[ISO | {mname} | {tname:8s} | scr_00] EM={rec0['em']:6.2f}% (d={rec0['em_diff_vs_stock_pp']:+5.2f}) | TTFT={rec0['med_ttft_ms']:5.1f}ms ({rec0['ttft_speedup_vs_stock_radix']}x) | recomp={rec0['mean_realized_suffix_recomp_pct']}%", flush=True)

            # 2. Boundary+Recency deterministic sparse baseline
            summary["single_edit"][tname]["boundary_recency"] = {}
            for rho in rhos_base:
                rk = f"{rho:.2f}"
                rec, rlist = eval_plugin_single(port, tag, out_dir, f"brec_{int(rho*100)}", tname, gt_tasks[tname], rho, stock_rows=s_rows, mode_kind="boundary_recency")
                summary["single_edit"][tname]["boundary_recency"][rk] = rec
                (out_dir / f"rows_{mname}_{tname}_brec_{int(rho*100)}.json").write_text(json.dumps(rlist, indent=2))
                print(f"[ISO | {mname} | {tname:8s} | brec@{rk}] EM={rec['em']:6.2f}% (d={rec['em_diff_vs_stock_pp']:+5.2f}) | TTFT={rec['med_ttft_ms']:5.1f}ms ({rec['ttft_speedup_vs_stock_radix']}x) | recomp={rec['mean_realized_suffix_recomp_pct']}%", flush=True)

            # 3. Shallow-L0 (CacheBlend-L1 style first Full-Attn layer) sparse baseline
            summary["single_edit"][tname]["shallow_l0"] = {}
            for rho in rhos_base:
                rk = f"{rho:.2f}"
                rec, rlist = eval_plugin_single(port, tag, out_dir, f"shl0_{int(rho*100)}", tname, gt_tasks[tname], rho, stock_rows=s_rows, sel_idx=[0])
                summary["single_edit"][tname]["shallow_l0"][rk] = rec
                (out_dir / f"rows_{mname}_{tname}_shl0_{int(rho*100)}.json").write_text(json.dumps(rlist, indent=2))
                print(f"[ISO | {mname} | {tname:8s} | shl0@{rk}] EM={rec['em']:6.2f}% (d={rec['em_diff_vs_stock_pp']:+5.2f}) | TTFT={rec['med_ttft_ms']:5.1f}ms ({rec['ttft_speedup_vs_stock_radix']}x) | recomp={rec['mean_realized_suffix_recomp_pct']}%", flush=True)

            # 4. AgentKV ZPA-K (lc=0)
            summary["single_edit"][tname]["agentkv_lc0"] = {}
            for rho in rhos_akv:
                rk = f"{rho:.2f}"
                rec, rlist = eval_plugin_single(port, tag, out_dir, f"akv0_{int(rho*100)}", tname, gt_tasks[tname], rho, stock_rows=s_rows, left_ctx=0)
                summary["single_edit"][tname]["agentkv_lc0"][rk] = rec
                (out_dir / f"rows_{mname}_{tname}_akv0_{int(rho*100)}.json").write_text(json.dumps(rlist, indent=2))
                print(f"[ISO | {mname} | {tname:8s} | akv0@{rk}] EM={rec['em']:6.2f}% (d={rec['em_diff_vs_stock_pp']:+5.2f}) | TTFT={rec['med_ttft_ms']:5.1f}ms ({rec['ttft_speedup_vs_stock_radix']}x) | recomp={rec['mean_realized_suffix_recomp_pct']}%", flush=True)

            # 5. On Llama-3.1, also AgentKV ZPA-K with fixed structural left-context window (lc=32) across BOTH tasks
            if is_llama:
                summary["single_edit"][tname]["agentkv_lc32"] = {}
                for rho in rhos_base:
                    rk = f"{rho:.2f}"
                    rec, rlist = eval_plugin_single(port, tag, out_dir, f"akv32_{int(rho*100)}", tname, gt_tasks[tname], rho, stock_rows=s_rows, left_ctx=32)
                    summary["single_edit"][tname]["agentkv_lc32"][rk] = rec
                    (out_dir / f"rows_{mname}_{tname}_akv32_{int(rho*100)}.json").write_text(json.dumps(rlist, indent=2))
                    print(f"[ISO | {mname} | {tname:8s} | akv32@{rk}] EM={rec['em']:6.2f}% (d={rec['em_diff_vs_stock_pp']:+5.2f}) | TTFT={rec['med_ttft_ms']:5.1f}ms ({rec['ttft_speedup_vs_stock_radix']}x) | recomp={rec['mean_realized_suffix_recomp_pct']}%", flush=True)

            (out_dir / f"summary_stage3_iso_{mname}.json").write_text(json.dumps(summary, indent=2))

        # Chained 8-turn Letta comparison (including Turn-0 capture + save_as!)
        chain_cfgs = [
            ("scr_00", "zpak", 0.00, 0, None),
            ("boundary_recency_15", "boundary_recency", 0.15, 0, None),
            ("shallow_l0_15", "zpak", 0.15, 0, [0]),
            ("agentkv_zpak_15", "zpak", 0.15, 0, None),
            ("agentkv_zpak_25", "zpak", 0.25, 0, None),
        ]
        if is_llama:
            chain_cfgs.append(("agentkv_zpak_15_lc32", "zpak", 0.15, 32, None))
        for clbl, ckind, crho, clc, csel in chain_cfgs:
            crec, crows = eval_letta_8turn_mode(port, tag, out_dir, clbl, chains_20, ckind, rho=crho, left_ctx=clc, sel_idx=csel, stock_chain_rows=stock_chain_rows)
            summary["letta_8turn_with_t0_saveas"][clbl] = crec
            (out_dir / f"rows_{mname}_letta8t_{clbl}.json").write_text(json.dumps(crows, indent=2))
            print(f"[ISO | {mname} | Letta-8T | {clbl:20s}] EM={crec['overall_em']:6.2f}% (odd={crec['odd_mutated_em']:5.1f}%) | chain+T0={crec['med_chain_total_with_t0_ms']:7.1f}ms ({crec['chain_total_speedup_with_t0']}x)", flush=True)
            (out_dir / f"summary_stage3_iso_{mname}.json").write_text(json.dumps(summary, indent=2))
    finally:
        stop_server_safe(proc, logf, gpus)
        time.sleep(2)
    return summary


def make_shifted_items(tok, rows_in: list[dict], target_delta: int) -> list[dict]:
    """Constructs paired items with exact net shift `len(new) - len(old) == target_delta`
    using trailing neutral newline tokens so prefix LCP and suffix content remain untouched.
    """
    nl_tok = tok.encode("\n", add_special_tokens=False)[-1]
    out = []
    for row in rows_in:
        old_ids = list(row["old"])
        new_ids = list(row["new"])
        base = max(len(old_ids), len(new_ids)) + 2
        old_d0 = old_ids + [nl_tok] * (base - len(old_ids))
        new_d0 = new_ids + [nl_tok] * (base - len(new_ids))
        assert len(new_d0) == len(old_d0)
        if target_delta >= 0:
            old_fin = old_d0
            new_fin = new_d0 + [nl_tok] * target_delta
        else:
            old_fin = old_d0 + [nl_tok] * (-target_delta)
            new_fin = new_d0
        assert len(new_fin) - len(old_fin) == target_delta
        nr = dict(row)
        nr["old"] = old_fin
        nr["new"] = new_fin
        out.append(nr)
    return out


def run_controlled_2x2_mode(llama_model: str, qwen_model: str, gpus: str, port: int, out_dir: Path, smi: NvidiaSmiSampler, only_model: str = "") -> dict:
    summary = {"mode": "controlled_2x2_shift_vs_dependency", "gpu": gpus, "models": {}}
    model_pairs = [("Qwen3.5-9B", qwen_model), ("Llama-3.1-8B-Instruct", llama_model)]
    if only_model:
        model_pairs = [(mn, mp) for mn, mp in model_pairs if mn == only_model]
        assert model_pairs, f"Unknown --only-model {only_model}"
    for mname, mpath in model_pairs:
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        is_llama = "llama" in mname.lower()
        gt_tasks = build_gt_annotated_tasks(tok, 256)
        clean_41 = load_cb_clean_universal(tok, limit=41)

        cells = {
            "clean_delta0": make_shifted_items(tok, clean_41, 0),
            "clean_plus64": make_shifted_items(tok, clean_41, 64),
            "cb_stale_delta0": make_shifted_items(tok, gt_tasks["cb_stale"], 0),
            "cb_stale_plus64": make_shifted_items(tok, gt_tasks["cb_stale"], 64),
            "m1m2_delta0": make_shifted_items(tok, gt_tasks["m1m2"], 0),
            "m1m2_plus64": make_shifted_items(tok, gt_tasks["m1m2"], 64),
        }
        m_out = {}
        stk_map = {}

        # Stock+Radix on delta0 & plus64 cells
        smi.set_phase(f"c2x2_{mname}_stock")
        proc, logf = start_sglang_server_tp(
            mpath, gpus, port, f"s3_2x2_{mname}_stock", out_dir,
            enabled=False, extra_env={}, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=True,
        )
        try:
            for cname, citems in cells.items():
                rec, rlist = eval_stock_radix_single(port, cname, citems)
                m_out.setdefault(cname, {})["stock_radix"] = rec
                stk_map[cname] = rlist
                print(f"[2x2 | {mname} | {cname:16s} | stock_radix] EM={rec['em']:6.2f}% | TTFT={rec['med_ttft_ms']:5.1f}ms", flush=True)
        finally:
            stop_server_safe(proc, logf, gpus)
            time.sleep(2)

        tag = f"s3_2x2_{mname}_plugin"
        smi.set_phase(tag)
        xenv = {
            "AGENTKV_STRIDE": "256",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_SIDE_SESSIONS": "8",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            "AGENTKV_TRANSPORT_MODE": "none",
        }
        proc, logf = start_sglang_server_tp(
            mpath, gpus, port, tag, out_dir,
            enabled=True, extra_env=xenv, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=False,
        )
        try:
            for cname, citems in cells.items():
                exp_shift = 0 if cname.endswith("delta0") else 64
                s_rows = stk_map[cname]
                methods = [
                    ("scr_00", "zpak", 0.0, 0, None),
                    ("boundary_recency_15", "boundary_recency", 0.15, 0, None),
                    ("shallow_l0_15", "zpak", 0.15, 0, [0]),
                    ("agentkv_zpak_15", "zpak", 0.15, 32 if is_llama else 0, None),
                    ("agentkv_zpak_25", "zpak", 0.25, 32 if is_llama else 0, None),
                ]
                for mlbl, mkind, mrho, mlc, msel in methods:
                    rec, rlist = eval_plugin_single(port, tag, out_dir, mlbl, cname, citems, mrho, stock_rows=s_rows, left_ctx=mlc, sel_idx=msel, mode_kind=mkind)
                    for r in rlist:
                        assert all(sp_i[2] == exp_shift for sp_i in r["splice_spans"]), f"Expected shift {exp_shift}, got {r['splice_spans']}"
                    m_out[cname][mlbl] = rec
                    (out_dir / f"rows_2x2_{mname}_{cname}_{mlbl}.json").write_text(json.dumps(rlist, indent=2))
                    print(f"[2x2 | {mname} | {cname:16s} | {mlbl:20s}] EM={rec['em']:6.2f}% (d={rec['em_diff_vs_stock_pp']:+5.2f}) | TTFT={rec['med_ttft_ms']:5.1f}ms ({rec['ttft_speedup_vs_stock_radix']}x)", flush=True)
        finally:
            stop_server_safe(proc, logf, gpus)
            time.sleep(2)
        summary["models"][mname] = m_out
        (out_dir / "summary_stage3_2x2.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_fixed_plan_gdn_mode(qwen_model: str, gpus: str, port: int, out_dir: Path, smi: NvidiaSmiSampler) -> dict:
    tok = AutoTokenizer.from_pretrained(qwen_model, local_files_only=True)
    mname = Path(qwen_model).name
    gt_tasks = build_gt_annotated_tasks(tok, 256)
    cce_raw = cce.build_items(tok, limit=100)
    cce_items = []
    for idx, r in enumerate(cce_raw):
        nr = dict(r)
        nr["id"] = str(r.get("id", f"cce_{idx:03d}"))
        nr["kind"] = "cce"
        cce_items.append(nr)

    suites = [
        ("m1m2", gt_tasks["m1m2"], 32),
        ("cb_stale", gt_tasks["cb_stale"], 32),
        ("cce_py100", cce_items, 48),
    ]
    summary = {"mode": "fixed_plan_gdn_attribution", "model": mname, "stride": 256, "side_device": "pinned_cpu", "suites": {s[0]: {} for s in suites}}
    stock_rows_map = {}

    # 1. Stock+Radix on all 3 suites (181 items)
    smi.set_phase("fixed_gdn_stock_radix")
    proc, logf = start_sglang_server_tp(
        qwen_model, gpus, port, "s3_fgdn_stock", out_dir,
        enabled=False, extra_env={}, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=True,
    )
    try:
        for sname, sitems, mtok in suites:
            rec, rlist = eval_stock_radix_single(port, sname, sitems, max_tok=mtok)
            summary["suites"][sname]["stock_radix"] = rec
            stock_rows_map[sname] = rlist
            (out_dir / f"rows_fgdn_{sname}_stock_radix.json").write_text(json.dumps(rlist, indent=2))
            print(f"[FixedGDN | {sname:9s} | stock_radix] EM={rec['em']:6.2f}% sec={rec['secondary']:6.2f} | TTFT={rec['med_ttft_ms']:5.1f}ms", flush=True)
    finally:
        stop_server_safe(proc, logf, gpus)
        time.sleep(2)

    # 2. Compute ZPA-K (rho=0.15) hot_blocks once under `none`, plus `scr_00`, and lock `repair_token_spans`!
    locked_spans = {}
    ref_splices = {}
    for gmode in ("none", "frozen", "scalar", "meanfield"):
        tag = f"s3_fgdn_{gmode}"
        smi.set_phase(tag)
        xenv = {
            "AGENTKV_STRIDE": "256",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_SIDE_SESSIONS": "8",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
            "AGENTKV_TRANSPORT_MODE": gmode,
        }
        proc, logf = start_sglang_server_tp(
            qwen_model, gpus, port, tag, out_dir,
            enabled=True, extra_env=xenv, tp_size=1, mem_frac=0.72, max_reqs=8, enable_radix=False,
        )
        try:
            for sname, sitems, mtok in suites:
                s_rows = stock_rows_map[sname]
                if gmode == "none":
                    rec_scr, r_scr = eval_plugin_single(port, tag, out_dir, "scr_00", sname, sitems, 0.0, stock_rows=s_rows, max_tok=mtok)
                    summary["suites"][sname]["scr_00"] = rec_scr
                    (out_dir / f"rows_fgdn_{sname}_scr_00.json").write_text(json.dumps(r_scr, indent=2))

                    # Live ZPA-K routing to extract canonical 15% hot_blocks plan
                    rec_live, r_live = eval_plugin_single(port, tag, out_dir, "zpak_live_none", sname, sitems, 0.15, stock_rows=s_rows, max_tok=mtok)
                    summary["suites"][sname]["zpak_live_none"] = rec_live
                    locked_spans[sname] = {
                        r["id"]: [[bi * 256, min(r["s_len"], (bi + 1) * 256)] for bi in r["hot_blocks"]]
                        for r in r_live
                    }

                rec, rlist = eval_plugin_single(
                    port, tag, out_dir, f"locked_{gmode}", sname, sitems, 0.15,
                    stock_rows=s_rows, locked_spans_by_id=locked_spans[sname], max_tok=mtok,
                )
                cur_sp = {r["id"]: r["splice_spans"] for r in rlist}
                if sname not in ref_splices:
                    ref_splices[sname] = cur_sp
                else:
                    assert cur_sp == ref_splices[sname], f"Splice spans diverged on {sname} under {gmode}!"
                summary["suites"][sname][f"locked_{gmode}"] = rec
                (out_dir / f"rows_fgdn_{sname}_locked_{gmode}.json").write_text(json.dumps(rlist, indent=2))
                print(f"[FixedGDN | {sname:9s} | locked_{gmode:9s}] EM={rec['em']:6.2f}% sec={rec['secondary']:6.2f} | TTFT={rec['med_ttft_ms']:5.1f}ms ({rec['ttft_speedup_vs_stock_radix']}x) | 100% locked spans verified", flush=True)
        finally:
            stop_server_safe(proc, logf, gpus)
            time.sleep(2)
        (out_dir / "summary_stage3_fixed_gdn.json").write_text(json.dumps(summary, indent=2))

    summary["locked_splice_span_identity_verified_items"] = sum(len(v) for v in ref_splices.values())
    (out_dir / "summary_stage3_fixed_gdn.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["iso_quality", "controlled_2x2", "fixed_plan_gdn"], required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--llama-model", default=os.environ.get("AGENTKV_LLAMA31_8B_PATH", "models/Llama-3.1-8B-Instruct"))
    ap.add_argument("--qwen-model", default=os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B"))
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only-model", default="")
    args = ap.parse_args()

    gpu_ids = [g.strip() for g in str(args.gpus).split(",") if g.strip()]
    for g in gpu_ids:
        assert g in ("0", "2", "3", "4", "5", "6"), f"STRICT SAFETY: Unauthorized GPU {g}"
    cur_mems = mab.gpu_mem(str(args.gpus))
    assert all(m <= 16 for m in cur_mems), f"STRICT SAFETY ABORT: GPUs {args.gpus} NOT idle ({cur_mems} MiB)!"

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    smi = NvidiaSmiSampler(args.gpus, out_dir / "nvidia_smi_timeseries.csv", interval_s=1.0)
    smi.start()
    try:
        if args.mode == "iso_quality":
            assert args.model_path, "--model-path required for iso_quality"
            run_iso_quality_mode(args.model_path, args.gpus, args.port, out_dir, smi)
        elif args.mode == "controlled_2x2":
            run_controlled_2x2_mode(args.llama_model, args.qwen_model, args.gpus, args.port, out_dir, smi, only_model=args.only_model)
        else:
            run_fixed_plan_gdn_mode(args.qwen_model, args.gpus, args.port, out_dir, smi)
    finally:
        smi.set_phase("teardown_idle")
        smi.stop()


if __name__ == "__main__":
    main()
