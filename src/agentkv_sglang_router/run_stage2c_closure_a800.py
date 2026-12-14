# SPDX-License-Identifier: Apache-2.0
"""Stage-2C Final Adversarial Closure Runner on Authorized Idle A800 GPUs:

1. `--mode tp2_exact_chain` (e.g. GPUs `6,7`, `--tp-size 2`):
   - Executes a 5-item x 4-turn = 20-turn sequential incremental variable-shift `save_as` chain
     with mathematically exact step-to-step shifts `Delta = (+48, -32, 0, +16)` across BOTH
     `Llama-3.1-8B-Instruct` and `Qwen3.5-9B` under live 2-GPU Tensor Parallelism (`--tp-size 2`,
     `AGENTKV_LOG_ALL_RANKS=1`).
   - Asserts on every single turn (`20/20` per model) that:
     (a) `e_new_len - e_old_len == expected_delta` (`+48, -32, 0, +16`),
     (b) every cold-span `splice` event on Rank-0 and Rank-1 has `shift == expected_delta`,
     (c) ordered `splice_spans = [(new_start, tokens, shift), ...]` and `hot_blocks` match 100%
         between Rank-0 and Rank-1.

2. `--mode openloop_multiseed` (e.g. GPU 4 for `Qwen3.5-9B`, GPU 5 for `Llama-3.1-8B-Instruct`):
   - Verifies & exports deterministic SHA-256[:16] input/edit digests for all 300 existing
     `seed=202600` open-loop requests (proving 300/300 unique target prompts).
   - Runs 2 additional independent Poisson arrival seeds (`202700`, `202800`) across
     `lambda in {0.5, 1.0, 2.0, 6.0}` (`N=30/rate x 4 rates x 2 seeds = 240 reqs/mode`),
     logging BOTH `first_gen_token_ttft_ms` (`completion_tokens >= 1 or bool(text)`) AND
     `first_visible_text_ttft_ms` (`bool(text)` strictly non-empty text SSE chunk), plus
     per-request cryptographic SHA-256[:16] digests (`old_prompt_sha16`, `e_old_sha16`,
     `e_new_sha16`, `target_prompt_sha16`, `e_new_head_ids`).
   - Also runs the identical 5-item x 4-turn `(+48, -32, 0, +16)` incremental chain at `TP=1`
     to provide direct `TP=1 vs TP=2` request-by-request equivalence on variable-shift chains.
"""
import argparse
import concurrent.futures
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
from run_a800_g4_layer_ablation import build_gt_annotated_tasks
import run_mab_speed as sp
import run_memoryagentbench as mab
from run_stage2_audit_202 import pct_quantile
from run_stage2b_closure_a800 import NvidiaSmiSampler, start_sglang_server_tp
from transformers import AutoTokenizer


def sha16_ids(ids: list[int]) -> str:
    payload = ",".join(str(x) for x in ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def timed_request_dual_sse(port: int, data: dict, sched_t: float | None = None) -> dict:
    """Streaming HTTP client recording BOTH first generated token SSE arrival AND first
    strictly non-empty visible text SSE arrival (`len(txt) > 0`).
    """
    dispatch_t = time.perf_counter()
    origin_t = dispatch_t if sched_t is None else sched_t
    first_gen_tok_t = None
    first_vis_txt_t = None
    first_gen_had_vis_txt = False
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
            now_t = time.perf_counter()
            if first_gen_tok_t is None and (bool(txt) or ctok >= 1):
                first_gen_tok_t = now_t
                first_gen_had_vis_txt = bool(txt)
            if first_vis_txt_t is None and len(txt) > 0:
                first_vis_txt_t = now_t
            last = chunk
    end_t = time.perf_counter()
    assert last is not None, "Empty SSE response"
    ft_tok = first_gen_tok_t if first_gen_tok_t is not None else end_t
    ft_txt = first_vis_txt_t if first_vis_txt_t is not None else end_t
    meta_last = last.get("meta_info") or {}
    fin = meta_last.get("finish_reason")
    fin_type = fin.get("type", str(fin)) if isinstance(fin, dict) else str(fin)
    comp_toks = int(meta_last.get("completion_tokens", 0))
    assert comp_toks >= 1, f"Expected >=1 completion_tokens, got {comp_toks}: {meta_last}"
    return dict(
        status="ok",
        finish_reason=fin_type,
        completion_tokens=comp_toks,
        first_sse_had_visible_text=first_gen_had_vis_txt,
        has_nonempty_final_text=len(last.get("text", "")) > 0,
        generated=last.get("text", ""),
        total_ttft_ms=1000.0 * (ft_tok - origin_t),
        first_visible_text_ttft_ms=1000.0 * (ft_txt - origin_t),
        vis_minus_gen_ttft_ms=1000.0 * (ft_txt - ft_tok),
        client_queue_ms=1000.0 * max(0.0, dispatch_t - origin_t),
        http_ttft_ms=1000.0 * (ft_tok - dispatch_t),
        e2e_ms=1000.0 * (end_t - origin_t),
        cached_tokens=int(meta_last.get("cached_tokens", 0)),
        prompt_tokens=len(data["input_ids"]),
    )


def build_exact_4turn_chain_edits(tok, row: dict) -> tuple[list[int], list[tuple[str, int, list[int]]]]:
    """Constructs Turn-0 `E_0` and 4 sequential edits `(E_1, E_2, E_3, E_4)` such that:
    - Alternating leading whitespace token guarantees `LCP(P+E_{t-1}+S, P+E_t+S) == len(P)` on every turn;
    - `len(E_1) - len(E_0) == +48`
    - `len(E_2) - len(E_1) == -32`
    - `len(E_3) - len(E_2) == 0` (non-empty content edit with exact 0 net token shift!)
    - `len(E_4) - len(E_3) == +16`
    """
    nl_ids = tok.encode("\n", add_special_tokens=False)
    sp_ids = tok.encode(" ", add_special_tokens=False)
    nl_tok = nl_ids[-1]
    sp_tok = sp_ids[-1] if sp_ids and sp_ids[-1] != nl_tok else (nl_tok + 1)
    assert nl_tok != sp_tok

    old_core = list(row["old"])
    new_core = list(row["new"])
    base_len = max(len(old_core), len(new_core)) + 8

    # Turn 0: starts with nl_tok, total length = base_len
    e0 = [nl_tok] + old_core + [nl_tok] * (base_len - 1 - len(old_core))
    assert len(e0) == base_len

    # Turn 1 (+48): starts with sp_tok, total length = base_len + 48
    e1 = [sp_tok] + new_core + [nl_tok] * (base_len + 48 - 1 - len(new_core))
    assert len(e1) - len(e0) == 48

    # Turn 2 (-32): starts with nl_tok, total length = base_len + 16
    e2 = [nl_tok] + new_core + [nl_tok] * (base_len + 16 - 1 - len(new_core))
    assert len(e2) - len(e1) == -32

    # Turn 3 (0): starts with sp_tok (and shifts padding internally), total length = base_len + 16
    e3 = [sp_tok, sp_tok] + new_core + [nl_tok] * (base_len + 16 - 2 - len(new_core))
    assert len(e3) - len(e2) == 0 and e3[0] != e2[0]

    # Turn 4 (+16): starts with nl_tok, total length = base_len + 32
    e4 = [nl_tok] + new_core + [nl_tok] * (base_len + 32 - 1 - len(new_core))
    assert len(e4) - len(e3) == 16 and e4[0] != e3[0]

    steps = [
        ("turn1_insert_plus48", 48, e1),
        ("turn2_delete_minus32", -32, e2),
        ("turn3_inplace_zero0", 0, e3),
        ("turn4_insert_plus16", 16, e4),
    ]
    return e0, steps


def parse_detailed_events(jsonl_path: Path) -> dict[str, dict]:
    by_rid = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        rid = ev.get("rid")
        if not rid:
            continue
        rec = by_rid.setdefault(rid, {"splice_spans": [], "prefill_tokens": 0, "transport_count": 0})
        et = ev.get("event")
        if et == "router_plan":
            for k in ("router_ms", "n_blocks", "n_hot", "hot_blocks", "max_sim", "max_diff", "e_old_len", "e_new_len"):
                if k in ev:
                    rec[k] = ev[k]
        elif et == "splice":
            rec["splice_spans"].append([int(ev.get("new_start", -1)), int(ev.get("tokens", 0)), int(ev.get("shift", 0))])
        elif et == "prefill":
            rec["prefill_tokens"] += int(ev.get("tokens", 0))
        elif et == "transport":
            rec["transport_count"] += 1
    return by_rid


def run_exact_variable_shift_chain_5x4(port: int, tok, cb_items: list[dict], tag_prefix: str) -> list[dict]:
    out_rows = []
    for item_idx, row in enumerate(cb_items[:5]):
        sp.flush_safe(port)
        e0, steps = build_exact_4turn_chain_edits(tok, row)
        prev_s = f"{tag_prefix}_i{item_idx}_s0"
        body0 = row["p"] + e0 + row["s"]
        prev_len = len(body0)
        timed_request_dual_sse(
            port,
            dict(
                input_ids=body0,
                extra_key=prev_s,
                rid=prev_s + "_o",
                stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ),
        )
        for t_i, (vname, exp_delta, e_ids) in enumerate(steps, 1):
            nxt_s = f"{tag_prefix}_i{item_idx}_s{t_i}"
            pref = row["p"] + e_ids
            body = pref + row["s"]
            assert len(body) - prev_len == exp_delta
            meta = dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15)
            if t_i < 4:
                meta["save_as"] = nxt_s
                meta["save_len"] = len(body)
            erid = encode_metadata(f"{tag_prefix}_i{item_idx}_t{t_i}", meta)
            o = timed_request_dual_sse(
                port,
                dict(
                    input_ids=body + row["q_ids"],
                    extra_key=prev_s,
                    rid=erid,
                    stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ),
            )
            em, f1 = gu.score_universal(o["generated"], row)
            out_rows.append(
                dict(
                    item_id=row["id"],
                    item_idx=item_idx,
                    turn=t_i,
                    edit_type=vname,
                    expected_shift=exp_delta,
                    prev_saved_tokens=prev_len,
                    cur_body_tokens=len(body),
                    erid=erid,
                    em=em,
                    f1=round(f1, 2),
                    ttft_ms=round(o["total_ttft_ms"], 1),
                    first_visible_text_ttft_ms=round(o["first_visible_text_ttft_ms"], 1),
                    completion_tokens=o["completion_tokens"],
                    target_prompt_sha16=sha16_ids(body + row["q_ids"]),
                )
            )
            prev_s = nxt_s
            prev_len = len(body)
    return out_rows


def run_tp2_exact_chain_mode(llama_model: str, qwen_model: str, gpus: str, port: int, out_dir: Path, smi: NvidiaSmiSampler) -> dict:
    models = [
        ("Llama-3.1-8B-Instruct", llama_model),
        ("Qwen3.5-9B", qwen_model),
    ]
    summary = {"tp_size": 2, "gpus": gpus, "expected_turn_shifts": [48, -32, 0, 16], "models": {}}
    for mname, mpath in models:
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        gt_tasks = build_gt_annotated_tasks(tok, 256)
        tag = f"s2c_tp2_chain_{mname}"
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
            # 1 explicit warmup request (disclosed separately)
            w = gt_tasks["cb_stale"][0]
            timed_request_dual_sse(port, dict(input_ids=w["p"] + w["old"] + w["s"], extra_key="wu_c", rid="wu_c_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
            erw = encode_metadata("wu_c_e", dict(suffix_start=len(w["p"] + w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15))
            timed_request_dual_sse(port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], extra_key="wu_c", rid=erw, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            rows_20 = run_exact_variable_shift_chain_5x4(port, tok, gt_tasks["cb_stale"], f"tp2c_{mname}")
        finally:
            mab.stop_server(proc, logf, gpus)
            time.sleep(2)

        ev0 = parse_detailed_events(out_dir / f"{tag}.jsonl")
        ev1 = parse_detailed_events(out_dir / f"{tag}.rank1.jsonl")
        verified_turns = 0
        rank_span_matches = 0
        for r in rows_20:
            erid = r["erid"]
            d0 = ev0[erid]
            d1 = ev1[erid]
            obs_ediff = int(d0["e_new_len"]) - int(d0["e_old_len"])
            assert obs_ediff == r["expected_shift"], f"e_diff mismatch on {erid}: {obs_ediff} != {r['expected_shift']}"
            assert d0["splice_spans"], f"Expected >=1 splice span on {erid}"
            assert all(sp_i[2] == r["expected_shift"] for sp_i in d0["splice_spans"]), f"Splice shift mismatch: {d0['splice_spans']}"
            assert d0["hot_blocks"] == d1["hot_blocks"], f"Rank hot_blocks mismatch on {erid}"
            assert d0["splice_spans"] == d1["splice_spans"], f"Rank splice_spans mismatch on {erid}"
            r["observed_e_len_diff"] = obs_ediff
            r["hot_blocks_rank0"] = d0["hot_blocks"]
            r["splice_spans_rank0"] = d0["splice_spans"]
            r["rank0_eq_rank1_exact_spans"] = True
            verified_turns += 1
            rank_span_matches += 1

        (out_dir / f"rows_tp2_exact_chain_{mname}.json").write_text(json.dumps(rows_20, indent=2))
        by_turn_em = {
            f"turn{t}": round(statistics.mean(x["em"] for x in rows_20 if x["turn"] == t), 2)
            for t in (1, 2, 3, 4)
        }
        summary["models"][mname] = dict(
            n_items=5,
            n_chained_turns=len(rows_20),
            n_warmup_routed=1,
            verified_exact_shift_turns=verified_turns,
            rank0_rank1_exact_span_consensus=f"{rank_span_matches}/{len(rows_20)}",
            overall_em=round(statistics.mean(x["em"] for x in rows_20), 2),
            by_turn_em=by_turn_em,
            med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rows_20), 1),
        )
        print(f"[STAGE-2C TP=2 EXACT (+48,-32,0,+16) VERIFIED | {mname}] {summary['models'][mname]}", flush=True)

    (out_dir / "summary_tp2_exact_chain.json").write_text(json.dumps(summary, indent=2))
    return summary


def mutate_edit_tokens(base_new: list[int], q_idx: int, req_idx: int, seed_tag: int = 0) -> list[int]:
    e_mut = list(base_new)
    wave = seed_tag * 10000 + (q_idx + 1) * 1000 + req_idx
    if len(e_mut) >= 2:
        e_mut[0] = ((e_mut[0] + wave * 31) % 20000) + 200
        e_mut[1] = ((e_mut[1] + wave * 17) % 20000) + 200
    elif e_mut:
        e_mut[0] = ((e_mut[0] + wave * 31) % 20000) + 200
    else:
        e_mut = [((wave * 31) % 20000) + 200]
    return e_mut


def export_seed2026_digests(items_16: list[dict], out_dir: Path, qps_list=(0.5, 1.0, 2.0, 4.0, 6.0), n_reqs: int = 60) -> dict:
    """Reconstructs deterministic SHA-256[:16] digests for all 300 seed-202600 requests."""
    digests = {}
    all_target_hashes = set()
    for q_idx, qps in enumerate(qps_list):
        rate_rows = []
        for req_idx in range(n_reqs):
            row = items_16[req_idx % len(items_16)]
            e_mut = mutate_edit_tokens(row["new"], q_idx, req_idx, seed_tag=0)
            old_full = row["p"] + row["old"] + row["s"]
            target_full = row["p"] + e_mut + row["s"] + row["q_ids"]
            th = sha16_ids(target_full)
            all_target_hashes.add(th)
            rate_rows.append(
                dict(
                    req_idx=req_idx,
                    session_idx=req_idx % len(items_16),
                    p_len=len(row["p"]),
                    e_old_len=len(row["old"]),
                    e_new_len=len(e_mut),
                    prompt_tokens=len(target_full),
                    old_prompt_sha16=sha16_ids(old_full),
                    e_old_sha16=sha16_ids(row["old"]),
                    e_new_sha16=sha16_ids(e_mut),
                    target_prompt_sha16=th,
                    e_new_head_ids=e_mut[:4],
                )
            )
        digests[str(qps)] = rate_rows
    out_meta = {
        "total_requests": len(qps_list) * n_reqs,
        "unique_target_prompt_hashes": len(all_target_hashes),
        "rates": digests,
    }
    assert out_meta["unique_target_prompt_hashes"] == out_meta["total_requests"]
    (out_dir / "seed2026_input_digests_300.json").write_text(json.dumps(out_meta, indent=2))
    return {"total_requests": out_meta["total_requests"], "unique_target_prompt_hashes": out_meta["unique_target_prompt_hashes"]}


def run_openloop_one_seed(
    port: int,
    gpus: str,
    items_16: list[dict],
    mode: str,
    seed_base: int,
    seed_tag: int,
    smi: NvidiaSmiSampler,
    qps_list=(0.5, 1.0, 2.0, 6.0),
    n_reqs: int = 30,
) -> tuple[dict, dict]:
    sp.flush_safe(port)
    sess_keys = []
    smi.set_phase(f"{mode}_seed{seed_base}_prewarm")
    for i, row in enumerate(items_16):
        sk = f"s2c_{mode}_{seed_base}_s{i}"
        sess_keys.append(sk)
        req_body = dict(
            input_ids=row["p"] + row["old"] + row["s"],
            rid=sk + "_o",
            stream=True,
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        )
        if mode != "live_stock_radix":
            req_body["extra_key"] = sk
        timed_request_dual_sse(port, req_body)

    summary_rates = {}
    req_logs = {}
    for q_idx, qps in enumerate(qps_list):
        smi.set_phase(f"{mode}_seed{seed_base}_qps{qps}")
        rng = random.Random(seed_base + int(round(qps * 100)))
        offsets = []
        acc = 0.0
        for _ in range(n_reqs):
            acc += rng.expovariate(qps)
            offsets.append(acc)
        t_shift = offsets[0]
        offsets = [x - t_shift for x in offsets]

        def _send(req_idx: int, sched_t: float):
            row = items_16[req_idx % len(items_16)]
            e_mut = mutate_edit_tokens(row["new"], q_idx, req_idx, seed_tag=seed_tag)
            pref = row["p"] + e_mut
            full_ids = pref + row["s"] + row["q_ids"]
            old_ids = row["p"] + row["old"] + row["s"]
            if mode == "live_stock_radix":
                o = timed_request_dual_sse(
                    port,
                    dict(
                        input_ids=full_ids,
                        rid=f"s2c_stkr_{seed_base}_{qps}_{req_idx}",
                        stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=16, ignore_eos=True),
                    ),
                    sched_t=sched_t,
                )
                assert o["cached_tokens"] <= len(row["p"]) + 2
            else:
                sk = sess_keys[req_idx % len(items_16)]
                erid = encode_metadata(
                    f"s2c_zpa_{seed_base}_{qps}_{req_idx}",
                    dict(suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=[], top_frac=0.15),
                )
                o = timed_request_dual_sse(
                    port,
                    dict(
                        input_ids=full_ids,
                        extra_key=sk,
                        rid=erid,
                        stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=16, ignore_eos=True),
                    ),
                    sched_t=sched_t,
                )
            return dict(
                req_idx=req_idx,
                session_idx=req_idx % len(items_16),
                status=o["status"],
                finish_reason=o["finish_reason"],
                completion_tokens=o["completion_tokens"],
                first_sse_had_visible_text=o["first_sse_had_visible_text"],
                has_nonempty_final_text=o["has_nonempty_final_text"],
                generated_preview=o["generated"][:32],
                sched_offset_s=round(offsets[req_idx], 4),
                total_ttft_ms=round(o["total_ttft_ms"], 1),
                first_visible_text_ttft_ms=round(o["first_visible_text_ttft_ms"], 1),
                vis_minus_gen_ttft_ms=round(o["vis_minus_gen_ttft_ms"], 2),
                client_queue_ms=round(o["client_queue_ms"], 2),
                http_ttft_ms=round(o["http_ttft_ms"], 1),
                e2e_ms=round(o["e2e_ms"], 1),
                cached_tokens=o["cached_tokens"],
                p_len=len(row["p"]),
                prompt_tokens=o["prompt_tokens"],
                old_prompt_sha16=sha16_ids(old_ids),
                e_old_sha16=sha16_ids(row["old"]),
                e_new_sha16=sha16_ids(e_mut),
                target_prompt_sha16=sha16_ids(full_ids),
                e_new_head_ids=e_mut[:4],
            )

        t0_wall = time.perf_counter()
        futs = []
        peak_hbm = int(max(mab.gpu_mem(str(gpus))))
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
            for r_i, off_s in enumerate(offsets):
                target = t0_wall + off_s
                now = time.perf_counter()
                if target > now:
                    time.sleep(target - now)
                futs.append(ex.submit(_send, r_i, target))
            outs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0_wall
        peak_hbm = max(peak_hbm, int(max(mab.gpu_mem(str(gpus)))))

        tot_gen = sorted(o["total_ttft_ms"] for o in outs)
        tot_vis = sorted(o["first_visible_text_ttft_ms"] for o in outs)
        vis_diffs = [o["vis_minus_gen_ttft_ms"] for o in outs]
        slo_ok = sum(1 for v in tot_gen if v <= 2000.0)
        sub100 = sum(1 for v in tot_gen if v < 100.0)
        vis_on_first = sum(1 for o in outs if o["first_sse_had_visible_text"])
        uniq_hashes = len({o["target_prompt_sha16"] for o in outs})
        assert uniq_hashes == n_reqs

        summary_rates[str(qps)] = dict(
            qps_target=qps,
            seed_base=seed_base,
            n_reqs=n_reqs,
            n_succeeded_16tok=sum(1 for o in outs if o["status"] == "ok" and o["completion_tokens"] >= 16),
            n_sub_100ms=sub100,
            unique_target_prompt_hashes=uniq_hashes,
            first_sse_visible_text_count=vis_on_first,
            achieved_rps=round(n_reqs / max(0.01, wall_s), 2),
            slo_2s_pass_pct=round(100.0 * slo_ok / n_reqs, 1),
            min_total_ttft_ms=round(tot_gen[0], 1),
            p50_total_ttft_ms=round(pct_quantile(tot_gen, 0.50), 1),
            p99_total_ttft_ms=round(pct_quantile(tot_gen, 0.99), 1),
            p50_first_visible_text_ttft_ms=round(pct_quantile(tot_vis, 0.50), 1),
            p99_first_visible_text_ttft_ms=round(pct_quantile(tot_vis, 0.99), 1),
            med_vis_minus_gen_ms=round(statistics.median(vis_diffs), 2),
            max_vis_minus_gen_ms=round(max(vis_diffs), 2),
            mean_cached_tokens=round(statistics.mean(o["cached_tokens"] for o in outs), 1),
            peak_gpu_hbm_mib=peak_hbm,
        )
        req_logs[str(qps)] = outs
        print(
            f"  [Seed={seed_base} QPS={qps:3.1f} | {mode:16s}] rps={summary_rates[str(qps)]['achieved_rps']:4.2f} "
            f"| P50_gen/vis={summary_rates[str(qps)]['p50_total_ttft_ms']:.1f}/{summary_rates[str(qps)]['p50_first_visible_text_ttft_ms']:.1f}ms "
            f"| SLO<2s={summary_rates[str(qps)]['slo_2s_pass_pct']:.1f}% | sub100={sub100} | vis1st={vis_on_first}/{n_reqs}",
            flush=True,
        )
    return summary_rates, req_logs


def run_openloop_multiseed_mode(model_path: str, gpus: str, port: int, out_dir: Path, smi: NvidiaSmiSampler) -> dict:
    mname = Path(model_path).name
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    gt_tasks = build_gt_annotated_tasks(tok, 256)
    items_16 = (gt_tasks["m1m2"][:8] + gt_tasks["cb_stale"][:8])[:16]

    digest_info = export_seed2026_digests(gt_tasks["m1m2"][:16], out_dir)
    summary = {
        "model": mname,
        "gpus": gpus,
        "seed2026_digest_verification": digest_info,
        "multiseed_openloop": {"live_stock_radix": {}, "agentkv_zpak": {}},
    }

    # 1. Stock + RadixCache across seeds 202700, 202800
    proc, logf = start_sglang_server_tp(
        model_path, gpus, port, f"s2c_{mname}_stock", out_dir,
        enabled=False, extra_env={}, tp_size=1, mem_frac=0.72, max_reqs=16, enable_radix=True,
    )
    try:
        all_stk_logs = {}
        for s_tag, s_base in [(1, 202700), (2, 202800)]:
            sr, rl = run_openloop_one_seed(port, gpus, items_16, "live_stock_radix", s_base, s_tag, smi)
            summary["multiseed_openloop"]["live_stock_radix"][str(s_base)] = sr
            all_stk_logs[str(s_base)] = rl
        (out_dir / "rows_multiseed_openloop_stock_radix.json").write_text(json.dumps(all_stk_logs, indent=2))
    finally:
        mab.stop_server(proc, logf, gpus)
        time.sleep(2)

    # 2. AgentKV (pinned_cpu, stride=256, ZPA:k_batch) across seeds 202700, 202800 + TP=1 5x4 exact chain
    tag = f"s2c_{mname}_zpak"
    xenv = {
        "AGENTKV_STRIDE": "256",
        "AGENTKV_SIDE_DEVICE": "pinned_cpu",
        "AGENTKV_SIDE_SESSIONS": "18",
        "AGENTKV_TRANSPORT_MODE": "none",
        "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
        "AGENTKV_ROUTER_TOP_FRAC": "0.15",
    }
    proc, logf = start_sglang_server_tp(
        model_path, gpus, port, tag, out_dir,
        enabled=True, extra_env=xenv, tp_size=1, mem_frac=0.72, max_reqs=16, enable_radix=False,
    )
    try:
        all_akv_logs = {}
        for s_tag, s_base in [(1, 202700), (2, 202800)]:
            sr, rl = run_openloop_one_seed(port, gpus, items_16, "agentkv_zpak", s_base, s_tag, smi)
            summary["multiseed_openloop"]["agentkv_zpak"][str(s_base)] = sr
            all_akv_logs[str(s_base)] = rl
        (out_dir / "rows_multiseed_openloop_agentkv_zpak.json").write_text(json.dumps(all_akv_logs, indent=2))

        smi.set_phase(f"{tag}_tp1_exact_chain_5x4")
        rows_tp1 = run_exact_variable_shift_chain_5x4(port, tok, gt_tasks["cb_stale"], f"tp1c_{mname}")
    finally:
        mab.stop_server(proc, logf, gpus)
        time.sleep(2)

    ev_tp1 = parse_detailed_events(out_dir / f"{tag}.jsonl")
    for r in rows_tp1:
        d = ev_tp1[r["erid"]]
        obs_ediff = int(d["e_new_len"]) - int(d["e_old_len"])
        assert obs_ediff == r["expected_shift"]
        assert all(sp_i[2] == r["expected_shift"] for sp_i in d["splice_spans"])
        r["observed_e_len_diff"] = obs_ediff
        r["hot_blocks_tp1"] = d["hot_blocks"]
        r["splice_spans_tp1"] = d["splice_spans"]

    (out_dir / f"rows_tp1_exact_chain_{mname}.json").write_text(json.dumps(rows_tp1, indent=2))
    summary["tp1_exact_chain_5x4"] = dict(
        n_items=5,
        n_chained_turns=len(rows_tp1),
        overall_em=round(statistics.mean(x["em"] for x in rows_tp1), 2),
        med_ttft_ms=round(statistics.median(x["ttft_ms"] for x in rows_tp1), 1),
    )
    (out_dir / "summary_stage2c.json").write_text(json.dumps(summary, indent=2))
    print(f"[STAGE-2C MULTISEED + TP=1 CHAIN DONE | {mname}] {summary['tp1_exact_chain_5x4']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tp2_exact_chain", "openloop_multiseed"], required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--llama-model", default=os.environ.get("AGENTKV_LLAMA31_8B_PATH", "models/Llama-3.1-8B-Instruct"))
    ap.add_argument("--qwen-model", default=os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B"))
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
        if args.mode == "tp2_exact_chain":
            run_tp2_exact_chain_mode(args.llama_model, args.qwen_model, args.gpus, args.port, out_dir, smi)
        else:
            assert args.model_path, "--model-path required for openloop_multiseed"
            run_openloop_multiseed_mode(args.model_path, args.gpus, args.port, out_dir, smi)
    finally:
        smi.set_phase("teardown_idle")
        smi.stop()


if __name__ == "__main__":
    main()
