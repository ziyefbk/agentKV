# SPDX-License-Identifier: Apache-2.0
"""Fair isolated GPU-side speed + accuracy benchmark on official MemoryAgentBench Conflict_Resolution (ICLR 2026).
Measures true Turn-0 capture latency (old_turn_ms), Turn-1 TTFT (first streamed token), Turn-1 E2E,
and exact EM/F1 across:
  1. append_only_radix  (RadixCache ON, full history hit — theoretical append-only upper bound)
  2. live_stock_radix   (RadixCache ON, prefix P hits, recomputes E_new + S + Q — strictest stock baseline)
  3. live_scr           (AgentKV 0% repair, GPU side-store)
  4. live_agentkv       (AgentKV entity_1hop sparse repair, GPU side-store)
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]
from agentkv.planner import encode_metadata
import run_memoryagentbench as mab


def flush_safe(port):
    for _ in range(40):
        try:
            with mab.http(port, "flush_cache", {}):
                return
        except Exception:
            time.sleep(0.05)


def timed_request(port, data):
    start = time.perf_counter()
    first_t = None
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
            if first_t is None:
                first_t = time.perf_counter()
            last = chunk
    end = time.perf_counter()
    assert last is not None
    ttft_ms = 1000.0 * ((first_t if first_t is not None else end) - start)
    e2e_ms = 1000.0 * (end - start)
    return dict(
        generated=last.get("text", ""),
        ttft_ms=ttft_ms,
        e2e_ms=e2e_ms,
        prompt_tokens=len(data["input_ids"]),
    )


def stop_server_safe(proc, logf, gpus):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    logf.close()
    for _ in range(150):
        if all(m <= 16 for m in mab.gpu_mem(gpus)):
            break
        time.sleep(0.2)


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def main():
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--gpus", default="4")
    p.add_argument("--port", type=int, default=31510)
    p.add_argument("--mem-fraction-static", type=float, default=0.78)
    p.add_argument("--side-device", default="gpu")
    p.add_argument("--transport-mode", default="meanfield")
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--rows", default="0,4,1,5")
    p.add_argument("--per-split", type=int, default=50)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    table = pq.read_table(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/memoryagentbench/Conflict_Resolution.parquet").to_pylist()
    splits = []
    for ri in [int(x) for x in args.rows.split(",")]:
        raw_ids, items = mab.build_split_items(table[ri], tok)
        items = items[:args.per_split]
        src = table[ri]["metadata"]["source"]
        ltok = statistics.mean(len(x["p"]) + len(x["new"]) + len(x["s"]) for x in items)
        ptok = statistics.mean(len(x["p"]) for x in items)
        stok = statistics.mean(len(x["s"]) for x in items)
        print(f"Prepared {src}: n={len(items)}, raw_tok={len(raw_ids)}, live_tok={ltok:.0f} (P={ptok:.0f}, S={stok:.0f})", flush=True)
        splits.append((src, raw_ids, items))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = {}

    # 1. Append-Only + Native RadixCache (per-split Turn 0 caches raw_ids; Turn 1 hits 100% raw_ids)
    proc, logf = mab.start_server(args, False, 0, "append_only_radix", out_dir, enable_radix=True)
    try:
        rows_out = []
        # Warmup
        flush_safe(args.port)
        timed_request(args.port, dict(input_ids=splits[0][1][:1024], rid="wu0", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2)))
        for src, raw_ids, items in splits:
            flush_safe(args.port)
            t0_res = timed_request(args.port, dict(
                input_ids=raw_ids, rid=f"app_t0_{src}", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
            for row in items:
                res = timed_request(args.port, dict(
                    input_ids=raw_ids + row["q_ids"], rid="app_" + row["id"], stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))
                em, f1 = mab.score_qa(res["generated"], row["answers"])
                rows_out.append(dict(
                    id=row["id"], split=src, em=em, f1=round(f1, 2),
                    old_turn_ms=round(t0_res["ttft_ms"], 2),
                    ttft_ms=round(res["ttft_ms"], 2), e2e_ms=round(res["e2e_ms"], 2),
                    repair_tokens=0, prompt_tokens=res["prompt_tokens"],
                ))
            sub = [r for r in rows_out if r["split"] == src]
            print(f"[append_only_radix] {src}: EM={statistics.mean(r['em'] for r in sub):.1f}% med_TTFT={statistics.median(r['ttft_ms'] for r in sub):.1f}ms", flush=True)
        all_res["append_only_radix"] = rows_out
        (out_dir / "results_append_only_radix.json").write_text(json.dumps(rows_out, indent=2))
    finally:
        stop_server_safe(proc, logf, args.gpus)

    # 2. Live Stock + Native RadixCache (per-item Turn 0 caches P+E_old+S; Turn 1 hits P, recomputes E_new+S+Q)
    proc, logf = mab.start_server(args, False, 0, "live_stock_radix", out_dir, enable_radix=True)
    try:
        rows_out = []
        # Warmup 2 pairs
        for wi in range(2):
            flush_safe(args.port)
            w = splits[0][2][wi]
            timed_request(args.port, dict(input_ids=w["p"] + w["old"] + w["s"], rid=f"wu_st_o_{wi}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
            timed_request(args.port, dict(input_ids=w["p"] + w["new"] + w["s"] + w["q_ids"], rid=f"wu_st_n_{wi}", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))
        for src, _, items in splits:
            for row in items:
                flush_safe(args.port)
                t0_res = timed_request(args.port, dict(
                    input_ids=row["p"] + row["old"] + row["s"], rid="st_o_" + row["id"], stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                ))
                res = timed_request(args.port, dict(
                    input_ids=row["p"] + row["new"] + row["s"] + row["q_ids"], rid="st_n_" + row["id"], stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))
                em, f1 = mab.score_qa(res["generated"], row["answers"])
                rows_out.append(dict(
                    id=row["id"], split=src, em=em, f1=round(f1, 2),
                    old_turn_ms=round(t0_res["ttft_ms"], 2),
                    ttft_ms=round(res["ttft_ms"], 2), e2e_ms=round(res["e2e_ms"], 2),
                    repair_tokens=len(row["s"]), prompt_tokens=res["prompt_tokens"],
                    suffix_tokens=len(row["s"]), prefix_tokens=len(row["p"]),
                ))
            sub = [r for r in rows_out if r["split"] == src]
            print(f"[live_stock_radix ] {src}: EM={statistics.mean(r['em'] for r in sub):.1f}% med_old={statistics.median(r['old_turn_ms'] for r in sub):.1f}ms med_TTFT={statistics.median(r['ttft_ms'] for r in sub):.1f}ms", flush=True)
        all_res["live_stock_radix"] = rows_out
        (out_dir / "results_live_stock_radix.json").write_text(json.dumps(rows_out, indent=2))
    finally:
        stop_server_safe(proc, logf, args.gpus)

    # 3. Live SCR & 4. Live AgentKV (GPU side-store, isolated)
    mode_groups = [("live_scr", 0, ["live_scr"]), ("live_agentkv", args.horizon, ["live_agentkv"])]
    for gtag, h, sub_modes in mode_groups:
        proc, logf = mab.start_server(args, True, h, gtag, out_dir, enable_radix=False)
        try:
            # Warmup 2 pairs
            for wi in range(2):
                flush_safe(args.port)
                w = splits[0][2][wi]
                sess = f"wu_{gtag}_{wi}"
                timed_request(args.port, dict(input_ids=w["p"] + w["old"] + w["s"], extra_key=sess, rid=sess + "_o", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
                pref = w["p"] + w["new"]
                erid = encode_metadata(sess + "_e", dict(suffix_start=len(pref), suffix_length=len(w["s"]), repair_token_spans=[] if gtag == "live_scr" else w["agentkv_spans"]))
                timed_request(args.port, dict(input_ids=pref + w["s"] + w["q_ids"], extra_key=sess, rid=erid, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            for mode in sub_modes:
                rows_out = []
                for src, _, items in splits:
                    for row in items:
                        flush_safe(args.port)
                        sess = f"mabs_{mode}_" + row["id"]
                        t0_res = timed_request(args.port, dict(
                            input_ids=row["p"] + row["old"] + row["s"], extra_key=sess, rid=sess + "_o", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                        ))
                        pref = row["p"] + row["new"]
                        spans = [] if mode == "live_scr" else row["agentkv_spans"]
                        erid = encode_metadata(sess + "_e", dict(
                            suffix_start=len(pref), suffix_length=len(row["s"]), repair_token_spans=spans,
                        ))
                        res = timed_request(args.port, dict(
                            input_ids=pref + row["s"] + row["q_ids"], extra_key=sess, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=32),
                        ))
                        em, f1 = mab.score_qa(res["generated"], row["answers"])
                        rows_out.append(dict(
                            id=row["id"], split=src, em=em, f1=round(f1, 2),
                            old_turn_ms=round(t0_res["ttft_ms"], 2),
                            ttft_ms=round(res["ttft_ms"], 2), e2e_ms=round(res["e2e_ms"], 2),
                            repair_tokens=sum(b - a for a, b in spans),
                            prompt_tokens=res["prompt_tokens"], suffix_tokens=len(row["s"]),
                        ))
                    sub = [r for r in rows_out if r["split"] == src]
                    st_med = statistics.median(r["ttft_ms"] for r in all_res["live_stock_radix"] if r["split"] == src)
                    m_med = statistics.median(r["ttft_ms"] for r in sub)
                    print(f"[{mode:17s}] {src}: EM={statistics.mean(r['em'] for r in sub):.1f}% med_old={statistics.median(r['old_turn_ms'] for r in sub):.1f}ms med_TTFT={m_med:.1f}ms ({st_med/m_med:.2f}x vs Stock+Radix)", flush=True)
                all_res[mode] = rows_out
                (out_dir / f"results_{mode}.json").write_text(json.dumps(rows_out, indent=2))
        finally:
            stop_server_safe(proc, logf, args.gpus)

    # Aggregate summary by split, 6k_all, 32k_all, and ALL
    summary = {}
    groups = [(src, {src}) for src, _, _ in splits] + [
        ("ALL_6K", {"factconsolidation_mh_6k", "factconsolidation_sh_6k"}),
        ("ALL_32K", {"factconsolidation_mh_32k", "factconsolidation_sh_32k"}),
        ("ALL", {src for src, _, _ in splits}),
    ]
    for gname, sset in groups:
        summary[gname] = {}
        st_sub = [r for r in all_res["live_stock_radix"] if r["split"] in sset]
        st_med = statistics.median(r["ttft_ms"] for r in st_sub)
        st_old = statistics.median(r["old_turn_ms"] for r in st_sub)
        st_e2e = statistics.median(r["e2e_ms"] for r in st_sub)
        for mode, rows in all_res.items():
            sub = [r for r in rows if r["split"] in sset]
            m_med = statistics.median(r["ttft_ms"] for r in sub)
            m_old = statistics.median(r["old_turn_ms"] for r in sub)
            m_e2e = statistics.median(r["e2e_ms"] for r in sub)
            summary[gname][mode] = dict(
                n=len(sub),
                em=round(statistics.mean(r["em"] for r in sub), 2),
                f1=round(statistics.mean(r["f1"] for r in sub), 2),
                med_old_ms=round(m_old, 1),
                old_overhead_pct=round(100.0 * (m_old / st_old - 1.0), 1),
                med_ttft_ms=round(m_med, 1),
                p90_ttft_ms=round(pct([r["ttft_ms"] for r in sub], 90), 1),
                ttft_speedup=round(st_med / m_med, 2),
                med_e2e_ms=round(m_e2e, 1),
                e2e_speedup=round(st_e2e / m_e2e, 2),
                mean_repair_tok=round(statistics.mean(r["repair_tokens"] for r in sub), 1),
            )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MAB SPEED+ACC SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
