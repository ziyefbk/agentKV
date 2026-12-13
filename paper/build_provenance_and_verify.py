#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-source-of-truth provenance builder and statistical verifier for AgentKV.

Reads ONLY committed files under `results/`, computes every derived statistic
(macro-EM, geometric-mean speedup, realized recompute fraction, GT hop-block recall
from request-level `hot_blocks` + `gt_hop_annotations.json`, and 10,000-trial
seeded Monte Carlo paired sign-flip permutation p-values + bootstrap 95% CIs across
all 3,729 public evaluations), and writes `results/provenance_master.json`.

All figure generators and manuscript self-audit tests read `provenance_master.json`
so zero hand-typed or cross-batch mismatched numbers can ever enter tables or figures.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PR = RES / "per_request"


def load_json(rel_path: str):
    p = RES / rel_path
    assert p.exists(), f"Missing committed provenance file: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def sha16(rel_path: str) -> str:
    p = RES / rel_path
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def geomean(vals: list[float]) -> float:
    assert vals and all(v > 0 for v in vals), vals
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def mc_paired_sign_flip_p(diffs: list[float], n_trials: int = 10000, seed: int = 2026) -> float:
    """One-sided Monte Carlo paired sign-flip permutation p-value for H1: mean(diffs) > 0."""
    obs = sum(diffs)
    if obs <= 0:
        return 1.0
    nz = [d for d in diffs if d != 0.0]
    if not nz:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_trials):
        s = sum(d if rng.getrandbits(1) else -d for d in nz)
        if s >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_trials + 1)


def bootstrap_ci95(diffs: list[float], n_boot: int = 2000, seed: int = 2027) -> tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return (round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot)], 3))


def audit_gt_hop_recall_from_requests(gt_all_models: dict, model_name: str, req_jsonl_rel: str) -> dict:
    gt_m1 = {it["id"]: it for it in gt_all_models[model_name]["m1m2"] if str(it["panel"]).startswith("M1")}
    recs_all, recs_caller, recs_far, hits1 = [], [], [], []
    matched_ids = set()
    p = RES / req_jsonl_rel
    for line in p.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if "hot_blocks" not in d:
            continue
        base_rid = str(d["rid"]).split(":agentkv:", 1)[0]
        for iid, it in gt_m1.items():
            if iid in matched_ids:
                continue
            if base_rid.endswith(f"_{iid}_e") or f"_{iid}_" in base_rid or base_rid.endswith(f"_{iid}"):
                matched_ids.add(iid)
                hot = set(d["hot_blocks"])
                ga = set(it["gt_all"])
                gc = set(it["gt_caller"])
                gf = {b for b in ga if b >= 15}
                if ga:
                    inter = len(ga & hot)
                    hits1.append(100.0 if inter >= 1 else 0.0)
                    recs_all.append(100.0 * inter / len(ga))
                if gc:
                    recs_caller.append(100.0 * len(gc & hot) / len(gc))
                if gf:
                    recs_far.append(100.0 * len(gf & hot) / len(gf))
                break
    assert len(matched_ids) == 20, f"Expected 20 M1 items in {req_jsonl_rel}, matched {len(matched_ids)}"
    return {
        "n_m1": len(matched_ids),
        "hit1_pct": round(statistics.mean(hits1), 1),
        "all_hop_recall_pct": round(statistics.mean(recs_all), 1),
        "caller_2hop_recall_pct": round(statistics.mean(recs_caller), 1),
        "far_4k_recall_pct": round(statistics.mean(recs_far), 1),
        "source_requests_jsonl": req_jsonl_rel,
        "sha256_16": sha16(req_jsonl_rel),
    }


def build_table2_unified() -> dict:
    j0 = load_json("a100_complete/g4_dense8b_scr_rho/summary_g4_dense8b.json")
    j1 = load_json("a100_complete/g5_hybrid9b_rho_qps/summary_g5_hybrid9b.json")
    j2 = load_json("a100_complete/g6_dense8b_lb_qps/summary_longbench.json")["longbench"]
    j3 = load_json("a100_complete/g7_hybrid9b_lb/summary_longbench.json")["longbench"]
    j7 = load_json("a800_final/summary_llama31.json")["tasks"]
    j8 = load_json("a800_final/summary_qwen27b.json")["tasks"]
    sh8 = load_json("per_request/a100_202/agentkv_sglang/results_202_live_pdrc/dense_8b/summary.json")
    sh9 = load_json("per_request/a100_202/agentkv_sglang/results_202_live_pdrc/hybrid_9b_g5/summary.json")

    # 1. Qwen3-8B (A100-40GB)
    q8_stk_macro = round((j0["live_stock"]["m1m2"]["em"] + j0["live_stock"]["cb_stale"]["em"] + j0["live_stock"]["lme_ms"]["em"]) / 3.0, 2)
    q8_z15_m1m2 = j0["rho_curve"]["m1m2"]["0.15"]
    q8_z15_cb = j0["rho_curve"]["cb_stale"]["0.15"]
    q8_z15_lme = j0["rho_curve"]["lme_ms"]["0.15"]
    q8_z15_macro = round((q8_z15_m1m2["em"] + q8_z15_cb["em"] + q8_z15_lme["em"]) / 3.0, 2)
    q8_z15_spds = [
        q8_z15_m1m2["ttft_speedup"], q8_z15_cb["ttft_speedup"], q8_z15_lme["ttft_speedup"],
        j2["2wikimqa"]["agentkv_zpak"]["ttft_speedup"], j2["musique"]["agentkv_zpak"]["ttft_speedup"], j2["repobench-p"]["agentkv_zpak"]["ttft_speedup"],
    ]
    q8_scr_spds = [
        j0["rho_curve"]["m1m2"]["0.00"]["ttft_speedup"], j0["rho_curve"]["cb_stale"]["0.00"]["ttft_speedup"], j0["rho_curve"]["lme_ms"]["0.00"]["ttft_speedup"],
        j2["2wikimqa"]["live_scr"]["ttft_speedup"], j2["musique"]["live_scr"]["ttft_speedup"], j2["repobench-p"]["live_scr"]["ttft_speedup"],
    ]
    q8_shf_spds = [
        sh8["m1m2"]["live_agentkvshift"]["ttft_speedup"], sh8["cb_stale"]["live_agentkvshift"]["ttft_speedup"], sh8["lme_ms"]["live_agentkvshift"]["ttft_speedup"],
        j2["2wikimqa"]["live_agentkvshift"]["ttft_speedup"], j2["musique"]["live_agentkvshift"]["ttft_speedup"], j2["repobench-p"]["live_agentkvshift"]["ttft_speedup"],
    ]

    # 2. Llama-3.1-8B-Instruct (A800-80GB, pinned_cpu, stride=256)
    l3_suites = ["m1m2", "cb_stale", "lme_ms", "2wikimqa", "musique", "repobench-p"]
    l3_scr_spds = [j7[s]["live_scr"]["ttft_speedup"] for s in l3_suites]
    l3_shf_spds = [j7[s]["live_agentkvshift"]["ttft_speedup"] for s in l3_suites]
    l3_z15_spds = [j7[s]["zpa_k"]["ttft_speedup"] for s in l3_suites]

    # 3. Qwen3.5-9B (A100-40GB, pinned_cpu, stride=256, gdn_none)
    q9_stk_macro = round((j1["live_stock"]["m1m2"]["em"] + j1["live_stock"]["cb_stale"]["em"] + j1["live_stock"]["lme_ms"]["em"]) / 3.0, 2)
    q9_z15_m1m2 = j1["rho_curve"]["m1m2"]["0.15"]
    q9_z15_cb = j1["rho_curve"]["cb_stale"]["0.15"]
    q9_z15_lme = j1["rho_curve"]["lme_ms"]["0.15"]
    q9_z15_macro = round((q9_z15_m1m2["em"] + q9_z15_cb["em"] + q9_z15_lme["em"]) / 3.0, 2)
    q9_z15_spds = [
        q9_z15_m1m2["ttft_speedup"], q9_z15_cb["ttft_speedup"], q9_z15_lme["ttft_speedup"],
        j3["2wikimqa"]["agentkv_zpak"]["ttft_speedup"], j3["musique"]["agentkv_zpak"]["ttft_speedup"], j3["repobench-p"]["agentkv_zpak"]["ttft_speedup"],
    ]
    q9_scr_spds = [
        j1["rho_curve"]["m1m2"]["0.00"]["ttft_speedup"], j1["rho_curve"]["cb_stale"]["0.00"]["ttft_speedup"], j1["rho_curve"]["lme_ms"]["0.00"]["ttft_speedup"],
        j3["2wikimqa"]["live_scr"]["ttft_speedup"], j3["musique"]["live_scr"]["ttft_speedup"], j3["repobench-p"]["live_scr"]["ttft_speedup"],
    ]
    q9_shf_spds = [
        sh9["m1m2"]["live_agentkvshift"]["ttft_speedup"], sh9["cb_stale"]["live_agentkvshift"]["ttft_speedup"], sh9["lme_ms"]["live_agentkvshift"]["ttft_speedup"],
        j3["2wikimqa"]["live_agentkvshift"]["ttft_speedup"], j3["musique"]["live_agentkvshift"]["ttft_speedup"], j3["repobench-p"]["live_agentkvshift"]["ttft_speedup"],
    ]

    # 4. Qwen3.6-27B (A800-80GB, pinned_cpu, stride=256, gdn_none)
    q27_h0_suites = ["m1m2", "cb_stale", "2wikimqa", "musique", "repobench-p"]
    q27_scr_spds = [j8[s]["live_scr"]["ttft_speedup"] for s in q27_h0_suites]
    q27_h0_spds = [j8[s]["zpak_none_h0"]["ttft_speedup"] for s in q27_h0_suites]
    q27_h1536_spds = [j8[s]["zpak_none_h1536"]["ttft_speedup"] for s in q27_h0_suites]

    return {
        "Qwen3-8B": {
            "hardware": "A100-40GB",
            "protocol": "rho=0.15, stride=256, ZPA:k_batch (core=side:gpu [J0], longbench=side:pinned_cpu [J2], shift=[results_202_live_pdrc/dense_8b + J2])",
            "stock": {
                "m1m2_em": j0["live_stock"]["m1m2"]["em"],
                "cb_em": j0["live_stock"]["cb_stale"]["em"],
                "lme_ms_em": j0["live_stock"]["lme_ms"]["em"],
                "lme_ms_f1": j0["live_stock"]["lme_ms"]["f1"],
                "macro3_em": q8_stk_macro,
                "2wikimqa_em": j2["2wikimqa"]["live_stock"]["em"],
                "2wikimqa_f1": j2["2wikimqa"]["live_stock"]["f1"],
                "musique_f1": j2["musique"]["live_stock"]["f1"],
                "repobench_es": j2["repobench-p"]["live_stock"]["f1"],
                "speedup_range": [1.0, 1.0],
            },
            "scr_0pct": {
                "m1m2_em": j0["rho_curve"]["m1m2"]["0.00"]["em"],
                "cb_em": j0["rho_curve"]["cb_stale"]["0.00"]["em"],
                "lme_ms_em": j0["rho_curve"]["lme_ms"]["0.00"]["em"],
                "lme_ms_f1": j0["rho_curve"]["lme_ms"]["0.00"]["f1"],
                "2wikimqa_em": j2["2wikimqa"]["live_scr"]["em"],
                "2wikimqa_f1": j2["2wikimqa"]["live_scr"]["f1"],
                "musique_f1": j2["musique"]["live_scr"]["f1"],
                "repobench_es": j2["repobench-p"]["live_scr"]["f1"],
                "speedup_range": [min(q8_scr_spds), max(q8_scr_spds)],
            },
            "agentkvshift": {
                "m1m2_em": sh8["m1m2"]["live_agentkvshift"]["em"],
                "cb_em": sh8["cb_stale"]["live_agentkvshift"]["em"],
                "lme_ms_em": sh8["lme_ms"]["live_agentkvshift"]["em"],
                "lme_ms_f1": sh8["lme_ms"]["live_agentkvshift"]["f1"],
                "2wikimqa_em": j2["2wikimqa"]["live_agentkvshift"]["em"],
                "2wikimqa_f1": j2["2wikimqa"]["live_agentkvshift"]["f1"],
                "musique_f1": j2["musique"]["live_agentkvshift"]["f1"],
                "repobench_es": j2["repobench-p"]["live_agentkvshift"]["f1"],
                "speedup_range": [min(q8_shf_spds), max(q8_shf_spds)],
            },
            "agentkv_zpak_15": {
                "m1m2_em": q8_z15_m1m2["em"],
                "cb_em": q8_z15_cb["em"],
                "lme_ms_em": q8_z15_lme["em"],
                "lme_ms_f1": q8_z15_lme["f1"],
                "macro3_em": q8_z15_macro,
                "macro3_delta_vs_stock": round(q8_z15_macro - q8_stk_macro, 2),
                "2wikimqa_em": j2["2wikimqa"]["agentkv_zpak"]["em"],
                "2wikimqa_f1": j2["2wikimqa"]["agentkv_zpak"]["f1"],
                "musique_f1": j2["musique"]["agentkv_zpak"]["f1"],
                "repobench_es": j2["repobench-p"]["agentkv_zpak"]["f1"],
                "speedup_range": [min(q8_z15_spds), max(q8_z15_spds)],
                "realized_recomp_pct": {
                    "m1m2": q8_z15_m1m2["mean_realized_recomp_pct"],
                    "cb_stale": q8_z15_cb["mean_realized_recomp_pct"],
                    "lme_ms": q8_z15_lme["mean_realized_recomp_pct"],
                },
                "rho10_note": {
                    "m1m2_em": j0["rho_curve"]["m1m2"]["0.10"]["em"],
                    "m1m2_speedup": j0["rho_curve"]["m1m2"]["0.10"]["ttft_speedup"],
                },
            },
        },
        "Llama-3.1-8B-Instruct": {
            "hardware": "A800-80GB",
            "protocol": "rho=0.15, stride=256, side_device=pinned_cpu, ZPA:k_batch [J7]",
            "stock": {
                "m1m2_em": j7["m1m2"]["live_stock"]["em"],
                "cb_em": j7["cb_stale"]["live_stock"]["em"],
                "lme_ms_em": j7["lme_ms"]["live_stock"]["em"],
                "lme_ms_f1": j7["lme_ms"]["live_stock"]["f1"],
                "2wikimqa_em": j7["2wikimqa"]["live_stock"]["em"],
                "musique_f1": j7["musique"]["live_stock"]["f1"],
                "repobench_es": j7["repobench-p"]["live_stock"]["f1"],
                "speedup_range": [1.0, 1.0],
            },
            "scr_0pct": {
                "m1m2_em": j7["m1m2"]["live_scr"]["em"],
                "cb_em": j7["cb_stale"]["live_scr"]["em"],
                "lme_ms_em": j7["lme_ms"]["live_scr"]["em"],
                "lme_ms_f1": j7["lme_ms"]["live_scr"]["f1"],
                "2wikimqa_em": j7["2wikimqa"]["live_scr"]["em"],
                "musique_f1": j7["musique"]["live_scr"]["f1"],
                "repobench_es": j7["repobench-p"]["live_scr"]["f1"],
                "speedup_range": [min(l3_scr_spds), max(l3_scr_spds)],
            },
            "agentkvshift": {
                "m1m2_em": j7["m1m2"]["live_agentkvshift"]["em"],
                "cb_em": j7["cb_stale"]["live_agentkvshift"]["em"],
                "lme_ms_em": j7["lme_ms"]["live_agentkvshift"]["em"],
                "lme_ms_f1": j7["lme_ms"]["live_agentkvshift"]["f1"],
                "2wikimqa_em": j7["2wikimqa"]["live_agentkvshift"]["em"],
                "musique_f1": j7["musique"]["live_agentkvshift"]["f1"],
                "repobench_es": j7["repobench-p"]["live_agentkvshift"]["f1"],
                "speedup_range": [min(l3_shf_spds), max(l3_shf_spds)],
            },
            "agentkv_zpak_15": {
                "m1m2_em": j7["m1m2"]["zpa_k"]["em"],
                "m1_em": j7["m1m2"]["zpa_k"]["m1_em"],
                "m2_em": j7["m1m2"]["zpa_k"]["m2_em"],
                "cb_em": j7["cb_stale"]["zpa_k"]["em"],
                "lme_ms_em": j7["lme_ms"]["zpa_k"]["em"],
                "lme_ms_f1": j7["lme_ms"]["zpa_k"]["f1"],
                "2wikimqa_em": j7["2wikimqa"]["zpa_k"]["em"],
                "musique_f1": j7["musique"]["zpa_k"]["f1"],
                "repobench_es": j7["repobench-p"]["zpa_k"]["f1"],
                "speedup_range": [min(l3_z15_spds), max(l3_z15_spds)],
                "realized_recomp_pct": {s: j7[s]["zpa_k"]["mean_realized_recomp_pct"] for s in l3_suites},
            },
        },
        "Qwen3.5-9B": {
            "hardware": "A100-40GB",
            "protocol": "rho=0.15, stride=256, side_device=pinned_cpu, transport=none, ZPA:k_batch [J1 + J3 + results_202_live_pdrc/hybrid_9b_g5]",
            "stock": {
                "m1m2_em": j1["live_stock"]["m1m2"]["em"],
                "cb_em": j1["live_stock"]["cb_stale"]["em"],
                "lme_ms_em": j1["live_stock"]["lme_ms"]["em"],
                "lme_ms_f1": j1["live_stock"]["lme_ms"]["f1"],
                "macro3_em": q9_stk_macro,
                "2wikimqa_em": j3["2wikimqa"]["live_stock"]["em"],
                "musique_f1": j3["musique"]["live_stock"]["f1"],
                "repobench_es": j3["repobench-p"]["live_stock"]["f1"],
                "speedup_range": [1.0, 1.0],
            },
            "scr_0pct": {
                "m1m2_em": j1["rho_curve"]["m1m2"]["0.00"]["em"],
                "cb_em": j1["rho_curve"]["cb_stale"]["0.00"]["em"],
                "lme_ms_em": j1["rho_curve"]["lme_ms"]["0.00"]["em"],
                "lme_ms_f1": j1["rho_curve"]["lme_ms"]["0.00"]["f1"],
                "2wikimqa_em": j3["2wikimqa"]["live_scr"]["em"],
                "musique_f1": j3["musique"]["live_scr"]["f1"],
                "repobench_es": j3["repobench-p"]["live_scr"]["f1"],
                "speedup_range": [min(q9_scr_spds), max(q9_scr_spds)],
            },
            "agentkvshift": {
                "m1m2_em": sh9["m1m2"]["live_agentkvshift"]["em"],
                "cb_em": sh9["cb_stale"]["live_agentkvshift"]["em"],
                "lme_ms_em": sh9["lme_ms"]["live_agentkvshift"]["em"],
                "lme_ms_f1": sh9["lme_ms"]["live_agentkvshift"]["f1"],
                "2wikimqa_em": j3["2wikimqa"]["live_agentkvshift"]["em"],
                "musique_f1": j3["musique"]["live_agentkvshift"]["f1"],
                "repobench_es": j3["repobench-p"]["live_agentkvshift"]["f1"],
                "speedup_range": [min(q9_shf_spds), max(q9_shf_spds)],
            },
            "agentkv_zpak_15": {
                "m1m2_em": q9_z15_m1m2["em"],
                "cb_em": q9_z15_cb["em"],
                "lme_ms_em": q9_z15_lme["em"],
                "lme_ms_f1": q9_z15_lme["f1"],
                "macro3_em": q9_z15_macro,
                "2wikimqa_em": j3["2wikimqa"]["agentkv_zpak"]["em"],
                "musique_f1": j3["musique"]["agentkv_zpak"]["f1"],
                "repobench_es": j3["repobench-p"]["agentkv_zpak"]["f1"],
                "speedup_range": [min(q9_z15_spds), max(q9_z15_spds)],
                "realized_recomp_pct": {
                    "m1m2": q9_z15_m1m2["mean_realized_recomp_pct"],
                    "cb_stale": q9_z15_cb["mean_realized_recomp_pct"],
                    "lme_ms": q9_z15_lme["mean_realized_recomp_pct"],
                },
                "rho25_lme_ms_f1": j1["rho_curve"]["lme_ms"]["0.25"]["f1"],
            },
        },
        "Qwen3.6-27B": {
            "hardware": "A800-80GB",
            "protocol": "rho=0.15, stride=256, side_device=pinned_cpu, transport=none, ZPA:k_batch (LongBench n=60/task) [J8]",
            "stock": {
                "m1m2_em": j8["m1m2"]["live_stock"]["em"],
                "cb_em": j8["cb_stale"]["live_stock"]["em"],
                "2wikimqa_em": j8["2wikimqa"]["live_stock"]["em"],
                "musique_f1": j8["musique"]["live_stock"]["f1"],
                "repobench_es": j8["repobench-p"]["live_stock"]["f1"],
                "speedup_range": [1.0, 1.0],
            },
            "scr_0pct": {
                "m1m2_em": j8["m1m2"]["live_scr"]["em"],
                "cb_em": j8["cb_stale"]["live_scr"]["em"],
                "2wikimqa_em": j8["2wikimqa"]["live_scr"]["em"],
                "musique_f1": j8["musique"]["live_scr"]["f1"],
                "repobench_es": j8["repobench-p"]["live_scr"]["f1"],
                "speedup_range": [min(q27_scr_spds), max(q27_scr_spds)],
            },
            "agentkv_zpak_15_h0": {
                "m1m2_em": j8["m1m2"]["zpak_none_h0"]["em"],
                "cb_em": j8["cb_stale"]["zpak_none_h0"]["em"],
                "2wikimqa_em": j8["2wikimqa"]["zpak_none_h0"]["em"],
                "musique_f1": j8["musique"]["zpak_none_h0"]["f1"],
                "repobench_es": j8["repobench-p"]["zpak_none_h0"]["f1"],
                "speedup_range": [min(q27_h0_spds), max(q27_h0_spds)],
                "realized_recomp_pct": {s: j8[s]["zpak_none_h0"]["mean_realized_recomp_pct"] for s in q27_h0_suites},
            },
            "agentkv_zpak_15_h1536": {
                "m1m2_em": j8["m1m2"]["zpak_none_h1536"]["em"],
                "cb_em": j8["cb_stale"]["zpak_none_h1536"]["em"],
                "2wikimqa_em": j8["2wikimqa"]["zpak_none_h1536"]["em"],
                "musique_f1": j8["musique"]["zpak_none_h1536"]["f1"],
                "repobench_es": j8["repobench-p"]["zpak_none_h1536"]["f1"],
                "speedup_range": [min(q27_h1536_spds), max(q27_h1536_spds)],
                "realized_recomp_pct": {s: j8[s]["zpak_none_h1536"]["mean_realized_recomp_pct"] for s in q27_h0_suites},
            },
        },
    }


def build_table3_ablations() -> dict:
    j6 = load_json("a800_final/summary_layer_ablation.json")
    gt = load_json("per_request/gt_hop_annotations.json")

    zpa_variants = {}
    for m, ddir, v2dir, sum_zpak in [
        ("Qwen3-8B", "per_request/a100_202/pdrc_plus/ablation_dense8b", "per_request/a100_202/pdrc_plus/live_dense8b_v2", "per_request/a100_202/pdrc_plus/ablation_dense8b/summary_zpa_k.json"),
        ("Qwen3.5-9B", "per_request/a100_202/pdrc_plus/ablation_hybrid9b", "per_request/a100_202/pdrc_plus/live_hybrid9b_v2", "per_request/a100_202/pdrc_plus/ablation_hybrid9b/summary_zpa_k.json"),
    ]:
        szk = load_json(sum_zpak)
        sv2 = load_json(f"{v2dir}/summary.json")
        s_g1 = load_json(f"{ddir}/summary_g4.json" if m == "Qwen3-8B" else f"{ddir}/summary_g6.json")
        s_g2 = load_json(f"{ddir}/summary_g5.json" if m == "Qwen3-8B" else f"{ddir}/summary_g7.json")
        s_ab = {}
        for t in ("m1m2", "cb_stale"):
            s_ab[t] = {**s_g1.get(t, {}), **s_g2.get(t, {})}

        entries = [
            ("zpa_k", "ZPA-K (UnRoPE K, β=0)", f"{ddir}/live_zpa_k_15.requests.jsonl", szk["m1m2"]["live_zpa_k_15"]["em"], szk["cb_stale"]["live_zpa_k_15"]["em"]),
            ("zpa_kv", "ZPA (K+V, β=0.35)", f"{v2dir}/live_zpa_0probe_15.requests.jsonl", sv2["m1m2"]["live_zpa_0probe_15"]["em"], sv2["cb_stale"]["live_zpa_0probe_15"]["em"]),
            ("no_graph", "No-Graph (K+V, β=0)", f"{ddir}/ab_no_graph.requests.jsonl", s_ab["m1m2"]["ab_no_graph"]["em"], s_ab["cb_stale"]["ab_no_graph"]["em"]),
            ("v_only", "V-Only (no K)", f"{ddir}/ab_v_only.requests.jsonl", s_ab["m1m2"]["ab_v_only"]["em"], s_ab["cb_stale"]["ab_v_only"]["em"]),
            ("no_unrope", "No-UnRoPE (raw RoPE)", f"{ddir}/ab_no_unrope.requests.jsonl", s_ab["m1m2"]["ab_no_unrope"]["em"], s_ab["cb_stale"]["ab_no_unrope"]["em"]),
            ("mean_only", "Mean-Only (no max/top4)", f"{ddir}/ab_mean_only.requests.jsonl", s_ab["m1m2"]["ab_mean_only"]["em"], s_ab["cb_stale"]["ab_mean_only"]["em"]),
            ("random_15", "Random (15%)", f"{ddir}/ab_random_15.requests.jsonl", s_ab["m1m2"]["ab_random_15"]["em"], s_ab["cb_stale"]["ab_random_15"]["em"]),
        ]
        m_out = {}
        for key, label, rpath, m1m2_em, cb_em in entries:
            hop = audit_gt_hop_recall_from_requests(gt, m, rpath)
            m_out[key] = {"label": label, "m1m2_em": m1m2_em, "cb_em": cb_em, **hop}
        zpa_variants[m] = m_out

    return {
        "layer_count_sweep_J6": j6,
        "zpa_component_ablation": zpa_variants,
    }


def build_table5_appendix_pareto() -> dict:
    """Same-machine A100 3-suite evolution table & geometric-mean speedups."""
    d_base = load_json("per_request/a100_202/agentkv_sglang/results_202_live_pdrc/dense_8b/summary.json")
    d_fast = load_json("per_request/a100_202/agentkv_sglang/results_202_live_pdrc/dense_8b_fast/summary.json")
    d_v2 = load_json("per_request/a100_202/pdrc_plus/live_dense8b_v2/summary.json")
    d_zk = load_json("per_request/a100_202/pdrc_plus/ablation_dense8b/summary_zpa_k.json")
    j0 = load_json("a100_complete/g4_dense8b_scr_rho/summary_g4_dense8b.json")

    h_base = load_json("per_request/a100_202/agentkv_sglang/results_202_live_pdrc/hybrid_9b_g5/summary.json")
    h_v2 = load_json("per_request/a100_202/pdrc_plus/live_hybrid9b_v2/summary.json")
    h_zk_s64 = load_json("per_request/a100_202/pdrc_plus/ablation_hybrid9b/summary_zpa_k.json")
    j1 = load_json("a100_complete/g5_hybrid9b_rho_qps/summary_g5_hybrid9b.json")
    j13 = load_json("summary_step1.json")

    def pack3(m1m2_rec, cb_rec, lme_rec, spd_key="ttft_speedup"):
        s1 = float(m1m2_rec.get(spd_key, m1m2_rec.get("speedup_vs_stock", 1.0)))
        s2 = float(cb_rec.get(spd_key, cb_rec.get("speedup_vs_stock", 1.0)))
        s3 = float(lme_rec.get(spd_key, lme_rec.get("speedup_vs_stock", 1.0)))
        macro = (m1m2_rec["em"] + cb_rec["em"] + lme_rec["em"]) / 3.0
        return {
            "m1m2_em": m1m2_rec["em"],
            "cb_em": cb_rec["em"],
            "lme_ms_em": lme_rec["em"],
            "lme_ms_f1": lme_rec["f1"],
            "macro3_em": round(macro, 2),
            "speedups_3suite": [round(s1, 2), round(s2, 2), round(s3, 2)],
            "geomean_speedup": round(geomean([s1, s2, s3]), 2),
        }

    dense8b = {
        "Stock (100%)": pack3(j0["live_stock"]["m1m2"], j0["live_stock"]["cb_stale"], j0["live_stock"]["lme_ms"]),
        "SCR (0%)": pack3(d_base["m1m2"]["live_scr"], d_base["cb_stale"]["live_scr"], d_base["lme_ms"]["live_scr"]),
        "AgentKVShift": pack3(d_base["m1m2"]["live_agentkvshift"], d_base["cb_stale"]["live_agentkvshift"], d_base["lme_ms"]["live_agentkvshift"]),
        "PDRC (s=512)": pack3(d_base["m1m2"]["live_pdrc"], d_base["cb_stale"]["live_pdrc"], d_base["lme_ms"]["live_pdrc"]),
        "Fast-PDRC (s=2048)": pack3(d_fast["m1m2"]["fast_pdrc_s2048_sn"], d_fast["cb_stale"]["fast_pdrc_s2048_sn"], d_fast["lme_ms"]["fast_pdrc_s2048_sn"]),
        "PDRC+ v2 (Learned)": pack3(d_v2["m1m2"]["live_pdrc_plus_v2_15"], d_v2["cb_stale"]["live_pdrc_plus_v2_15"], d_v2["lme_ms"]["live_pdrc_plus_v2_15"]),
        "ZPA (K+V, β=0.35)": pack3(d_v2["m1m2"]["live_zpa_0probe_15"], d_v2["cb_stale"]["live_zpa_0probe_15"], d_v2["lme_ms"]["live_zpa_0probe_15"]),
        "ZPA-K (k_fast, Dec10)": pack3(d_zk["m1m2"]["live_zpa_k_15"], d_zk["cb_stale"]["live_zpa_k_15"], d_zk["lme_ms"]["live_zpa_k_15"]),
        "ZPA-K (k_batch, J0)": pack3(j0["rho_curve"]["m1m2"]["0.15"], j0["rho_curve"]["cb_stale"]["0.15"], j0["rho_curve"]["lme_ms"]["0.15"]),
    }

    hybrid9b = {
        "Stock (100%)": pack3(j1["live_stock"]["m1m2"], j1["live_stock"]["cb_stale"], j1["live_stock"]["lme_ms"]),
        "SCR (0%)": pack3(j1["rho_curve"]["m1m2"]["0.00"], j1["rho_curve"]["cb_stale"]["0.00"], j1["rho_curve"]["lme_ms"]["0.00"]),
        "AgentKVShift": pack3(h_base["m1m2"]["live_agentkvshift"], h_base["cb_stale"]["live_agentkvshift"], h_base["lme_ms"]["live_agentkvshift"]),
        "PDRC (s=1024)": pack3(h_base["m1m2"]["live_pdrc"], h_base["cb_stale"]["live_pdrc"], h_base["lme_ms"]["live_pdrc"]),
        "PDRC+ v2 (Learned)": pack3(h_v2["m1m2"]["live_pdrc_plus_v2_15"], h_v2["cb_stale"]["live_pdrc_plus_v2_15"], h_v2["lme_ms"]["live_pdrc_plus_v2_15"]),
        "ZPA (K+V, β=0.35)": pack3(h_v2["m1m2"]["live_zpa_0probe_15"], h_v2["cb_stale"]["live_zpa_0probe_15"], h_v2["lme_ms"]["live_zpa_0probe_15"]),
        "ZPA-K (s64/mf, Dec10)": pack3(h_zk_s64["m1m2"]["live_zpa_k_15"], h_zk_s64["cb_stale"]["live_zpa_k_15"], h_zk_s64["lme_ms"]["live_zpa_k_15"]),
        "ZPA-K (s256/pinned/none, J1)": pack3(j1["rho_curve"]["m1m2"]["0.15"], j1["rho_curve"]["cb_stale"]["0.15"], j1["rho_curve"]["lme_ms"]["0.15"]),
        "ZPA-K (A800 s64/gpu/none, J13)": pack3(
            {**j13["rho_curve"]["m1m2"]["0.15"], "ttft_speedup": j13["live_stock"]["m1m2"]["med_ttft_ms"] / j13["rho_curve"]["m1m2"]["0.15"]["med_ttft_ms"]},
            {**j13["rho_curve"]["cb_stale"]["0.15"], "ttft_speedup": j13["live_stock"]["cb_stale"]["med_ttft_ms"] / j13["rho_curve"]["cb_stale"]["0.15"]["med_ttft_ms"]},
            {**j13["rho_curve"]["lme_ms"]["0.15"], "ttft_speedup": j13["live_stock"]["lme_ms"]["med_ttft_ms"] / j13["rho_curve"]["lme_ms"]["0.15"]["med_ttft_ms"]},
        ),
    }

    return {"Dense_Qwen3-8B": dense8b, "Hybrid_Qwen3.5-9B": hybrid9b}


def build_public_3729_significance() -> dict:
    # 1. MAB (400 x 3 = 1,200)
    mab_dirs = [
        ("Qwen3-8B", "per_request/a100_202/agentkv_sglang/results_202_mab/dense_8b"),
        ("Qwen3.5-9B", "per_request/a800/agentkv_sglang/results_a800_mab/hybrid_9b"),
        ("Qwen3.6-27B", "per_request/a800/agentkv_sglang/results_a800_mab/hybrid_27b"),
    ]
    m_app, m_scr, m_akv, m_stk = [], [], [], []
    for _, rel in mab_dirs:
        app = {r["id"]: r["em"] for r in load_json(f"{rel}/results_append_only.json")}
        scr = {r["id"]: r["em"] for r in load_json(f"{rel}/results_live_scr.json")}
        akv = {r["id"]: r["em"] for r in load_json(f"{rel}/results_live_agentkv.json")}
        stk = {r["id"]: r["em"] for r in load_json(f"{rel}/results_live_stock.json")}
        for k in sorted(akv):
            m_app.append(app[k]); m_scr.append(scr[k]); m_akv.append(akv[k]); m_stk.append(stk[k])

    # 2. LME (343 x 3 = 1,029 = 399 MS + 234 KU + 396 TR)
    lme_dirs = [
        ("Qwen3-8B", "per_request/a100_202/agentkv_sglang/results_202_lme/dense_8b"),
        ("Qwen3.5-9B", "per_request/a800/agentkv_sglang/results_a800_lme/hybrid_9b"),
        ("Qwen3.6-27B", "per_request/a800/agentkv_sglang/results_a800_lme/hybrid_27b"),
    ]
    l_scr, l_akv, l_stk = [], [], []
    by_qtype = {"multi-session": ([], [], []), "knowledge-update": ([], [], []), "temporal-reasoning": ([], [], [])}
    for _, rel in lme_dirs:
        scr = {r["id"]: r for r in load_json(f"{rel}/results_live_scr.json")}
        akv = {r["id"]: r for r in load_json(f"{rel}/results_live_agentkv.json")}
        stk = {r["id"]: r for r in load_json(f"{rel}/results_live_stock.json")}
        for k in sorted(akv):
            l_scr.append(scr[k]["em"]); l_akv.append(akv[k]["em"]); l_stk.append(stk[k]["em"])
            qt = akv[k]["qtype"]
            by_qtype[qt][0].append(scr[k]["em"])
            by_qtype[qt][1].append(akv[k]["em"])
            by_qtype[qt][2].append(stk[k]["em"])

    # 3. CCE (500 x 3 = 1,500)
    cce_dirs = [
        ("Qwen3-8B", "per_request/a100_202/agentkv_sglang/results_202_cce/dense_8b"),
        ("Qwen3.5-9B", "per_request/a800/agentkv_sglang/results_a800_cce/hybrid_9b"),
        ("Qwen3.6-27B", "per_request/a800/agentkv_sglang/results_a800_cce/hybrid_27b"),
    ]
    c_scr, c_akv, c_stk, es_scr, es_akv, es_stk = [], [], [], [], [], []
    for _, rel in cce_dirs:
        scr = {r["id"]: r for r in load_json(f"{rel}/results_scr.json")}
        akv = {r["id"]: r for r in load_json(f"{rel}/results_agentkv.json")}
        stk = {r["id"]: r for r in load_json(f"{rel}/results_stock.json")}
        for k in sorted(akv):
            c_scr.append(scr[k]["em"]); c_akv.append(akv[k]["em"]); c_stk.append(stk[k]["em"])
            es_scr.append(scr[k]["es"]); es_akv.append(akv[k]["es"]); es_stk.append(stk[k]["es"])

    ms_scr, ms_akv, ms_stk = by_qtype["multi-session"]
    assert len(m_akv) == 1200 and len(l_akv) == 1029 and len(c_akv) == 1500
    assert len(m_akv) + len(l_akv) + len(c_akv) == 3729

    # Also compute paired significance on Three-Systems Letta-8Turn (320 turns/model on 8B & 9B)
    sys_diffs_8b, sys_diffs_9b = [], []
    for m_sub, target in [("sys1_dense8b_g4", sys_diffs_8b), ("sys1_hybrid9b_g5", sys_diffs_9b)]:
        r_scr = load_json(f"per_request/a100_202/pdrc_plus/three_systems_202/{m_sub}/rows_c8_live_scr.json")
        r_zpa = load_json(f"per_request/a100_202/pdrc_plus/three_systems_202/{m_sub}/rows_c8_agentkv_zpak.json")
        m_s = {(x["id"], x["turn"]): x["em"] for x in r_scr}
        m_z = {(x["id"], x["turn"]): x["em"] for x in r_zpa}
        for k in sorted(m_z):
            target.append(m_z[k] - m_s[k])

    return {
        "total_paired_evaluations": 3729,
        "count_breakdown": {
            "MemoryAgentBench_Conflict_3models": len(m_akv),
            "LongMemEval_All_3models": len(l_akv),
            "LongMemEval_MultiSession_3models": len(by_qtype["multi-session"][1]),
            "LongMemEval_KnowledgeUpdate_3models": len(by_qtype["knowledge-update"][1]),
            "LongMemEval_TemporalReasoning_3models": len(by_qtype["temporal-reasoning"][1]),
            "CrossCodeEval_Python_3models": len(c_akv),
        },
        "mab_1200": {
            "n": len(m_akv),
            "append_em": round(statistics.mean(m_app), 2),
            "scr_em": round(statistics.mean(m_scr), 2),
            "agentkv_em": round(statistics.mean(m_akv), 2),
            "stock_em": round(statistics.mean(m_stk), 2),
            "delta_vs_scr_pp": round(statistics.mean(a - b for a, b in zip(m_akv, m_scr)), 2),
            "mc_perm_p_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(m_akv, m_scr)]), 4),
            "ci95_delta_pp": list(bootstrap_ci95([a - b for a, b in zip(m_akv, m_scr)])),
        },
        "lme_all_1029": {
            "n": len(l_akv),
            "scr_em": round(statistics.mean(l_scr), 2),
            "agentkv_em": round(statistics.mean(l_akv), 2),
            "stock_em": round(statistics.mean(l_stk), 2),
            "delta_vs_scr_pp": round(statistics.mean(a - b for a, b in zip(l_akv, l_scr)), 2),
            "mc_perm_p_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(l_akv, l_scr)]), 4),
            "ci95_delta_pp": list(bootstrap_ci95([a - b for a, b in zip(l_akv, l_scr)])),
        },
        "lme_ms_399": {
            "n": len(ms_akv),
            "scr_em": round(statistics.mean(ms_scr), 2),
            "agentkv_em": round(statistics.mean(ms_akv), 2),
            "stock_em": round(statistics.mean(ms_stk), 2),
            "delta_vs_scr_pp": round(statistics.mean(a - b for a, b in zip(ms_akv, ms_scr)), 2),
            "mc_perm_p_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(ms_akv, ms_scr)]), 4),
            "ci95_delta_pp": list(bootstrap_ci95([a - b for a, b in zip(ms_akv, ms_scr)])),
        },
        "cce_1500": {
            "n": len(c_akv),
            "scr_em": round(statistics.mean(c_scr), 2),
            "agentkv_em": round(statistics.mean(c_akv), 2),
            "stock_em": round(statistics.mean(c_stk), 2),
            "scr_es": round(statistics.mean(es_scr), 2),
            "agentkv_es": round(statistics.mean(es_akv), 2),
            "stock_es": round(statistics.mean(es_stk), 2),
            "mc_perm_p_es_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(es_akv, es_scr)]), 4),
        },
        "letta_8turn_paired": {
            "Qwen3-8B_320turns": {
                "delta_vs_scr_pp": round(statistics.mean(sys_diffs_8b), 2),
                "mc_perm_p_10k": round(mc_paired_sign_flip_p(sys_diffs_8b), 4),
                "ci95_delta_pp": list(bootstrap_ci95(sys_diffs_8b)),
            },
            "Qwen3.5-9B_320turns": {
                "delta_vs_scr_pp": round(statistics.mean(sys_diffs_9b), 2),
                "mc_perm_p_10k": round(mc_paired_sign_flip_p(sys_diffs_9b), 4),
                "ci95_delta_pp": list(bootstrap_ci95(sys_diffs_9b)),
            },
        },
    }


def main():
    master = {
        "table1_three_systems": load_json("merged_three_systems_summary.json"),
        "table2_unified": build_table2_unified(),
        "table3_ablations": build_table3_ablations(),
        "table5_appendix_pareto": build_table5_appendix_pareto(),
        "public_3729_significance": build_public_3729_significance(),
        "roofline_dense8b": load_json("per_request/a100_202/agentkv_sglang/results_202_pdrc/bench_ttft_dense8b.json"),
        "gdn_6bench": {
            "m1m2_cb": load_json("summary_gdn_transport.json"),
            "expanded_none_mf": load_json("summary_gdn_expanded_g1.json"),
            "expanded_frozen": load_json("summary_gdn_expanded_g7.json"),
        },
        "stride_device_step1": load_json("summary_step1.json")["stride_device"],
    }

    # Automatically include Stage-2 audit supplements (A100 & A800)
    s2_all = {}
    s2_202 = RES / "stage2_audit_202"
    if s2_202.exists():
        d202 = {}
        for sub in ("g4_dense8b", "g6_hybrid9b"):
            sp_json = s2_202 / sub / "summary_stage2.json"
            if sp_json.exists():
                d202[sub] = json.loads(sp_json.read_text(encoding="utf-8"))
        if d202:
            s2_all["a100_202"] = d202
    s2_a800 = RES / "stage2_audit_a800"
    if s2_a800.exists():
        da8 = {}
        for sub in ("g4_llama31", "g6_hybrid9b"):
            sp_json = s2_a800 / sub / "summary_stage2_a800.json"
            if sp_json.exists():
                da8[sub] = json.loads(sp_json.read_text(encoding="utf-8"))
        if da8:
            s2_all["a800"] = da8
    if s2_all:
        master["stage2_audit_supplement"] = s2_all

    out_p = RES / "provenance_master.json"
    out_p.write_text(json.dumps(master, indent=2, ensure_ascii=False))
    print(f"PROVENANCE_MASTER_BUILT_OK: {out_p} ({out_p.stat().st_size} bytes)")
    print("  8B Unified 15% Macro-EM:", master["table2_unified"]["Qwen3-8B"]["agentkv_zpak_15"]["macro3_em"],
          "vs Stock:", master["table2_unified"]["Qwen3-8B"]["stock"]["macro3_em"],
          "| Speedup:", master["table2_unified"]["Qwen3-8B"]["agentkv_zpak_15"]["speedup_range"])
    print("  9B Unified 15% Macro-EM:", master["table2_unified"]["Qwen3.5-9B"]["agentkv_zpak_15"]["macro3_em"],
          "vs Stock:", master["table2_unified"]["Qwen3.5-9B"]["stock"]["macro3_em"],
          "| Speedup:", master["table2_unified"]["Qwen3.5-9B"]["agentkv_zpak_15"]["speedup_range"],
          "| SCR Speedup:", master["table2_unified"]["Qwen3.5-9B"]["scr_0pct"]["speedup_range"])
    print("  3,729 Public Evals Verified:", master["public_3729_significance"]["count_breakdown"])


if __name__ == "__main__":
    main()
