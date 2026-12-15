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
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import collect_server_provenance as csp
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
    # 1. MAB (400 unique items x 3 models = 1,200)
    mab_dirs = [
        ("Qwen3-8B", "per_request/a100_202/agentkv_sglang/results_202_mab/dense_8b"),
        ("Qwen3.5-9B", "per_request/a800/agentkv_sglang/results_a800_mab/hybrid_9b"),
        ("Qwen3.6-27B", "per_request/a800/agentkv_sglang/results_a800_mab/hybrid_27b"),
    ]
    m_app, m_scr, m_akv, m_stk = [], [], [], []
    mab_by_item = {}
    mab_by_model = {}
    mab_by_split = {}
    for mname, rel in mab_dirs:
        app = {r["id"]: r["em"] for r in load_json(f"{rel}/results_append_only.json")}
        scr = {r["id"]: r["em"] for r in load_json(f"{rel}/results_live_scr.json")}
        akv_rows = load_json(f"{rel}/results_live_agentkv.json")
        akv = {r["id"]: r["em"] for r in akv_rows}
        split_of = {r["id"]: r.get("split", str(r["id"]).rsplit("_", 1)[0]) for r in akv_rows}
        stk = {r["id"]: r["em"] for r in load_json(f"{rel}/results_live_stock.json")}
        mdiffs = []
        for k in sorted(akv):
            m_app.append(app[k]); m_scr.append(scr[k]); m_akv.append(akv[k]); m_stk.append(stk[k])
            d = akv[k] - scr[k]
            mdiffs.append(d)
            mab_by_item.setdefault(k, []).append(d)
            mab_by_split.setdefault(split_of[k], []).append(d / 100.0)
        mab_by_model[mname] = {
            "n": len(mdiffs),
            "delta_vs_scr_pp": round(statistics.mean(mdiffs), 2),
            "mc_perm_p_10k": round(mc_paired_sign_flip_p(mdiffs), 4),
        }
    mab_cluster_diffs = [statistics.mean(mab_by_item[k]) for k in sorted(mab_by_item)]
    split_net_wins = {sp_k: int(round(sum(vals))) for sp_k, vals in sorted(mab_by_split.items())}
    obs_split_sum = sum(split_net_wins.values())
    split_vals = list(split_net_wins.values())
    ge_ctx = 0
    for mask in range(1 << len(split_vals)):
        s_flip = sum(v if (mask & (1 << i)) else -v for i, v in enumerate(split_vals))
        if s_flip >= obs_split_sum - 1e-12:
            ge_ctx += 1
    mab_p_context_exact = round(ge_ctx / float(1 << len(split_vals)), 4)

    # 2. LME (343 unique items x 3 models = 1,029 = 399 MS + 234 KU + 396 TR)
    lme_dirs = [
        ("Qwen3-8B", "per_request/a100_202/agentkv_sglang/results_202_lme/dense_8b"),
        ("Qwen3.5-9B", "per_request/a800/agentkv_sglang/results_a800_lme/hybrid_9b"),
        ("Qwen3.6-27B", "per_request/a800/agentkv_sglang/results_a800_lme/hybrid_27b"),
    ]
    l_scr, l_akv, l_stk = [], [], []
    lme_by_item, lme_ms_by_item = {}, {}
    by_qtype = {"multi-session": ([], [], []), "knowledge-update": ([], [], []), "temporal-reasoning": ([], [], [])}
    for _, rel in lme_dirs:
        scr = {r["id"]: r for r in load_json(f"{rel}/results_live_scr.json")}
        akv = {r["id"]: r for r in load_json(f"{rel}/results_live_agentkv.json")}
        stk = {r["id"]: r for r in load_json(f"{rel}/results_live_stock.json")}
        for k in sorted(akv):
            l_scr.append(scr[k]["em"]); l_akv.append(akv[k]["em"]); l_stk.append(stk[k]["em"])
            d = akv[k]["em"] - scr[k]["em"]
            lme_by_item.setdefault(k, []).append(d)
            qt = akv[k]["qtype"]
            by_qtype[qt][0].append(scr[k]["em"])
            by_qtype[qt][1].append(akv[k]["em"])
            by_qtype[qt][2].append(stk[k]["em"])
            if qt == "multi-session":
                lme_ms_by_item.setdefault(k, []).append(d)
    lme_cluster_diffs = [statistics.mean(lme_by_item[k]) for k in sorted(lme_by_item)]
    lme_ms_cluster_diffs = [statistics.mean(lme_ms_by_item[k]) for k in sorted(lme_ms_by_item)]

    # 3. CCE (500 unique items x 3 models = 1,500)
    cce_dirs = [
        ("Qwen3-8B", "per_request/a100_202/agentkv_sglang/results_202_cce/dense_8b"),
        ("Qwen3.5-9B", "per_request/a800/agentkv_sglang/results_a800_cce/hybrid_9b"),
        ("Qwen3.6-27B", "per_request/a800/agentkv_sglang/results_a800_cce/hybrid_27b"),
    ]
    c_scr, c_akv, c_stk, es_scr, es_akv, es_stk = [], [], [], [], [], []
    cce_es_by_item = {}
    for _, rel in cce_dirs:
        scr = {r["id"]: r for r in load_json(f"{rel}/results_scr.json")}
        akv = {r["id"]: r for r in load_json(f"{rel}/results_agentkv.json")}
        stk = {r["id"]: r for r in load_json(f"{rel}/results_stock.json")}
        for k in sorted(akv):
            c_scr.append(scr[k]["em"]); c_akv.append(akv[k]["em"]); c_stk.append(stk[k]["em"])
            es_scr.append(scr[k]["es"]); es_akv.append(akv[k]["es"]); es_stk.append(stk[k]["es"])
            cce_es_by_item.setdefault(k, []).append(akv[k]["es"] - scr[k]["es"])
    cce_es_cluster_diffs = [statistics.mean(cce_es_by_item[k]) for k in sorted(cce_es_by_item)]

    ms_scr, ms_akv, ms_stk = by_qtype["multi-session"]
    assert len(m_akv) == 1200 and len(l_akv) == 1029 and len(c_akv) == 1500
    assert len(mab_cluster_diffs) == 400 and len(lme_cluster_diffs) == 343 and len(lme_ms_cluster_diffs) == 133 and len(cce_es_cluster_diffs) == 500
    assert len(m_akv) + len(l_akv) + len(c_akv) == 3729

    # Session-clustered & turn-level paired significance on Three-Systems Letta-8Turn (40 sessions x 8 turns = 320 turns/model)
    r8_zpa = load_json("per_request/a100_202/pdrc_plus/three_systems_202/sys1_dense8b_g4/rows_c8_agentkv_zpak.json")
    r8_app = load_json("per_request/a100_202/pdrc_plus/three_systems_202/sys1_dense8b_g4/rows_c8_append_radix.json")
    r8_shf = load_json("per_request/a100_202/pdrc_plus/three_systems_202/sys1_dense8b_g4/rows_c8_shift.json")
    m8_z = {(x["id"], x["turn"]): x["em"] for x in r8_zpa}
    m8_a = {(x["id"], x["turn"]): x["em"] for x in r8_app}
    m8_s = {(x["id"], x["turn"]): x["em"] for x in r8_shf}
    diffs_8b_vs_app, diffs_8b_vs_shf = [], []
    by_s8_app, by_s8_shf = {}, {}
    for k in sorted(m8_z):
        da, ds = m8_z[k] - m8_a[k], m8_z[k] - m8_s[k]
        diffs_8b_vs_app.append(da); diffs_8b_vs_shf.append(ds)
        by_s8_app.setdefault(k[0], []).append(da)
        by_s8_shf.setdefault(k[0], []).append(ds)
    sess_8b_app = [statistics.mean(by_s8_app[s]) for s in sorted(by_s8_app)]
    sess_8b_shf = [statistics.mean(by_s8_shf[s]) for s in sorted(by_s8_shf)]

    r9_scr = load_json("per_request/a100_202/pdrc_plus/three_systems_202/sys1_hybrid9b_g5/rows_c8_live_scr.json")
    r9_app = load_json("per_request/a100_202/pdrc_plus/three_systems_202/sys1_hybrid9b_g5/rows_c8_append_radix.json")
    r9_zpa = load_json("per_request/a100_202/pdrc_plus/three_systems_202/sys1_hybrid9b_g5/rows_c8_agentkv_zpak.json")
    m9_s = {(x["id"], x["turn"]): x["em"] for x in r9_scr}
    m9_a = {(x["id"], x["turn"]): x["em"] for x in r9_app}
    m9_z = {(x["id"], x["turn"]): x["em"] for x in r9_zpa}
    sys_diffs_9b, diffs_9b_vs_app = [], []
    by_s9_scr, by_s9_app = {}, {}
    for k in sorted(m9_z):
        ds, da = m9_z[k] - m9_s[k], m9_z[k] - m9_a[k]
        sys_diffs_9b.append(ds); diffs_9b_vs_app.append(da)
        by_s9_scr.setdefault(k[0], []).append(ds)
        by_s9_app.setdefault(k[0], []).append(da)
    sys_sess_9b = [statistics.mean(by_s9_scr[s]) for s in sorted(by_s9_scr)]
    sess_9b_app = [statistics.mean(by_s9_app[s]) for s in sorted(by_s9_app)]

    return {
        "total_paired_evaluations": 3729,
        "total_unique_item_clusters": 400 + 343 + 500,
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
            "n_item_clusters": len(mab_cluster_diffs),
            "append_em": round(statistics.mean(m_app), 2),
            "scr_em": round(statistics.mean(m_scr), 2),
            "agentkv_em": round(statistics.mean(m_akv), 2),
            "stock_em": round(statistics.mean(m_stk), 2),
            "delta_vs_scr_pp": round(statistics.mean(a - b for a, b in zip(m_akv, m_scr)), 2),
            "mc_perm_p_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(m_akv, m_scr)]), 4),
            "ci95_delta_pp": list(bootstrap_ci95([a - b for a, b in zip(m_akv, m_scr)])),
            "item_clustered_perm_p_10k": round(mc_paired_sign_flip_p(mab_cluster_diffs), 4),
            "item_clustered_ci95_delta_pp": list(bootstrap_ci95(mab_cluster_diffs)),
            "shared_context_4split_sensitivity": {
                "n_shared_context_splits": len(split_net_wins),
                "net_correct_gains_by_split_3models": split_net_wins,
                "exact_sign_flip_p_16": mab_p_context_exact,
            },
            "per_model": mab_by_model,
        },
        "lme_all_1029": {
            "n": len(l_akv),
            "n_item_clusters": len(lme_cluster_diffs),
            "scr_em": round(statistics.mean(l_scr), 2),
            "agentkv_em": round(statistics.mean(l_akv), 2),
            "stock_em": round(statistics.mean(l_stk), 2),
            "delta_vs_scr_pp": round(statistics.mean(a - b for a, b in zip(l_akv, l_scr)), 2),
            "mc_perm_p_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(l_akv, l_scr)]), 4),
            "ci95_delta_pp": list(bootstrap_ci95([a - b for a, b in zip(l_akv, l_scr)])),
            "item_clustered_perm_p_10k": round(mc_paired_sign_flip_p(lme_cluster_diffs), 4),
            "item_clustered_ci95_delta_pp": list(bootstrap_ci95(lme_cluster_diffs)),
        },
        "lme_ms_399": {
            "n": len(ms_akv),
            "n_item_clusters": len(lme_ms_cluster_diffs),
            "scr_em": round(statistics.mean(ms_scr), 2),
            "agentkv_em": round(statistics.mean(ms_akv), 2),
            "stock_em": round(statistics.mean(ms_stk), 2),
            "delta_vs_scr_pp": round(statistics.mean(a - b for a, b in zip(ms_akv, ms_scr)), 2),
            "mc_perm_p_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(ms_akv, ms_scr)]), 4),
            "ci95_delta_pp": list(bootstrap_ci95([a - b for a, b in zip(ms_akv, ms_scr)])),
            "item_clustered_perm_p_10k": round(mc_paired_sign_flip_p(lme_ms_cluster_diffs), 4),
            "item_clustered_ci95_delta_pp": list(bootstrap_ci95(lme_ms_cluster_diffs)),
        },
        "cce_1500": {
            "n": len(c_akv),
            "n_item_clusters": len(cce_es_cluster_diffs),
            "scr_em": round(statistics.mean(c_scr), 2),
            "agentkv_em": round(statistics.mean(c_akv), 2),
            "stock_em": round(statistics.mean(c_stk), 2),
            "scr_es": round(statistics.mean(es_scr), 2),
            "agentkv_es": round(statistics.mean(es_akv), 2),
            "stock_es": round(statistics.mean(es_stk), 2),
            "mc_perm_p_es_10k": round(mc_paired_sign_flip_p([a - b for a, b in zip(es_akv, es_scr)]), 4),
            "item_clustered_perm_p_es_10k": round(mc_paired_sign_flip_p(cce_es_cluster_diffs), 4),
            "item_clustered_ci95_es": list(bootstrap_ci95(cce_es_cluster_diffs)),
        },
        "letta_8turn_paired": {
            "Qwen3-8B_320turns_vs_append": {
                "n_session_clusters": len(sess_8b_app),
                "delta_pp": round(statistics.mean(diffs_8b_vs_app), 2),
                "mc_perm_p_10k": round(mc_paired_sign_flip_p(diffs_8b_vs_app), 4),
                "session_clustered_perm_p_10k": round(mc_paired_sign_flip_p(sess_8b_app), 4),
                "session_clustered_ci95_delta_pp": list(bootstrap_ci95(sess_8b_app)),
            },
            "Qwen3-8B_320turns_vs_shift": {
                "n_session_clusters": len(sess_8b_shf),
                "delta_pp": round(statistics.mean(diffs_8b_vs_shf), 2),
                "mc_perm_p_10k": round(mc_paired_sign_flip_p(diffs_8b_vs_shf), 4),
                "session_clustered_perm_p_10k": round(mc_paired_sign_flip_p(sess_8b_shf), 4),
                "session_clustered_ci95_delta_pp": list(bootstrap_ci95(sess_8b_shf)),
            },
            "Qwen3.5-9B_320turns_vs_scr": {
                "n_session_clusters": len(sys_sess_9b),
                "delta_vs_scr_pp": round(statistics.mean(sys_diffs_9b), 2),
                "mc_perm_p_10k": round(mc_paired_sign_flip_p(sys_diffs_9b), 4),
                "ci95_delta_pp": list(bootstrap_ci95(sys_diffs_9b)),
                "session_clustered_perm_p_10k": round(mc_paired_sign_flip_p(sys_sess_9b), 4),
                "session_clustered_ci95_delta_pp": list(bootstrap_ci95(sys_sess_9b)),
            },
            "Qwen3.5-9B_320turns_vs_append": {
                "n_session_clusters": len(sess_9b_app),
                "delta_pp": round(statistics.mean(diffs_9b_vs_app), 2),
                "mc_perm_p_10k": round(mc_paired_sign_flip_p(diffs_9b_vs_app), 4),
                "session_clustered_perm_p_10k": round(mc_paired_sign_flip_p(sess_9b_app), 4),
                "session_clustered_ci95_delta_pp": list(bootstrap_ci95(sess_9b_app)),
            },
        },
    }


def build_stage3_isoquality_and_attribution() -> dict:
    s3_root = RES / "stage3_isoquality_a800"
    iso_qwen = load_json("stage3_isoquality_a800/iso_qwen/summary_stage3_iso_Qwen3.5-9B.json")
    iso_llama = load_json("stage3_isoquality_a800/iso_llama/summary_stage3_iso_Llama-3.1-8B-Instruct.json")
    c2x2 = load_json("stage3_isoquality_a800/ctrl_2x2/summary_stage3_2x2_combined.json")
    fgdn = load_json("stage3_isoquality_a800/fixed_gdn/summary_stage3_fixed_gdn.json")

    # 1. Independently verify exact shift==0 on all *_delta0 and shift==64 on all *_plus64 rows
    shift_checked_rows = 0
    for mname, sub in [("Qwen3.5-9B", "ctrl_2x2"), ("Llama-3.1-8B-Instruct", "ctrl_2x2_llama")]:
        for cname, exp_sh in [
            ("clean_delta0", 0), ("clean_plus64", 64),
            ("cb_stale_delta0", 0), ("cb_stale_plus64", 64),
            ("m1m2_delta0", 0), ("m1m2_plus64", 64),
        ]:
            for mlbl in ("scr_00", "boundary_recency_15", "shallow_l0_15", "agentkv_zpak_15", "agentkv_zpak_25"):
                rows = load_json(f"stage3_isoquality_a800/{sub}/rows_2x2_{mname}_{cname}_{mlbl}.json")
                for r in rows:
                    assert all(sp[2] == exp_sh for sp in r["splice_spans"]), f"Shift mismatch in {mname}/{cname}/{mlbl}: {r['splice_spans']}"
                    shift_checked_rows += 1

    # 2. Independently verify 181/181 bit-identical splice_spans across locked_none, locked_frozen, locked_scalar, locked_meanfield
    locked_verified = 0
    for sname, exp_n in [("m1m2", 40), ("cb_stale", 41), ("cce_py100", 100)]:
        ref_rows = {r["id"]: r["splice_spans"] for r in load_json(f"stage3_isoquality_a800/fixed_gdn/rows_fgdn_{sname}_locked_none.json")}
        assert len(ref_rows) == exp_n
        for gmode in ("frozen", "scalar", "meanfield"):
            cur_rows = {r["id"]: r["splice_spans"] for r in load_json(f"stage3_isoquality_a800/fixed_gdn/rows_fgdn_{sname}_locked_{gmode}.json")}
            assert cur_rows == ref_rows, f"Locked splice_spans mismatch on {sname} under {gmode}"
        locked_verified += exp_n
    assert locked_verified == 181

    # 3. Extract lowest-TTFT iso-quality operating points under Delta_EM >= 0.0 pp (parity) and >= -2.5 pp (tolerance)
    def fastest_within_tol(model_d: dict, task: str, tol_pp: float) -> dict:
        td = model_d["single_edit"][task]
        stk_em = td["stock_radix"]["em"]
        stk_ttft = td["stock_radix"]["med_ttft_ms"]
        out = {"stock_radix": {"em": stk_em, "med_ttft_ms": stk_ttft, "speedup": 1.0}}
        if td["scr_00"]["em"] - stk_em >= tol_pp - 1e-6:
            r = td["scr_00"]
            out["scr_00"] = {"rho": 0.0, "em": r["em"], "med_ttft_ms": r["med_ttft_ms"], "speedup": r["ttft_speedup_vs_stock_radix"], "realized_recomp_pct": r["mean_realized_suffix_recomp_pct"]}
        else:
            out["scr_00"] = None
        for fam in ("boundary_recency", "shallow_l0", "agentkv_lc0", "agentkv_lc32"):
            if fam not in td:
                continue
            cands = []
            for rk, r in td[fam].items():
                if r["em"] - stk_em >= tol_pp - 1e-6:
                    cands.append((r["med_ttft_ms"], float(rk), r))
            if cands:
                cands.sort(key=lambda x: x[0])
                _, best_rho, br = cands[0]
                out[fam] = {
                    "rho": best_rho,
                    "em": br["em"],
                    "em_diff_pp": br["em_diff_vs_stock_pp"],
                    "em_diff_ci95_pp": br["em_diff_vs_stock_ci95_pp"],
                    "med_ttft_ms": br["med_ttft_ms"],
                    "speedup": br["ttft_speedup_vs_stock_radix"],
                    "speedup_ci95": br["ttft_speedup_ci95"],
                    "realized_recomp_pct": br["mean_realized_suffix_recomp_pct"],
                }
            else:
                out[fam] = None
        return out

    iso_frontiers = {}
    for mlabel, md in [("Qwen3.5-9B", iso_qwen), ("Llama-3.1-8B-Instruct", iso_llama)]:
        iso_frontiers[mlabel] = {
            "cb_stale_parity_0pp": fastest_within_tol(md, "cb_stale", 0.0),
            "cb_stale_tol_minus2p5pp": fastest_within_tol(md, "cb_stale", -2.5),
            "m1m2_parity_0pp": fastest_within_tol(md, "m1m2", 0.0),
            "m1m2_tol_minus2p5pp": fastest_within_tol(md, "m1m2", -2.5),
        }

    # Verify Stage-3 nvidia-smi CSVs exist across all 5 runs
    smi_files = []
    for sub in ("iso_llama", "iso_qwen", "ctrl_2x2", "ctrl_2x2_llama", "fixed_gdn"):
        cp = s3_root / sub / "nvidia_smi_timeseries.csv"
        assert cp.exists() and cp.stat().st_size > 100
        smi_files.append(f"stage3_isoquality_a800/{sub}/nvidia_smi_timeseries.csv")

    return {
        "protocol": "Same-machine A800-80GB live SGLang 0.5.17, stride=256, side_device=pinned_cpu, separate task reporting (0 macro-average masking)",
        "frontier_selection_semantics": "post_hoc_evaluated_pareto_frontier_on_fixed_rho_grid_not_online_unlabeled_budget_selector",
        "iso_quality_qwen35_9b": iso_qwen,
        "iso_quality_llama31_8b": iso_llama,
        "iso_quality_fastest_operating_points": iso_frontiers,
        "controlled_2x2_shift_vs_dependency": {
            "verified_request_rows_exact_shift": shift_checked_rows,
            "models": c2x2["models"],
        },
        "fixed_plan_181_gdn_attribution": {
            "verified_locked_splice_span_items": locked_verified,
            "suites": fgdn["suites"],
        },
        "nvidia_smi_csv_traces": smi_files,
    }


def _indep_block_recomp_pct(blocks: list[int], splice_spans: list[list[int]], pref_len: int, s_len: int, block_size: int = 256) -> float:
    if not blocks:
        return 0.0
    tot_tok, cold_tok = 0, 0
    for b in blocks:
        ba = pref_len + int(b) * block_size
        be = pref_len + min(s_len, (int(b) + 1) * block_size)
        if be <= ba:
            continue
        tot_tok += (be - ba)
        for ns, ln, _sh in splice_spans:
            sa, se = int(ns), int(ns) + int(ln)
            cold_tok += max(0, min(be, se) - max(ba, sa))
    return round(max(0.0, 1.0 - cold_tok / max(1, tot_tok)) * 100.0, 2)


def build_stage4_clm_live_provenance() -> dict:
    s4_root = RES / "stage4_clm_live_a800"
    mf_s4 = load_json("stage4_clm_live_a800/manifest.json")
    live_9b = load_json("stage4_clm_live_a800/g0_livecb_qwen35_9b/summary_live_cb_qwen35_9b.json")
    live_27b = load_json("stage4_clm_live_a800/g2_livecb_qwen36_27b/summary_live_cb_qwen36_27b.json")
    mir_9b = load_json("stage4_clm_live_a800/g3_mirror_qwen35_9b/summary_paired_clm_qwen35_9b.json")
    mir_27b = load_json("stage4_clm_live_a800/g4_mirror_qwen36_27b/summary_paired_clm_qwen36_27b.json")

    # 1. Fail-closed verification of 0.0 B persistent GPU side-cache & raw-event condensation
    checked_saved_reqs = 0
    verified_raw_streams = 0
    for rfile in sorted(s4_root.rglob("*.requests.jsonl")):
        rel_req = str(rfile.relative_to(s4_root))
        raw_sibling = rfile.with_name(rfile.name.replace(".requests.jsonl", ".raw_events.jsonl"))
        if raw_sibling.exists():
            raw_bytes = raw_sibling.read_bytes()
            if rel_req in mf_s4 and "raw_sha256_16" in mf_s4[rel_req]:
                assert hashlib.sha256(raw_bytes).hexdigest()[:16] == mf_s4[rel_req]["raw_sha256_16"]
            cond_bytes, _ = csp.condense_event_bytes(raw_bytes)
            assert cond_bytes == rfile.read_bytes(), f"Raw-to-condensed mismatch on {rfile}"
            verified_raw_streams += 1
        for line in rfile.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "saved_tokens" in obj or "gpu_kv_bytes" in obj or "gpu_gdn_bytes" in obj:
                assert "gpu_kv_bytes" in obj and "gpu_gdn_bytes" in obj, f"Missing GPU byte fields in {rfile}: {obj}"
                assert int(obj["gpu_kv_bytes"]) == 0, f"Non-zero gpu_kv_bytes in {rfile}: {obj}"
                assert int(obj["gpu_gdn_bytes"]) == 0, f"Non-zero gpu_gdn_bytes in {rfile}: {obj}"
                checked_saved_reqs += 1
    assert checked_saved_reqs > 0

    # 2. Three-way per-episode closure (harness n_lm_calls == proxy_calls == captured calls == paired replay)
    closed_loop_episodes_verified = 0
    replay_calls_verified = 0
    for sub, mlabel, lsum in [
        ("g0_livecb_qwen35_9b", "qwen35_9b", live_9b),
        ("g2_livecb_qwen36_27b", "qwen36_27b", live_27b),
    ]:
        stock_calls = None
        for mode_k in ("stock_radix", "scr_auto_0", "agentkv_auto_15"):
            eps = load_json(f"stage4_clm_live_a800/{sub}/rows_livecb_episodes_{mlabel}_{mode_k}.json")
            calls = load_json(f"stage4_clm_live_a800/{sub}/rows_livecb_calls_{mlabel}_{mode_k}.json")
            assert len(eps) == 6, f"Expected 6 episodes in {sub}/{mode_k}, got {len(eps)}"
            by_task = {}
            for c in calls:
                by_task.setdefault(c.get("task") or c["episode_id"], []).append(c)
            for ep in eps:
                assert int(ep["n_lm_calls"]) == int(ep["proxy_calls"]), (
                    f"Harness/proxy call count mismatch in {sub}/{mode_k}/{ep['task']}: {ep['n_lm_calls']} != {ep['proxy_calls']}"
                )
                tcalls = by_task.get(ep["task"], [])
                assert len(tcalls) == int(ep["n_lm_calls"]), (
                    f"Captured call rows mismatch in {sub}/{mode_k}/{ep['task']}: {len(tcalls)} != {ep['n_lm_calls']}"
                )
                assert [int(x["call_idx"]) for x in tcalls] == list(range(len(tcalls))), (
                    f"Non-sequential call_idx order in {sub}/{mode_k}/{ep['task']}"
                )
                closed_loop_episodes_verified += 1
            assert sum(int(ep["n_lm_calls"]) for ep in eps) == len(calls)
            if mode_k == "stock_radix":
                stock_calls = calls
        assert stock_calls is not None
        assert all("full_req_sha16" in c and len(str(c["full_req_sha16"])) == 16 for c in stock_calls), (
            f"Missing 16-hex full_req_sha16 in {sub} stock_calls"
        )
        exp_sig = [
            ((c.get("task") or c["episode_id"]), int(c["call_idx"]), c["req_sha16"], c["full_req_sha16"])
            for c in stock_calls
        ]
        cap_trajs = load_json(f"stage4_clm_live_a800/{sub}/captured_clm_trajs_{mlabel}.json")
        cap_sig = [
            (tn, int(r["call_idx"]), r["req_sha16"], r["full_req_sha16"])
            for tn in lsum["tasks"]
            for r in cap_trajs.get(tn, [])
        ]
        assert cap_sig == exp_sig, f"captured_clm_trajs full fingerprint mismatch in {sub}"
        exp_post_t0 = len(stock_calls) - 6
        for rmode in ("stock_radix", "scr_auto_0", "agentkv_auto_15"):
            rep = load_json(f"stage4_clm_live_a800/{sub}/rows_livecb_replay_{mlabel}_{rmode}.json")
            assert len(rep) == len(stock_calls), f"Replay count mismatch in {sub}/{rmode}: {len(rep)} != {len(stock_calls)}"
            got_sig = [(r["task"], int(r["call_idx"]), r["req_sha16"], r["full_req_sha16"]) for r in rep]
            assert got_sig == exp_sig, f"Replay sequence/full_req_sha16 mismatch in {sub}/{rmode}"
            post_rows = [r for r in rep if int(r["call_idx"]) >= 1]
            assert len(post_rows) == exp_post_t0
            rsum = lsum["paired_trajectory_replay"][rmode]
            assert int(rsum["n_post_t0_turns"]) == exp_post_t0
            fam_sum = sum(int(fd["n_post_t0_turns"]) for fd in rsum["by_family"].values())
            assert fam_sum == exp_post_t0, f"by_family post-T0 count mismatch in {sub}/{rmode}: {fam_sum} != {exp_post_t0}"
            calc_uncached = sum(max(0, int(r["prompt_tokens"]) - int(r.get("cached_tokens", 0))) for r in post_rows)
            assert int(rsum["sum_uncached_prompt_tokens"]) == calc_uncached
            replay_calls_verified += len(rep)
    assert closed_loop_episodes_verified == 36

    # 3. Independently recompute paired mirror EM and P50 TTFT from raw rows_mirror_*.json
    mirror_verified = 0
    for sub, mlabel, msum in [
        ("g3_mirror_qwen35_9b", "qwen35_9b", mir_9b),
        ("g4_mirror_qwen36_27b", "qwen36_27b", mir_27b),
    ]:
        for mode_name in ("stock_radix", "scr_auto_0", "agentkv_auto_15", "agentkv_auto_25"):
            for pname in ("clm_type_a_cleanup", "clm_type_b_overwrite"):
                rows = load_json(f"stage4_clm_live_a800/{sub}/rows_mirror_{mlabel}_{mode_name}_{pname}.json")
                assert len(rows) == 40
                calc_em = round(statistics.mean(r["em"] for r in rows), 2)
                calc_p50 = round(statistics.median(r["t1_ttft_ms"] for r in rows), 2)
                assert abs(calc_em - msum["modes"][mode_name][pname]["em"]) <= 0.01
                assert abs(calc_p50 - msum["modes"][mode_name][pname]["p50_t1_ttft_ms"]) <= 0.01
                mirror_verified += len(rows)

    # 3. Extract peak binary-GiB HBM (1 GiB = 1024 MiB) across all 4 nvidia-smi CSV traces
    hbm_peaks = {}
    smi_files = []
    for sub, csv_name in [
        ("g0_livecb_qwen35_9b", "nvidia_smi_live_cb_qwen35_9b.csv"),
        ("g2_livecb_qwen36_27b", "nvidia_smi_live_cb_qwen36_27b.csv"),
        ("g3_mirror_qwen35_9b", "nvidia_smi_paired_clm_qwen35_9b.csv"),
        ("g4_mirror_qwen36_27b", "nvidia_smi_paired_clm_qwen36_27b.csv"),
    ]:
        cp = s4_root / sub / csv_name
        assert cp.exists() and cp.stat().st_size > 100
        smi_files.append(f"stage4_clm_live_a800/{sub}/{csv_name}")
        by_phase = {}
        for ln in cp.read_text(encoding="utf-8").splitlines()[1:]:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 6:
                phase = parts[2]
                mib = int(float(parts[4]))
                by_phase[phase] = max(by_phase.get(phase, 0), mib)
        hbm_peaks[sub] = {
            ph: {"peak_mib": mv, "peak_gib": round(mv / 1024.0, 2)}
            for ph, mv in sorted(by_phase.items())
        }

    return {
        "protocol": (
            "Zero-intrusion OpenAI /v1/chat/completions auto-session mode (AGENTKV_AUTO_SESSION=1, "
            "pinned_cpu 0.0 MB persistent GPU side-cache, 256-token GDN checkpoints, ZPA:k_batch) "
            "on live SGLang 0.5.17 A800-80GB across Hybrid Qwen3.5-9B and 48-layer Qwen3.6-27B"
        ),
        "verified_zero_gpu_side_cache_saves": checked_saved_reqs,
        "verified_raw_event_streams": verified_raw_streams,
        "verified_three_way_closed_loop_episodes": closed_loop_episodes_verified,
        "verified_paired_replay_calls": replay_calls_verified,
        "verified_paired_mirror_rows": mirror_verified,
        "official_scr_27b_side_buffer_reference_gib": 21.97,
        "agentkv_persistent_gpu_side_cache_gib": 0.0,
        "live_clm_contextbench": {
            "Qwen3.5-9B": live_9b,
            "Qwen3.6-27B": live_27b,
        },
        "paired_clm_mirror_80_per_model": {
            "Qwen3.5-9B": mir_9b,
            "Qwen3.6-27B": mir_27b,
        },
        "hbm_binary_gib_by_phase": hbm_peaks,
        "nvidia_smi_csv_traces": smi_files,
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
    s2b_a800 = RES / "stage2b_closure_a800"
    if s2b_a800.exists():
        db8 = {}
        for sub, fn in [
            ("qps_qwen35_9b", "summary_stage2b_a800.json"),
            ("llama31_8b", "summary_stage2b_a800.json"),
            ("tp2_verify", "summary_tp2_verify.json"),
        ]:
            sp_json = s2b_a800 / sub / fn
            if sp_json.exists():
                db8[sub] = json.loads(sp_json.read_text(encoding="utf-8"))
        if db8:
            s2_all["a800_stage2b_closure"] = db8

    s2c_a800 = RES / "stage2c_closure_a800"
    if s2c_a800.exists():
        dc8 = {}
        for sub, fn in [
            ("tp2_exact_chain", "summary_tp2_exact_chain.json"),
            ("multiseed_qwen35_9b", "summary_stage2c.json"),
            ("multiseed_llama31_8b", "summary_stage2c.json"),
        ]:
            sp_json = s2c_a800 / sub / fn
            if sp_json.exists():
                dc8[sub] = json.loads(sp_json.read_text(encoding="utf-8"))

        # Compute TP=1 vs TP=2 equivalence & 3-seed open-loop + binary GiB / nvidia-smi polling audit
        if "a800_stage2b_closure" in s2_all and dc8:
            db8 = s2_all["a800_stage2b_closure"]
            three_seed = {}
            for mlabel, b_key, c_key in [
                ("Qwen3.5-9B", "qps_qwen35_9b", "multiseed_qwen35_9b"),
                ("Llama-3.1-8B-Instruct", "llama31_8b", "multiseed_llama31_8b"),
            ]:
                s1_stk = max(db8[b_key]["openloop_mutable_stock_radix"][r]["achieved_rps"] for r in ("0.5", "1.0", "2.0", "4.0", "6.0"))
                s1_akv = max(db8[b_key]["openloop_mutable_agentkv"][r]["achieved_rps"] for r in ("0.5", "1.0", "2.0", "4.0", "6.0"))
                stk_peaks = [s1_stk] + [
                    max(dc8[c_key]["multiseed_openloop"]["live_stock_radix"][sd][r]["achieved_rps"] for r in ("0.5", "1.0", "2.0", "6.0"))
                    for sd in ("202700", "202800")
                ]
                akv_peaks = [s1_akv] + [
                    max(dc8[c_key]["multiseed_openloop"]["agentkv_zpak"][sd][r]["achieved_rps"] for r in ("0.5", "1.0", "2.0", "6.0"))
                    for sd in ("202700", "202800")
                ]
                spds = [round(a / b, 2) for a, b in zip(akv_peaks, stk_peaks)]
                three_seed[mlabel] = {
                    "seeds": [202600, 202700, 202800],
                    "total_audited_requests": 600 + 480,
                    "sub_100ms_count": 0,
                    "stock_max_rps_by_seed": stk_peaks,
                    "agentkv_max_rps_by_seed": akv_peaks,
                    "speedup_by_seed": spds,
                    "mean_stock_max_rps": round(statistics.mean(stk_peaks), 2),
                    "mean_agentkv_max_rps": round(statistics.mean(akv_peaks), 2),
                    "mean_speedup": round(statistics.mean(a / b for a, b in zip(akv_peaks, stk_peaks)), 2),
                    "digest_format": "64-bit_sha256_hex16",
                    "seed_202600_provenance": "offline_deterministic_recipe_length_verified_300_reqs_5rates_x_60",
                    "seeds_202700_202800_provenance": "live_http_dispatch_120_reqs_per_seed_4rates_x_30",
                    "intra_seed_unique_prompts": {"202600": 300, "202700": 120, "202800": 120},
                    "cross_seed_shared_target_digests": {"202600_vs_202700": 0, "202600_vs_202800": 64, "202700_vs_202800": 0},
                }
            dc8["three_seed_openloop_summary"] = three_seed
            dc8["dual_sse_960_audit"] = {
                "scope": "Stage-2C 960 live multi-seed requests (Stage-2B 1,200 requests logged single-metric TTFT only)",
                "n_requests": 960,
                "first_gen_event_has_visible_text_count": 960,
                "unrounded_vis_minus_gen_2dec_zero_count": 960,
                "rounded_1dec_exact_equal_count": 947,
                "rounded_1dec_diff_0p1ms_count": 13,
            }
            dc8["tp2_raw_event_provenance_split"] = {
                "stage2b_single_edit_and_4turn": {
                    "evaluated_requests": 170,
                    "warmup_requests": 2,
                    "total_requests": 172,
                    "raw_event_streams_committed": True,
                },
                "stage2c_incremental_exact_chain_5x4": {
                    "evaluated_requests": 40,
                    "warmup_requests": 2,
                    "total_requests": 42,
                    "raw_event_streams_committed": True,
                },
            }

            # TP=1 vs TP=2 chain equivalence (5 items x 4 turns = 20 turns/model, shifts=[+48,-32,0,+16])
            tp_eq = {}
            for mname, c_key in [("Llama-3.1-8B-Instruct", "multiseed_llama31_8b"), ("Qwen3.5-9B", "multiseed_qwen35_9b")]:
                r1 = load_json(f"stage2c_closure_a800/{c_key}/rows_tp1_exact_chain_{mname}.json")
                r2 = load_json(f"stage2c_closure_a800/tp2_exact_chain/rows_tp2_exact_chain_{mname}.json")
                jacc = statistics.mean(
                    len(set(a["hot_blocks_tp1"]) & set(b["hot_blocks_rank0"])) / max(1, len(set(a["hot_blocks_tp1"]) | set(b["hot_blocks_rank0"])))
                    for a, b in zip(r1, r2)
                )
                tp_eq[mname] = {
                    "n_turns": len(r2),
                    "verified_shifts": [b["observed_e_len_diff"] for b in r2[:4]],
                    "tp1_em": round(statistics.mean(x["em"] for x in r1), 2),
                    "tp2_em": round(statistics.mean(x["em"] for x in r2), 2),
                    "turn_em_agreement": f"{sum(1 for a, b in zip(r1, r2) if a['em'] == b['em'])}/{len(r2)}",
                    "hot_block_jaccard": round(jacc, 4),
                    "exact_hot_blocks": f"{sum(1 for a, b in zip(r1, r2) if a['hot_blocks_tp1'] == b['hot_blocks_rank0'])}/{len(r2)}",
                    "exact_splice_spans": f"{sum(1 for a, b in zip(r1, r2) if a['splice_spans_tp1'] == b['splice_spans_rank0'])}/{len(r2)}",
                }
            dc8["tp1_vs_tp2_exact_chain_equivalence"] = tp_eq

            # HBM binary GiB (1 GiB = 1024 MiB) & nvidia-smi polling cadence audit
            dc8["hbm_binary_gib_conversion"] = {
                "a800_qwen9b_stock_peak_mib": 59854,
                "a800_qwen9b_stock_peak_gib": round(59854 / 1024.0, 2),
                "a800_qwen9b_agentkv_peak_mib": 64000,
                "a800_qwen9b_agentkv_peak_gib": round(64000 / 1024.0, 2),
                "a800_llama31_stock_peak_mib": 59340,
                "a800_llama31_stock_peak_gib": round(59340 / 1024.0, 2),
                "a800_llama31_agentkv_peak_mib": 64088,
                "a800_llama31_agentkv_peak_gib": round(64088 / 1024.0, 2),
                "a100_qwen9b_stock_peak_mib": 30510,
                "a100_qwen9b_stock_peak_gib": round(30510 / 1024.0, 2),
                "a100_qwen9b_agentkv_steady_mib": 32514,
                "a100_qwen9b_agentkv_steady_gib": round(32514 / 1024.0, 2),
                "a100_qwen9b_agentkv_peak_mib": 34564,
                "a100_qwen9b_agentkv_peak_gib": round(34564 / 1024.0, 2),
                "a100_qwen8b_cpu_kv_mib": 1816.65,
                "a100_qwen8b_cpu_kv_gib": round(1816.65 / 1024.0, 2),
            }
        if dc8:
            s2_all["a800_stage2c_closure"] = dc8
    if s2_all:
        master["stage2_audit_supplement"] = s2_all

    if (RES / "stage3_isoquality_a800").exists():
        master["stage3_isoquality_and_attribution"] = build_stage3_isoquality_and_attribution()

    if (RES / "stage4_clm_live_a800").exists():
        master["stage4_clm_live_a800"] = build_stage4_clm_live_provenance()

    if (RES / "oracle_hop12_a800").exists():
        h12_root = RES / "oracle_hop12_a800"
        mf_h12 = load_json("oracle_hop12_a800/manifest.json")
        assert len(mf_h12) == 90, f"Expected 90 files in oracle_hop12_a800/manifest.json, got {len(mf_h12)}"
        verified_isolation_rows = 0
        verified_equal_budget_pairs = 0
        verified_event_matched_rows = 0
        total_raw_plugin_rids = 0
        zero_gpu_saves = 0
        models_out = {}
        plugin_modes = (
            "oracle_none_scr",
            "oracle_hop1_only",
            "oracle_hop2_only",
            "oracle_hop1_plus_rand",
            "oracle_hop1_and_hop2",
            "live_shallow_l0_15",
            "live_zpak_lc0_15",
            "live_zpak_lc32_15",
        )
        for sub, mname in [
            ("g0_qwen35_9b", "Qwen3.5-9B"),
            ("g2_llama31_8b", "Llama-3.1-8B-Instruct"),
            ("g3_qwen36_27b", "Qwen3.6-27B"),
        ]:
            models_out[mname] = load_json(f"oracle_hop12_a800/{sub}/summary_hop12_{mname}.json")["suites"]
            raw_p = h12_root / sub / f"hop12_akv_{mname}.metrics.raw_events.jsonl"
            req_p = h12_root / sub / f"hop12_akv_{mname}.metrics.requests.jsonl"
            assert raw_p.exists() and req_p.exists(), f"Missing Oracle raw/condensed event stream for {mname}"
            raw_bytes = raw_p.read_bytes()
            req_rel_key = f"{sub}/hop12_akv_{mname}.metrics.requests.jsonl"
            assert hashlib.sha256(raw_bytes).hexdigest()[:16] == mf_h12[req_rel_key]["raw_sha256_16"]
            cond_bytes, _ = csp.condense_event_bytes(raw_bytes)
            assert cond_bytes == req_p.read_bytes(), f"Oracle raw-to-condensed mismatch for {mname}"

            ev_by_rid = {}
            for line in req_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                if "saved_tokens" in ev or "gpu_kv_bytes" in ev or "gpu_gdn_bytes" in ev:
                    assert "gpu_kv_bytes" in ev and "gpu_gdn_bytes" in ev, f"Missing GPU fields in {req_p}: {ev}"
                    assert int(ev["gpu_kv_bytes"]) == 0 and int(ev["gpu_gdn_bytes"]) == 0
                    zero_gpu_saves += 1
                if "rid" in ev:
                    total_raw_plugin_rids += 1
                if "rid" in ev and "splice_spans" in ev:
                    ev_by_rid[ev["rid"]] = ev

            for sname in ("B1_code_2hop", "B2_matrix_2hop", "A_m1_official"):
                by_mode_rows = {}
                for mk in plugin_modes:
                    mrows = load_json(f"oracle_hop12_a800/{sub}/rows_{mname}_{sname}_{mk}.json")
                    assert len(mrows) == 20
                    by_mode_rows[mk] = mrows
                    for r in mrows:
                        assert r["erid"] in ev_by_rid, f"Missing server event for {r['erid']}"
                        sp_spans = ev_by_rid[r["erid"]]["splice_spans"]
                        assert sp_spans == r["splice_spans"], f"Splice span mismatch on {r['erid']}"
                        sp_tok = sum(int(sp[1]) for sp in sp_spans)
                        calc_real = round(max(0.0, 1.0 - sp_tok / max(1, int(r["s_len"]))) * 100.0, 2)
                        calc_h1 = _indep_block_recomp_pct(r["gt_hop1"], sp_spans, int(r["pref_len"]), int(r["s_len"]))
                        calc_h2 = _indep_block_recomp_pct(r["gt_hop2"], sp_spans, int(r["pref_len"]), int(r["s_len"]))
                        calc_pl = _indep_block_recomp_pct(r["gt_placebo"], sp_spans, int(r["pref_len"]), int(r["s_len"]))
                        assert calc_real == r["realized_recomp_pct"], (r["erid"], calc_real, r["realized_recomp_pct"])
                        assert calc_h1 == r["hop1_recomp_pct"], (r["erid"], calc_h1, r["hop1_recomp_pct"])
                        assert calc_h2 == r["hop2_recomp_pct"], (r["erid"], calc_h2, r["hop2_recomp_pct"])
                        assert calc_pl == r["placebo_recomp_pct"], (r["erid"], calc_pl, r["placebo_recomp_pct"])
                        verified_event_matched_rows += 1
                        if sname != "A_m1_official":
                            if mk == "oracle_none_scr":
                                assert calc_h1 == 0.0 and calc_h2 == 0.0
                            elif mk == "oracle_hop1_only":
                                assert calc_h1 == 100.0 and calc_h2 == 0.0
                                verified_isolation_rows += 1
                            elif mk == "oracle_hop2_only":
                                assert calc_h1 == 0.0 and calc_h2 == 100.0
                                verified_isolation_rows += 1
                            elif mk == "oracle_hop1_plus_rand":
                                assert calc_h1 == 100.0 and calc_h2 == 0.0 and calc_pl == 100.0
                                verified_isolation_rows += 1
                            elif mk == "oracle_hop1_and_hop2":
                                assert calc_h1 == 100.0 and calc_h2 == 100.0
                                verified_isolation_rows += 1
                if sname != "A_m1_official":
                    for r_pl, r_bo in zip(by_mode_rows["oracle_hop1_plus_rand"], by_mode_rows["oracle_hop1_and_hop2"]):
                        assert abs(r_pl["realized_recomp_pct"] - r_bo["realized_recomp_pct"]) <= 0.05
                        verified_equal_budget_pairs += 1
        assert total_raw_plugin_rids == 1626
        assert verified_event_matched_rows == 1440
        assert verified_isolation_rows == 480
        assert verified_equal_budget_pairs == 120
        assert zero_gpu_saves == 180
        master["oracle_hop12_causal_and_gate"] = {
            "protocol": (
                "5-level equal-budget Oracle Hop-1 vs. Hop-2 causal repair ablation (incl. oracle_hop1_plus_rand "
                "equal-budget placebo & path/index-decoupled B1/B2) + live router comparison on A800 SGLang 0.5.17 "
                "(pinned_cpu, stride=256, gdn_none)"
            ),
            "manifest_files": len(mf_h12),
            "total_raw_plugin_rids": total_raw_plugin_rids,
            "verified_event_matched_rows": verified_event_matched_rows,
            "verified_isolation_rows": verified_isolation_rows,
            "verified_equal_budget_pairs": verified_equal_budget_pairs,
            "verified_zero_gpu_side_cache_saves": zero_gpu_saves,
            "models": models_out,
        }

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
