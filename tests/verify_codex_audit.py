# SPDX-License-Identifier: Apache-2.0
"""Automated Codex Adversarial Audit Verification Suite.

Verifies manuscript-to-JSON consistency across `paper/main.tex`, `paper/main_zh.tex`,
`paper/agentkv_final_scheme.md`, `README.md`, `paper/references.bib`, figure scripts,
and `results/provenance_master.json`.
"""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RES = ROOT / "results"


class CodexAuditVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.en = (PAPER / "main.tex").read_text(encoding="utf-8")
        cls.zh = (PAPER / "main_zh.tex").read_text(encoding="utf-8")
        cls.scheme = (PAPER / "agentkv_final_scheme.md").read_text(encoding="utf-8")
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")
        cls.bib = (PAPER / "references.bib").read_text(encoding="utf-8")
        cls.master = json.loads((RES / "provenance_master.json").read_text(encoding="utf-8"))

    def test_no_unbacked_historical_claims_anywhere(self):
        forbidden = [
            "17.28",
            "16.15",
            "Qwen3.8",
            "Qwen3-14B",
            "Qwen3-32B",
            "0.00264",
            "0.5119",
            "8/20",
            "7/20",
            "750 items",
            "750 题",
            "0.0042",
            "0.0037",
            "339 ultra-slow",
            "339 个",
            "0.0145",
        ]
        for doc_name, txt in [
            ("main.tex", self.en),
            ("main_zh.tex", self.zh),
            ("agentkv_final_scheme.md", self.scheme),
            ("README.md", self.readme),
        ]:
            for bad in forbidden:
                self.assertNotIn(bad, txt, f"Unbacked legacy string {bad!r} still present in {doc_name}")
        # Verify zero missing U+2605 star glyphs in Chinese XeLaTeX manuscript
        self.assertNotIn("\u2605", self.zh, "Literal U+2605 star glyph must use $\\star$ in main_zh.tex")

    def test_all_15_table_discrepancies_resolved_in_both_manuscripts(self):
        t2 = self.master["table2_unified"]
        self.assertEqual(t2["Qwen3-8B"]["agentkv_zpak_15"]["cb_em"], 70.73)
        self.assertEqual(t2["Qwen3-8B"]["agentkv_zpak_15"]["macro3_em"], 58.01)
        self.assertEqual(t2["Qwen3-8B"]["agentkv_zpak_15"]["speedup_range"], [1.6, 3.9])
        self.assertEqual(t2["Qwen3.5-9B"]["scr_0pct"]["speedup_range"], [1.88, 6.47])
        self.assertEqual(t2["Qwen3.5-9B"]["agentkv_zpak_15"]["macro3_em"], 66.33)

        required_tokens = [
            "70.73\\% ($>$Stock)",
            "58.01\\%",
            "1.60$\\times$--3.90$\\times$",
            "1.88$\\times$--6.47$\\times$",
            "60.83 (-0.02)",
            "66.33\\%",
            # Table 1: both 8B & 9B Aider-SWE and both 27B horizons
            "13.92\\%",
            "0.87$\\times$",
            "16.46\\%",
            "1.17$\\times$",
            "2.32$\\times$",
            # Table 3: Llama-3.1 L2 row & corrected 9B J6 cells
            "35/100",
            "18.7\\%",
            "12.61",
            "95 / 100 / 100\\%",
            "75.6 / 78.0 / 82.9\\%",
            "64.4\\%",
            "58.6\\%",
            # Math & notation fixes: distinct contraction symbol \bar{\alpha} and first-order meanfield
            "\\bar{\\alpha}",
            "g_t - \\beta_t/d_k",
        ]
        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh)]:
            for tok in required_tokens:
                self.assertIn(tok, txt, f"Expected verified token {tok!r} missing from {doc_name}")
            self.assertNotIn("60.83 (=Stock)", txt, f"False '=Stock' label still in {doc_name}")

    def test_bibtex_zero_placeholders_and_zero_unused_keys(self):
        self.assertNotIn("Authors}}", self.bib, "Collective placeholder author still in references.bib")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", self.bib))
        self.assertGreaterEqual(len(bib_keys), 25)

        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh)]:
            cited = set()
            for grp in re.findall(r"\\cite\w*\{([^}]+)\}", txt):
                for k in grp.split(","):
                    cited.add(k.strip())
            missing_in_bib = cited - bib_keys
            unused_in_doc = bib_keys - cited
            self.assertEqual(missing_in_bib, set(), f"Undefined citation keys in {doc_name}: {missing_in_bib}")
            self.assertEqual(unused_in_doc, set(), f"Unused BibTeX keys in {doc_name}: {unused_in_doc}")

    def test_figure_and_plugin_scripts_zero_private_paths_and_all_20_pdfs_exist(self):
        bad_path_prefixes = (
            "/root",
            "/home",
            "/data",
            "/mnt",
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            "Deng.ttf",
        )
        py_targets = list(PAPER.glob("*.py")) + list((ROOT / "src" / "agentkv_sglang_router" / "agentkv").glob("*.py"))
        self.assertGreaterEqual(len(py_targets), 8)
        for py_file in py_targets:
            src = py_file.read_text(encoding="utf-8")
            for bad_prefix in bad_path_prefixes:
                self.assertNotIn(bad_prefix, src, f"Private/system path {bad_prefix!r} found in {py_file.name}")

        # Verify aborted 4-line A100 meanfield log was cleaned
        self.assertFalse(
            (RES / "stage2_audit_202" / "g6_hybrid9b" / "s2_gdn_meanfield.requests.jsonl").exists(),
            "Aborted 4-line s2_gdn_meanfield.requests.jsonl must not remain in stage2_audit_202",
        )

        pdfs = list((PAPER / "figures").glob("*.pdf"))
        self.assertEqual(len(pdfs), 20, f"Expected 20 figure PDFs, found {len(pdfs)}")
        for p in pdfs:
            self.assertGreater(p.stat().st_size, 10_000, f"Figure PDF unexpectedly small: {p}")

        for main_pdf in ("main.pdf", "main_zh.pdf"):
            mp = PAPER / main_pdf
            self.assertTrue(mp.exists() and mp.stat().st_size > 200_000, f"Missing compiled {main_pdf}")

    def test_public_3729_exact_arithmetic_closure(self):
        sig = self.master["public_3729_significance"]
        cb = sig["count_breakdown"]
        self.assertEqual(cb["MemoryAgentBench_Conflict_3models"], 1200)
        self.assertEqual(cb["LongMemEval_All_3models"], 1029)
        self.assertEqual(
            cb["LongMemEval_MultiSession_3models"]
            + cb["LongMemEval_KnowledgeUpdate_3models"]
            + cb["LongMemEval_TemporalReasoning_3models"],
            1029,
        )
        self.assertEqual(cb["CrossCodeEval_Python_3models"], 1500)
        self.assertEqual(
            cb["MemoryAgentBench_Conflict_3models"]
            + cb["LongMemEval_All_3models"]
            + cb["CrossCodeEval_Python_3models"],
            3729,
        )

    def test_stage2_audit_supplement_provenance_and_manuscript_consistency(self):
        s2 = self.master["stage2_audit_supplement"]
        a100_8b = s2["a100_202"]["g4_dense8b"]
        a100_9b = s2["a100_202"]["g6_hybrid9b"]
        a800_9b = s2["a800"]["g6_hybrid9b"]

        # 1. Zero persistent GPU side-cache bytes verified live on both Dense 8B and Hybrid 9B
        self.assertEqual(a100_8b["agentkv_unified_none"]["m1m2_lc0"]["mean_gpu_kv_bytes"], 0.0)
        self.assertEqual(a100_8b["agentkv_unified_none"]["m1m2_lc0"]["mean_gpu_gdn_bytes"], 0.0)
        self.assertEqual(a100_9b["agentkv_unified_none"]["m1m2_lc0"]["mean_gpu_kv_bytes"], 0.0)
        self.assertEqual(a100_9b["agentkv_unified_none"]["m1m2_lc0"]["mean_gpu_gdn_bytes"], 0.0)
        self.assertEqual(a800_9b["agentkv_unified_none"]["m1m2"]["mean_gpu_kv_bytes"], 0.0)
        self.assertEqual(a800_9b["agentkv_unified_none"]["m1m2"]["mean_gpu_gdn_bytes"], 0.0)

        # 2. Same-prompt Stock+Radix 8-turn chain net speedup (incl. Turn-0 capture) & left_ctx=16
        self.assertEqual(a100_8b["agentkv_unified_none"]["m1m2_lc16"]["em"], 82.5)
        self.assertEqual(a100_8b["agentkv_unified_none"]["letta_8turn_20x8"]["chain_total_speedup_with_t0"], 1.53)
        self.assertEqual(a100_9b["agentkv_unified_none"]["letta_8turn_20x8"]["chain_total_speedup_with_t0"], 1.38)
        self.assertEqual(a800_9b["agentkv_unified_none"]["letta_8turn_20x8"]["chain_total_speedup_with_t0"], 2.75)

        # 3. Paired cb_clean (n=72) & unified 256/pinned_cpu/k_batch 4-operator GDN + 8-turn chained differential meanfield
        self.assertEqual(a100_8b["agentkv_unified_none"]["cb_clean_rho00"]["ttft_speedup_vs_stock_radix"], 4.57)
        self.assertEqual(a100_9b["agentkv_unified_none"]["cb_clean_rho00"]["ttft_speedup_vs_stock_radix"], 5.5)
        ug = a800_9b["unified_gdn_ablation_256_pinned_kbatch"]
        self.assertEqual(ug["frozen"]["m1m2"]["em"], 75.0)
        self.assertEqual(ug["scalar"]["cb_stale"]["em"], 90.24)
        self.assertEqual(ug["meanfield"]["m1m2"]["em"], 80.0)
        self.assertEqual(ug["none"]["m1m2"]["em"], 80.0)
        self.assertEqual(ug["meanfield"]["letta_8turn_20x8"]["overall_em"], 90.62)
        self.assertEqual(ug["none"]["letta_8turn_20x8"]["overall_em"], 90.0)

        # 4. Open-loop Poisson QPS (N=60/rate) on A100 & Stage-2B per-request mutable A800 closure
        self.assertEqual(a100_9b["openloop_qps_agentkv"]["0.5"]["slo_2s_pass_pct"], 100.0)
        self.assertEqual(a100_9b["openloop_qps_agentkv"]["6.0"]["achieved_rps"], 1.56)

        s2b = s2["a800_stage2b_closure"]
        for model_tag in ("qps_qwen35_9b", "llama31_8b"):
            for mode_key in ("openloop_mutable_stock_radix", "openloop_mutable_agentkv"):
                for rate in ("0.5", "1.0", "2.0", "4.0", "6.0"):
                    cell = s2b[model_tag][mode_key][rate]
                    self.assertEqual(cell["n_reqs"], 60)
                    self.assertEqual(cell["n_succeeded_16tok"], 60)
                    self.assertEqual(cell["n_sub_100ms"], 0, f"Sub-100ms anomaly in {model_tag}/{mode_key}@{rate}")
                    self.assertGreater(cell["min_total_ttft_ms"], 200.0)
            self.assertEqual(s2b[model_tag]["side_cache_telemetry"]["mean_gpu_kv_bytes"], 0.0)
            self.assertEqual(s2b[model_tag]["side_cache_telemetry"]["mean_gpu_gdn_bytes"], 0.0)

        self.assertEqual(s2b["qps_qwen35_9b"]["openloop_mutable_agentkv"]["6.0"]["achieved_rps"], 1.95)
        self.assertEqual(s2b["llama31_8b"]["openloop_mutable_agentkv"]["6.0"]["achieved_rps"], 2.75)
        self.assertEqual(s2b["llama31_8b"]["left_ctx_layer_grid"]["m1m2_L2_0_31_lc32"]["em"], 72.5)
        self.assertEqual(s2b["llama31_8b"]["left_ctx_layer_grid"]["m1m2_L2_0_31_lc32"]["m1_caller_recall_pct"], 40.0)

        # 5. Raw 1Hz nvidia-smi time-series CSVs & live 2-GPU TP=2 cross-rank consensus logs
        for sub in ("qps_qwen35_9b", "llama31_8b", "tp2_verify"):
            csv_p = RES / "stage2b_closure_a800" / sub / "nvidia_smi_timeseries.csv"
            self.assertTrue(csv_p.exists(), f"Missing nvidia-smi CSV: {csv_p}")
            self.assertGreater(len(csv_p.read_text(encoding="utf-8").splitlines()), 100)

        tp2_models = s2b["tp2_verify"]["models"]
        for mname in ("Llama-3.1-8B-Instruct", "Qwen3.5-9B"):
            cons = tp2_models[mname]["cross_rank_consensus"]
            self.assertEqual(cons["n_routed_requests"], 86)
            self.assertEqual(cons["plan_consensus_pct"], 100.0)
            self.assertEqual(cons["splice_consensus_pct"], 100.0)
        rank1_logs = list((RES / "stage2b_closure_a800" / "tp2_verify").glob("*.rank1.requests.jsonl"))
        self.assertGreaterEqual(len(rank1_logs), 2)

        # 6. Clustered statistical significance verification
        sig = self.master["public_3729_significance"]
        self.assertEqual(sig["total_unique_item_clusters"], 1243)
        self.assertEqual(sig["mab_1200"]["item_clustered_perm_p_10k"], 0.0002)
        self.assertEqual(sig["lme_ms_399"]["item_clustered_perm_p_10k"], 0.0237)
        self.assertEqual(sig["cce_1500"]["mc_perm_p_es_10k"], 0.081)
        self.assertEqual(sig["cce_1500"]["item_clustered_perm_p_es_10k"], 0.0677)

        stage2_tokens = [
            "1.53$\\times$",
            "1.38$\\times$",
            "2.75$\\times$",
            "2.11$\\times$",
            "2.32$\\times$",
            "3.09$\\times$",
            "75.00\\%",
            "90.62\\%",
            "72.50\\%",
            "0.0002",
            "0.0237",
            "172/172",
        ]
        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh)]:
            for tok in stage2_tokens:
                self.assertIn(tok, txt, f"Stage-2/2B verified token {tok!r} missing from {doc_name}")


if __name__ == "__main__":
    unittest.main()
