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
            "750 items",
            "750 题",
            "0.0042",
            "0.0037",
            "339 ultra-slow",
            "339 个",
            "0.0145",
            "59.85\\text{ GiB}",
            "64.00\\text{ GiB}",
            "30.51",
            "32.51",
            "34.56",
            "1.82\\text{ GiB}",
            "1.82 GiB",
            "= 1.8\\%",
            "1.4%–1.8%",
            "1.4\\%--1.8\\%",
            "1,243 independent",
            "1{,}243 independent",
            "45.5/54",
            "= Stock`, `2.27×",
            "> Stock`, `1.69×",
            "852.8K",
            "852,838",
            "70 post-",
            "70 轮 post-",
            "H2 93.0%",
            "H2 93.0\\%",
        ]
        for doc_name, txt in [
            ("main.tex", self.en),
            ("main_zh.tex", self.zh),
            ("agentkv_final_scheme.md", self.scheme),
            ("README.md", self.readme),
        ]:
            for bad in forbidden:
                self.assertNotIn(bad, txt, f"Unbacked legacy string {bad!r} still present in {doc_name}")
            for bad_re in (r"(?<!\d)8/20(?!\d)", r"(?<!\d)7/20(?!\d)"):
                self.assertIsNone(re.search(bad_re, txt), f"Unbacked legacy ratio {bad_re!r} still present in {doc_name}")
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
        import subprocess
        bad_path_prefixes = tuple("/" + seg for seg in ("root", "home", "data", "mnt", "usr/share/fonts", "usr/local/share/fonts")) + ("Deng" + ".ttf",)
        try:
            tracked_py = subprocess.check_output(["git", "ls-files", "*.py"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).splitlines()
            git_set = {ROOT / f for f in tracked_py}
        except Exception:
            git_set = {p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts}
        all_py = sorted(git_set | set(PAPER.glob("*.py")) | set((ROOT / "src").rglob("*.py")) | set((ROOT / "tests").glob("*.py")) | set((ROOT / "scripts").glob("*.py")))
        self.assertGreaterEqual(len(all_py), 50)
        for py_file in all_py:
            if not py_file.exists():
                continue
            src = py_file.read_text(encoding="utf-8")
            for bad_prefix in bad_path_prefixes:
                self.assertNotIn(bad_prefix, src, f"Private/system path {bad_prefix!r} found in {py_file.relative_to(ROOT)}")

        # Verify aborted 4-line A100 meanfield log and 316 residual olq_* lines were cleaned
        self.assertFalse(
            (RES / "stage2_audit_202" / "g6_hybrid9b" / "s2_gdn_meanfield.requests.jsonl").exists(),
            "Aborted 4-line s2_gdn_meanfield.requests.jsonl must not remain in stage2_audit_202",
        )
        s2a_req = (RES / "stage2_audit_a800" / "g6_hybrid9b" / "s2a_zpak_none.requests.jsonl").read_text(encoding="utf-8")
        self.assertNotIn('"olq_', s2a_req, "Residual static open-loop olq_* lines must not remain in s2a_zpak_none.requests.jsonl")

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

        # 6. Clustered statistical significance + MAB 4-split context sensitivity
        sig = self.master["public_3729_significance"]
        self.assertEqual(sig["total_unique_item_clusters"], 1243)
        self.assertEqual(sig["mab_1200"]["item_clustered_perm_p_10k"], 0.0002)
        self.assertEqual(sig["mab_1200"]["shared_context_4split_sensitivity"]["exact_sign_flip_p_16"], 0.125)
        self.assertEqual(sig["lme_ms_399"]["item_clustered_perm_p_10k"], 0.0237)
        self.assertEqual(sig["cce_1500"]["mc_perm_p_es_10k"], 0.081)
        self.assertEqual(sig["cce_1500"]["item_clustered_perm_p_es_10k"], 0.0677)

        # 7. Stage-2C closure: ordered splice_spans consensus (210 eval + 4 warmup = 214),
        #    exact (+48, -32, 0, +16) 5x4=20-turn chains, 3-seed open-loop, dual-SSE, and binary GiB
        s2c = s2["a800_stage2c_closure"]
        hbm = s2c["hbm_binary_gib_conversion"]
        self.assertEqual(hbm["a800_qwen9b_stock_peak_gib"], 58.45)
        self.assertEqual(hbm["a800_qwen9b_agentkv_peak_gib"], 62.5)
        self.assertEqual(hbm["a100_qwen9b_stock_peak_gib"], 29.79)
        self.assertEqual(hbm["a100_qwen9b_agentkv_steady_gib"], 31.75)
        self.assertEqual(hbm["a100_qwen9b_agentkv_peak_gib"], 33.75)
        self.assertEqual(hbm["a100_qwen8b_cpu_kv_gib"], 1.77)

        # Verify raw per-rank SGLang event streams (*.raw_events.jsonl) match manifest raw_sha256_16,
        # reproduce *.requests.jsonl byte-for-byte via condense_event_jsonl(), and achieve 100%
        # cross-rank per-event ordered splice consensus in both Stage-2B (170+2) and Stage-2C (40+2)
        import hashlib, sys, tempfile
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import collect_server_provenance as csp

        stage_counts = {}
        for stage_key, dir_rel, mf_rel, prefix in [
            ("s2b", "stage2b_closure_a800/tp2_verify", "stage2b_closure_a800/manifest.json", "tp2_"),
            ("s2c", "stage2c_closure_a800/tp2_exact_chain", "stage2c_closure_a800/manifest.json", "s2c_tp2_chain_"),
        ]:
            mf = json.loads((RES / mf_rel).read_text(encoding="utf-8"))
            sub_name = Path(dir_rel).name
            ev_cnt, all_cnt = 0, 0
            for mname in ("Llama-3.1-8B-Instruct", "Qwen3.5-9B"):
                stem = f"{prefix}{mname}_zpak" if prefix == "tp2_" else f"{prefix}{mname}"
                for rk in ("", ".rank1"):
                    raw_p = RES / dir_rel / f"{stem}{rk}.raw_events.jsonl"
                    req_p = RES / dir_rel / f"{stem}{rk}.requests.jsonl"
                    self.assertTrue(raw_p.exists(), f"Missing raw rank event stream: {raw_p}")
                    sha16 = hashlib.sha256(raw_p.read_bytes()).hexdigest()[:16]
                    self.assertEqual(sha16, mf[f"{sub_name}/{stem}{rk}.requests.jsonl"]["raw_sha256_16"])
                    out_bytes, info = csp.condense_event_bytes(raw_p.read_bytes())
                    self.assertEqual(out_bytes, req_p.read_bytes())
                    self.assertEqual(info["sha256_16"], hashlib.sha256(req_p.read_bytes()).hexdigest()[:16])
                r0_p = RES / dir_rel / f"{stem}.requests.jsonl"
                r1_p = RES / dir_rel / f"{stem}.rank1.requests.jsonl"
                r0 = {d["rid"]: d for l in r0_p.read_text(encoding="utf-8").splitlines() if "hot_blocks" in (d := json.loads(l))}
                r1 = {d["rid"]: d for l in r1_p.read_text(encoding="utf-8").splitlines() if "hot_blocks" in (d := json.loads(l))}
                self.assertEqual(set(r0), set(r1))
                for rid, d0 in r0.items():
                    d1 = r1[rid]
                    self.assertIn("splice_spans", d0)
                    self.assertGreater(len(d0["splice_spans"]), 0)
                    self.assertEqual(d0["hot_blocks"], d1["hot_blocks"])
                    self.assertEqual(d0["splice_spans"], d1["splice_spans"])
                    all_cnt += 1
                    if not rid.startswith(("wu2_", "wu_c_")):
                        ev_cnt += 1
            stage_counts[stage_key] = (ev_cnt, all_cnt)
        self.assertEqual(stage_counts["s2b"], (170, 172))
        self.assertEqual(stage_counts["s2c"], (40, 42))

        # Verify exact (+48, -32, 0, +16) shifts across all 20 turns/model
        for mname in ("Llama-3.1-8B-Instruct", "Qwen3.5-9B"):
            rows_c = json.loads((RES / "stage2c_closure_a800" / "tp2_exact_chain" / f"rows_tp2_exact_chain_{mname}.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows_c), 20)
            for idx, r in enumerate(rows_c):
                exp_s = [48, -32, 0, 16][idx % 4]
                self.assertEqual(r["observed_e_len_diff"], exp_s)
                self.assertEqual(r["cur_body_tokens"] - r["prev_saved_tokens"], exp_s)
                self.assertTrue(all(sp[2] == exp_s for sp in r["splice_spans_rank0"]))

        stage2_tokens = [
            "1.53$\\times$",
            "1.38$\\times$",
            "2.75$\\times$",
            "2.11$\\times$",
            "2.32$\\times$",
            "3.09$\\times$",
            "1.66\\%",
            "58.45\\text{ GiB}",
            "62.50\\text{ GiB}",
            "29.79\\text{ GiB}",
            "31.75 / 33.75\\text{ GiB}",
            "1.77\\text{ GiB/req}",
            "75.00\\%",
            "90.62\\%",
            "72.50\\%",
            "0.0002",
            "0.0237",
            "0.125",
            "170/170",
            "40/40",
            "45.45/54",
            "947/960",
            "13/960",
        ]
        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh)]:
            for tok in stage2_tokens:
                self.assertIn(tok, txt, f"Stage-2/2B/2C verified token {tok!r} missing from {doc_name}")
            # Both EN & ZH Abstracts must explicitly name Stage-2B & Stage-2C with + 2/2 warmup
            abs_txt = txt.split("\\section{", 1)[0]
            self.assertIn("Stage-2B", abs_txt)
            self.assertIn("Stage-2C", abs_txt)
            self.assertIn("2/2", abs_txt)
        # README must disclose cross-rate RNG formula overlap & same-event sequential perf_counter() rounding
        self.assertIn("seed_base + 100", self.readme)
        self.assertIn("perf_counter()", self.readme)

    def test_official_icml2026_format_anonymity_and_page_limit(self):
        import hashlib
        import shutil
        import subprocess

        # 1. Authentic unmodified official ICML 2026 style & BibTeX files
        sty_sha = hashlib.sha256((PAPER / "icml2026.sty").read_bytes()).hexdigest()
        bst_sha = hashlib.sha256((PAPER / "icml2026.bst").read_bytes()).hexdigest()
        self.assertEqual(sty_sha, "7cdcf90f6a59c5219e7f15c88f7ed09fcaf598dad91e6cdddc4dc3cb0e397a95")
        self.assertEqual(bst_sha, "0ec3d5eb9b02efb7e0b44a32f3775882f42a743d0bdc618f34e6936309b98764")

        # 2. Pure ICML 2026 blind submission structure in main.tex & main_zh.tex
        self.assertIn("\\documentclass{article}", self.en)
        self.assertIn("\\usepackage{icml2026}", self.en)
        self.assertNotIn("\\usepackage[accepted]{icml2026}", self.en)
        self.assertNotIn("\\usepackage[preprint]{icml2026}", self.en)
        self.assertIn("\\printAffiliationsAndNotice{}", self.en)
        self.assertIn("\\section*{Impact Statement}", self.en)
        self.assertIn("\\bibliographystyle{icml2026}", self.en)
        self.assertIn("\\section*{影响声明}", self.zh)
        self.assertIn("\\bibliographystyle{icml2026}", self.zh)

        for forbidden_tex in (
            "\\usepackage",  # checked individually below
        ):
            _ = forbidden_tex
        for bad_layout in (
            "{geometry}",
            "{fullpage}",
            "{savetrees}",
            "{titlesec}",
            "\\linespread",
            "\\setlength{\\parskip}",
            "\\raggedbottom",
            "\\vbadness",
            "\\vfuzz",
            "WarningFilter",
            "\\section*{Acknowledgements}",
        ):
            self.assertNotIn(bad_layout, self.en, f"Template override or non-blind block {bad_layout!r} in main.tex")

        # Single-paragraph abstract per ICML 2026 guidelines
        abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", self.en, flags=re.S)
        self.assertIsNotNone(abs_match)
        self.assertNotIn("\n\n", abs_match.group(1).strip(), "ICML 2026 abstract must be a single paragraph")

        # Double-blind anonymity
        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh)]:
            for leak in ("ziyefbk", "github.com/ziyefbk"):
                self.assertNotIn(leak, txt.lower(), f"Deanonymizing string {leak!r} in {doc_name}")

        # 3. PDF size (<10 MB), US Letter dimensions, Type-1 fonts, and <=8-page main-body verification
        for pdf_name in ("main.pdf", "main_zh.pdf"):
            p = PAPER / pdf_name
            self.assertLess(p.stat().st_size, 10_000_000, f"{pdf_name} exceeds ICML 10MB limit")

        if shutil.which("pdftotext"):
            en_pages = subprocess.check_output(["pdftotext", str(PAPER / "main.pdf"), "-"], text=True).split("\x0c")[:-1]
            self.assertGreaterEqual(len(en_pages), 10)
            full_en_pdf = "\n".join(en_pages)
            for err_banner in (
                "The page layout violates the ICML style",
                "Title Suppressed Due to Excessive Size",
                "AUTHORERR",
                "ziyefbk",
            ):
                self.assertNotIn(err_banner, full_en_pdf)
            self.assertIn("Anonymous Authors", en_pages[0])
            self.assertIn("Preliminary work. Under review by the International Conference", en_pages[0])

            # Main body (through Section 6 Limitations and Conclusion) must finish on or before Page 8 (index <= 7)
            sec6_pages = [idx + 1 for idx, pg in enumerate(en_pages) if "6. Limitations and Conclusion" in pg]
            self.assertEqual(sec6_pages, [8], f"Expected Section 6 on Page 8, found on pages {sec6_pages}")
            for pno in range(9, len(en_pages) + 1):
                pg_txt = en_pages[pno - 1]
                self.assertNotIn("6. Limitations and Conclusion", pg_txt)
                self.assertNotIn("Conclusion. Stateful agents", pg_txt)

            zh_pages = subprocess.check_output(["pdftotext", str(PAPER / "main_zh.pdf"), "-"], text=True).split("\x0c")[:-1]
            zh_sec6_pages = [idx + 1 for idx, pg in enumerate(zh_pages) if "6. 局限性与结论" in pg]
            self.assertTrue(len(zh_sec6_pages) == 1 and zh_sec6_pages[0] <= 8, f"ZH Section 6 exceeded 8 pages: {zh_sec6_pages}")

        if shutil.which("pdfinfo"):
            info = subprocess.check_output(["pdfinfo", str(PAPER / "main.pdf")], text=True)
            self.assertIn("612 x 792 pts (letter)", info)

        if shutil.which("pdffonts"):
            for pdf_name in ("main.pdf", "main_zh.pdf"):
                fonts = subprocess.check_output(["pdffonts", str(PAPER / pdf_name)], text=True)
                self.assertNotIn("Type 3", fonts, f"Type-3 bitmap font detected in {pdf_name}")

    def test_stage3_isoquality_2x2_and_locked_gdn_attribution(self):
        import hashlib

        s3_dir = RES / "stage3_isoquality_a800"
        self.assertTrue(s3_dir.exists())
        mf = json.loads((s3_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(mf), 180)
        for rel_p, meta in mf.items():
            fp = s3_dir / rel_p
            self.assertTrue(fp.exists(), f"Missing Stage-3 provenance file: {fp}")
            if meta["type"] in ("json_verbatim", "csv_verbatim"):
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest()[:16], meta["sha256_16"])

        s3 = self.master["stage3_isoquality_and_attribution"]
        op = s3["iso_quality_fastest_operating_points"]

        # 1. Per-task iso-quality frontiers (no macro-average masking)
        self.assertEqual(op["Qwen3.5-9B"]["cb_stale_parity_0pp"]["agentkv_lc0"]["med_ttft_ms"], 364.6)
        self.assertEqual(op["Qwen3.5-9B"]["m1m2_parity_0pp"]["agentkv_lc0"]["med_ttft_ms"], 545.5)
        self.assertEqual(op["Qwen3.5-9B"]["m1m2_parity_0pp"]["shallow_l0"]["med_ttft_ms"], 845.8)
        self.assertIsNone(op["Qwen3.5-9B"]["m1m2_tol_minus2p5pp"]["boundary_recency"])

        self.assertIsNone(op["Llama-3.1-8B-Instruct"]["cb_stale_tol_minus2p5pp"]["boundary_recency"])
        self.assertIsNone(op["Llama-3.1-8B-Instruct"]["cb_stale_tol_minus2p5pp"]["shallow_l0"])
        self.assertEqual(op["Llama-3.1-8B-Instruct"]["cb_stale_tol_minus2p5pp"]["agentkv_lc0"]["med_ttft_ms"], 252.2)
        self.assertEqual(op["Llama-3.1-8B-Instruct"]["cb_stale_parity_0pp"]["agentkv_lc32"]["em"], 80.49)

        self.assertIsNone(op["Llama-3.1-8B-Instruct"]["m1m2_tol_minus2p5pp"]["boundary_recency"])
        self.assertIsNone(op["Llama-3.1-8B-Instruct"]["m1m2_tol_minus2p5pp"]["shallow_l0"])
        self.assertEqual(op["Llama-3.1-8B-Instruct"]["m1m2_tol_minus2p5pp"]["agentkv_lc32"]["em"], 75.0)
        self.assertEqual(op["Llama-3.1-8B-Instruct"]["m1m2_tol_minus2p5pp"]["agentkv_lc32"]["med_ttft_ms"], 685.0)

        # Chained 8-turn Letta with T0 + save_as
        q_c8 = s3["iso_quality_qwen35_9b"]["letta_8turn_with_t0_saveas"]
        l_c8 = s3["iso_quality_llama31_8b"]["letta_8turn_with_t0_saveas"]
        self.assertEqual(q_c8["agentkv_zpak_15"]["overall_em"], 90.0)
        self.assertEqual(q_c8["agentkv_zpak_15"]["chain_total_speedup_with_t0"], 1.45)
        self.assertEqual(q_c8["boundary_recency_15"]["overall_em"], 75.0)
        self.assertEqual(l_c8["agentkv_zpak_15"]["overall_em"], 75.62)
        self.assertEqual(l_c8["agentkv_zpak_15"]["chain_total_speedup_with_t0"], 2.1)
        self.assertEqual(l_c8["shallow_l0_15"]["overall_em"], 63.75)

        # 2. Orthogonal 2x2 zero-shift vs shifted (2,440 shift-verified rows)
        c2 = s3["controlled_2x2_shift_vs_dependency"]
        self.assertEqual(c2["verified_request_rows_exact_shift"], 2440)
        self.assertEqual(c2["models"]["Qwen3.5-9B"]["m1m2_delta0"]["scr_00"]["em"], 42.5)
        self.assertEqual(c2["models"]["Qwen3.5-9B"]["m1m2_delta0"]["agentkv_zpak_15"]["em"], 80.0)
        self.assertEqual(c2["models"]["Llama-3.1-8B-Instruct"]["m1m2_delta0"]["scr_00"]["em"], 12.5)
        self.assertEqual(c2["models"]["Llama-3.1-8B-Instruct"]["m1m2_delta0"]["agentkv_zpak_15"]["em"], 70.0)

        # 3. 181-item bit-identical locked-plan GDN attribution
        fg = s3["fixed_plan_181_gdn_attribution"]
        self.assertEqual(fg["verified_locked_splice_span_items"], 181)
        self.assertEqual(fg["suites"]["m1m2"]["locked_none"]["em"], 80.0)
        self.assertEqual(fg["suites"]["m1m2"]["locked_frozen"]["em"], 72.5)
        self.assertEqual(fg["suites"]["cce_py100"]["locked_none"]["secondary"], 58.96)
        self.assertEqual(fg["suites"]["cce_py100"]["locked_frozen"]["secondary"], 56.37)

        # 4. Manuscript synchronization & Introduction prior-art attribution
        s3_tokens = [
            "364.6\\text{ ms}",
            "545.5\\text{ ms}",
            "845.8\\text{ ms}",
            "252.2\\text{ ms}",
            "685.0\\text{ ms}",
            "35.5\\%",
            "+7.50\\text{ pp}",
            "+2.59",
            "58.96",
            "56.37",
            "181/181",
        ]
        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh)]:
            for tok in s3_tokens:
                self.assertIn(tok, txt, f"Stage-3 verified token {tok!r} missing from {doc_name}")
            intro_part = txt.split("\\section{", 2)[1]
            for prior in ("cacheslide2026", "agentkvshift2026", "yao2025cacheblend", "shao2026context"):
                self.assertIn(prior, intro_part, f"Prior work {prior} not credited in Introduction of {doc_name}")

    def test_stage4_live_clm_and_auto_session_provenance(self):
        import hashlib
        import statistics
        import sys
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import collect_server_provenance as csp

        s4_dir = RES / "stage4_clm_live_a800"
        self.assertTrue(s4_dir.exists())
        mf = json.loads((s4_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(mf), 78)
        raw_checked = 0
        for rel_p, meta in mf.items():
            fp = s4_dir / rel_p
            self.assertTrue(fp.exists(), f"Missing Stage-4 provenance file: {fp}")
            self.assertIn("sha256_16", meta)
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest()[:16], meta["sha256_16"])
            if meta.get("type") == "requests_jsonl":
                raw_fp = s4_dir / meta["raw_events_file"]
                self.assertTrue(raw_fp.exists())
                out_b, info = csp.condense_event_bytes(raw_fp.read_bytes())
                self.assertEqual(out_b, fp.read_bytes())
                self.assertEqual(info["raw_sha256_16"], meta["raw_sha256_16"])
                raw_checked += 1
        self.assertEqual(raw_checked, 14)

        s4 = self.master["stage4_clm_live_a800"]
        self.assertEqual(s4["verified_zero_gpu_side_cache_saves"], 1419)
        self.assertEqual(s4["verified_raw_event_streams"], 14)
        self.assertEqual(s4["verified_three_way_closed_loop_episodes"], 36)
        self.assertEqual(s4["verified_paired_replay_calls"], 330)
        self.assertEqual(s4["verified_paired_mirror_rows"], 640)
        self.assertEqual(s4["agentkv_persistent_gpu_side_cache_gib"], 0.0)
        self.assertEqual(s4["official_scr_27b_side_buffer_reference_gib"], 21.97)

        # Three-way harness == proxy == replay call closure across all 6 closed-loop runs (9B & 27B x 3 modes)
        for sub, mlabel, exp_stock_calls in [
            ("g0_livecb_qwen35_9b", "qwen35_9b", 59),
            ("g2_livecb_qwen36_27b", "qwen36_27b", 51),
        ]:
            stock_calls = None
            for mode_k in ("stock_radix", "scr_auto_0", "agentkv_auto_15"):
                eps = json.loads((s4_dir / sub / f"rows_livecb_episodes_{mlabel}_{mode_k}.json").read_text(encoding="utf-8"))
                calls = json.loads((s4_dir / sub / f"rows_livecb_calls_{mlabel}_{mode_k}.json").read_text(encoding="utf-8"))
                self.assertEqual(len(eps), 6)
                for ep in eps:
                    self.assertEqual(int(ep["n_lm_calls"]), int(ep["proxy_calls"]))
                self.assertEqual(sum(int(ep["n_lm_calls"]) for ep in eps), len(calls))
                if mode_k == "stock_radix":
                    stock_calls = calls
                    self.assertEqual(len(stock_calls), exp_stock_calls)
            exp_sig = [
                ((c.get("task") or c["episode_id"]), int(c["call_idx"]), c["req_sha16"], c["full_req_sha16"])
                for c in stock_calls
            ]
            self.assertTrue(all(len(str(x[3])) == 16 for x in exp_sig))
            cap_t = json.loads((s4_dir / sub / f"captured_clm_trajs_{mlabel}.json").read_text(encoding="utf-8"))
            cap_sig = [
                (tn, int(r["call_idx"]), r["req_sha16"], r["full_req_sha16"])
                for tn in cap_t
                for r in cap_t[tn]
            ]
            self.assertEqual(cap_sig, exp_sig)
            for rmode in ("stock_radix", "scr_auto_0", "agentkv_auto_15"):
                rep = json.loads((s4_dir / sub / f"rows_livecb_replay_{mlabel}_{rmode}.json").read_text(encoding="utf-8"))
                self.assertEqual(len(rep), exp_stock_calls)
                self.assertEqual([(r["task"], int(r["call_idx"]), r["req_sha16"], r["full_req_sha16"]) for r in rep], exp_sig)

        # 1. Closed-loop ClmStream (ContextBench) on 48-layer Qwen3.6-27B & Qwen3.5-9B
        cb27 = s4["live_clm_contextbench"]["Qwen3.6-27B"]
        for mode_k in ("stock_radix", "agentkv_auto_15"):
            self.assertEqual(cb27["closed_loop_clm"][mode_k]["mean_reward"], 0.9792)
            self.assertEqual(cb27["closed_loop_clm"][mode_k]["by_family"]["needle-retention"], 0.9583)
            self.assertEqual(cb27["closed_loop_clm"][mode_k]["by_family"]["sudoku-sketchpad"], 1.0)
        self.assertEqual(cb27["closed_loop_clm"]["scr_auto_0"]["mean_reward"], 0.9583)
        self.assertEqual(cb27["closed_loop_clm"]["scr_auto_0"]["by_family"]["needle-retention"], 0.9167)
        self.assertEqual(cb27["closed_loop_clm"]["scr_auto_0"]["by_family"]["sudoku-sketchpad"], 1.0)
        rep27 = cb27["paired_trajectory_replay"]
        self.assertEqual(rep27["stock_radix"]["n_post_t0_turns"], 45)
        self.assertEqual(rep27["stock_radix"]["sum_prompt_tokens"], 464780)
        self.assertEqual(rep27["stock_radix"]["sum_uncached_prompt_tokens"], 464780)
        self.assertEqual(rep27["agentkv_auto_15"]["sum_prefill_tokens"], 171732)
        self.assertEqual(rep27["agentkv_auto_15"]["sum_splice_tokens"], 293048)
        self.assertEqual(rep27["agentkv_auto_15"]["prefill_reduction_vs_stock_uncached_pct"], 63.05)
        self.assertEqual(rep27["agentkv_auto_15"]["post_t0_speedup_vs_stock"], 0.99)

        cb9 = s4["live_clm_contextbench"]["Qwen3.5-9B"]
        for mode_k in ("stock_radix", "scr_auto_0", "agentkv_auto_15"):
            self.assertEqual(cb9["closed_loop_clm"][mode_k]["by_family"]["needle-retention"], 1.0)
        rep9 = cb9["paired_trajectory_replay"]
        self.assertEqual(rep9["stock_radix"]["n_post_t0_turns"], 53)
        self.assertEqual(rep9["stock_radix"]["sum_prompt_tokens"], 695591)
        self.assertEqual(rep9["stock_radix"]["sum_uncached_prompt_tokens"], 695591)
        self.assertEqual(rep9["agentkv_auto_15"]["sum_prefill_tokens"], 195055)
        self.assertEqual(rep9["agentkv_auto_15"]["prefill_reduction_vs_stock_uncached_pct"], 71.96)
        self.assertEqual(rep9["agentkv_auto_15"]["post_t0_speedup_vs_stock"], 0.93)

        # 2. Constructed LIVE_CTX_MAIN.txt Type-A cleanup vs. Type-B overwrite (exact sorted medians)
        pm9 = s4["paired_clm_mirror_80_per_model"]["Qwen3.5-9B"]["modes"]
        self.assertEqual(pm9["scr_auto_0"]["clm_type_a_cleanup"]["em"], 97.5)
        self.assertEqual(pm9["agentkv_auto_15"]["clm_type_a_cleanup"]["em"], 97.5)
        self.assertEqual(pm9["scr_auto_0"]["clm_type_b_overwrite"]["em"], 47.5)
        self.assertEqual(pm9["agentkv_auto_15"]["clm_type_b_overwrite"]["em"], 87.5)
        self.assertEqual(pm9["agentkv_auto_15"]["clm_type_b_overwrite"]["p50_t1_ttft_ms"], 755.21)
        self.assertEqual(pm9["agentkv_auto_15"]["clm_type_b_overwrite"]["speedup_vs_stock"], 1.65)

        pm27 = s4["paired_clm_mirror_80_per_model"]["Qwen3.6-27B"]["modes"]
        self.assertEqual(pm27["scr_auto_0"]["clm_type_a_cleanup"]["em"], 100.0)
        self.assertEqual(pm27["agentkv_auto_15"]["clm_type_a_cleanup"]["em"], 100.0)
        self.assertEqual(pm27["agentkv_auto_15"]["clm_type_a_cleanup"]["speedup_vs_stock"], 2.05)
        self.assertEqual(pm27["scr_auto_0"]["clm_type_b_overwrite"]["em"], 47.5)
        self.assertEqual(pm27["agentkv_auto_15"]["clm_type_b_overwrite"]["em"], 92.5)
        self.assertEqual(pm27["agentkv_auto_15"]["clm_type_b_overwrite"]["p50_t1_ttft_ms"], 1377.89)
        self.assertEqual(pm27["agentkv_auto_15"]["clm_type_b_overwrite"]["speedup_vs_stock"], 2.6)
        self.assertEqual(pm27["agentkv_auto_25"]["clm_type_b_overwrite"]["em"], 95.0)
        self.assertEqual(pm27["agentkv_auto_25"]["clm_type_b_overwrite"]["p50_t1_ttft_ms"], 1894.63)
        self.assertEqual(pm27["agentkv_auto_25"]["clm_type_b_overwrite"]["speedup_vs_stock"], 1.89)

        rows27 = json.loads(
            (s4_dir / "g4_mirror_qwen36_27b" / "rows_mirror_qwen36_27b_agentkv_auto_15_clm_type_b_overwrite.json").read_text(encoding="utf-8")
        )
        tb_t1 = [r["t1_ttft_ms"] for r in rows27]
        self.assertEqual(len(tb_t1), 40)
        self.assertAlmostEqual(round(statistics.median(tb_t1), 2), 1377.89, places=2)

        # 3. Binary-GiB HBM & manuscript/README/scheme synchronization
        hbm = s4["hbm_binary_gib_by_phase"]
        self.assertEqual(hbm["g0_livecb_qwen35_9b"]["s4_livecb_qwen35_9b_stock_radix"]["peak_gib"], 58.46)
        self.assertEqual(hbm["g0_livecb_qwen35_9b"]["s4_livecb_qwen35_9b_agentkv_auto_15"]["peak_gib"], 61.32)
        self.assertEqual(hbm["g2_livecb_qwen36_27b"]["s4_livecb_qwen36_27b_stock_radix"]["peak_gib"], 68.89)
        self.assertEqual(hbm["g2_livecb_qwen36_27b"]["s4_livecb_qwen36_27b_agentkv_auto_15"]["peak_gib"], 70.77)
        self.assertEqual(hbm["g2_livecb_qwen36_27b"]["s4_livecb_qwen36_27b_scr_auto_0"]["peak_gib"], 71.04)
        self.assertEqual(hbm["g4_mirror_qwen36_27b"]["s4_mirror_qwen36_27b_agentkv_auto_15"]["peak_gib"], 73.42)

        s4_tokens = [
            "0.9792",
            "0.9583",
            "21.97",
            "61.32",
            "70.77",
            "695.6K",
            "195.1K",
            "464.8K",
            "171.7K",
            "559.5ms",
            "603.9ms",
            "1239.0ms",
            "1249.6ms",
            "0.93$\\times$",
            "0.99$\\times$",
            "63.1\\%",
            "72.0\\%",
            "87.50\\%",
            "92.50\\%",
            "1.65$\\times$",
            "2.60$\\times$",
            "1.89$\\times$",
            "AGENTKV\\_AUTO\\_SESSION=1",
        ]
        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh)]:
            for tok in s4_tokens:
                self.assertIn(tok, txt, f"Stage-4 verified token {tok!r} missing from {doc_name}")
        for doc_name, txt in [("README.md", self.readme), ("agentkv_final_scheme.md", self.scheme)]:
            for tok in ("0.9792", "0.9583", "21.97", "61.32", "70.77", "464,780", "171,732", "63.05%", "695,591", "195,055", "71.96%", "1.65", "2.60", "1.89", "AGENTKV_AUTO_SESSION=1"):
                self.assertIn(tok, txt, f"Stage-4 verified token {tok!r} missing from {doc_name}")

    def test_oracle_hop12_causal_and_gate_provenance(self):
        import hashlib
        import sys
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import collect_server_provenance as csp

        h_dir = RES / "oracle_hop12_a800"
        self.assertTrue(h_dir.exists())
        mf = json.loads((h_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(mf), 90)
        raw_checked = 0
        for rel_p, meta in mf.items():
            fp = h_dir / rel_p
            self.assertTrue(fp.exists(), f"Missing Hop-1/Hop-2 Oracle file: {fp}")
            self.assertIn("sha256_16", meta)
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest()[:16], meta["sha256_16"])
            if meta.get("type") == "requests_jsonl":
                raw_fp = h_dir / meta["raw_events_file"]
                self.assertTrue(raw_fp.exists())
                out_b, info = csp.condense_event_bytes(raw_fp.read_bytes())
                self.assertEqual(out_b, fp.read_bytes())
                self.assertEqual(info["raw_sha256_16"], meta["raw_sha256_16"])
                raw_checked += 1
        self.assertEqual(raw_checked, 3)

        h12 = self.master["oracle_hop12_causal_and_gate"]
        self.assertEqual(h12["total_raw_plugin_rids"], 1626)
        self.assertEqual(h12["verified_event_matched_rows"], 1440)
        self.assertEqual(h12["verified_isolation_rows"], 480)
        self.assertEqual(h12["verified_equal_budget_pairs"], 120)
        self.assertEqual(h12["verified_zero_gpu_side_cache_saves"], 180)

        # Verify all 81 (3 models x 3 suites x 9 modes) cells in Table tab:oracle_hop12 in BOTH main.tex and main_zh.tex
        # map 1-to-1 to their single unique JSON record in provenance_master.json (0 cross-config cell mixing)
        checked_cells = 0
        for mkey in ("Qwen3.6-27B", "Qwen3.5-9B", "Llama-3.1-8B-Instruct"):
            ms = h12["models"][mkey]
            for skey in ("B1_code_2hop", "B2_matrix_2hop", "A_m1_official"):
                sd = ms[skey]
                for lang, doc_name, txt in [("en", "main.tex", self.en), ("zh", "main_zh.tex", self.zh)]:
                    for k in ("oracle_none_scr", "oracle_hop1_only", "oracle_hop2_only"):
                        d = sd[k]
                        cell = (
                            f"{d['em']:.1f}\\% ({d['stale_answer_pct']:.0f}\\% stale)"
                            if lang == "en"
                            else f"{d['em']:.1f}\\% (旧 {d['stale_answer_pct']:.0f}\\%)"
                        )
                        if k != "oracle_none_scr":
                            cell = f"\\textbf{{{cell}}}"
                        self.assertIn(cell, txt, f"Missing exact Oracle cell {cell!r} for {mkey}/{skey}/{k} in {doc_name}")
                    for k in ("oracle_hop1_plus_rand", "oracle_hop1_and_hop2"):
                        d = sd[k]
                        cell = f"\\textbf{{{d['em']:.1f}\\% ({d['mean_realized_recomp_pct']:.1f}\\%, {d['speedup_vs_stock']:.2f}$\\times$)}}"
                        self.assertIn(cell, txt, f"Missing equal-budget cell {cell!r} for {mkey}/{skey}/{k} in {doc_name}")
                    for k, bold in (("live_shallow_l0_15", False), ("live_zpak_lc0_15", True), ("live_zpak_lc32_15", True)):
                        d = sd[k]
                        s = f"{d['em']:.1f}\\% (H2 {d['mean_hop2_recomp_pct']:.1f}\\%, {d['speedup_vs_stock']:.2f}$\\times$)"
                        cell = f"\\textbf{{{s}}}" if bold else s
                        self.assertIn(cell, txt, f"Missing live-router cell {cell!r} for {mkey}/{skey}/{k} in {doc_name}")
                    stk = sd["stock_radix"]
                    stk_cell = f"{stk['em']:.1f}\\% ({stk['med_ttft_ms']:.1f}ms)"
                    self.assertIn(stk_cell, txt, f"Missing Stock cell {stk_cell!r} for {mkey}/{skey} in {doc_name}")
                checked_cells += 9
        self.assertEqual(checked_cells, 81)

        for doc_name, txt in [("main.tex", self.en), ("main_zh.tex", self.zh), ("README.md", self.readme), ("agentkv_final_scheme.md", self.scheme)]:
            self.assertIn("oracle_hop12_a800", txt, f"oracle_hop12_a800 missing from {doc_name}")


if __name__ == "__main__":
    unittest.main()
