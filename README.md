# AgentKV: Zero-Probe Key-Space Routing & Symmetric State-Consistent Sparse Suffix Repair for Live SGLang

**AgentKV** is an Apache-2.0 clean-room, training-free, zero-custom-CUDA-kernel serving plugin for live **SGLang 0.5.17** enabling **Mutable-Middle KV Reuse & Symmetric State-Consistent Sparse Suffix Repair** across both **Dense Full-Attention** (`Qwen3-8B`, `Meta Llama-3.1-8B-Instruct`) and **Hybrid Linear+Full Attention** (`Qwen3.5-9B`, 48-layer `Qwen3.6-27B`) LLMs.

## Core Method (`AgentKV-ZPA-K` + Symmetric Snapshot Reuse)

1. **2D-Tiled Batched Zero-Probe UnRoPE Key-Affinity Routing (`ZPA-K`, `src/pdrc_plus/zpa_ablation.py`)**:
   - Reads already-resident Turn-0 keys $K^{\text{old}}$ and newly prefilled edit keys $K_{E_{\text{new}}}^{\text{new}}$ across $L_s = 8$ sampled Full-Attention layers in one 2D-tiled batched pass (`chunk_s=2048, chunk_e=256`, bounding transient FP32 similarity memory to `<= 128 MiB` at `LH=64` independent of suffix length; `5.7–24.5 ms` on `~12K` contexts, `94–116 ms` on `24K–30K` transcripts under pinned-CPU DMA; 0 probe forwards, 0 learned weights, 0 `V` reads, 0 regex/AST).
   - Un-rotates RoPE in `fp64` phase precision (supporting 100% Full-RoPE, 25% Partial-RoPE, and Llama-3.1 piecewise frequency scaling), handles empty/pure-insertion/pure-deletion edits and single-block suffixes safely, aggregates multi-GPU `TP > 1` KV-head channel sums via `all_reduce`, and selects $k = \max(1, \mathrm{round}(\rho B))$ (default nominal $\rho = 15\%$) hot 256-token blocks for native FlashInfer/Triton prefill.
2. **Symmetric Cold-Span Snapshot Reuse (`src/agentkv_sglang_router/agentkv/`)**:
   - **Full-Attention layers**: Re-rotates cold keys by $\Delta = |E_{\text{new}}| - |E_{\text{old}}|$ (`rope.py`) and splices cold `(K, V)` directly into SGLang's token pool (`sglang_plugin.py`).
   - **Hybrid Linear Attention (GDN) layers**: Slices intra-1024-chunk checkpoints from SGLang's native Triton `chunk_gated_delta_rule` and restores pinned-CPU Turn-0 cold-span exit snapshots $(S_v^{\text{old}}, \mathrm{Conv}_v^{\text{old}})$ (`AGENTKV_TRANSPORT_MODE=none`, **`0.0 MB` (`0.0 KiB/tok`) persistent GPU side-cache copy** under `AGENTKV_SIDE_DEVICE=pinned_cpu`, `133.7 KiB/tok` pinned host DRAM at `stride=256`).
   - **Coordinate-Consistent Multi-Turn Editing (`save_as`)**: Persists assembled post-repair KV and migrates cold-span GDN histories on left-open `(old_start, old_end]` (`LayerHistory.migrate_cold_span`, supporting `none`, `frozen`, `scalar`, `meanfield`, and `block_wy` within `side_sessions` LRU capacity).

## Key Verified Results (4 Models, Two Model Families, Dual Attention Architectures)

- **Three Mutable-Middle Agent Workflow Benchmarks (`pinned_cpu, stride=256`, `0.0 MB` persistent GPU side-cache)**:
  - **Letta/MemGPT `<core_memory>` (`Letta-8Turn`, 8 alternating edits/session)**: `Append-Only + RadixCache` suffers `-20.94` to `-30.94 pp` context poisoning (`59.06% / 50.31% / 69.06%`), while **AgentKV** preserves **`79.38%` (`2.02×`)** on `Qwen3-8B` (`+20.32 pp` vs. Append), **`77.50%` (`2.69×`)** on `Llama-3.1-8B` (`+27.19 pp` vs. Append), **`87.19%` (`1.70×`)** on `Qwen3.5-9B` (`+18.13 pp` vs. Append, `+30.94 pp` vs. SCR), and **`96.88% > Stock` (`2.56×` at `H=0`, `2.32×` at `H=1536`)** on 48-layer `Qwen3.6-27B` (`+45.63 pp` vs. SCR).
  - **Aider Editable File Buffer (`Aider-TDD` & `Aider-SWE`) & OpenHands Compaction (`OpenHands-6S`)**: `+15` to `+35 pp` Turn-1 `unittest` pass rate (`1.52×–1.90×` TTFT, `11.3%–23.9%` shorter total episode wall-clock), `16.46% = Stock` (`1.17×`) on 9B / `13.92%` (`0.87×`) on 8B across 79 chained SWE whole-file rounds, and `+19.45` to `+47.22 pp` accuracy across 144 `-1,050`-token/step sliding compactions (`1.50×–1.92×`).
- **3,729 Paired Public Benchmark Evaluations (`1,200 MAB + 1,029 LME + 1,500 CCE`, 10K Pooled & Item-Clustered [`1,243` unique items] Monte Carlo Permutation)**:
  - Statistically significant gains over SCR on `MemoryAgentBench Conflict_Resolution` (`54.08%` vs. `52.83%`, `p_pool=0.0001, p_cluster=0.0002`, clustered 95% CI `[+0.58, +1.92] pp`, `+26.75 pp` over Append-Only `27.33%`; conservative 4-shared-context-split sign-flip `p_context=0.125` across `[+9, +4, +2, 0]` net split gains) and `LongMemEval` (`31.97%` vs. `31.10%` across `1,029` pooled items, `p_pool=0.0235, p_cluster=0.0585`; `+2.51 pp`, `p_pool=0.0034, p_cluster=0.0237` on `133` unique Multi-Session items [`n=399`], clustered 95% CI `[+0.50, +5.01] pp`; `CrossCodeEval` `60.23` vs. `59.93` EditSim, `p_pool=0.0810, p_cluster=0.0677`), plus `p_cluster=0.0001` across 40 session clusters on `Letta-8Turn`.
- **3-Seed Mutable Open-Loop Poisson QPS, Live 2-GPU `TP=2` Ordered-Span Consensus, & Unified Production GDN Verification**:
  - **16-Session Open-Loop Poisson Arrivals Across 3 Independent Seeds (`2,160` audited A800 requests with SHA-256 input/edit digests, `0/2,160` sub-100ms requests, dual-SSE verified `|TTFT_vis - TTFT_gen| = 0.00 ms` across `960/960` requests, ~1s-polled [`~0.83–0.85 Hz`] `nvidia_smi_timeseries.csv`)**: Lifts highest observed Hybrid `Qwen3.5-9B` completion throughput across tested rates by **`2.11×` on A100 (`0.74 -> 1.56 req/s`)** and **`2.32×` on A800 (`0.84 -> 1.95 req/s` primary; `0.86 -> 1.91 req/s = 2.23×` 3-seed mean)** (`100.0%` `<=2s` SLO at `λ ∈ {0.5, 1.0}` across all 3 A800 seeds; **`13.5×` lower P50** `8,669.7 -> 642.3 ms` at `λ=1.0`), and lifts 32-layer Dense `Llama-3.1-8B` highest observed completion throughput by **`3.09×` on A800 (`0.89 -> 2.75 req/s` primary; `0.92 -> 2.81 req/s = 3.05×` 3-seed mean)** via async `non_blocking=True` pinned-CPU DMA, sustaining **`100.0%` `<=2s` SLO across `λ ∈ {0.5, 1.0, 2.0}` on all 3 seeds** (`17.0×` lower P50 at `λ=1.0`, `30.8×` lower at `λ=2.0`; `Stock+Radix` reuses at most the short shared prefix: `71.0/71` tok on Llama-3.1, mean `45.5/54` tok [`0–48` tok] on Qwen3.5-9B).
  - **Same-Prompt `Stock+RadixCache`, `left_ctx × L_s` Decomposition, Binary-GiB HBM Accounting, & Live 2-GPU `TP=2` vs. `TP=1` Equivalence**: Delivers **`1.53×` (8B A100)**, **`1.38×` (9B A100)**, and **`2.75×` (9B A800)** net 8-turn+`T0` chain wall-clock speedup over same-prompt `Stock+RadixCache` (`181.4 tok = 1.38%` total-token hit on 8B, `209.3 tok = 1.66%` on Llama-3.1, `0/320 = 0.00%` on 9B under default `mamba_radix_cache=auto`); reaches **`82.50% = 100% Stock` (`2.64×`)** on 8B `M1+M2` (`left_ctx=16`) and decomposes `Llama-3.1-8B` 2-hop caller recall into **`7.5×` (`5% -> 37.5%`, `lc: 0->32` at `L8`)**, **`3.0×` (`5% -> 15%`, `L8->L2` at `lc=0`)**, and **`8.0×` joint (`5% -> 40%`, `M1+M2` `62.50% -> 72.50%` @ `3.22×` at `L2, lc=32`)**; verifies A800 unified `256/pinned_cpu/k_batch` 4-operator GDN (`frozen` `-5.0 pp`, `none` `80.00%/92.68%` `5.3%–8.5%` faster than `meanfield`, 160-turn chained `meanfield` `90.62%` 0 errors vs. `none` `90.00%` `2.21×` faster full-chain) with **`gpu_kv_bytes = 0` & `gpu_gdn_bytes = 0`** and bounded server HBM (`1 GiB = 1024 MiB`: `58.45` vs. `62.50 GiB` on A800 9B, `57.95` vs. `62.59 GiB` on A800 Llama-3.1, `29.79` vs. `31.75/33.75 GiB` on A100 9B); and achieves **`210/210 = 100.0%` (`214/214` incl. `4` warmup) exact Rank-0/Rank-1 `hot_blocks` and ordered `splice_spans` (`[new_start, tokens, shift]`) consensus** on live 2-GPU SGLang `--tp-size 2`, including a `5×4=20`-turn/model sequential incremental `(+48, -32, 0, +16)` variable-shift `save_as` chain (`Qwen3.5-9B`: `85.0%` overall / `100.0%` Turn-4 EM, `19/20` agreement with `TP=1`; `Llama-3.1-8B`: `45.0%` overall / `60.0%` Turn-4 EM, `19/20` agreement with `TP=1`, `40/40 = 100%` `TP=1/TP=2` `M1+M2` EM agreement).

## Reproducibility, Unit Tests, & Automated Provenance

```bash
# 1. Run all CPU unit, algebraic, and adversarial edge-case regression tests (no GPU required)
python3 -m unittest discover -s tests -v

# 2. Rebuild master provenance JSON from archived per-item/per-request logs and regenerate all 20 PDF figures
python3 paper/build_provenance_and_verify.py
python3 paper/make_icml_v5_figures.py
python3 paper/make_figures_en.py
python3 paper/make_figures_zh.py

# 3. Run automated manuscript-to-JSON consistency audit
python3 tests/verify_codex_audit.py
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
