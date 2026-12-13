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
- **3,729 Paired Public Benchmark Evaluations (`1,200 MAB + 1,029 LME + 1,500 CCE`, 10K Monte Carlo Permutation)**:
  - Statistically significant gains over SCR on `MemoryAgentBench Conflict_Resolution` (`54.08%` vs. `52.83%`, `p=0.0001`; `+26.75 pp` over Append-Only `27.33%`) and `LongMemEval` (`31.97%` vs. `31.10%` across all `1,029` items, `p=0.0235`; `+2.51 pp`, `p=0.0034` on `399` Multi-Session items).
- **Open-Loop Poisson Concurrent QPS & Unified Production GDN Verification**:
  - **16-Session Open-Loop Poisson Arrivals (`N=60/rate × 5 rates = 300 reqs/mode`, incl. pre-dispatch client queue)**: On Hybrid `Qwen3.5-9B`, lifts open-loop capacity by **`2.11×`** on A100 (`0.74 -> 1.56 req/s`; **`2.32 req/s`** on A800 with async `non_blocking=True` DMA), achieving **`100.0%` vs. `48.3%` `<=2s` SLO at `λ=0.5 req/s`** and **`10.6×` lower P50 TTFT at `λ=1.0 req/s`** (`13,822 -> 1,304 ms`; `2.27×–2.67×` in 8-session paced replay, `65.0%` vs. `36.7%` `<=2s` SLO on Dense 8B at `λ=0.5`).
  - **Same-Prompt `Stock+RadixCache`, `left_ctx=16`, & Live 8-Turn Chained Differential `save_as`**: Delivers **`1.53×` (8B A100)**, **`1.38×` (9B A100)**, and **`2.75×` (9B A800)** net 8-turn+`T0` chain wall-clock speedup over same-prompt `Stock+RadixCache`; reaches **`82.50% = 100% Stock` (`2.64×`)** on 8B `M1+M2` with `left_ctx=16`; and verifies unified `256/pinned_cpu/k_batch` 4-operator GDN (`frozen` `-5.0 pp`, `none` `80.00%/92.68%` `5.3%–8.5%` faster than `meanfield`) plus 160-turn chained differential `meanfield` (`90.62%`, 0 errors) vs. `gdn_none` (`90.00%`, `2.21×` faster full-chain wall-clock) with **`gpu_kv_bytes = 0` & `gpu_gdn_bytes = 0`**.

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
