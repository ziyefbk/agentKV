# AgentKV: Training-Free, Zero-Probe Mutable-Middle KV & Linear-State Reuse for Live SGLang

**AgentKV** is a clean-room (Apache-2.0), training-free, zero-custom-CUDA-kernel serving plugin for live **SGLang 0.5.17** enabling **Mutable-Middle KV Reuse & State-Consistent Sparse Suffix Repair** across both **Dense Full-Attention** (`Qwen3-8B`, `Llama-3.1-8B-Instruct`) and **Hybrid Linear+Full Attention** (`Qwen3.5-9B`, `Qwen3.6-27B`) LLMs.

## Core Method (`AgentKV-ZPA-K` + Symmetric Snapshot Reuse)

1. **Zero-Probe UnRoPE Key-Affinity Routing (`ZPA-K`, `src/pdrc_plus/zpa_ablation.py`)**:
   - Directly uses already-resident Turn-0 keys $K^{\text{old}}$ and newly prefilled edit keys $K_{E_{\text{new}}}^{\text{new}}$ across 8 sampled full-attention layers in a single batched `torch.bmm` (`~11–12 ms` end-to-end routing + edit planning; 0 probes, 0 training, 0 regex/AST).
   - Un-rotates RoPE (supporting Full-RoPE, Partial-RoPE, and Llama-3.1 piecewise scaling), computes token-max cross-edit cosine affinity & shift magnitude, and selects the top-$\rho$ (default `15%`) hot 256-token blocks for native recomputation.
2. **Symmetric Cold-Span Snapshot Reuse (`src/agentkv_sglang_router/agentkv/`)**:
   - **Full-Attention layers**: Re-rotates cold keys by $\Delta = |E_{\text{new}}| - |E_{\text{old}}|$ in-place (`rope.py`) and splices cold `(K, V)` directly into SGLang's token pool (`sglang_plugin.py`).
   - **Hybrid Linear Attention (GDN) layers**: Restores pinned-CPU Turn-0 end-of-span snapshots $(S_v^{\text{old}}, \mathrm{Conv}_v^{\text{old}})$ (`AGENTKV_TRANSPORT_MODE=none`, `0.0 MB` extra GPU HBM overhead with `AGENTKV_SIDE_DEVICE=pinned_cpu`), outperforming differential state transport on 6/6 benchmarks.
   - **Chained Multi-Turn Editing (`save_as`)**: Persists assembled post-repair KV and shifted GDN checkpoints across arbitrary consecutive length-changing middle edits with zero full refresh.

## Key Results (6 Models, 10,000+ Live SGLang 0.5.17 Evaluations)

- **Three Production Mutable-Middle Agent Systems (`0.0 MB` extra GPU HBM, chained `save_as` with zero full refresh)**:
  - **Letta/MemGPT `<core_memory>` (`Letta-8Turn`, 1,120 chained turns/mode)**: `Append-Only + RadixCache` suffers `-20.9` to `-30.9 pp` context-poisoning collapse (`59.06% / 50.31% / 69.06%`), while **AgentKV** preserves **`79.38%` (`2.02×`)** on `Qwen3-8B`, **`77.50%` (`2.69×`)** on `Llama-3.1-8B`, **`87.19%` (`1.70×`, `T8=100%`)** on `Qwen3.5-9B`, and **`96.88% > Stock` (`2.56×`)** on 48-layer `Qwen3.6-27B`.
  - **Aider Live File Buffer (`Aider-TDD`) & OpenHands Sliding Compaction (`OpenHands-6S`)**: `+15` to `+35 pp` Turn-1 `unittest` pass rate (`1.52×–1.90×`) and `+21.5` to `+47.2 pp` accuracy across 144 `-1,050`-token/step sliding compactions (`1.50×–1.92×`).
- **Online Concurrent Serving & Scaling**: **`2.67×`** (`8B`) and **`2.27×`** (`9B`) higher saturation QPS (`-10.9×` to `-15.3×` P99 TTFT @ `1.0 req/s`) at `0.0 MB` extra GPU HBM, scaling up to **`17.28×` TTFT / `16.15×` throughput** on `Qwen3-32B` (`TP=4`, 32K).

## Repository Layout

- `src/agentkv_sglang_router/agentkv/`: Core SGLang 0.5.17 runtime plugin (`sglang_plugin.py`, `planner.py`, `rope.py`, `state_transport.py`, `store.py`, `config.py`).
- `src/pdrc_plus/`: `AgentKV-ZPA-K` batched UnRoPE key-affinity scorer (`zpa_ablation.py`) and router ablations.
- `src/agentkv_sglang_router/` & `src/agentkv_sglang/`: Live SGLang evaluation runners for `M1+M2`, `CompactBench`, `LongMemEval`, `MemoryAgentBench`, `CrossCodeEval`, `LongBench`, `LoCoMo`, `Llama-3.1-8B-Instruct`, and real-world agent systems (**Letta `<core_memory>`**, **Aider Live File Buffer / TDD**, **OpenHands `ObservationMaskingCondenser`**).
- `paper/`: English (`main.tex`, `main.pdf`) and Chinese (`main_zh.tex`, `main_zh.pdf`) papers, vector figures (`figures/`), principle diagrams (`diagrams/`), and complete technical summaries (`agentkv_final_scheme.md`, `agentkv_complete_summary.md`).

## License

Apache-2.0.
