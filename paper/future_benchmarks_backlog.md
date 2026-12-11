# Future Benchmark Backlog (AgentKV v3 / Camera-Ready Extension)

Recorded: 2026-12-07

Goal: Evaluate benchmarks that simultaneously satisfy all three criteria:
1. **Defeat `Append-Only + RadixAttention`**: Middle mutation is mandatory (context compaction under budget, or dynamic memory updates where append-only suffers 30%+ stale conflict degradation).
2. **Defeat `SCR` (0% repair)**: Middle edits induce downstream multi-hop or cross-file semantic contradictions in suffix `S`.
3. **Solvable by 8B–32B models**: `stock` accuracy in `45%–85%` range (avoiding 0% floor effects).

## Priority Queue

### P1 — `LongMemEval` (ICLR 2025) & `MemoryAgentBench` (ICLR 2026)
- **Target splits**: `LongMemEval` (`knowledge-update`, `multi-session`), `MemoryAgentBench` (`Conflict Resolution`, `Test-Time Learning`).
- **Why**: Public top-tier benchmarks specifically built for dynamic memory updates where append-only retrieval/transcripts suffer severe stale-fact collisions; zero Docker; high signal on 8B / 9B / 27B.
- **Comparison**: `Append-Only + RadixAttn` vs `Live Stock` vs `Live SCR` vs `CacheBlend-L1` vs `AgentKV`.

### P2 — Real Mid-Trajectory Context Compaction (`SWE-bench_Verified` / `AppWorld`)
- **Setup**: 16–24 turn horizon with realistic 12K/16K context budget; when verbose early tool outputs (`pytest` / `grep` / API JSON) overflow budget, trigger real in-place middle compaction (compressing early 5K tool outputs into 200-token summaries, matching Claude Code / Anthropic Context Editing / OpenHands Condenser).
- **Why**: Directly demonstrates the "Compaction vs. Cache Miss Dilemma" — once middle compaction fires, RadixAttention drops to 0% suffix reuse (`Stock`), enabling AgentKV to beat BOTH `Stock` AND `Append-Only` (which overflows/truncates) end-to-end.

### P3 — `τ-bench` (Retail / Airline)
- **Setup**: Multi-turn tool-use agent (10–30 turns) with live mutable order/flight/policy state block updated in-place mid-prompt.
- **Why**: Demonstrates AgentKV generality beyond coding to stateful enterprise tool agents.

### P4 — Solvable Multi-File Coding (`CrossCodeEval` + `SWE-smith` Multi-File `pytest` Slice)
- **Setup**: Pure-Python `CrossCodeEval` cross-file completion + 20 `SWE-smith` multi-file `pytest` tasks filtered to 27B solvable range (`40%–60%` stock pass rate).
- **Why**: Replaces the 0/11 capability-ceiling multi-file Django slice with real multi-file unit-test execution where cross-file `SCR` failure and retry loops can be observed cleanly on public tasks.
