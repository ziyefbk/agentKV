# SPDX-License-Identifier: Apache-2.0
"""Deterministic per-item and per-request provenance archiver.

Scans designated experiment directories on an evaluation host, copies all per-item
`rows_*.json`, `results_*.json`, `summary*.json`, `diag_*.json`, and `bench_*.json`
files verbatim, and condenses raw chunk-level SGLang plugin event streams (`*.jsonl`)
into exact request-level `*.requests.jsonl` records (1 record per `rid` preserving
router block indices, router_ms, prefill_tokens, splice_tokens, shifts, PDRC probe
decisions, and side-cache GPU/CPU KV & GDN byte counts).
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys


def condense_event_bytes(raw_bytes: bytes) -> tuple[bytes, dict]:
    """Fail-closed in-memory condensation of raw SGLang plugin JSONL event stream."""
    reqs = OrderedDict()
    installed = []
    n_events = 0
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON event at line {line_no}: {line[:120]!r}") from exc
        n_events += 1
        etype = ev.get("event", "")
        if etype == "installed":
            installed.append({
                k: ev[k]
                for k in ("version", "hybrid", "layers", "stride", "transport_mode", "side_device", "auto_session")
                if k in ev
            })
            continue
        rid = ev.get("rid")
        if not rid:
            continue
        rec = reqs.get(rid)
        if rec is None:
            rec = {
                "rid": rid,
                "prefill_tokens": 0,
                "splice_tokens": 0,
                "splice_count": 0,
                "shifts": [],
                "splice_spans": [],
                "transport_count": 0,
            }
            reqs[rid] = rec
        if etype == "prefill":
            rec["prefill_tokens"] += int(ev.get("tokens", 0))
        elif etype == "splice":
            tok_c = int(ev.get("tokens", 0))
            sh = int(ev.get("shift", 0))
            ns = int(ev.get("new_start", -1))
            rec["splice_tokens"] += tok_c
            rec["splice_count"] += 1
            if sh not in rec["shifts"]:
                rec["shifts"].append(sh)
            rec["splice_spans"].append([ns, tok_c, sh])
        elif etype == "transport":
            rec["transport_count"] += 1
            if "verified" in ev:
                rec["verified"] = bool(ev["verified"])
        elif etype == "router_plan":
            for k in ("router_ms", "n_blocks", "n_hot", "hot_blocks", "max_sim", "max_diff", "e_old_len", "e_new_len"):
                if k in ev:
                    rec[k] = ev[k]
        elif etype == "auto_session":
            for k in ("kind", "source_session", "save_session", "lcp", "suffix_length", "relocated_candidates", "prompt_tokens"):
                if k in ev:
                    rec["auto_" + k if k == "kind" else k] = ev[k]
        elif etype == "pdrc_recompute":
            rec["pdrc_recomp_tokens"] = rec.get("pdrc_recomp_tokens", 0) + int(ev.get("tokens", 0))
            rec["pdrc_max_drift"] = max(rec.get("pdrc_max_drift", 0.0), float(ev.get("drift", 0.0)))
        elif etype == "pdrc_relocate":
            rec["pdrc_reloc_tokens"] = rec.get("pdrc_reloc_tokens", 0) + int(ev.get("tokens", 0))
            rec["pdrc_max_drift"] = max(rec.get("pdrc_max_drift", 0.0), float(ev.get("drift", 0.0)))
        elif etype == "session_saved":
            for k in (
                "tokens", "gpu_kv_bytes", "cpu_kv_bytes", "gpu_gdn_bytes", "cpu_gdn_bytes",
                "store_cpu_bytes", "store_gpu_bytes", "n_ckpts", "checkpoints", "side_device",
            ):
                if k in ev:
                    rec["saved_" + k if k == "tokens" else k] = ev[k]

    out_lines = []
    if installed:
        out_lines.append(json.dumps({"_meta_installed": installed[-1]}, ensure_ascii=False))
    for rec in reqs.values():
        out_lines.append(json.dumps(rec, ensure_ascii=False))
    out_bytes = ("\n".join(out_lines) + ("\n" if out_lines else "")).encode("utf-8")
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    cond_sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    return out_bytes, {
        "events": n_events,
        "requests": len(reqs),
        "raw_sha256_16": raw_sha,
        "bytes": len(out_bytes),
        "sha256_16": cond_sha,
    }


def condense_event_jsonl(src_path: Path, dst_path: Path | None = None) -> dict:
    out_bytes, info = condense_event_bytes(src_path.read_bytes())
    if dst_path is not None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(out_bytes)
    return info


def collect(base_root: Path, rel_dirs: list[str], out_root: Path):
    manifest = {}
    for rel in rel_dirs:
        src_dir = base_root / rel
        if not src_dir.exists():
            continue
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            rel_p = p.relative_to(base_root)
            if "trials" in rel_p.parts or "storage_" in str(rel_p):
                continue
            if (p.suffix == ".json" and p.name != "synth_400.json") or p.suffix == ".csv" or p.name.endswith(".proxy_calls.jsonl"):
                dst = out_root / rel_p
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = p.read_bytes()
                dst.write_bytes(data)
                manifest[str(rel_p)] = {
                    "type": "csv_verbatim" if p.suffix == ".csv" else "json_verbatim",
                    "bytes": len(data),
                    "sha256_16": hashlib.sha256(data).hexdigest()[:16],
                }
            elif p.suffix == ".jsonl" and not p.name.endswith((".requests.jsonl", ".raw_events.jsonl")) and p.stat().st_size > 0:
                raw_data = p.read_bytes()
                raw_dst = out_root / rel_p.with_suffix(".raw_events.jsonl")
                raw_dst.parent.mkdir(parents=True, exist_ok=True)
                raw_dst.write_bytes(raw_data)
                manifest[str(rel_p.with_suffix(".raw_events.jsonl"))] = {
                    "type": "raw_events_jsonl",
                    "bytes": len(raw_data),
                    "sha256_16": hashlib.sha256(raw_data).hexdigest()[:16],
                }
                dst = out_root / rel_p.with_suffix(".requests.jsonl")
                info = condense_event_jsonl(p, dst)
                manifest[str(rel_p.with_suffix(".requests.jsonl"))] = {
                    "type": "requests_jsonl",
                    "source_jsonl": str(rel_p),
                    "raw_events_file": str(rel_p.with_suffix(".raw_events.jsonl")),
                    **info,
                }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Collected {len(manifest)} provenance files into {out_root}")


if __name__ == "__main__":
    base = Path(sys.argv[1])
    out = Path(sys.argv[2])
    dirs = sys.argv[3:]
    collect(base, dirs, out)
