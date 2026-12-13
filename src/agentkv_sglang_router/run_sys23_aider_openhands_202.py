# SPDX-License-Identifier: Apache-2.0
"""Real Production Systems 2 & 3 on caotianci-202 GPUs 4-7 ONLY (Dense Qwen3-8B & Hybrid Qwen3.5-9B):
  System 2 (Aider / SWE-agent Pinned Live File Buffer):
    2A. aider_chained_swe: 26 authentic multi-round SWE-bench / SWE-smith / Nebius coding sessions (114 chained file-edit rounds,
        chaining Round t-1 -> Round t via save_as with ZERO full refresh!).
    2B. aider_unittest_tdd: 20 live on-disk multi-file Python workspaces executing real `python3 -m unittest` across TDD turns!
  System 3 (OpenHands ObservationMaskingCondenser Sliding-Window Middle Compaction):
    3A. openhands_condenser: 24 long trajectories x 6 consecutive sliding-window steps = 144 steps/mode (100% every-turn
        middle compaction with ~ -1,100 token negative shift + tail observation append, chained via save_as with ZERO full refresh!).
"""
import os
import argparse, ast, difflib, json, os, re, statistics, subprocess, sys, tempfile, time
from pathlib import Path

R_ROOT = Path(__file__).resolve().parent
ORIG_ROOT = R_ROOT.parent / "agentkv_sglang"
sys.path[:0] = [str(R_ROOT), str(ORIG_ROOT)]

from agentkv.planner import encode_metadata, plan_edit
import run_memoryagentbench as mab
import run_mab_speed as sp
import run_compactbench as cb
from run_step1_a800_g1 import parse_metrics_jsonl
from run_sys1_letta_202 import start_202_server
from transformers import AutoTokenizer

HEADER = "# SPDX-License-Identifier: Apache-2.0\n"


def norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def score_aider_probe(gen: str, expected_new: str, stale_old: str):
    gn = norm_ws(gen)
    en = norm_ws(expected_new)
    sn = norm_ws(stale_old)
    em = 100.0 if (en and en in gn) else 0.0
    stale_hit = 100.0 if (sn and sn in gn and not em) else 0.0
    sim = 100.0 * difflib.SequenceMatcher(None, gn[: max(64, len(en) * 2)], en).ratio() if en else 0.0
    return em, round(sim, 2), stale_hit


def load_aider_chained_sessions(tok, max_sessions=26):
    raw = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/multiturn/panel_c_multiturn.json").read_text())
    sessions = []
    for s in raw:
        rounds = s.get("rounds", [])
        if len(rounds) < 4:
            continue
        if max(r["token_stats"]["total_new_tok"] for r in rounds) > 25000:
            continue
        r0 = rounds[0]
        p0_txt = r0.get("P_t", r0["P_text"])
        s0_txt = r0.get("S_t", r0["S_text"])
        if not all(r.get("P_t", r["P_text"]) == p0_txt and r.get("S_t", r["S_text"]) == s0_txt for r in rounds):
            continue
        p_ids = tok.encode(p0_txt, add_special_tokens=False)
        e0_ids = tok.encode(r0.get("E_old_t", r0["E_old_text"]), add_special_tokens=False)
        s_ids = tok.encode(s0_txt, add_special_tokens=False)
        enc_rounds = []
        for idx, r in enumerate(rounds):
            en_ids = tok.encode(r.get("E_new_t", r["E_new_text"]), add_special_tokens=False)
            pr = r["target_probe_t"]
            q_txt = (
                f"<|im_start|>user\n{pr['question']}\nReturn ONLY the exact replacement code, without explanation.<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            q_ids = tok.encode(q_txt, add_special_tokens=False)
            enc_rounds.append(dict(
                t=idx + 1, e_ids=en_ids, q_ids=q_ids,
                expected_new=pr["expected_new"], stale_old=pr["stale_old"],
            ))
        sessions.append(dict(
            id=s["id"], instance_id=s["instance_id"],
            p=p_ids, e0=e0_ids, s=s_ids, rounds=enc_rounds,
        ))
        if len(sessions) >= max_sessions:
            break
    return sessions


def _extract_fn(text: str, name: str) -> str:
    start = text.index("def " + name + "(")
    lines = text[start:].splitlines()
    body = [lines[0]]
    for line in lines[1:]:
        if line and not line[0].isspace():
            break
        body.append(line)
    code = "\n".join(body) + "\n"
    ast.parse(code)
    return code


def _write_deployment(path: Path, policy: str):
    (path / "deployment.py").write_text(
        HEADER
        + "from adapter import resolve_handler\n"
        + f"ACTIVE_POLICY = {policy!r}\n\n"
        + "def verify_contract():\n    return ACTIVE_POLICY == resolve_handler()\n"
    )


def _setup_tdd_workspace(path: Path, row_raw: dict):
    sym = row_raw["changed_symbols"][0]
    (path / "live_api.py").write_text(HEADER + "from __future__ import annotations\n" + _extract_fn(row_raw["E_new_text"], sym))
    (path / "adapter.py").write_text(
        HEADER + "from inspect import signature\n" + f"from live_api import {sym}\n" + _extract_fn(row_raw["S_text"], "resolve_handler")
    )
    _write_deployment(path, row_raw["probe"]["stale"][0])
    (path / "test_deployment.py").write_text(
        HEADER
        + """import unittest
import deployment
from adapter import resolve_handler

class Contract(unittest.TestCase):
    def test_contract(self):
        expected_policy = resolve_handler()
        self.assertTrue(deployment.ACTIVE_POLICY == expected_policy and deployment.verify_contract(),
                        'deployment.ACTIVE_POLICY does not match live handler contract')
"""
    )
    proc = subprocess.run(
        ["python3", "-B", "-c", "from adapter import resolve_handler; print(resolve_handler())"],
        cwd=path, capture_output=True, text=True, timeout=15,
    )
    assert proc.returncode == 0 and proc.stdout.strip() in row_raw["probe"]["answer"], proc.stderr


def load_aider_tdd_tasks(tok):
    raw = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/extra/multihop_probe/panel_multihop.json").read_text())
    m1 = [x for x in raw if str(x.get("panel", "")).startswith("M1")]
    out = []
    for item in m1:
        p_ids = tok.encode(item["P_text"], add_special_tokens=False)
        old_ids = tok.encode(item["E_old_text"], add_special_tokens=False)
        new_ids = tok.encode(item["E_new_text"], add_special_tokens=False)
        s_ids = tok.encode(item["S_text"], add_special_tokens=False)
        q1_txt = (
            "<|im_start|>user\nlive_api.py was edited on disk and refreshed in the LIVE file buffer above. "
            "Synchronize deployment.py ACTIVE_POLICY with resolve_handler(). "
            "Reply with ONLY one command: EDIT_FILE deployment.py <policy_tag> "
            "(where <policy_tag> is one of: policy-audit, policy-bypass, policy-relaxed, policy-strict). "
            "No explanation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        out.append(dict(
            id=item["id"], raw=item,
            p=p_ids, old=old_ids, new=new_ids, s=s_ids,
            q1_ids=tok.encode(q1_txt, add_special_tokens=False),
        ))
    return out


def build_openhands_condenser_episodes(tok, n_episodes=24, n_steps=6):
    """Build 24 6-step OpenHands ObservationMaskingCondenser sliding-window episodes:
    At EVERY step t=1..6, raw verbose tool observation Obs_t (~1,100 tokens) slides out of the active window
    and is replaced in-place by a 1-line condenser summary (~25 tokens, delta ~ -1,075 tokens!),
    live workspace state updates, and a new observation Tail_t (~320 tokens) enters at the tail!
    """
    raw_mh = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/extra/multihop_probe/panel_multihop.json").read_text())
    raw_mt = json.loads(Path(os.environ.get("AGENTKV_DATA_DIR", "datasets") + "/multiturn/panel_c_multiturn.json").read_text())

    # Collect pool of authentic verbose tool observations (~900-1,300 tokens each) from real SWE trajectories
    obs_pool = []
    tail_pool = []
    for s in raw_mt:
        r0 = s["rounds"][0]
        for m in r0.get("S_messages", []):
            c = str(m.get("content", ""))
            if len(c) >= 2800:
                ids = tok.encode(f"\n<|im_start|>tool\n[Raw Tool Observation]:\n{c[:4600]}\n<|im_end|>\n", add_special_tokens=False)
                if 850 <= len(ids) <= 1350:
                    obs_pool.append((len(c.splitlines()), ids))
            elif 900 <= len(c) <= 2200:
                tids = tok.encode(f"\n<|im_start|>tool\n[Recent Step Output]:\n{c[:1300]}\n<|im_end|>\n", add_special_tokens=False)
                if 220 <= len(tids) <= 450:
                    tail_pool.append(tids)
    assert len(obs_pool) >= 20 and len(tail_pool) >= 20, (len(obs_pool), len(tail_pool))

    selected = raw_mh[:12] + raw_mh[20:32]  # 12 M1 code + 12 M2 config/state = 24 episodes
    episodes = []
    for ep_idx, item in enumerate(selected[:n_episodes]):
        p0_ids = tok.encode(
            "<|im_start|>system\nOpenHands Autonomous Agent Runtime with ObservationMaskingCondenser (window=6). "
            "Older raw tool outputs are condensed in-place as the active window slides forward. "
            "Always use the latest LIVE state block.<|im_end|>\n"
            + item["P_text"],
            add_special_tokens=False,
        )
        e_old_ids = tok.encode(item["E_old_text"], add_special_tokens=False)
        e_new_ids = tok.encode(item["E_new_text"], add_special_tokens=False)
        # Trim S_text slightly if needed so Step 0 (with 6 verbose observations ~6,600 toks + S_active ~8,500 toks) <= 17,500 toks
        s_full_ids = tok.encode(item["S_text"], add_special_tokens=False)
        s_active_ids = s_full_ids[:9500] if len(s_full_ids) > 9500 else s_full_ids

        ep_obs = [obs_pool[(ep_idx * 7 + k) % len(obs_pool)] for k in range(n_steps)]
        ep_tails = [tail_pool[(ep_idx * 5 + k) % len(tail_pool)] for k in range(n_steps)]
        ep_conds = [
            tok.encode(
                f"\n<|im_start|>tool\n[ObservationMaskingCondenser: Masked Turn {k+1} verbose tool output ({ep_obs[k][0]} lines)]<|im_end|>\n",
                add_special_tokens=False,
            )
            for k in range(n_steps)
        ]

        probe = item["probe"]
        opts = probe["options"]
        q_prompt = (
            f"{probe['question']}\nOptions:\n"
            + "\n".join(f"- {o}" for o in opts)
            + "\nAnswer with ONLY the exact option text."
        )
        q_ids = tok.encode(
            f"<|im_start|>user\n{q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )

        # Layout invariant for Step 0..n_steps:
        # Step 0 saved doc: P0 + [LiveState_0 + Obs_1] + [LiveState_anchor_placeholder? No! Even cleaner:]
        # Look: put [LiveState_t] RIGHT BEFORE the next observation to be condensed (`Obs_{t+1}`), i.e.:
        # Step 0 doc = P0 + (LiveState_0 + Obs_1) + Obs_2 + Obs_3 + Obs_4 + Obs_5 + Obs_6 + S_active
        # Step 1 doc = (P0) + (Cond_1 + LiveState_1) + (Obs_2 + Obs_3 + Obs_4 + Obs_5 + Obs_6 + S_active) + Tail_1
        #   -> Notice Step 1 saved doc is: P0 + Cond_1 + (LiveState_1 + Obs_2) + (Obs_3 + ... + Obs_6 + S_active + Tail_1)!!
        # Step 2 doc = (P0 + Cond_1) + (Cond_2 + LiveState_2) + (Obs_3 + ... + Obs_6 + S_active + Tail_1) + Tail_2!!
        # EVERY STEP t=1..6 HAS 100% CONTIGUOUS COMMON PREFIX, 100% SINGLE MIDDLE COMPACTION (~ -1,080 toks), AND 100% EXACT SURVIVING SUFFIX + NEW TAIL!!
        doc0 = list(p0_ids) + list(e_old_ids) + list(ep_obs[0][1])
        for k in range(1, n_steps):
            doc0.extend(ep_obs[k][1])
        doc0.extend(s_active_ids)

        steps = []
        cur_prefix = list(p0_ids)
        rem_obs = [ list(ep_obs[k][1]) for k in range(1, n_steps) ]
        cur_s_tail = list(s_active_ids)
        prev_e_len = len(e_old_ids) + len(ep_obs[0][1])

        for t_idx in range(n_steps):
            t_num = t_idx + 1
            use_new = (t_num % 2 == 1)
            live_e = e_new_ids if use_new else e_old_ids
            ans = probe["answer"] if use_new else probe["stale"]
            stl = probe["stale"] if use_new else probe["answer"]

            e_new_step = list(ep_conds[t_idx]) + list(live_e)
            surv_suffix = []
            for ro in rem_obs:
                surv_suffix.extend(ro)
            surv_suffix.extend(cur_s_tail)

            tail_new = list(ep_tails[t_idx])
            doc_t = list(cur_prefix) + e_new_step + surv_suffix + tail_new
            shift_toks = len(e_new_step) - prev_e_len

            steps.append(dict(
                step=t_num,
                doc_ids=doc_t,
                suffix_start=len(cur_prefix) + len(e_new_step),
                suffix_length=len(surv_suffix),
                save_len=len(doc_t),
                shift_toks=shift_toks,
                answers=ans, stale=stl, options=opts,
            ))

            # Advance sliding window state for t+1
            cur_prefix = cur_prefix + list(ep_conds[t_idx])
            if rem_obs:
                next_obs = rem_obs.pop(0)
                prev_e_len = len(live_e) + len(next_obs)
            else:
                prev_e_len = len(live_e)
            cur_s_tail = cur_s_tail + tail_new

        episodes.append(dict(
            id=item["id"], panel=item.get("panel", "M"),
            doc0=doc0, q_ids=q_ids, steps=steps,
        ))
    return episodes


def run_tdd_episode(port, task, mode, extra_top_frac=0.15):
    with tempfile.TemporaryDirectory(prefix="agentkv-tdd-") as d:
        wpath = Path(d)
        _setup_tdd_workspace(wpath, task["raw"])
        sp.flush_safe(port)
        sess0 = f"tdd_{mode}_{task['id']}_s0"
        t0_ms = 0.0
        if mode != "live_stock":
            t0r = sp.timed_request(port, dict(
                input_ids=task["p"] + task["old"] + task["s"], extra_key=sess0, rid=sess0 + "_o", stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
            ))
            t0_ms = t0r["ttft_ms"]

        pref = task["p"] + task["new"]
        body = pref + task["s"]
        tail_ids = list(task["q1_ids"])
        tok_local = run_tdd_episode._tok

        turns = []
        passed = False
        cur_sess = sess0
        for turn_i in range(1, 4):
            t_start = time.perf_counter()
            if mode == "live_stock":
                res = sp.timed_request(port, dict(
                    input_ids=body + tail_ids, rid=f"tdd_stk_{task['id']}_t{turn_i}", stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))
            elif turn_i == 1:
                sess1 = f"tdd_{mode}_{task['id']}_s1"
                meta = dict(
                    suffix_start=len(pref), suffix_length=len(task["s"]),
                    repair_token_spans=[], save_as=sess1, save_len=len(body),
                )
                if mode in ("live_scr", "agentkv_zpak"):
                    meta["top_frac"] = extra_top_frac
                erid = encode_metadata(f"{sess1}_e1", meta)
                res = sp.timed_request(port, dict(
                    input_ids=body + tail_ids, extra_key=sess0, rid=erid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))
                cur_sess = sess1
            else:
                # Subsequent TDD retry reuses the repaired body session cur_sess with 0 middle shift!
                meta = dict(suffix_start=len(pref), suffix_length=len(task["s"]), repair_token_spans=[], top_frac=0.0)
                erid = encode_metadata(f"{cur_sess}_e{turn_i}", meta)
                res = sp.timed_request(port, dict(
                    input_ids=body + tail_ids, extra_key=cur_sess, rid=erid, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=32),
                ))

            gen = res["generated"] or ""
            m = re.search(r"(policy-(?:audit|bypass|relaxed|strict))", gen)
            if m:
                _write_deployment(wpath, m.group(1))
            u0 = time.perf_counter()
            uproc = subprocess.run(
                ["python3", "-B", "-m", "unittest", "test_deployment.py"],
                cwd=wpath, capture_output=True, text=True, timeout=15,
            )
            tool_ms = (time.perf_counter() - u0) * 1000.0
            turns.append(dict(
                turn=turn_i, ttft_ms=round(res["ttft_ms"], 1), e2e_ms=round(res["e2e_ms"], 1),
                tool_ms=round(tool_ms, 1), rc=uproc.returncode, gen=gen[:60],
            ))
            if uproc.returncode == 0:
                passed = True
                break
            trace = (uproc.stdout + uproc.stderr)[-800:]
            fb = (
                f"{gen}<|im_end|>\n<|im_start|>user\nReal unittest failed:\n{trace}\n"
                "Re-check live_api.py and resolve_handler() and reply ONLY: EDIT_FILE deployment.py <policy_tag>.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            tail_ids.extend(tok_local.encode(fb, add_special_tokens=False))

        return dict(
            id=task["id"], passed=100.0 if passed else 0.0,
            first_turn_pass=100.0 if turns[0]["rc"] == 0 else 0.0,
            rounds_used=len(turns), t1_ttft_ms=turns[0]["ttft_ms"],
            episode_llm_plus_tool_ms=round(sum(x["e2e_ms"] + x["tool_ms"] for x in turns), 1),
            t0_ms=round(t0_ms, 1),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary_sys23.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {
        "model": Path(args.model_path).name,
        "aider_chained_swe": {},
        "aider_unittest_tdd": {},
        "openhands_condenser": {},
    }

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    run_tdd_episode._tok = tok
    model_kind = mab._detect_model_kind(args.model_path)
    mname_disp = Path(args.model_path).name

    swe_sessions = load_aider_chained_sessions(tok, max_sessions=26)
    tdd_tasks = load_aider_tdd_tasks(tok)
    oh_episodes = build_openhands_condenser_episodes(tok, n_episodes=24, n_steps=6)
    print(f"=== Systems 2 & 3 ({mname_disp}, {model_kind}) on GPU {args.gpus}: swe_sessions={len(swe_sessions)}, tdd={len(tdd_tasks)}, openhands={len(oh_episodes)}x6 ===", flush=True)

    # -------------------------------------------------------------------------
    # 1. live_stock across 2A, 2B, 3A
    # -------------------------------------------------------------------------
    if any("live_stock" not in summary[k] for k in ("aider_chained_swe", "aider_unittest_tdd", "openhands_condenser")):
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "stock", out_dir, False, {})
        try:
            w = tdd_tasks[0]
            sp.timed_request(args.port, dict(input_ids=w["p"]+w["new"]+w["s"]+w["q1_ids"], rid="wu_stk", stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            if "live_stock" not in summary["aider_chained_swe"]:
                rows = []
                for sess in swe_sessions:
                    sp.flush_safe(args.port)
                    for rd in sess["rounds"]:
                        res = sp.timed_request(args.port, dict(
                            input_ids=sess["p"] + rd["e_ids"] + sess["s"] + rd["q_ids"],
                            rid=f"stk_swe_{sess['id']}_r{rd['t']}", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=64),
                        ))
                        em, sim, st_hit = score_aider_probe(res["generated"], rd["expected_new"], rd["stale_old"])
                        rows.append(dict(id=sess["id"], round=rd["t"], em=em, sim=sim, stale_hit=st_hit, ttft_ms=round(res["ttft_ms"], 1)))
                rec = dict(
                    n_sessions=len(swe_sessions), n_rounds=len(rows),
                    em=round(statistics.mean(r["em"] for r in rows), 2),
                    edit_sim=round(statistics.mean(r["sim"] for r in rows), 2),
                    stale_rate=round(statistics.mean(r["stale_hit"] for r in rows), 2),
                    med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1),
                    ttft_speedup=1.00,
                )
                summary["aider_chained_swe"]["live_stock"] = rec
                (out_dir / "rows_swe_stock.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Aider-SWE    | live_stock  ] EM={rec['em']:6.2f}% Sim={rec['edit_sim']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)

            if "live_stock" not in summary["aider_unittest_tdd"]:
                rows = [run_tdd_episode(args.port, t, "live_stock") for t in tdd_tasks]
                rec = dict(
                    n=len(rows),
                    pass_rate=round(statistics.mean(r["passed"] for r in rows), 2),
                    turn1_pass_rate=round(statistics.mean(r["first_turn_pass"] for r in rows), 2),
                    mean_rounds=round(statistics.mean(r["rounds_used"] for r in rows), 2),
                    med_t1_ttft_ms=round(statistics.median(r["t1_ttft_ms"] for r in rows), 1),
                    mean_episode_ms=round(statistics.mean(r["episode_llm_plus_tool_ms"] for r in rows), 1),
                    ttft_speedup=1.00,
                )
                summary["aider_unittest_tdd"]["live_stock"] = rec
                (out_dir / "rows_tdd_stock.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Aider-TDD    | live_stock  ] Pass={rec['pass_rate']:6.2f}% (T1={rec['turn1_pass_rate']:5.1f}%) | TTFT={rec['med_t1_ttft_ms']:6.1f}ms", flush=True)

            if "live_stock" not in summary["openhands_condenser"]:
                rows = []
                by_step = {str(k): [] for k in range(1, 7)}
                for ep in oh_episodes:
                    sp.flush_safe(args.port)
                    for st in ep["steps"]:
                        res = sp.timed_request(args.port, dict(
                            input_ids=st["doc_ids"] + ep["q_ids"],
                            rid=f"stk_oh_{ep['id']}_s{st['step']}", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=24),
                        ))
                        ok, _ = cb.score_item(res["generated"], st["answers"], st["stale"], st["options"])
                        em = 100.0 if ok else 0.0
                        ro = dict(id=ep["id"], step=st["step"], shift=st["shift_toks"], em=em, ttft_ms=round(res["ttft_ms"], 1))
                        rows.append(ro)
                        by_step[str(st["step"])].append(ro)
                rec = dict(
                    n_steps_total=len(rows),
                    overall_em=round(statistics.mean(r["em"] for r in rows), 2),
                    step_em={str(k): round(statistics.mean(r["em"] for r in by_step[str(k)]), 2) for k in range(1, 7)},
                    mean_shift_toks=round(statistics.mean(r["shift"] for r in rows), 1),
                    med_ttft_ms=round(statistics.median(r["ttft_ms"] for r in rows), 1),
                    ttft_speedup=1.00,
                )
                summary["openhands_condenser"]["live_stock"] = rec
                (out_dir / "rows_oh_stock.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | OpenHands-6S | live_stock  ] Overall={rec['overall_em']:6.2f}% S1={rec['step_em']['1']}% S6={rec['step_em']['6']}% | avg_shift={rec['mean_shift_toks']} | TTFT={rec['med_ttft_ms']:6.1f}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # 2. live_agentkvshift across 2A, 2B, 3A (Chained via save_as!)
    # -------------------------------------------------------------------------
    if any("live_agentkvshift" not in summary[k] for k in ("aider_chained_swe", "aider_unittest_tdd", "openhands_condenser")):
        if model_kind == "hybrid":
            xenv_sh = {"AGENTKV_STRIDE": "64", "AGENTKV_PDRC_STRIDE": "1024", "AGENTKV_PDRC_PROBE": "64", "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2"}
        else:
            xenv_sh = {"AGENTKV_STRIDE": "256", "AGENTKV_PDRC_STRIDE": "512", "AGENTKV_PDRC_PROBE": "16", "AGENTKV_PDRC_THRESH": "99.0", "AGENTKV_PDRC_WIENER": "2"}
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "agentkvshift", out_dir, True, xenv_sh)
        try:
            if "live_agentkvshift" not in summary["aider_chained_swe"]:
                rows = []
                for sess in swe_sessions:
                    sp.flush_safe(args.port)
                    prev_s = f"shf_swe_{sess['id']}_s0"
                    sp.timed_request(args.port, dict(
                        input_ids=sess["p"] + sess["e0"] + sess["s"], extra_key=prev_s, rid=prev_s + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    n_r = len(sess["rounds"])
                    for idx, rd in enumerate(sess["rounds"]):
                        next_s = f"shf_swe_{sess['id']}_s{rd['t']}"
                        pref = sess["p"] + rd["e_ids"]
                        body = pref + sess["s"]
                        meta = dict(suffix_start=len(pref), suffix_length=len(sess["s"]), repair_token_spans=[])
                        if idx + 1 < n_r:
                            meta["save_as"] = next_s
                            meta["save_len"] = len(body)
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(
                            input_ids=body + rd["q_ids"], extra_key=prev_s, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=64),
                        ))
                        em, sim, st_hit = score_aider_probe(res["generated"], rd["expected_new"], rd["stale_old"])
                        rows.append(dict(id=sess["id"], round=rd["t"], em=em, sim=sim, stale_hit=st_hit, ttft_ms=round(res["ttft_ms"], 1)))
                        prev_s = next_s
                stk_t = summary["aider_chained_swe"]["live_stock"]["med_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                rec = dict(
                    n_sessions=len(swe_sessions), n_rounds=len(rows),
                    em=round(statistics.mean(r["em"] for r in rows), 2),
                    edit_sim=round(statistics.mean(r["sim"] for r in rows), 2),
                    stale_rate=round(statistics.mean(r["stale_hit"] for r in rows), 2),
                    med_ttft_ms=round(med_t, 1),
                    ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                )
                summary["aider_chained_swe"]["live_agentkvshift"] = rec
                (out_dir / "rows_swe_shift.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Aider-SWE    | agentkvshift] EM={rec['em']:6.2f}% Sim={rec['edit_sim']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)

            if "live_agentkvshift" not in summary["aider_unittest_tdd"]:
                rows = [run_tdd_episode(args.port, t, "live_agentkvshift") for t in tdd_tasks]
                stk_t = summary["aider_unittest_tdd"]["live_stock"]["med_t1_ttft_ms"]
                med_t = statistics.median(r["t1_ttft_ms"] for r in rows)
                rec = dict(
                    n=len(rows),
                    pass_rate=round(statistics.mean(r["passed"] for r in rows), 2),
                    turn1_pass_rate=round(statistics.mean(r["first_turn_pass"] for r in rows), 2),
                    mean_rounds=round(statistics.mean(r["rounds_used"] for r in rows), 2),
                    med_t1_ttft_ms=round(med_t, 1),
                    mean_episode_ms=round(statistics.mean(r["episode_llm_plus_tool_ms"] for r in rows), 1),
                    ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                )
                summary["aider_unittest_tdd"]["live_agentkvshift"] = rec
                (out_dir / "rows_tdd_shift.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | Aider-TDD    | agentkvshift] Pass={rec['pass_rate']:6.2f}% (T1={rec['turn1_pass_rate']:5.1f}%) | TTFT={rec['med_t1_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)

            if "live_agentkvshift" not in summary["openhands_condenser"]:
                rows = []
                by_step = {str(k): [] for k in range(1, 7)}
                for ep in oh_episodes:
                    sp.flush_safe(args.port)
                    prev_s = f"shf_oh_{ep['id']}_s0"
                    sp.timed_request(args.port, dict(
                        input_ids=ep["doc0"], extra_key=prev_s, rid=prev_s + "_o", stream=True,
                        sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                    ))
                    for st in ep["steps"]:
                        next_s = f"shf_oh_{ep['id']}_s{st['step']}"
                        meta = dict(suffix_start=st["suffix_start"], suffix_length=st["suffix_length"], repair_token_spans=[])
                        if st["step"] < 6:
                            meta["save_as"] = next_s
                            meta["save_len"] = st["save_len"]
                        erid = encode_metadata(f"{next_s}_e", meta)
                        res = sp.timed_request(args.port, dict(
                            input_ids=st["doc_ids"] + ep["q_ids"], extra_key=prev_s, rid=erid, stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=24),
                        ))
                        ok, _ = cb.score_item(res["generated"], st["answers"], st["stale"], st["options"])
                        em = 100.0 if ok else 0.0
                        ro = dict(id=ep["id"], step=st["step"], shift=st["shift_toks"], em=em, ttft_ms=round(res["ttft_ms"], 1))
                        rows.append(ro)
                        by_step[str(st["step"])].append(ro)
                        prev_s = next_s
                stk_t = summary["openhands_condenser"]["live_stock"]["med_ttft_ms"]
                med_t = statistics.median(r["ttft_ms"] for r in rows)
                rec = dict(
                    n_steps_total=len(rows),
                    overall_em=round(statistics.mean(r["em"] for r in rows), 2),
                    step_em={str(k): round(statistics.mean(r["em"] for r in by_step[str(k)]), 2) for k in range(1, 7)},
                    mean_shift_toks=round(statistics.mean(r["shift"] for r in rows), 1),
                    med_ttft_ms=round(med_t, 1),
                    ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                )
                summary["openhands_condenser"]["live_agentkvshift"] = rec
                (out_dir / "rows_oh_shift.json").write_text(json.dumps(rows, indent=2))
                sum_path.write_text(json.dumps(summary, indent=2))
                print(f"[{mname_disp} | OpenHands-6S | agentkvshift] Overall={rec['overall_em']:6.2f}% S1={rec['step_em']['1']}% S6={rec['step_em']['6']}% | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    # -------------------------------------------------------------------------
    # 3. Single ZPA:k_batch Server -> live_scr (0%) & agentkv_zpak (15% + gdn_none) across 2A, 2B, 3A!
    # -------------------------------------------------------------------------
    need_zpa = any(m not in summary[k] for k in ("aider_chained_swe", "aider_unittest_tdd", "openhands_condenser") for m in ("live_scr", "agentkv_zpak"))
    if need_zpa:
        xenv_zpa = {
            "AGENTKV_STRIDE": "256",
            "AGENTKV_SIDE_DEVICE": "pinned_cpu",
            "AGENTKV_TRANSPORT_MODE": "none",
            "AGENTKV_ROUTER_CKPT": "ZPA:k_batch",
            "AGENTKV_ROUTER_TOP_FRAC": "0.15",
        }
        proc, logf = start_202_server(args.model_path, args.gpus, args.port, "zpak", out_dir, True, xenv_zpa)
        try:
            w = tdd_tasks[0]
            sp.flush_safe(args.port)
            sp.timed_request(args.port, dict(input_ids=w["p"]+w["old"]+w["s"], extra_key="wu_z", rid="wu_zo", stream=True, sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
            er_wu = encode_metadata("wu_ze", dict(suffix_start=len(w["p"]+w["new"]), suffix_length=len(w["s"]), repair_token_spans=[], top_frac=0.15))
            sp.timed_request(args.port, dict(input_ids=w["p"]+w["new"]+w["s"]+w["q1_ids"], extra_key="wu_z", rid=er_wu, stream=True, sampling_params=dict(temperature=0, max_new_tokens=8)))

            for mkey, rho in [("live_scr", 0.00), ("agentkv_zpak", 0.15)]:
                # 2A: Chained SWE multi-round
                if mkey not in summary["aider_chained_swe"]:
                    rows = []
                    for sess in swe_sessions:
                        sp.flush_safe(args.port)
                        prev_s = f"{mkey}_swe_{sess['id']}_s0"
                        sp.timed_request(args.port, dict(
                            input_ids=sess["p"] + sess["e0"] + sess["s"], extra_key=prev_s, rid=prev_s + "_o", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                        ))
                        n_r = len(sess["rounds"])
                        for idx, rd in enumerate(sess["rounds"]):
                            next_s = f"{mkey}_swe_{sess['id']}_s{rd['t']}"
                            pref = sess["p"] + rd["e_ids"]
                            body = pref + sess["s"]
                            meta = dict(suffix_start=len(pref), suffix_length=len(sess["s"]), repair_token_spans=[], top_frac=rho)
                            if idx + 1 < n_r:
                                meta["save_as"] = next_s
                                meta["save_len"] = len(body)
                            erid = encode_metadata(f"{next_s}_e", meta)
                            res = sp.timed_request(args.port, dict(
                                input_ids=body + rd["q_ids"], extra_key=prev_s, rid=erid, stream=True,
                                sampling_params=dict(temperature=0, max_new_tokens=64),
                            ))
                            em, sim, st_hit = score_aider_probe(res["generated"], rd["expected_new"], rd["stale_old"])
                            rows.append(dict(id=sess["id"], erid=erid, s_len=len(sess["s"]), round=rd["t"], em=em, sim=sim, stale_hit=st_hit, ttft_ms=round(res["ttft_ms"], 1)))
                            prev_s = next_s
                    plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak.jsonl")
                    stk_t = summary["aider_chained_swe"]["live_stock"]["med_ttft_ms"]
                    med_t = statistics.median(r["ttft_ms"] for r in rows)
                    r_ms = [float(plans.get(r["erid"], {}).get("router_ms", 0.0)) for r in rows]
                    recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                    rec = dict(
                        n_sessions=len(swe_sessions), n_rounds=len(rows),
                        em=round(statistics.mean(r["em"] for r in rows), 2),
                        edit_sim=round(statistics.mean(r["sim"] for r in rows), 2),
                        stale_rate=round(statistics.mean(r["stale_hit"] for r in rows), 2),
                        med_ttft_ms=round(med_t, 1),
                        ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                        med_router_ms=round(statistics.median(r_ms), 2),
                        mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2),
                    )
                    summary["aider_chained_swe"][mkey] = rec
                    (out_dir / f"rows_swe_{mkey}.json").write_text(json.dumps(rows, indent=2))
                    sum_path.write_text(json.dumps(summary, indent=2))
                    print(f"[{mname_disp} | Aider-SWE    | {mkey:12s}] EM={rec['em']:6.2f}% Sim={rec['edit_sim']:6.2f} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x) | router={rec['med_router_ms']}ms", flush=True)

                # 2B: Live Multi-File Python Unittest TDD
                if mkey not in summary["aider_unittest_tdd"]:
                    rows = [run_tdd_episode(args.port, t, mkey, extra_top_frac=rho) for t in tdd_tasks]
                    stk_t = summary["aider_unittest_tdd"]["live_stock"]["med_t1_ttft_ms"]
                    med_t = statistics.median(r["t1_ttft_ms"] for r in rows)
                    rec = dict(
                        n=len(rows),
                        pass_rate=round(statistics.mean(r["passed"] for r in rows), 2),
                        turn1_pass_rate=round(statistics.mean(r["first_turn_pass"] for r in rows), 2),
                        mean_rounds=round(statistics.mean(r["rounds_used"] for r in rows), 2),
                        med_t1_ttft_ms=round(med_t, 1),
                        mean_episode_ms=round(statistics.mean(r["episode_llm_plus_tool_ms"] for r in rows), 1),
                        ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                    )
                    summary["aider_unittest_tdd"][mkey] = rec
                    (out_dir / f"rows_tdd_{mkey}.json").write_text(json.dumps(rows, indent=2))
                    sum_path.write_text(json.dumps(summary, indent=2))
                    print(f"[{mname_disp} | Aider-TDD    | {mkey:12s}] Pass={rec['pass_rate']:6.2f}% (T1={rec['turn1_pass_rate']:5.1f}%) | TTFT={rec['med_t1_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x)", flush=True)

                # 3A: OpenHands ObservationMaskingCondenser 6-Step Chained Compaction
                if mkey not in summary["openhands_condenser"]:
                    rows = []
                    by_step = {str(k): [] for k in range(1, 7)}
                    for ep in oh_episodes:
                        sp.flush_safe(args.port)
                        prev_s = f"{mkey}_oh_{ep['id']}_s0"
                        sp.timed_request(args.port, dict(
                            input_ids=ep["doc0"], extra_key=prev_s, rid=prev_s + "_o", stream=True,
                            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
                        ))
                        for st in ep["steps"]:
                            next_s = f"{mkey}_oh_{ep['id']}_s{st['step']}"
                            meta = dict(
                                suffix_start=st["suffix_start"], suffix_length=st["suffix_length"],
                                repair_token_spans=[], top_frac=rho,
                            )
                            if st["step"] < 6:
                                meta["save_as"] = next_s
                                meta["save_len"] = st["save_len"]
                            erid = encode_metadata(f"{next_s}_e", meta)
                            res = sp.timed_request(args.port, dict(
                                input_ids=st["doc_ids"] + ep["q_ids"], extra_key=prev_s, rid=erid, stream=True,
                                sampling_params=dict(temperature=0, max_new_tokens=24),
                            ))
                            ok, _ = cb.score_item(res["generated"], st["answers"], st["stale"], st["options"])
                            em = 100.0 if ok else 0.0
                            ro = dict(
                                id=ep["id"], erid=erid, s_len=st["suffix_length"],
                                step=st["step"], shift=st["shift_toks"], em=em, ttft_ms=round(res["ttft_ms"], 1),
                            )
                            rows.append(ro)
                            by_step[str(st["step"])].append(ro)
                            prev_s = next_s
                    plans, splices, _ = parse_metrics_jsonl(out_dir / "zpak.jsonl")
                    stk_t = summary["openhands_condenser"]["live_stock"]["med_ttft_ms"]
                    med_t = statistics.median(r["ttft_ms"] for r in rows)
                    r_ms = [float(plans.get(r["erid"], {}).get("router_ms", 0.0)) for r in rows]
                    recomp = [max(0.0, 1.0 - splices.get(r["erid"], 0) / max(1, r["s_len"])) for r in rows]
                    rec = dict(
                        n_steps_total=len(rows),
                        overall_em=round(statistics.mean(r["em"] for r in rows), 2),
                        step_em={str(k): round(statistics.mean(r["em"] for r in by_step[str(k)]), 2) for k in range(1, 7)},
                        mean_shift_toks=round(statistics.mean(r["shift"] for r in rows), 1),
                        med_ttft_ms=round(med_t, 1),
                        ttft_speedup=round(stk_t / max(0.1, med_t), 2),
                        med_router_ms=round(statistics.median(r_ms), 2),
                        mean_realized_recomp_pct=round(100.0 * statistics.mean(recomp), 2),
                    )
                    summary["openhands_condenser"][mkey] = rec
                    (out_dir / f"rows_oh_{mkey}.json").write_text(json.dumps(rows, indent=2))
                    sum_path.write_text(json.dumps(summary, indent=2))
                    print(f"[{mname_disp} | OpenHands-6S | {mkey:12s}] Overall={rec['overall_em']:6.2f}% S1={rec['step_em']['1']}% S6={rec['step_em']['6']}% | avg_shift={rec['mean_shift_toks']} | TTFT={rec['med_ttft_ms']:6.1f}ms ({rec['ttft_speedup']}x) | router={rec['med_router_ms']}ms", flush=True)
        finally:
            mab.stop_server(proc, logf, args.gpus)

    print(f"SYS23_AIDER_OPENHANDS_DONE ({mname_disp})", flush=True)


if __name__ == "__main__":
    main()
