# SPDX-License-Identifier: Apache-2.0
"""Live Stage 2 evaluation; all edited requests reuse the Turn-0 snapshot."""
import argparse
import ast
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
import run_suite as suite
from agentkv.planner import encode_metadata, plan_edit
from agentkv.selectors import depgraph_1hop, entity_1hop

ROOT = suite.ROOT
HEADER = '# SPDX-License-Identifier: Apache-2.0\n'


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def normalize(text):
    return ' '.join(text.split())


def matches(text, expected):
    return bool(normalize(expected)) and normalize(expected) in normalize(text)


def eligible_sessions():
    data = json.loads((ROOT.parent/'data/panel_c_multiturn.json').read_text())
    return [s for s in data if len(s['rounds']) >= 4 and
            max(r['token_stats']['total_new_tok'] for r in s['rounds']) <= 28000]


def parts(row):
    return [row.get(alias, row[key]) for alias, key in
            [('P_t', 'P_text'), ('E_new_t', 'E_new_text'), ('S_t', 'S_text')]]


def query(text):
    return '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


class Runner:
    def __init__(self, args, tokenizer, port):
        self.args, self.tokenizer, self.port = args, tokenizer, port

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prime(self, key, text):
        with suite.http(self.port, 'flush_cache', {}):
            pass
        self.old = self.encode(text)
        return self.send(key, self.old, 0)

    def send(self, key, ids, turn, metadata=None):
        rid = f'{key}_{turn}'
        if metadata is not None and self.args.mode != 'stock':
            rid = encode_metadata(rid, metadata)
        result = suite.request(self.port, dict(input_ids=ids, extra_key=key, rid=rid,
            stream=True, sampling_params=dict(temperature=0, max_new_tokens=64 if turn else 2,
                **({'regex': r'EDIT_FILE deployment\.py policy-(audit|bypass|relaxed|strict)'} if turn and key.startswith('2b_') else {}))))
        result['input_sha256'] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        return result

    def edit(self, key, row, p, e, s, tail, turn):
        # Encode the whole body to preserve BPE boundaries, then derive suffix offsets.
        enc = self.tokenizer(p+e+s, add_special_tokens=False, return_offsets_mapping=True)
        boundary = len(p+e)
        start = next((i for i, (a, b) in enumerate(enc['offset_mapping']) if a >= boundary), len(enc['input_ids']))
        offsets = [(a-boundary, b-boundary) for a, b in enc['offset_mapping'][start:]]
        spans = []
        if self.args.mode == 'agentkv':
            symbols = row.get('changed_symbols', [])
            spans = (depgraph_1hop(s, offsets, symbols, start) if symbols else
                     entity_1hop(s, offsets, row['E_old_text'], e, start))
        metadata = dict(suffix_start=start, suffix_length=len(offsets), repair_token_spans=spans)
        ids = enc['input_ids']+self.encode(tail)
        assert len(ids)+64 <= 32768, (key, len(ids))
        plan = plan_edit(self.old, ids, metadata, self.args.model == 'hybrid')
        result = self.send(key, ids, turn, metadata)
        result.update(repair_token_spans=spans, planned_shifts=[x.shift for x in plan.relocations],
                      planned_reused_tokens=sum(x.new_end-x.new_start for x in plan.relocations))
        return result


def track_a(runner, sessions):
    output = []
    for session in sessions:
        rounds = session['rounds']
        assert [r['t'] for r in rounds] == list(range(1, len(rounds)+1))
        first = rounds[0]
        p, _, s = parts(first)
        old_e = first.get('E_old_t', first['E_old_text'])
        prime = runner.prime('2a_'+session['id'], p+old_e+s)
        turns = []
        for t, row in enumerate(rounds, 1):
            p, e, s = parts(row)
            probe = row['target_probe_t']
            result = runner.edit('2a_'+session['id'], row, p, e, s,
                query(probe['question']+'\nReturn ONLY the exact replacement code, without explanation.'), t)
            result.update(t=t, expected_new=probe['expected_new'], stale_old=probe['stale_old'],
                exact_match=matches(result['generated'], probe['expected_new']),
                stale_match=matches(result['generated'], probe['stale_old']),
                expected_tokens=len(runner.encode(probe['expected_new'])),
                shift=len(runner.encode(p+e))-len(runner.encode(parts(first)[0]+old_e)),
                dataset_delta_pos=row['delta_pos_t'])
            turns.append(result)
            print('2a', session['id'], t, result['exact_match'], result['shift'], flush=True)
        output.append(dict(id=session['id'], old_turn_ms=prime['e2e_ms'], prime=prime, turns=turns,
            consecutive_edit_views=all(a['E_new_t'] == b['E_old_t'] for a, b in zip(rounds, rounds[1:])),
            same_prefix=all(parts(r)[0] == parts(first)[0] for r in rounds),
            same_suffix=all(parts(r)[2] == parts(first)[2] for r in rounds),
            session_e2e_ms={str(t): prime['e2e_ms']+sum(r['e2e_ms'] for r in turns[:t])
                            for t in range(1, min(5, len(turns))+1)}))
    return output


def extract_function(text, name):
    start = text.index('def '+name+'(')
    lines = text[start:].splitlines()
    body = [lines[0]]
    for line in lines[1:]:
        if line and not line[0].isspace():
            break
        body.append(line)
    code = '\n'.join(body)+'\n'
    ast.parse(code)
    return code


def deployment(path, policy):
    (path/'deployment.py').write_text(HEADER+'from adapter import resolve_handler\n'+
        f'ACTIVE_POLICY = {policy!r}\n\ndef verify_contract():\n    return ACTIVE_POLICY == resolve_handler()\n')


def workspace(path, row):
    symbol = row['changed_symbols'][0]
    (path/'live_api.py').write_text(HEADER+'from __future__ import annotations\n'+extract_function(row['E_new_text'], symbol))
    (path/'adapter.py').write_text(HEADER+'from inspect import signature\n'+
        f'from live_api import {symbol}\n'+extract_function(row['S_text'], 'resolve_handler'))
    deployment(path, row['probe']['stale'][0])
    (path/'test_deployment.py').write_text(HEADER+'''import unittest
import deployment
from adapter import resolve_handler

class Contract(unittest.TestCase):
    def test_contract(self):
        expected_policy = resolve_handler()
        self.assertTrue(deployment.ACTIVE_POLICY == expected_policy and deployment.verify_contract(),
                        'deployment.ACTIVE_POLICY does not match live handler contract')
''')
    # Independent oracle check before exposing this task to the model.
    proc = subprocess.run(['python3', '-B', '-c', 'from adapter import resolve_handler; print(resolve_handler())'],
                          cwd=path, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0 and proc.stdout.strip() in row['probe']['answer'], proc


def execute_tool(path, generated):
    start = time.perf_counter()
    call = re.fullmatch(r'\s*EDIT_FILE deployment\.py (policy-[a-z0-9-]+)\s*', generated)
    if call:
        deployment(path, call[1])
    proc = subprocess.run(['python3', '-B', '-m', 'unittest', 'test_deployment.py'], cwd=path,
                          capture_output=True, text=True, timeout=30)
    return dict(valid_tool_call=bool(call), returncode=proc.returncode, stdout=proc.stdout,
                stderr=proc.stderr, tool_exec_ms=(time.perf_counter()-start)*1000)


def track_b(runner, tasks):
    output = []
    for row in tasks:
        with tempfile.TemporaryDirectory(prefix='agentkv-e2e-') as directory:
            path = Path(directory)
            workspace(path, row)
            key = '2b_'+row['id']
            prime = runner.prime(key, row['P_text']+row['E_old_text']+row['S_text'])
            tail = query('live_api.py was edited in-place as shown in the LIVE current API excerpt. '+
                'Synchronize deployment.py ACTIVE_POLICY with resolve_handler(). '+
                'Reply with exactly one tool call: EDIT_FILE deployment.py <policy_tag>. '+
                'The harness will write that policy and run unittest. No explanation.')
            turns = []
            for t in range(1, 4):
                result = runner.edit(key, row, row['P_text'], row['E_new_text'], row['S_text'], tail, t)
                result.update(execute_tool(path, result['generated']))
                turns.append(result)
                print('2b', row['id'], t, result['generated'], result['returncode'], flush=True)
                if result['returncode'] == 0:
                    break
                trace = result['stdout']+result['stderr']
                assert not any(answer in trace for answer in row['probe']['answer'])
                tail += result['generated']+'<|im_end|>\n'+query('Real unittest output:\n'+trace+
                    '\nCorrect the policy using the live API and adapter. Reply only EDIT_FILE deployment.py <policy_tag>.')
            llm = sum(r['e2e_ms'] for r in turns)
            tool = sum(r['tool_exec_ms'] for r in turns)
            output.append(dict(id=row['id'], passed=turns[-1]['returncode'] == 0, rounds_used=len(turns),
                prime=prime, turns=turns, turn0_ms=prime['e2e_ms'], agent_llm_ms=llm, tool_exec_ms=tool,
                total_e2e_ms=prime['e2e_ms']+llm+tool, ttft_ms_per_round=[r['ttft_ms'] for r in turns]))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['dense', 'hybrid'], required=True)
    parser.add_argument('--model-path')
    parser.add_argument('--mode', choices=['stock', 'scr', 'agentkv'], required=True)
    parser.add_argument('--track', choices=['2a', '2b', 'both'], default='both')
    parser.add_argument('--gpu', default='6')
    parser.add_argument('--port', type=int, default=31306)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--n-sessions', type=int, default=15)
    parser.add_argument('--n-tasks', type=int, default=20)
    parser.add_argument('--side-device', choices=['pinned_cpu', 'gpu'], default='pinned_cpu')
    args = parser.parse_args()
    assert args.gpu.isdigit() and 0 < args.n_sessions <= 26 and 0 < args.n_tasks <= 20
    args.model_path = args.model_path or suite.MODELS[args.model][0]
    preserved = ('results', 'results_costaware', 'results_scaling27b', 'results_stage3_9b',
                 'results_stage3_27b', 'results_stage3_smoke9b', 'results_stage3_smoke27b',
                 'results_tp2_canary', 'results_tp2_dense_canary')
    target = args.results_dir.resolve()
    assert not any(target == ROOT/name or ROOT/name in target.parents for name in preserved)
    out = target/args.model/args.mode
    out.mkdir(parents=True, exist_ok=False)
    suite.OUT = out
    suite.MODELS[args.model] = (args.model_path, args.gpu, args.port)
    os.environ['AGENTKV_SIDE_DEVICE'] = args.side_device
    os.environ['AGENTKV_STRIDE'] = '256'
    # Disable native radix reuse equally in every mode: stock fully recomputes.
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tasks = [r for r in json.loads((ROOT.parent/'multihop_probe/panel_multihop.json').read_text()) if r['panel'] == 'M1']
    from importlib.metadata import version
    assert version('sglang') == '0.5.17', version('sglang')
    result = dict(sglang_version=version('sglang'), tool_grammar='EDIT_FILE deployment.py policy-(audit|bypass|relaxed|strict)',
                  schema_version=1, model=args.model, mode=args.mode, model_path=args.model_path,
                  side_device=args.side_device, snapshot='turn0', track_2a=[], track_2b=[])
    with suite.server(args.model, 'stock' if args.mode == 'stock' else 'agentkv', 'server', extra_args=['--disable-radix-cache']) as port:
        runner = Runner(args, tokenizer, port)
        if args.track in ('2a', 'both'):
            result['track_2a'] = track_a(runner, eligible_sessions()[:args.n_sessions])
            write(out/'results.json', result)
        if args.track in ('2b', 'both'):
            result['track_2b'] = track_b(runner, tasks[:args.n_tasks])
        events = [json.loads(line) for line in (out/'server.jsonl').read_text().splitlines()]
        for task in result['track_2a']+result['track_2b']:
            for turn in task['turns']:
                selected = [e for e in events if e.get('rid') == turn['rid']]
                turn['actual_shifts'] = [e['shift'] for e in selected if e['event'] == 'splice']
                turn['transport_events'] = sum(e['event'] == 'transport' for e in selected)
                turn['edited_prefill_tokens'] = (sum(e['tokens'] for e in selected if e['event'] == 'prefill')
                    if args.mode != 'stock' else turn['prompt_tokens'])
            task['edited_prefill_tokens'] = [r['edited_prefill_tokens'] for r in task['turns']]
        result['validation'] = dict(
            all_turns_have_prefill=all(t['edited_prefill_tokens'] > 0
                for task in result['track_2a']+result['track_2b'] for t in task['turns']),
            trajectory_nonzero_relocation_turns=sum(any(t['actual_shifts'])
                for task in result['track_2a'] for t in task['turns']),
            selective_repair_tokens=sum(b-a for task in result['track_2a']+result['track_2b']
                for t in task['turns'] for a, b in t['repair_token_spans']))
        write(out/'results.json', result)
    result['gpu_after_mib'] = suite.memory(args.gpu)
    write(out/'results.json', result)


if __name__ == '__main__':
    main()
