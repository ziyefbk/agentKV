# SPDX-License-Identifier: Apache-2.0
"""Live file-buffer coding episodes with hidden official Verified grading."""
import argparse
import ast
from collections import Counter
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT/'vendor'), str(ROOT.parent/'swebench_verified')]
import build_verified_subset as official
from agentkv.planner import encode_metadata
from agentkv.selectors import depgraph_1hop

INSTRUCTIONS = '''You are a coding agent working in a real git repository. Fix the issue.
The LIVE FILE BUFFER is refreshed from disk after edits. REPOSITORY EXPLORATION
contains earlier source excerpts and may be stale. Prefer the live buffer.
Return exactly one command per response, no Markdown fences or explanation:
VIEW <relative_path> <start_line> <end_line>
SEARCH <quoted_pattern> <relative_subdir>
EDIT <relative_path>
<<<OLD
exact existing text
===
replacement text
>>>NEW
TEST <relative_test_path_or_runner_arguments>
FINISH
EDIT must match exactly once, preserves all other text, and writes to disk.
Use VIEW or SEARCH when needed. Make a focused fix, run relevant tests, then FINISH.
Do not alter tests to conceal a defect. You have a limited turn budget.
'''


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def http(port, route, data=None):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/{route}',
          data=None if data is None else json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    return urllib.request.urlopen(req, timeout=600)


def request(port, ids, rid, key, tokens):
    start, ttft, last = time.perf_counter(), None, None
    with http(port, 'generate', dict(input_ids=ids, rid=rid, extra_key=key, stream=True,
              sampling_params=dict(temperature=0, max_new_tokens=tokens))) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            if line[6:].strip() == b'[DONE]':
                break
            last = json.loads(line[6:])
            if 'error' in last:
                raise RuntimeError(last)
            if ttft is None and last.get('text'):
                ttft = 1000*(time.perf_counter()-start)
    if last is None:
        raise RuntimeError('Empty inference response')
    return dict(rid=rid, generated=last['text'], prompt_tokens=len(ids), ttft_ms=ttft,
                llm_ms=1000*(time.perf_counter()-start), meta_info=last.get('meta_info', {}))


def gpu_memory(gpus):
    return [int(subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=memory.used',
             '--format=csv,noheader,nounits'], text=True).strip()) for gpu in gpus.split(',')]


@contextmanager
def server(args, out):
    if args.connect:
        with http(args.port, 'get_server_info') as response:
            info = json.load(response)
        settings = info.get('server_args', info)
        if not settings.get('disable_radix_cache'):
            raise RuntimeError('Connected server must disable radix cache')
        write(out/'connected_server.json', info)
        yield args.port
        return
    if any(gpu_memory(args.gpus)):
        raise RuntimeError('Requested GPUs are not completely free')
    version = subprocess.check_output([args.server_python, '-c',
              'from importlib.metadata import version; print(version("sglang"))'], text=True).strip()
    if version != '0.5.17':
        raise RuntimeError(f'Expected SGLang 0.5.17, got {version}')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=f'{ROOT}/agentkv/_site:{ROOT}:{ROOT}/vendor', AGENTKV_ENABLED=str(int(args.mode != 'stock')),
        AGENTKV_MODEL=args.model_kind, AGENTKV_SIDE_DEVICE=args.side_device,
        AGENTKV_TRANSPORT_MODE=args.transport_mode, AGENTKV_POST_REPAIR_HORIZON=os.getenv('AGENTKV_POST_REPAIR_HORIZON', '0'), AGENTKV_METRICS_PATH=str(out/'server.jsonl'),
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1')
    env['PATH'] = str(Path(args.server_python).parent)+':'+env['PATH']
    for name, directory in [('HF_HOME','hf'), ('XDG_CACHE_HOME','xdg'), ('TRITON_CACHE_DIR','triton'),
            ('FLASHINFER_WORKSPACE_BASE','flashinfer'), ('TORCHINDUCTOR_CACHE_DIR','inductor'),
            ('CUDA_CACHE_PATH','cuda'), ('TVM_FFI_CACHE_DIR','tvm_ffi'), ('TMPDIR','tmp')]:
        path = ROOT/'cache'/directory
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    cmd = [args.server_python, '-m', 'sglang.launch_server', '--model-path', args.model_path,
        '--host', '127.0.0.1', '--port', str(args.port), '--tp-size', str(len(args.gpus.split(','))),
        '--dtype', 'bfloat16', '--mem-fraction-static', str(args.mem_fraction_static), '--max-running-requests', '1',
        '--context-length', '32768', '--chunked-prefill-size', '1024', '--attention-backend', 'flashinfer',
        '--disable-radix-cache', '--disable-cuda-graph', '--disable-overlap-schedule',
        '--mm-feature-transport', 'cpu', '--file-storage-path', str(ROOT/'storage')]
    record = dict(cmd=cmd, sglang_version=version, env={k:v for k,v in env.items() if k.startswith('AGENTKV_')})
    (out/'server.jsonl').touch()
    with (out/'server.log').open('w') as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record['pid'] = proc.pid
        write(out/'server_run.json', record)
        try:
            deadline = time.monotonic()+900
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'Server exited; see {out}/server.log')
                try:
                    with http(args.port, 'health'):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('Server startup')
            yield args.port
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            for _ in range(100):
                try:
                    os.waitpid(-proc.pid, os.WNOHANG)
                except ChildProcessError:
                    pass
                if not any(gpu_memory(args.gpus)):
                    break
                time.sleep(.2)
            record['gpu_after_mib'] = gpu_memory(args.gpus)
            write(out/'server_run.json', record)
            if any(record['gpu_after_mib']):
                raise RuntimeError('GPU cleanup did not complete')


def terms(text):
    return re.findall(r'[a-z_][a-z_0-9]{2,}', text.lower())


def retrieve(path, problem):
    """BM25 source-window ranking; inputs deliberately exclude all grading data."""
    files = subprocess.check_output(['git','ls-files','-z'], cwd=path).decode().split('\0')
    docs, df = [], Counter()
    for name in files:
        if not name.endswith('.py'):
            continue
        file = path/name
        if not file.is_file() or file.is_symlink() or file.stat().st_size > 500000:
            continue
        lines = file.read_text(errors='replace').splitlines(keepends=True)
        for start in range(0, len(lines), 100):
            text = ''.join(lines[start:start+120])
            counts = Counter(terms(name+'\n'+text))
            if counts:
                docs.append((name, start, text, counts))
                df.update(counts.keys())
    if not docs:
        raise RuntimeError('No retrievable source')
    avg = sum(sum(d[3].values()) for d in docs)/len(docs)
    query = set(terms(problem))
    ranked = []
    for name, start, text, counts in docs:
        length = sum(counts.values())
        score = sum(math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5))*counts[t]*2.5/
                    (counts[t]+1.5*(.25+.75*length/avg)) for t in query if counts[t])
        ranked.append((score, name, start, text))
    return sorted(ranked, key=lambda x:(-x[0], x[1], x[2]))


class Workspace:
    def __init__(self, path, problem, tokenizer, target_tokens=10000):
        self.path, self.tokenizer = path, tokenizer
        self.windows, self.changed = {}, set()
        self.prefix = '<|im_start|>system\n'+INSTRUCTIONS+'<|im_end|>\n<|im_start|>user\nISSUE\n'+problem+'\nLIVE FILE BUFFER\n'
        ranked = retrieve(path, problem)
        first = next(r for r in ranked if r[1].endswith('.py') and 'test' not in r[1].split('/')[-1])
        self.windows[first[1]] = (first[2], first[2]+120)
        self.suffix = '\nREPOSITORY EXPLORATION (earlier source snapshots)\n'
        self.retrieval = []
        for score, name, start, text in ranked:
            if (name, start) == (first[1], first[2]):
                continue
            excerpt = f'\n# FILE {name} lines {start+1}-{start+len(text.splitlines())}\n'+text
            candidate = self.prefix+self.live()+self.suffix+excerpt
            if len(self.encode(candidate)) > 13000:
                continue
            self.suffix += excerpt
            self.retrieval.append(dict(path=name, start_line=start+1, score=score))
            if len(self.encode(candidate)) >= target_tokens:
                break
        count = len(self.encode(self.prefix+self.live()+self.suffix))
        if not 8000 <= count <= 14000:
            raise RuntimeError(f'Initial context outside 8K–14K: {count}')

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def file(self, name):
        file = (self.path/name).resolve()
        if not file.is_relative_to(self.path.resolve()) or '.git' in Path(name).parts:
            raise ValueError('Path must remain inside the working tree')
        return file

    def live(self):
        output = ''
        for name, (a,b) in self.windows.items():
            text = ''.join(self.file(name).read_text().splitlines(keepends=True)[a:b])
            output += f'\n# FILE {name} lines {a+1}-{b}\n'+text
        return output

    def prompt(self, history, mode):
        body = self.prefix+self.live()+self.suffix
        enc = self.tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)
        boundary = len(self.prefix+self.live())
        start = next((i for i,(a,b) in enumerate(enc['offset_mapping']) if a >= boundary), len(enc['input_ids']))
        offsets = [(a-boundary,b-boundary) for a,b in enc['offset_mapping'][start:]]
        spans = depgraph_1hop(self.suffix, offsets, sorted(self.changed), start) if mode == 'agentkv' and self.changed else []
        tail = '\nTOOL HISTORY\n'+history+'\nReturn your next command.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        ids = enc['input_ids']+self.encode(tail)
        if len(ids)+512 > 32768:
            raise RuntimeError('Episode exceeded model context')
        return ids, dict(suffix_start=start, suffix_length=len(offsets), repair_token_spans=spans)

    def execute(self, command, repo):
        start = time.perf_counter()
        result = dict(command=command, edited=False, finished=False)
        try:
            command = command.strip()
            if command.startswith('```') and command.endswith('```'):
                command = '\n'.join(command.splitlines()[1:-1]).strip()
            if command == 'FINISH':
                result['finished'] = True
                result['output'] = 'Submitted current git diff.'
            elif command.startswith('EDIT '):
                match = (re.fullmatch(r'EDIT ([^\n]+)\n<<<OLD\n(.*?)\n===\n(.*?)\n>>>NEW', command, re.S)
                         or re.fullmatch(r'EDIT ([^\n]+)\n<<<OLD\n(.*?)\n>>>NEW\n(.*?)\n>>>(?:END)?', command, re.S)
                         or re.fullmatch(r'EDIT ([^\n]+)\n<<<<<<<[^\n]*\n(.*?)\n=======\n(.*?)\n>>>>>>>[^\n]*', command, re.S))
                if not match:
                    raise ValueError('Invalid EDIT syntax')
                name, old, new = match.groups()
                file = self.file(name)
                text = file.read_text()
                if not old or text.count(old) != 1 or old == new:
                    raise ValueError('OLD must match exactly once and NEW must differ')
                updated = text.replace(old, new, 1)
                position = text[:text.index(old)].count('\n')
                file.write_text(updated)
                # Track changed scopes from actual source, never from a reference patch.
                try:
                    tree = ast.parse(updated)
                    scopes = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                              and n.lineno <= position+1 <= n.end_lineno]
                    self.changed.update(scopes)
                except SyntaxError:
                    pass
                self.changed.update(re.findall(r'\b(?:def|class)\s+(\w+)', old+'\n'+new))
                if name in self.windows:
                    a,b = self.windows[name]
                    self.windows[name] = (min(a,position), max(b+new.count('\n')-old.count('\n'), position+len(new.splitlines())+30))
                else:
                    self.windows[name] = (max(0,position-30), position+len(new.splitlines())+60)
                result.update(edited=True, path=name, output='EDIT applied to disk; live file buffer refreshed.')
            elif command.startswith('VIEW '):
                _, name, a, b = shlex.split(command)
                a,b = int(a),int(b)
                if not 1 <= a <= b or b-a > 500:
                    raise ValueError('VIEW range must contain 1–501 lines')
                text = self.file(name).read_text().splitlines()
                self.windows[name] = (a-1,b)
                result['output'] = '\n'.join(f'{i+1}: {text[i]}' for i in range(a-1,min(b,len(text))))
            elif command.startswith('SEARCH '):
                _, pattern, subdir = shlex.split(command)
                target = self.file(subdir)
                run = official.run(['rg','-n','--',pattern,str(target)], self.path, 10)
                result.update(run)
            elif command.startswith('TEST '):
                parts = shlex.split(command[5:])
                if not parts or any(x in (';', '&&', '|') for x in parts):
                    raise ValueError('Supply test paths or runner arguments, without a shell')
                if parts[0] in ('python', 'python3', str(official.PYTHON)):
                    parts.pop(0)
                if parts[:2] == ['-m','pytest']:
                    parts = parts[2:]
                elif parts and parts[0] in ('pytest','./tests/runtests.py','tests/runtests.py'):
                    parts = parts[1:]
                if repo == 'django/django':
                    parts = [p.removeprefix('tests/').removesuffix('.py').replace('/','.') if not p.startswith('-') else p for p in parts]
                    cmd = [official.PYTHON,'tests/runtests.py','--settings=test_sqlite','--parallel=1',*parts]
                else:
                    cmd = [official.PYTHON,'-m','pytest','-o','addopts=','--tb=short',*parts]
                result.update(official.run(cmd,self.path,30))
            else:
                raise ValueError('Unknown command; emit one of VIEW, SEARCH, EDIT, TEST, FINISH')
        except (ValueError, OSError) as exc:
            result['output'] = f'Tool error: {exc}'
        result['tool_ms'] = 1000*(time.perf_counter()-start)
        return result


def grade(row, patch):
    start = time.perf_counter()
    with official.worktree(row) as path:
        applied = official.apply(path, patch) if patch.strip() else dict(rc=0, output='No patch')
        hidden = official.apply(path, row['test_patch'])
        result = dict(patch_applied=bool(patch.strip()) and applied['rc']==0,
                      agent_apply=applied, hidden_apply=hidden, resolved=False)
        if applied['rc'] == 0 and hidden['rc'] == 0:
            f = row.get('fail_to_pass_targets') or official.resolve_targets(row,path,official.targets(row['FAIL_TO_PASS']))
            p = row.get('pass_to_pass_targets') or official.resolve_targets(row,path,official.targets(row['PASS_TO_PASS']))
            result['tests'] = official.test(row,path,list(dict.fromkeys(f+p)), timeout=90)
            if 'gold_counts' in row:
                out_t = result['tests']['output']
                ran_m = re.search(r"Ran (\d+) tests?", out_t)
                sk_m = re.search(r"skipped=(\d+)", out_t)
                xf_m = re.search(r"expected failures=(\d+)", out_t)
                gc = row['gold_counts']
                result['resolved'] = (
                    result['tests']['rc'] == 0
                    and (int(ran_m[1]) if ran_m else 0) >= gc['ran']
                    and (int(sk_m[1]) if sk_m else 0) <= gc['skipped']
                    and (int(xf_m[1]) if xf_m else 0) <= gc['xfailed']
                )
            else:
                result['resolved'] = official.all_passed(result['tests'])
        result['grading_ms'] = 1000*(time.perf_counter()-start)
        return result


def episode(row, args, tokenizer, port, out):
    start = time.perf_counter()
    with official.worktree(row) as path:
        workspace = Workspace(path,row['problem_statement'],tokenizer)
        write(out/(row['instance_id']+'_retrieval.json'), workspace.retrieval)
        key = row['instance_id']
        with http(port,'flush_cache',{}):
            pass
        ids, _ = workspace.prompt('',args.mode)
        prime = request(port,ids,key+'_prime',key,2)
        turns, history, preceding_edit = [], '', False
        previous_boundary = len(workspace.encode(workspace.prefix+workspace.live()))
        for index in range(1,args.max_turns+1):
            ids, metadata = workspace.prompt(history,args.mode)
            rid = key+f'_{index}'
            if args.mode != 'stock':
                rid = encode_metadata(rid,metadata)
            boundary = len(workspace.encode(workspace.prefix+workspace.live()))
            result = request(port,ids,rid,key,512)
            result.update(turn=index, after_edit=preceding_edit, boundary_shift=boundary-previous_boundary,
                          repair_token_spans=metadata['repair_token_spans'])
            previous_boundary = boundary
            result['tool'] = workspace.execute(result['generated'],row['repo'])
            preceding_edit = result['tool']['edited']
            turns.append(result)
            history += '\nCOMMAND\n'+result['generated']+'\nRESULT\n'+result['tool'].get('output','')[-10000:]+'\n'
            print(args.mode,key,index,result['generated'][:100].replace('\n',' | '),flush=True)
            if result['tool']['finished']:
                break
        # Include new files while excluding bytecode generated by external tools.
        official.checked(['git','add','-N','.'],path)
        patch = official.checked(['git','diff','--binary'],path)
        (out/(key+'.patch')).write_text(patch)
    grading = grade(row,patch)
    llm = prime['llm_ms']+sum(t['llm_ms'] for t in turns)
    tool = sum(t['tool']['tool_ms'] for t in turns)+grading['grading_ms']
    return dict(instance_id=key, repo=row['repo'], resolved=grading['resolved'],
        patch_applied=grading['patch_applied'], patch_lines=sum(x.startswith(('+','-')) and not x.startswith(('+++','---')) for x in patch.splitlines()),
        turns_used=len(turns), edit_turns=sum(t['tool']['edited'] for t in turns),
        prompt_tokens_per_turn=[t['prompt_tokens'] for t in turns], ttft_ms_per_turn=[t['ttft_ms'] for t in turns],
        turn0_ms=prime['llm_ms'], old_turn_ms=prime['llm_ms'], total_llm_ms=llm, total_tool_ms=tool,
        total_e2e_ms=1000*(time.perf_counter()-start), prime=prime, turns=turns, grading=grading)


def attach_events(rows, out, mode):
    events = [json.loads(s) for s in (out/'server.jsonl').read_text().splitlines()] if (out/'server.jsonl').exists() else []
    for row in rows:
        for turn in [row['prime']]+row['turns']:
            selected = [e for e in events if e.get('rid') == turn['rid']]
            if mode != 'stock' and not any(e['event'] == 'prefill' for e in selected):
                raise RuntimeError(f"Missing native prefill telemetry: {turn['rid']}")
            turn['shifts'] = [e['shift'] for e in selected if e['event'] == 'splice']
            turn['splices'] = len(turn['shifts'])
            turn['transports'] = sum(e['event']=='transport' for e in selected)
            turn['native_prefill_tokens'] = (turn['prompt_tokens'] if mode=='stock' else
                sum(e['tokens'] for e in selected if e['event']=='prefill'))
        row['shifts'] = [s for t in row['turns'] for s in t['shifts']]
        row['splices'] = sum(t['splices'] for t in row['turns'])
        row['native_prefill_tokens'] = [t['native_prefill_tokens'] for t in row['turns']]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subset',type=Path,default=official.ROOT/'subset_20.json')
    p.add_argument('--mode',choices=['stock','scr','agentkv'],required=True)
    p.add_argument('--model-path',default=os.environ.get("AGENTKV_QWEN35_9B_PATH", "models/Qwen3.5-9B"))
    p.add_argument('--model', '--model-kind',dest='model_kind',choices=['hybrid','dense'],default='hybrid')
    p.add_argument('--server-python',default=os.environ.get("AGENTKV_PYTHON", sys.executable))
    p.add_argument('--mem-fraction-static',type=float,default=.72)
    p.add_argument('--connect',action='store_true')
    p.add_argument('--gpus',default='0')
    p.add_argument('--port',type=int,default=31420)
    p.add_argument('--transport-mode',choices=['scalar','meanfield','block_wy'],default='scalar')
    p.add_argument('--side-device',choices=['pinned_cpu','gpu'],default='pinned_cpu')
    p.add_argument('--n-instances',type=int,default=20)
    p.add_argument('--max-turns',type=int,default=8)
    p.add_argument('--results-dir',type=Path,required=True)
    args = p.parse_args()
    if not 0 < args.mem_fraction_static < 1:
        p.error('--mem-fraction-static must be between zero and one')
    if not re.fullmatch(r'\d+(,\d+)?',args.gpus) or len(set(args.gpus.split(','))) != len(args.gpus.split(',')):
        p.error('--gpus must name one or two distinct GPUs')
    rows = json.loads(args.subset.read_text())
    if not 1 <= args.n_instances <= len(rows) or args.max_turns < 1:
        p.error('Invalid instance or turn count')
    # Interleave repositories to smoke-test both runners.
    rows = sorted(rows,key=lambda r:(next(i for i,x in enumerate([x for x in rows if x['repo']==r['repo']]) if x['instance_id']==r['instance_id']),r['repo']))[:args.n_instances]
    out = args.results_dir.resolve()/args.mode
    out.mkdir(parents=True,exist_ok=False)
    ctypes.CDLL(None).prctl(36,1,0,0,0)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    result = dict(schema_version=1,mode=args.mode,model=args.model_kind,model_path=args.model_path,transport_mode=args.transport_mode,
                  side_device=args.side_device,gpus=args.gpus,disable_radix_cache=True,max_turns=args.max_turns,
                  subset_sha256=hashlib.sha256(args.subset.read_bytes()).hexdigest(),instances=[])
    try:
        with server(args,out) as port:
            for row in rows:
                result['instances'].append(episode(row,args,tokenizer,port,out))
                attach_events(result['instances'],out,args.mode)
                write(out/'results.json',result)
    finally:
        if not args.connect:
            result['gpu_after_mib'] = gpu_memory(args.gpus)
        write(out/'results.json',result)


if __name__ == '__main__':
    main()
