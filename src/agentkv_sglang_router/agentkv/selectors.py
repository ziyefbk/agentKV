# SPDX-License-Identifier: Apache-2.0
"""CPU-only one-hop selectors; outputs are suffix-relative token intervals."""
from .config import Config
from .planner import merge_intervals
import re
from collections import defaultdict


def blocks_for_ranges(offsets, ranges, suffix_start=0):
    scores = defaultdict(float)
    for a, b, weight in ranges:
        for i, (left, right) in enumerate(offsets):
            if right > a and left < b:
                scores[(suffix_start+i)//32] += weight
    return scores


def select(offsets, ranges, suffix_start=0, budget=.10, stride=None):
    stride = stride or Config.from_env().stride
    scores = blocks_for_ranges(offsets, ranges, suffix_start)
    segments = defaultdict(float)
    for block, utility in scores.items():
        segments[block*32//stride] += utility
    candidates = []
    for segment, utility in segments.items():
        a = max(0, segment*stride-suffix_start)
        b = min(len(offsets), (segment+1)*stride-suffix_start)
        candidates.append((utility/(b-a), utility, a, b))
    chosen, cost = [], 0
    top = max((u for _, u, _, _ in candidates), default=0)
    for _, utility, a, b in sorted(candidates, reverse=True):
        if utility < .15*top: continue
        if cost+b-a > len(offsets)*budget: continue
        chosen.append([a,b]); cost += b-a
    return merge_intervals(chosen)


def select_code(offsets, primary, secondary, suffix_start=0):
    stride = Config.from_env().stride
    hits = []
    for a, b, weight in primary + secondary:
        tokens = [i for i, (left, right) in enumerate(offsets) if right > a and left < b]
        if tokens: hits.append((tokens[0], tokens[-1]+1, weight))
    spans = merge_intervals([[a,b] for a,b,_ in hits], 256)
    candidates = []
    for a,b in spans:
        utility = sum((min(b,y)-max(a,x))*w for x,y,w in hits if x < b and y > a)
        mandatory = any(w == 1 and x < b and y > a for x,y,w in hits)
        left = max(0, (suffix_start+a)//stride*stride-suffix_start)
        right = min(len(offsets), (suffix_start+b+stride-1)//stride*stride-suffix_start)
        candidates.append((utility/(right-left), utility, mandatory, left, right))
    cost = sum(b-a for _,_,_,a,b in candidates)
    top = max((u for _,u,_,_,_ in candidates), default=0)
    return merge_intervals([[a,b] for _,u,mandatory,a,b in sorted(candidates, reverse=True)
                            if mandatory or cost <= .12*len(offsets) or u >= .15*top])


def depgraph_1hop(text, offsets, changed_symbols, suffix_start=0):
    import tree_sitter
    import tree_sitter_python
    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_python.language()))
    # Remove display line numbers while retaining a map to original characters.
    clean, mapping = [], []
    for match in re.finditer(r'.*(?:\n|$)', text):
        line = match.group()
        prefix = re.match(r'\s*\d+\t', line)
        skip = prefix.end() if prefix else 0
        for j, char in enumerate(line[skip:], skip):
            clean.append(char)
            mapping.extend([match.start()+j]*len(char.encode()))
    source = ''.join(clean).encode()
    root = parser.parse(source).root_node
    definitions, calls = defaultdict(list), defaultdict(set)
    stack = [(root, None)]
    while stack:
        node, owner = stack.pop()
        if node.type == 'function_definition':
            name = node.child_by_field_name('name')
            owner = source[name.start_byte:name.end_byte].decode()
            definitions[owner].append((mapping[node.start_byte], mapping[node.end_byte-1]+1))
        # Passing a function value (for example to signature) is a dependency.
        if node.type == 'identifier' and owner:
            calls[owner].add(source[node.start_byte:node.end_byte].decode())
        if node.type == 'call' and owner:
            function = node.child_by_field_name('function')
            name = source[function.start_byte:function.end_byte].decode().split('.')[-1]
            calls[owner].add(name)
        stack.extend((child, owner) for child in node.children)
    seeds = set(changed_symbols)
    neighbors = {name for name, deps in calls.items() if deps & seeds}
    ranges = [(a, b, 1) for name, scopes in definitions.items() if name in seeds | neighbors for a,b in scopes]
    secondary = []
    for name in seeds | neighbors:
        secondary.extend((m.start(), m.end(), .25) for m in re.finditer(r'\b'+re.escape(name)+r'\b', text))
    return select_code(offsets, ranges, secondary, suffix_start)


def entity_1hop(text, offsets, old, new, suffix_start=0):
    def entities(value):
        return set(re.findall(r'[A-Z][a-z]+(?: [A-Z][a-z]+)+|[A-Z]{2,}-\d+|\d{4}-\d{2}-\d{2}|[\w-]+(?=\s*->)', value))
    seeds = entities(old) | entities(new)
    ranges = []
    neighbors = set()
    for m in re.finditer(r'[^\n]+', text):
        if any(seed in m.group() for seed in seeds):
            ranges.append((m.start(), m.end(), 8))
            neighbors |= entities(m.group())
    for entity in neighbors | seeds:
        ranges.extend((m.start(), m.end(), 4) for m in re.finditer(re.escape(entity), text))
    return select(offsets, ranges, suffix_start)
