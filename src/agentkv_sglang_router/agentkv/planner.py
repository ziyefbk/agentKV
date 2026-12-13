# SPDX-License-Identifier: Apache-2.0
"""Token-coordinate plans; repair metadata uses suffix-relative intervals."""
from dataclasses import dataclass
from difflib import SequenceMatcher
import base64
import json
from bisect import bisect_left, bisect_right
from .config import Config

MARKER = '~agentkv~'

def encode_metadata(rid, metadata):
    return rid + MARKER + base64.urlsafe_b64encode(json.dumps(metadata, separators=(',', ':')).encode()).decode().rstrip('=')

def decode_metadata(rid):
    if MARKER not in rid:
        return {}
    value = rid.split(MARKER, 1)[1]
    return json.loads(base64.urlsafe_b64decode(value + '=' * (-len(value) % 4)))

def merge_intervals(spans, gap=0):
    result = []
    for a, b in sorted(spans):
        assert 0 <= a < b
        if result and a <= result[-1][1] + gap:
            result[-1][1] = max(b, result[-1][1])
        else:
            result.append([a, b])
    return result

@dataclass(frozen=True)
class PrefillSpan:
    old_start: int
    old_end: int
    new_start: int
    new_end: int
    @property
    def shift(self): return self.new_start - self.old_start

@dataclass(frozen=True)
class RelocateSpan(PrefillSpan):
    pass

@dataclass(frozen=True)
class EditPlan:
    spans: list[PrefillSpan]
    @property
    def relocations(self): return [s for s in self.spans if isinstance(s, RelocateSpan)]

def plan_edit(old, new, metadata, hybrid=False, config=None, message_boundaries=None, available_checkpoints=None):
    c = config or Config()
    if available_checkpoints is not None:
        checkpoints = sorted(set(available_checkpoints))
    else:
        checkpoints = sorted(set(range(0, len(old)+1, c.stride)) | set(message_boundaries or []))
    stop = metadata.get('suffix_start', 0) + metadata.get('suffix_length', len(new))
    assert 0 <= stop <= len(new)
    body = new[:stop]
    p = 0
    while p < min(len(old), len(body)) and old[p] == body[p]: p += 1
    z = 0
    while z < min(len(old), len(body)) - p and old[-z-1] == body[-z-1]: z += 1
    # Only the changed middle requires the general multi-region matcher.
    a, b = len(old)-z, len(body)-z
    ops = [('equal', 0, p, 0, p)] if p else []
    ops += [(tag, i+p, j+p, k+p, l+p) for tag, i, j, k, l in
            SequenceMatcher(None, old[p:a], body[p:b], autojunk=False).get_opcodes()]
    if z: ops.append(('equal', a, len(old), b, len(body)))
    offset = metadata.get('suffix_start', 0)
    repairs = [[offset+a, offset+b] for a, b in metadata.get('repair_token_spans', [])]
    if c.pdrc_stride > 0:
        # Single-Pass Streaming Online PDRC: partition surviving suffix into coarse segments
        # each led by a probe PrefillSpan followed by a candidate RelocateSpan.
        if hybrid and c.post_repair_horizon > 0:
            repairs.append([offset, min(stop, offset + c.post_repair_horizon)])
        repairs += [[max(0, stop - c.tail_tokens), len(new)]] if new else []
        repairs = merge_intervals(repairs, 0)
        keep = []
        seg_stride = c.pdrc_stride
        probe_len = c.pdrc_probe
        for tag, a, b, x, y in ops:
            if tag != 'equal':
                continue
            if y <= offset:
                continue
            if x < offset:
                a += offset - x
                x = offset
            if x == 0:
                continue
            pieces = [(x, y)]
            for left, right in repairs:
                pieces = [(u, v) for s, e in pieces for u, v in
                          ((s, min(e, left)), (max(s, right), e)) if u < v]
            for s, e in pieces:
                u0, v0 = a + s - x, a + e - x
                cur = u0
                while cur + probe_len + 64 <= v0:
                    seg_end = min(v0, cur + seg_stride)
                    cand_u = cur + probe_len
                    cand_v = seg_end
                    if hybrid:
                        li = bisect_left(checkpoints, cand_u)
                        ri = bisect_right(checkpoints, cand_v) - 1
                        if li >= len(checkpoints) or ri < li:
                            cur = seg_end
                            continue
                        cand_u, cand_v = checkpoints[li], checkpoints[ri]
                    if cand_v - cand_u >= 64:
                        keep.append(RelocateSpan(cand_u, cand_v, x + cand_u - a, x + cand_v - a))
                    cur = seg_end
    else:
        if hybrid and c.post_repair_horizon > 0 and repairs:
            repairs[0][1] = min(stop, repairs[0][1] + c.post_repair_horizon)
        assert all(offset <= a < b <= stop for a, b in repairs)
        repairs += [[max(0, stop-c.tail_tokens), len(new)]] if new else []
        repairs = merge_intervals(repairs, c.gap_merge)
        keep = []
        for tag, a, b, x, y in ops:
            if tag != 'equal': continue
            if y <= offset: continue
            if x < offset:
                a += offset - x
                x = offset
            if x == 0:
                continue
            pieces = [(x, y)]
            for left, right in repairs:
                pieces = [(u, v) for s, e in pieces for u, v in
                          ((s, min(e, left)), (max(s, right), e)) if u < v]
            for s, e in pieces:
                u, v = a+s-x, a+e-x
                if hybrid:
                    left, right = bisect_left(checkpoints, u), bisect_right(checkpoints, v)-1
                    if left >= len(checkpoints) or right < left: continue
                    u, v = checkpoints[left], checkpoints[right]
                if u < v: keep.append(RelocateSpan(u, v, x+u-a, x+v-a))
        # Small reusable islands are recomputed; bounded smallest-gap coalescing.
        keep = [s for s in keep if s.new_end-s.new_start > c.gap_merge]
        keep = sorted(sorted(keep, key=lambda s: s.new_end-s.new_start, reverse=True)[:c.max_splices], key=lambda s: s.new_start)
    spans, x, a = [], 0, 0
    for s in keep:
        if x < s.new_start: spans.append(PrefillSpan(a, s.old_start, x, s.new_start))
        spans.append(s)
        a, x = s.old_end, s.new_end
    if x < len(new): spans.append(PrefillSpan(a, len(old), x, len(new)))
    return EditPlan(spans)
