# SPDX-License-Identifier: Apache-2.0
"""Token-coordinate plans; repair metadata uses suffix-relative intervals."""
from array import array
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

def infer_auto_session_edit(old, new, min_prefix=64, min_suffix=256):
    """Clean-room C-array-accelerated prompt-diff planner for standard OpenAI /v1/chat/completions turns."""
    n_old, n_new = len(old), len(new)
    lim = min(n_old, n_new)
    ob = array('I', old).tobytes() if (n_old and min(old) >= 0) else None
    nb = array('I', new).tobytes() if (ob is not None and n_new and min(new) >= 0) else None
    p = 0
    if ob is not None and nb is not None:
        while p + 256 <= lim and ob[p * 4 : (p + 256) * 4] == nb[p * 4 : (p + 256) * 4]:
            p += 256
    while p < lim and old[p] == new[p]:
        p += 1
    if p < min_prefix:
        return None
    eq_spans = []
    if n_old - p >= min_suffix and n_new - p >= min_suffix:
        if ob is None or nb is None or max(n_old - p, n_new - p) <= 1024:
            for tag, i1, i2, j1, j2 in SequenceMatcher(None, old[p:], new[p:], autojunk=False).get_opcodes():
                if tag == 'equal' and (j2 - j1) >= min_suffix:
                    a, b, x, y = p + i1, p + i2, p + j1, p + j2
                    if a > p or x > p:
                        eq_spans.append([a, b, x, y])
        else:
            win, step = 32, 64
            i = p
            cur_old, cur_new = p, p
            while i + win <= n_old:
                needle = ob[i * 4 : (i + win) * 4]
                pos_b = nb.find(needle, cur_new * 4)
                while pos_b != -1 and (pos_b & 3) != 0:
                    pos_b = nb.find(needle, pos_b + 1)
                if pos_b == -1:
                    i += step
                    continue
                j = pos_b >> 2
                a, x = i, j
                while a >= cur_old + 256 and x >= cur_new + 256 and ob[(a - 256) * 4 : a * 4] == nb[(x - 256) * 4 : x * 4]:
                    a -= 256
                    x -= 256
                while a > cur_old and x > cur_new and old[a - 1] == new[x - 1]:
                    a -= 1
                    x -= 1
                b, y = i + win, j + win
                while b + 256 <= n_old and y + 256 <= n_new and ob[b * 4 : (b + 256) * 4] == nb[y * 4 : (y + 256) * 4]:
                    b += 256
                    y += 256
                while b < n_old and y < n_new and old[b] == new[y]:
                    b += 1
                    y += 1
                if (y - x) >= min_suffix and (a > p or x > p):
                    eq_spans.append([a, b, x, y])
                    cur_old, cur_new = b, y
                    i = b
                else:
                    i += step
    if eq_spans:
        s_new_start = eq_spans[0][2]
        s_new_end = eq_spans[-1][3]
        old_stop = eq_spans[-1][1]
        return {
            'kind': 'middle_edit',
            'lcp': p,
            'allow_prefix_splice': True,
            'old_stop': old_stop,
            'suffix_start': s_new_start,
            'suffix_length': s_new_end - s_new_start,
            'equal_spans': eq_spans,
            'relocated_candidates': sum(y - x for _, _, x, y in eq_spans),
        }
    return {
        'kind': 'prefix_only',
        'lcp': p,
        'allow_prefix_splice': True,
        'old_stop': p,
        'suffix_start': p,
        'suffix_length': 0,
        'top_frac': 0.0,
        'equal_spans': [],
        'relocated_candidates': 0,
    }


def plan_edit(old, new, metadata, hybrid=False, config=None, message_boundaries=None, available_checkpoints=None):
    c = config or Config()
    old_stop = int(metadata.get('old_stop', len(old)))
    assert 0 <= old_stop <= len(old)
    old_eff = old[:old_stop]
    if available_checkpoints is not None:
        checkpoints = sorted(cp for cp in set(available_checkpoints) if cp <= len(old_eff))
    else:
        checkpoints = sorted(set(range(0, len(old_eff)+1, c.stride)) | {m for m in (message_boundaries or []) if m <= len(old_eff)})
    stop = metadata.get('suffix_start', 0) + metadata.get('suffix_length', len(new))
    assert 0 <= stop <= len(new)
    body = new[:stop]
    if 'equal_spans' in metadata and 'lcp' in metadata:
        raw_lcp = int(metadata['lcp'])
        assert 0 <= raw_lcp <= min(len(old_eff), len(body)), f'Invalid lcp {raw_lcp}'
        p = raw_lcp
        assert old_eff[:p] == body[:p], 'LCP prefix mismatch in equal_spans metadata'
        ops = [('equal', 0, p, 0, p)] if p else []
        prev_b, prev_y = p, p
        for span_item in metadata['equal_spans']:
            assert len(span_item) == 4, f'Malformed equal_span {span_item}'
            ar, br, xr, yr = (int(v) for v in span_item)
            assert prev_b <= ar < br <= len(old_eff), f'Invalid old equal_span [{ar}, {br})'
            assert prev_y <= xr < yr <= len(body), f'Invalid new equal_span [{xr}, {yr})'
            assert (br - ar) == (yr - xr), f'Length mismatch in equal_span {span_item}'
            assert old_eff[ar:br] == body[xr:yr], f'Token mismatch in equal_span [{ar}:{br}] vs [{xr}:{yr}]'
            ops.append(('equal', ar, br, xr, yr))
            prev_b, prev_y = br, yr
    else:
        p = 0
        while p < min(len(old_eff), len(body)) and old_eff[p] == body[p]: p += 1
        z = 0
        while z < min(len(old_eff), len(body)) - p and old_eff[-z-1] == body[-z-1]: z += 1
        # Only the changed middle requires the general multi-region matcher.
        a, b = len(old_eff)-z, len(body)-z
        ops = [('equal', 0, p, 0, p)] if p else []
        ops += [(tag, i+p, j+p, k+p, l+p) for tag, i, j, k, l in
                SequenceMatcher(None, old_eff[p:a], body[p:b], autojunk=False).get_opcodes()]
        if z: ops.append(('equal', a, len(old_eff), b, len(body)))
    offset = metadata.get('suffix_start', 0)
    repairs = [[offset+a, offset+b] for a, b in metadata.get('repair_token_spans', [])]
    prefix_keep = []
    if metadata.get('allow_prefix_splice') and c.pdrc_stride <= 0:
        tail_guard = max(1, c.tail_tokens)
        p_cap = min(p, max(0, len(new) - tail_guard))
        if offset > 0:
            p_cap = min(p_cap, offset - 1)
        if hybrid:
            ri = bisect_right(checkpoints, p_cap) - 1
            p_end = checkpoints[ri] if (ri >= 0 and 0 in checkpoints) else 0
        else:
            p_end = p_cap
        if p_end > c.gap_merge:
            prefix_keep.append(RelocateSpan(0, p_end, 0, p_end))
    if c.pdrc_stride > 0:
        # Single-Pass Streaming Online PDRC: partition surviving suffix into coarse segments
        # each led by a probe PrefillSpan followed by a candidate RelocateSpan.
        if hybrid and c.post_repair_horizon > 0:
            repairs.append([offset, min(stop, offset + c.post_repair_horizon)])
        tail_start = max(0, stop - c.tail_tokens)
        if new and tail_start < len(new):
            repairs.append([tail_start, len(new)])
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
        tail_start = max(0, stop - c.tail_tokens)
        if new and tail_start < len(new):
            repairs.append([tail_start, len(new)])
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
        keep = prefix_keep + sorted(sorted(keep, key=lambda s: s.new_end-s.new_start, reverse=True)[:c.max_splices], key=lambda s: s.new_start)
    spans, x, a = [], 0, 0
    for s in keep:
        if x < s.new_start: spans.append(PrefillSpan(a, s.old_start, x, s.new_start))
        spans.append(s)
        a, x = s.old_end, s.new_end
    if x < len(new): spans.append(PrefillSpan(a, len(old_eff), x, len(new)))
    return EditPlan(spans)
