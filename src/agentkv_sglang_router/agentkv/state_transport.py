# SPDX-License-Identifier: Apache-2.0
"""Per-request GDN summaries and operator state transport."""
from dataclasses import dataclass, field
import torch
from .store import snapshot

def block_wy(keys, beta, chunk_size=64):
    """Right-ordered product; keys are already normalized, [T, HK, K]."""
    assert keys.ndim == 3 and beta.ndim == 2
    t, hk, dk = keys.shape
    hv = beta.shape[1]
    assert t > 0 and beta.shape[0] == t and hv % hk == 0
    dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
    k = keys.to(dtype).repeat_interleave(hv // hk, dim=1)
    b = beta.to(dtype)
    pad = (-t) % chunk_size
    k = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, pad))
    b = torch.nn.functional.pad(b, (0, 0, 0, pad))
    k = k.reshape(-1, chunk_size, hv, dk).transpose(1, 2)
    b = b.reshape(-1, chunk_size, hv).transpose(1, 2)
    eye = torch.eye(dk, dtype=dtype, device=k.device)
    gram = k @ k.transpose(-1, -2)
    a = torch.eye(chunk_size, dtype=dtype, device=k.device) + torch.triu(gram * b.unsqueeze(-2), diagonal=1)
    x = torch.linalg.solve_triangular(a, k, upper=True, unitriangular=True)
    chunks = eye - (k * b.unsqueeze(-1)).transpose(-1, -2) @ x
    result = chunks[0]
    for chunk in chunks[1:]:
        result = result @ chunk
    return result


def block_wy_blocks(keys, beta, stride):
    """Batch independent stride blocks into the head dimension for one solve."""
    count = len(keys) // stride
    assert count > 0 and len(keys) == count * stride
    hk, dk = keys.shape[1:]
    hv = beta.shape[-1]
    k = keys.reshape(count, stride, hk, dk).transpose(0, 1).reshape(stride, count * hk, dk)
    b = beta.reshape(count, stride, hv).transpose(0, 1).reshape(stride, count * hv)
    return block_wy(k, b).reshape(count, hv, dk, dk)


def apply_blocks(delta, matrices):
    """Compose adjacent right-products in a balanced tree, preserving order."""
    assert matrices.ndim == 4 and len(matrices) > 0
    while len(matrices) > 1:
        pairs = len(matrices) // 2
        product = matrices[:2*pairs:2] @ matrices[1:2*pairs:2]
        matrices = torch.cat((product, matrices[-1:]), dim=0) if len(matrices) % 2 else product
    return delta @ matrices[0]


@dataclass
class LayerHistory:
    prefix: torch.Tensor
    checkpoints: dict = field(default_factory=dict)
    checkpoint_gates: dict = field(default_factory=dict)
    end: int = 0
    total: torch.Tensor = None
    copier: object = None
    beta_total: torch.Tensor = None
    beta_cumulative: torch.Tensor = None
    checkpoint_betas: dict = field(default_factory=dict)
    operators: dict = field(default_factory=dict)

    def capture(self, start, keys, beta, stride, extra_splits=()):
        # Partition [start, stop) across ALL candidate checkpoint boundaries:
        # absolute stride grid (when start % 64 == 0) or relative 64-aligned stride grid
        # (when start % 64 != 0), plus any explicit message boundaries inside (start, stop).
        stop = start + len(keys)
        if stop <= start:
            return
        if start % 64 == 0:
            pts = set(range((start // stride + 1) * stride, stop, stride))
        else:
            pts = set(range(start + stride, stop, stride))
        if extra_splits:
            pts.update(int(p) for p in extra_splits if start < int(p) < stop)
        cuts = sorted(pts) + [stop]
        intervals = list(zip([start] + cuts[:-1], cuts))
        idx = 0
        while idx < len(intervals):
            a0, b0 = intervals[idx]
            if b0 - a0 == stride:
                run = 1
                while idx + run < len(intervals):
                    aj, bj = intervals[idx + run]
                    if aj == a0 + run * stride and bj - aj == stride:
                        run += 1
                    else:
                        break
                size = run * stride
                matrices = block_wy_blocks(keys[a0 - start : a0 - start + size],
                                           beta[a0 - start : a0 - start + size], stride)
                stored = snapshot(matrices.bfloat16(), self.copier, clone=False)
                for k_i in range(run):
                    pos_k = a0 + k_i * stride
                    self.operators[pos_k] = (pos_k + stride, stored[k_i])
                idx += run
            else:
                matrix = block_wy(keys[a0 - start : b0 - start], beta[a0 - start : b0 - start])
                self.operators[a0] = (b0, snapshot(matrix.bfloat16(), self.copier, clone=False))
                idx += 1

    @classmethod
    def create(cls, tokens, heads, device, mode='scalar'):
        if mode in ('none', 'frozen'):
            return cls(None, total=None)
        return cls(torch.zeros((tokens // 32 + 1, heads), device=device),
                   total=torch.zeros(heads, device=device))

    def append(self, start, gates, beta=None):
        if self.total is None:
            self.end = start + len(gates)
            return None
        if start != self.end:
            self.end = start
        if beta is not None:
            prior = torch.zeros_like(self.total) if self.beta_total is None else self.beta_total
            self.beta_cumulative = beta.float().cumsum(0) + prior
            self.beta_total = self.beta_cumulative[-1].clone()
        cumulative = gates.float().cumsum(0) + self.total
        end = start + len(gates)
        first = (start // 32 + 1) * 32
        if first <= end and self.prefix is not None:
            self.prefix[first // 32:end // 32 + 1] = cumulative[first-start-1::32]
        self.total = cumulative[-1].clone()
        self.end = end
        return cumulative

    def checkpoint(self, position, state, conv, gate=None, pooled=True, beta=None):
        assert position >= 0
        if beta is not None or self.beta_total is not None:
            src_b = self.beta_total if beta is None else beta
            if src_b is not None:
                self.checkpoint_betas[position] = src_b.clone()
        src_g = self.total if gate is None else gate
        if src_g is not None:
            self.checkpoint_gates[position] = src_g.clone()
        converted = state.to(torch.bfloat16)
        self.checkpoints[position] = (
            snapshot(converted, self.copier, clone=pooled and converted is state),
            snapshot(conv, self.copier, clone=pooled))

    def migrate_cold_span(self, src_history, old_start: int, old_end: int, shift: int, mode: str = 'none',
                          entry_state=None, entry_conv=None):
        """Migrate cold-span GDN history (old_start, old_end] -> (new_start, new_end] across all transport modes.
        Preserves freshly computed entry checkpoint at new_start (left-open interval) while reconstructing
        cumulative gates, betas, Block-WY operator intervals, and transported interior/exit states in the new frame.
        """
        new_start = old_start + shift
        new_end = old_end + shift
        if new_start >= 0 and new_start not in self.checkpoints:
            if entry_state is not None and entry_conv is not None:
                self.checkpoint(new_start, entry_state, entry_conv)
            elif old_start in src_history.checkpoints:
                self.checkpoints[new_start] = src_history.checkpoints[old_start]
        if mode in ('scalar', 'meanfield', 'block_wy') and old_start in src_history.checkpoint_gates:
            src_g0 = src_history.checkpoint_gates[old_start]
            if new_start in self.checkpoint_gates:
                base_g = self.checkpoint_gates[new_start]
            elif self.total is not None:
                base_g = self.total.clone()
                self.checkpoint_gates[new_start] = base_g
            else:
                base_g = torch.zeros_like(src_g0)
                self.checkpoint_gates[new_start] = base_g
            for opos, gval in src_history.checkpoint_gates.items():
                if old_start < opos <= old_end:
                    npos = opos + shift
                    if npos >= 0:
                        self.checkpoint_gates[npos] = base_g + (gval - src_g0)
            if new_end in self.checkpoint_gates:
                self.total = self.checkpoint_gates[new_end].clone()
        if mode == 'meanfield' and old_start in src_history.checkpoint_betas:
            src_b0 = src_history.checkpoint_betas[old_start]
            if new_start in self.checkpoint_betas:
                base_b = self.checkpoint_betas[new_start]
            elif self.beta_total is not None:
                base_b = self.beta_total.clone()
                self.checkpoint_betas[new_start] = base_b
            else:
                base_b = torch.zeros_like(src_b0)
                self.checkpoint_betas[new_start] = base_b
            for opos, bval in src_history.checkpoint_betas.items():
                if old_start < opos <= old_end:
                    npos = opos + shift
                    if npos >= 0:
                        self.checkpoint_betas[npos] = base_b + (bval - src_b0)
            if new_end in self.checkpoint_betas:
                self.beta_total = self.checkpoint_betas[new_end].clone()
        if mode == 'block_wy':
            for opos, (oend, mat) in src_history.operators.items():
                if old_start <= opos and oend <= old_end:
                    npos, nend = opos + shift, oend + shift
                    if npos >= 0:
                        self.operators[npos] = (nend, mat)
        use_diff = mode in ('scalar', 'meanfield', 'block_wy') and old_start in src_history.checkpoints
        es, ec = entry_state, entry_conv
        if (use_diff or mode == 'frozen') and (es is None or ec is None) and new_start in self.checkpoints:
            es, ec = self.checkpoints[new_start]
        frozen_es_snap = (
            snapshot(es.to(torch.bfloat16), self.copier, clone=False)
            if (mode == 'frozen' and es is not None)
            else None
        )
        for opos in sorted(src_history.checkpoints):
            if old_start < opos <= old_end:
                npos = opos + shift
                if npos < 0:
                    continue
                if use_diff and es is not None and ec is not None:
                    st_i = es.to(dtype=torch.float32).clone()
                    cv_i = ec.clone()
                    transport(st_i, cv_i, src_history, old_start, opos, verify=False, mode=mode)
                    self.checkpoints[npos] = (
                        snapshot(st_i.to(torch.bfloat16), self.copier, clone=False),
                        snapshot(cv_i, self.copier, clone=False),
                    )
                elif frozen_es_snap is not None:
                    self.checkpoints[npos] = (frozen_es_snap, src_history.checkpoints[opos][1])
                else:
                    self.checkpoints[npos] = src_history.checkpoints[opos]
        self.end = max(self.end, max(0, new_end))


def transport(state, conv, history, start, end, verify=False, mode='scalar'):
    assert start < end and mode in ('none', 'frozen', 'scalar', 'meanfield', 'block_wy')
    if history.copier is not None:
        history.copier.synchronize()
    conv_e = history.checkpoints[end][1].to(device=conv.device, dtype=conv.dtype)
    if mode == 'frozen':
        conv.copy_(conv_e)
        return
    old_e = history.checkpoints[end][0].to(device=state.device, dtype=state.dtype)
    if mode == 'none':
        state.copy_(old_e)
        conv.copy_(conv_e)
        return
    old_s = history.checkpoints[start][0].to(device=state.device, dtype=state.dtype)
    log_decay = history.checkpoint_gates[end] - history.checkpoint_gates[start]
    if mode == 'meanfield':
        log_decay = log_decay - (history.checkpoint_betas[end] - history.checkpoint_betas[start]) / state.shape[-1]
    delta = state.float() - old_s.float()
    reference = state.double() - old_s.double() if verify else None
    if mode == 'block_wy':
        position = start
        blocks = []
        while position < end:
            next_pos, matrix = history.operators[position]
            assert position < next_pos <= end, (position, next_pos, end)
            blocks.append(matrix)
            position = next_pos
        # One transfer for the span, then logarithmic-depth GPU composition.
        if blocks[0].device.type == 'cpu' and state.device.type == 'cuda':
            packed = torch.empty((len(blocks), *blocks[0].shape), dtype=blocks[0].dtype,
                                 device='cpu', pin_memory=True)
            torch.stack(blocks, out=packed)
            matrices = packed.to(device=state.device, non_blocking=True).float()
        else:
            matrices = torch.stack(blocks).to(device=state.device, dtype=torch.float32)
        delta = apply_blocks(delta, matrices)
        if verify:
            for matrix in matrices:
                reference = reference @ matrix.double()
    state.copy_(old_e + log_decay.exp()[:, None, None] * delta)
    conv.copy_(conv_e)
    if verify:
        # Independently evaluate subtraction, exponential and products in fp64.
        logs = history.checkpoint_gates[end].double() - history.checkpoint_gates[start].double()
        if mode == 'meanfield':
            logs -= (history.checkpoint_betas[end].double() - history.checkpoint_betas[start].double()) / state.shape[-1]
        reference = old_e.double() + logs.exp()[:, None, None] * reference
        tolerance = 2e-5 if state.dtype == torch.float32 else 8e-3
        torch.testing.assert_close(state.double(), reference, rtol=tolerance, atol=tolerance / 10)
        torch.testing.assert_close(conv, conv_e, rtol=0, atol=0)


def install(store):
    """Pair native batch rows with request identities, never pool-slot history."""
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend, GDNKernelDispatcher
    native_forward = GDNAttnBackend.forward_extend
    native_extend = GDNKernelDispatcher.extend
    context = []

    def forward(self, layer, forward_batch, *args, **kwargs):
        raw = args[0] if args else kwargs.get("mixed_qkv")
        context.append((self, layer.layer_id, forward_batch, raw))
        try:
            return native_forward(self, layer, forward_batch, *args, **kwargs)
        finally:
            context.pop()

    def extend(self, q, k, v, g, beta, **kwargs):
        backend, layer_id, batch, raw = context[-1]
        metadata = backend.forward_metadata
        tensors = (metadata.mamba_cache_indices, kwargs['query_start_loc'], kwargs['cache_indices'])
        rows = getattr(metadata, '_agentkv_rows', None)
        if rows is None or any(a is not b for a, b in zip(rows[0], tensors)):
            # These indices are shared across layers. Copy once per native batch,
            # before launching its kernels, rather than synchronizing every layer.
            slots, offsets = tensors[0].tolist(), tensors[1].tolist()
            indices = slots if tensors[2] is tensors[0] else tensors[2].tolist()
            rows = metadata._agentkv_rows = (tensors, slots, offsets, indices)
        _, slots, offsets, indices = rows
        cache = backend.req_to_token_pool.mamba2_layer_cache(layer_id)
        histories = []
        session_boundaries = {}
        chunk_base = 0
        for i, slot in enumerate(slots):
            base = chunk_base
            length = offsets[i+1] - offsets[i]
            chunk_base += (length + 63) // 64
            req = store.by_slot[slot]
            session = getattr(req, '_agentkv_capture', None)
            if session is None:
                continue
            start = int(batch.extend_prefix_lens_cpu[i])
            if start >= len(session.tokens):
                continue
            session_boundaries[slot] = session.message_boundaries
            mode = store.config.transport_mode
            history = session.scalar.setdefault(layer_id, LayerHistory.create(len(session.tokens), g.shape[-1], g.device, mode=mode))
            history.copier = getattr(store, "copier", None)
            row_beta = None if mode in ('none', 'frozen', 'scalar') else beta.reshape(-1, beta.shape[-1])[offsets[i]:offsets[i+1]]
            if start == 0 and row_beta is not None and history.total is not None:
                history.beta_total = torch.zeros_like(history.total)
            if mode == 'block_wy':
                from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
                row_keys = k.reshape(-1, *k.shape[-2:])[offsets[i]:offsets[i+1]].contiguous()
                history.capture(start, l2norm_fwd(row_keys), row_beta, store.config.stride,
                                extra_splits=session_boundaries[slot])
            if start == 0:
                history.checkpoint(0, torch.zeros_like(cache.temporal[slot]), torch.zeros_like(cache.conv[0][slot]))
            cumulative = history.append(start, g.reshape(-1, g.shape[-1])[offsets[i]:offsets[i+1]], row_beta)
            histories.append((i, slot, history, start, start + length, base, cumulative))
        result = native_extend(self, q, k, v, g, beta, **kwargs)
        # The backend may scatter temporary states after this call. Capture those
        # returned by the dispatcher; convolution state already lives in its pool.
        h = result[2]
        for i, slot, history, start, end, base, cumulative in histories:
            if h is not None:
                assert raw is not None and h.shape[0] == 1
                conv_w = cache.conv[0].shape[-1]
                first_pos = (start // store.config.stride + 1) * store.config.stride if start % 64 == 0 else start + store.config.stride
                for pos in range(first_pos, end, store.config.stride):
                    rel = pos - start
                    if rel % 64 or rel < conv_w:
                        continue
                    state = h[0, base + rel // 64]
                    conv = raw[offsets[i] + rel - conv_w:offsets[i] + rel].transpose(0, 1)
                    assert state.shape == cache.temporal[slot].shape
                    assert conv.shape == cache.conv[0][slot].shape
                    history.checkpoint(pos, state, conv, None if cumulative is None else cumulative[rel - 1], pooled=False,
                                       beta=None if store.config.transport_mode in ('none', 'frozen', 'scalar') else history.beta_cumulative[rel - 1])
            if end % store.config.stride == 0 or (end - start) % store.config.stride == 0 or end in session_boundaries[slot] or end == len(store.by_slot[slot]._agentkv_capture.tokens):
                state = kwargs['ssm_states'][indices[i]]
                history.checkpoint(end, state, cache.conv[0][slot])
        return result

    GDNAttnBackend.forward_extend = forward
    GDNKernelDispatcher.extend = extend
