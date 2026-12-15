# SPDX-License-Identifier: Apache-2.0
from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
import torch

class AsyncCopier:
    """One copy stream per device; callers retain destinations until synchronize."""
    def __init__(self):
        self.streams = {}
        self.pending = False

    def copy(self, dest, src):
        if src.device.type != 'cuda' or dest.device.type != 'cpu':
            dest.copy_(src)
            return
        assert dest.is_pinned()
        stream = self.streams.get(src.device)
        if stream is None:
            stream = self.streams[src.device] = torch.cuda.Stream(device=src.device)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(src.device))
        stream.wait_event(ready)
        with torch.cuda.stream(stream):
            dest.copy_(src, non_blocking=True)
            src.record_stream(stream)
        self.pending = True

    def synchronize(self):
        if self.pending:
            for stream in self.streams.values():
                stream.synchronize()
            self.pending = False


def snapshot(x, copier=None, clone=True):
    result = torch.empty_like(x, device='cpu', pin_memory=x.device.type == 'cuda')
    if copier is None:
        result.copy_(x)
    else:
        # Pool views can be overwritten on compute before DMA finishes.
        copier.copy(result, x.clone() if clone else x)
    return result

@dataclass
class Session:
    tokens: list
    kv: dict = field(default_factory=dict)
    scalar: dict = field(default_factory=dict)
    complete: bool = False
    message_boundaries: list = field(default_factory=list)
    active_readers: int = 0
    retired: bool = False
    is_auto: bool = False
    auto_salt: str = ''
    generation: int = 0

    def acquire_reader(self):
        assert self.complete, 'Cannot acquire reader lease on incomplete Session'
        self.active_readers += 1
        return self

    def release_reader(self):
        assert self.active_readers > 0, 'Session reader lease underflow'
        self.active_readers -= 1
        if self.active_readers == 0 and self.retired:
            self.kv.clear()
            self.scalar.clear()

    def retire(self):
        self.retired = True
        if self.complete and self.active_readers == 0:
            self.kv.clear()
            self.scalar.clear()


class SessionStore:
    def __init__(self, config):
        self.config = config
        self.copier = AsyncCopier()
        self.sessions = OrderedDict()
        self.by_rid, self.by_slot, self.pending = {}, {}, {}

    def get(self, key):
        entry = self.sessions.get(key)
        if entry is not None: self.sessions.move_to_end(key)
        return entry

    def has_capacity(self):
        return (
            len(self.sessions) < self.config.side_sessions
            or any(s.complete and s.active_readers == 0 for s in self.sessions.values())
        )

    def put(self, key, session):
        assert len(session.tokens) <= self.config.side_tokens
        prev = self.sessions.get(key)
        if prev is not None and prev is not session:
            session.generation = max(session.generation, prev.generation + 1)
            prev.retire()
        self.sessions[key] = session
        self.sessions.move_to_end(key)
        while len(self.sessions) > self.config.side_sessions:
            evicted = next(
                (k for k, s in self.sessions.items() if k != key and s.complete and s.active_readers == 0),
                None,
            )
            if evicted is None:
                break
            old_s = self.sessions.pop(evicted)
            old_s.retire()

    def bind(self, reqs):
        self.by_rid = {r.rid: r for r in reqs}
        self.by_slot = {int(r.mamba_pool_idx): r for r in reqs if r.mamba_pool_idx is not None}
        assert len(self.by_slot) == sum(r.mamba_pool_idx is not None for r in reqs)

    def clear(self):
        self.copier.synchronize()
        self.sessions.clear()
        self.by_rid.clear()
        self.by_slot.clear()
        self.pending.clear()

    def bytes(self, dev_type='cpu'):
        seen = set()
        def size(x):
            if isinstance(x, torch.Tensor):
                if x.device.type != dev_type or x.numel() == 0:
                    return 0
                ptr = (x.untyped_storage().data_ptr(), x.untyped_storage().nbytes())
                if ptr in seen:
                    return 0
                seen.add(ptr)
                return ptr[1]
            if is_dataclass(x): return sum(size(getattr(x, f.name)) for f in fields(x))
            if isinstance(x, dict): return sum(map(size, x.values()))
            if isinstance(x, (tuple, list)): return sum(map(size, x))
            return 0
        return sum(size(s.kv)+size(s.scalar) for s in self.sessions.values())


def allocate_kv(source, tokens, device):
    return torch.empty((tokens, *source.shape[1:]), dtype=source.dtype,
                       device=source.device if device == 'gpu' else 'cpu',
                       pin_memory=(device == 'pinned_cpu' and source.device.type == 'cuda'))
