# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Config:
    enabled: int = 0
    max_splices: int = 4
    gap_merge: int = 256
    stride: int = 256
    side_sessions: int = 10
    side_tokens: int = 34000
    side_device: str = 'pinned_cpu'
    ckpt_device: str = 'pinned_cpu'
    tail_tokens: int = 16
    transport_mode: str = 'none'
    scalar_verify: int = 0
    trace: int = 1
    message_token_id: int = -1
    post_repair_horizon: int = 0
    pdrc_stride: int = 0
    pdrc_probe: int = 16
    pdrc_thresh: float = 0.08
    pdrc_wiener: int = 1
    pdrc_selfnorm: float = 0.0
    pdrc_max_frac: float = 0.25
    router_ckpt: str = ''
    router_top_frac: float = 0.15
    auto_session: int = 0
    auto_min_prefix: int = 64

    def __post_init__(self):
        assert self.transport_mode in ('none', 'frozen', 'scalar', 'meanfield', 'block_wy')
        assert self.tail_tokens >= 0
        assert self.stride in (64, 256, 512, 1024)
        assert self.side_device in ('gpu', 'pinned_cpu')
        assert self.post_repair_horizon >= 0
        assert self.auto_session in (0, 1)
        assert self.auto_min_prefix >= 16

    @classmethod
    def from_env(cls):
        return cls(**{k: type(v.default)(os.getenv('AGENTKV_' + k.upper(), v.default))
                      for k, v in cls.__dataclass_fields__.items()})
