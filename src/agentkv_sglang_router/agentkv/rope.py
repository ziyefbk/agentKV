# SPDX-License-Identifier: Apache-2.0
"""Analytical split-half RoPE delta; returned keys own their storage."""
import torch

def rerotate_keys(keys, shift, inv_freq, rotary_dim):
    assert rotary_dim % 2 == 0 and rotary_dim <= keys.shape[-1]
    assert inv_freq.numel() == rotary_dim // 2
    result = keys.clone()
    if shift == 0:
        return result
    phase = inv_freq.to(device=keys.device, dtype=torch.float64) * float(shift)
    cos, sin = phase.cos().to(torch.float32), phase.sin().to(torch.float32)
    half = rotary_dim // 2
    left = keys[..., :half].float()
    right = keys[..., half:rotary_dim].float()
    result[..., :half] = (left*cos - right*sin).to(keys.dtype)
    result[..., half:rotary_dim] = (right*cos + left*sin).to(keys.dtype)
    return result
