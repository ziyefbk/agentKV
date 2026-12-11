# SPDX-License-Identifier: Apache-2.0
"""Strict single-variable ablation helpers for AgentKV-ZPA (0-Probe, Training-Free)."""
import math
import random
import zlib
import torch
import torch.nn.functional as F
from router_model import unrotate_keys_per_pos


def compute_zero_probe_features_ab(
    kv_old_sub,
    kv_enew_sub,
    p_len: int,
    e_old_len: int,
    e_new_len: int,
    s_len: int,
    block_size: int,
    freq: torch.Tensor,
    rot_dim: int,
    unrope: bool = True,
):
    """Identical to router_model.compute_zero_probe_features, with an explicit unrope toggle."""
    n_blocks = s_len // block_size
    device = kv_old_sub[0][0].device
    if n_blocks == 0:
        return None, None
    s_old_start = p_len + e_old_len
    L_use = n_blocks * block_size

    pos_eold = torch.arange(p_len, p_len + e_old_len, device=device)
    pos_enew = torch.arange(p_len, p_len + e_new_len, device=device)
    pos_s = torch.arange(s_old_start, s_old_start + L_use, device=device)

    per_layer_feats = []
    edit_deltas = []
    L_s = len(kv_old_sub)
    graph_start = L_s // 2
    sub_chunks = 8
    chunk_len = block_size // sub_chunks
    g_k_chunks = []
    g_v_chunks = []

    for li, ((ko_full, vo_full), (kn_e, vn_e)) in enumerate(zip(kv_old_sub, kv_enew_sub)):
        if unrope:
            ko_e = unrotate_keys_per_pos(ko_full[p_len:p_len + e_old_len], pos_eold, freq, rot_dim)
            kn_eu = unrotate_keys_per_pos(kn_e[:e_new_len], pos_enew, freq, rot_dim)
            ko_s = unrotate_keys_per_pos(ko_full[s_old_start:s_old_start + L_use], pos_s, freq, rot_dim)
        else:
            ko_e = ko_full[p_len:p_len + e_old_len].float()
            kn_eu = kn_e[:e_new_len].float()
            ko_s = ko_full[s_old_start:s_old_start + L_use].float()

        vo_e = vo_full[p_len:p_len + e_old_len].float()
        vn_ef = vn_e[:e_new_len].float()
        vo_s = vo_full[s_old_start:s_old_start + L_use].float()

        H, D = ko_s.shape[1], ko_s.shape[2]

        m_vo = F.normalize(vo_e.mean(dim=0), dim=-1)
        m_vn = F.normalize(vn_ef.mean(dim=0), dim=-1)
        edit_deltas.append((1.0 - (m_vo * m_vn).sum(dim=-1)).mean())

        keo = F.normalize(ko_e.transpose(0, 1), dim=-1)
        ken = F.normalize(kn_eu.transpose(0, 1), dim=-1)
        ks = F.normalize(ko_s.transpose(0, 1), dim=-1)

        veo = F.normalize(vo_e.transpose(0, 1), dim=-1)
        ven = F.normalize(vn_ef.transpose(0, 1), dim=-1)
        vs = F.normalize(vo_s.transpose(0, 1), dim=-1)

        def agg_sim(s_t, eo_t, en_t):
            sim_o = torch.bmm(s_t, eo_t.transpose(1, 2)).max(dim=-1).values.view(H, n_blocks, block_size)
            sim_n = torch.bmm(s_t, en_t.transpose(1, 2)).max(dim=-1).values.view(H, n_blocks, block_size)
            diff = (sim_n - sim_o).abs()
            k_top = min(4, block_size)
            f = torch.stack([
                sim_o.max(dim=-1).values,
                sim_o.topk(k_top, dim=-1).values.mean(dim=-1),
                sim_o.mean(dim=-1),
                sim_n.max(dim=-1).values,
                sim_n.topk(k_top, dim=-1).values.mean(dim=-1),
                sim_n.mean(dim=-1),
                diff.max(dim=-1).values,
                diff.topk(k_top, dim=-1).values.mean(dim=-1),
            ], dim=-1)
            return f.permute(1, 0, 2).reshape(n_blocks, H * 8)

        fk = agg_sim(ks, keo, ken)
        fv = agg_sim(vs, veo, ven)
        per_layer_feats.append(torch.cat([fk, fv], dim=-1))

        if li >= graph_start:
            kc = ko_s.view(n_blocks * sub_chunks, chunk_len, H * D).mean(dim=1)
            vc = vo_s.view(n_blocks * sub_chunks, chunk_len, H * D).mean(dim=1)
            g_k_chunks.append(F.normalize(kc, dim=-1))
            g_v_chunks.append(F.normalize(vc, dim=-1))

    gk_cat = F.normalize(torch.cat(g_k_chunks, dim=-1), dim=-1)
    gv_cat = F.normalize(torch.cat(g_v_chunks, dim=-1), dim=-1)
    sk_mat = (gk_cat @ gk_cat.T).view(n_blocks, sub_chunks, n_blocks, sub_chunks)
    sv_mat = (gv_cat @ gv_cat.T).view(n_blocks, sub_chunks, n_blocks, sub_chunks)
    graph_bias = torch.stack([
        sk_mat.amax(dim=(1, 3)),
        sk_mat.mean(dim=(1, 3)),
        sv_mat.amax(dim=(1, 3)),
        sv_mat.mean(dim=(1, 3)),
    ], dim=-1)

    b_idx = torch.arange(n_blocks, device=device, dtype=torch.float32)
    geom = torch.stack([
        torch.log1p(b_idx),
        b_idx / max(1.0, float(n_blocks - 1)),
        torch.full((n_blocks,), math.log1p(e_old_len / 64.0), device=device),
        torch.full((n_blocks,), math.log1p(e_new_len / 64.0), device=device),
        torch.full((n_blocks,), (e_new_len - e_old_len) / 256.0, device=device),
        torch.full((n_blocks,), float(torch.stack(edit_deltas).mean().item()), device=device),
    ], dim=-1)
    return torch.cat(per_layer_feats + [geom], dim=-1), graph_bias


def zpa_ablation_scores(
    node_feats: torch.Tensor,
    graph_bias: torch.Tensor,
    mode: str,
    n_layers: int = 8,
    rid: str = "",
) -> torch.Tensor:
    B = node_feats.shape[0]
    if mode == "random_15":
        rng = random.Random(zlib.crc32(str(rid).encode("utf-8")) & 0xFFFFFFFF)
        vals = [rng.random() for _ in range(B)]
        return torch.tensor(vals, device=node_feats.device, dtype=torch.float32)

    aff_raw = node_feats[:, :-6]
    assert aff_raw.shape[1] % (n_layers * 16) == 0, f"Unexpected aff_raw shape {aff_raw.shape}"
    H = aff_raw.shape[1] // (n_layers * 16)
    # [B, L_s, 2 (K=0, V=1), H, 8]
    aff5 = aff_raw.view(B, n_layers, 2, H, 8)

    hop_beta = 0.35
    if mode in ("full", "no_unrope"):
        aff = aff_raw
        g = 0.5 * (graph_bias[:, :, 0] + graph_bias[:, :, 2])
    elif mode == "k_only":
        aff = aff5[:, :, 0, :, :].reshape(B, -1)
        g = graph_bias[:, :, 0]
    elif mode == "v_only":
        aff = aff5[:, :, 1, :, :].reshape(B, -1)
        g = graph_bias[:, :, 2]
    elif mode == "no_graph":
        aff = aff_raw
        g = 0.5 * (graph_bias[:, :, 0] + graph_bias[:, :, 2])
        hop_beta = 0.0
    elif mode == "mean_only":
        # Replace needle-preserving [max, top4, mean, diff] with block-mean-only stats
        mo = aff5[:, :, :, :, 2]
        mn = aff5[:, :, :, :, 5]
        md = (mn - mo).abs()
        aff = torch.stack([mo, mn, md], dim=-1).reshape(B, -1)
        g = 0.5 * (graph_bias[:, :, 1] + graph_bias[:, :, 3])
    elif mode in ("kv80_b0", "kv80_b15"):
        ak = aff5[:, :, 0, :, :].reshape(B, -1)
        av = aff5[:, :, 1, :, :].reshape(B, -1)
        zk = (ak - ak.mean(dim=0, keepdim=True)) / (ak.std(dim=0, keepdim=True) + 1e-5)
        zv = (av - av.mean(dim=0, keepdim=True)) / (av.std(dim=0, keepdim=True) + 1e-5)
        sk = zk.mean(dim=-1)
        sk = (sk - sk.mean()) / (sk.std() + 1e-5)
        sv = zv.mean(dim=-1)
        sv = (sv - sv.mean()) / (sv.std() + 1e-5)
        s0 = 0.80 * sk + 0.20 * sv
        s0 = (s0 - s0.mean()) / (s0.std() + 1e-5)
        if mode == "kv80_b0" or s0.numel() < 2:
            return s0
        g = 0.80 * graph_bias[:, :, 0] + 0.20 * graph_bias[:, :, 2]
        strict_causal = torch.tril(torch.ones((B, B), device=g.device, dtype=torch.bool), diagonal=-1)
        g_mask = g.masked_fill(~strict_causal, -1e4)
        g_w = F.softmax(g_mask * 8.0, dim=-1) * strict_causal.float()
        return s0 + 0.15 * (g_w @ F.relu(s0))
    else:
        raise ValueError(f"Unknown ZPA ablation mode: {mode}")

    z = (aff - aff.mean(dim=0, keepdim=True)) / (aff.std(dim=0, keepdim=True) + 1e-5)
    s0 = z.mean(dim=-1)
    s0 = (s0 - s0.mean()) / (s0.std() + 1e-5)
    if hop_beta <= 0.0 or s0.numel() < 2:
        return s0
    strict_causal = torch.tril(torch.ones((B, B), device=g.device, dtype=torch.bool), diagonal=-1)
    g_mask = g.masked_fill(~strict_causal, -1e4)
    g_w = F.softmax(g_mask * 8.0, dim=-1) * strict_causal.float()
    prop = g_w @ F.relu(s0)
    return s0 + hop_beta * prop


def compute_zpa_k_fast(
    kv_old_sub,
    kv_enew_sub,
    p_len: int,
    e_old_len: int,
    e_new_len: int,
    s_len: int,
    block_size: int,
    freq: torch.Tensor,
    rot_dim: int,
):
    """Pure AgentKV-ZPA-K: UnRoPE K-only token-max cross-edit affinity (0 V reads, 0 graph, 0 hyperparams)."""
    n_blocks = s_len // block_size
    device = kv_old_sub[0][0].device
    if n_blocks == 0:
        return None
    s_old_start = p_len + e_old_len
    L_use = n_blocks * block_size

    pos_eold = torch.arange(p_len, p_len + e_old_len, device=device)
    pos_enew = torch.arange(p_len, p_len + e_new_len, device=device)
    pos_s = torch.arange(s_old_start, s_old_start + L_use, device=device)

    per_layer_k = []
    for (ko_full, _), (kn_e, _) in zip(kv_old_sub, kv_enew_sub):
        ko_e = unrotate_keys_per_pos(ko_full[p_len:p_len + e_old_len], pos_eold, freq, rot_dim)
        kn_eu = unrotate_keys_per_pos(kn_e[:e_new_len], pos_enew, freq, rot_dim)
        ko_s = unrotate_keys_per_pos(ko_full[s_old_start:s_old_start + L_use], pos_s, freq, rot_dim)
        H = ko_s.shape[1]
        keo = F.normalize(ko_e.transpose(0, 1), dim=-1)
        ken = F.normalize(kn_eu.transpose(0, 1), dim=-1)
        ks = F.normalize(ko_s.transpose(0, 1), dim=-1)
        sim_o = torch.bmm(ks, keo.transpose(1, 2)).max(dim=-1).values.view(H, n_blocks, block_size)
        sim_n = torch.bmm(ks, ken.transpose(1, 2)).max(dim=-1).values.view(H, n_blocks, block_size)
        diff = (sim_n - sim_o).abs()
        k_top = min(4, block_size)
        f = torch.stack([
            sim_o.max(dim=-1).values,
            sim_o.topk(k_top, dim=-1).values.mean(dim=-1),
            sim_o.mean(dim=-1),
            sim_n.max(dim=-1).values,
            sim_n.topk(k_top, dim=-1).values.mean(dim=-1),
            sim_n.mean(dim=-1),
            diff.max(dim=-1).values,
            diff.topk(k_top, dim=-1).values.mean(dim=-1),
        ], dim=-1)
        per_layer_k.append(f.permute(1, 0, 2).reshape(n_blocks, H * 8))

    aff = torch.cat(per_layer_k, dim=-1)  # [B, L_s * H * 8]
    z = (aff - aff.mean(dim=0, keepdim=True)) / (aff.std(dim=0, keepdim=True) + 1e-5)
    s0 = z.mean(dim=-1)
    return (s0 - s0.mean()) / (s0.std() + 1e-5)


def _unrope_batched(x: torch.Tensor, pos: torch.Tensor, freq: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """Vectorized split-half RoPE unrotation for x: [L_s, T, H, D], pos: [T], freq: [rot_dim//2]."""
    xf = x.float()
    if rot_dim <= 0:
        return xf
    half = rot_dim // 2
    # angles: [1, T, 1, half]
    ang = (-pos.float()[:, None] * freq.float()[None, :])[None, :, None, :]
    c, s = ang.cos(), ang.sin()
    x1, x2 = xf[..., :half], xf[..., half:rot_dim]
    ur1 = x1 * c - x2 * s
    ur2 = x2 * c + x1 * s
    if rot_dim == xf.shape[-1]:
        return torch.cat([ur1, ur2], dim=-1)
    return torch.cat([ur1, ur2, xf[..., rot_dim:]], dim=-1)


def compute_zpa_k_batched(
    k_old_list,
    k_enew_list,
    p_len: int,
    e_old_len: int,
    e_new_len: int,
    s_len: int,
    block_size: int,
    freq: torch.Tensor,
    rot_dim: int,
    return_stats: bool = False,
):
    """Single-BMM fused 8-layer AgentKV-ZPA-K scorer (<5 ms on GPU, zero Python layer loop)."""
    n_blocks = s_len // block_size
    if n_blocks == 0:
        return None
    device = k_enew_list[0].device
    s_old_start = p_len + e_old_len
    L_use = n_blocks * block_size

    # Slice only the needed [E_old + S] window per layer before stacking/moving to GPU
    ko_e_stack = torch.stack([ko[p_len:p_len + e_old_len].to(device, non_blocking=True) for ko in k_old_list], dim=0)
    ko_s_stack = torch.stack([ko[s_old_start:s_old_start + L_use].to(device, non_blocking=True) for ko in k_old_list], dim=0)
    kn_e_stack = torch.stack([kn[:e_new_len] for kn in k_enew_list], dim=0)

    L_s, _, H, D = ko_s_stack.shape
    LH = L_s * H

    pos_eold = torch.arange(p_len, p_len + e_old_len, device=device)
    pos_enew = torch.arange(p_len, p_len + e_new_len, device=device)
    pos_s = torch.arange(s_old_start, s_old_start + L_use, device=device)

    ko_eu = _unrope_batched(ko_e_stack, pos_eold, freq, rot_dim)  # [L_s, Eo, H, D]
    kn_eu = _unrope_batched(kn_e_stack, pos_enew, freq, rot_dim)  # [L_s, En, H, D]
    ko_su = _unrope_batched(ko_s_stack, pos_s, freq, rot_dim)     # [L_s, L_use, H, D]

    # Reshape to [L_s * H, T, D] and L2-normalize
    keo = F.normalize(ko_eu.permute(0, 2, 1, 3).reshape(LH, e_old_len, D), dim=-1)
    ken = F.normalize(kn_eu.permute(0, 2, 1, 3).reshape(LH, e_new_len, D), dim=-1)
    ks = F.normalize(ko_su.permute(0, 2, 1, 3).reshape(LH, L_use, D), dim=-1)

    def _tiled_max_sim(q_s, k_e, chunk_e=256):
        out_m = None
        ne = k_e.shape[1]
        for c in range(0, ne, chunk_e):
            cur = torch.bmm(q_s, k_e[:, c:c + chunk_e].transpose(1, 2)).max(dim=-1).values
            out_m = cur if out_m is None else torch.maximum(out_m, cur)
        return out_m
    sim_o = _tiled_max_sim(ks, keo).view(LH, n_blocks, block_size)
    sim_n = _tiled_max_sim(ks, ken).view(LH, n_blocks, block_size)
    diff = (sim_n - sim_o).abs()
    k_top = min(4, block_size)
    f = torch.stack([
        sim_o.max(dim=-1).values,
        sim_o.topk(k_top, dim=-1).values.mean(dim=-1),
        sim_o.mean(dim=-1),
        sim_n.max(dim=-1).values,
        sim_n.topk(k_top, dim=-1).values.mean(dim=-1),
        sim_n.mean(dim=-1),
        diff.max(dim=-1).values,
        diff.topk(k_top, dim=-1).values.mean(dim=-1),
    ], dim=-1)  # [LH, B, 8]
    aff = f.permute(1, 0, 2).reshape(n_blocks, LH * 8)
    z = (aff - aff.mean(dim=0, keepdim=True)) / (aff.std(dim=0, keepdim=True) + 1e-5)
    s0 = z.mean(dim=-1)
    out = (s0 - s0.mean()) / (s0.std() + 1e-5)
    if return_stats:
        msim = float(torch.maximum(sim_o.max(), sim_n.max()).item())
        mdiff = float(diff.max().item())
        return out, msim, mdiff
    return out
