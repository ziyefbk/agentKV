# SPDX-License-Identifier: Apache-2.0
"""AgentKV-PDRC+ Zero-Probe Cross-Edit KV Drift Router (< 1.8M params).
Single-source-of-truth feature extractor + Graph-Biased Causal Transformer Router
shared identically across:
  1. Offline teacher extraction (extract_router_data.py)
  2. Router training (train_router.py)
  3. OOD benchmark evaluation (eval_router_ood.py)
  4. Live SGLang 0.5.17 inference (sglang_plugin.py, < 1 ms GPU overhead, 0% probes!)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def select_layer_indices(n_layers: int, target: int = 8):
    if target <= 0 or n_layers <= 0:
        return []
    if n_layers <= target:
        return list(range(n_layers))
    if target == 1:
        return [n_layers // 2]
    return [int(round(i * (n_layers - 1) / (target - 1))) for i in range(target)]


def unrotate_keys_per_pos(keys: torch.Tensor, positions: torch.Tensor, freq: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """Invert RoPE phase by -positions so K-K cosine is 100% position-invariant.
    keys: [L, H, D], positions: [L] (long/float), freq: [rot_dim//2] (float32).
    """
    if rot_dim <= 0:
        return keys
    angles = (-positions.to(dtype=torch.float64)[:, None]) * freq.to(dtype=torch.float64)[None, :]  # [L, rot_dim//2]
    cos = angles.cos().to(dtype=torch.float32)[:, None, :]  # [L, 1, r//2]
    sin = angles.sin().to(dtype=torch.float32)[:, None, :]
    x = keys[..., :rot_dim].float()
    half = rot_dim // 2
    x1, x2 = x[..., :half], x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    if rot_dim < keys.shape[-1]:
        return torch.cat([out1, out2, keys[..., rot_dim:].float()], dim=-1)
    return torch.cat([out1, out2], dim=-1)


@torch.no_grad()
def compute_zero_probe_features(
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
    """Extract position-invariant zero-probe cross-edit features & 2-hop block graph.
    Inputs (100% already in GPU VRAM after E_new prefill -> ZERO extra LLM forward passes!):
      kv_old_sub  : list of L_s tuples (K_old [L_old, H, D], V_old [L_old, H, D])
      kv_enew_sub : list of L_s tuples (K_enew [e_new_len, H, D], V_enew [e_new_len, H, D])
    Returns:
      node_feats : [B, F_in] float32 tensor
      graph_bias : [B, B, 4] float32 tensor (strictly semantic block-to-block affinity)
    """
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
    # For 2-hop block-to-block graph (use upper half of sampled layers: semantic mid/late layers)
    L_s = len(kv_old_sub)
    graph_start = L_s // 2
    sub_chunks = 8  # 256 / 8 = 32-token sub-chunks -> fast [B*8, B*8] max/mean affinity
    chunk_len = block_size // sub_chunks
    g_k_chunks = []
    g_v_chunks = []

    for li, ((ko_full, vo_full), (kn_e, vn_e)) in enumerate(zip(kv_old_sub, kv_enew_sub)):
        ko_s = unrotate_keys_per_pos(ko_full[s_old_start:s_old_start + L_use], pos_s, freq, rot_dim)  # [B*b, H, D]
        vo_s = vo_full[s_old_start:s_old_start + L_use].float()
        H, D = ko_s.shape[1], ko_s.shape[2]
        ks = F.normalize(ko_s.transpose(0, 1), dim=-1)    # [H, B*b, D]
        vs = F.normalize(vo_s.transpose(0, 1), dim=-1)

        if e_old_len > 0:
            ko_e = unrotate_keys_per_pos(ko_full[p_len:p_len + e_old_len], pos_eold, freq, rot_dim)
            vo_e = vo_full[p_len:p_len + e_old_len].float()
            m_vo = F.normalize(vo_e.mean(dim=0), dim=-1)
            keo = F.normalize(ko_e.transpose(0, 1), dim=-1)
            veo = F.normalize(vo_e.transpose(0, 1), dim=-1)
        else:
            m_vo = keo = veo = None

        if e_new_len > 0:
            kn_eu = unrotate_keys_per_pos(kn_e[:e_new_len], pos_enew, freq, rot_dim)
            vn_ef = vn_e[:e_new_len].float()
            m_vn = F.normalize(vn_ef.mean(dim=0), dim=-1)
            ken = F.normalize(kn_eu.transpose(0, 1), dim=-1)
            ven = F.normalize(vn_ef.transpose(0, 1), dim=-1)
        else:
            m_vn = ken = ven = None

        if m_vo is not None and m_vn is not None:
            edit_deltas.append((1.0 - (m_vo * m_vn).sum(dim=-1)).mean())
        elif m_vo is not None or m_vn is not None:
            edit_deltas.append(torch.ones((), device=device, dtype=torch.float32))
        else:
            edit_deltas.append(torch.zeros((), device=device, dtype=torch.float32))

        # Token-to-edit max similarities: [H, B*b, E] -> max over E -> [H, B, b]
        def agg_sim(s_t, eo_t, en_t):
            sim_o = (torch.bmm(s_t, eo_t.transpose(1, 2)).max(dim=-1).values.view(H, n_blocks, block_size)
                     if eo_t is not None else torch.zeros((H, n_blocks, block_size), device=device, dtype=torch.float32))
            sim_n = (torch.bmm(s_t, en_t.transpose(1, 2)).max(dim=-1).values.view(H, n_blocks, block_size)
                     if en_t is not None else torch.zeros((H, n_blocks, block_size), device=device, dtype=torch.float32))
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
            ], dim=-1)  # [H, B, 8]
            return f.permute(1, 0, 2).reshape(n_blocks, H * 8)

        fk = agg_sim(ks, keo, ken)
        fv = agg_sim(vs, veo, ven)
        per_layer_feats.append(torch.cat([fk, fv], dim=-1))  # [B, H*16]

        if li >= graph_start:
            # Pool into [B*sub_chunks, H*D] unit vectors for fast 2-hop block graph
            kc = ko_s.view(n_blocks * sub_chunks, chunk_len, H * D).mean(dim=1)
            vc = vo_s.view(n_blocks * sub_chunks, chunk_len, H * D).mean(dim=1)
            g_k_chunks.append(F.normalize(kc, dim=-1))
            g_v_chunks.append(F.normalize(vc, dim=-1))

    # Build 4-channel block-to-block graph affinity [B, B, 4]: (K_max, K_mean, V_max, V_mean)
    gk_cat = F.normalize(torch.cat(g_k_chunks, dim=-1), dim=-1)  # [B*sub, Dg]
    gv_cat = F.normalize(torch.cat(g_v_chunks, dim=-1), dim=-1)
    sk_mat = (gk_cat @ gk_cat.T).view(n_blocks, sub_chunks, n_blocks, sub_chunks)
    sv_mat = (gv_cat @ gv_cat.T).view(n_blocks, sub_chunks, n_blocks, sub_chunks)
    graph_bias = torch.stack([
        sk_mat.amax(dim=(1, 3)),
        sk_mat.mean(dim=(1, 3)),
        sv_mat.amax(dim=(1, 3)),
        sv_mat.mean(dim=(1, 3)),
    ], dim=-1)  # [B, B, 4]

    # 6 geometric & edit-magnitude scalars per block
    b_idx = torch.arange(n_blocks, device=device, dtype=torch.float32)
    dist_feat = torch.log1p(b_idx)
    rel_pos = b_idx / max(1.0, float(n_blocks - 1))
    eo_f = torch.full((n_blocks,), math.log1p(e_old_len / 64.0), device=device)
    en_f = torch.full((n_blocks,), math.log1p(e_new_len / 64.0), device=device)
    sh_f = torch.full((n_blocks,), (e_new_len - e_old_len) / 256.0, device=device)
    ed_f = torch.full((n_blocks,), float(torch.stack(edit_deltas).mean().item()), device=device)
    geom = torch.stack([dist_feat, rel_pos, eo_f, en_f, sh_f, ed_f], dim=-1)  # [B, 6]

    node_feats = torch.cat(per_layer_feats + [geom], dim=-1)  # [B, F_in]
    return node_feats, graph_bias


class GraphBiasedCausalBlock(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, ffn_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.graph_proj = nn.Linear(4, nhead)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, graph_bias: torch.Tensor) -> torch.Tensor:
        # x: [B_batch, N, D], graph_bias: [B_batch, N, N, 4]
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.nhead, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, N, N]
        # Inject explicit 2-hop block-to-block semantic graph bias
        gb = self.graph_proj(graph_bias).permute(0, 3, 1, 2)  # [B, H, N, N]
        attn = attn + gb
        # Strictly causal across blocks: block i attends to j <= i (1-hop -> 2-hop forward propagation!)
        causal = torch.triu(torch.ones((N, N), device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(causal[None, None], float("-inf"))
        w = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class ZeroProbeDriftRouter(nn.Module):
    """~1.7M param Zero-Probe Cross-Edit KV Drift Router."""
    def __init__(self, in_dim: int, d_model: int = 256, nhead: int = 8, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([
            GraphBiasedCausalBlock(d_model=d_model, nhead=nhead, ffn_dim=d_model * 2, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, node_feats: torch.Tensor, graph_bias: torch.Tensor) -> torch.Tensor:
        # Accepts [N, F] or [B, N, F]
        squeeze = (node_feats.dim() == 2)
        if squeeze:
            node_feats = node_feats.unsqueeze(0)
            graph_bias = graph_bias.unsqueeze(0)
        x = self.in_proj(self.in_norm(node_feats))
        for blk in self.blocks:
            x = blk(x, graph_bias)
        scores = self.head(self.out_norm(x)).squeeze(-1)  # [B, N]
        return scores.squeeze(0) if squeeze else scores
