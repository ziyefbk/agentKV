# SPDX-License-Identifier: Apache-2.0
"""SGLang 0.5.17 request hooks for privately owned KV relocation."""
import functools
import json
import os
import statistics
import time
import torch
from .config import Config
from .planner import decode_metadata, infer_auto_session_edit, plan_edit
from .rope import rerotate_keys
from .store import Session, SessionStore, allocate_kv
from .state_transport import install as install_states, transport



def _build_model_inv_freq(model, dim, theta, device):
    """Exact RoPE inv_freq supporting standard RoPE, Partial-RoPE, and Llama-3 piecewise scaling."""
    rscale = getattr(model, 'rope_scaling', None) or getattr(model, 'rope_parameters', None) or {}
    rtype = rscale.get('rope_type') or rscale.get('type')
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / float(dim)))
    if rtype == 'llama3':
        import math as _math
        factor = float(rscale.get('factor', 8.0))
        low_f = float(rscale.get('low_freq_factor', 1.0))
        high_f = float(rscale.get('high_freq_factor', 4.0))
        old_ctx = float(rscale.get('original_max_position_embeddings', 8192))
        low_wlen = old_ctx / low_f
        high_wlen = old_ctx / high_f
        wlen = 2.0 * _math.pi / inv_freq
        inv_scaled = torch.where(wlen > low_wlen, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wlen - low_f) / max(1e-6, (high_f - low_f))
        mid_inv = (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
        is_med = (~(wlen < high_wlen)) & (~(wlen > low_wlen))
        inv_freq = torch.where(is_med, mid_inv, inv_scaled)
    return inv_freq


def emit(runtime, event, **values):
    # Installation runs during import, before the worker's TP rank is known.
    rank = runtime.get('tp_rank')
    log_all = os.getenv('AGENTKV_LOG_ALL_RANKS') == '1'
    if rank != 0 and not (log_all and rank is not None):
        return
    path = os.getenv('AGENTKV_METRICS_PATH')
    if path:
        if log_all and rank != 0:
            base, ext = os.path.splitext(path)
            path = f"{base}.rank{rank}{ext}"
        with open(path, 'a') as output:
            output.write(json.dumps(dict(event=event, tp_rank=int(rank), **values)) + '\n')


def install():
    from sglang.version import __version__
    assert __version__ == '0.5.17', __version__
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
    from sglang.srt.mem_cache.allocation import alloc_token_slots
    config = Config.from_env()
    if not config.enabled:
        return
    store = SessionStore(config)
    runtime = {}
    tracked_reqs = {}

    emit = functools.partial(globals()['emit'], runtime)

    def _acquire_source(req, source):
        _release_source(req)
        source.acquire_reader()
        req._agentkv_source = source
        req._agentkv_source_held = True
        req._agentkv_source_gen = source.generation
        tracked_reqs[id(req)] = req

    def _release_source(req):
        if getattr(req, '_agentkv_source_held', False) and getattr(req, '_agentkv_source', None) is not None:
            src = req._agentkv_source
            req._agentkv_source_held = False
            src.release_reader()

    def _rollback_staged_splice(scheduler, req):
        staged = getattr(req, '_agentkv_staged', None)
        if staged is not None:
            span, loc, prev_prefix = staged
            req._agentkv_staged = None
            if getattr(req, '_agentkv_pending', None) is span:
                req._agentkv_pending = None
            req._agentkv_done.discard(span.new_start)
            req.prefix_indices = prev_prefix
            alloc = getattr(scheduler, 'token_to_kv_pool_allocator', None) if scheduler is not None else None
            if alloc is not None and hasattr(alloc, 'free'):
                alloc.free(loc)

    def _sweep_tracked(scheduler, admitted_reqs=None):
        for req_id, req in list(tracked_reqs.items()):
            if admitted_reqs is not None and getattr(req, '_agentkv_staged', None) is not None and req not in admitted_reqs:
                _rollback_staged_splice(scheduler, req)
            fin_fn = getattr(req, 'finished', None)
            is_fin = bool(fin_fn()) if callable(fin_fn) else bool(fin_fn)
            if is_fin:
                _rollback_staged_splice(scheduler, req)
                _release_source(req)
                req._agentkv_source = None
                tracked_reqs.pop(req_id, None)
            elif not getattr(req, '_agentkv_source_held', False) and getattr(req, '_agentkv_staged', None) is None:
                tracked_reqs.pop(req_id, None)

    def _next_auto_key():
        while True:
            idx = runtime.get('auto_seq', 0)
            runtime['auto_seq'] = idx + 1
            cand = f'auto_{idx}'
            existing = store.sessions.get(cand)
            if existing is None or existing.is_auto:
                return cand

    def bind_scheduler(scheduler):
        runtime['scheduler'] = scheduler
        runtime['tp_rank'] = getattr(scheduler, 'tp_rank', 0)
        if hasattr(scheduler, 'ps'):
            runtime['tp_rank'] = scheduler.ps.tp_rank

    def initialize(native, scheduler, *args, **kwargs):
        result = native(scheduler, *args, **kwargs)
        bind_scheduler(scheduler)
        emit('installed', version=__version__, stride=config.stride,
             transport_mode=config.transport_mode, side_device=config.side_device,
             auto_session=config.auto_session)
        return result

    def wrap(cls, name, hook):
        native = getattr(cls, name)
        @functools.wraps(native)
        def method(self, *args, **kwargs):
            return hook(native, self, *args, **kwargs)
        setattr(cls, name, method)

    def enqueue(native, scheduler, req, *args, **kwargs):
        bind_scheduler(scheduler)
        model = scheduler.model_config.hf_config
        model = getattr(model, 'text_config', model)
        runtime['hybrid'] = hasattr(model, 'linear_num_value_heads')
        runtime['layers'] = [i for i in range(model.num_hidden_layers)
                             if not runtime['hybrid'] or (i+1) % model.full_attention_interval == 0]
        params = getattr(model, 'rope_parameters', None) or getattr(model, 'rope_scaling', None) or {}
        hdim = getattr(model, 'head_dim', None) or (model.hidden_size // model.num_attention_heads)
        prf = params.get('partial_rotary_factor', getattr(model, 'partial_rotary_factor', 1))
        runtime['dim'] = int(hdim * prf)
        runtime['theta'] = params.get('rope_theta', getattr(model, 'rope_theta', 10000))
        runtime['hf_model'] = model
        metadata = decode_metadata(req.rid)
        req._agentkv_meta = metadata
        req._agentkv_capture = None
        req._agentkv_source = None
        req._agentkv_source_held = False
        req._agentkv_source_gen = -1
        req._agentkv_pending = None
        req._agentkv_staged = None
        req._agentkv_done = set()
        req._agentkv_wiener = {}
        if req.extra_key is not None:
            if metadata:
                source = store.get(req.extra_key)
                assert source is not None and source.complete, req.rid
                _acquire_source(req, source)
                avail_ckpts = (
                    set.intersection(*(set(h.checkpoints) for h in source.scalar.values()))
                    if source.scalar
                    else (set() if runtime['hybrid'] else None)
                )
                req._agentkv_avail_ckpts = avail_ckpts
                req._agentkv_plan = plan_edit(source.tokens, list(req.origin_input_ids), metadata, runtime['hybrid'], config, source.message_boundaries, avail_ckpts)
                _tfrac = float(metadata.get('top_frac', config.router_top_frac))
                if config.router_ckpt and _tfrac > 0.0 and not metadata.get('repair_token_spans') and metadata.get('suffix_length', 0) > 0:
                    req._agentkv_need_route = True
                    req._agentkv_s_new_start = int(metadata['suffix_start'])
                else:
                    req._agentkv_need_route = False
                if metadata.get('save_as'):
                    save_len = int(metadata.get('save_len', len(req.origin_input_ids)))
                    cap_sess = Session(list(req.origin_input_ids[:save_len]), is_auto=False)
                    if config.message_token_id >= 0:
                        cap_sess.message_boundaries = [i for i, t in enumerate(cap_sess.tokens) if t == config.message_token_id]
                    req._agentkv_capture = cap_sess
                    req._agentkv_save_as = str(metadata['save_as'])
            else:
                session = Session(list(req.origin_input_ids), is_auto=False)
                if config.message_token_id >= 0:
                    session.message_boundaries = [i for i,t in enumerate(session.tokens) if t == config.message_token_id]
                store.put(req.extra_key, session)
                req._agentkv_capture = session
        elif not metadata and config.auto_session:
            salt = str(getattr(req, 'cache_salt', '') or '')
            new_ids = list(req.origin_input_ids)
            if (salt != 'agentkv:off'
                    and not str(req.rid).startswith('HEALTH_CHECK')
                    and config.auto_min_prefix <= len(new_ids) <= config.side_tokens):
                best_score = None
                top_cands = []
                for skey, sess in reversed(list(store.sessions.items())):
                    if not sess.is_auto or not sess.complete or sess.retired or sess.auto_salt != salt:
                        continue
                    lim = min(len(sess.tokens), len(new_ids))
                    p = 0
                    while p < lim and sess.tokens[p] == new_ids[p]:
                        p += 1
                    if p < config.auto_min_prefix:
                        continue
                    cmeta = infer_auto_session_edit(
                        sess.tokens, new_ids,
                        min_prefix=config.auto_min_prefix,
                        min_suffix=max(256, config.gap_merge),
                    )
                    if cmeta is None:
                        continue
                    score = (int(cmeta['lcp']) + int(cmeta['relocated_candidates']), int(cmeta['lcp']))
                    gap = abs(len(sess.tokens) - len(new_ids))
                    if best_score is None or score > best_score:
                        best_score = score
                        top_cands = [(skey, sess, cmeta, gap)]
                    elif score == best_score:
                        top_cands.append((skey, sess, cmeta, gap))
                is_ambiguous = (
                    len(top_cands) > 1
                    and any(c_sess.tokens != top_cands[0][1].tokens for _, c_sess, _, _ in top_cands[1:])
                )
                if top_cands and not is_ambiguous:
                    top_cands.sort(key=lambda item: item[3])
                    best_key, best_sess, auto_meta, _ = top_cands[0]
                    store.get(best_key)
                else:
                    best_key, best_sess, auto_meta = None, None, None
                if auto_meta is not None:
                    same_conv = (auto_meta['kind'] == 'middle_edit'
                                 or auto_meta['lcp'] >= int(0.6 * len(best_sess.tokens)))
                    target_key = best_key if same_conv else _next_auto_key()
                    auto_meta['save_as'] = target_key
                    auto_meta['save_len'] = len(new_ids)
                    req._agentkv_meta = auto_meta
                    _acquire_source(req, best_sess)
                    avail_ckpts = (
                        set.intersection(*(set(h.checkpoints) for h in best_sess.scalar.values()))
                        if best_sess.scalar
                        else (set() if runtime['hybrid'] else None)
                    )
                    req._agentkv_avail_ckpts = avail_ckpts
                    req._agentkv_plan = plan_edit(best_sess.tokens, new_ids, auto_meta, runtime['hybrid'], config, best_sess.message_boundaries, avail_ckpts)
                    _tfrac = float(auto_meta.get('top_frac', config.router_top_frac))
                    if config.router_ckpt and _tfrac > 0.0 and not auto_meta.get('repair_token_spans') and auto_meta.get('suffix_length', 0) > 0:
                        req._agentkv_need_route = True
                        req._agentkv_s_new_start = int(auto_meta['suffix_start'])
                    else:
                        req._agentkv_need_route = False
                    if target_key in store.sessions or store.has_capacity():
                        cap_sess = Session(new_ids, is_auto=True, auto_salt=salt)
                        if config.message_token_id >= 0:
                            cap_sess.message_boundaries = [i for i, t in enumerate(cap_sess.tokens) if t == config.message_token_id]
                        req._agentkv_capture = cap_sess
                        req._agentkv_save_as = target_key
                    emit('auto_session', rid=req.rid, kind=auto_meta['kind'], source_session=best_key,
                         save_session=req._agentkv_save_as, lcp=int(auto_meta['lcp']),
                         suffix_length=int(auto_meta['suffix_length']),
                         relocated_candidates=int(auto_meta['relocated_candidates']),
                         prompt_tokens=len(new_ids))
                elif not is_ambiguous:
                    if store.has_capacity():
                        target_key = _next_auto_key()
                        cap_sess = Session(new_ids, is_auto=True, auto_salt=salt)
                        if config.message_token_id >= 0:
                            cap_sess.message_boundaries = [i for i, t in enumerate(cap_sess.tokens) if t == config.message_token_id]
                        req._agentkv_capture = cap_sess
                        req._agentkv_save_as = target_key
                    else:
                        target_key = None
                    emit('auto_session', rid=req.rid, kind='first', source_session=None,
                         save_session=target_key, lcp=0, suffix_length=0,
                         relocated_candidates=0, prompt_tokens=len(new_ids))
                else:
                    emit('auto_session', rid=req.rid, kind='ambiguous_fallback', source_session=None,
                         save_session=None, lcp=0, suffix_length=0,
                         relocated_candidates=0, prompt_tokens=len(new_ids))
        return native(scheduler, req, *args, **kwargs)

    def _route_request(req, pool, loc_slice_fn):
        req._agentkv_need_route = False
        source = req._agentkv_source
        s_new_start = req._agentkv_s_new_start
        if 'router' not in runtime:
            import sys as _sys
            from pathlib import Path as _Path
            _rdir = os.getenv('AGENTKV_ROUTER_DIR') or str(_Path(__file__).resolve().parents[2] / 'pdrc_plus')
            if _rdir not in _sys.path:
                _sys.path.insert(0, _rdir)
            from router_model import ZeroProbeDriftRouter, compute_zero_probe_features, select_layer_indices
            from router_v2 import ScaleFreeDriftRouterV2, zpa_zero_shot_scores
            if config.router_ckpt == 'ZPA':
                runtime['router'] = lambda nf, gb: zpa_zero_shot_scores(nf, gb, hop_beta=0.35)
                runtime['router_meta'] = dict(block_size=256, sel_idx=select_layer_indices(len(runtime['layers']), 8))
                runtime['router_feat_fn'] = compute_zero_probe_features
            elif config.router_ckpt.startswith('ZPA:'):
                from zpa_ablation import compute_zero_probe_features_ab, zpa_ablation_scores, compute_zpa_k_fast
                _ab_mode = config.router_ckpt.split(':', 1)[1]
                _sel_idx = select_layer_indices(len(runtime['layers']), 8)
                runtime['router_meta'] = dict(block_size=256, sel_idx=_sel_idx)
                if _ab_mode == 'k_fast':
                    runtime['router_feat_fn'] = lambda *a: (compute_zpa_k_fast(*a), None)
                    runtime['router'] = lambda nf, gb, _rid='': nf
                    runtime['router_is_ab'] = True
                elif _ab_mode == 'k_batch':
                    from zpa_ablation import compute_zpa_k_batched
                    runtime['router'] = compute_zpa_k_batched
                    runtime['router_k_batch'] = compute_zpa_k_batched
                    runtime['router_is_ab'] = True
                else:
                    _use_unrope = (_ab_mode != 'no_unrope')
                    runtime['router'] = lambda nf, gb, _m=_ab_mode, _nl=len(_sel_idx), _rid='': zpa_ablation_scores(nf, gb, _m, n_layers=_nl, rid=_rid)
                    runtime['router_feat_fn'] = lambda *a, _u=_use_unrope: compute_zero_probe_features_ab(*a, unrope=_u)
                    runtime['router_is_ab'] = True
            else:
                _ck = torch.load(config.router_ckpt, map_location='cuda', weights_only=False)
                cls = ScaleFreeDriftRouterV2 if _ck.get('version') == 'v2' else ZeroProbeDriftRouter
                _r = cls(**_ck['arch']).to('cuda').eval()
                _r.load_state_dict(_ck['state_dict'])
                runtime['router'] = _r
                runtime['router_meta'] = _ck['meta']
                runtime['router_feat_fn'] = compute_zero_probe_features
        old_stop = max(0, min(int(req._agentkv_meta.get('old_stop', len(source.tokens))), len(source.tokens)))
        old_toks = source.tokens[:old_stop]
        new_toks = list(req.origin_input_ids)
        eq_spans = req._agentkv_meta.get('equal_spans')
        if eq_spans:
            s_len = max(0, min(int(req._agentkv_meta.get('suffix_length', 0)), len(new_toks) - s_new_start))
            s_old_start = max(0, min(int(eq_spans[0][0]), old_stop))
        else:
            s_len = max(0, min(int(req._agentkv_meta.get('suffix_length', 0)), len(old_toks), len(new_toks) - s_new_start))
            s_old_start = len(old_toks) - s_len
        is_single_contiguous = (
            not eq_spans
            or (
                len(eq_spans) == 1
                and int(eq_spans[0][0]) == s_old_start
                and int(eq_spans[0][2]) == s_new_start
                and s_old_start + s_len == old_stop
                and (int(eq_spans[0][3]) - int(eq_spans[0][2])) >= s_len
            )
        )
        def _align_old_kv(t):
            if is_single_contiguous:
                return t[:old_stop]
            head = t[:s_old_start]
            suf = torch.zeros((s_len, *t.shape[1:]), dtype=t.dtype, device=t.device)
            for ar, br, xr, yr in eq_spans:
                ar_i, br_i, xr_i, yr_i = int(ar), int(br), int(xr), int(yr)
                ns = xr_i - s_new_start
                if ns < 0:
                    ar_i -= ns
                    xr_i -= ns
                    ns = 0
                ln = min(max(0, br_i - ar_i), max(0, yr_i - xr_i), max(0, s_len - ns))
                if ln > 0:
                    suf[ns : ns + ln] = t[ar_i : ar_i + ln]
            return torch.cat((head, suf), dim=0)
        p_lim = min(s_old_start, s_new_start)
        p_len = 0
        while p_len < p_lim and old_toks[p_len] == new_toks[p_len]:
            p_len += 1
        left_ctx = max(0, int(req._agentkv_meta.get('left_ctx', 0)))
        if left_ctx > 0 and (p_len < s_old_start or p_len < s_new_start):
            p_len = max(0, p_len - left_ctx)
        e_old_len = s_old_start - p_len
        e_new_len = s_new_start - p_len
        if is_single_contiguous:
            pos_s_vec, valid_s_mask, old_edit_ranges, pos_eold_vec = None, None, None, None
            total_e_old_len = e_old_len
        else:
            pos_s_vec = torch.zeros((s_len,), dtype=torch.long)
            valid_s_mask = torch.zeros((s_len,), dtype=torch.bool)
            for ar, br, xr, yr in eq_spans:
                ar_i, br_i, xr_i, yr_i = int(ar), int(br), int(xr), int(yr)
                ns = xr_i - s_new_start
                if ns < 0:
                    ar_i -= ns
                    xr_i -= ns
                    ns = 0
                ln = min(max(0, br_i - ar_i), max(0, yr_i - xr_i), max(0, s_len - ns))
                if ln > 0:
                    pos_s_vec[ns : ns + ln] = torch.arange(ar_i, ar_i + ln, dtype=torch.long)
                    valid_s_mask[ns : ns + ln] = True
            old_edit_ranges = [(p_len, s_old_start)] if s_old_start > p_len else []
            for prev_sp, next_sp in zip(eq_spans, eq_spans[1:]):
                b_prev, a_next = int(prev_sp[1]), int(next_sp[0])
                if a_next > b_prev:
                    old_edit_ranges.append((b_prev, a_next))
            pos_eold_vec = (
                torch.cat([torch.arange(a, b, dtype=torch.long) for a, b in old_edit_ranges], dim=0)
                if old_edit_ranges
                else torch.zeros((0,), dtype=torch.long)
            )
            total_e_old_len = int(pos_eold_vec.numel())
        no_edit = (total_e_old_len == 0 and e_new_len == 0)
        rmeta = runtime['router_meta']
        bsize = int(rmeta['block_size'])
        layers = runtime['layers']
        sel_layers = [layers[int(i)] for i in req._agentkv_meta.get('sel_idx', rmeta['sel_idx'])]
        dim = runtime['dim']
        freq = runtime.get('freq')
        loc_enew = loc_slice_fn(p_len, s_new_start)
        tfrac = float(req._agentkv_meta.get('top_frac', config.router_top_frac))
        tr0 = time.perf_counter()
        msim, mdiff = -1.0, -1.0
        sched_obj = runtime.get('scheduler')
        tp_grp_obj = getattr(sched_obj, 'tp_group', None) if sched_obj is not None else None
        tp_dev_grp = getattr(tp_grp_obj, 'device_group', None) if tp_grp_obj is not None else None
        tp_cpu_grp = getattr(sched_obj, 'tp_cpu_group', None) if sched_obj is not None else None
        if sched_obj is not None and hasattr(sched_obj, 'tp_size'):
            tp_world = int(sched_obj.tp_size)
        elif torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_world = int(torch.distributed.get_world_size())
        else:
            tp_world = 1

        def _tp_all_reduce(t, op):
            if tp_dev_grp is not None and t.is_cuda:
                torch.distributed.all_reduce(t, op=op, group=tp_dev_grp)
                return t
            if tp_cpu_grp is not None:
                tc = t.detach().cpu()
                torch.distributed.all_reduce(tc, op=op, group=tp_cpu_grp)
                return tc.to(t.device)
            if torch.distributed.get_backend() == 'gloo' and t.is_cuda:
                tc = t.detach().cpu()
                torch.distributed.all_reduce(tc, op=op)
                return tc.to(t.device)
            torch.distributed.all_reduce(t, op=op)
            return t

        def _grp_src0(grp):
            if grp is not None and hasattr(torch.distributed, 'get_process_group_ranks'):
                try:
                    ranks = torch.distributed.get_process_group_ranks(grp)
                    if ranks:
                        return int(ranks[0])
                except Exception:
                    pass
            return 0

        def _tp_bcast0(t):
            if tp_dev_grp is not None and t.is_cuda:
                torch.distributed.broadcast(t, src=_grp_src0(tp_dev_grp), group=tp_dev_grp)
                return t
            if tp_cpu_grp is not None:
                tc = t.detach().cpu()
                torch.distributed.broadcast(tc, src=_grp_src0(tp_cpu_grp), group=tp_cpu_grp)
                return tc.to(t.device)
            if torch.distributed.get_backend() == 'gloo' and t.is_cuda:
                tc = t.detach().cpu()
                torch.distributed.broadcast(tc, src=0)
                return tc.to(t.device)
            torch.distributed.broadcast(t, src=0)
            return t

        if tfrac <= 0.0 or no_edit:
            scores = [0.0] * (s_len // bsize) if (s_len // bsize) > 0 else None
            if no_edit:
                msim, mdiff = 0.0, 0.0
        elif 'router_k_batch' in runtime:
            k_old_list, k_enew_list = [], []
            k_eold_list = [] if old_edit_ranges is not None else None
            for lid in sel_layers:
                key_buf, _ = pool.get_kv_buffer(lid)
                if freq is None:
                    freq = _build_model_inv_freq(runtime['hf_model'], dim, runtime['theta'], key_buf.device)
                    runtime['freq'] = freq
                raw_ko = source.kv[lid][0]
                k_old_list.append(_align_old_kv(raw_ko))
                if k_eold_list is not None:
                    k_eold_list.append(
                        torch.cat([raw_ko[a:b] for a, b in old_edit_ranges], dim=0)
                        if old_edit_ranges
                        else raw_ko[:0]
                    )
                k_enew_list.append(key_buf[loc_enew])
            with torch.no_grad():
                if tp_world > 1:
                    res_b = runtime['router_k_batch'](
                        k_old_list, k_enew_list, p_len, e_old_len, e_new_len, s_len, bsize, freq, dim,
                        return_channel_sum=True, pos_s_vec=pos_s_vec, valid_s_mask=valid_s_mask,
                        k_eold_list=k_eold_list, pos_eold_vec=pos_eold_vec,
                    )
                    if res_b is not None:
                        z_sum, c_cnt, msim, mdiff = res_b
                        z_sum = _tp_all_reduce(z_sum, torch.distributed.ReduceOp.SUM)
                        c_tot_t = _tp_all_reduce(torch.tensor([float(c_cnt)], device=z_sum.device, dtype=torch.float32), torch.distributed.ReduceOp.SUM)
                        stats_t = _tp_all_reduce(torch.tensor([msim, mdiff], device=z_sum.device, dtype=torch.float32), torch.distributed.ReduceOp.MAX)
                        msim, mdiff = float(stats_t[0].item()), float(stats_t[1].item())
                        if z_sum.numel() <= 1 or c_tot_t.item() <= 0:
                            sc_t = torch.zeros_like(z_sum)
                        else:
                            s0 = z_sum / c_tot_t.clamp_min(1.0)
                            sc_t = (s0 - s0.mean()) / (s0.std(unbiased=False) + 1e-5)
                        sc_t = _tp_bcast0(sc_t)
                        scores = sc_t.tolist()
                    else:
                        scores = None
                else:
                    res_b = runtime['router_k_batch'](
                        k_old_list, k_enew_list, p_len, e_old_len, e_new_len, s_len, bsize, freq, dim,
                        return_stats=True, pos_s_vec=pos_s_vec, valid_s_mask=valid_s_mask,
                        k_eold_list=k_eold_list, pos_eold_vec=pos_eold_vec,
                    )
                    if res_b is not None:
                        sc_t, msim, mdiff = res_b
                        scores = sc_t.tolist()
                    else:
                        scores = None
        else:
            kv_old_sub, kv_enew_sub = [], []
            for lid in sel_layers:
                key_buf, val_buf = pool.get_kv_buffer(lid)
                if freq is None:
                    freq = _build_model_inv_freq(runtime['hf_model'], dim, runtime['theta'], key_buf.device)
                    runtime['freq'] = freq
                ok, ov = _align_old_kv(source.kv[lid][0]), _align_old_kv(source.kv[lid][1])
                if ok.device != key_buf.device:
                    ok, ov = ok.to(key_buf.device), ov.to(val_buf.device)
                kv_old_sub.append((ok, ov))
                kv_enew_sub.append((key_buf[loc_enew], val_buf[loc_enew]))
            nf, gb = runtime['router_feat_fn'](kv_old_sub, kv_enew_sub, p_len, e_old_len, e_new_len, s_len, bsize, freq, dim)
            if nf is not None:
                with torch.no_grad():
                    sc_t = runtime['router'](nf, gb, _rid=req.rid) if runtime.get('router_is_ab') else runtime['router'](nf, gb)
                    if tp_world > 1:
                        sc_t = _tp_all_reduce(sc_t, torch.distributed.ReduceOp.SUM) / float(tp_world)
                        sc_t = _tp_bcast0(sc_t)
                    scores = sc_t.tolist()
            else:
                scores = None
        if scores is not None:
            n_blk = len(scores)
            min_sim = float(req._agentkv_meta.get('min_sim', 0.0))
            min_diff = float(req._agentkv_meta.get('min_diff', 0.0))
            gated_zero = no_edit or (min_sim > 0.0 and 0.0 <= msim < min_sim) or (min_diff > 0.0 and 0.0 <= mdiff < min_diff)
            k = 0 if (tfrac <= 0.0 or gated_zero) else max(1, int(round(n_blk * tfrac)))
            top_idx = sorted(range(n_blk), key=lambda i: scores[i], reverse=True)[:k] if k > 0 else []
            rep_spans = [[bi * bsize, min(s_len, (bi + 1) * bsize)] for bi in sorted(top_idx)]
            new_meta = dict(req._agentkv_meta)
            new_meta['repair_token_spans'] = rep_spans
            req._agentkv_plan = plan_edit(source.tokens, new_toks, new_meta, runtime['hybrid'], config, source.message_boundaries, req._agentkv_avail_ckpts)
            r_ms = 0.0 if (tfrac <= 0.0 or no_edit) else (time.perf_counter() - tr0) * 1000.0
            emit('router_plan', rid=req.rid, router_ms=round(r_ms, 2), n_blocks=n_blk, n_hot=k, hot_blocks=sorted(top_idx), max_sim=round(msim, 4), max_diff=round(mdiff, 4), e_old_len=total_e_old_len, e_new_len=e_new_len)

    def next_round(native, req, *args, **kwargs):
        if getattr(req, '_agentkv_staged', None) is not None:
            _rollback_staged_splice(runtime.get('scheduler'), req)
        result = native(req, *args, **kwargs)
        source = getattr(req, '_agentkv_source', None)
        if source is None:
            return result
        if getattr(req, '_agentkv_need_route', False):
            if len(req.prefix_indices) >= req._agentkv_s_new_start:
                pool = runtime['scheduler'].token_to_kv_pool_allocator.get_kvcache()
                _route_request(req, pool, lambda p_l, s_ns: req.prefix_indices[p_l:s_ns].long())
        need_route = getattr(req, '_agentkv_need_route', False)
        for span in req._agentkv_plan.relocations:
            if need_route and span.new_end > req._agentkv_s_new_start:
                continue
            if span.new_start in req._agentkv_done or len(req.prefix_indices) != span.new_start:
                continue
            scheduler = runtime['scheduler']
            pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
            assert scheduler.token_to_kv_pool_allocator.page_size == 1
            prev_prefix = req.prefix_indices
            loc = alloc_token_slots(scheduler.tree_cache, span.new_end-span.new_start)
            dim = runtime['dim']
            freq = runtime.get('freq')
            wmap = req._agentkv_wiener.get(span.new_start)
            for layer_id in runtime['layers']:
                key, value = pool.get_kv_buffer(layer_id)
                if freq is None:
                    freq = _build_model_inv_freq(runtime['hf_model'], dim, runtime['theta'], key.device)
                    runtime['freq'] = freq
                old_key, old_value = source.kv[layer_id]
                saved = old_key[span.old_start:span.old_end]
                if saved.device != key.device:
                    saved = saved.to(key.device, non_blocking=True)
                rot_k = rerotate_keys(saved, span.shift, freq, dim) if span.shift != 0 else saved
                val_v = old_value[span.old_start:span.old_end]
                if val_v.device != value.device:
                    val_v = val_v.to(value.device, non_blocking=True)
                if wmap is not None:
                    wshift = wmap.get(layer_id)
                    if wshift is not None:
                        wk, wv = wshift
                        rot_k = (rot_k.float() + wk).to(rot_k.dtype)
                        val_v = (val_v.float() + wv).to(val_v.dtype)
                key[loc] = rot_k
                value[loc] = val_v
            req.prefix_indices = loc if len(prev_prefix) == 0 else torch.cat((prev_prefix.to(loc.device), loc))
            req._agentkv_pending = span
            req._agentkv_staged = (span, loc, prev_prefix)
            tracked_reqs[id(req)] = req
            break
        return result

    def add(native, adder, req, *args, **kwargs):
        start = len(req.prefix_indices)
        boundary = len(req.full_untruncated_fill_ids)
        if getattr(req, '_agentkv_capture', None) is not None:
            cap_end = len(req._agentkv_capture.tokens)
            if cap_end > start:
                boundary = min(boundary, cap_end)
            if runtime['hybrid']:
                if config.stride % 64:
                    boundary = min(boundary, (start//config.stride+1)*config.stride)
                for point in req._agentkv_capture.message_boundaries:
                    if point > start: boundary = min(boundary, point)
        if getattr(req, '_agentkv_source', None) is not None:
            if getattr(req, '_agentkv_need_route', False):
                if req._agentkv_s_new_start > start:
                    boundary = min(boundary, req._agentkv_s_new_start)
            else:
                for span in req._agentkv_plan.relocations:
                    if span.new_start > start:
                        boundary = min(boundary, span.new_start)
        original = adder.rem_chunk_tokens
        if original is None:
            limit = boundary - start
            if limit <= 0 or boundary >= len(req.full_untruncated_fill_ids):
                return native(adder, req, *args, **kwargs)
            adder.rem_chunk_tokens = limit
            try:
                return native(adder, req, *args, **kwargs)
            finally:
                adder.rem_chunk_tokens = None
        limit = min(original, boundary-start)
        if limit <= 0:
            return native(adder, req, *args, **kwargs)
        adder.rem_chunk_tokens = limit
        try:
            return native(adder, req, *args, **kwargs)
        finally:
            if req in adder.can_run_list and req.extend_range.end < len(req.full_untruncated_fill_ids):
                adder.rem_chunk_tokens = 0
            else:
                adder.rem_chunk_tokens += original-limit

    def prepare(native, batch):
        result = native(batch)
        store.bind(batch.reqs)
        for req in batch.reqs:
            staged = getattr(req, '_agentkv_staged', None)
            if staged is not None:
                st_span, st_loc, _ = staged
                req._agentkv_staged = None
                req._agentkv_done.add(st_span.new_start)
                emit('splice', rid=req.rid, tokens=len(st_loc), shift=st_span.shift, new_start=st_span.new_start)
            span = getattr(req, '_agentkv_pending', None)
            if span is not None:
                if runtime['hybrid']:
                    slot = int(req.mamba_pool_idx)
                    m_clr = getattr(batch, 'mamba_clear_indices', None)
                    if m_clr is not None:
                        keep_clr = m_clr[m_clr != slot]
                        batch.mamba_clear_indices = keep_clr if keep_clr.numel() > 0 else None
                    cap_s = getattr(req, '_agentkv_capture', None)
                    eff_mode = 'none' if (span.old_start == 0 and span.new_start == 0) else config.transport_mode
                    mig_mode = 'none' if (config.transport_mode == 'frozen' and eff_mode == 'none') else config.transport_mode
                    for layer_id, history in req._agentkv_source.scalar.items():
                        cache = batch.req_to_token_pool.mamba2_layer_cache(layer_id)
                        if cap_s is not None:
                            if span.new_start == 0:
                                entry_st = torch.zeros_like(cache.temporal[slot])
                                entry_cv = torch.zeros_like(cache.conv[0][slot])
                            else:
                                entry_st = cache.temporal[slot].clone()
                                entry_cv = cache.conv[0][slot].clone()
                        else:
                            entry_st, entry_cv = None, None
                        transport(cache.temporal[slot], cache.conv[0][slot], history,
                                  span.old_start, span.old_end, bool(config.scalar_verify), mode=eff_mode)
                        if cap_s is not None:
                            from .state_transport import LayerHistory
                            h_dim = history.total.shape[-1] if history.total is not None else cache.temporal.shape[1]
                            dhist = cap_s.scalar.setdefault(
                                layer_id, LayerHistory.create(len(cap_s.tokens), h_dim, cache.temporal.device, mode=config.transport_mode)
                            )
                            dhist.copier = store.copier
                            eff_old_end = min(span.old_end, len(cap_s.tokens) - span.shift)
                            if eff_old_end > span.old_start:
                                dhist.migrate_cold_span(history, span.old_start, eff_old_end, span.shift,
                                                        mode=mig_mode, entry_state=entry_st, entry_conv=entry_cv)
                    emit('transport', rid=req.rid, new_start=span.new_start, verified=bool(config.scalar_verify), layers=len(req._agentkv_source.scalar))
                req._agentkv_pending = None
            emit('prefill', rid=req.rid, tokens=req.extend_range.length)
        return result

    def completed(native, processor, batch, result):
        if result.copy_done is not None:
            result.copy_done.synchronize()
        pool = runtime['scheduler'].token_to_kv_pool_allocator.get_kvcache()
        for req in batch.reqs:
            source = getattr(req, '_agentkv_source', None)
            if source is not None and getattr(req, '_agentkv_need_route', False):
                end_pos = req.extend_range.end
                s_new_start = req._agentkv_s_new_start
                if end_pos >= s_new_start:
                    _route_request(req, pool, lambda p_l, s_ns, _r=req: batch.req_to_token_pool.req_to_token[_r.req_pool_idx, p_l:s_ns].long())
            if source is not None and config.pdrc_stride > 0:
                end_pos = req.extend_range.end
                cand = None
                for sp in req._agentkv_plan.relocations:
                    if sp.new_start == end_pos and sp.new_start not in req._agentkv_done:
                        cand = sp
                        break
                if cand is not None:
                    p_len = min(config.pdrc_probe, end_pos - len(req.prefix_indices), cand.old_start)
                    if p_len >= 4:
                        loc_p = batch.req_to_token_pool.req_to_token[req.req_pool_idx, end_pos - p_len : end_pos].long()
                        dim = runtime['dim']
                        layers = runtime['layers']
                        mid_idx = len(layers) // 3
                        n_mid = max(1, len(layers) - mid_idx)
                        drift_acc = None
                        w_dict = {}
                        freq = runtime.get('freq')
                        for li_i, layer_id in enumerate(layers):
                            key_buf, val_buf = pool.get_kv_buffer(layer_id)
                            if freq is None:
                                freq = _build_model_inv_freq(runtime['hf_model'], dim, runtime['theta'], key_buf.device)
                                runtime['freq'] = freq
                            if drift_acc is None:
                                drift_acc = torch.zeros((), device=key_buf.device, dtype=torch.float32)
                            kn = key_buf[loc_p]
                            vn = val_buf[loc_p]
                            old_k, old_v = source.kv[layer_id]
                            ok_s = old_k[cand.old_start - p_len : cand.old_start]
                            if ok_s.device != key_buf.device:
                                ok_s = ok_s.to(key_buf.device)
                            ko = rerotate_keys(ok_s, cand.shift, freq, dim) if cand.shift != 0 else ok_s
                            vo = old_v[cand.old_start - p_len : cand.old_start]
                            if vo.device != val_buf.device:
                                vo = vo.to(val_buf.device)
                            dk = kn.float() - ko.float()
                            dv = vn.float() - vo.float()
                            if li_i >= mid_idx:
                                drift_acc = drift_acc + dv.norm() / (vn.float().norm() + 1e-6)
                            if config.pdrc_wiener in (1, 2):
                                mu_k = dk.mean(dim=0, keepdim=True)
                                mu_v = dv.mean(dim=0, keepdim=True)
                                if config.pdrc_wiener == 2:
                                    gk, gv = 1.0, 1.0
                                else:
                                    var_k = (dk - mu_k).pow(2).sum(dim=(0, 2), keepdim=True) / max(1, p_len - 1)
                                    var_v = (dv - mu_v).pow(2).sum(dim=(0, 2), keepdim=True) / max(1, p_len - 1)
                                    sig_k = mu_k.pow(2).sum(dim=2, keepdim=True) + 1e-8
                                    sig_v = mu_v.pow(2).sum(dim=2, keepdim=True) + 1e-8
                                    gk = torch.clamp(1.0 - (var_k / p_len) / sig_k, min=0.0, max=1.0)
                                    gv = torch.clamp(1.0 - (var_v / p_len) / sig_v, min=0.0, max=1.0)
                                w_dict[layer_id] = (gk * mu_k, gv * mu_v)
                        drift = (drift_acc / n_mid).item()
                        drifts_hist = getattr(req, '_agentkv_drifts', None)
                        if drifts_hist is None:
                            drifts_hist = []
                            req._agentkv_drifts = drifts_hist
                            req._agentkv_recomp_toks = 0
                        drifts_hist.append(drift)
                        cand_len = cand.new_end - cand.new_start
                        tot_suf = max(1, sum(s.new_end - s.new_start for s in req._agentkv_plan.relocations))
                        if config.pdrc_selfnorm > 0.0:
                            bg = statistics.median(drifts_hist)
                            if len(drifts_hist) < 3:
                                trig = drift > max(config.pdrc_thresh * 2.2, 0.085)
                            else:
                                trig = drift > max(config.pdrc_thresh, config.pdrc_selfnorm * bg)
                            do_recomp = trig and (req._agentkv_recomp_toks == 0 or (req._agentkv_recomp_toks + cand_len) <= tot_suf * config.pdrc_max_frac)
                        else:
                            do_recomp = drift > config.pdrc_thresh
                        if do_recomp:
                            req._agentkv_done.add(cand.new_start)
                            req._agentkv_recomp_toks += cand_len
                            emit('pdrc_recompute', rid=req.rid, new_start=cand.new_start, tokens=cand_len, drift=round(drift, 4))
                        else:
                            if w_dict:
                                req._agentkv_wiener[cand.new_start] = w_dict
                            emit('pdrc_relocate', rid=req.rid, new_start=cand.new_start, tokens=cand_len, drift=round(drift, 4))
            if source is not None:
                still_needs = (
                    getattr(req, '_agentkv_need_route', False)
                    or getattr(req, '_agentkv_pending', None) is not None
                    or getattr(req, '_agentkv_staged', None) is not None
                    or any(
                        sp.new_start not in req._agentkv_done and sp.new_start >= req.extend_range.end
                        for sp in req._agentkv_plan.relocations
                    )
                )
                if not still_needs:
                    req._agentkv_expected_src = source
                    _release_source(req)
                    req._agentkv_source = None
                    tracked_reqs.pop(id(req), None)
            session = getattr(req, '_agentkv_capture', None)
            if session is None or session.complete:
                continue
            if getattr(req, '_agentkv_save_as', None):
                if req.extend_range.end >= len(session.tokens):
                    end = len(session.tokens)
                    save_key = req._agentkv_save_as
                    expected_src = getattr(req, '_agentkv_expected_src', None) or getattr(req, '_agentkv_source', None)
                    expected_gen = getattr(req, '_agentkv_source_gen', -1)
                    cur_s = store.sessions.get(save_key)
                    if (
                        session.is_auto
                        and expected_src is not None
                        and cur_s is not None
                        and (cur_s is not expected_src or cur_s.generation != expected_gen)
                    ):
                        save_key = _next_auto_key()
                        req._agentkv_save_as = save_key
                        cur_s = store.sessions.get(save_key)
                    if cur_s is not None and cur_s.active_readers == 0:
                        store.sessions.pop(save_key, None)
                        session.generation = max(session.generation, cur_s.generation + 1)
                        cur_s.retire()
                    all_loc = batch.req_to_token_pool.req_to_token[req.req_pool_idx, 0:end].long()
                    for layer_id in runtime['layers']:
                        key, value = pool.get_kv_buffer(layer_id)
                        session.kv[layer_id] = tuple(allocate_kv(t, end, config.side_device) for t in (key, value))
                        for dest, src in zip(session.kv[layer_id], (key, value)):
                            store.copier.copy(dest[0:end], src[all_loc])
                    store.copier.synchronize()
                    session.complete = True
                    store.put(save_key, session)
            else:
                end = min(req.extend_range.end, len(session.tokens))
                start = len(req.prefix_indices)
                if start < end:
                    loc = batch.req_to_token_pool.req_to_token[req.req_pool_idx, start:end].long()
                    for layer_id in runtime['layers']:
                        key, value = pool.get_kv_buffer(layer_id)
                        if layer_id not in session.kv:
                            session.kv[layer_id] = tuple(allocate_kv(t, len(session.tokens), config.side_device) for t in (key, value))
                        for dest, src in zip(session.kv[layer_id], (key, value)):
                            store.copier.copy(dest[start:end], src[loc])
                if end == len(session.tokens):
                    store.copier.synchronize()
                    session.complete = True
            if session.complete:
                def _dev_bytes(obj, dev_type):
                    seen = set()
                    def _walk(x):
                        if isinstance(x, torch.Tensor):
                            if x.device.type != dev_type or x.numel() == 0:
                                return 0
                            ptr = (x.untyped_storage().data_ptr(), x.untyped_storage().nbytes())
                            if ptr in seen:
                                return 0
                            seen.add(ptr)
                            return ptr[1]
                        if isinstance(x, dict):
                            return sum(_walk(v) for v in x.values())
                        if isinstance(x, (tuple, list)):
                            return sum(_walk(v) for v in x)
                        if hasattr(x, '__dataclass_fields__'):
                            return sum(_walk(getattr(x, f)) for f in x.__dataclass_fields__)
                        return 0
                    return _walk(obj)
                n_ck = len(next(iter(session.scalar.values())).checkpoints) if session.scalar else 0
                emit('session_saved', rid=req.rid, tokens=len(session.tokens),
                     gpu_kv_bytes=_dev_bytes(session.kv, 'cuda'), cpu_kv_bytes=_dev_bytes(session.kv, 'cpu'),
                     gpu_gdn_bytes=_dev_bytes(session.scalar, 'cuda'), cpu_gdn_bytes=_dev_bytes(session.scalar, 'cpu'),
                     store_cpu_bytes=store.bytes('cpu'), store_gpu_bytes=store.bytes('cuda'),
                     n_ckpts=n_ck)
        return native(processor, batch, result)

    def get_new_batch_prefill_hook(native, scheduler, *args, **kwargs):
        bind_scheduler(scheduler)
        batch = native(scheduler, *args, **kwargs)
        admitted = set(batch.reqs) if (batch is not None and getattr(batch, 'reqs', None)) else set()
        _sweep_tracked(scheduler, admitted_reqs=admitted)
        return batch

    def abort_hook(native, scheduler, *args, **kwargs):
        bind_scheduler(scheduler)
        res = native(scheduler, *args, **kwargs)
        _sweep_tracked(scheduler, admitted_reqs=None)
        return res

    def flush(native, scheduler, *args, **kwargs):
        bind_scheduler(scheduler)
        store.copier.synchronize()
        for _, req in list(tracked_reqs.items()):
            _rollback_staged_splice(scheduler, req)
            _release_source(req)
            req._agentkv_source = None
        tracked_reqs.clear()
        result = native(scheduler, *args, **kwargs)
        if result:
            store.clear()
        return result

    wrap(Scheduler, '__init__', initialize)
    wrap(Scheduler, '_add_request_to_queue', enqueue)
    wrap(Req, 'init_next_round_input', next_round)
    wrap(PrefillAdder, 'add_one_req', add)
    wrap(PrefillAdder, 'add_chunked_req', add)
    if hasattr(Scheduler, 'get_new_batch_prefill'):
        wrap(Scheduler, 'get_new_batch_prefill', get_new_batch_prefill_hook)
    if hasattr(Scheduler, 'abort_request'):
        wrap(Scheduler, 'abort_request', abort_hook)
    wrap(ScheduleBatch, 'prepare_for_extend', prepare)
    wrap(SchedulerBatchResultProcessor, 'process_batch_result_prefill', completed)
    wrap(Scheduler, 'flush_cache', flush)
    if os.getenv('AGENTKV_MODEL') != 'dense':
        try:
            install_states(store)
        except ImportError:
            if os.getenv('AGENTKV_MODEL') == 'hybrid':
                raise
