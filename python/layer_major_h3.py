"""Layer-major chunked full-attention execution for MiniMax H3 video-audio models.

Runs one DiT block across all temporal chunks before moving to the next block,
keeping only a single layer's Q/K/V buffers alive at once. Works as a MODEL
patch so any ComfyUI sampler, sigma schedule, LoRA, or Ref2VA conditioning runs
unchanged with zero prompt slicing or overlap stitching.
"""

import importlib.util
import inspect
import logging
import math
import time

import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.ldm.minimax.model as h3_model
import comfy.model_management
import comfy.model_prefetch
import comfy.patcher_extension
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention


# Default ~4 GiB GPU workspace headroom used only when kv_storage or offload_hidden is "auto".
_AUTO_VRAM_HEADROOM_BYTES = 4 * 1024 * 1024 * 1024
_WRAPPER_KEY = "hr_endless_chunk_per_layer_patch"
_PREVIEW_BRIDGE_KEY = "hr_endless_chunk_per_layer_preview"
_PREVIEW_WRAPPER_KEY = "hr_endless_sampler_preview"
_LAYER_TIMING_WINDOW = 8
_SAGE_LSE_FN = None
_SAGE_LSE_SCALE = 1.0
_SAGE_PROBED = False


def _get_sage_lse_kernel(device):
    """Detect optional sageattention.sageattn(..., return_lse=True) once and calibrate its LSE log base."""
    global _SAGE_LSE_FN, _SAGE_LSE_SCALE, _SAGE_PROBED
    if _SAGE_PROBED:
        return _SAGE_LSE_FN, _SAGE_LSE_SCALE
    _SAGE_PROBED = True
    if device.type != "cuda" or importlib.util.find_spec("sageattention") is None:
        return None, 1.0
    import sageattention
    fn = getattr(sageattention, "sageattn", None)
    if fn is None or "return_lse" not in inspect.signature(fn).parameters:
        return None, 1.0
    # Calibrate whether this SageAttention build returns natural log or log2 LSE on identical zero Q/K.
    probe_q = torch.zeros((1, 1, 16, 64), dtype=torch.float16, device=device)
    probe_k = torch.zeros((1, 1, 16, 64), dtype=torch.float16, device=device)
    probe_v = torch.ones((1, 1, 16, 64), dtype=torch.float16, device=device)
    _, probe_lse = fn(probe_q, probe_k, probe_v, tensor_layout="HND", is_causal=False, return_lse=True)
    lse_val = float(probe_lse.reshape(-1)[0].item())
    scale = math.log(2.0) if abs(lse_val - math.log2(16.0)) < abs(lse_val - math.log(16.0)) else 1.0
    _SAGE_LSE_FN = fn
    _SAGE_LSE_SCALE = scale
    logging.info("HR Endless Chunk per Layer Patch: SageAttention LSE active (scale=%.4f)", scale)
    return _SAGE_LSE_FN, _SAGE_LSE_SCALE


def _format_duration_seconds(seconds):
    """Format a non-negative duration in seconds matching HR Endless Preview (e.g. 12.3s or 1m 20s)."""
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f}s"
    minutes = int(sec // 60)
    rem = int(round(sec - minutes * 60))
    if rem >= 60:
        minutes += 1
        rem -= 60
    return f"{minutes}m {rem}s"


def _latent_frames_for_video_frames(latent_t, chunk_frames):
    """Split latent_t temporal tokens into contiguous spans covering at least chunk_frames each."""
    if latent_t <= 0:
        return []
    if chunk_frames <= 0:
        return [(0, latent_t)]
    spans = []
    start = 0
    while start < latent_t:
        frames = 0
        stop = start
        # Accumulate native H3 per-token frame counts (1, 4, 4, 4, 4) until chunk_frames is met.
        while stop < latent_t and (stop == start or frames < chunk_frames):
            frames += h3_model.FRAME_PER_TOKEN[stop % 5]
            stop += 1
        spans.append((start, stop))
        start = stop
    return spans


def _build_token_chunks(layout, latent_t, lat_h, lat_w, chunk_frames):
    """Build contiguous token spans: prefix chunks (text, refs, audio) followed by video chunks."""
    va, vb, _ = next(seg for seg in layout.segments if seg[2] == "video")
    frame_rows = (lat_h // 2) * (lat_w // 2)
    video_latent_spans = _latent_frames_for_video_frames(latent_t, chunk_frames)
    video_chunks = [(va + t0 * frame_rows, va + t1 * frame_rows) for t0, t1 in video_latent_spans]
    # Bound prefix sub-chunks to the video chunk token budget so huge ref_video_0 inputs stay low-VRAM too.
    max_prefix_tokens = max((e - s for s, e in video_chunks), default=max(va, 1))
    prefix_chunks = []
    pos = 0
    while pos < va:
        end = min(pos + max_prefix_tokens, va)
        prefix_chunks.append((pos, end))
        pos = end
    chunks = prefix_chunks + video_chunks
    prefix_indices = list(range(len(prefix_chunks)))
    video_indices = list(range(len(prefix_chunks), len(chunks)))
    return chunks, prefix_indices, video_indices


def _slice_mod_segments(mod_segments, start, stop):
    """Restrict packed AdaLN modulation segments to [start, stop) with local 0-based indices."""
    sliced = []
    for a, b, row in mod_segments:
        lo = max(a, start)
        hi = min(b, stop)
        if lo >= hi:
            continue
        if isinstance(row, torch.Tensor):
            local_row = row[lo - a:hi - a]
        else:
            local_row = row
        sliced.append((lo - start, hi - start, local_row))
    return sliced


def _apply_rms_and_rope_inplace(q, k, rope_freqs, attn, device):
    """Apply H3 per-head Q/K RMSNorm and partial split-half RoPE matching Attention.forward."""
    s = q.shape[0]
    heads = attn.heads
    head_dim = attn.head_dim
    if rope_freqs is not None:
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=device)
        rot = rope_freqs.shape[-3] * 2
        q4 = q.view(1, s, heads, head_dim)
        k4 = k.view(1, s, heads, head_dim)
        # Use ComfyUI's fused kitchen kernel on CUDA; use exact PyTorch split-half math on CPU.
        if q4.is_cuda and hasattr(comfy, "quant_ops") and hasattr(comfy.quant_ops, "ck"):
            if comfy.model_management.in_training:
                q4, k4 = comfy.quant_ops.ck.rms_rope_split_half(q4, k4, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
            else:
                comfy.quant_ops.ck.rms_rope_split_half_(q4, k4, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
            return q4[0], k4[0]
        q_normed = _rms_norm_exact(q4[0], qw, attn.q_norm.eps)
        k_normed = _rms_norm_exact(k4[0], kw, attn.k_norm.eps)
        return _apply_split_half_rope(q_normed, rope_freqs, rot), _apply_split_half_rope(k_normed, rope_freqs, rot)
    q_normed = attn.q_norm(q.view(s, heads, head_dim))
    k_normed = attn.k_norm(k.view(s, heads, head_dim))
    return q_normed, k_normed


def _rms_norm_exact(x, weight, eps):
    """Reference per-head RMSNorm matching ComfyUI kitchen rms_rope_split_half."""
    x_fp32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms).to(x.dtype) * weight.to(x.dtype)


def _apply_split_half_rope(x, rope_freqs, rot_dim):
    """Apply split-half 2x2 rotation tables [1, S, 1, half, 2, 2] to the leading rot_dim channels."""
    half = rot_dim // 2
    cos = rope_freqs[0, :, :, :, 0, 0].to(torch.float32)
    sin = rope_freqs[0, :, :, :, 1, 0].to(torch.float32)
    x_rot = x[:, :, :rot_dim].to(torch.float32)
    x1 = x_rot[:, :, :half]
    x2 = x_rot[:, :, half:]
    r1 = x1 * cos - x2 * sin
    r2 = x1 * sin + x2 * cos
    rotated = torch.cat((r1, r2), dim=-1).to(x.dtype)
    if rot_dim < x.shape[-1]:
        return torch.cat((rotated, x[:, :, rot_dim:]), dim=-1)
    return rotated


def _sdpa_with_lse(q, k, v):
    """Run exact SDPA (or SageAttention when installed) returning (output [1, H, Sq, D] fp32, natural-log lse [1, H, Sq] fp32)."""
    if q.is_cuda:
        if q.dtype in (torch.float16, torch.bfloat16):
            sage_fn, sage_scale = _get_sage_lse_kernel(q.device)
            if sage_fn is not None:
                out, lse = sage_fn(q, k, v, tensor_layout="HND", is_causal=False, return_lse=True)
                return out.to(torch.float32), lse.to(torch.float32) * sage_scale
            # FlashAttention natively returns exact (out, lse) for fp16/bf16; efficient attention handles fp32 too.
            if hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
                out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)[:2]
                return out.to(torch.float32), lse.to(torch.float32)
        if hasattr(torch.ops.aten, "_scaled_dot_product_efficient_attention"):
            out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True)[:2]
            return out.to(torch.float32), lse.to(torch.float32)
    # CPU / generic exact fp32 fallback for unit tests and non-CUDA devices.
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-2, -1)) * scale
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v.to(torch.float32))
    return out, lse


def _merge_lse(acc_out, acc_lse, o_j, lse_j):
    """Exact numerically stable online-softmax log-sum-exp merge (in-place on acc_out to avoid fp32 spikes)."""
    if acc_out is None:
        return o_j, lse_j
    new_lse = torch.logaddexp(acc_lse, lse_j)
    acc_out.mul_(torch.exp(acc_lse - new_lse).unsqueeze(-1))
    acc_out.addcmul_(o_j, torch.exp(lse_j - new_lse).unsqueeze(-1))
    return acc_out, new_lse


class _PinnedKVPool:
    """Reusable pinned CPU buffers + dedicated CUDA copy stream shared across all DiT layers of one forward."""

    def __init__(self, device, dtype, heads, head_dim):
        """Initialize an empty pinned-memory pool and optional CUDA H2D prefetch stream."""
        self.device = device
        self.dtype = dtype
        self.heads = heads
        self.head_dim = head_dim
        self.pin_cpu = device.type == "cuda"
        self.prefetch_stream = torch.cuda.Stream(device=device) if self.pin_cpu else None
        self._slots = {}

    def store(self, slot_key, gpu_tensor):
        """Copy a [1, H, L, D] GPU tensor into a reusable pinned CPU slot (reallocating only if larger)."""
        seq_len = gpu_tensor.shape[2]
        buf = self._slots.get(slot_key)
        if buf is None or buf.shape[2] < seq_len or buf.dtype != gpu_tensor.dtype:
            buf = torch.empty((1, self.heads, seq_len, self.head_dim), dtype=gpu_tensor.dtype, device="cpu", pin_memory=self.pin_cpu)
            self._slots[slot_key] = buf
        view = buf[:, :, :seq_len, :]
        view.copy_(gpu_tensor, non_blocking=False)
        return view

    def clear(self):
        """Release all pinned host allocations and stream references."""
        self._slots.clear()
        self.prefetch_stream = None


def _streamed_exact_attention(q_gpu, k_chunks, v_chunks, kv_indices, device, out_dtype, prefetch_stream=None):
    """Exact online-softmax FlashAttention across streamed K/V chunks with VRAM-aware CUDA-stream double buffering."""
    acc_out = None
    acc_lse = None
    # Only double-buffer on a secondary CUDA stream when VRAM comfortably covers 2x K/V + fp32 workspace.
    use_async = False
    if prefetch_stream is not None and device.type == "cuda" and len(kv_indices) > 1:
        sample_k = k_chunks[kv_indices[0]]
        pair_bytes = sample_k.numel() * sample_k.element_size() * 2
        free_now = comfy.model_management.get_free_memory(device)
        use_async = free_now >= pair_bytes * 4
    if use_async:
        compute_stream = torch.cuda.current_stream(device)
        try:
            # Prime the first K/V pair on the dedicated H2D copy stream.
            with torch.cuda.stream(prefetch_stream):
                first_j = kv_indices[0]
                k_cur = k_chunks[first_j].to(device, non_blocking=True)
                v_cur = v_chunks[first_j].to(device, non_blocking=True)
            for pos, j in enumerate(kv_indices):
                compute_stream.wait_stream(prefetch_stream)
                k_cur.record_stream(compute_stream)
                v_cur.record_stream(compute_stream)
                k_next = None
                v_next = None
                if pos + 1 < len(kv_indices):
                    # Overlap next chunk's PCIe transfer with current chunk's attention compute.
                    nxt_j = kv_indices[pos + 1]
                    with torch.cuda.stream(prefetch_stream):
                        k_next = k_chunks[nxt_j].to(device, non_blocking=True)
                        v_next = v_chunks[nxt_j].to(device, non_blocking=True)
                o_j, lse_j = _sdpa_with_lse(q_gpu, k_cur, v_cur)
                del k_cur, v_cur
                acc_out, acc_lse = _merge_lse(acc_out, acc_lse, o_j, lse_j)
                del o_j, lse_j
                k_cur, v_cur = k_next, v_next
            return acc_out.to(out_dtype).squeeze(0).transpose(0, 1).contiguous().reshape(q_gpu.shape[2], -1)
        except comfy.model_management.OOM_EXCEPTION:
            # Drop double-buffered temporaries, sync + flush PyTorch slabs (never unmap VBAR mid-block), and retry single-buffered.
            acc_out = None
            acc_lse = None
            k_cur = v_cur = k_next = v_next = None
            _reclaim_in_block_vram(device)
    for j in kv_indices:
        k_j = k_chunks[j].to(device, non_blocking=True)
        v_j = v_chunks[j].to(device, non_blocking=True)
        o_j, lse_j = _sdpa_with_lse(q_gpu, k_j, v_j)
        del k_j, v_j
        acc_out, acc_lse = _merge_lse(acc_out, acc_lse, o_j, lse_j)
        del o_j, lse_j
    # [1, H, Sq, D] -> [Sq, H * D]
    return acc_out.to(out_dtype).squeeze(0).transpose(0, 1).contiguous().reshape(q_gpu.shape[2], -1)


def _select_kv_indices(chunk_idx, prefix_indices, video_indices, attention_scope, window_chunks):
    """Return KV chunk indices attended by query chunk_idx under full or sliding-window scope."""
    total_chunks = len(prefix_indices) + len(video_indices)
    if attention_scope != "window" or not video_indices:
        return list(range(total_chunks))
    if chunk_idx < len(prefix_indices):
        return list(range(total_chunks))
    v_pos = chunk_idx - len(prefix_indices)
    radius = max(0, int(window_chunks))
    lo = max(0, v_pos - radius)
    hi = min(len(video_indices), v_pos + radius + 1)
    return list(prefix_indices) + [video_indices[k] for k in range(lo, hi)]


def _reclaim_in_block_vram(device):
    """Safely flush PyTorch allocator cache mid-block without unpinning active AIMDO VBAR casts."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        comfy.model_management.soft_empty_cache()


def _reclaim_comfy_vram_cache(device, needed_bytes, active_model=None, allow_vbar_cleanup=True):
    """Flush PyTorch slabs and evict DynamicVRAM cached blocks safely at forward-pass boundaries.

    allow_vbar_cleanup=True is ONLY safe before make_prefetch_queue() starts (no active VBAR pins).
    While a prefetch_queue is live, calling cleanup_vbar_casts() or partially_unload() on the active
    model can unmap in-flight VBAR/cudaMallocAsync weights and trigger SIGABRT in ~TensorImpl().
    """
    if device.type != "cuda" or needed_bytes <= 0:
        return comfy.model_management.get_free_memory(device) if device.type == "cuda" else 0
    # Synchronize all CUDA streams before flushing allocator or DynamicVRAM slabs.
    torch.cuda.synchronize(device)
    if allow_vbar_cleanup and hasattr(comfy.model_management, "cleanup_vbar_casts"):
        comfy.model_management.cleanup_vbar_casts()
    comfy.model_management.soft_empty_cache()
    free_vram = comfy.model_management.get_free_memory(device)
    if free_vram >= needed_bytes:
        return free_vram
    # Partition loaded models into stale models (evict first) vs the active MiniMaxH3 model.
    loaded = list(getattr(comfy.model_management, "current_loaded_models", ()))
    keep_loaded = []
    stale_dynamic = []
    active_dynamic = []
    for entry in loaded:
        if entry.device != device or entry.is_dead():
            continue
        patcher = entry.model
        if patcher is None:
            continue
        is_active = active_model is not None and (getattr(patcher, "model", None) is active_model or getattr(getattr(patcher, "model", None), "diffusion_model", None) is active_model)
        if is_active:
            keep_loaded.append(entry)
        if hasattr(patcher, "is_dynamic") and patcher.is_dynamic() and hasattr(patcher, "partially_unload"):
            (active_dynamic if is_active else stale_dynamic).append(patcher)
    if loaded:
        comfy.model_management.free_memory(needed_bytes, device, keep_loaded=keep_loaded)
    free_vram = comfy.model_management.get_free_memory(device)
    # Evict AIMDO DynamicVRAM VBAR pages: stale models always; active model ONLY when allow_vbar_cleanup=True.
    evict_targets = (stale_dynamic + active_dynamic) if allow_vbar_cleanup else stale_dynamic
    if free_vram < needed_bytes and evict_targets:
        deficit = needed_bytes - free_vram
        for patcher in evict_targets:
            if deficit <= 0:
                break
            freed = patcher.partially_unload(patcher.offload_device, deficit)
            deficit -= max(0, int(freed or 0))
        comfy.model_management.soft_empty_cache()
        free_vram = comfy.model_management.get_free_memory(device)
    return free_vram


def _resolve_storage_modes(kv_storage, offload_hidden, layout, model, dtype, device, chunks=None, prefix_indices=None, video_indices=None, attention_scope="full", window_chunks=1):
    """Resolve 'auto' storage choices against live free VRAM (reclaiming ComfyUI cache before deciding)."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    hidden_bytes = layout.seq_len * model.hidden_size * elem_bytes
    inner = model.blocks[0].attn.heads * model.blocks[0].attn.head_dim
    # Under sliding-window eviction, at most prefix + (2*W + 1) video chunks occupy KV at once.
    active_kv_tokens = layout.seq_len
    if attention_scope == "window" and chunks is not None and video_indices:
        prefix_tokens = sum(chunks[p][1] - chunks[p][0] for p in (prefix_indices or ()))
        max_vid_chunk = max(chunks[v][1] - chunks[v][0] for v in video_indices)
        win_slots = min(len(video_indices), 2 * max(0, int(window_chunks)) + 1)
        active_kv_tokens = min(layout.seq_len, prefix_tokens + win_slots * max_vid_chunk)
    # Single-layer Q + K + V buffer footprint (scaled to active evicted window when scope == 'window').
    kv_bytes = active_kv_tokens * inner * elem_bytes * 3
    kv_target_bytes = int(kv_bytes * 1.5) + _AUTO_VRAM_HEADROOM_BYTES
    hidden_target_bytes = hidden_bytes + _AUTO_VRAM_HEADROOM_BYTES
    # Reclaim stale PyTorch allocator cache and ComfyUI DynamicVRAM cached blocks when auto mode needs room.
    if device.type == "cuda" and (kv_storage == "auto" or offload_hidden == "auto"):
        reclaim_target = (hidden_bytes if offload_hidden != "cpu" else 0) + (int(kv_bytes * 1.5) if kv_storage != "cpu" else 0) + _AUTO_VRAM_HEADROOM_BYTES
        free_vram = _reclaim_comfy_vram_cache(device, reclaim_target, active_model=model)
    else:
        free_vram = comfy.model_management.get_free_memory(device) if device.type == "cuda" else 0
    if offload_hidden == "auto":
        hidden_on_cpu = device.type == "cuda" and (free_vram < hidden_target_bytes)
    else:
        hidden_on_cpu = offload_hidden == "cpu"
    remaining_vram = free_vram - (0 if hidden_on_cpu else hidden_bytes)
    if kv_storage == "auto":
        # GPU fast path concatenates active K/V once (~1.5x peak); otherwise stream from pinned CPU pool.
        kv_on_cpu = device.type == "cuda" and (remaining_vram < kv_target_bytes)
    else:
        kv_on_cpu = kv_storage == "cpu"
    return kv_on_cpu, hidden_on_cpu


def _embed_and_pack_chunked(model, video_x, audio_x, context, layout, payload, transformer_options, chunk_tokens, hidden_on_cpu):
    """Chunked equivalent of MiniMaxH3Model._embed_and_pack keeping peak VRAM low on long 2K inputs."""
    device = video_x.device
    dtype = context.dtype
    img_update = layout.img_update.to(device)
    audio_update = layout.audio_update.to(device)
    video_rows = h3_model.patchify_video(video_x.to(torch.float32), model.patch_size)
    cond_video_rows = model._cond_video_rows(payload, device)
    all_video_rows = video_rows
    if cond_video_rows is not None:
        all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
        all_video_rows[~img_update] = cond_video_rows
        all_video_rows[img_update] = video_rows
        del cond_video_rows
    audio_embed = None
    if audio_x is not None:
        audio_rows = h3_model.pack_audio(audio_x.to(torch.float32))
        cond_audio_rows = model._cond_audio_rows(payload, device)
        all_audio_rows = audio_rows
        if cond_audio_rows is not None:
            all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
            all_audio_rows[~audio_update] = cond_audio_rows
            all_audio_rows[audio_update] = audio_rows
            del cond_audio_rows
        audio_embed = model.audio_patch_proj(all_audio_rows).to(dtype)
        del all_audio_rows
    text_states = context[0]
    if text_states.shape[-1] != model.hidden_size:
        text_states = model.token_refiner(model.condition_proj(text_states), transformer_options=transformer_options)
    if hidden_on_cpu:
        h = torch.empty((layout.seq_len, model.hidden_size), dtype=dtype, device="cpu", pin_memory=(device.type == "cuda"))
    else:
        h = torch.empty((layout.seq_len, model.hidden_size), dtype=dtype, device=device)
    voff = 0
    aoff = 0
    step = max(1, int(chunk_tokens))
    for a, b, kind in layout.segments:
        n = b - a
        if kind == "text":
            h[a:b].copy_(text_states)
        elif kind in ("cond", "ref_img", "video"):
            # Project video rows in slices so video_patch_proj never spikes VRAM on long 2K sequences.
            done = 0
            while done < n:
                take = min(step, n - done)
                proj = model.video_patch_proj(all_video_rows[voff + done:voff + done + take]).to(dtype)
                h[a + done:a + done + take].copy_(proj)
                del proj
                done += take
            voff += n
        else:
            h[a:b].copy_(audio_embed[aoff:aoff + n])
            aoff += n
    del all_video_rows, audio_embed, text_states
    return h


def _final_layer_chunked(final_layer, h, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids, chunk_tokens, device):
    """Chunked equivalent of FinalLayer.forward preserving FP32 output heads and PDD multi-head banks."""
    shift, scale = final_layer.adaln_proj(t_emb)
    n_heads = final_layer.pdd_steps
    start = 0
    stop = 1
    if n_heads > 1:
        if sample_sigmas is None:
            raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
        idx = int((sample_sigmas - sigma).abs().argmin())
        sigma_next = sample_sigmas[min(idx + 1, sample_sigmas.shape[0] - 1)]
        start, stop = (min(range(n_heads + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
        start = min(start, n_heads - 1)
        stop = max(stop, start + 1)
    step = max(1, int(chunk_tokens))
    outputs = []
    for head, seg, grid in zip((final_layer.video_out, final_layer.audio_out), (video_seg, audio_seg), grids):
        a, b, row = seg
        total = b - a
        pieces = []
        done = 0
        while done < total:
            take = min(step, total - done)
            x_slice = h[a + done:a + done + take].to(device, non_blocking=True)
            row_slice = row[done:done + take] if isinstance(row, torch.Tensor) else row
            # Match FinalLayer._modulate in FP32 chunk by chunk.
            normed = (final_layer.norm(x_slice) * (1.0 + h3_model._mod_row(scale, row_slice, scale.dtype)) + h3_model._mod_row(shift, row_slice, shift.dtype)).to(torch.float32)
            piece = head(normed) if n_heads == 1 else h3_model._pdd_head(head, normed, grid, start, stop)
            pieces.append(piece)
            del x_slice, normed
            done += take
        outputs.append(torch.cat(pieces, dim=0))
    return outputs


def _project_chunk_qkv(block, h, s, e, shift_msa, scale_msa, mod_segments, layout, model, device, dtype):
    """Project one token span [s:e] through norm1 + AdaLN + qkv_proj + RoPE into contiguous [1, H, L, D]."""
    heads = block.attn.heads
    head_dim = block.attn.head_dim
    inner = heads * head_dim
    x_c = h[s:e].to(device, non_blocking=True)
    segs_c = _slice_mod_segments(mod_segments, s, e)
    h_norm = h3_model._mod_scale_shift(block.norm1(x_c), shift_msa, scale_msa, segs_c)
    del x_c
    q, k, v = block.attn.qkv_proj(h_norm).split(inner, dim=-1)
    del h_norm
    rope_c = h3_model.rope_rotation_table(model.rope_freqs(layout.position_ids[s:e], device), dtype)
    q, k = _apply_rms_and_rope_inplace(q, k, rope_c, block.attn, device)
    del rope_c
    v = v.view(e - s, heads, head_dim)
    q_t = q.transpose(0, 1).unsqueeze(0).contiguous()
    k_t = k.transpose(0, 1).unsqueeze(0).contiguous()
    v_t = v.transpose(0, 1).unsqueeze(0).contiguous()
    del q, k, v
    return q_t, k_t, v_t


def _finish_chunk_ffn(block, h, s, e, attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, mod_segments, device, active_model=None):
    """Apply attention out_proj + residual + norm2 + MLP + residual to chunk [s:e] and write back to h.

    On OOM, flushes PyTorch allocator slabs without touching active AIMDO VBAR casts and splits
    [s:e] into two exact half-slices (all ops are token-independent) so peak MLP VRAM halves safely.
    """
    n_tok = e - s
    segs_c = _slice_mod_segments(mod_segments, s, e)
    x_c = None
    h2_c = None
    try:
        x_c = h[s:e].to(device, non_blocking=True)
        if x_c.data_ptr() == h.data_ptr() or x_c.device == h.device:
            x_c = x_c.clone()
        x_c = h3_model._mod_gate(x_c, gate_msa, block.attn.out_proj(attn_out), segs_c)
        h2_c = h3_model._mod_scale_shift(block.norm2(x_c), shift_mlp, scale_mlp, segs_c)
        x_c = h3_model._mod_gate(x_c, gate_mlp, block.mlp(h2_c), segs_c)
        del h2_c
        h[s:e].copy_(x_c)
        del x_c
        return
    except comfy.model_management.OOM_EXCEPTION:
        x_c = None
        h2_c = None
        _reclaim_in_block_vram(device)
        if n_tok <= 1:
            raise
        half = n_tok // 2
        _finish_chunk_ffn(block, h, s, s + half, attn_out[:half], gate_msa, shift_mlp, scale_mlp, gate_mlp, mod_segments, device, active_model=active_model)
        _finish_chunk_ffn(block, h, s + half, e, attn_out[half:], gate_msa, shift_mlp, scale_mlp, gate_mlp, mod_segments, device, active_model=active_model)


def _offload_kv_tensor(tensor, kv_pool, slot_key, device):
    """Store tensor into pinned CPU pool when available, otherwise plain CPU tensor."""
    if kv_pool is not None:
        return kv_pool.store(slot_key, tensor)
    return tensor.to("cpu", non_blocking=False)


def _fold_prefix_acc(prefix_acc, p, q_src, k_gpu, v_gpu, device, offload_prefix):
    """Fold one (k_gpu, v_gpu) chunk into prefix chunk p's exact online-softmax LSE, keeping GPU peak to 1 prefix chunk."""
    q_gpu = q_src.to(device, non_blocking=True) if offload_prefix else q_src
    o_j, lse_j = _sdpa_with_lse(q_gpu, k_gpu, v_gpu)
    if offload_prefix:
        del q_gpu
    acc_out_prev, acc_lse_prev = prefix_acc[p]
    if offload_prefix and acc_out_prev is not None:
        acc_out_gpu = acc_out_prev.to(device, non_blocking=True)
        acc_lse_gpu = acc_lse_prev.to(device, non_blocking=True)
    else:
        acc_out_gpu = acc_out_prev
        acc_lse_gpu = acc_lse_prev
    acc_out_new, acc_lse_new = _merge_lse(acc_out_gpu, acc_lse_gpu, o_j, lse_j)
    del o_j, lse_j
    if offload_prefix:
        prefix_acc[p] = (acc_out_new.to("cpu", non_blocking=False), acc_lse_new.to("cpu", non_blocking=False))
        del acc_out_new, acc_lse_new
    else:
        prefix_acc[p] = (acc_out_new, acc_lse_new)


def _run_window_evicting_block(block, h, t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, window_chunks, kv_on_cpu, device, dtype, transformer_options, kv_pool=None, peak_live_tracker=None, oom_fallback_flag=None):
    """Run one DiTBlock with sliding-window KV eviction: caps live video KV to <= 2*window_chunks+1 chunks."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
    heads = block.attn.heads
    radius = max(0, int(window_chunks))
    ring_size = 2 * radius + 1
    prefetch_stream = kv_pool.prefetch_stream if (kv_on_cpu and kv_pool is not None) else None
    # Offload prefix Q and fp32 accumulators to CPU when kv_on_cpu or multiple large prefix chunks (e.g. ref_video anchor) are active.
    offload_prefix = kv_on_cpu or (device.type == "cuda" and len(prefix_indices) > 1)

    # Step 1: Project prefix chunks once, keep their K/V for the layer, and start online-softmax prefix LSE.
    prefix_q = {}
    prefix_k = {}
    prefix_v = {}
    prefix_acc = {}
    for p in prefix_indices:
        s_p, e_p = chunks[p]
        try:
            q_t, k_t, v_t = _project_chunk_qkv(block, h, s_p, e_p, shift_msa, scale_msa, mod_segments, layout, model, device, dtype)
        except comfy.model_management.OOM_EXCEPTION:
            _reclaim_in_block_vram(device)
            q_t, k_t, v_t = _project_chunk_qkv(block, h, s_p, e_p, shift_msa, scale_msa, mod_segments, layout, model, device, dtype)
        if offload_prefix:
            prefix_q[p] = _offload_kv_tensor(q_t, kv_pool, ("pq", p), device)
            del q_t
        else:
            prefix_q[p] = q_t
        if kv_on_cpu:
            prefix_k[p] = _offload_kv_tensor(k_t, kv_pool, ("pk", p), device)
            prefix_v[p] = _offload_kv_tensor(v_t, kv_pool, ("pv", p), device)
            del k_t, v_t
        else:
            prefix_k[p] = k_t
            prefix_v[p] = v_t
        prefix_acc[p] = (None, None)
    for p2 in prefix_indices:
        k_p2 = prefix_k[p2].to(device, non_blocking=True) if kv_on_cpu else prefix_k[p2]
        v_p2 = prefix_v[p2].to(device, non_blocking=True) if kv_on_cpu else prefix_v[p2]
        for p in prefix_indices:
            _fold_prefix_acc(prefix_acc, p, prefix_q[p], k_p2, v_p2, device, offload_prefix)
        if kv_on_cpu:
            del k_p2, v_p2

    # Step 2: Slide over video chunks, projecting up to v_pos+W lazily and evicting v_pos-W immediately.
    win_q = {}
    win_k = {}
    win_v = {}
    num_vid = len(video_indices)
    next_to_project = 0
    for v_pos in range(num_vid):
        hi_pos = min(num_vid - 1, v_pos + radius)
        while next_to_project <= hi_pos:
            c_idx = video_indices[next_to_project]
            s_c, e_c = chunks[c_idx]
            try:
                q_t, k_t, v_t = _project_chunk_qkv(block, h, s_c, e_c, shift_msa, scale_msa, mod_segments, layout, model, device, dtype)
            except comfy.model_management.OOM_EXCEPTION:
                _reclaim_in_block_vram(device)
                q_t, k_t, v_t = _project_chunk_qkv(block, h, s_c, e_c, shift_msa, scale_msa, mod_segments, layout, model, device, dtype)
            # Fold hot GPU (k_t, v_t) into every prefix chunk before offloading/evicting — zero extra PCIe copies.
            for p in prefix_indices:
                _fold_prefix_acc(prefix_acc, p, prefix_q[p], k_t, v_t, device, offload_prefix)
            slot = next_to_project % ring_size
            if kv_on_cpu:
                win_q[next_to_project] = _offload_kv_tensor(q_t, kv_pool, ("wq", slot), device)
                win_k[next_to_project] = _offload_kv_tensor(k_t, kv_pool, ("wk", slot), device)
                win_v[next_to_project] = _offload_kv_tensor(v_t, kv_pool, ("wv", slot), device)
                del q_t, k_t, v_t
            else:
                win_q[next_to_project] = q_t
                win_k[next_to_project] = k_t
                win_v[next_to_project] = v_t
            if peak_live_tracker is not None:
                peak_live_tracker[0] = max(peak_live_tracker[0], len(win_k))
            next_to_project += 1

        # Attend active video chunk over prefix + live window [v_pos-W .. v_pos+W].
        lo_pos = max(0, v_pos - radius)
        c_idx = video_indices[v_pos]
        s_v, e_v = chunks[c_idx]
        q_gpu = win_q.pop(v_pos).to(device, non_blocking=True)
        k_list = [prefix_k[p] for p in prefix_indices] + [win_k[k_pos] for k_pos in range(lo_pos, hi_pos + 1)]
        v_list = [prefix_v[p] for p in prefix_indices] + [win_v[k_pos] for k_pos in range(lo_pos, hi_pos + 1)]
        if not kv_on_cpu:
            try:
                k_sel = torch.cat(k_list, dim=2)
                v_sel = torch.cat(v_list, dim=2)
                attn_out = optimized_attention(AttentionTensorContainer(q_gpu), AttentionTensorContainer(k_sel), AttentionTensorContainer(v_sel), heads, preferred_attention=block.attn.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options).squeeze(0)
                del k_sel, v_sel
            except comfy.model_management.OOM_EXCEPTION:
                # Flush PyTorch slabs safely (never unmap VBAR mid-block) and finish via zero-concat streamed attention.
                if oom_fallback_flag is not None:
                    oom_fallback_flag[0] = True
                _reclaim_in_block_vram(device)
                attn_out = _streamed_exact_attention(q_gpu, k_list, v_list, list(range(len(k_list))), device, dtype, prefetch_stream=None)
        else:
            try:
                attn_out = _streamed_exact_attention(q_gpu, k_list, v_list, list(range(len(k_list))), device, dtype, prefetch_stream=prefetch_stream)
            except comfy.model_management.OOM_EXCEPTION:
                _reclaim_in_block_vram(device)
                attn_out = _streamed_exact_attention(q_gpu, k_list, v_list, list(range(len(k_list))), device, dtype, prefetch_stream=None)
        del q_gpu
        _finish_chunk_ffn(block, h, s_v, e_v, attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, mod_segments, device, active_model=model)
        del attn_out

        # Evict oldest video KV chunk once no future query chunk can attend to it.
        evict_pos = v_pos - radius
        if evict_pos >= 0:
            win_k.pop(evict_pos, None)
            win_v.pop(evict_pos, None)

    # Step 3: Finalize prefix chunks from their exact online-softmax LSE over all prefix + video chunks.
    for p in prefix_indices:
        s_p, e_p = chunks[p]
        acc_out, _ = prefix_acc.pop(p)
        attn_out = acc_out.to(device=device, dtype=dtype).squeeze(0).transpose(0, 1).contiguous().reshape(e_p - s_p, -1)
        del acc_out
        _finish_chunk_ffn(block, h, s_p, e_p, attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, mod_segments, device, active_model=model)
        del attn_out
    del prefix_q, prefix_k, prefix_v, prefix_acc, win_q, win_k, win_v
    return h


def _run_chunked_block(block, h, t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, attention_scope, window_chunks, kv_on_cpu, device, dtype, transformer_options, kv_pool=None, peak_live_tracker=None, oom_fallback_flag=None):
    """Run one MiniMax H3 DiTBlock layer-major across all chunks, dropping its KV cache on return."""
    if attention_scope == "window" and video_indices:
        return _run_window_evicting_block(block, h, t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, window_chunks, kv_on_cpu, device, dtype, transformer_options, kv_pool=kv_pool, peak_live_tracker=peak_live_tracker, oom_fallback_flag=oom_fallback_flag)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
    heads = block.attn.heads
    prefetch_stream = kv_pool.prefetch_stream if (kv_on_cpu and kv_pool is not None) else None
    q_chunks = []
    k_chunks = []
    v_chunks = []
    # Pass 1: chunked norm1 + AdaLN + QKV + RoPE -> retain Q/K/V for this single layer only.
    for idx, (s, e) in enumerate(chunks):
        try:
            q_t, k_t, v_t = _project_chunk_qkv(block, h, s, e, shift_msa, scale_msa, mod_segments, layout, model, device, dtype)
        except comfy.model_management.OOM_EXCEPTION:
            _reclaim_in_block_vram(device)
            q_t, k_t, v_t = _project_chunk_qkv(block, h, s, e, shift_msa, scale_msa, mod_segments, layout, model, device, dtype)
        if kv_on_cpu:
            q_chunks.append(_offload_kv_tensor(q_t, kv_pool, ("fq", idx), device))
            k_chunks.append(_offload_kv_tensor(k_t, kv_pool, ("fk", idx), device))
            v_chunks.append(_offload_kv_tensor(v_t, kv_pool, ("fv", idx), device))
            del q_t, k_t, v_t
        else:
            q_chunks.append(q_t)
            k_chunks.append(k_t)
            v_chunks.append(v_t)

    # For GPU full attention, concatenate K and V once (falling back cleanly to streamed attention on OOM).
    k_all_gpu = None
    v_all_gpu = None
    if not kv_on_cpu:
        try:
            k_all_gpu = torch.cat(k_chunks, dim=2)
            v_all_gpu = torch.cat(v_chunks, dim=2)
            k_chunks.clear()
            v_chunks.clear()
        except comfy.model_management.OOM_EXCEPTION:
            k_all_gpu = None
            v_all_gpu = None
            if oom_fallback_flag is not None:
                oom_fallback_flag[0] = True
            _reclaim_in_block_vram(device)

    # Pass 2: chunked exact full attention + out_proj + chunked MLP -> update h[s:e].
    all_indices = list(range(len(chunks)))
    for idx, (s, e) in enumerate(chunks):
        q_gpu = q_chunks[idx].to(device, non_blocking=True)
        q_chunks[idx] = None
        if k_all_gpu is not None:
            try:
                attn_out = optimized_attention(AttentionTensorContainer(q_gpu), AttentionTensorContainer(k_all_gpu), AttentionTensorContainer(v_all_gpu), heads, preferred_attention=block.attn.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options).squeeze(0)
            except comfy.model_management.OOM_EXCEPTION:
                _reclaim_in_block_vram(device)
                attn_out = optimized_attention(AttentionTensorContainer(q_gpu), AttentionTensorContainer(k_all_gpu), AttentionTensorContainer(v_all_gpu), heads, preferred_attention=block.attn.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options).squeeze(0)
        else:
            try:
                attn_out = _streamed_exact_attention(q_gpu, k_chunks, v_chunks, all_indices, device, dtype, prefetch_stream=prefetch_stream)
            except comfy.model_management.OOM_EXCEPTION:
                _reclaim_in_block_vram(device)
                attn_out = _streamed_exact_attention(q_gpu, k_chunks, v_chunks, all_indices, device, dtype, prefetch_stream=None)
        del q_gpu
        _finish_chunk_ffn(block, h, s, e, attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, mod_segments, device, active_model=model)
        del attn_out

    # Explicitly drop this layer's KV buffers before moving to the next layer.
    del q_chunks, k_chunks, v_chunks, k_all_gpu, v_all_gpu
    return h


class LayerMajorH3Wrapper:
    """ComfyUI DIFFUSION_MODEL wrapper executing MiniMaxH3Model layer-major across temporal chunks.

    ponytail: assumes standard MiniMaxH3Model video-audio packed layout (batch size 1);
    falls through untouched for non-H3 models or single-tensor image calls.
    """

    def __init__(self, chunk_frames=61, attention_scope="full", window_chunks=1, kv_storage="auto", offload_hidden="auto"):
        """Store user-selected chunking, attention scope, and KV/hidden storage policies."""
        self.chunk_frames = int(chunk_frames)
        self.attention_scope = str(attention_scope)
        self.window_chunks = int(window_chunks)
        self.kv_storage = str(kv_storage)
        self.offload_hidden = str(offload_hidden)
        self._logged_once = False
        self._active_preview_wrappers = ()
        self._recent_layer_ms = []
        self._pass_in_step = 0
        self._passes_per_step = 1
        self._last_preview_step = None
        self._last_preview_exec = None

    def _begin_forward_timing(self):
        """Advance forward-pass counter within the current denoising step (auto-detects CFG=1 vs CFG>1)."""
        primary = self._active_preview_wrappers[0] if self._active_preview_wrappers else None
        exec_id = getattr(primary, "execution_id", 0) if primary is not None else 0
        cur_step = getattr(primary, "current_step", 0) if primary is not None else 0
        if exec_id != self._last_preview_exec:
            self._last_preview_exec = exec_id
            self._last_preview_step = cur_step
            self._recent_layer_ms = []
            self._pass_in_step = 1
            self._passes_per_step = 1
            return
        if cur_step != self._last_preview_step:
            if self._pass_in_step > 0:
                self._passes_per_step = self._pass_in_step
            self._last_preview_step = cur_step
            self._pass_in_step = 1
            return
        self._pass_in_step += 1
        if self._pass_in_step > self._passes_per_step:
            self._passes_per_step = self._pass_in_step

    def _emit_preview_phase(self, phase, layer_step_ms=None, layer_fraction=None, layer_eta_ms=None):
        """Forward a live layer-progress phase label and timing fields to attached HR Endless Preview wrappers."""
        for preview_wrapper in self._active_preview_wrappers:
            execution_id = getattr(preview_wrapper, "execution_id", 0)
            if not execution_id:
                continue
            current_chunk = getattr(preview_wrapper, "current_chunk", None)
            chunk_idx = current_chunk.get("index") if isinstance(current_chunk, dict) else None
            preview_wrapper.set_phase(execution_id, phase, chunk=chunk_idx, layer_step_ms=layer_step_ms, layer_fraction=layer_fraction, layer_eta_ms=layer_eta_ms)

    def __call__(self, executor, *args, **kwargs):
        """Intercept MiniMaxH3Model._forward and execute DiT blocks layer-major."""
        model = getattr(executor, "class_obj", None)
        x = args[0] if len(args) > 0 else kwargs.get("x")
        if not isinstance(model, h3_model.MiniMaxH3Model) or not isinstance(x, (list, tuple)) or len(x) != 2:
            return executor(*args, **kwargs)
        timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
        context = args[2] if len(args) > 2 else kwargs.get("context")
        transformer_options = args[3] if len(args) > 3 else kwargs.get("transformer_options", {})
        minimax_payload = kwargs.get("minimax_payload")
        denoise_mask = kwargs.get("denoise_mask")
        audio_denoise_mask = kwargs.get("audio_denoise_mask")
        return self._forward_layer_major(model, x, timestep, context, transformer_options, minimax_payload=minimax_payload, denoise_mask=denoise_mask, audio_denoise_mask=audio_denoise_mask)

    def _forward_layer_major(self, model, x, timestep, context, transformer_options, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None):
        """Mirror MiniMaxH3Model._forward while chunking embedding, every DiT block, and FinalLayer."""
        video_x, audio_x = x[0], x[1]
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, model.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = minimax_payload or {}
        device = video_x.device
        dtype = context.dtype
        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = h3_model.PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
        transformer_options["minimax_h3_layout"] = layout

        # Match MiniMaxH3Model._forward timestep and modulation segment construction verbatim.
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio))
        sigma_v = (timestep.flatten()[0] / 1000.0).float()
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - h3_model.time_shift_sigma(sigma_v, shift_v, shift_a))
        vis_aug = float(payload.get("visual_cond_noise_aug", h3_model.VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", h3_model.AUDIO_COND_TIMESTEP))
        seg_t = {"text": t_v, "video": t_v, "audio": t_a, "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug), "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}
        t_pin_v = max(t_v, h3_model.VISUAL_COND_TIMESTEP)
        t_pin_a = max(t_a, h3_model.AUDIO_COND_TIMESTEP)
        video_rows_t = None
        audio_rows_t = None
        if denoise_mask is not None:
            m = h3_model.mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
                if rows_t.unique().numel() == 1:
                    seg_t["video"] = float(rows_t[0])
                else:
                    video_rows_t = rows_t
        if audio_denoise_mask is not None:
            m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
            if not bool((m >= 1.0 - 1e-3).all()):
                sigma_a = 1.0 - t_a
                rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)
                if rows_t.unique().numel() == 1:
                    seg_t["audio"] = float(rows_t[0])
                else:
                    audio_rows_t = rows_t
        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments} | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set()) | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}

        def rows_to_mod_index(rows_t, tag):
            levels = rows_t.unique()
            base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()], dtype=torch.long, device=rows_t.device)
            return base[torch.searchsorted(levels, rows_t)]

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(h3_model._tag_runs(a, b, row_base, text_tags))
            elif kind == "video" and video_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(video_rows_t, h3_model.SEG_TAG[kind])))
            elif kind == "audio" and audio_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(audio_rows_t, h3_model.SEG_TAG[kind])))
            else:
                mod_segments.append((a, b, row_base + h3_model.SEG_TAG[kind]))

        chunks, prefix_indices, video_indices = _build_token_chunks(layout, latent_t, lat_h, lat_w, self.chunk_frames)
        chunk_tokens = max((e - s for s, e in chunks), default=layout.seq_len)
        kv_on_cpu, hidden_on_cpu = _resolve_storage_modes(self.kv_storage, self.offload_hidden, layout, model, dtype, device, chunks=chunks, prefix_indices=prefix_indices, video_indices=video_indices, attention_scope=self.attention_scope, window_chunks=self.window_chunks)
        if not self._logged_once:
            self._logged_once = True
            logging.info("HR Endless Chunk per Layer Patch: seq_len=%d, chunks=%d (%d prefix + %d video), chunk_frames=%d, scope=%s (window=%d), kv=%s, hidden=%s", layout.seq_len, len(chunks), len(prefix_indices), len(video_indices), self.chunk_frames, self.attention_scope, self.window_chunks, "cpu-stream" if kv_on_cpu else "gpu", "cpu" if hidden_on_cpu else "gpu")

        h = _embed_and_pack_chunked(model, video_x, audio_x, context, layout, payload, transformer_options, chunk_tokens, hidden_on_cpu)
        t_emb = model._time_embedding(unique_t, device, dtype)

        # Reuse one pinned CPU KV buffer pool + CUDA H2D prefetch stream across all DiT layers of this forward.
        kv_pool = _PinnedKVPool(device, dtype, model.blocks[0].attn.heads, model.blocks[0].attn.head_dim) if (kv_on_cpu and len(model.blocks) > 0) else None
        # Compute per-layer VRAM breathing room so AIMDO DynamicVRAM never starves chunk KV/attention allocations.
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        inner_dim = (model.blocks[0].attn.heads * model.blocks[0].attn.head_dim) if len(model.blocks) > 0 else model.hidden_size
        single_chunk_kv_bytes = chunk_tokens * inner_dim * elem_bytes
        if self.attention_scope == "window" and video_indices:
            prefix_toks = sum(chunks[p][1] - chunks[p][0] for p in prefix_indices)
            win_toks = min(layout.seq_len, prefix_toks + min(len(video_indices), 2 * max(0, int(self.window_chunks)) + 1) * chunk_tokens)
        else:
            win_toks = layout.seq_len
        gpu_kv_layer_need = int(win_toks * inner_dim * elem_bytes * 4.5) + 1024 * 1024 * 1024
        cpu_kv_layer_need = single_chunk_kv_bytes * 7 + 1024 * 1024 * 1024

        # Preserve ComfyUI's native per-block async prefetch queue across all DiT layers.
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(model.blocks), device, transformer_options)
        total_layers = len(model.blocks)
        kv_label = "CPU-stream KV" if kv_on_cpu else "GPU KV"
        if self._active_preview_wrappers:
            self._begin_forward_timing()
        pass_tag = f" (p{self._pass_in_step}/{self._passes_per_step})" if self._passes_per_step > 1 else ""
        if self._active_preview_wrappers:
            # Show immediate Layer 1/N feedback; include rolling ETA once we have at least one measured layer.
            if self._recent_layer_ms:
                avg_ms = sum(self._recent_layer_ms) / len(self._recent_layer_ms)
                pass_eta_ms = total_layers * avg_ms
                est_step_ms = avg_ms * total_layers * self._passes_per_step
                step_frac = ((self._pass_in_step - 1) * total_layers) / max(1, self._passes_per_step * total_layers)
                init_label = f"Layer 1/{total_layers}{pass_tag} · {len(video_indices)} chunks ({kv_label}) · {avg_ms / 1000.0:.2f}s/L · {total_layers}L ETA {_format_duration_seconds(pass_eta_ms / 1000.0)}"
                self._emit_preview_phase(init_label, layer_step_ms=est_step_ms, layer_fraction=step_frac, layer_eta_ms=pass_eta_ms)
            else:
                self._emit_preview_phase(f"Layer 1/{total_layers}{pass_tag} · {len(video_indices)} chunks ({kv_label})")
        for i, block in enumerate(model.blocks):
            layer_t0 = time.perf_counter()
            # Flush PyTorch slabs and stale non-active models when free VRAM tightens (never unpin active VBAR casts mid-prefetch).
            if device.type == "cuda":
                layer_need = cpu_kv_layer_need if kv_on_cpu else gpu_kv_layer_need
                if comfy.model_management.get_free_memory(device) < layer_need:
                    _reclaim_comfy_vram_cache(device, layer_need, active_model=model, allow_vbar_cleanup=False)
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            oom_fallback_flag = [False]
            h = _run_chunked_block(block, h, t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, self.attention_scope, self.window_chunks, kv_on_cpu, device, dtype, transformer_options, kv_pool=kv_pool, oom_fallback_flag=oom_fallback_flag)
            if oom_fallback_flag[0] and not kv_on_cpu:
                # GPU KV hit VRAM pressure mid-layer and completed via streamed attention; switch remaining layers to CPU-stream KV.
                logging.warning("HR Endless Chunk per Layer Patch: GPU KV hit VRAM pressure at layer %d/%d; switching remaining layers to CPU-stream KV.", i + 1, total_layers)
                kv_on_cpu = True
                kv_label = "CPU-stream KV"
                if kv_pool is None and len(model.blocks) > 0:
                    kv_pool = _PinnedKVPool(device, dtype, model.blocks[0].attn.heads, model.blocks[0].attn.head_dim)
            if self._active_preview_wrappers:
                # Record completed block duration and stream live 50-layer pass ETA + sub-step ETA to preview UI.
                layer_ms = (time.perf_counter() - layer_t0) * 1000.0
                self._recent_layer_ms.append(layer_ms)
                if len(self._recent_layer_ms) > _LAYER_TIMING_WINDOW:
                    self._recent_layer_ms.pop(0)
                avg_ms = sum(self._recent_layer_ms) / len(self._recent_layer_ms)
                completed_layers = i + 1
                remaining_layers = max(0, total_layers - completed_layers)
                pass_eta_ms = remaining_layers * avg_ms
                est_step_ms = avg_ms * total_layers * self._passes_per_step
                step_frac = min(1.0, ((self._pass_in_step - 1) * total_layers + completed_layers) / max(1, self._passes_per_step * total_layers))
                next_layer = min(total_layers, completed_layers + 1)
                layer_label = f"Layer {next_layer}/{total_layers}{pass_tag} · {len(video_indices)} chunks ({kv_label}) · {avg_ms / 1000.0:.2f}s/L · {total_layers}L ETA {_format_duration_seconds(pass_eta_ms / 1000.0)}"
                self._emit_preview_phase(layer_label, layer_step_ms=est_step_ms, layer_fraction=step_frac, layer_eta_ms=pass_eta_ms)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        if kv_pool is not None:
            kv_pool.clear()

        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        video_seg = (va, vb, rows_to_mod_index(video_rows_t, 0) // 3) if video_rows_t is not None else (va, vb, t_row[seg_t["video"]])
        audio_seg = (aa, ab, rows_to_mod_index(audio_rows_t, 0) // 3) if audio_rows_t is not None else (aa, ab, t_row[seg_t["audio"]])
        grids = (h3_model.pdd_grid(model.final_layer.pdd_steps, shift_v), h3_model.pdd_grid(model.final_layer.pdd_steps, shift_a))
        v, a = _final_layer_chunked(model.final_layer, h, t_emb, video_seg, audio_seg, sigma_v, transformer_options.get("sample_sigmas"), grids, chunk_tokens, device)
        del h

        video_out = h3_model.unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, model.latents_dim, model.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = h3_model.unpack_audio(a)
        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]


class _PreviewBridgeWrapper:
    """OUTER_SAMPLE bridge connecting attached HR Endless Sampler Preview wrappers to LayerMajorH3Wrapper."""

    def __init__(self, layer_wrapper):
        """Bind the DIFFUSION_MODEL layer-major wrapper that will emit per-layer phase updates."""
        self.layer_wrapper = layer_wrapper

    def __call__(self, executor, *args, **kwargs):
        """Discover any attached preview wrappers on model_patcher for the duration of this sample call."""
        guider = getattr(executor, "class_obj", None)
        model_patcher = getattr(guider, "model_patcher", None)
        wrappers = ()
        if model_patcher is not None and hasattr(model_patcher, "get_wrappers"):
            found = model_patcher.get_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _PREVIEW_WRAPPER_KEY)
            if found:
                wrappers = tuple(found)
        previous = self.layer_wrapper._active_preview_wrappers
        self.layer_wrapper._active_preview_wrappers = wrappers
        try:
            return executor(*args, **kwargs)
        finally:
            self.layer_wrapper._active_preview_wrappers = previous


class HREndlessChunkPerLayerPatch:
    """ComfyUI MODEL patch node enabling layer-major chunked full/window attention on MiniMax H3."""

    @classmethod
    def INPUT_TYPES(cls):
        """Expose chunk size, attention scope, neighbor window, and KV/hidden storage options."""
        return {
            "required": {
                "model": ("MODEL",),
                "chunk_frames": ("INT", {"default": 61, "min": 1, "max": 100000, "step": 1, "tooltip": "Video frames processed per chunk inside each DiT layer (lower uses less peak activation VRAM; full attention still sees the entire video)."}),
                "attention_scope": (["full", "window"], {"default": "full", "tooltip": "full: exact full-video bidirectional attention across all chunks per layer (mathematically equivalent to unchunked H3). window: prefix (text/refs/audio) plus +/- window_chunks neighbor video chunks (linear O(N) scaling)."}),
                "window_chunks": ("INT", {"default": 1, "min": 0, "max": 10000, "step": 1, "tooltip": "Neighbor video chunks attended on each side when attention_scope is window (1 = prev + current + next)."}),
                "kv_storage": (["auto", "gpu", "cpu"], {"default": "auto", "tooltip": "Where the single active layer's Q/K/V buffers live. gpu uses ComfyUI optimized_attention at full speed; cpu streams from pinned RAM using exact online-softmax FlashAttention for ultra-long 2K runs; auto chooses from free VRAM."}),
                "offload_hidden": (["auto", "gpu", "cpu"], {"default": "auto", "tooltip": "Where inter-layer hidden states live between layers. gpu keeps zero-copy speed; cpu stores them in pinned RAM to minimize VRAM on very long 2K videos; auto chooses from free VRAM."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/unet"
    DESCRIPTION = "Patches a MiniMax H3 model to execute DiT blocks layer-major across temporal chunks while retaining only one layer's KV cache at a time. Works with any ComfyUI sampler, sigma schedule (including Regenerate-2K), LoRA, and Ref2VA conditioning with zero prompt slicing."

    def patch(self, model, chunk_frames=61, attention_scope="full", window_chunks=1, kv_storage="auto", offload_hidden="auto"):
        """Clone the ModelPatcher and attach the layer-major DIFFUSION_MODEL and preview-bridge wrappers."""
        patched = model.clone()
        wrapper = LayerMajorH3Wrapper(chunk_frames=chunk_frames, attention_scope=attention_scope, window_chunks=window_chunks, kv_storage=kv_storage, offload_hidden=offload_hidden)
        bridge = _PreviewBridgeWrapper(wrapper)
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY, wrapper)
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _PREVIEW_BRIDGE_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _PREVIEW_BRIDGE_KEY, bridge)
        return (patched,)
