"""Layer-major chunked full-attention execution for MiniMax H3 video-audio models.

Runs one DiT block across all temporal chunks before moving to the next block,
keeping only a single layer's Q/K/V buffers alive at once. Works as a MODEL
patch so any ComfyUI sampler, sigma schedule, LoRA, or Ref2VA conditioning runs
unchanged with zero prompt slicing or overlap stitching.
"""

import logging
import math
import time

import torch
import torch.nn.functional as F

import comfy.float
import comfy.ldm.common_dit
import comfy.ldm.minimax.model as h3_model
import comfy.memory_management
import comfy.model_management
import comfy.model_prefetch
import comfy.patcher_extension
import comfy.utils
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.quant_ops import QuantizedTensor
from .endless_attention import _HANDLED_BY_LAYER_MAJOR_KEY, get_active_engine
from .triton_kv_int8 import TritonSageFullKVBuilder, can_use_triton_kv_int8, can_use_triton_kv_int8_spec, triton_blend_ref_local_full_cache, triton_flash_attn_int8_chunks, triton_quantize_k_int8, triton_quantize_v_fp8


# Default ~4 GiB GPU workspace headroom used only when kv_storage or offload_hidden is "auto".
_AUTO_VRAM_HEADROOM_BYTES = 4 * 1024 * 1024 * 1024
_WRAPPER_KEY = "hr_endless_chunk_per_layer_patch"
_PREVIEW_BRIDGE_KEY = "hr_endless_chunk_per_layer_preview"
_PREVIEW_WRAPPER_KEY = "hr_endless_sampler_preview"
_LAYER_TIMING_WINDOW = 8
# Row slice sizes for int8 KV quant/dequant precision modes (H3 56x128: 4096 rows ~= 112 MiB fp32, 16384 ~= 448 MiB).
_KV_DEQUANT_ROW_STEP = {"bf16_inplace": 4096, "fp32_lowmem": 4096, "fp32_fast": 16384}
# Minimum fp16 scale floor: 1e-5 is strictly representable in float16 (avoids 0.0 underflow -> NaN on silent rows).
_KV_FP16_SCALE_MIN = 1e-5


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
    """Run exact SDPA returning (output [1, H, Sq, D] fp32, logsumexp [1, H, Sq] fp32)."""
    if q.is_cuda:
        # FlashAttention natively returns exact (out, lse) for fp16/bf16; efficient attention handles fp32 too.
        if q.dtype in (torch.float16, torch.bfloat16) and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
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


def _quantize_kv_int8(t, dequant_precision="bf16_inplace"):
    """Quantize [1, H, rows, D] K/V tensor to per-token int8 codes + fp16 scales with bounded transient VRAM."""
    b, h, rows, d = t.shape
    step = _KV_DEQUANT_ROW_STEP.get(dequant_precision, 4096)
    codes = torch.empty(t.shape, device=t.device, dtype=torch.int8)
    scales = torch.empty((b, h, rows, 1), device=t.device, dtype=torch.float16)
    # Quantize in row slices using in-place ops so peak scratch stays bounded even on huge chunks.
    for s in range(0, rows, step):
        e = min(s + step, rows)
        sl = t[:, :, s:e]
        sc = sl.abs().amax(dim=-1, keepdim=True)
        sc.div_(127.0).clamp_min_(_KV_FP16_SCALE_MIN)
        sc16 = sc.to(torch.float16)
        del sc
        scales[:, :, s:e].copy_(sc16)
        if dequant_precision == "bf16_inplace":
            # Lowest scratch (~56 MiB per 4096 rows on H3): divide and round directly in model dtype.
            buf = sl.div(sc16.to(sl.dtype))
            buf.round_().clamp_(-127.0, 127.0)
            codes[:, :, s:e].copy_(buf)
            del buf, sc16
        else:
            # Exact fp32 quant math on a single reused slice buffer (~112 MiB lowmem / ~448 MiB fast on H3).
            buf = sl.to(torch.float32)
            buf.div_(sc16.to(torch.float32)).round_().clamp_(-127.0, 127.0)
            codes[:, :, s:e].copy_(buf)
            del buf, sc16
    return codes, scales


def _dequantize_kv_int8_into(out_slice, codes, scales, dtype, dequant_precision="bf16_inplace"):
    """Dequantize int8 codes+scales directly into pre-allocated out_slice without chained temporaries."""
    if dequant_precision == "bf16_inplace":
        # Cast int8 straight into destination buffer and scale in-place (~0 extra VRAM beyond tiny scale tensor).
        out_slice.copy_(codes)
        out_slice.mul_(scales.to(dtype))
        return
    # Row-sliced exact fp32 dequant: single temporary buf copied directly back into dtype destination slice.
    rows = codes.shape[2]
    step = _KV_DEQUANT_ROW_STEP.get(dequant_precision, 4096)
    for s in range(0, rows, step):
        e = min(s + step, rows)
        buf = codes[:, :, s:e].to(torch.float32)
        buf.mul_(scales[:, :, s:e].to(torch.float32))
        out_slice[:, :, s:e].copy_(buf)
        del buf


def _dequantize_kv_int8(codes, scales, dtype, dequant_precision="bf16_inplace"):
    """Restore a single int8 (codes, scales) chunk to model dtype on codes.device."""
    out = torch.empty(codes.shape, device=codes.device, dtype=dtype)
    _dequantize_kv_int8_into(out, codes, scales, dtype, dequant_precision)
    return out


def _dequantize_kv_int8_chunks(chunk_pairs, dtype, dequant_precision="bf16_inplace"):
    """Dequantize a sequence of int8 (codes, scales) chunks directly into one output buffer with no intermediate cat."""
    b, h, _, d = chunk_pairs[0][0].shape
    dev = chunk_pairs[0][0].device
    total_rows = sum(c.shape[2] for c, _ in chunk_pairs)
    out = torch.empty((b, h, total_rows, d), device=dev, dtype=dtype)
    pos = 0
    for codes, scales in chunk_pairs:
        n = codes.shape[2]
        _dequantize_kv_int8_into(out[:, :, pos:pos + n], codes, scales, dtype, dequant_precision)
        pos += n
    return out


def _copy_to_cpu_pinned(t, pin_cpu):
    """Allocate a CPU tensor (optionally pinned) and synchronously copy t onto it."""
    dst = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=pin_cpu)
    dst.copy_(t, non_blocking=False)
    return dst


def _streamed_exact_attention(q_gpu, k_chunks, v_chunks, kv_indices, device, out_dtype, kv_dequant_precision="triton_fused"):
    """Exact online-softmax FlashAttention across streamed K/V chunks with O(1 chunk) VRAM."""
    if kv_dequant_precision == "triton_fused" and kv_indices and isinstance(v_chunks[kv_indices[0]], tuple) and len(v_chunks[kv_indices[0]]) == 3 and can_use_triton_kv_int8(q_gpu):
        # SageAttention2-style INT8-K + FP8-VT Tensor Core FlashAttention (~1.6x faster than PyTorch FA2 bf16).
        return triton_flash_attn_int8_chunks(q_gpu, k_chunks, v_chunks, kv_indices, device, out_dtype)
    acc_out = None
    acc_lse = None
    for j in kv_indices:
        k_j = k_chunks[j]
        v_j = v_chunks[j]
        if isinstance(k_j, tuple):
            # Transfer and dequantize K first, then free K int8 transfer buffers before allocating V.
            kc_gpu = k_j[0].to(device, non_blocking=True)
            ks_gpu = k_j[1].to(device, non_blocking=True)
            k_j = _dequantize_kv_int8(kc_gpu, ks_gpu, out_dtype, kv_dequant_precision)
            del kc_gpu, ks_gpu
            vc_gpu = v_j[0].to(device, non_blocking=True)
            vs_gpu = v_j[1].to(device, non_blocking=True)
            v_j = _dequantize_kv_int8(vc_gpu, vs_gpu, out_dtype, kv_dequant_precision)
            del vc_gpu, vs_gpu
        else:
            k_j = k_j.to(device, non_blocking=True)
            v_j = v_j.to(device, non_blocking=True)
        o_j, lse_j = _sdpa_with_lse(q_gpu, k_j, v_j)
        del k_j, v_j
        if acc_out is None:
            acc_out = o_j
            acc_lse = lse_j
        else:
            # Exact numerically stable log-sum-exp merge in-place (avoids two extra fp32 chunk intermediates).
            new_lse = torch.logaddexp(acc_lse, lse_j)
            acc_out.mul_(torch.exp(acc_lse - new_lse).unsqueeze(-1))
            o_j.mul_(torch.exp(lse_j - new_lse).unsqueeze(-1))
            acc_out.add_(o_j)
            del o_j, lse_j
            acc_lse = new_lse
    # [1, H, Sq, D] -> [Sq, H * D]
    return acc_out.to(out_dtype).squeeze(0).transpose(0, 1).contiguous().reshape(q_gpu.shape[2], -1)


def _parse_window_chunks(window_chunks):
    """Parse a comma-separated window_chunks spec into (fixed_video_indices, past_relative_offsets)."""
    if isinstance(window_chunks, (list, tuple)):
        tokens = [str(item).strip() for item in window_chunks]
    else:
        tokens = [part.strip() for part in str(window_chunks).split(",")]
    fixed_indices = []
    past_offsets = []
    for tok in tokens:
        if not tok:
            continue
        # Accept optional leading '-' (relative past offset) or unsigned digits (fixed 0-based video chunk index).
        digits = tok[1:] if tok.startswith("-") else tok
        if not digits.isdigit():
            raise ValueError(f"Invalid window_chunks entry '{tok}': expected comma-separated integers like '0,-2,-1'")
        val = int(tok)
        if val < 0:
            past_offsets.append(val)
        else:
            fixed_indices.append(val)
    return fixed_indices, past_offsets


def _select_kv_indices(chunk_idx, prefix_indices, video_indices, attention_scope, window_chunks, prefix_full_attention=False):
    """Return KV chunk indices attended by query chunk_idx under full or comma-list window scope."""
    total_chunks = len(prefix_indices) + len(video_indices)
    if attention_scope != "window" or not video_indices:
        return list(range(total_chunks))
    fixed_indices, past_offsets = _parse_window_chunks(window_chunks)
    num_video = len(video_indices)
    if chunk_idx < len(prefix_indices):
        if prefix_full_attention:
            return list(range(total_chunks))
        # Restrict prefix chunks (text/refs/audio) to prefix + listed fixed video chunks.
        selected_prefix_video = sorted({k for k in fixed_indices if 0 <= k < num_video})
        return list(prefix_indices) + [video_indices[k] for k in selected_prefix_video]
    v_pos = chunk_idx - len(prefix_indices)
    # Always include the current video chunk itself alongside valid fixed and past-relative chunks.
    selected = {v_pos}
    for k in fixed_indices:
        if 0 <= k < num_video:
            selected.add(k)
    for off in past_offsets:
        target = v_pos + off
        if 0 <= target < num_video:
            selected.add(target)
    return list(prefix_indices) + [video_indices[k] for k in sorted(selected)]


def _resolve_storage_modes(kv_storage, offload_hidden, kv_dtype, layout, model, dtype, device):
    """Resolve 'auto' storage choices against live free VRAM without imposing any hard caps."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    hidden_bytes = layout.seq_len * model.hidden_size * elem_bytes
    inner = model.blocks[0].attn.heads * model.blocks[0].attn.head_dim
    # Single-layer Q + K + V buffer footprint (Q stays model dtype; int8 halves K and V storage).
    kv_bytes = layout.seq_len * inner * elem_bytes * (2 if kv_dtype == "int8" else 3)
    free_vram = comfy.model_management.get_free_memory(device) if device.type == "cuda" else 0
    if offload_hidden == "auto":
        hidden_on_cpu = device.type == "cuda" and (free_vram < hidden_bytes + _AUTO_VRAM_HEADROOM_BYTES)
    else:
        hidden_on_cpu = offload_hidden == "cpu"
    remaining_vram = free_vram - (0 if hidden_on_cpu else hidden_bytes)
    if kv_storage == "auto":
        # GPU fast path materializes K/V for attention (~1.5x peak of Q+K+V); otherwise stream from pinned CPU RAM.
        kv_on_cpu = device.type == "cuda" and (remaining_vram < int(kv_bytes * 1.5) + _AUTO_VRAM_HEADROOM_BYTES)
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


def _dequant_sage_slice(k_entry, v_entry, start, stop, device, dtype):
    """Dequantize token slice [start, stop) from a 64-tile INT8-K + FP8-VT cache into model dtype on device."""
    k_codes, k_scales = k_entry
    vt_codes, v_scales = v_entry[0], v_entry[1]
    tok_idx = torch.arange(int(start), int(stop), device=k_codes.device, dtype=torch.long)
    tile_idx = torch.div(tok_idx, 64, rounding_mode="floor")
    k_slice = k_codes[:, :, int(start):int(stop)].to(device, non_blocking=True).to(torch.float32)
    ks = k_scales[:, :, tile_idx].to(device, non_blocking=True).unsqueeze(-1)
    k_f = (k_slice * ks).to(dtype).contiguous()
    del k_slice, ks
    v_slice = vt_codes[:, :, :, int(start):int(stop)].to(device, non_blocking=True).to(torch.float32).transpose(-2, -1)
    vs = v_scales[:, :, tile_idx].to(device, non_blocking=True).unsqueeze(-1)
    v_f = (v_slice * vs).to(dtype).contiguous()
    del v_slice, vs
    return k_f, v_f


def _extract_chunk_kv_slice(k_entry, v_entry, local_start, local_stop, device, dtype, kv_dequant_precision):
    """Extract and dequantize local token slice [local_start, local_stop) from one KV chunk entry onto device."""
    if isinstance(k_entry, tuple):
        if isinstance(v_entry, tuple) and len(v_entry) == 3:
            return _dequant_sage_slice(k_entry, v_entry, local_start, local_stop, device, dtype)
        kc = k_entry[0][:, :, int(local_start):int(local_stop)].to(device, non_blocking=True)
        ks = k_entry[1][:, :, int(local_start):int(local_stop)].to(device, non_blocking=True)
        k_f = _dequantize_kv_int8(kc, ks, dtype, kv_dequant_precision)
        del kc, ks
        vc = v_entry[0][:, :, int(local_start):int(local_stop)].to(device, non_blocking=True)
        vs = v_entry[1][:, :, int(local_start):int(local_stop)].to(device, non_blocking=True)
        v_f = _dequantize_kv_int8(vc, vs, dtype, kv_dequant_precision)
        del vc, vs
        return k_f, v_f
    k_f = k_entry[:, :, int(local_start):int(local_stop)].to(device, non_blocking=True).contiguous()
    v_f = v_entry[:, :, int(local_start):int(local_stop)].to(device, non_blocking=True).contiguous()
    return k_f, v_f


def _merge_lse_step(acc_out, acc_lse, o_j, lse_j):
    """Merge one exact SDPA (output, logsumexp) step into running (acc_out, acc_lse) in-place."""
    if acc_out is None:
        return o_j, lse_j
    new_lse = torch.logaddexp(acc_lse, lse_j)
    acc_out.mul_(torch.exp(acc_lse - new_lse).unsqueeze(-1))
    o_j.mul_(torch.exp(lse_j - new_lse).unsqueeze(-1))
    acc_out.add_(o_j)
    del o_j, lse_j
    return acc_out, new_lse


def _blend_chunk_ref_local_mix(attn_out, q_gpu, layout, chunk_start, chunk_stop, chunk_idx, prefix_indices, k_chunks, v_chunks, k_all_gpu, v_all_gpu, use_full_gpu_cat, use_full_triton_sage, heads, preferred_attention, transformer_options, kv_dequant_precision, device, dtype, endless_engine):
    """Blend per-frame [prefix + current_frame] detail attention into a video chunk's attn_out."""
    mix = endless_engine.config.ref_local_mix
    info = endless_engine.video_grid_info(layout)
    if mix == 0.0 or info is None:
        return attn_out
    va, vb, latent_t, _, _, frame_rows = info
    if latent_t <= 1:
        return attn_out
    lo = max(va, int(chunk_start))
    hi = min(vb, int(chunk_stop))
    if lo >= hi:
        return attn_out
    # Fast fused SM89 INT8-K + FP8-VT single-launch path for full contiguous Triton cache (zero dequant, zero extra output buffer).
    chunk_len = int(chunk_stop) - int(chunk_start)
    if use_full_triton_sage and can_use_triton_kv_int8(q_gpu) and int(chunk_start) >= va and int(chunk_stop) <= vb and (chunk_len % frame_rows == 0):
        n_frames = chunk_len // frame_rows
        return triton_blend_ref_local_full_cache(attn_out, q_gpu, k_chunks[0], v_chunks[0], va, int(chunk_start), frame_rows, n_frames, mix)
    out_2d = attn_out.clone()
    keep = 1.0 - mix
    first_frame = (lo - va) // frame_rows
    last_frame = (hi - va + frame_rows - 1) // frame_rows
    # Process one video latent frame at a time so local-detail VRAM stays O(1 frame + prefix slice).
    for f_idx in range(first_frame, min(last_frame, latent_t)):
        f0 = va + f_idx * frame_rows
        f1 = f0 + frame_rows
        if f0 < int(chunk_start) or f1 > int(chunk_stop):
            continue
        r0 = f0 - int(chunk_start)
        r1 = f1 - int(chunk_start)
        q_f = q_gpu[:, :, r0:r1].contiguous()
        if use_full_gpu_cat:
            if va > 0:
                k_loc = torch.cat((k_all_gpu[:, :, :va], k_all_gpu[:, :, f0:f1]), dim=2)
                v_loc = torch.cat((v_all_gpu[:, :, :va], v_all_gpu[:, :, f0:f1]), dim=2)
            else:
                k_loc = k_all_gpu[:, :, f0:f1]
                v_loc = v_all_gpu[:, :, f0:f1]
            loc_f = optimized_attention(AttentionTensorContainer(q_f), AttentionTensorContainer(k_loc), AttentionTensorContainer(v_loc), heads, preferred_attention=preferred_attention, mask=None, skip_reshape=True, transformer_options=transformer_options).squeeze(0)
            del k_loc, v_loc
        elif use_full_triton_sage:
            # Stream contiguous prefix [0..va) in 4096-token slices + exact frame [f0..f1) via exact online softmax.
            acc_out = None
            acc_lse = None
            pos = 0
            while pos < va:
                end_p = min(pos + 4096, va)
                k_p, v_p = _dequant_sage_slice(k_chunks[0], v_chunks[0], pos, end_p, device, dtype)
                o_p, lse_p = _sdpa_with_lse(q_f, k_p, v_p)
                del k_p, v_p
                acc_out, acc_lse = _merge_lse_step(acc_out, acc_lse, o_p, lse_p)
                pos = end_p
            k_f, v_f = _dequant_sage_slice(k_chunks[0], v_chunks[0], f0, f1, device, dtype)
            o_f, lse_f = _sdpa_with_lse(q_f, k_f, v_f)
            del k_f, v_f
            acc_out, acc_lse = _merge_lse_step(acc_out, acc_lse, o_f, lse_f)
            loc_f = acc_out.to(dtype).squeeze(0).transpose(0, 1).contiguous().reshape(frame_rows, -1)
            del acc_out, acc_lse
        else:
            # Stream prefix chunks + the single current video frame via exact online softmax.
            acc_out = None
            acc_lse = None
            for p_idx in prefix_indices:
                k_p, v_p = _extract_chunk_kv_slice(k_chunks[p_idx], v_chunks[p_idx], 0, k_chunks[p_idx][0].shape[2] if isinstance(k_chunks[p_idx], tuple) else k_chunks[p_idx].shape[2], device, dtype, kv_dequant_precision)
                o_p, lse_p = _sdpa_with_lse(q_f, k_p, v_p)
                del k_p, v_p
                acc_out, acc_lse = _merge_lse_step(acc_out, acc_lse, o_p, lse_p)
            k_f, v_f = _extract_chunk_kv_slice(k_chunks[chunk_idx], v_chunks[chunk_idx], r0, r1, device, dtype, kv_dequant_precision)
            o_f, lse_f = _sdpa_with_lse(q_f, k_f, v_f)
            del k_f, v_f
            acc_out, acc_lse = _merge_lse_step(acc_out, acc_lse, o_f, lse_f)
            loc_f = acc_out.to(dtype).squeeze(0).transpose(0, 1).contiguous().reshape(frame_rows, -1)
            del acc_out, acc_lse
        out_2d[r0:r1].mul_(keep).add_(loc_f, alpha=mix)
        del q_f, loc_f
    return out_2d


def _freeze_block_offloaded_prefetches(block, dtype, device):
    """Apply lowvram LoRA patches ONCE per offloaded BF16 submodule before chunked execution.

    ComfyUI's resolve_cast_module_with_vbar leaves prefetch['resident']=False when a streamed
    block spills out of VBAR (signature is None). For plain BF16 weights, to_dequant() is a
    zero-copy no-op returning the raw xfer_dest view, and LoRA's calculate_weight mutates that
    buffer in-place (weight += lora_diff) on every chunk call — accumulating N*LoRA across N
    chunks. Resolving once per block into s._v_weight with resident=True fixes the corruption
    and avoids N-1 redundant LoRA matmuls per block.
    """
    frozen = []
    for sub in block.modules():
        prefetch = getattr(sub, "_prefetch", None)
        if not isinstance(prefetch, dict) or prefetch.get("resident", False) or prefetch.get("signature") is not None:
            continue
        w_fn = getattr(sub, "weight_lowvram_function", None)
        b_fn = getattr(sub, "bias_lowvram_function", None)
        if w_fn is None and b_fn is None:
            continue
        xfer_dest = prefetch.get("xfer_dest")
        cast_geometry = prefetch.get("cast_geometry")
        if xfer_dest is None or cast_geometry is None:
            continue
        # Mirror resolve_cast_module_with_vbar's cast_dest handling when pre-cast dtype differs.
        if prefetch.get("needs_cast", False):
            cast_dest = prefetch.get("cast_dest")
            if cast_dest is None:
                cast_dest = torch.empty((comfy.memory_management.vram_aligned_size(cast_geometry),), dtype=torch.uint8, device=device)
            for pre_cast, post_cast in zip(comfy.memory_management.interpret_gathered_like([sub.weight, sub.bias], xfer_dest), comfy.memory_management.interpret_gathered_like(cast_geometry, cast_dest)):
                if post_cast is not None:
                    post_cast.copy_(pre_cast)
            xfer_dest = cast_dest
        params = comfy.memory_management.interpret_gathered_like(cast_geometry, xfer_dest)
        weight = params[0]
        bias = params[1]
        # QuantizedTensor weights dequantize into a fresh tensor per call and rely on ComfyUI's quant path.
        if isinstance(weight, QuantizedTensor):
            continue
        # Apply each lowvram patch once into the block's prefetched buffer, matching ComfyUI rounding semantics.
        if weight is not None and w_fn is not None:
            w_patched = w_fn(weight.to(dtype=dtype))
            if w_patched.dtype != weight.dtype:
                w_patched = comfy.float.stochastic_rounding(w_patched, weight.dtype, seed=comfy.utils.string_to_seed(sub.seed_key))
            if w_patched.data_ptr() != weight.data_ptr():
                weight.copy_(w_patched)
        if bias is not None and b_fn is not None:
            b_patched = b_fn(bias.to(dtype=dtype))
            if b_patched.dtype != bias.dtype:
                b_patched = comfy.float.stochastic_rounding(b_patched, bias.dtype, seed=comfy.utils.string_to_seed(sub.seed_key))
            if b_patched.data_ptr() != bias.data_ptr():
                bias.copy_(b_patched)
        # Snapshot prior temporary view attributes so _release_block_offloaded_prefetches leaves zero dangling refs.
        frozen.append((sub, hasattr(sub, "_v_weight"), getattr(sub, "_v_weight", None), hasattr(sub, "_v_bias"), getattr(sub, "_v_bias", None), prefetch))
        sub._v_weight = weight
        sub._v_bias = bias
        prefetch["resident"] = True
    return frozen


def _release_block_offloaded_prefetches(frozen):
    """Restore temporary _v_weight/_v_bias views and resident flags before prefetch_queue_pop frees xfer_dest."""
    for sub, had_w, prev_w, had_b, prev_b, prefetch in frozen:
        if had_w:
            sub._v_weight = prev_w
        elif hasattr(sub, "_v_weight"):
            delattr(sub, "_v_weight")
        if had_b:
            sub._v_bias = prev_b
        elif hasattr(sub, "_v_bias"):
            delattr(sub, "_v_bias")
        prefetch["resident"] = False


def _run_chunked_block(block, h, t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, attention_scope, window_chunks, prefix_full_attention, kv_on_cpu, kv_dtype, kv_dequant_precision, device, dtype, transformer_options, endless_engine=None, sigma_v=None, block_index=None):
    """Run one MiniMax H3 DiTBlock layer-major across all chunks, dropping its KV cache on return."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
    heads = block.attn.heads
    head_dim = block.attn.head_dim
    inner = heads * head_dim
    pin_cpu = kv_on_cpu and device.type == "cuda"
    active_engine = endless_engine.resolve_for_layer(sigma_v, block_index) if endless_engine is not None else None
    attn_active = active_engine is not None
    if attn_active:
        active_engine.log_active_once("layer-major", layout.seq_len)
    # In GPU full-attention triton_fused mode, stream Pass 1 directly into one contiguous INT8-K / FP8-VT buffer
    # so Pass 2 executes 1-shot FlashAttention per query chunk with ZERO fp32 acc buffer (-565 MiB VRAM) and 2.7x speed.
    use_full_triton_sage = (not kv_on_cpu) and (attention_scope == "full") and (kv_dtype == "int8") and (kv_dequant_precision == "triton_fused") and can_use_triton_kv_int8_spec(device, dtype, head_dim)
    sage_full_builder = TritonSageFullKVBuilder(h.shape[0], heads, head_dim, device) if use_full_triton_sage else None
    q_chunks = []
    k_chunks = []
    v_chunks = []
    # Pass 1: chunked norm1 + AdaLN + QKV + RoPE -> retain Q/K/V for this single layer only.
    for s, e in chunks:
        x_c = h[s:e].to(device, non_blocking=True)
        segs_c = _slice_mod_segments(mod_segments, s, e)
        h_norm = h3_model._mod_scale_shift(block.norm1(x_c), shift_msa, scale_msa, segs_c)
        del x_c
        q, k, v = block.attn.qkv_proj(h_norm).split(inner, dim=-1)
        del h_norm
        if attn_active and active_engine.needs_spatial_rope_boost():
            rope_c = active_engine.compute_rope_rotation_table(model, layout, device, dtype, start=s, stop=e)
        else:
            rope_c = h3_model.rope_rotation_table(model.rope_freqs(layout.position_ids[s:e], device), dtype)
        q, k = _apply_rms_and_rope_inplace(q, k, rope_c, block.attn, device)
        del rope_c
        v = v.view(e - s, heads, head_dim)
        # Store [1, H, chunk_len, D] contiguous so GPU optimized_attention and FlashAttention consume directly.
        q_t = q.transpose(0, 1).unsqueeze(0).contiguous()
        k_t = k.transpose(0, 1).unsqueeze(0).contiguous()
        v_t = v.transpose(0, 1).unsqueeze(0).contiguous()
        del q, k, v
        if attn_active:
            q_t = active_engine.scale_queries(q_t, layout.seq_len)
            k_t = active_engine.scale_keys_for_slice(k_t, layout, s, e)
        if use_full_triton_sage:
            sage_full_builder.append(k_t, v_t)
            del k_t, v_t
            q_chunks.append(q_t)
        elif kv_dtype == "int8":
            if kv_dequant_precision == "triton_fused" and can_use_triton_kv_int8(k_t):
                # SageAttention2-style 1-byte KV: block-int8 K + 64-aligned transposed FP8 V for native 2x Tensor Cores.
                k_codes, k_scales = triton_quantize_k_int8(k_t)
                del k_t
                vt_codes, v_scales, v_sk = triton_quantize_v_fp8(v_t)
                del v_t
                if kv_on_cpu:
                    q_chunks.append(_copy_to_cpu_pinned(q_t, pin_cpu))
                    k_chunks.append((_copy_to_cpu_pinned(k_codes, pin_cpu), _copy_to_cpu_pinned(k_scales, pin_cpu)))
                    v_chunks.append((_copy_to_cpu_pinned(vt_codes, pin_cpu), _copy_to_cpu_pinned(v_scales, pin_cpu), v_sk))
                    del q_t, k_codes, k_scales, vt_codes, v_scales
                else:
                    q_chunks.append(q_t)
                    k_chunks.append((k_codes, k_scales))
                    v_chunks.append((vt_codes, v_scales, v_sk))
            else:
                # Per-token int8 codes + fp16 scales for PyTorch dequant modes (or GPUs below SM89).
                k_codes, k_scales = _quantize_kv_int8(k_t, kv_dequant_precision)
                del k_t
                v_codes, v_scales = _quantize_kv_int8(v_t, kv_dequant_precision)
                del v_t
                if kv_on_cpu:
                    q_chunks.append(_copy_to_cpu_pinned(q_t, pin_cpu))
                    k_chunks.append((_copy_to_cpu_pinned(k_codes, pin_cpu), _copy_to_cpu_pinned(k_scales, pin_cpu)))
                    v_chunks.append((_copy_to_cpu_pinned(v_codes, pin_cpu), _copy_to_cpu_pinned(v_scales, pin_cpu)))
                    del q_t, k_codes, k_scales, v_codes, v_scales
                else:
                    q_chunks.append(q_t)
                    k_chunks.append((k_codes, k_scales))
                    v_chunks.append((v_codes, v_scales))
        elif kv_on_cpu:
            q_chunks.append(_copy_to_cpu_pinned(q_t, pin_cpu))
            k_chunks.append(_copy_to_cpu_pinned(k_t, pin_cpu))
            v_chunks.append(_copy_to_cpu_pinned(v_t, pin_cpu))
            del q_t, k_t, v_t
        else:
            q_chunks.append(q_t)
            k_chunks.append(k_t)
            v_chunks.append(v_t)

    # Single-shot GPU cat is only used for bf16 full attention (where k_chunks/v_chunks can be cleared before SDPA).
    # Window mode and int8 stream 1 chunk at a time (or 1-shot contiguous full Sage cache) to avoid duplicating K/V.
    if use_full_triton_sage:
        k_full_sage, v_full_sage = sage_full_builder.finish()
        k_chunks = [k_full_sage]
        v_chunks = [v_full_sage]
        del sage_full_builder
    use_full_gpu_cat = (not kv_on_cpu) and (attention_scope == "full") and (kv_dtype != "int8")
    k_all_gpu = None
    v_all_gpu = None
    if use_full_gpu_cat:
        k_all_gpu = torch.cat(k_chunks, dim=2)
        k_chunks.clear()
        v_all_gpu = torch.cat(v_chunks, dim=2)
        v_chunks.clear()

    # Pass 2: chunked attention (exact full or bidirectional window) + out_proj + chunked MLP -> update h[s:e].
    for idx, (s, e) in enumerate(chunks):
        q_gpu = q_chunks[idx].to(device, non_blocking=True)
        q_chunks[idx] = None
        if use_full_gpu_cat:
            # Delegate bf16 full attention to ComfyUI's native optimized_attention (SageAttention / FlashAttention / SDPA).
            attn_out = optimized_attention(AttentionTensorContainer(q_gpu), AttentionTensorContainer(k_all_gpu), AttentionTensorContainer(v_all_gpu), heads, preferred_attention=block.attn.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options).squeeze(0)
        elif use_full_triton_sage:
            # 1-shot contiguous INT8-K + FP8-VT full attention (zero fp32 acc buffer, single kernel launch).
            attn_out = _streamed_exact_attention(q_gpu, k_chunks, v_chunks, [0], device, dtype, kv_dequant_precision)
        else:
            # Stream 1 K/V chunk at a time (zero full-window copy; keeps int8 compressed on GPU or pinned CPU RAM).
            kv_indices = _select_kv_indices(idx, prefix_indices, video_indices, attention_scope, window_chunks, prefix_full_attention=prefix_full_attention)
            attn_out = _streamed_exact_attention(q_gpu, k_chunks, v_chunks, kv_indices, device, dtype, kv_dequant_precision)
        if attn_active:
            if active_engine.config.ref_local_mix != 0.0:
                attn_out = _blend_chunk_ref_local_mix(attn_out, q_gpu, layout, s, e, idx, prefix_indices, k_chunks, v_chunks, k_all_gpu, v_all_gpu, use_full_gpu_cat, use_full_triton_sage, heads, block.attn.comfy_attention, transformer_options, kv_dequant_precision, device, dtype, active_engine)
            if active_engine.config.detail_highpass != 0.0:
                attn_out = active_engine.apply_video_spatial_highpass(attn_out, layout, s, e)
        del q_gpu
        segs_c = _slice_mod_segments(mod_segments, s, e)
        x_c = h[s:e].to(device, non_blocking=True)
        if x_c.data_ptr() == h.data_ptr() or x_c.device == h.device:
            x_c = x_c.clone()
        x_c = h3_model._mod_gate(x_c, gate_msa, block.attn.out_proj(attn_out), segs_c)
        del attn_out
        h2_c = h3_model._mod_scale_shift(block.norm2(x_c), shift_mlp, scale_mlp, segs_c)
        x_c = h3_model._mod_gate(x_c, gate_mlp, block.mlp(h2_c), segs_c)
        del h2_c
        h[s:e].copy_(x_c)
        del x_c

    # Explicitly drop this layer's KV buffers before moving to the next layer.
    del q_chunks, k_chunks, v_chunks, k_all_gpu, v_all_gpu
    return h


class LayerMajorH3Wrapper:
    """ComfyUI DIFFUSION_MODEL wrapper executing MiniMaxH3Model layer-major across temporal chunks.

    ponytail: assumes standard MiniMaxH3Model video-audio packed layout (batch size 1);
    falls through untouched for non-H3 models or single-tensor image calls.
    """

    def __init__(self, chunk_frames=61, attention_scope="full", window_chunks="0,-2,-1", kv_storage="auto", offload_hidden="auto", kv_dtype="bf16", kv_dequant_precision="triton_fused", prefix_full_attention=False):
        """Store user-selected chunking, attention scope, and KV/hidden storage policies."""
        self.chunk_frames = int(chunk_frames)
        self.attention_scope = str(attention_scope)
        self.window_chunks = str(window_chunks)
        self.kv_storage = str(kv_storage)
        self.offload_hidden = str(offload_hidden)
        self.kv_dtype = str(kv_dtype)
        self.kv_dequant_precision = str(kv_dequant_precision)
        self.prefix_full_attention = bool(prefix_full_attention)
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
        kv_on_cpu, hidden_on_cpu = _resolve_storage_modes(self.kv_storage, self.offload_hidden, self.kv_dtype, layout, model, dtype, device)
        if not self._logged_once:
            self._logged_once = True
            logging.info("HR Endless Chunk per Layer Patch: seq_len=%d, chunks=%d (%d prefix + %d video), chunk_frames=%d, scope=%s (window=%s, prefix_full=%s), kv=%s, kv_dtype=%s, kv_dequant=%s, hidden=%s", layout.seq_len, len(chunks), len(prefix_indices), len(video_indices), self.chunk_frames, self.attention_scope, self.window_chunks, self.prefix_full_attention, "cpu-stream" if kv_on_cpu else "gpu", self.kv_dtype, self.kv_dequant_precision, "cpu" if hidden_on_cpu else "gpu")

        h = _embed_and_pack_chunked(model, video_x, audio_x, context, layout, payload, transformer_options, chunk_tokens, hidden_on_cpu)
        t_emb = model._time_embedding(unique_t, device, dtype)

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
        if self._active_preview_wrappers and device.type == "cuda":
            # Flush prior embedding kernels so layer 0 timing reflects real GPU work instead of async enqueue time.
            torch.cuda.synchronize(device)
        endless_engine = get_active_engine(transformer_options)
        prev_handled_flag = transformer_options.get(_HANDLED_BY_LAYER_MAJOR_KEY)
        # Prevent native optimized_attention_override from double-applying when LayerMajorH3Wrapper owns the blocks.
        transformer_options[_HANDLED_BY_LAYER_MAJOR_KEY] = True
        for i, block in enumerate(model.blocks):
            layer_t0 = time.perf_counter()
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            # Freeze offloaded (signature=None) BF16 lowvram LoRA weights once per block so N chunks never apply N*LoRA.
            frozen_prefetches = _freeze_block_offloaded_prefetches(block, dtype, device)
            try:
                h = _run_chunked_block(block, h, t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, self.attention_scope, self.window_chunks, self.prefix_full_attention, kv_on_cpu, self.kv_dtype, self.kv_dequant_precision, device, dtype, transformer_options, endless_engine=endless_engine, sigma_v=float(sigma_v), block_index=i)
            finally:
                _release_block_offloaded_prefetches(frozen_prefetches)
            if self._active_preview_wrappers:
                if device.type == "cuda":
                    # Sync before stopping the per-layer timer so kv=gpu + hidden=gpu reports true GPU s/L from layer 1.
                    torch.cuda.synchronize(device)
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
        if prev_handled_flag is None:
            transformer_options.pop(_HANDLED_BY_LAYER_MAJOR_KEY, None)
        else:
            transformer_options[_HANDLED_BY_LAYER_MAJOR_KEY] = prev_handled_flag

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
                "attention_scope": (["full", "window"], {"default": "full", "tooltip": "full: exact full-video bidirectional attention across all chunks per layer (mathematically equivalent to unchunked H3). window: prefix (text/refs/audio) plus the current video chunk and any video chunks listed in window_chunks."}),
                "window_chunks": ("STRING", {"default": "0,-2,-1", "multiline": False, "tooltip": "Comma-separated video chunks attended in window mode alongside prefix + current chunk. Non-negative numbers are fixed 0-based video chunk indices (0 = first video chunk); negative numbers are relative past chunks (-1 = previous, -2 = two before current). Example: 0,-2,-1."}),
                "kv_storage": (["auto", "gpu", "cpu"], {"default": "auto", "tooltip": "Where the single active layer's Q/K/V buffers live. gpu uses ComfyUI optimized_attention at full speed; cpu streams from pinned RAM using exact online-softmax FlashAttention for ultra-long 2K runs; auto chooses from free VRAM."}),
                "offload_hidden": (["auto", "gpu", "cpu"], {"default": "auto", "tooltip": "Where inter-layer hidden states live between layers. gpu keeps zero-copy speed; cpu stores them in pinned RAM to minimize VRAM on very long 2K videos; auto chooses from free VRAM."}),
                "kv_dtype": (["bf16", "int8"], {"default": "bf16", "tooltip": "K/V storage precision inside the chunked layer cache. bf16: exact model dtype, no dequant overhead. int8: per-token int8 codes + fp16 scales, halving KV storage and CPU-to-GPU PCIe DMA at the cost of dequantization before attention."}),
                "kv_dequant_precision": (["triton_fused", "bf16_inplace", "fp32_lowmem", "fp32_fast"], {"default": "triton_fused", "tooltip": "Memory / precision / speed tradeoff when kv_dtype is int8 (ignored for bf16). triton_fused (recommended on RTX 40/50/PRO SM89+): SageAttention2-style 1-byte KV using native 2x-speed INT8 Tensor Cores (Q@K) + 2x-speed FP8 Tensor Cores (P@V) — ~1.6x faster than bf16 FlashAttention-2 AND half the KV VRAM with zero bf16 K/V buffers. bf16_inplace / fp32_lowmem / fp32_fast: PyTorch per-token int8 dequantization fallback for older GPUs or exact fp32 dequant."}),
                "prefix_full_attention": ("BOOLEAN", {"default": False, "tooltip": "In window mode, controls what prefix chunks (text/refs/audio) attend to. False (default): prefix attends only to prefix + fixed video chunks listed in window_chunks (e.g. 0) — faster. True: prefix attends to all video chunks. Ignored in full mode."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/unet"
    DESCRIPTION = "Patches a MiniMax H3 model to execute DiT blocks layer-major across temporal chunks while retaining only one layer's KV cache at a time. Works with any ComfyUI sampler, sigma schedule (including Regenerate-2K), LoRA, and Ref2VA conditioning with zero prompt slicing."

    def patch(self, model, chunk_frames=61, attention_scope="full", window_chunks="0,-2,-1", kv_storage="auto", offload_hidden="auto", kv_dtype="bf16", kv_dequant_precision="triton_fused", prefix_full_attention=False):
        """Clone the ModelPatcher and attach the layer-major DIFFUSION_MODEL and preview-bridge wrappers."""
        patched = model.clone()
        wrapper = LayerMajorH3Wrapper(chunk_frames=chunk_frames, attention_scope=attention_scope, window_chunks=window_chunks, kv_storage=kv_storage, offload_hidden=offload_hidden, kv_dtype=kv_dtype, kv_dequant_precision=kv_dequant_precision, prefix_full_attention=prefix_full_attention)
        bridge = _PreviewBridgeWrapper(wrapper)
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY, wrapper)
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _PREVIEW_BRIDGE_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _PREVIEW_BRIDGE_KEY, bridge)
        return (patched,)
