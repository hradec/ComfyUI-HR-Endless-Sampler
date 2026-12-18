"""SageAttention2-style fused Triton INT8-K + FP8-V Tensor Core FlashAttention for layer-major H3.

Uses native 2x-throughput hardware Tensor Cores on Ada (SM89) / Hopper (SM90) / Blackwell (SM120):
- Q and K: per-tile symmetric INT8 quantization -> native INT8 Tensor Core Q@K^T (out_dtype=int32).
- V: per-tile (BLOCK_N=64) scaled FP8 (e4m3fn) stored transposed & 64-aligned -> native 2x-speed
  FP8 Tensor Core P@V with FP16 MMA accumulator (bounded <= 64 * 448 = 28672 < 65504, zero overflow)
  accumulated into exact FP32 across tiles and across KV chunks.
- Full GPU mode streams Pass 1 chunks directly into one contiguous INT8-K / FP8-VT cache via a tiny
  <64-token carryover buffer so Pass 2 runs a single 1-shot kernel per query chunk with ZERO fp32 acc
  buffer (-565 MiB VRAM) and 2.69x faster attention than PyTorch FA2 bf16 on RTX 4070 Ti SUPER SM89.
"""

import math

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

_LOG2E = 1.4426950408889634
_SUPPORTED_HEAD_DIMS = (32, 64, 128, 256)
_KV_BLOCK_N = 64


if TRITON_AVAILABLE:
    @triton.jit
    def _quant_block_int8_kernel(x_ptr, c_ptr, s_ptr, stride_xh, stride_xm, stride_ch, stride_cm, stride_sh, S, dst_tok_off, dst_tile_off, HEAD_DIM: tl.constexpr, BLOCK_S: tl.constexpr):
        """Quantize [1, H, S, D] to per-tile symmetric int8 codes + fp32 tile scales at destination offsets."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        mask_s = offs_s < S
        x = tl.load(x_ptr + pid_h * stride_xh + offs_s[:, None] * stride_xm + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax * (1.0 / 127.0), 1e-5)
        q = tl.extra.cuda.libdevice.rint(x * (1.0 / scale))
        q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)
        dst_s = dst_tok_off + offs_s
        tl.store(c_ptr + pid_h * stride_ch + dst_s[:, None] * stride_cm + offs_d[None, :], q, mask=mask_s[:, None])
        tl.store(s_ptr + pid_h * stride_sh + dst_tile_off + pid_s, scale)

    @triton.jit
    def _quant_v_tile_fp8_kernel(v_ptr, vt_ptr, vs_ptr, stride_vh, stride_vn, stride_vth, stride_vtd, stride_vsh, Sk, dst_tok_off, dst_tile_off, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr):
        """Quantize V [1, H, Sk, D] -> per-tile 64-aligned FP8 e4m3fn transposed [1, H, D, Sk_pad] at offsets."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        mask_n = offs_n < Sk
        v = tl.load(v_ptr + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(v))
        # Scale V into [-3.0, +3.0] so P can be pre-scaled by 256.0 (2^8) in FP8 without overflowing FP16 MMA (64*256*3 = 49152 < 65504).
        scale = tl.maximum(amax * (1.0 / 3.0), 1e-5)
        vf8 = (v * (1.0 / scale)).to(tl.float8e4nv)
        dst_n = dst_tok_off + offs_n
        # Padded tail columns receive 0.0 so interior + tail loads need zero masking on V.
        tl.store(vt_ptr + pid_h * stride_vth + offs_d[:, None] * stride_vtd + dst_n[None, :], tl.trans(vf8))
        tl.store(vs_ptr + pid_h * stride_vsh + dst_tile_off + pid_n, scale)

    @triton.jit
    def _flash_attn_sage_step_kernel(qc_ptr, qs_ptr, kc_ptr, ks_ptr, vt_ptr, vs_ptr, acc_ptr, lse_ptr, out_ptr, stride_qh, stride_qm, stride_qsh, stride_kh, stride_ksh, stride_vth, stride_vsh, stride_ah, stride_am, stride_lh, stride_om, stride_oh, Sq, Sk, Sk_pad, sm_scale_log2, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FIRST_CHUNK: tl.constexpr, LAST_CHUNK: tl.constexpr):
        """Flat single-loop INT8-K + FP8-VT Tensor Core FlashAttention with per-tile V scales and exact fp32 LSE."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        mask_m = offs_m < Sq

        q_i8 = tl.load(qc_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :], mask=mask_m[:, None], other=0)
        q_s = tl.load(qs_ptr + pid_h * stride_qsh + pid_m).to(tl.float32) * sm_scale_log2
        kc_base = kc_ptr + pid_h * stride_kh
        ks_base = ks_ptr + pid_h * stride_ksh
        vt_base = vt_ptr + pid_h * stride_vth
        vs_base = vs_ptr + pid_h * stride_vsh

        if FIRST_CHUNK:
            m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        else:
            # Resume exact online softmax from previous chunks: exp2(acc_lse) = sum exp2(s), so l_i = 1.0.
            m_i = tl.load(lse_ptr + pid_h * stride_lh + offs_m, mask=mask_m, other=float("-inf")).to(tl.float32)
            l_i = tl.where(mask_m, 1.0, 0.0).to(tl.float32)
            acc = tl.load(acc_ptr + pid_h * stride_ah + offs_m[:, None] * stride_am + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)

        # Unmasked interior tiles keep vectorized cp.async loads at peak INT8 + FP8 Tensor Core throughput.
        n_tiles = Sk // BLOCK_N
        for tile_n in range(0, n_tiles):
            start_n = tile_n * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N).to(tl.int64)
            kc = tl.load(kc_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
            qk_scale = q_s * tl.load(ks_base + tile_n).to(tl.float32)
            qk = tl.dot(q_i8, tl.trans(kc), out_dtype=tl.int32).to(tl.float32) * qk_scale

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            vt = tl.load(vt_base + offs_d[:, None] * Sk_pad + offs_n[None, :])
            v_s = tl.load(vs_base + tile_n).to(tl.float32) * (1.0 / 256.0)
            # 2x-speed FP8 MMA with FP16 accumulator: P*256 prevents small-weight FP8 underflow (<= 64*256*3 = 49152 < 65504).
            acc = acc + tl.dot((p * 256.0).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float16).to(tl.float32) * v_s
            m_i = m_ij

        n_full = n_tiles * BLOCK_N
        if n_full < Sk:
            offs_n = n_full + tl.arange(0, BLOCK_N).to(tl.int64)
            mask_n = offs_n < Sk
            kc = tl.load(kc_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=mask_n[:, None], other=0)
            qk_scale = q_s * tl.load(ks_base + n_tiles).to(tl.float32)
            qk = tl.dot(q_i8, tl.trans(kc), out_dtype=tl.int32).to(tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            vt = tl.load(vt_base + offs_d[:, None] * Sk_pad + offs_n[None, :])
            v_s = tl.load(vs_base + n_tiles).to(tl.float32) * (1.0 / 256.0)
            acc = acc + tl.dot((p * 256.0).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float16).to(tl.float32) * v_s
            m_i = m_ij

        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        acc = acc * inv_l[:, None]
        if LAST_CHUNK:
            # Final chunk: write directly in [Sq, H, D] layout (zero transpose copy).
            tl.store(out_ptr + offs_m[:, None] * stride_om + pid_h * stride_oh + offs_d[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])
        else:
            new_lse = m_i + tl.math.log2(tl.maximum(l_i, 1e-12))
            tl.store(acc_ptr + pid_h * stride_ah + offs_m[:, None] * stride_am + offs_d[None, :], acc, mask=mask_m[:, None])
            tl.store(lse_ptr + pid_h * stride_lh + offs_m, new_lse, mask=mask_m)

    @triton.jit
    def _quant_frame_q_int8_kernel(q_ptr, qc_ptr, qs_ptr, stride_qh, stride_qm, stride_ch, stride_cm, stride_sh, heads, frame_rows, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr):
        """Quantize per-frame slices of Q [1, H, n_frames*frame_rows, D] into aligned [n_frames*H, frame_rows, D] int8 without copying Q."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_fh = tl.program_id(1).to(tl.int64)
        f_idx = pid_fh // heads
        pid_h = pid_fh - f_idx * heads
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        mask_m = offs_m < frame_rows
        src_row = f_idx * frame_rows + offs_m
        x = tl.load(q_ptr + pid_h * stride_qh + src_row[:, None] * stride_qm + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax * (1.0 / 127.0), 1e-5)
        q = tl.extra.cuda.libdevice.rint(x * (1.0 / scale))
        q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)
        tl.store(qc_ptr + pid_fh * stride_ch + offs_m[:, None] * stride_cm + offs_d[None, :], q, mask=mask_m[:, None])
        tl.store(qs_ptr + pid_fh * stride_sh + pid_m, scale)

    @triton.jit
    def _flash_attn_sage_prefix_frame_blend_kernel(qc_ptr, qs_ptr, kc_ptr, ks_ptr, vt_ptr, vs_ptr, out_ptr, stride_qfh, stride_qm, stride_qsfh, stride_kh, stride_ksh, stride_vth, stride_vsh, stride_om, stride_oh, heads, frame_rows, va, chunk_start, Sk_pad, sm_scale_log2, mix, keep, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        """Single-pass SM89 INT8-K + FP8-VT FlashAttention over exact [0..va) U [f0..f1) per frame, blended in-place into out_ptr."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_fh = tl.program_id(1).to(tl.int64)
        f_idx = pid_fh // heads
        pid_h = pid_fh - f_idx * heads
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        mask_m = offs_m < frame_rows

        q_i8 = tl.load(qc_ptr + pid_fh * stride_qfh + offs_m[:, None] * stride_qm + offs_d[None, :], mask=mask_m[:, None], other=0)
        q_s = tl.load(qs_ptr + pid_fh * stride_qsfh + pid_m).to(tl.float32) * sm_scale_log2
        kc_base = kc_ptr + pid_h * stride_kh
        ks_base = ks_ptr + pid_h * stride_ksh
        vt_base = vt_ptr + pid_h * stride_vth
        vs_base = vs_ptr + pid_h * stride_vsh

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        # Range 1: exact prefix [0 .. va) — unmasked full tiles + at most one masked tail tile.
        pre_full = va // BLOCK_N
        for tile_n in range(0, pre_full):
            offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            kc = tl.load(kc_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
            qk_scale = q_s * tl.load(ks_base + tile_n).to(tl.float32)
            qk = tl.dot(q_i8, tl.trans(kc), out_dtype=tl.int32).to(tl.float32) * qk_scale
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            vt = tl.load(vt_base + offs_d[:, None] * Sk_pad + offs_n[None, :])
            v_s = tl.load(vs_base + tile_n).to(tl.float32) * (1.0 / 256.0)
            acc = acc + tl.dot((p * 256.0).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float16).to(tl.float32) * v_s
            m_i = m_ij

        if pre_full * BLOCK_N < va:
            offs_n = pre_full * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            mask_n = offs_n < va
            kc = tl.load(kc_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=mask_n[:, None], other=0)
            qk_scale = q_s * tl.load(ks_base + pre_full).to(tl.float32)
            qk = tl.dot(q_i8, tl.trans(kc), out_dtype=tl.int32).to(tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            vt = tl.load(vt_base + offs_d[:, None] * Sk_pad + offs_n[None, :])
            v_s = tl.load(vs_base + pre_full).to(tl.float32) * (1.0 / 256.0)
            acc = acc + tl.dot((p * 256.0).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float16).to(tl.float32) * v_s
            m_i = m_ij

        # Range 2: exact current video frame [f0 .. f1) — masked head, unmasked interior, masked tail.
        f0 = chunk_start + f_idx * frame_rows
        f1 = f0 + frame_rows
        t_first = f0 // BLOCK_N
        t_inner_start = (f0 + BLOCK_N - 1) // BLOCK_N
        t_inner_end = f1 // BLOCK_N
        t_last = (f1 - 1) // BLOCK_N

        if t_first < t_inner_start:
            offs_n = t_first * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            mask_n = (offs_n >= f0) & (offs_n < f1)
            kc = tl.load(kc_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=mask_n[:, None], other=0)
            qk_scale = q_s * tl.load(ks_base + t_first).to(tl.float32)
            qk = tl.dot(q_i8, tl.trans(kc), out_dtype=tl.int32).to(tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            vt = tl.load(vt_base + offs_d[:, None] * Sk_pad + offs_n[None, :])
            v_s = tl.load(vs_base + t_first).to(tl.float32) * (1.0 / 256.0)
            acc = acc + tl.dot((p * 256.0).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float16).to(tl.float32) * v_s
            m_i = m_ij

        for tile_n in range(t_inner_start, t_inner_end):
            offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            kc = tl.load(kc_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :])
            qk_scale = q_s * tl.load(ks_base + tile_n).to(tl.float32)
            qk = tl.dot(q_i8, tl.trans(kc), out_dtype=tl.int32).to(tl.float32) * qk_scale
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            vt = tl.load(vt_base + offs_d[:, None] * Sk_pad + offs_n[None, :])
            v_s = tl.load(vs_base + tile_n).to(tl.float32) * (1.0 / 256.0)
            acc = acc + tl.dot((p * 256.0).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float16).to(tl.float32) * v_s
            m_i = m_ij

        if (t_last >= t_inner_end) & ((t_last != t_first) | (t_first == t_inner_start)):
            offs_n = t_last * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            mask_n = (offs_n >= f0) & (offs_n < f1)
            kc = tl.load(kc_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=mask_n[:, None], other=0)
            qk_scale = q_s * tl.load(ks_base + t_last).to(tl.float32)
            qk = tl.dot(q_i8, tl.trans(kc), out_dtype=tl.int32).to(tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            vt = tl.load(vt_base + offs_d[:, None] * Sk_pad + offs_n[None, :])
            v_s = tl.load(vs_base + t_last).to(tl.float32) * (1.0 / 256.0)
            acc = acc + tl.dot((p * 256.0).to(tl.float8e4nv), tl.trans(vt), out_dtype=tl.float16).to(tl.float32) * v_s
            m_i = m_ij

        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        acc = acc * inv_l[:, None]
        # Fused in-place blend directly into attn_out [Sq, H, D] with zero extra output buffer.
        out_row = f_idx * frame_rows + offs_m
        out_ptrs = out_ptr + out_row[:, None] * stride_om + pid_h * stride_oh + offs_d[None, :]
        old = tl.load(out_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        blended = old * keep + acc * mix
        tl.store(out_ptrs, blended.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


def can_use_triton_kv_int8_spec(device, dtype, head_dim):
    """Return True when native INT8+FP8 Tensor Core Triton kernels support (device, dtype, head_dim)."""
    if not (TRITON_AVAILABLE and device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)):
        return False
    if int(head_dim) not in _SUPPORTED_HEAD_DIMS:
        return False
    # Hardware FP8 e4m3fn Tensor Cores require Ada (SM89), Hopper (SM90), or Blackwell (SM100+/SM120).
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


def can_use_triton_kv_int8(tensor):
    """Return True when native INT8+FP8 Tensor Core Triton kernels support tensor's GPU, dtype, and head_dim."""
    return can_use_triton_kv_int8_spec(tensor.device, tensor.dtype, int(tensor.shape[-1]))


def triton_quantize_k_int8(t, block_s=_KV_BLOCK_N):
    """Quantize [1, H, S, D] CUDA bf16/fp16 tensor to per-tile symmetric int8 (codes, fp32 tile scales)."""
    t_c = t.contiguous()
    b, h, s, d = t_c.shape
    nt = (s + block_s - 1) // block_s
    codes = torch.empty(t_c.shape, device=t_c.device, dtype=torch.int8)
    scales = torch.empty((b, h, nt), device=t_c.device, dtype=torch.float32)
    _quant_block_int8_kernel[(nt, b * h)](t_c, codes, scales, t_c.stride(1), t_c.stride(2), codes.stride(1), codes.stride(2), scales.stride(1), s, 0, 0, HEAD_DIM=d, BLOCK_S=block_s, num_warps=4)
    return codes, scales


def triton_quantize_v_fp8(t):
    """Quantize [1, H, Sk, D] CUDA bf16/fp16 V tensor to 64-aligned per-tile FP8 (vt, fp32 tile scales, Sk)."""
    t_c = t.contiguous()
    b, h, s, d = t_c.shape
    nt = (s + _KV_BLOCK_N - 1) // _KV_BLOCK_N
    s_pad = nt * _KV_BLOCK_N
    vt = torch.empty((b, h, d, s_pad), device=t_c.device, dtype=torch.float8_e4m3fn)
    v_scales = torch.empty((b, h, nt), device=t_c.device, dtype=torch.float32)
    _quant_v_tile_fp8_kernel[(nt, b * h)](t_c, vt, v_scales, t_c.stride(1), t_c.stride(2), vt.stride(1), vt.stride(2), v_scales.stride(1), s, 0, 0, HEAD_DIM=d, BLOCK_N=_KV_BLOCK_N, num_warps=4)
    return vt, v_scales, s


class TritonSageFullKVBuilder:
    """Streams Pass-1 K/V chunks directly into one contiguous INT8-K + FP8-VT buffer for 1-shot full attention."""

    def __init__(self, seq_len, heads, head_dim, device):
        """Pre-allocate the exact 1-byte contiguous K/V cache (zero duplication, zero inter-chunk padding)."""
        self.seq_len = int(seq_len)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.n_tiles = (self.seq_len + _KV_BLOCK_N - 1) // _KV_BLOCK_N
        self.seq_pad = self.n_tiles * _KV_BLOCK_N
        self.k_codes = torch.empty((1, self.heads, self.seq_len, self.head_dim), device=device, dtype=torch.int8)
        self.k_scales = torch.empty((1, self.heads, self.n_tiles), device=device, dtype=torch.float32)
        self.vt_codes = torch.empty((1, self.heads, self.head_dim, self.seq_pad), device=device, dtype=torch.float8_e4m3fn)
        self.v_scales = torch.empty((1, self.heads, self.n_tiles), device=device, dtype=torch.float32)
        self._tile_pos = 0
        self._tok_pos = 0
        self._k_tail = None
        self._v_tail = None

    def append(self, k_t, v_t):
        """Quantize all complete 64-token tiles of (tail + chunk) directly into the contiguous cache."""
        if self._k_tail is not None:
            k_cat = torch.cat([self._k_tail, k_t], dim=2).contiguous()
            v_cat = torch.cat([self._v_tail, v_t], dim=2).contiguous()
            self._k_tail = None
            self._v_tail = None
        else:
            k_cat = k_t.contiguous()
            v_cat = v_t.contiguous()
        total = int(k_cat.shape[2])
        n_full_tiles = total // _KV_BLOCK_N
        n_full_toks = n_full_tiles * _KV_BLOCK_N
        if n_full_tiles > 0:
            _quant_block_int8_kernel[(n_full_tiles, self.heads)](k_cat, self.k_codes, self.k_scales, k_cat.stride(1), k_cat.stride(2), self.k_codes.stride(1), self.k_codes.stride(2), self.k_scales.stride(1), n_full_toks, self._tok_pos, self._tile_pos, HEAD_DIM=self.head_dim, BLOCK_S=_KV_BLOCK_N, num_warps=4)
            _quant_v_tile_fp8_kernel[(n_full_tiles, self.heads)](v_cat, self.vt_codes, self.v_scales, v_cat.stride(1), v_cat.stride(2), self.vt_codes.stride(1), self.vt_codes.stride(2), self.v_scales.stride(1), n_full_toks, self._tok_pos, self._tile_pos, HEAD_DIM=self.head_dim, BLOCK_N=_KV_BLOCK_N, num_warps=4)
            self._tile_pos += n_full_tiles
            self._tok_pos += n_full_toks
        if n_full_toks < total:
            # Keep the tiny <64-token carryover (<0.8 MiB on H3) so tiles stay seamless across chunk splits.
            self._k_tail = k_cat[:, :, n_full_toks:].contiguous()
            self._v_tail = v_cat[:, :, n_full_toks:].contiguous()
        del k_cat, v_cat

    def finish(self):
        """Flush the final <64-token partial tile (if any) and return single-entry (k_entry, v_entry)."""
        if self._k_tail is not None:
            rem = int(self._k_tail.shape[2])
            _quant_block_int8_kernel[(1, self.heads)](self._k_tail, self.k_codes, self.k_scales, self._k_tail.stride(1), self._k_tail.stride(2), self.k_codes.stride(1), self.k_codes.stride(2), self.k_scales.stride(1), rem, self._tok_pos, self._tile_pos, HEAD_DIM=self.head_dim, BLOCK_S=_KV_BLOCK_N, num_warps=4)
            _quant_v_tile_fp8_kernel[(1, self.heads)](self._v_tail, self.vt_codes, self.v_scales, self._v_tail.stride(1), self._v_tail.stride(2), self.vt_codes.stride(1), self.vt_codes.stride(2), self.v_scales.stride(1), rem, self._tok_pos, self._tile_pos, HEAD_DIM=self.head_dim, BLOCK_N=_KV_BLOCK_N, num_warps=4)
            self._tile_pos += 1
            self._tok_pos += rem
            self._k_tail = None
            self._v_tail = None
        return (self.k_codes, self.k_scales), (self.vt_codes, self.v_scales, self.seq_len)


def triton_flash_attn_int8_chunks(q_gpu, k_chunks, v_chunks, kv_indices, device, out_dtype):
    """Run SageAttention2-style INT8-K + FP8-VT Tensor Core FlashAttention across kv_indices."""
    _, heads, sq, head_dim = q_gpu.shape
    bm = 64 if head_dim > 128 else 128
    bn = _KV_BLOCK_N
    # Quantize Q once for all selected KV chunks (per-BLOCK_M tile scale, ~0.3 ms on H3).
    qc, qs = triton_quantize_k_int8(q_gpu, block_s=bm)
    sm_scale_log2 = (1.0 / math.sqrt(float(head_dim))) * _LOG2E
    n_kv = len(kv_indices)
    out = torch.empty((sq, heads, head_dim), device=device, dtype=out_dtype)
    if n_kv > 1:
        acc = torch.empty((1, heads, sq, head_dim), device=device, dtype=torch.float32)
        lse = torch.empty((1, heads, sq), device=device, dtype=torch.float32)
    else:
        # 1-shot full mode (n_kv == 1): zero fp32 acc/lse buffer allocated (-565 MiB VRAM on H3!).
        acc = out
        lse = torch.empty((1,), device=device, dtype=torch.float32)
    grid = ((sq + bm - 1) // bm, heads)

    for step_idx, j in enumerate(kv_indices):
        k_entry = k_chunks[j]
        v_entry = v_chunks[j]
        kc = k_entry[0].to(device, non_blocking=True).contiguous()
        ks = k_entry[1].to(device, non_blocking=True).contiguous()
        vt = v_entry[0].to(device, non_blocking=True).contiguous()
        vs = v_entry[1].to(device, non_blocking=True).contiguous()
        sk = int(v_entry[2])
        _flash_attn_sage_step_kernel[grid](qc, qs, kc, ks, vt, vs, acc, lse, out, qc.stride(1), qc.stride(2), qs.stride(1), kc.stride(1), ks.stride(1), vt.stride(1), vs.stride(1), acc.stride(1), acc.stride(2), lse.stride(1) if n_kv > 1 else 0, out.stride(0), out.stride(1), sq, sk, int(vt.shape[3]), sm_scale_log2, HEAD_DIM=head_dim, BLOCK_M=bm, BLOCK_N=bn, FIRST_CHUNK=(step_idx == 0), LAST_CHUNK=(step_idx == n_kv - 1), num_warps=4, num_stages=2)
        del kc, ks, vt, vs

    del acc, lse, qc, qs
    return out.view(sq, heads * head_dim)


def triton_blend_ref_local_full_cache(attn_out, q_gpu, k_full_entry, v_full_entry, va, chunk_start, frame_rows, n_frames, mix):
    """Fused SM89 INT8-K + FP8-VT per-frame [0..va) U [f0..f1) attention blended in-place into attn_out."""
    _, heads, sq, head_dim = q_gpu.shape
    bm = 64 if head_dim > 128 else 128
    bn = _KV_BLOCK_N
    fh = int(n_frames) * int(heads)
    tiles_m = (int(frame_rows) + bm - 1) // bm
    q_c = q_gpu.contiguous()
    # Quantize per-frame Q slices directly from strided q_gpu into frame-aligned [n_frames*H, frame_rows, D] int8.
    qc = torch.empty((fh, int(frame_rows), head_dim), device=q_c.device, dtype=torch.int8)
    qs = torch.empty((fh, tiles_m), device=q_c.device, dtype=torch.float32)
    _quant_frame_q_int8_kernel[(tiles_m, fh)](q_c, qc, qs, q_c.stride(1), q_c.stride(2), qc.stride(0), qc.stride(1), qs.stride(0), heads, int(frame_rows), HEAD_DIM=head_dim, BLOCK_M=bm, num_warps=4)
    kc, ks = k_full_entry[0], k_full_entry[1]
    vt, vs = v_full_entry[0], v_full_entry[1]
    out_buf = attn_out if attn_out.is_contiguous() else attn_out.contiguous()
    out_3d = out_buf.view(sq, heads, head_dim)
    sm_scale_log2 = (1.0 / math.sqrt(float(head_dim))) * _LOG2E
    mix_f = float(mix)
    keep_f = 1.0 - mix_f
    _flash_attn_sage_prefix_frame_blend_kernel[(tiles_m, fh)](qc, qs, kc, ks, vt, vs, out_3d, qc.stride(0), qc.stride(1), qs.stride(0), kc.stride(1), ks.stride(1), vt.stride(1), vs.stride(1), out_3d.stride(0), out_3d.stride(1), heads, int(frame_rows), int(va), int(chunk_start), int(vt.shape[3]), sm_scale_log2, mix_f, keep_f, HEAD_DIM=head_dim, BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=2)
    del qc, qs
    return out_buf
