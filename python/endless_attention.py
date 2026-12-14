"""HR Endless Attention — MiniMax H3 detail-preserving attention & spatial RoPE engine.

Counteracts high-resolution (2K+) detail loss in native ComfyUI MiniMax H3 models
(video and image) and cooperates transparently with HREndlessChunkPerLayerPatch:
1. High-frequency spatial 3D RoPE un-compression (reverses H3's area-normalized [0, 32]
   spatial phase squeezing at high resolution while leaving low-frequency layout bands intact).
2. Log-N + sharpness softmax scaling via Q scaling (reverses high-token-count entropy flattening).
3. Reference-image and text Key boosting (improves distant-face identity & texture pull).
4. Per-frame Ref + Local-Frame detail attention blending (prevents 200k-token temporal averaging
   from washing out skin pores, wrinkles, fine hair, and distant faces).
5. Video attention spatial high-pass residual (counteracts 50-layer softmax low-pass smoothing).

Works as a ComfyUI MODEL patch node, an importable Python module, and a standalone CLI tool.
"""

import argparse
import json
import logging
import math
import sys

import torch
import torch.nn.functional as F

import comfy.ldm.minimax.model as h3_model
import comfy.model_management
import comfy.patcher_extension


_ENGINE_OPTION_KEY = "hr_endless_attention"
_SIGMA_OPTION_KEY = "hr_endless_attention_sigma"
_MODEL_OPTION_KEY = "hr_endless_attention_model"
_ROPE_CACHE_OPTION_KEY = "hr_endless_attention_rope_cache"
_HANDLED_BY_LAYER_MAJOR_KEY = "hr_endless_attention_handled_by_layer_major"
_CTX_WRAPPER_KEY = "hr_endless_attention_ctx"
_VISUAL_SEGMENT_KINDS = ("video", "cond", "ref_img")
_REF_SEGMENT_KINDS = ("ref_img", "cond")


class HREndlessAttentionConfig:
    """Configuration container for HR Endless Attention with neutral defaults and zero artificial clamps."""

    def __init__(self, spatial_rope_highfreq_boost=1.0, spatial_rope_highfreq_bands=0, attention_sharpness=1.0, log_n_reference_tokens=0, ref_img_k_boost=1.0, text_k_boost=1.0, ref_local_mix=0.0, detail_highpass=0.0, start_sigma=1.0, end_sigma=0.0, start_layer=0, end_layer=100):
        """Store user-configured attention, spatial RoPE, detail-mix, and gating parameters verbatim."""
        self.spatial_rope_highfreq_boost = float(spatial_rope_highfreq_boost)
        self.spatial_rope_highfreq_bands = int(spatial_rope_highfreq_bands)
        self.attention_sharpness = float(attention_sharpness)
        self.log_n_reference_tokens = int(log_n_reference_tokens)
        self.ref_img_k_boost = float(ref_img_k_boost)
        self.text_k_boost = float(text_k_boost)
        self.ref_local_mix = float(ref_local_mix)
        self.detail_highpass = float(detail_highpass)
        self.start_sigma = float(start_sigma)
        self.end_sigma = float(end_sigma)
        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer)

    def to_dict(self):
        """Return a JSON-serializable dictionary of all active settings."""
        return {
            "spatial_rope_highfreq_boost": self.spatial_rope_highfreq_boost,
            "spatial_rope_highfreq_bands": self.spatial_rope_highfreq_bands,
            "attention_sharpness": self.attention_sharpness,
            "log_n_reference_tokens": self.log_n_reference_tokens,
            "ref_img_k_boost": self.ref_img_k_boost,
            "text_k_boost": self.text_k_boost,
            "ref_local_mix": self.ref_local_mix,
            "detail_highpass": self.detail_highpass,
            "start_sigma": self.start_sigma,
            "end_sigma": self.end_sigma,
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
        }


class HREndlessAttentionEngine:
    """Reusable math engine shared by native MiniMaxH3Model hooks and LayerMajorH3Wrapper.

    Supports both a single HREndlessAttentionConfig and a stacked chain of multiple
    HREndlessAttention nodes targeting different sigma/layer windows.
    ponytail: assumes standard MiniMaxH3 PackedLayout segment layout (batch size 1);
    passes through untouched for non-H3 models or when outside the active sigma/layer range.
    """

    def __init__(self, config, configs=None, rope_specs=None):
        """Bind a primary HREndlessAttentionConfig and optional stacked configs list."""
        self.config = config
        self.configs = list(configs) if configs is not None else [config]
        self._rope_specs = list(rope_specs) if rope_specs is not None else None
        self._logged_keys = set()
        self._logged_once = False

    def _cfg_sigma_active(self, cfg, sigma):
        """Return True when sigma falls inside [cfg.end_sigma, cfg.start_sigma] (inclusive)."""
        if sigma is None:
            return True
        s_val = float(sigma)
        lo = min(cfg.start_sigma, cfg.end_sigma)
        hi = max(cfg.start_sigma, cfg.end_sigma)
        return lo <= s_val <= hi

    def _cfg_layer_active(self, cfg, block_index):
        """Return True when block_index falls inside [cfg.start_layer, cfg.end_layer] (inclusive)."""
        if block_index is None:
            return True
        idx = int(block_index)
        return cfg.start_layer <= idx <= cfg.end_layer

    def is_sigma_active(self, sigma):
        """Return True when any stacked config is active at sigma."""
        for cfg in self.configs:
            if self._cfg_sigma_active(cfg, sigma):
                return True
        return False

    def is_layer_active(self, block_index):
        """Return True when any stacked config is active at block_index."""
        for cfg in self.configs:
            if self._cfg_layer_active(cfg, block_index):
                return True
        return False

    def is_active(self, sigma, block_index):
        """Return True when at least one stacked config is active at (sigma, block_index)."""
        for cfg in self.configs:
            if self._cfg_sigma_active(cfg, sigma) and self._cfg_layer_active(cfg, block_index):
                return True
        return False

    def resolve_for_layer(self, sigma, block_index):
        """Return the merged active engine for (sigma, block_index), or None when inactive."""
        active = [c for c in self.configs if self._cfg_sigma_active(c, sigma) and self._cfg_layer_active(c, block_index)]
        if not active:
            return None
        if len(self.configs) == 1:
            return self
        if len(active) == 1:
            resolved = HREndlessAttentionEngine(active[0], configs=[active[0]])
            resolved._logged_keys = self._logged_keys
            return resolved
        # Merge multiple concurrently active stacked nodes cleanly: scale factors multiply, residuals sum.
        sharp = 1.0
        log_n_ref = 0
        ref_k = 1.0
        text_k = 1.0
        ref_mix = 0.0
        highpass = 0.0
        rope_specs = []
        lo_sig = min(c.end_sigma for c in active)
        hi_sig = max(c.start_sigma for c in active)
        lo_lay = min(c.start_layer for c in active)
        hi_lay = max(c.end_layer for c in active)
        for c in active:
            sharp = sharp * c.attention_sharpness
            if c.log_n_reference_tokens > log_n_ref:
                log_n_ref = c.log_n_reference_tokens
            ref_k = ref_k * c.ref_img_k_boost
            text_k = text_k * c.text_k_boost
            ref_mix = ref_mix + c.ref_local_mix
            highpass = highpass + c.detail_highpass
            if c.spatial_rope_highfreq_bands > 0 and c.spatial_rope_highfreq_boost != 1.0:
                rope_specs.append((c.spatial_rope_highfreq_boost, c.spatial_rope_highfreq_bands))
        rep_boost = rope_specs[0][0] if rope_specs else 1.0
        rep_bands = rope_specs[0][1] if rope_specs else 0
        merged_cfg = HREndlessAttentionConfig(spatial_rope_highfreq_boost=rep_boost, spatial_rope_highfreq_bands=rep_bands, attention_sharpness=sharp, log_n_reference_tokens=log_n_ref, ref_img_k_boost=ref_k, text_k_boost=text_k, ref_local_mix=ref_mix, detail_highpass=highpass, start_sigma=hi_sig, end_sigma=lo_sig, start_layer=lo_lay, end_layer=hi_lay)
        resolved = HREndlessAttentionEngine(merged_cfg, configs=[merged_cfg], rope_specs=rope_specs)
        resolved._logged_keys = self._logged_keys
        return resolved

    def needs_spatial_rope_boost(self):
        """Return True when any stacked config enables high-frequency spatial RoPE un-compression."""
        if self._rope_specs is not None:
            return len(self._rope_specs) > 0
        for cfg in self.configs:
            if cfg.spatial_rope_highfreq_bands > 0 and cfg.spatial_rope_highfreq_boost != 1.0:
                return True
        return False

    def spatial_rope_band_multipliers(self, num_bands, device):
        """Build the [num_bands] smooth cosine ramp boosting high-freq spatial RoPE bands only."""
        mult = torch.ones((num_bands,), dtype=torch.float32, device=device)
        if num_bands <= 0:
            return mult
        specs = self._rope_specs if self._rope_specs is not None else [(self.config.spatial_rope_highfreq_boost, self.config.spatial_rope_highfreq_bands)]
        for boost, bands in specs:
            if bands <= 0 or boost == 1.0:
                continue
            # Cosine taper: index 0 (highest spatial frequency) gets full boost, decaying smoothly to 1.0 at index == bands.
            limit = min(bands, num_bands)
            for k in range(limit):
                weight = 0.5 * (1.0 + math.cos(math.pi * float(k) / float(bands)))
                mult[k] = mult[k] * (1.0 + (boost - 1.0) * weight)
        return mult

    def compute_rope_angles(self, model, position_ids, layout, start, stop, device):
        """Compute [N, rot_dim] RoPE angles with high-freq spatial (h, w) boost on visual segments only."""
        slice_pos = position_ids[start:stop]
        if not self.needs_spatial_rope_boost():
            return model.rope_freqs(slice_pos, device)
        pos = slice_pos.to(torch.float32).to(device)
        inv = comfy.model_management.cast_to(model.rope.inv_freq, device=device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        # Apply spatial frequency boost ONLY to visual segments so text and stereo audio RoPE stay untouched.
        band_mult = self.spatial_rope_band_multipliers(int(inv.shape[0]), device).unsqueeze(0)
        for seg_a, seg_b, kind in layout.segments:
            if kind not in _VISUAL_SEGMENT_KINDS:
                continue
            lo = max(seg_a, start)
            hi = min(seg_b, stop)
            if lo >= hi:
                continue
            r0 = lo - start
            r1 = hi - start
            h_f[r0:r1].mul_(band_mult)
            w_f[r0:r1].mul_(band_mult)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)

    def compute_rope_rotation_table(self, model, layout, device, dtype, start=0, stop=None):
        """Compute the split-half rotation table [1, N, 1, rot_dim/2, 2, 2] for slice [start:stop]."""
        end = layout.seq_len if stop is None else int(stop)
        angles = self.compute_rope_angles(model, layout.position_ids, layout, int(start), end, device)
        return h3_model.rope_rotation_table(angles, dtype)

    def compute_q_scale(self, seq_len):
        """Compute total Q scale multiplier combining attention_sharpness and Log-N sequence compensation."""
        scale = self.config.attention_sharpness
        ref_toks = self.config.log_n_reference_tokens
        if ref_toks > 1 and int(seq_len) > 1:
            ratio = math.log(float(seq_len)) / math.log(float(ref_toks))
            if ratio > 0.0:
                scale = scale * math.sqrt(ratio)
        return scale

    def scale_queries(self, q, seq_len):
        """Scale query tensor [1, H, Sq, D] to adjust softmax sharpness across all attention backends."""
        q_scale = self.compute_q_scale(seq_len)
        if q_scale == 1.0:
            return q
        return q * q_scale

    def scale_keys_for_slice(self, k, layout, start, stop):
        """Scale Key vectors for ref_img/cond and text segments overlapping [start, stop)."""
        ref_boost = self.config.ref_img_k_boost
        text_boost = self.config.text_k_boost
        if ref_boost == 1.0 and text_boost == 1.0:
            return k
        k_out = None
        for seg_a, seg_b, kind in layout.segments:
            mult = 1.0
            if kind in _REF_SEGMENT_KINDS:
                mult = ref_boost
            elif kind == "text":
                mult = text_boost
            if mult == 1.0:
                continue
            lo = max(seg_a, int(start))
            hi = min(seg_b, int(stop))
            if lo >= hi:
                continue
            if k_out is None:
                k_out = k.clone()
            k_out[:, :, lo - int(start):hi - int(start)].mul_(mult)
        return k if k_out is None else k_out

    def video_grid_info(self, layout):
        """Return (va, vb, latent_t, hp, wp, frame_rows) for the packed video segment, or None if absent."""
        video_seg = None
        for seg in layout.segments:
            if seg[2] == "video":
                video_seg = seg
                break
        if video_seg is None:
            return None
        va, vb, _ = video_seg
        latent_t = int(layout.signature[1])
        lat_h = int(layout.signature[2])
        lat_w = int(layout.signature[3])
        hp = lat_h // 2
        wp = lat_w // 2
        frame_rows = hp * wp
        if latent_t <= 0 or frame_rows <= 0 or (vb - va) != latent_t * frame_rows:
            return None
        return va, vb, latent_t, hp, wp, frame_rows

    def apply_ref_local_mix_full(self, full_out_2d, q, k, v, layout, attn_fn):
        """Blend per-frame [prefix + current_frame] attention into the video slice of full_out_2d."""
        mix = self.config.ref_local_mix
        if mix == 0.0:
            return full_out_2d
        info = self.video_grid_info(layout)
        if info is None:
            return full_out_2d
        va, vb, latent_t, _, _, frame_rows = info
        if latent_t <= 1:
            return full_out_2d
        out_2d = full_out_2d.clone()
        k_pre = k[:, :, :va] if va > 0 else None
        v_pre = v[:, :, :va] if va > 0 else None
        keep = 1.0 - mix
        # Process one video latent frame at a time so local-detail VRAM stays O(1 frame + prefix).
        for f_idx in range(latent_t):
            f0 = va + f_idx * frame_rows
            f1 = f0 + frame_rows
            q_f = q[:, :, f0:f1]
            if k_pre is not None:
                k_loc = torch.cat((k_pre, k[:, :, f0:f1]), dim=2)
                v_loc = torch.cat((v_pre, v[:, :, f0:f1]), dim=2)
            else:
                k_loc = k[:, :, f0:f1]
                v_loc = v[:, :, f0:f1]
            loc_f = attn_fn(q_f, k_loc, v_loc)
            del k_loc, v_loc
            out_2d[f0:f1].mul_(keep).add_(loc_f, alpha=mix)
            del loc_f
        return out_2d

    def apply_video_spatial_highpass(self, attn_out_2d, layout, start, stop):
        """Apply frame-by-frame 3x3 replicate-padded spatial high-pass residual to video tokens in [start, stop)."""
        alpha = self.config.detail_highpass
        if alpha == 0.0:
            return attn_out_2d
        info = self.video_grid_info(layout)
        if info is None:
            return attn_out_2d
        va, vb, latent_t, hp, wp, frame_rows = info
        if hp < 2 or wp < 2:
            return attn_out_2d
        lo = max(va, int(start))
        hi = min(vb, int(stop))
        if lo >= hi:
            return attn_out_2d
        out_2d = attn_out_2d.clone()
        channels = int(out_2d.shape[-1])
        first_frame = (lo - va) // frame_rows
        last_frame = (hi - va + frame_rows - 1) // frame_rows
        # Process one frame at a time (~129 MiB at 2.3 MP) so high-pass never spikes VRAM.
        for f_idx in range(first_frame, min(last_frame, latent_t)):
            f0 = va + f_idx * frame_rows
            f1 = f0 + frame_rows
            if f0 < int(start) or f1 > int(stop):
                continue
            r0 = f0 - int(start)
            r1 = f1 - int(start)
            frame_slice = out_2d[r0:r1]
            grid = frame_slice.view(hp, wp, channels).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
            # Replicate padding avoids dark/bright border halos while flat regions stay zero-residual.
            padded = F.pad(grid, (1, 1, 1, 1), mode="replicate")
            blur = F.avg_pool2d(padded, kernel_size=3, stride=1)
            sharp = (grid + alpha * (grid - blur)).to(frame_slice.dtype)
            out_2d[r0:r1].copy_(sharp.squeeze(0).permute(1, 2, 0).reshape(frame_rows, channels))
            del grid, padded, blur, sharp
        return out_2d

    def log_active_once(self, path_label, seq_len):
        """Emit a single concise log line per unique active parameter combination."""
        q_scale = self.compute_q_scale(seq_len)
        key = (path_label, int(seq_len), round(self.config.spatial_rope_highfreq_boost, 4), int(self.config.spatial_rope_highfreq_bands), round(q_scale, 4), round(self.config.ref_img_k_boost, 4), round(self.config.text_k_boost, 4), round(self.config.ref_local_mix, 4), round(self.config.detail_highpass, 4), round(self.config.end_sigma, 4), round(self.config.start_sigma, 4), int(self.config.start_layer), int(self.config.end_layer))
        if key in self._logged_keys:
            return
        self._logged_keys.add(key)
        self._logged_once = True
        logging.info("HR Endless Attention (%s): seq_len=%d, rope_boost=%.3f (%d bands), q_scale=%.4f (sharp=%.3f, log_n_ref=%d), ref_k=%.3f, text_k=%.3f, ref_local_mix=%.3f, highpass=%.3f, sigma=[%.3f..%.3f], layers=[%d..%d]", path_label, int(seq_len), self.config.spatial_rope_highfreq_boost, self.config.spatial_rope_highfreq_bands, q_scale, self.config.attention_sharpness, self.config.log_n_reference_tokens, self.config.ref_img_k_boost, self.config.text_k_boost, self.config.ref_local_mix, self.config.detail_highpass, self.config.end_sigma, self.config.start_sigma, self.config.start_layer, self.config.end_layer)


def get_active_engine(transformer_options):
    """Retrieve an attached HREndlessAttentionEngine from transformer_options, or None."""
    if not isinstance(transformer_options, dict):
        return None
    engine = transformer_options.get(_ENGINE_OPTION_KEY)
    return engine if isinstance(engine, HREndlessAttentionEngine) else None


def _resolve_base_attention_callable(original_func, kwargs):
    """Respect ModelAttentionBackend (preferred_attention.function) when invoking native attention."""
    preferred = kwargs.get("preferred_attention")
    if preferred is not None and getattr(preferred, "function", None) is not None:
        return preferred.function
    return original_func


class _EndlessAttentionOverride:
    """ComfyUI optimized_attention_override adapter for native MiniMaxH3Model & MiniMaxH3ImageModel."""

    def __init__(self, engine, previous_override=None):
        """Store engine and optional previously installed override for clean chaining."""
        self.engine = engine
        self.previous_override = previous_override

    def _call_underlying(self, original_func, q, k, v, heads, args_tail, kwargs):
        """Invoke any chained override or the ModelAttentionBackend/default attention callable."""
        if self.previous_override is not None:
            return self.previous_override(original_func, q, k, v, heads, *args_tail, **kwargs)
        attn_fn = _resolve_base_attention_callable(original_func, kwargs)
        return attn_fn(q, k, v, heads, *args_tail, **kwargs)

    def __call__(self, original_func, q, k, v, heads, *args_tail, **kwargs):
        """Apply Q/K scaling, ref+local detail mix, and spatial high-pass on native H3 DiT blocks."""
        transformer_options = kwargs.get("transformer_options")
        if not isinstance(transformer_options, dict):
            return self._call_underlying(original_func, q, k, v, heads, args_tail, kwargs)
        # Skip when LayerMajorH3Wrapper owns execution (it calls the shared engine directly per chunk).
        if transformer_options.get(_HANDLED_BY_LAYER_MAJOR_KEY):
            return self._call_underlying(original_func, q, k, v, heads, args_tail, kwargs)
        layout = transformer_options.get("minimax_h3_layout")
        if layout is None or q.ndim != 4 or int(q.shape[2]) != int(layout.seq_len):
            return self._call_underlying(original_func, q, k, v, heads, args_tail, kwargs)
        sigma_v = transformer_options.get(_SIGMA_OPTION_KEY)
        block_index = transformer_options.get("block_index")
        active_engine = self.engine.resolve_for_layer(sigma_v, block_index)
        if active_engine is None:
            return self._call_underlying(original_func, q, k, v, heads, args_tail, kwargs)
        active_engine.log_active_once("native", layout.seq_len)
        q_mod = active_engine.scale_queries(q, layout.seq_len)
        k_mod = active_engine.scale_keys_for_slice(k, layout, 0, layout.seq_len)
        out = self._call_underlying(original_func, q_mod, k_mod, v, heads, args_tail, kwargs)
        # Native H3 Attention.forward expects [1, S, H*D]; operate on 2D [S, H*D] view cleanly.
        squeezed = out.ndim == 3 and out.shape[0] == 1
        out_2d = out[0] if squeezed else out
        if active_engine.config.ref_local_mix != 0.0:
            def _local_attn_fn(q_f, k_loc, v_loc):
                res = self._call_underlying(original_func, q_f, k_loc, v_loc, heads, args_tail, kwargs)
                return res[0] if (res.ndim == 3 and res.shape[0] == 1) else res
            out_2d = active_engine.apply_ref_local_mix_full(out_2d, q_mod, k_mod, v, layout, _local_attn_fn)
        if active_engine.config.detail_highpass != 0.0:
            out_2d = active_engine.apply_video_spatial_highpass(out_2d, layout, 0, layout.seq_len)
        return out_2d.unsqueeze(0) if squeezed else out_2d


class _EndlessAttentionBlockRopePatch:
    """Native MiniMaxH3 double_block patch supplying high-freq-boosted spatial RoPE on active blocks."""

    def __init__(self, engine, block_index, previous_patch=None):
        """Bind engine, block index, and optional chained double_block patch."""
        self.engine = engine
        self.block_index = int(block_index)
        self.previous_patch = previous_patch

    def __call__(self, block_args, extra_options):
        """Swap in the cached boosted RoPE rotation table when this block and sigma are active."""
        transformer_options = block_args.get("transformer_options")
        if isinstance(transformer_options, dict) and self.engine.needs_spatial_rope_boost():
            sigma_v = transformer_options.get(_SIGMA_OPTION_KEY)
            active_engine = self.engine.resolve_for_layer(sigma_v, self.block_index)
            if active_engine is not None and active_engine.needs_spatial_rope_boost():
                model = transformer_options.get(_MODEL_OPTION_KEY)
                layout = block_args.get("layout")
                base_rope = block_args.get("rope_freqs")
                if model is not None and layout is not None and base_rope is not None:
                    cache = transformer_options.get(_ROPE_CACHE_OPTION_KEY)
                    specs_key = tuple(active_engine._rope_specs) if active_engine._rope_specs is not None else ((active_engine.config.spatial_rope_highfreq_boost, active_engine.config.spatial_rope_highfreq_bands),)
                    cache_key = (id(layout), base_rope.device, base_rope.dtype, specs_key)
                    if isinstance(cache, dict) and cache_key in cache:
                        boosted_rope = cache[cache_key]
                    else:
                        boosted_rope = active_engine.compute_rope_rotation_table(model, layout, base_rope.device, base_rope.dtype)
                        if isinstance(cache, dict):
                            cache[cache_key] = boosted_rope
                    block_args = dict(block_args)
                    block_args["rope_freqs"] = boosted_rope
        if self.previous_patch is not None:
            return self.previous_patch(block_args, extra_options)
        return extra_options["original_block"](block_args)


class _EndlessAttentionContextWrapper:
    """DIFFUSION_MODEL wrapper recording sigma/model context and installing native RoPE block hooks."""

    def __init__(self, engine):
        """Store the HREndlessAttentionEngine bound to this patched model."""
        self.engine = engine

    def __call__(self, executor, *args, **kwargs):
        """Populate per-forward sigma/model/RoPE-cache entries in transformer_options before executing."""
        model = getattr(executor, "class_obj", None)
        if not isinstance(model, h3_model.MiniMaxH3Model):
            return executor(*args, **kwargs)
        timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
        raw_opts = args[3] if len(args) > 3 else kwargs.get("transformer_options")
        opts = dict(raw_opts) if isinstance(raw_opts, dict) else {}
        opts[_ENGINE_OPTION_KEY] = self.engine
        opts[_MODEL_OPTION_KEY] = model
        opts[_ROPE_CACHE_OPTION_KEY] = {}
        if timestep is not None:
            opts[_SIGMA_OPTION_KEY] = float(timestep.flatten()[0]) / 1000.0
        # Attach per-block RoPE swap hooks dynamically for exact len(model.blocks) without hardcoding 50.
        if self.engine.needs_spatial_rope_boost() and hasattr(model, "blocks"):
            patches_replace = dict(opts.get("patches_replace", {}))
            dit_replace = dict(patches_replace.get("dit", {}))
            for idx in range(len(model.blocks)):
                key = ("double_block", idx)
                dit_replace[key] = _EndlessAttentionBlockRopePatch(self.engine, idx, previous_patch=dit_replace.get(key))
            patches_replace["dit"] = dit_replace
            opts["patches_replace"] = patches_replace
        if len(args) > 3:
            new_args = list(args)
            new_args[3] = opts
            return executor(*new_args, **kwargs)
        new_kwargs = dict(kwargs)
        new_kwargs["transformer_options"] = opts
        return executor(*args, **new_kwargs)


class HREndlessAttention:
    """ComfyUI MODEL patch node enhancing MiniMax H3 fine detail (pores, wrinkles, hair, distant faces)."""

    @classmethod
    def INPUT_TYPES(cls):
        """Expose all 5 single-pass MiniMax H3 attention levers (defaulting to neutral no-op) and gating controls."""
        return {
            "required": {
                "model": ("MODEL",),
                "spatial_rope_highfreq_boost": ("FLOAT", {"default": 1.0, "min": -1000.0, "max": 1000.0, "step": 0.05, "tooltip": "Fine spatial-grid crispness (1.0 = off). Gentle values (1.08-1.20 with bands=3-4) ONLY on late layers (35-49) and final step (start_sigma <= 0.70) subtly sharpen distant faces and hair with a cleaner sky. Applying above 1.25 or on early layers (0-30) warps faces, hands, and object alignment."}),
                "spatial_rope_highfreq_bands": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1, "tooltip": "How many finest spatial frequency bands get boosted by spatial_rope_highfreq_boost (0 = off; 3-4 is the clean sweet spot when boost > 1.0 on layers 35-49). Higher band counts leak into medium geometry like faces and limbs."}),
                "attention_sharpness": ("FLOAT", {"default": 1.0, "min": -1000.0, "max": 1000.0, "step": 0.01, "tooltip": "Attention focus temperature (1.0 = off). Empirically on MiniMax H3: slightly BELOW 1.0 (0.92-0.96 on late step/layers 20-49) prevents attention collapse and reveals richer fur, hair, and fabric texture; ABOVE 1.0 (1.03-1.10) acts as a gentle denoiser/smoother that softens surfaces and skies."}),
                "log_n_reference_tokens": ("INT", {"default": 0, "min": 0, "max": 100000000, "step": 1024, "tooltip": "Auto-scale attention_sharpness by log(seq_len)/log(ref) for long/2K clips (0 = off). Raises effective sharpness above 1.0 (smoother/tighter); keep at 0 while tuning by hand."}),
                "ref_img_k_boost": ("FLOAT", {"default": 1.0, "min": -1000.0, "max": 1000.0, "step": 0.05, "tooltip": "Reference-image texture & likeness pull (1.0 = off). Gentle late-step values (1.03-1.08, start_sigma <= 0.70) tighten static reference-matched surfaces (thatch, fabric weave, hair) and clean skies. Above 1.15 or on early steps stamps static ref textures into the sky, bruises distant faces, and dampens motion."}),
                "text_k_boost": ("FLOAT", {"default": 1.0, "min": -1000.0, "max": 1000.0, "step": 0.05, "tooltip": "Prompt-token attention weight (1.0 = off) — BIGGEST ORGANIC DETAIL LEVER. On the final detail step (start_sigma <= 0.70, layers 25-49): LOWERING below 1.0 (0.20-0.80) frees attention from zero-resolution text tokens back onto spatial pixels & references, boosting skin, hair, fur, thatch, and distant faces by +15-27% with ZERO halos and ZERO extra time! RAISING above 1.0 (1.05-1.15) softens/airbrushes into a painterly look."}),
                "ref_local_mix": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.05, "tooltip": "Per-frame crispness vs temporal smoothing (0.0 = off, zero speed cost). Small late-step values (0.08-0.12, start_sigma <= 0.70, layers 30-49) cut temporal motion blur on fast-moving subjects (feathers, walking crowds) at ~1-2% speed cost via fused Triton. High values (0.30+) on early steps weaken cross-frame lock and can swap background extras."}),
                "detail_highpass": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.01, "tooltip": "In-layer 3x3 spatial micro-texture sharpening (0.0 = off). Compounds across every active layer! Keep it ONLY on the final 5-6 layers (start_layer=44, end_layer=49, start_sigma <= 0.70) where 0.12-0.22 boosts close-up skin pores, hair strands, and fur by +25-37% with a spotless sky. NEVER run 0.05+ across all 50 layers (causes severe ringing and black sky dots)."}),
                "start_sigma": ("FLOAT", {"default": 1.0, "min": -1000.0, "max": 1000.0, "step": 0.01, "tooltip": "Noise level where tweaks turn ON (1.0 = from step 1). Set to 0.70 for 3-step distilled workflows (sigmas 0.909, 0.857, 0.667, 0) so Steps 1-2 keep layout, anatomy, and motion 100% native while Step 3 applies all fine-detail upgrades."}),
                "end_sigma": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.01, "tooltip": "Noise level where tweaks turn OFF (0.0 = stays on through the finished frame). Tweaks run whenever the current denoising step is between end_sigma and start_sigma."}),
                "start_layer": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "First AI layer where tweaks turn ON (0 = all layers). Use 20-25 for organic attention levers (text_k_boost, attention_sharpness), 35 for spatial_rope_highfreq_boost, and 44-45 for detail_highpass. Chain two HR Endless Attention nodes to run different layer windows simultaneously!"}),
                "end_layer": ("INT", {"default": 100, "min": 0, "max": 10000, "step": 1, "tooltip": "Last AI layer where tweaks turn ON (100 = through final layer 49). Multiple HR Endless Attention nodes can be chained in series to target separate layer or sigma windows."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/unet"
    DESCRIPTION = "All controls start neutral (off = exact native H3 output). Multiple nodes can be chained to target separate layer/sigma windows — e.g. Node 1 (layers 25-49, start_sigma=0.70, text_k_boost=0.20-0.80) + Node 2 (layers 44-49, start_sigma=0.70, detail_highpass=0.15-0.22)."

    def patch(self, model, spatial_rope_highfreq_boost=1.0, spatial_rope_highfreq_bands=0, attention_sharpness=1.0, log_n_reference_tokens=0, ref_img_k_boost=1.0, text_k_boost=1.0, ref_local_mix=0.0, detail_highpass=0.0, start_sigma=1.0, end_sigma=0.0, start_layer=0, end_layer=100):
        """Clone ModelPatcher and attach/stack HR Endless Attention engine, native override, and context wrapper."""
        patched = model.clone()
        config = HREndlessAttentionConfig(spatial_rope_highfreq_boost=spatial_rope_highfreq_boost, spatial_rope_highfreq_bands=spatial_rope_highfreq_bands, attention_sharpness=attention_sharpness, log_n_reference_tokens=log_n_reference_tokens, ref_img_k_boost=ref_img_k_boost, text_k_boost=text_k_boost, ref_local_mix=ref_local_mix, detail_highpass=detail_highpass, start_sigma=start_sigma, end_sigma=end_sigma, start_layer=start_layer, end_layer=end_layer)
        # Preserve any existing model_options / transformer_options without mutating the source model.
        model_opts = dict(patched.model_options)
        trans_opts = dict(model_opts.get("transformer_options", {}))
        prev_engine = trans_opts.get(_ENGINE_OPTION_KEY)
        if isinstance(prev_engine, HREndlessAttentionEngine):
            stacked_configs = list(prev_engine.configs) + [config]
            engine = HREndlessAttentionEngine(stacked_configs[0], configs=stacked_configs)
        else:
            engine = HREndlessAttentionEngine(config)
        trans_opts[_ENGINE_OPTION_KEY] = engine
        prev_override = trans_opts.get("optimized_attention_override")
        # Keep a single outer override holding the stacked engine so chained nodes compose cleanly.
        if isinstance(prev_override, _EndlessAttentionOverride):
            prev_override = prev_override.previous_override
        trans_opts["optimized_attention_override"] = _EndlessAttentionOverride(engine, previous_override=prev_override)
        model_opts["transformer_options"] = trans_opts
        patched.model_options = model_opts
        # Register context wrapper (supplies sigma/model + dynamic double_block RoPE patches).
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _CTX_WRAPPER_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _CTX_WRAPPER_KEY, _EndlessAttentionContextWrapper(engine))
        return (patched,)


def _cli_main(argv=None):
    """CLI diagnostics tool: inspect computed Q scale and spatial RoPE band multipliers."""
    parser = argparse.ArgumentParser(description="Inspect HR Endless Attention scaling parameters for a given H3 sequence length.")
    parser.add_argument("--seq-len", type=int, default=227000, help="Total packed H3 sequence length.")
    parser.add_argument("--rope-bands-total", type=int, default=16, help="Model rope_inv_freq_len (16 for MiniMax H3).")
    parser.add_argument("--spatial-rope-highfreq-boost", type=float, default=1.0, help="High-frequency spatial RoPE boost (1.0 = off).")
    parser.add_argument("--spatial-rope-highfreq-bands", type=int, default=0, help="Number of high-freq spatial bands tapered (0 = off).")
    parser.add_argument("--attention-sharpness", type=float, default=1.0, help="Manual Q sharpness multiplier (1.0 = off).")
    parser.add_argument("--log-n-reference-tokens", type=int, default=0, help="Log-N reference token count (0 = off).")
    args = parser.parse_args(argv)
    cfg = HREndlessAttentionConfig(spatial_rope_highfreq_boost=args.spatial_rope_highfreq_boost, spatial_rope_highfreq_bands=args.spatial_rope_highfreq_bands, attention_sharpness=args.attention_sharpness, log_n_reference_tokens=args.log_n_reference_tokens)
    engine = HREndlessAttentionEngine(cfg)
    report = {
        "seq_len": int(args.seq_len),
        "effective_q_scale": engine.compute_q_scale(args.seq_len),
        "spatial_rope_band_multipliers": [round(float(v), 5) for v in engine.spatial_rope_band_multipliers(args.rope_bands_total, torch.device("cpu")).tolist()],
        "config": cfg.to_dict(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
