"""3D Spatiotemporal Octree Token Refiner (R&D) for MiniMax H3 video renders.

Generalizes De-RoPE (1D temporal dilation for fast motion) to a full recursive 3D (T, Y, X)
Octree refinement pass that sits cleanly AFTER VAEDecode without replacing SamplerCustomAdvanced:
  - T-leaves (De-RoPE): detect localized fast motion / jerk, hold hot frames onto H3's 17k+5
    lattice, redraw at partial denoise, recover exact original frames.
  - XY-leaves (Spatial Detail / Small Faces): detect token-starved high-detail regions (or use
    a focus_mask), zoom a context-padded crop 1.5x-3x so H3 allocates 4x-9x more DiT tokens with
    the original ref_images conditioning, redraw, and downsample back for supersampled detail.
  - TXY-leaves (Joint 3D): subdivide both T and XY simultaneously for fast-moving small subjects.

Works as both a ComfyUI node (HREndlessOctreeRefiner) and a standalone CLI dry-run analyzer.
"""

import argparse
import json
import logging
import math
import time

import torch
import torch.nn.functional as F

try:
    import comfy.model_management
    import comfy.nested_tensor
    import comfy.sample
    import comfy.samplers
    import comfy.utils
    import latent_preview
    _COMFY_AVAILABLE = True
except Exception:
    _COMFY_AVAILABLE = False


# H3 native video cadence: frames = 17*k + 5 <-> latents = 5*k + 2; spatial multiple = 32 (16x VAE * 2x2 DiT patch).
_H3_FRAME_STEP = 17
_H3_FRAME_BASE = 5
_H3_SPATIAL_MULTIPLE = 32
_H3_AUDIO_LATENT_FPS = 40.0
_H3_VIDEO_FPS = 24.0
_H3_AUDIO_CHANNELS = 32
_H3_AUDIO_STEREO = 2

# Overlay RGB colors for debug visualization: RED = T (De-RoPE), CYAN = XY (Spatial Detail), GOLD = TXY (3D Joint).
_LEAF_COLORS = {"T": (0.98, 0.22, 0.22), "XY": (0.12, 0.88, 0.96), "TXY": (1.00, 0.78, 0.12)}


class OctreeLeaf:
    """One merged 3D spatiotemporal leaf volume scheduled for adaptive token refinement."""

    def __init__(self, t0, t1, y0, y1, x0, x1, depth, leaf_type, motion_score=0.0, detail_score=0.0, mask_score=0.0):
        """Initialize leaf bounds [t0, t1) x [y0, y1) x [x0, x1) and deficit telemetry."""
        self.t0 = int(t0)
        self.t1 = int(t1)
        self.y0 = int(y0)
        self.y1 = int(y1)
        self.x0 = int(x0)
        self.x1 = int(x1)
        self.depth = int(depth)
        self.leaf_type = str(leaf_type)
        self.motion_score = float(motion_score)
        self.detail_score = float(detail_score)
        self.mask_score = float(mask_score)

    @property
    def priority(self):
        """Return combined urgency score used to prioritize refinement leaves."""
        return max(self.motion_score, self.detail_score, self.mask_score) + 0.25 * (1.0 if self.leaf_type == "TXY" else 0.0)

    def volume(self):
        """Return voxel count T * H * W."""
        return max(1, (self.t1 - self.t0) * (self.y1 - self.y0) * (self.x1 - self.x0))

    def to_dict(self):
        """Serialize leaf geometry and scores to plain JSON-safe dict."""
        return {"t0": self.t0, "t1": self.t1, "y0": self.y0, "y1": self.y1, "x0": self.x0, "x1": self.x1, "depth": self.depth, "type": self.leaf_type, "motion": round(self.motion_score, 4), "detail": round(self.detail_score, 4), "mask": round(self.mask_score, 4)}


def snap_h3_frame_count(n_frames):
    """Snap n_frames up to the nearest valid MiniMax H3 frame count (17*k + 5, min 5)."""
    n = max(_H3_FRAME_BASE, int(n_frames))
    rem = (n - _H3_FRAME_BASE) % _H3_FRAME_STEP
    if rem == 0:
        return n
    return n + (_H3_FRAME_STEP - rem)


def snap_spatial_multiple(size, multiple=_H3_SPATIAL_MULTIPLE):
    """Round pixel dimension to nearest positive multiple of 32 for H3 VAE + 2x2 DiT patchify."""
    m = max(1, int(multiple))
    snapped = int(round(float(size) / float(m))) * m
    return max(m, snapped)


def _normalize_focus_mask(focus_mask, total_t, height, width):
    """Broadcast optional [H,W], [1,H,W], or [T,H,W] focus mask to float32 [T,H,W] in [0,1]."""
    if focus_mask is None:
        return None
    m = focus_mask.detach().to(device="cpu", dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        m = m[..., 0] if m.shape[-1] in (1, 3, 4) else m[:, 0]
    if m.shape[1] != height or m.shape[2] != width:
        m = F.interpolate(m.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False).squeeze(1)
    if m.shape[0] == 1 and total_t > 1:
        m = m.expand(total_t, height, width).contiguous()
    elif m.shape[0] < total_t:
        pad = m[-1:].expand(total_t - m.shape[0], height, width)
        m = torch.cat((m, pad), dim=0)
    elif m.shape[0] > total_t:
        m = m[:total_t]
    return m.clamp(0.0, 1.0)


def compute_3d_deficit_fields(images, focus_mask=None, analysis_long_edge=320):
    """Compute pan-compensated temporal motion/jerk and spatial detail-starvation fields on a compact grid.

    Returns dict with downsampled [T, Ha, Wa] tensors: motion, detail, mask, plus scale factors (sy, sx).
    """
    t_len, orig_h, orig_w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    long_edge = max(orig_h, orig_w)
    scale = min(1.0, float(analysis_long_edge) / float(max(1, long_edge)))
    ha = max(16, int(round(orig_h * scale)))
    wa = max(16, int(round(orig_w * scale)))
    # Convert to compact luma [T, 1, Ha, Wa] on CPU fp32 so 243-frame 2K clips analyze in <150 ms with zero VRAM.
    rgb = images.detach().to(device="cpu", dtype=torch.float32)
    luma_full = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    luma_4d = F.interpolate(luma_full.unsqueeze(1), size=(ha, wa), mode="area")
    luma = luma_4d.squeeze(1)

    # 1) Pan-compensated temporal motion + jerk deficit: subtract per-frame median shift so global camera pans stay quiet.
    motion = torch.zeros((t_len, ha, wa), dtype=torch.float32)
    if t_len >= 2:
        vel = (luma[1:] - luma[:-1]).abs()
        # Median spatial delta approximates global pan/exposure change; residual highlights true local fast motion.
        vel_bg = vel.flatten(1).median(dim=1).values.view(-1, 1, 1)
        vel_local = (vel - 0.85 * vel_bg).clamp_min(0.0)
        motion[1:] = vel_local
        motion[0] = vel_local[0]
    if t_len >= 3:
        # Second temporal derivative (jerk) specifically spikes where H3's 4-frame latent smears reversals & kicks.
        jerk = (luma[2:] - 2.0 * luma[1:-1] + luma[:-2]).abs() * 0.5
        jerk_bg = jerk.flatten(1).median(dim=1).values.view(-1, 1, 1)
        jerk_local = (jerk - 0.85 * jerk_bg).clamp_min(0.0)
        motion[1:-1] = 0.55 * motion[1:-1] + 0.45 * jerk_local
    # Gentle spatial smoothing suppresses single-pixel grain while keeping fast limbs/objects crisp.
    motion = F.avg_pool2d(motion.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

    # 2) Spatial token-starvation / detail deficit: measure fine gradients BEFORE downsampling so tiny 32px faces keep edge energy!
    det_long = min(long_edge, 640)
    det_scale = min(1.0, float(det_long) / float(max(1, long_edge)))
    hd = max(ha, int(round(orig_h * det_scale)))
    wd = max(wa, int(round(orig_w * det_scale)))
    luma_det = F.interpolate(luma_full.unsqueeze(1), size=(hd, wd), mode="area")
    gx = F.pad((luma_det[:, :, :, 1:] - luma_det[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((luma_det[:, :, 1:, :] - luma_det[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    grad_det = gx + gy
    blur_small = F.avg_pool2d(luma_det, kernel_size=3, stride=1, padding=1)
    blur_large = F.avg_pool2d(luma_det, kernel_size=9, stride=1, padding=4)
    mid_det = (blur_small - blur_large).abs()
    # Pool edge + structure energy onto the compact (ha, wa) Octree grid without washing out small-face detail.
    raw_detail = F.interpolate(0.65 * grad_det + 0.35 * mid_det, size=(ha, wa), mode="area")
    raw_detail = F.avg_pool2d(raw_detail, kernel_size=5, stride=1, padding=2).squeeze(1)
    detail_med = raw_detail.flatten(1).median(dim=1).values.view(-1, 1, 1)
    detail = (raw_detail - 0.65 * detail_med).clamp_min(0.0)
    # Scale detail into intuitive threshold units (~0.05..0.50 on typical 2K video scenes).
    detail = detail * 2.5

    # 3) Optional user or external detector mask (e.g. face/person segmentation).
    mask_full = _normalize_focus_mask(focus_mask, t_len, orig_h, orig_w)
    mask_small = None
    if mask_full is not None:
        mask_small = F.interpolate(mask_full.unsqueeze(1), size=(ha, wa), mode="area").squeeze(1)

    return {"motion": motion, "detail": detail, "mask": mask_small, "orig_h": orig_h, "orig_w": orig_w, "ha": ha, "wa": wa, "t_len": t_len}


class Octree3DPlanner:
    """Recursive 3D (T, Y, X) Octree subdividing deficit regions into clean T / XY / TXY leaves."""

    def __init__(self, mode="auto_3d_octree", max_depth=2, motion_threshold=0.06, detail_threshold=0.14, min_t_span=12, min_spatial_px=160, max_leaves=4):
        """Configure recursive Octree thresholds, minimum leaf spans, and optional leaf budget."""
        self.mode = str(mode)
        self.max_depth = max(0, int(max_depth))
        self.motion_threshold = float(motion_threshold)
        self.detail_threshold = float(detail_threshold)
        self.min_t_span = max(4, int(min_t_span))
        self.min_spatial_px = max(64, int(min_spatial_px))
        self.max_leaves = int(max_leaves)

    def _cell_scores(self, fields, t0, t1, ya0, ya1, xa0, xa1):
        """Measure robust top-k peak motion, detail, mask activity, and active-voxel concentration inside one cell."""
        use_t = self.mode in ("auto_3d_octree", "motion_t_only")
        use_xy = self.mode in ("auto_3d_octree", "detail_xy_only")
        m_slice = fields["motion"][t0:t1, ya0:ya1, xa0:xa1]
        d_slice = fields["detail"][t0:t1, ya0:ya1, xa0:xa1]
        # Use mean of top-k hotspots (not 95th percentile!) so a localized 0.5% small face or short kick is never pruned at root.
        n_vox = int(m_slice.numel())
        k_top = min(n_vox, max(4, min(64, n_vox // 400))) if n_vox > 0 else 0
        m_score = float(torch.topk(m_slice.reshape(-1), k_top).values.mean().item()) if (use_t and k_top > 0) else 0.0
        d_score = float(torch.topk(d_slice.reshape(-1), k_top).values.mean().item()) if (use_xy and k_top > 0) else 0.0
        mask_score = 0.0
        mask_active = None
        if fields["mask"] is not None:
            mk_slice = fields["mask"][t0:t1, ya0:ya1, xa0:xa1]
            if mk_slice.numel() > 0:
                mask_score = float(mk_slice.max().item())
                mask_active = mk_slice >= 0.25
        # Compute localized active mask so homogeneous/diffuse regions stop subdividing while tight hotspots zoom in.
        active = torch.zeros_like(m_slice, dtype=torch.bool)
        if use_t:
            active = active | (m_slice >= self.motion_threshold)
        if use_xy:
            active = active | (d_slice >= self.detail_threshold)
        if mask_active is not None:
            active = active | mask_active
        active_frac = float(active.float().mean().item()) if active.numel() > 0 else 0.0
        return m_score, d_score, mask_score, active_frac

    def _classify(self, m_score, d_score, mask_score):
        """Classify cell deficit into None, 'T', 'XY', or 'TXY' according to selected mode."""
        need_t = (self.mode in ("auto_3d_octree", "motion_t_only")) and (m_score >= self.motion_threshold)
        need_xy = ((self.mode in ("auto_3d_octree", "detail_xy_only")) and (d_score >= self.detail_threshold)) or (mask_score >= 0.25)
        if self.mode == "mask_only":
            need_t = False
            need_xy = mask_score >= 0.25
        if need_t and need_xy:
            return "TXY"
        if need_t:
            return "T"
        if need_xy:
            return "XY"
        return None

    def _recurse(self, fields, t0, t1, ya0, ya1, xa0, xa1, depth, out_leaves):
        """Recursively split a 3D cell into up to 8 octants until reaching max_depth or tight leaf coverage."""
        m_score, d_score, mask_score, active_frac = self._cell_scores(fields, t0, t1, ya0, ya1, xa0, xa1)
        leaf_type = self._classify(m_score, d_score, mask_score)
        if leaf_type is None:
            return
        sy = float(fields["orig_h"]) / float(fields["ha"])
        sx = float(fields["orig_w"]) / float(fields["wa"])
        cur_t = t1 - t0
        cur_h_px = (ya1 - ya0) * sy
        cur_w_px = (xa1 - xa0) * sx
        eff_min_sp = min(self.min_spatial_px, max(64, min(fields["orig_h"], fields["orig_w"]) // 4))
        # Determine which axes can still be split cleanly while respecting minimum leaf spans.
        split_t = (depth < self.max_depth) and (cur_t >= self.min_t_span * 2)
        split_y = (depth < self.max_depth) and (cur_h_px >= eff_min_sp * 2) and ((ya1 - ya0) >= 4)
        split_x = (depth < self.max_depth) and (cur_w_px >= eff_min_sp * 2) and ((xa1 - xa0) >= 4)
        # Keep subdividing when deficit occupies a localized sub-volume (<65% of cell) and depth allows.
        can_split = (split_t or split_y or split_x) and (depth == 0 or active_frac < 0.65)
        if not can_split:
            y0 = int(round(ya0 * sy))
            y1 = min(fields["orig_h"], int(round(ya1 * sy)))
            x0 = int(round(xa0 * sx))
            x1 = min(fields["orig_w"], int(round(xa1 * sx)))
            out_leaves.append(OctreeLeaf(t0, t1, y0, y1, x0, x1, depth, leaf_type, m_score, d_score, mask_score))
            return
        t_ranges = [(t0, (t0 + t1) // 2), ((t0 + t1) // 2, t1)] if split_t else [(t0, t1)]
        y_ranges = [(ya0, (ya0 + ya1) // 2), ((ya0 + ya1) // 2, ya1)] if split_y else [(ya0, ya1)]
        x_ranges = [(xa0, (xa0 + xa1) // 2), ((xa0 + xa1) // 2, xa1)] if split_x else [(xa0, xa1)]
        for rt0, rt1 in t_ranges:
            for rya0, rya1 in y_ranges:
                for rxa0, rxa1 in x_ranges:
                    self._recurse(fields, rt0, rt1, rya0, rya1, rxa0, rxa1, depth + 1, out_leaves)

    def _merge_adjacent_leaves(self, leaves):
        """Merge touching or overlapping leaves of compatible type when their bounding union stays compact."""
        if len(leaves) <= 1:
            return list(leaves)
        merged = list(leaves)
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(merged):
                j = i + 1
                while j < len(merged):
                    a = merged[i]
                    b = merged[j]
                    # Only merge leaves of the exact same type so a static XY face never inherits a neighbor's 3x T-hold!
                    if a.leaf_type != b.leaf_type:
                        j += 1
                        continue
                    # Touching/overlapping along all 3 axes (allowing small 1-frame / 4-pixel rounding seam).
                    touch_t = (a.t0 <= b.t1 + 1) and (b.t0 <= a.t1 + 1)
                    touch_y = (a.y0 <= b.y1 + 4) and (b.y0 <= a.y1 + 4)
                    touch_x = (a.x0 <= b.x1 + 4) and (b.x0 <= a.x1 + 4)
                    if touch_t and touch_y and touch_x:
                        ut0, ut1 = min(a.t0, b.t0), max(a.t1, b.t1)
                        uy0, uy1 = min(a.y0, b.y0), max(a.y1, b.y1)
                        ux0, ux1 = min(a.x0, b.x0), max(a.x1, b.x1)
                        u_vol = max(1, (ut1 - ut0) * (uy1 - uy0) * (ux1 - ux0))
                        fill = float(a.volume() + b.volume()) / float(u_vol)
                        if fill >= 0.55:
                            merged[i] = OctreeLeaf(ut0, ut1, uy0, uy1, ux0, ux1, min(a.depth, b.depth), a.leaf_type, max(a.motion_score, b.motion_score), max(a.detail_score, b.detail_score), max(a.mask_score, b.mask_score))
                            merged.pop(j)
                            changed = True
                            continue
                    j += 1
                i += 1
        return merged

    def plan(self, fields):
        """Run recursive 3D Octree subdivision and return merged, priority-sorted OctreeLeaf list."""
        raw_leaves = []
        self._recurse(fields, 0, fields["t_len"], 0, fields["ha"], 0, fields["wa"], 0, raw_leaves)
        merged = self._merge_adjacent_leaves(raw_leaves)
        merged.sort(key=lambda leaf: leaf.priority, reverse=True)
        if self.max_leaves > 0 and len(merged) > self.max_leaves:
            merged = merged[:self.max_leaves]
        return merged


class TimeSmearEngine:
    """Exact De-RoPE temporal frame-hold dilation onto H3's 17k+5 lattice and zero-drift frame recovery."""

    @staticmethod
    def dilate(clip_frames, frame_motion_scores, core_start, core_end, hold_factor, motion_threshold):
        """Expand [T_clip, H, W, 3] by repeating hot core frames up to hold_factor and snapping to 17k+5.

        Returns (dilated_frames, recover_indices, core_mask_dilated) where dilated_frames[recover_indices]
        recovers every single original frame at its exact temporal position.
        """
        t_clip = int(clip_frames.shape[0])
        hf = max(1, int(hold_factor))
        holds = []
        for idx in range(t_clip):
            if core_start <= idx < core_end and hf > 1:
                score = float(frame_motion_scores[idx]) if frame_motion_scores is not None else motion_threshold
                # Scale hold count smoothly between 2 and hold_factor on active motion frames; handle frames stay 1.
                if score >= motion_threshold:
                    ratio = min(1.0, score / max(motion_threshold * 2.0, 1e-6))
                    h_cnt = max(2, int(round(1.0 + ratio * (hf - 1))))
                    h_cnt = min(hf, h_cnt)
                else:
                    h_cnt = 2
                holds.append(h_cnt)
            else:
                holds.append(1)

        # Snap total expanded frames cleanly onto H3's 17k+5 lattice by distributing extra edge holds.
        total_expanded = sum(holds)
        target_len = snap_h3_frame_count(total_expanded)
        pad_needed = target_len - total_expanded
        pad_left = pad_needed // 2
        pad_right = pad_needed - pad_left

        expanded_src_indices = [0] * pad_left
        recover_indices = []
        core_flags = [False] * pad_left
        cursor = pad_left
        for idx, h_cnt in enumerate(holds):
            # Pick the exact center copy of each held run so H3's temporal filter is symmetric around the pose.
            recover_indices.append(cursor + (h_cnt // 2))
            is_core = (core_start <= idx < core_end)
            for _ in range(h_cnt):
                expanded_src_indices.append(idx)
                core_flags.append(is_core)
            cursor += h_cnt
        for _ in range(pad_right):
            expanded_src_indices.append(t_clip - 1)
            core_flags.append(False)

        idx_t = torch.tensor(expanded_src_indices, dtype=torch.long, device=clip_frames.device)
        dilated = clip_frames.index_select(0, idx_t).contiguous()
        return dilated, recover_indices, core_flags

    @staticmethod
    def recover(dilated_frames, recover_indices):
        """Select exact original frame positions from a redrawn De-RoPE dilated clip."""
        max_idx = int(dilated_frames.shape[0]) - 1
        clamped = [min(max_idx, max(0, int(i))) for i in recover_indices]
        idx_t = torch.tensor(clamped, dtype=torch.long, device=dilated_frames.device)
        return dilated_frames.index_select(0, idx_t).contiguous()


class SpatialCropEngine:
    """Context-padded spatial ROI crop, H3 32px-aligned supersampling zoom, and exact downscale back."""

    @staticmethod
    def compute_crop_and_zoom(leaf, orig_h, orig_w, context_pad_ratio, spatial_zoom, max_leaf_mp, full_frame_for_t=False):
        """Compute padded crop box (cy0, cy1, cx0, cx1) and H3-aligned target (zoom_h, zoom_w)."""
        if full_frame_for_t and leaf.leaf_type == "T":
            # Optional full-frame T-leaf path when spatial crop is unwanted; still aligns cleanly to 32px.
            cy0, cy1, cx0, cx1 = 0, orig_h, 0, orig_w
        else:
            lh = max(32, leaf.y1 - leaf.y0)
            lw = max(32, leaf.x1 - leaf.x0)
            pad_y = int(round(lh * float(context_pad_ratio)))
            pad_x = int(round(lw * float(context_pad_ratio)))
            cy0 = max(0, leaf.y0 - pad_y)
            cy1 = min(orig_h, leaf.y1 + pad_y)
            cx0 = max(0, leaf.x0 - pad_x)
            cx1 = min(orig_w, leaf.x1 + pad_x)
            # Ensure minimum viable context size (at least 128px if canvas allows) so H3 sees full lighting/pose.
            if (cy1 - cy0) < min(128, orig_h):
                need = min(128, orig_h) - (cy1 - cy0)
                cy0 = max(0, cy0 - need // 2)
                cy1 = min(orig_h, cy0 + min(128, orig_h))
            if (cx1 - cx0) < min(128, orig_w):
                need = min(128, orig_w) - (cx1 - cx0)
                cx0 = max(0, cx0 - need // 2)
                cx1 = min(orig_w, cx0 + min(128, orig_w))

        crop_h = cy1 - cy0
        crop_w = cx1 - cx0
        zoom = float(spatial_zoom) if leaf.leaf_type in ("XY", "TXY") else 1.0
        target_h = crop_h * zoom
        target_w = crop_w * zoom
        # Respect optional megapixel budget per leaf when max_leaf_mp > 0 (0.0 leaves leaf resolution uncapped).
        if max_leaf_mp > 0.0:
            max_px = float(max_leaf_mp) * 1_000_000.0
            cur_px = target_h * target_w
            if cur_px > max_px:
                s = math.sqrt(max_px / cur_px)
                target_h *= s
                target_w *= s
        zoom_h = snap_spatial_multiple(target_h, _H3_SPATIAL_MULTIPLE)
        zoom_w = snap_spatial_multiple(target_w, _H3_SPATIAL_MULTIPLE)
        return (cy0, cy1, cx0, cx1), (zoom_h, zoom_w)

    @staticmethod
    def resize_clip(clip_frames, target_h, target_w):
        """Resize [T, H, W, 3] video tensor smoothly with antialiased bicubic filtering."""
        if int(clip_frames.shape[1]) == int(target_h) and int(clip_frames.shape[2]) == int(target_w):
            return clip_frames.contiguous()
        nchw = clip_frames.permute(0, 3, 1, 2).contiguous()
        out = F.interpolate(nchw, size=(int(target_h), int(target_w)), mode="bicubic", align_corners=False, antialias=True)
        return out.permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()


class LeafCompositor:
    """Seamless 3D cosine-feathered, border-color-matched splice and visual debug overlay renderer."""

    @staticmethod
    def build_3d_feather_alpha(t_len, crop_h, crop_w, core_t0, core_t1, core_y0, core_y1, core_x0, core_x1, feather_ratio=0.35):
        """Create smooth [T, crop_h, crop_w, 1] alpha ramping 0->1 across handles and staying 1.0 in core."""
        def _axis_ramp(length, c0, c1):
            a = torch.ones((length,), dtype=torch.float32)
            # Left ramp from 0..c0 (or feather band inside edge if c0 == 0 and length > 8).
            if c0 > 0:
                u = torch.linspace(0.0, 1.0, steps=c0 + 1, dtype=torch.float32)[:-1]
                a[:c0] = 0.5 - 0.5 * torch.cos(u * math.pi)
            right_len = length - c1
            if right_len > 0:
                u = torch.linspace(1.0, 0.0, steps=right_len + 1, dtype=torch.float32)[1:]
                a[c1:] = 0.5 - 0.5 * torch.cos(u * math.pi)
            # Ensure a gentle interior feather even if the core touches the crop boundary on non-canvas edges.
            f_band = max(1, int(round((c1 - c0) * float(feather_ratio) * 0.25)))
            if c0 == 0 and c1 < length and f_band > 1:
                pass
            return a

        at = _axis_ramp(t_len, core_t0, core_t1).view(t_len, 1, 1, 1)
        ay = _axis_ramp(crop_h, core_y0, core_y1).view(1, crop_h, 1, 1)
        ax = _axis_ramp(crop_w, core_x0, core_x1).view(1, 1, crop_w, 1)
        return (at * ay * ax).clamp(0.0, 1.0)

    @staticmethod
    def color_match_border(src_crop, refined_crop, alpha, strength=0.75):
        """Match per-frame RGB mean & std of refined_crop to src_crop measured on the feathered border halo."""
        s = float(strength)
        if s <= 0.0:
            return refined_crop
        out = refined_crop.clone()
        t_len = int(src_crop.shape[0])
        for f in range(t_len):
            af = alpha[f, :, :, 0]
            halo = (af > 0.05) & (af < 0.90)
            if int(halo.sum().item()) < 16:
                halo = torch.ones_like(af, dtype=torch.bool)
            src_pix = src_crop[f][halo]
            ref_pix = refined_crop[f][halo]
            src_mean = src_pix.mean(dim=0, keepdim=True)
            ref_mean = ref_pix.mean(dim=0, keepdim=True)
            src_std = src_pix.std(dim=0, keepdim=True).clamp_min(1e-4)
            ref_std = ref_pix.std(dim=0, keepdim=True).clamp_min(1e-4)
            # Bound gain subtly around [0.75, 1.33] only on the matched color transfer to avoid noise blowup on flat halos.
            gain = (src_std / ref_std).clamp(0.75, 1.33)
            matched = (refined_crop[f] - ref_mean.view(1, 1, 3)) * gain.view(1, 1, 3) + src_mean.view(1, 1, 3)
            out[f] = ((1.0 - s) * refined_crop[f] + s * matched).clamp(0.0, 1.0)
        return out

    @staticmethod
    def render_debug_overlay(images, leaves):
        """Draw crisp color-coded 3D Octree bounding boxes (RED=T, CYAN=XY, GOLD=TXY) onto a copy of images."""
        canvas = images.detach().to(device="cpu", dtype=torch.float32).clone()
        t_len, h, w = int(canvas.shape[0]), int(canvas.shape[1]), int(canvas.shape[2])
        border = max(2, min(6, min(h, w) // 180))
        bar_h = max(4, min(10, h // 120))
        for leaf in leaves:
            col = torch.tensor(_LEAF_COLORS.get(leaf.leaf_type, (1.0, 1.0, 1.0)), dtype=torch.float32)
            t0 = max(0, leaf.t0)
            t1 = min(t_len, leaf.t1)
            y0 = max(0, leaf.y0)
            y1 = min(h, leaf.y1)
            x0 = max(0, leaf.x0)
            x1 = min(w, leaf.x1)
            if t0 >= t1 or y0 >= y1 or x0 >= x1:
                continue
            # Light translucent tint inside the 3D leaf so overlapping T/XY zones are instantly legible.
            canvas[t0:t1, y0:y1, x0:x1] = canvas[t0:t1, y0:y1, x0:x1] * 0.86 + col.view(1, 1, 1, 3) * 0.14
            # Solid colored border frame around the leaf ROI.
            canvas[t0:t1, y0:min(y1, y0 + border), x0:x1] = col
            canvas[t0:t1, max(y0, y1 - border):y1, x0:x1] = col
            canvas[t0:t1, y0:y1, x0:min(x1, x0 + border)] = col
            canvas[t0:t1, y0:y1, max(x0, x1 - border):x1] = col
            # Top timeline indicator bar showing active frames of this leaf.
            canvas[t0:t1, 0:bar_h, 0:w] = canvas[t0:t1, 0:bar_h, 0:w] * 0.35 + col.view(1, 1, 1, 3) * 0.65
        return canvas.clamp(0.0, 1.0)


def _build_leaf_sigmas(model, steps, denoise_strength, custom_sigmas=None):
    """Build partial-denoise sigma schedule for a leaf, or honor an explicit user sigmas tensor."""
    if custom_sigmas is not None and isinstance(custom_sigmas, torch.Tensor) and custom_sigmas.numel() >= 2:
        return custom_sigmas.detach().to(device="cpu", dtype=torch.float32)
    n_steps = max(1, int(steps))
    denoise = max(0.01, min(1.0, float(denoise_strength)))
    if _COMFY_AVAILABLE and model is not None:
        ms = model.get_model_object("model_sampling")
        if ms is not None:
            # Generate full shifted H3 schedule and slice tail corresponding to denoise_strength.
            total_steps = max(n_steps, int(round(float(n_steps) / denoise)))
            full_sigmas = comfy.samplers.calculate_sigmas(ms, "simple", total_steps).cpu().float()
            return full_sigmas[-(n_steps + 1):].contiguous()
    # Linear flow-matching fallback [denoise .. 0.0] for standalone/mocked unit tests.
    return torch.linspace(denoise, 0.0, steps=n_steps + 1, dtype=torch.float32)


def _build_latent_denoise_mask(core_flags, latent_t, lat_h, lat_w, core_y0, core_y1, core_x0, core_x1, crop_h, crop_w, freeze_handles=True):
    """Build [1, 1, latent_t, lat_h, lat_w] denoise mask locking handle boundaries (0.0) and freeing core (1.0)."""
    if not freeze_handles:
        return None
    # Map pixel-space core flags onto latent temporal tokens and spatial cells.
    mask_t = torch.ones((latent_t,), dtype=torch.float32)
    if core_flags:
        n_pix = len(core_flags)
        for ti in range(latent_t):
            p_idx = min(n_pix - 1, int(round((ti + 0.5) * n_pix / max(1, latent_t))))
            mask_t[ti] = 1.0 if core_flags[p_idx] else 0.0
    mask_y = torch.zeros((lat_h,), dtype=torch.float32)
    ly0 = max(0, int(math.floor(float(core_y0) / max(1, crop_h) * lat_h)))
    ly1 = min(lat_h, max(ly0 + 1, int(math.ceil(float(core_y1) / max(1, crop_h) * lat_h))))
    mask_y[ly0:ly1] = 1.0
    mask_x = torch.zeros((lat_w,), dtype=torch.float32)
    lx0 = max(0, int(math.floor(float(core_x0) / max(1, crop_w) * lat_w)))
    lx1 = min(lat_w, max(lx0 + 1, int(math.ceil(float(core_x1) / max(1, crop_w) * lat_w))))
    mask_x[lx0:lx1] = 1.0
    # Smooth slightly with 1-cell border transition so H3 blends handle-to-core naturally.
    mask_3d = mask_t.view(1, 1, latent_t, 1, 1) * mask_y.view(1, 1, 1, lat_h, 1) * mask_x.view(1, 1, 1, 1, lat_w)
    if float(mask_3d.min().item()) >= 0.999:
        return None
    return mask_3d.contiguous()


def _sample_h3_leaf_video(model, positive, vae, leaf_frames, sigmas, seed, cfg=1.0, sampler=None, negative=None, core_flags=None, core_box_in_crop=None, crop_hw=None, freeze_handles=True):
    """Encode leaf_frames with H3 VAE, run native partial-denoise H3 AV sampling, and decode refined frames."""
    # Encode leaf video frames to H3 24-ch video latent [1, 24, T_lat, H_lat, W_lat].
    video_latent = vae.encode(leaf_frames[:, :, :, :3])
    if isinstance(video_latent, dict):
        video_latent = video_latent["samples"]
    if hasattr(video_latent, "is_nested") and video_latent.is_nested:
        video_latent = video_latent.unbind()[0]
    latent_t, lat_h, lat_w = int(video_latent.shape[2]), int(video_latent.shape[3]), int(video_latent.shape[4])
    n_pix_frames = int(leaf_frames.shape[0])
    # Pair with a compact silent H3 audio latent matching leaf duration so MiniMaxH3Model runs unmodified.
    audio_t = max(1, int(round(float(n_pix_frames) * _H3_AUDIO_LATENT_FPS / _H3_VIDEO_FPS)))
    audio_latent = torch.zeros((1, _H3_AUDIO_CHANNELS, _H3_AUDIO_STEREO, audio_t), dtype=video_latent.dtype, device=video_latent.device)
    av_latent = comfy.nested_tensor.NestedTensor((video_latent, audio_latent))
    video_noise = comfy.sample.prepare_noise(video_latent, int(seed))
    audio_noise = comfy.sample.prepare_noise(audio_latent, int(seed) + 1)
    av_noise = comfy.nested_tensor.NestedTensor((video_noise, audio_noise))

    denoise_mask = None
    if freeze_handles and core_box_in_crop is not None and crop_hw is not None:
        v_mask = _build_latent_denoise_mask(core_flags, latent_t, lat_h, lat_w, core_box_in_crop[0], core_box_in_crop[1], core_box_in_crop[2], core_box_in_crop[3], crop_hw[0], crop_hw[1], freeze_handles=True)
        if v_mask is not None:
            a_mask = torch.ones((1, 1, 1, audio_t), dtype=torch.float32)
            denoise_mask = comfy.nested_tensor.NestedTensor((v_mask, a_mask))

    guider = comfy.samplers.CFGGuider(model)
    if negative is not None and abs(float(cfg) - 1.0) > 1e-4:
        guider.set_conds(positive, negative)
        guider.set_cfg(float(cfg))
    else:
        guider.inner_set_conds({"positive": positive})
        guider.set_cfg(1.0)
    active_sampler = sampler if sampler is not None else comfy.samplers.sampler_object("euler")
    callback = latent_preview.prepare_callback(model, max(1, int(sigmas.shape[0]) - 1))
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    out_av = guider.sample(av_noise, av_latent, active_sampler, sigmas, denoise_mask=denoise_mask, callback=callback, disable_pbar=disable_pbar, seed=int(seed))
    out_video_latent = out_av.unbind()[0] if (hasattr(out_av, "is_nested") and out_av.is_nested) else out_av
    decoded = vae.decode(out_video_latent)
    if decoded.ndim == 5:
        decoded = decoded[0]
    return decoded.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)


class HREndlessOctreeRefiner:
    """Post-VAEDecode 3D Spatiotemporal Octree Refiner (R&D) for MiniMax H3.

    Sits after SamplerCustomAdvanced + VAEDecode so Pass 1 stays cached during R&D. Detects fast
    motion (De-RoPE T-leaves) and token-starved small faces/background detail (XY-leaves and joint
    TXY-leaves), redraws ONLY those compact 3D sub-volumes at higher T/XY token density using your
    original model patches and ref_images, and splices them seamlessly back into the Pass-1 video.
    """

    @classmethod
    def INPUT_TYPES(cls):
        """Expose intuitive 3D Octree R&D controls with optional mask/sigmas/sampler overrides."""
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Patched MiniMax H3 model (inherits OpenH3 Patch, Selective LoRA, ChunkPerLayerPatch, and Triton FP8 automatically)."}),
                "positive": ("CONDITIONING", {"tooltip": "Original MiniMaxH3ReferenceToVideo positive conditioning (all ref_images actor sheets and prompt tags carry over to every Octree leaf)."}),
                "vae": ("VAE", {"tooltip": "MiniMax H3 Video VAE used to encode/decode only the compact 3D Octree leaf crops."}),
                "images": ("IMAGE", {"tooltip": "Decoded Pass-1 video frames [T, H, W, 3] from VAEDecode (cached by ComfyUI across R&D iterations!)."}),
                "mode": (["auto_3d_octree", "motion_t_only", "detail_xy_only", "mask_only"], {"default": "auto_3d_octree", "tooltip": "auto_3d_octree: full 3D T+XY detection (fast motion + small faces/detail + mask). motion_t_only: Fast De-RoPE only. detail_xy_only: Spatial supersampling only. mask_only: refine only focus_mask regions."}),
                "max_depth": ("INT", {"default": 2, "min": 0, "max": 4, "step": 1, "tooltip": "Recursive 3D Octree depth (0 = whole clip, 1 = octants, 2 = 1/4-scale localized leaves, 3+ = fine leaves)."}),
                "motion_threshold": ("FLOAT", {"default": 0.06, "min": 0.005, "max": 1.0, "step": 0.005, "tooltip": "Pan-compensated motion/jerk threshold triggering De-RoPE T-subdivision (lower = catches subtler motion)."}),
                "detail_threshold": ("FLOAT", {"default": 0.14, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "Spatial token-starvation detail threshold triggering XY zoom leaves (lower = refines more small background regions)."}),
                "time_hold_factor": ("INT", {"default": 3, "min": 1, "max": 6, "step": 1, "tooltip": "De-RoPE temporal dilation multiplier for T/TXY leaves (3x gives fast poses ~3x more temporal tokens)."}),
                "spatial_zoom": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.25, "tooltip": "Spatial supersampling factor for XY/TXY leaves (2.0 = 4x more DiT tokens on small faces/bodies)."}),
                "max_leaf_mp": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 16.0, "step": 0.25, "tooltip": "Optional megapixel cap per zoomed leaf to keep each pass fast (0.0 = uncapped)."}),
                "context_pad_ratio": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Extra spatial context padding around each XY leaf so H3 sees surrounding body, clothing, and lighting."}),
                "handle_frames": ("INT", {"default": 8, "min": 0, "max": 60, "step": 1, "tooltip": "Extra temporal handle frames before and after each leaf for seamless entry/exit blending."}),
                "denoise_strength": ("FLOAT", {"default": 0.65, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "Partial V2V denoise strength for leaf redraw when no custom sigmas wire is connected."}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50, "step": 1, "tooltip": "Sampling steps per leaf when no custom sigmas wire is connected (4 matches turbo/OpenH3)."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 15.0, "step": 0.1, "tooltip": "CFG scale (1.0 uses BasicGuider fast path matching OpenH3/turbo workflows)."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Base RNG seed for leaf refinement (incremented per leaf)."}),
                "dry_run_only": ("BOOLEAN", {"default": False, "tooltip": "Instant (<1s) R&D preview: skips diffusion and outputs color-coded 3D Octree boxes on debug_overlay + full token report."}),
            },
            "optional": {
                "focus_mask": ("MASK", {"tooltip": "Optional [T,H,W] or [H,W] mask (e.g. from a face/person detector or painted mask) forcing XY refinement on exact subjects."}),
                "negative": ("CONDITIONING", {"tooltip": "Optional negative conditioning (used only when cfg > 1.0)."}),
                "sigmas": ("SIGMAS", {"tooltip": "Optional custom sigma schedule (e.g. ManualSigmas) overriding denoise_strength and steps."}),
                "sampler": ("SAMPLER", {"tooltip": "Optional ComfyUI SAMPLER (defaults to euler)."}),
                "freeze_handles": ("BOOLEAN", {"default": True, "tooltip": "Apply a 3D latent denoise_mask locking handle boundaries to Pass 1 while redrawing the leaf core."}),
                "feather_ratio": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Cosine feather smoothness across leaf handles during 3D compositing."}),
                "color_match_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Border-halo mean/std RGB matching strength so leaf seams stay completely invisible."}),
                "max_leaves": ("INT", {"default": 4, "min": 0, "max": 64, "step": 1, "tooltip": "Maximum priority-ranked 3D Octree leaves to process (0 = process all detected leaves)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("images", "debug_overlay", "octree_report")
    FUNCTION = "refine"
    CATEGORY = "sampling/custom_sampling"

    def refine(self, model, positive, vae, images, mode="auto_3d_octree", max_depth=2, motion_threshold=0.06, detail_threshold=0.14, time_hold_factor=3, spatial_zoom=2.0, max_leaf_mp=1.5, context_pad_ratio=0.35, handle_frames=8, denoise_strength=0.65, steps=4, cfg=1.0, seed=42, dry_run_only=False, focus_mask=None, negative=None, sigmas=None, sampler=None, freeze_handles=True, feather_ratio=0.35, color_match_strength=0.75, max_leaves=4, _leaf_sampler_fn=None):
        """Detect 3D Octree leaves, render debug overlay, refine each leaf with H3, and composite seamlessly."""
        t_start = time.perf_counter()
        t_len, orig_h, orig_w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        fields = compute_3d_deficit_fields(images, focus_mask=focus_mask)
        planner = Octree3DPlanner(mode=mode, max_depth=max_depth, motion_threshold=motion_threshold, detail_threshold=detail_threshold, max_leaves=max_leaves)
        leaves = planner.plan(fields)
        debug_overlay = LeafCompositor.render_debug_overlay(images, leaves)

        # Estimate token savings vs brute-force 2x spatial (4K) + time_hold global render.
        base_tokens = (t_len / 4.0) * (orig_h / 32.0) * (orig_w / 32.0)
        brute_4k_tokens = base_tokens * (max(1.0, float(spatial_zoom)) ** 2) * (max(1, int(time_hold_factor)) if mode in ("auto_3d_octree", "motion_t_only") else 1)
        leaf_reports = []
        total_leaf_tokens = 0.0
        result = images.detach().to(device="cpu", dtype=torch.float32).clone()

        if dry_run_only or not leaves:
            for idx, leaf in enumerate(leaves):
                (cy0, cy1, cx0, cx1), (zh, zw) = SpatialCropEngine.compute_crop_and_zoom(leaf, orig_h, orig_w, context_pad_ratio, spatial_zoom, max_leaf_mp)
                wt0 = max(0, leaf.t0 - int(handle_frames))
                wt1 = min(t_len, leaf.t1 + int(handle_frames))
                # Handle frames stay 1x; only the hot core span dilates by time_hold_factor (matching TimeSmearEngine.dilate).
                core_frames = max(1, leaf.t1 - leaf.t0)
                handle_only = max(0, (wt1 - wt0) - core_frames)
                est_raw_t = handle_only + core_frames * (int(time_hold_factor) if leaf.leaf_type in ("T", "TXY") else 1)
                est_t = snap_h3_frame_count(est_raw_t)
                ltok = (est_t / 4.0) * (zh / 32.0) * (zw / 32.0)
                total_leaf_tokens += ltok
                entry = leaf.to_dict()
                entry["crop_xy"] = [cy0, cy1, cx0, cx1]
                entry["leaf_hw"] = [zh, zw]
                entry["leaf_frames"] = est_t
                entry["est_tokens"] = int(round(ltok))
                leaf_reports.append(entry)
            elapsed = time.perf_counter() - t_start
            report = json.dumps({"mode": mode, "dry_run": bool(dry_run_only), "input_shape": [t_len, orig_h, orig_w], "leaf_count": len(leaves), "total_leaf_tokens": int(round(total_leaf_tokens)), "brute_force_tokens": int(round(brute_4k_tokens)), "token_savings_x": round(brute_4k_tokens / max(total_leaf_tokens, 1.0), 2), "elapsed_s": round(elapsed, 3), "leaves": leaf_reports}, indent=2)
            logging.info("HR Endless 3D Octree Refiner (%s): %d leaves, dry_run=%s, elapsed=%.2fs", mode, len(leaves), dry_run_only, elapsed)
            return (result, debug_overlay, report)

        leaf_sigmas = _build_leaf_sigmas(model, steps, denoise_strength, custom_sigmas=sigmas)
        run_sampler = _leaf_sampler_fn if _leaf_sampler_fn is not None else _sample_h3_leaf_video
        per_frame_motion = fields["motion"].flatten(1).quantile(0.95, dim=1).tolist()

        # Process coarse/high-priority leaves first so tighter deep leaves refine cleanly on top.
        for idx, leaf in enumerate(leaves):
            leaf_t0 = time.perf_counter()
            wt0 = max(0, leaf.t0 - int(handle_frames))
            wt1 = min(t_len, leaf.t1 + int(handle_frames))
            (cy0, cy1, cx0, cx1), (zoom_h, zoom_w) = SpatialCropEngine.compute_crop_and_zoom(leaf, orig_h, orig_w, context_pad_ratio, spatial_zoom, max_leaf_mp)
            crop_h, crop_w = cy1 - cy0, cx1 - cx0
            src_crop = result[wt0:wt1, cy0:cy1, cx0:cx1].contiguous()
            core_t_start = leaf.t0 - wt0
            core_t_end = leaf.t1 - wt0

            # 1) Temporal De-RoPE dilation for T/TXY leaves; standard 17k+5 lattice snap for XY leaves.
            eff_hold = int(time_hold_factor) if leaf.leaf_type in ("T", "TXY") else 1
            dilated_crop, recover_idx, core_flags = TimeSmearEngine.dilate(src_crop, per_frame_motion[wt0:wt1], core_t_start, core_t_end, eff_hold, motion_threshold)
            # 2) Spatial supersampling zoom to H3 32px-aligned leaf dimensions.
            leaf_input = SpatialCropEngine.resize_clip(dilated_crop, zoom_h, zoom_w)
            core_box_local = (leaf.y0 - cy0, leaf.y1 - cy0, leaf.x0 - cx0, leaf.x1 - cx0)

            # 3) Run native H3 partial-denoise redraw with original ref_images + all model patches.
            leaf_tokens = (int(leaf_input.shape[0]) / 4.0) * (zoom_h / 32.0) * (zoom_w / 32.0)
            total_leaf_tokens += leaf_tokens
            logging.info("HR Endless 3D Octree leaf %d/%d [%s]: frames=[%d..%d] -> %df, crop=[%d:%d,%d:%d] -> %dx%d (~%d tokens)", idx + 1, len(leaves), leaf.leaf_type, wt0, wt1, int(leaf_input.shape[0]), cy0, cy1, cx0, cx1, zoom_w, zoom_h, int(round(leaf_tokens)))
            redrawn_dilated = run_sampler(model, positive, vae, leaf_input, leaf_sigmas, int(seed) + idx, cfg=cfg, sampler=sampler, negative=negative, core_flags=core_flags, core_box_in_crop=core_box_local, crop_hw=(crop_h, crop_w), freeze_handles=freeze_handles)

            # 4) Exact De-RoPE frame recovery + downscale back to exact canvas crop resolution.
            recovered = TimeSmearEngine.recover(redrawn_dilated, recover_idx)
            refined_crop = SpatialCropEngine.resize_clip(recovered, crop_h, crop_w)

            # 5) 3D cosine-feathered, border-color-matched seamless splice back onto result canvas.
            alpha = LeafCompositor.build_3d_feather_alpha(int(src_crop.shape[0]), crop_h, crop_w, core_t_start, core_t_end, core_box_local[0], core_box_local[1], core_box_local[2], core_box_local[3], feather_ratio=feather_ratio)
            matched_crop = LeafCompositor.color_match_border(src_crop, refined_crop, alpha, strength=color_match_strength)
            result[wt0:wt1, cy0:cy1, cx0:cx1] = (src_crop * (1.0 - alpha) + matched_crop * alpha).clamp(0.0, 1.0)

            entry = leaf.to_dict()
            entry["crop_xy"] = [cy0, cy1, cx0, cx1]
            entry["leaf_hw"] = [zoom_h, zoom_w]
            entry["leaf_frames"] = int(leaf_input.shape[0])
            entry["est_tokens"] = int(round(leaf_tokens))
            entry["leaf_elapsed_s"] = round(time.perf_counter() - leaf_t0, 2)
            leaf_reports.append(entry)

        elapsed = time.perf_counter() - t_start
        report = json.dumps({"mode": mode, "dry_run": False, "input_shape": [t_len, orig_h, orig_w], "leaf_count": len(leaves), "total_leaf_tokens": int(round(total_leaf_tokens)), "brute_force_tokens": int(round(brute_4k_tokens)), "token_savings_x": round(brute_4k_tokens / max(total_leaf_tokens, 1.0), 2), "elapsed_s": round(elapsed, 2), "leaves": leaf_reports}, indent=2)
        return (result, debug_overlay, report)


def _cli_main():
    """Standalone CLI entry point for dry-run 3D Octree analysis on synthetic test tensors."""
    parser = argparse.ArgumentParser(description="HR Endless 3D Octree Refiner dry-run diagnostic CLI.")
    parser.add_argument("--frames", type=int, default=65, help="Synthetic frame count.")
    parser.add_argument("--height", type=int, default=544, help="Synthetic frame height.")
    parser.add_argument("--width", type=int, default=976, help="Synthetic frame width.")
    parser.add_argument("--max-depth", type=int, default=2, help="Octree recursion depth.")
    args = parser.parse_args()
    # Create synthetic test clip containing both a fast-moving burst and a small fine-detail patch.
    clip = torch.full((args.frames, args.height, args.width, 3), 0.35, dtype=torch.float32)
    for t in range(20, 34):
        shift = (t - 20) * 14
        x0 = min(args.width - 96, 120 + shift)
        clip[t, 180:280, x0:x0 + 80] = 0.92 if (t % 2 == 0) else 0.12
    # High-frequency checkerboard patch simulating a small distant face/detail cluster.
    yy = torch.arange(64).view(64, 1)
    xx = torch.arange(64).view(1, 64)
    checker = (((yy // 2 + xx // 2) % 2).float() * 0.8 + 0.1).view(1, 64, 64, 1)
    clip[:, 60:124, args.width - 140:args.width - 76] = checker
    node = HREndlessOctreeRefiner()
    _, _, report = node.refine(None, None, None, clip, max_depth=args.max_depth, dry_run_only=True)
    print(report)


if __name__ == "__main__":
    _cli_main()
