"""Unit and discriminating tests for HREndlessOctreeRefiner (3D Spatiotemporal Octree R&D node)."""

import importlib
import json
import os
import subprocess
import sys
import unittest

import torch

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PLUGIN_ROOT))
for path in (COMFY_ROOT, os.path.dirname(PLUGIN_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)


def _load_octree():
    """Import octree_refiner via the plugin package name."""
    pkg = os.path.basename(PLUGIN_ROOT)
    return importlib.import_module("%s.python.octree_refiner" % pkg)


class HREndlessOctreeRefinerTest(unittest.TestCase):
    """Verify 3D deficit detection, recursive Octree planning, De-RoPE round-trip, and seamless splice."""

    def test_h3_lattice_and_spatial_snapping(self):
        """Frame snapping always lands on H3 17k+5 lattice (>= n) and spatial dims snap to multiples of 32."""
        mod = _load_octree()
        for n in (1, 5, 6, 21, 22, 23, 39, 55, 56, 124, 125, 243):
            snapped = mod.snap_h3_frame_count(n)
            self.assertGreaterEqual(snapped, max(5, n))
            self.assertEqual((snapped - 5) % 17, 0)
        for sz in (17, 32, 49, 128, 333, 640, 1088, 1952):
            sp = mod.snap_spatial_multiple(sz)
            self.assertGreaterEqual(sp, 32)
            self.assertEqual(sp % 32, 0)

    def test_pan_compensated_motion_oracle_catches_local_burst_ignores_uniform_shift(self):
        """Uniform full-frame brightness ramp stays quiet; localized fast motion triggers tight T-leaf."""
        mod = _load_octree()
        # 1) Uniform brightness shift across entire frame should be suppressed by median pan compensation.
        t_len, h, w = 48, 256, 384
        uniform = torch.linspace(0.2, 0.7, steps=t_len).view(t_len, 1, 1, 1).expand(t_len, h, w, 3).contiguous()
        fields_u = mod.compute_3d_deficit_fields(uniform)
        planner = mod.Octree3DPlanner(mode="motion_t_only", max_depth=2, motion_threshold=0.06, detail_threshold=0.14)
        self.assertEqual(len(planner.plan(fields_u)), 0)

        # 2) Localized fast-moving high-contrast burst on frames 16..28 in top-left quadrant must trigger a tight T-leaf.
        burst = torch.full((t_len, h, w, 3), 0.35, dtype=torch.float32)
        for t in range(16, 28):
            x0 = 20 + (t - 16) * 8
            burst[t, 20:100, x0:x0 + 48] = 0.95 if (t % 2 == 0) else 0.05
        fields_b = mod.compute_3d_deficit_fields(burst)
        leaves = planner.plan(fields_b)
        self.assertGreaterEqual(len(leaves), 1)
        top = leaves[0]
        self.assertEqual(top.leaf_type, "T")
        self.assertLess(top.t1 - top.t0, t_len)
        self.assertLess(top.x1 - top.x0, w)

    def test_spatial_detail_deficit_and_focus_mask_detection(self):
        """Small high-frequency cluster and explicit focus_mask both produce localized XY leaves."""
        mod = _load_octree()
        t_len, h, w = 24, 384, 512
        clip = torch.full((t_len, h, w, 3), 0.4, dtype=torch.float32)
        # Small checkerboard patch (simulating distant villager face/detail) in bottom-right corner.
        yy = torch.arange(64).view(64, 1)
        xx = torch.arange(64).view(1, 64)
        checker = (((yy // 2 + xx // 2) % 2).float() * 0.85 + 0.05).view(1, 64, 64, 1)
        clip[:, 280:344, 410:474] = checker
        fields = mod.compute_3d_deficit_fields(clip)
        planner = mod.Octree3DPlanner(mode="detail_xy_only", max_depth=2, detail_threshold=0.10)
        leaves = planner.plan(fields)
        self.assertGreaterEqual(len(leaves), 1)
        self.assertEqual(leaves[0].leaf_type, "XY")
        self.assertGreaterEqual(leaves[0].y1, 280)
        self.assertGreaterEqual(leaves[0].x1, 410)

        # Mask-only mode on completely flat clip must refine ONLY the masked region.
        flat = torch.full((t_len, h, w, 3), 0.5, dtype=torch.float32)
        mask = torch.zeros((h, w), dtype=torch.float32)
        mask[32:96, 48:112] = 1.0
        fields_m = mod.compute_3d_deficit_fields(flat, focus_mask=mask)
        planner_m = mod.Octree3DPlanner(mode="mask_only", max_depth=2)
        leaves_m = planner_m.plan(fields_m)
        self.assertGreaterEqual(len(leaves_m), 1)
        self.assertEqual(leaves_m[0].leaf_type, "XY")
        self.assertLess(leaves_m[0].y0, 96)
        self.assertLess(leaves_m[0].x0, 112)

    def test_time_smear_dilate_and_exact_recover_zero_frame_drift(self):
        """De-RoPE TimeSmearEngine snaps to 17k+5 and recovers every original frame with 0.0 drift."""
        mod = _load_octree()
        t_clip = 25
        # Encode exact frame index into pixel values so any 1-frame shift or interpolation immediately fails.
        frames = torch.arange(t_clip, dtype=torch.float32).view(t_clip, 1, 1, 1).expand(t_clip, 32, 32, 3).contiguous() / float(t_clip)
        scores = [0.01] * 6 + [0.20] * 13 + [0.01] * 6
        dilated, recover_idx, core_flags = mod.TimeSmearEngine.dilate(frames, scores, core_start=6, core_end=19, hold_factor=3, motion_threshold=0.06)
        self.assertGreater(int(dilated.shape[0]), t_clip)
        self.assertEqual((int(dilated.shape[0]) - 5) % 17, 0)
        self.assertEqual(len(core_flags), int(dilated.shape[0]))
        recovered = mod.TimeSmearEngine.recover(dilated, recover_idx)
        self.assertEqual(tuple(recovered.shape), tuple(frames.shape))
        self.assertEqual(float((recovered - frames).abs().max().item()), 0.0)

    def test_color_match_and_3d_feather_seamless_compositing(self):
        """Border color matching removes brightness jump while 3D cosine feathering keeps outer handles exact."""
        mod = _load_octree()
        src = torch.full((16, 128, 128, 3), 0.40, dtype=torch.float32)
        # Simulated refined crop with +0.18 brightness drift on border halo.
        refined = torch.full((16, 128, 128, 3), 0.58, dtype=torch.float32)
        alpha = mod.LeafCompositor.build_3d_feather_alpha(16, 128, 128, 4, 12, 24, 104, 24, 104)
        self.assertAlmostEqual(float(alpha[0, 0, 0, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(alpha[8, 64, 64, 0].item()), 1.0, places=5)
        matched = mod.LeafCompositor.color_match_border(src, refined, alpha, strength=1.0)
        self.assertLess(float((matched - src).abs().mean().item()), 0.01)

    def test_end_to_end_octree_refiner_dry_run_and_mock_sampler(self):
        """Full refine() preserves positive ref_images, enforces 17k+5 & 32px leaf shapes, and leaves outside pixels untouched."""
        mod = _load_octree()
        t_len, h, w = 48, 384, 512
        clip = torch.full((t_len, h, w, 3), 0.30, dtype=torch.float32)
        # Plant a localized fast-motion + fine-detail burst in the upper-left quadrant on frames 12..26.
        for t in range(12, 26):
            clip[t, 40:120, 40:120] = 0.85 if (t % 2 == 0) else 0.10
        sentinel_positive = [{"ref_images_sentinel": ["thrut_actor_sheet.png"]}]
        node = mod.HREndlessOctreeRefiner()

        # 1) Dry-run mode must skip diffusion, draw overlay, and report >1x token savings.
        out_dry, overlay, rep_dry_str = node.refine(None, sentinel_positive, None, clip, mode="auto_3d_octree", max_depth=2, dry_run_only=True)
        rep_dry = json.loads(rep_dry_str)
        self.assertTrue(rep_dry["dry_run"])
        self.assertGreaterEqual(rep_dry["leaf_count"], 1)
        self.assertGreater(rep_dry["token_savings_x"], 1.0)
        self.assertEqual(float((out_dry - clip).abs().max().item()), 0.0)
        self.assertGreater(float((overlay - clip).abs().max().item()), 0.05)

        # 2) Active mode with mock sampler verifies H3 shapes, ref_images passthrough, and localized compositing.
        seen_calls = []

        def _mock_sampler(model, positive, vae, leaf_input, leaf_sigmas, seed, **kwargs):
            seen_calls.append({"positive": positive, "shape": tuple(leaf_input.shape), "sigmas": int(leaf_sigmas.numel()), "has_core_flags": kwargs.get("core_flags") is not None})
            # Verify every leaf enters H3 with valid 17k+5 frame count and 32px-aligned spatial dims.
            self.assertEqual((int(leaf_input.shape[0]) - 5) % 17, 0)
            self.assertEqual(int(leaf_input.shape[1]) % 32, 0)
            self.assertEqual(int(leaf_input.shape[2]) % 32, 0)
            return (leaf_input * 0.5 + 0.45).clamp(0.0, 1.0)

        out_ref, _, rep_str = node.refine(None, sentinel_positive, None, clip, mode="auto_3d_octree", max_depth=2, color_match_strength=0.0, dry_run_only=False, _leaf_sampler_fn=_mock_sampler)
        rep = json.loads(rep_str)
        self.assertFalse(rep["dry_run"])
        self.assertGreaterEqual(len(seen_calls), 1)
        for call in seen_calls:
            self.assertIs(call["positive"], sentinel_positive)
            self.assertTrue(call["has_core_flags"])
        self.assertEqual(tuple(out_ref.shape), tuple(clip.shape))
        # Core region changed while far untouched bottom-right corner on frame 0 stays exact 0.30.
        self.assertGreater(float((out_ref - clip).abs().max().item()), 0.05)
        self.assertAlmostEqual(float(out_ref[0, h - 1, w - 1, 0].item()), 0.30, places=5)

    def test_node_registered_and_cli_entry_point(self):
        """HREndlessOctreeRefiner is registered cleanly in __init__.py and runs as a CLI tool."""
        pkg = importlib.import_module(os.path.basename(PLUGIN_ROOT))
        self.assertIn("HREndlessOctreeRefiner", pkg.NODE_CLASS_MAPPINGS)
        self.assertEqual(pkg.NODE_DISPLAY_NAME_MAPPINGS["HREndlessOctreeRefiner"], "HR Endless 3D Octree Refiner (R&D)")
        script = os.path.join(PLUGIN_ROOT, "python", "octree_refiner.py")
        proc = subprocess.run([sys.executable, script, "--frames", "40", "--height", "256", "--width", "384"], capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        self.assertGreaterEqual(parsed["leaf_count"], 1)
        self.assertGreater(parsed["token_savings_x"], 1.0)


if __name__ == "__main__":
    unittest.main()
